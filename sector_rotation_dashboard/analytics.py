from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class MarketRegime:
    code: str
    label: str
    summary: str


def build_score_frame(
    boards: pd.DataFrame,
    histories: dict[str, pd.DataFrame],
    benchmark_history: pd.DataFrame,
) -> pd.DataFrame:
    benchmark_close = benchmark_history["close"].astype(float)
    benchmark_returns = {
        5: _calc_return(benchmark_close, 5),
        20: _calc_return(benchmark_close, 20),
        60: _calc_return(benchmark_close, 60),
    }

    rows: list[dict[str, Any]] = []
    for record in boards.to_dict("records"):
        history = histories.get(record["secid"])
        if history is None or len(history) < 80:
            continue

        close = history["close"].astype(float)
        amount = history["amount"].astype(float)
        ret_5 = _calc_return(close, 5)
        ret_20 = _calc_return(close, 20)
        ret_60 = _calc_return(close, 60)
        amount_ratio_20 = _latest(amount) / max(amount.tail(20).mean(), 1.0)
        price_percentile = _price_percentile(close.tail(252))
        drawdown_120 = _latest(close) / close.tail(120).max() - 1.0
        breadth = _safe_div(record["up_count"], record["up_count"] + record["down_count"])
        flow_ratio = _coalesce(record["main_net_inflow_ratio"], 0.0) / 100.0
        flow_intensity = _coalesce(record["main_net_inflow"], 0.0) / max(_latest(amount), 1.0)
        leader_spread = _coalesce(record["leader_change_pct"], 0.0) - _coalesce(
            record["change_pct"], 0.0
        )
        excess_5 = ret_5 - benchmark_returns[5]
        excess_20 = ret_20 - benchmark_returns[20]
        excess_60 = ret_60 - benchmark_returns[60]
        acceleration = excess_5 - excess_20 / 4.0

        rows.append(
            {
                **record,
                "price_return_5d": ret_5,
                "price_return_20d": ret_20,
                "price_return_60d": ret_60,
                "benchmark_excess_5d": excess_5,
                "benchmark_excess_20d": excess_20,
                "benchmark_excess_60d": excess_60,
                "amount_ratio_20d": amount_ratio_20,
                "price_percentile_252d": price_percentile,
                "drawdown_from_120d_high": drawdown_120,
                "breadth": breadth,
                "flow_ratio": flow_ratio,
                "flow_intensity": flow_intensity,
                "leader_spread": leader_spread,
                "acceleration": acceleration,
            }
        )

    frame = pd.DataFrame(rows)
    if frame.empty:
        return frame

    frame = frame.fillna(0.0)
    frame["trend_score"] = (
        0.25 * _percent_rank(frame["benchmark_excess_5d"])
        + 0.40 * _percent_rank(frame["benchmark_excess_20d"])
        + 0.25 * _percent_rank(frame["benchmark_excess_60d"])
        + 0.10 * _percent_rank(frame["amount_ratio_20d"])
    )
    frame["flow_score"] = (
        0.60 * _percent_rank(frame["flow_ratio"])
        + 0.40 * _percent_rank(frame["flow_intensity"])
    )
    frame["breadth_score"] = (
        0.75 * _percent_rank(frame["breadth"])
        + 0.25 * _percent_rank(frame["leader_spread"])
    )
    frame["valuation_score"] = (
        1.0 - ((frame["price_percentile_252d"] - 0.45).abs() / 0.45)
    ).clip(0.0, 1.0)
    frame["rotation_position_score"] = (
        0.65 * _percent_rank(frame["acceleration"])
        + 0.35 * (1.0 - frame["price_percentile_252d"].clip(0.0, 1.0))
    )
    frame["rotation_score"] = (
        0.30 * frame["trend_score"]
        + 0.30 * frame["flow_score"]
        + 0.20 * frame["breadth_score"]
        + 0.10 * frame["valuation_score"]
        + 0.10 * frame["rotation_position_score"]
    )

    overheat_penalty = (
        (frame["price_percentile_252d"] > 0.88)
        & ((frame["flow_score"] < 0.50) | (frame["acceleration"] < 0))
    ).astype(float)
    weak_breadth_penalty = (
        (frame["change_pct"] > 2.0)
        & (frame["breadth"] < 0.48)
        & (frame["flow_ratio"] < 0.0)
    ).astype(float)
    frame["rotation_score"] = (
        frame["rotation_score"] - 0.12 * overheat_penalty - 0.08 * weak_breadth_penalty
    ).clip(0.0, 1.0)
    return frame


def classify_market_regime(
    market_snapshot: pd.DataFrame,
    benchmark_quotes: pd.DataFrame,
) -> MarketRegime:
    median_return = float(market_snapshot["change_pct"].median())
    positive_ratio = float((market_snapshot["change_pct"] > 0).mean())
    benchmark_map = benchmark_quotes.set_index("code")["change_pct"].to_dict()
    hs300 = float(benchmark_map.get("510300", 0.0))
    chinext = float(benchmark_map.get("159915", 0.0))
    csi1000 = float(benchmark_map.get("159845", 0.0))
    small_large_spread = csi1000 - hs300

    if median_return <= -0.8 and positive_ratio < 0.35:
        return MarketRegime(
            code="risk_off",
            label="风险释放",
            summary="中位数收益明显走弱，个股承压，先降低轮动信号权重。",
        )
    if hs300 > 0.0 and median_return < 0.0 and positive_ratio < 0.45:
        return MarketRegime(
            code="index_up_stock_down",
            label="指数好看个股难受",
            summary="大盘权重支撑指数，但赚钱效应偏弱，优先看低拥挤和扩散改善的板块。",
        )
    if median_return > 0.6 and positive_ratio > 0.58 and small_large_spread >= -0.3:
        return MarketRegime(
            code="risk_on",
            label="风险偏好上行",
            summary="上涨扩散较好，趋势和资金确认的板块更容易走出持续性。",
        )
    return MarketRegime(
        code="range_rotation",
        label="存量轮动",
        summary="更像板块间电风扇轮动，优先看边际资金改善和相对强弱拐点。",
    )


def apply_regime_adjustment(frame: pd.DataFrame, regime: MarketRegime) -> pd.DataFrame:
    adjusted = frame.copy()
    if regime.code == "risk_on":
        adjusted["final_score"] = (
            adjusted["rotation_score"] + 0.06 * adjusted["trend_score"] + 0.04 * adjusted["flow_score"]
        ).clip(0.0, 1.0)
    elif regime.code == "index_up_stock_down":
        adjusted["final_score"] = (
            adjusted["rotation_score"]
            + 0.08 * adjusted["valuation_score"]
            + 0.08 * adjusted["breadth_score"]
            - 0.05 * (adjusted["price_percentile_252d"] > 0.85).astype(float)
        ).clip(0.0, 1.0)
    elif regime.code == "risk_off":
        adjusted["final_score"] = (
            0.75 * adjusted["rotation_score"]
            + 0.15 * adjusted["valuation_score"]
            + 0.10 * adjusted["breadth_score"]
        ).clip(0.0, 1.0)
    else:
        adjusted["final_score"] = (
            adjusted["rotation_score"]
            + 0.05 * adjusted["rotation_position_score"]
            + 0.05 * adjusted["breadth_score"]
        ).clip(0.0, 1.0)

    adjusted["label"] = adjusted.apply(label_board, axis=1)
    adjusted["explanation"] = adjusted.apply(explain_board, axis=1)
    adjusted = adjusted.sort_values("final_score", ascending=False).reset_index(drop=True)
    adjusted["rank"] = adjusted.index + 1
    return adjusted


def summarize_market(market_snapshot: pd.DataFrame, benchmark_quotes: pd.DataFrame) -> dict[str, Any]:
    benchmark_map = benchmark_quotes.set_index("code")["change_pct"].to_dict()
    positive_ratio = float((market_snapshot["change_pct"] > 0).mean())
    negative_ratio = float((market_snapshot["change_pct"] < 0).mean())
    return {
        "median_return_pct": float(market_snapshot["change_pct"].median()),
        "positive_ratio_pct": positive_ratio * 100.0,
        "negative_ratio_pct": negative_ratio * 100.0,
        "total_turnover_billion": float(market_snapshot["amount"].sum() / 1e8),
        "hs300_change_pct": float(benchmark_map.get("510300", 0.0)),
        "chinext_change_pct": float(benchmark_map.get("159915", 0.0)),
        "csi1000_change_pct": float(benchmark_map.get("159845", 0.0)),
    }


def label_board(row: pd.Series) -> str:
    if (
        row["final_score"] >= 0.74
        and row["trend_score"] >= 0.62
        and row["flow_score"] >= 0.55
        and row["breadth"] >= 0.50
    ):
        return "轮动进行中"
    if row["final_score"] >= 0.62 and row["acceleration"] > 0 and row["flow_score"] >= 0.48:
        return "进入观察"
    if row["price_percentile_252d"] >= 0.88 and (
        row["flow_score"] < 0.48 or row["acceleration"] < 0
    ):
        return "过热谨慎"
    return "中性"


def explain_board(row: pd.Series) -> str:
    positives = []
    risks = []
    if row["trend_score"] >= 0.65:
        positives.append("中期相对强弱靠前")
    if row["flow_score"] >= 0.60:
        positives.append("主力流入有确认")
    if row["breadth"] >= 0.58:
        positives.append("板块扩散较好")
    if row["valuation_score"] >= 0.65:
        positives.append("拥挤度仍可接受")
    if row["rotation_position_score"] >= 0.62:
        positives.append("边际拐点正在改善")
    if row["price_percentile_252d"] >= 0.88:
        risks.append("已接近高位区间")
    if row["flow_ratio"] < 0.0:
        risks.append("资金强度转弱")
    if row["breadth"] < 0.45:
        risks.append("扩散不足")
    if row["drawdown_from_120d_high"] <= -0.15:
        risks.append("距中期高点仍远")

    parts = positives[:3] or ["信号暂时偏中性"]
    text = "、".join(parts)
    if risks:
        text += "；风险：" + "、".join(risks[:2])
    return text


def _calc_return(series: pd.Series, periods: int) -> float:
    if len(series) <= periods:
        return 0.0
    start = float(series.iloc[-periods - 1])
    end = float(series.iloc[-1])
    if start == 0:
        return 0.0
    return end / start - 1.0


def _price_percentile(series: pd.Series) -> float:
    clean = series.dropna()
    if clean.empty:
        return 0.5
    minimum = float(clean.min())
    maximum = float(clean.max())
    latest = float(clean.iloc[-1])
    if maximum == minimum:
        return 0.5
    return np.clip((latest - minimum) / (maximum - minimum), 0.0, 1.0)


def _percent_rank(series: pd.Series) -> pd.Series:
    if series.empty:
        return series
    return series.rank(method="average", pct=True).fillna(0.5)


def _latest(series: pd.Series) -> float:
    return float(series.iloc[-1])


def _safe_div(numerator: float, denominator: float) -> float:
    if denominator == 0:
        return 0.5
    return float(numerator) / float(denominator)


def _coalesce(value: float, default: float) -> float:
    if pd.isna(value):
        return default
    return float(value)
