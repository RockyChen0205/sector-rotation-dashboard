from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path
from typing import Any

import pandas as pd
from jinja2 import Environment, FileSystemLoader, select_autoescape


def render_report(
    *,
    output_dir: str | Path,
    scored_boards: pd.DataFrame,
    market_summary: dict[str, Any],
    regime_label: str,
    regime_summary: str,
    etf_snapshot: pd.DataFrame,
    data_mode: str,
    top_n: int = 10,
) -> Path:
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)

    scored_boards.to_csv(output_path / "board_scores.csv", index=False)
    etf_snapshot.to_csv(output_path / "etf_snapshot.csv", index=False)
    (output_path / "market_summary.json").write_text(
        json.dumps(market_summary, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    template_dir = Path(__file__).resolve().parent / "templates"
    env = Environment(
        loader=FileSystemLoader(template_dir),
        autoescape=select_autoescape(["html", "xml"]),
    )
    template = env.get_template("report.html.j2")

    html = template.render(
        generated_at=datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        data_mode=data_mode,
        regime_label=regime_label,
        regime_summary=regime_summary,
        market_summary=_format_market_summary(market_summary),
        top_candidates=_format_candidates(scored_boards.head(top_n)),
        watchlist=_format_candidates(
            scored_boards[scored_boards["label"].isin(["进入观察", "轮动进行中"])].head(top_n)
        ),
        board_table=_format_board_table(scored_boards.head(40)),
        etf_rows=_format_etf_rows(etf_snapshot),
    )

    report_path = output_path / "report.html"
    report_path.write_text(html, encoding="utf-8")
    return report_path


def _format_market_summary(summary: dict[str, Any]) -> dict[str, str]:
    return {
        "全市场成交额(亿元)": f"{summary['total_turnover_billion']:.0f}",
        "中位数涨跌幅": f"{summary['median_return_pct']:.2f}%",
        "上涨家数占比": f"{summary['positive_ratio_pct']:.1f}%",
        "下跌家数占比": f"{summary['negative_ratio_pct']:.1f}%",
        "沪深300ETF": f"{summary['hs300_change_pct']:.2f}%",
        "创业板ETF": f"{summary['chinext_change_pct']:.2f}%",
        "中证1000ETF": f"{summary['csi1000_change_pct']:.2f}%",
    }


def _format_candidates(frame: pd.DataFrame) -> list[dict[str, str]]:
    rows = []
    for item in frame.to_dict("records"):
        rows.append(
            {
                "name": item["board_name"],
                "label": item["label"],
                "score": f"{item['final_score'] * 100:.1f}",
                "change_pct": f"{item['change_pct']:.2f}%",
                "five_day": f"{item['price_return_5d'] * 100:.2f}%",
                "flow_ratio": f"{item['flow_ratio'] * 100:.2f}%",
                "breadth": f"{item['breadth'] * 100:.1f}%",
                "valuation": f"{item['price_percentile_252d'] * 100:.1f}%",
                "explanation": item["explanation"],
            }
        )
    return rows


def _format_board_table(frame: pd.DataFrame) -> list[dict[str, str]]:
    rows = []
    for item in frame.to_dict("records"):
        rows.append(
            {
                "rank": str(int(item["rank"])),
                "name": item["board_name"],
                "label": item["label"],
                "score": f"{item['final_score'] * 100:.1f}",
                "change_pct": f"{item['change_pct']:.2f}%",
                "trend_score": f"{item['trend_score'] * 100:.1f}",
                "flow_score": f"{item['flow_score'] * 100:.1f}",
                "breadth_score": f"{item['breadth_score'] * 100:.1f}",
                "valuation_score": f"{item['valuation_score'] * 100:.1f}",
            }
        )
    return rows


def _format_etf_rows(frame: pd.DataFrame) -> list[dict[str, str]]:
    rows = []
    for item in frame.to_dict("records"):
        rows.append(
            {
                "name": item["name"],
                "code": item["code"],
                "last_price": f"{item['last_price']:.3f}",
                "change_pct": f"{item['change_pct']:.2f}%",
            }
        )
    return rows
