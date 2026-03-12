from __future__ import annotations

import json
import math
import subprocess
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import requests

from .config import AppConfig


class DataProviderError(RuntimeError):
    """Raised when a remote data provider returns invalid data."""


@dataclass
class DatasetBundle:
    boards: pd.DataFrame
    histories: dict[str, pd.DataFrame]
    benchmark_histories: dict[str, pd.DataFrame]
    benchmark_quotes: pd.DataFrame
    market_snapshot: pd.DataFrame
    etf_snapshot: pd.DataFrame
    data_mode: str


class EastmoneyClient:
    BASE_LIST_URL = "https://push2.eastmoney.com/api/qt/clist/get"
    BASE_QUOTE_URL = "https://push2.eastmoney.com/api/qt/ulist.np/get"
    BASE_KLINE_URL = "https://push2his.eastmoney.com/api/qt/stock/kline/get"
    LIST_UT = "bd1d9ddb04089700cf9c27f6f7426281"
    KLINE_UT = "fa5fd1943c7b386f172d6893dbfba10b"

    def __init__(
        self,
        config: AppConfig | None = None,
        *,
        use_curl_fallback: bool = True,
        session: requests.Session | None = None,
    ) -> None:
        self.config = config or AppConfig()
        self.use_curl_fallback = use_curl_fallback
        self.session = session or requests.Session()
        self.session.headers.update(
            {
                "User-Agent": self.config.user_agent,
                "Referer": "https://quote.eastmoney.com/",
            }
        )
        self.session.trust_env = False

    def _request_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        try:
            response = self.session.get(
                url,
                params=params,
                timeout=self.config.request_timeout,
            )
            response.raise_for_status()
            return response.json()
        except Exception as exc:
            if not self.use_curl_fallback:
                raise DataProviderError(str(exc)) from exc
            return self._curl_json(url, params)

    def _curl_json(self, url: str, params: dict[str, Any]) -> dict[str, Any]:
        query = "&".join(f"{key}={value}" for key, value in params.items())
        cmd = [
            "curl",
            "-L",
            f"{url}?{query}",
            "-H",
            f"User-Agent: {self.config.user_agent}",
            "-H",
            "Referer: https://quote.eastmoney.com/",
        ]
        try:
            completed = subprocess.run(
                cmd,
                check=True,
                capture_output=True,
                text=True,
                timeout=self.config.request_timeout + 10,
            )
        except Exception as exc:
            raise DataProviderError(f"curl fallback failed: {exc}") from exc

        output = completed.stdout.strip()
        start = output.find("{")
        if start == -1:
            raise DataProviderError("curl output did not contain JSON payload")
        try:
            return json.loads(output[start:])
        except json.JSONDecodeError as exc:
            raise DataProviderError(f"invalid JSON payload: {exc}") from exc

    def get_board_snapshot(
        self,
        *,
        board_type: str = "industry",
        limit: int | None = None,
    ) -> pd.DataFrame:
        fs = self.config.board_fs_map[board_type]
        params = {
            "pn": 1,
            "pz": limit or 1000,
            "po": 1,
            "np": 1,
            "ut": self.LIST_UT,
            "fltt": 2,
            "invt": 2,
            "fid": "f3",
            "fs": fs,
            "fields": ",".join(
                [
                    "f12",
                    "f14",
                    "f2",
                    "f3",
                    "f62",
                    "f184",
                    "f104",
                    "f105",
                    "f128",
                    "f136",
                ]
            ),
        }
        payload = self._request_json(self.BASE_LIST_URL, params)
        diff = (payload.get("data") or {}).get("diff") or []
        rows = []
        for item in diff:
            rows.append(
                {
                    "board_code": item.get("f12"),
                    "board_name": item.get("f14"),
                    "secid": f"90.{item.get('f12')}",
                    "last_price": self._to_float(item.get("f2")),
                    "change_pct": self._to_float(item.get("f3")),
                    "main_net_inflow": self._to_float(item.get("f62")),
                    "main_net_inflow_ratio": self._to_float(item.get("f184")),
                    "up_count": self._to_int(item.get("f104")),
                    "down_count": self._to_int(item.get("f105")),
                    "leader_name": item.get("f128") or "",
                    "leader_change_pct": self._to_float(item.get("f136")),
                    "board_type": board_type,
                }
            )
        return pd.DataFrame(rows)

    def get_market_snapshot(self) -> pd.DataFrame:
        params = {
            "pn": 1,
            "pz": 6000,
            "po": 1,
            "np": 1,
            "ut": self.LIST_UT,
            "fltt": 2,
            "invt": 2,
            "fid": "f3",
            "fs": "m:0+t:6,m:0+t:80,m:1+t:2,m:1+t:23",
            "fields": "f12,f14,f2,f3,f4,f5,f6",
        }
        payload = self._request_json(self.BASE_LIST_URL, params)
        diff = (payload.get("data") or {}).get("diff") or []
        rows = []
        for item in diff:
            rows.append(
                {
                    "code": item.get("f12"),
                    "name": item.get("f14"),
                    "last_price": self._to_float(item.get("f2")),
                    "change_pct": self._to_float(item.get("f3")),
                    "change_abs": self._to_float(item.get("f4")),
                    "volume": self._to_float(item.get("f5")),
                    "amount": self._to_float(item.get("f6")),
                }
            )
        return pd.DataFrame(rows)

    def get_quote_snapshot(self, secids: list[str]) -> pd.DataFrame:
        params = {
            "fltt": 2,
            "invt": 2,
            "fields": "f12,f14,f2,f3",
            "secids": ",".join(secids),
        }
        payload = self._request_json(self.BASE_QUOTE_URL, params)
        diff = (payload.get("data") or {}).get("diff") or []
        rows = []
        for item in diff:
            code = item.get("f12")
            secid = next((value for value in secids if value.endswith(code)), code)
            rows.append(
                {
                    "secid": secid,
                    "code": code,
                    "name": item.get("f14"),
                    "last_price": self._to_float(item.get("f2")),
                    "change_pct": self._to_float(item.get("f3")),
                }
            )
        return pd.DataFrame(rows)

    def get_kline(
        self,
        secid: str,
        *,
        history_days: int | None = None,
        cache_dir: str | Path | None = None,
        force_refresh: bool = False,
    ) -> pd.DataFrame:
        cache_path = None
        if cache_dir:
            cache_path = Path(cache_dir) / f"{secid.replace('.', '_')}.csv"
            if cache_path.exists() and not force_refresh:
                modified = datetime.fromtimestamp(cache_path.stat().st_mtime).date()
                if modified == datetime.now().date():
                    return pd.read_csv(cache_path, parse_dates=["date"])

        params = {
            "secid": secid,
            "ut": self.KLINE_UT,
            "fields1": "f1,f2,f3,f4,f5,f6",
            "fields2": "f51,f52,f53,f54,f55,f56,f57,f58",
            "klt": 101,
            "fqt": 1 if not secid.startswith("90.") else 0,
            "beg": "20200101",
            "end": "20500101",
        }
        payload = self._request_json(self.BASE_KLINE_URL, params)
        data = payload.get("data")
        if not data or not data.get("klines"):
            raise DataProviderError(f"kline not found for {secid}")
        records = []
        for raw in data["klines"]:
            date_str, open_, close, high, low, volume, amount, amplitude = raw.split(",")
            records.append(
                {
                    "date": pd.to_datetime(date_str),
                    "open": self._to_float(open_),
                    "close": self._to_float(close),
                    "high": self._to_float(high),
                    "low": self._to_float(low),
                    "volume": self._to_float(volume),
                    "amount": self._to_float(amount),
                    "amplitude_pct": self._to_float(amplitude),
                }
            )
        history = pd.DataFrame(records)
        if history_days:
            history = history.tail(history_days).reset_index(drop=True)
        if cache_path is not None:
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            history.to_csv(cache_path, index=False)
        return history

    def get_many_klines(
        self,
        secids: list[str],
        *,
        history_days: int | None = None,
        max_workers: int = 8,
        cache_dir: str | Path | None = None,
    ) -> dict[str, pd.DataFrame]:
        histories: dict[str, pd.DataFrame] = {}
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = {
                executor.submit(
                    self.get_kline,
                    secid,
                    history_days=history_days,
                    cache_dir=cache_dir,
                ): secid
                for secid in secids
            }
            for future in as_completed(futures):
                secid = futures[future]
                histories[secid] = future.result()
        return histories

    @staticmethod
    def _to_float(value: Any) -> float:
        if value in (None, "", "-"):
            return math.nan
        return float(value)

    @staticmethod
    def _to_int(value: Any) -> int:
        if value in (None, "", "-"):
            return 0
        return int(value)


def load_live_dataset(
    *,
    board_type: str,
    board_limit: int | None,
    workers: int,
    use_curl_fallback: bool,
    cache_dir: str | Path | None = None,
) -> DatasetBundle:
    config = AppConfig()
    client = EastmoneyClient(config, use_curl_fallback=use_curl_fallback)
    boards = client.get_board_snapshot(board_type=board_type, limit=board_limit)
    histories = client.get_many_klines(
        boards["secid"].tolist(),
        history_days=config.board_history_days,
        max_workers=workers,
        cache_dir=cache_dir,
    )
    benchmark_histories = {
        key: client.get_kline(
            secid,
            history_days=config.board_history_days,
            cache_dir=cache_dir,
        )
        for key, secid in config.benchmark_etfs.items()
    }
    benchmark_quotes = client.get_quote_snapshot(list(config.benchmark_etfs.values()))
    etf_snapshot = client.get_quote_snapshot(list(config.display_etfs.values()))
    market_snapshot = client.get_market_snapshot()
    return DatasetBundle(
        boards=boards,
        histories=histories,
        benchmark_histories=benchmark_histories,
        benchmark_quotes=benchmark_quotes,
        market_snapshot=market_snapshot,
        etf_snapshot=etf_snapshot,
        data_mode="live",
    )


def load_sample_dataset(
    *,
    board_count: int = 18,
    history_days: int = 260,
) -> DatasetBundle:
    rng = np.random.default_rng(42)
    board_names = [
        "储能",
        "半导体",
        "军工",
        "煤炭",
        "证券",
        "创新药",
        "风电整机",
        "红利国企",
        "消费电子",
        "算力",
        "黄金",
        "家电",
        "有色金属",
        "游戏",
        "机器人",
        "AI 应用",
        "公用事业",
        "汽车零部件",
    ][:board_count]
    dates = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=history_days)

    benchmark_histories = {
        "hs300": _make_history(dates, start=3.2, drift=0.0006, vol=0.012, rng=rng),
        "chinext": _make_history(dates, start=2.2, drift=0.0008, vol=0.018, rng=rng),
        "csi1000": _make_history(dates, start=1.9, drift=0.0007, vol=0.019, rng=rng),
    }

    boards = []
    histories: dict[str, pd.DataFrame] = {}
    for idx, name in enumerate(board_names):
        secid = f"90.BK{1300 + idx}"
        start = 500 + idx * 25
        drift = 0.0003 + (idx % 5) * 0.00025
        vol = 0.015 + (idx % 4) * 0.005
        history = _make_history(dates, start=start, drift=drift, vol=vol, rng=rng)
        histories[secid] = history
        close = history["close"].iloc[-1]
        ret_1d = history["close"].pct_change().iloc[-1] * 100
        up_count = int(rng.integers(5, 35))
        down_count = int(rng.integers(2, 22))
        boards.append(
            {
                "board_code": secid.split(".")[1],
                "board_name": name,
                "secid": secid,
                "last_price": round(close, 2),
                "change_pct": round(ret_1d, 2),
                "main_net_inflow": float(rng.normal(1.5e8, 2.2e8)),
                "main_net_inflow_ratio": float(rng.normal(1.8, 2.1)),
                "up_count": up_count,
                "down_count": down_count,
                "leader_name": f"{name}龙头",
                "leader_change_pct": round(ret_1d + rng.normal(1.2, 3.0), 2),
                "board_type": "industry",
            }
        )

    benchmark_quotes = pd.DataFrame(
        [
            {
                "secid": "1.510300",
                "code": "510300",
                "name": "沪深300ETF华泰柏瑞",
                "last_price": benchmark_histories["hs300"]["close"].iloc[-1],
                "change_pct": benchmark_histories["hs300"]["close"].pct_change().iloc[-1]
                * 100,
            },
            {
                "secid": "0.159915",
                "code": "159915",
                "name": "创业板ETF",
                "last_price": benchmark_histories["chinext"]["close"].iloc[-1],
                "change_pct": benchmark_histories["chinext"]["close"].pct_change().iloc[-1]
                * 100,
            },
            {
                "secid": "0.159845",
                "code": "159845",
                "name": "中证1000ETF",
                "last_price": benchmark_histories["csi1000"]["close"].iloc[-1],
                "change_pct": benchmark_histories["csi1000"]["close"].pct_change().iloc[-1]
                * 100,
            },
        ]
    )

    etf_snapshot = pd.DataFrame(
        [
            {
                "secid": "1.510300",
                "code": "510300",
                "name": "沪深300ETF华泰柏瑞",
                "last_price": 4.69,
                "change_pct": -0.36,
            },
            {
                "secid": "0.159915",
                "code": "159915",
                "name": "创业板ETF",
                "last_price": 3.31,
                "change_pct": -0.81,
            },
            {
                "secid": "1.512760",
                "code": "512760",
                "name": "芯片ETF",
                "last_price": 0.98,
                "change_pct": 1.54,
            },
            {
                "secid": "1.512880",
                "code": "512880",
                "name": "证券ETF",
                "last_price": 0.87,
                "change_pct": 0.91,
            },
        ]
    )

    market_snapshot = pd.DataFrame(
        {
            "code": [f"{300000 + i}" for i in range(2000)],
            "name": [f"样本股票{i}" for i in range(2000)],
            "last_price": rng.uniform(5, 120, size=2000),
            "change_pct": rng.normal(0.12, 1.8, size=2000),
            "change_abs": rng.normal(0, 0.8, size=2000),
            "volume": rng.uniform(1e4, 1e7, size=2000),
            "amount": rng.uniform(5e7, 8e9, size=2000),
        }
    )

    return DatasetBundle(
        boards=pd.DataFrame(boards),
        histories=histories,
        benchmark_histories=benchmark_histories,
        benchmark_quotes=benchmark_quotes,
        market_snapshot=market_snapshot,
        etf_snapshot=etf_snapshot,
        data_mode="sample",
    )


def _make_history(
    dates: pd.DatetimeIndex,
    *,
    start: float,
    drift: float,
    vol: float,
    rng: np.random.Generator,
) -> pd.DataFrame:
    returns = rng.normal(drift, vol, size=len(dates))
    close = start * np.exp(np.cumsum(returns))
    open_ = close * (1 + rng.normal(0.0, 0.004, size=len(dates)))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0.01, 0.006, len(dates))))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0.01, 0.006, len(dates))))
    amount = rng.uniform(2e8, 6e9, size=len(dates))
    volume = amount / np.maximum(close, 1.0)
    amplitude = (high - low) / np.maximum(close, 1.0) * 100
    return pd.DataFrame(
        {
            "date": dates,
            "open": open_,
            "close": close,
            "high": high,
            "low": low,
            "volume": volume,
            "amount": amount,
            "amplitude_pct": amplitude,
        }
    )
