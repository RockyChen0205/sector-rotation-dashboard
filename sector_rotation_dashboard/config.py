from __future__ import annotations

from dataclasses import dataclass, field


@dataclass(frozen=True)
class AppConfig:
    board_fs_map: dict[str, str] = field(
        default_factory=lambda: {
            "industry": "m:90+t:2",
            "concept": "m:90+t:3",
        }
    )
    benchmark_etfs: dict[str, str] = field(
        default_factory=lambda: {
            "hs300": "1.510300",
            "chinext": "0.159915",
            "csi1000": "0.159845",
        }
    )
    display_etfs: dict[str, str] = field(
        default_factory=lambda: {
            "沪深300ETF": "1.510300",
            "上证50ETF": "1.510050",
            "创业板ETF": "0.159915",
            "中证1000ETF": "0.159845",
            "科创50ETF": "1.588000",
            "证券ETF": "1.512880",
            "芯片ETF": "1.512760",
            "新能源ETF": "1.516160",
            "红利ETF": "1.515180",
            "消费ETF": "0.159928",
        }
    )
    user_agent: str = (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/122.0 Safari/537.36"
    )
    request_timeout: int = 20
    board_history_days: int = 320
    default_workers: int = 8
