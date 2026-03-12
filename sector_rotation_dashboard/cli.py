from __future__ import annotations

import argparse
from pathlib import Path

from .analytics import apply_regime_adjustment, build_score_frame, classify_market_regime, summarize_market
from .data import DataProviderError, load_live_dataset, load_sample_dataset
from .report import render_report


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build an A-share sector rotation HTML report.")
    parser.add_argument("--data-mode", choices=["sample", "live"], default="sample")
    parser.add_argument("--board-type", choices=["industry", "concept"], default="industry")
    parser.add_argument("--board-limit", type=int, default=None)
    parser.add_argument("--top-n", type=int, default=10)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--output-dir", default="outputs/latest")
    parser.add_argument("--cache-dir", default=".cache/eastmoney")
    parser.add_argument("--no-curl-fallback", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        if args.data_mode == "live":
            bundle = load_live_dataset(
                board_type=args.board_type,
                board_limit=args.board_limit,
                workers=args.workers,
                use_curl_fallback=not args.no_curl_fallback,
                cache_dir=args.cache_dir,
            )
        else:
            bundle = load_sample_dataset(board_count=args.board_limit or 18)
    except DataProviderError as exc:
        raise SystemExit(
            "Live data fetch failed. Check outbound network access to Eastmoney "
            f"or rerun with --data-mode sample.\nDetails: {exc}"
        ) from exc

    benchmark = bundle.benchmark_histories["hs300"]
    score_frame = build_score_frame(bundle.boards, bundle.histories, benchmark)
    regime = classify_market_regime(bundle.market_snapshot, bundle.benchmark_quotes)
    scored = apply_regime_adjustment(score_frame, regime)
    market_summary = summarize_market(bundle.market_snapshot, bundle.benchmark_quotes)
    report_path = render_report(
        output_dir=Path(args.output_dir),
        scored_boards=scored,
        market_summary=market_summary,
        regime_label=regime.label,
        regime_summary=regime.summary,
        etf_snapshot=bundle.etf_snapshot,
        data_mode=bundle.data_mode,
        top_n=args.top_n,
    )
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
