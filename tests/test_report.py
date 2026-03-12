from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from sector_rotation_dashboard.analytics import (
    apply_regime_adjustment,
    build_score_frame,
    classify_market_regime,
    summarize_market,
)
from sector_rotation_dashboard.data import load_sample_dataset
from sector_rotation_dashboard.report import render_report


class ReportTests(unittest.TestCase):
    def test_render_report_creates_html(self) -> None:
        bundle = load_sample_dataset(board_count=8)
        frame = build_score_frame(
            bundle.boards,
            bundle.histories,
            bundle.benchmark_histories["hs300"],
        )
        regime = classify_market_regime(bundle.market_snapshot, bundle.benchmark_quotes)
        scored = apply_regime_adjustment(frame, regime)
        summary = summarize_market(bundle.market_snapshot, bundle.benchmark_quotes)

        with tempfile.TemporaryDirectory() as tmp_dir:
            report_path = render_report(
                output_dir=Path(tmp_dir),
                scored_boards=scored,
                market_summary=summary,
                regime_label=regime.label,
                regime_summary=regime.summary,
                etf_snapshot=bundle.etf_snapshot,
                data_mode=bundle.data_mode,
            )

            self.assertTrue(report_path.exists())
            self.assertIn("A股板块轮动研究看板", report_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    unittest.main()
