from __future__ import annotations

import unittest

from sector_rotation_dashboard.analytics import (
    apply_regime_adjustment,
    build_score_frame,
    classify_market_regime,
    summarize_market,
)
from sector_rotation_dashboard.data import load_sample_dataset


class AnalyticsTests(unittest.TestCase):
    def test_build_score_frame_and_labels(self) -> None:
        bundle = load_sample_dataset(board_count=10)
        frame = build_score_frame(
            bundle.boards,
            bundle.histories,
            bundle.benchmark_histories["hs300"],
        )
        self.assertFalse(frame.empty)
        self.assertTrue(
            {"rotation_score", "trend_score", "flow_score", "breadth_score"}.issubset(frame.columns)
        )

        regime = classify_market_regime(bundle.market_snapshot, bundle.benchmark_quotes)
        adjusted = apply_regime_adjustment(frame, regime)
        self.assertIn("final_score", adjusted.columns)
        self.assertTrue(adjusted["final_score"].between(0, 1).all())
        self.assertTrue(adjusted["label"].isin(["轮动进行中", "进入观察", "过热谨慎", "中性"]).all())

    def test_classify_market_regime_index_up_stock_down(self) -> None:
        bundle = load_sample_dataset(board_count=8)
        bundle.market_snapshot["change_pct"] = -0.25
        bundle.market_snapshot.loc[:600, "change_pct"] = 0.6
        bundle.benchmark_quotes.loc[bundle.benchmark_quotes["code"] == "510300", "change_pct"] = 1.2
        bundle.benchmark_quotes.loc[bundle.benchmark_quotes["code"] == "159915", "change_pct"] = -0.8
        bundle.benchmark_quotes.loc[bundle.benchmark_quotes["code"] == "159845", "change_pct"] = -0.6

        regime = classify_market_regime(bundle.market_snapshot, bundle.benchmark_quotes)
        self.assertEqual(regime.code, "index_up_stock_down")

    def test_summarize_market_outputs_expected_keys(self) -> None:
        bundle = load_sample_dataset(board_count=6)
        summary = summarize_market(bundle.market_snapshot, bundle.benchmark_quotes)
        self.assertIn("median_return_pct", summary)
        self.assertIn("total_turnover_billion", summary)


if __name__ == "__main__":
    unittest.main()
