"""Tests for the league average that Game Analysis contributions are measured from."""

import sys
import unittest
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).parent / "admin"))

from generate_contributions import (  # noqa: E402
    BASELINE_PRIOR_TEAM_GAMES,
    compute_baseline_averages,
)


def rows(season, count, oreb, pace=100.0):
    return pd.DataFrame({
        "_season_tag": [season] * count,
        "EFG_PCT": [0.54] * count,
        "BH": [0.86] * count,
        "OREB_PCT": [oreb] * count,
        "FT_RATE": [0.20] * count,
        "OFF_RATING": [114.0] * count,
        "PACE": [pace] * count,
    })


class BaselineBlendTests(unittest.TestCase):
    def test_opening_night_uses_last_season_only(self):
        training = pd.concat([rows("2024-25", 500, 0.20), rows("2025-26", 500, 0.26)])
        avgs = compute_baseline_averages(training, "2026-27")
        self.assertAlmostEqual(avgs["OREB_PCT"], 0.26)

    def test_equal_weight_when_this_season_reaches_the_prior_weight(self):
        training = pd.concat([
            rows("2019-20", 2000, 0.10),
            rows("2025-26", 2600, 0.24, pace=98.0),
            rows("2026-27", BASELINE_PRIOR_TEAM_GAMES, 0.28, pace=102.0),
        ])
        avgs = compute_baseline_averages(training, "2026-27")
        self.assertAlmostEqual(avgs["OREB_PCT"], 0.26)
        self.assertAlmostEqual(avgs["PACE"], 100.0)

    def test_a_few_odd_games_barely_move_it(self):
        training = pd.concat([rows("2025-26", 2600, 0.26), rows("2026-27", 6, 0.40)])
        avgs = compute_baseline_averages(training, "2026-27")
        self.assertLess(abs(avgs["OREB_PCT"] - 0.26), 0.003)

    def test_first_season_uses_its_own_average(self):
        avgs = compute_baseline_averages(rows("2000-01", 100, 0.28), "2000-01")
        self.assertAlmostEqual(avgs["OREB_PCT"], 0.28)

    def test_metric_missing_from_last_season_uses_this_season(self):
        last = rows("2025-26", 2600, 0.26)
        last["PACE"] = pd.NA
        training = pd.concat([last, rows("2026-27", 10, 0.26, pace=101.0)])
        self.assertAlmostEqual(compute_baseline_averages(training, "2026-27")["PACE"], 101.0)


if __name__ == "__main__":
    unittest.main()
