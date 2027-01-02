"""The League Summary attempts/accuracy split must add up to the ratings."""
import math
import sys
import unittest
from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.calculations import (
    _compute_team_period_stats,
    compute_attempts_accuracy,
    compute_league_aggregates,
    compute_league_summary_averages,
)

PARTS = [f"{k}_{s}_{m}" for s in ("off", "def") for k in ("p2", "p3", "ft") for m in ("att", "acc")]


def _box(fgm, fga, fg3m, fg3a, ftm, fta, poss):
    return {
        "fgm": fgm, "fga": fga, "fg3m": fg3m, "fg3a": fg3a, "ftm": ftm, "fta": fta,
        "oreb": 10, "dreb": 30, "tov": 14, "pts": 2 * fgm + fg3m + ftm, "actual_poss": poss,
    }


GAMES = [
    ("2026-10-20", "AAA", _box(42, 88, 12, 30, 18, 22, 99), "BBB", _box(38, 90, 15, 44, 11, 17, 100)),
    ("2026-10-22", "BBB", _box(40, 85, 16, 41, 20, 28, 97), "CCC", _box(36, 86, 9, 31, 25, 29, 96)),
    ("2026-10-24", "CCC", _box(45, 92, 10, 28, 15, 20, 101), "AAA", _box(39, 87, 11, 33, 17, 19, 101)),
    ("2026-10-26", "AAA", _box(37, 84, 8, 27, 24, 31, 95), "CCC", _box(41, 89, 13, 36, 12, 15, 94)),
]


def _frame(games):
    rows = []
    for number, (day, team_a, box_a, team_b, box_b) in enumerate(games):
        for team, box, opponent, opp_box in ((team_a, box_a, team_b, box_b), (team_b, box_b, team_a, box_a)):
            rows.append({
                "game_id": f"00226{number:05d}", "game_date": pd.Timestamp(day), "game_type": "regular_season",
                "team": team, "opponent": opponent, **box, **{f"opp_{key}": value for key, value in opp_box.items()},
            })
    return pd.DataFrame(rows)


def _aggregate(games, last_n_games=None):
    return compute_league_aggregates(_frame(games), None, None, last_n_games=last_n_games)


class AttemptsAccuracyTests(unittest.TestCase):
    def test_parts_add_up_to_ratings(self):
        for last_n in (None, 1):  # with last N games, offense and defense have different averages
            stats = _aggregate(GAMES, last_n)
            teams, league = compute_attempts_accuracy(stats)
            for _, row in stats.iterrows():
                points, actual = teams[row["team"]]["points"], teams[row["team"]]["actual"]
                offense = row["pts"] / row["actual_poss"] * 100
                defense = row["opp_pts"] / row["opp_actual_poss"] * 100
                self.assertAlmostEqual(sum(points[key] for key in PARTS), offense - defense, places=4)
                self.assertAlmostEqual(points["net"], offense - defense, places=4)
                self.assertAlmostEqual(points["off"], offense - league["off"], places=4)
                self.assertAlmostEqual(points["def"], league["def"] - defense, places=4)
                self.assertAlmostEqual(actual["off"], offense, places=4)
                self.assertAlmostEqual(actual["def"], defense, places=4)
                self.assertAlmostEqual(actual["p3_off_acc"], row["fg3m"] / row["fg3a"] * 100, places=4)

    def test_known_values(self):
        # One game, 100 possessions each. League: 40 threes per 100 at 35% = 1.05 points each.
        games = [("2026-10-20", "AAA", _box(40, 90, 20, 50, 10, 10, 100), "BBB", _box(40, 90, 8, 30, 10, 10, 100))]
        teams, league = compute_attempts_accuracy(_aggregate(games))
        self.assertAlmostEqual(league["p3_off_att"], 40.0)
        self.assertAlmostEqual(league["p3_off_acc"], 35.0)
        shooter = teams["AAA"]["points"]
        self.assertAlmostEqual(shooter["p3_off_att"], 10 * 1.05)
        self.assertAlmostEqual(shooter["p3_off_acc"], 60 - 50 * 1.05)
        # Its opponent took few threes and missed them, so both defense values are good.
        self.assertAlmostEqual(shooter["p3_def_att"], 10 * 1.05)
        self.assertAlmostEqual(shooter["p3_def_acc"], 30 * 1.05 - 24)
        self.assertAlmostEqual(teams["BBB"]["points"]["p3_def_att"], -10 * 1.05)

    def test_zero_attempts_and_empty_input_stay_finite(self):
        # Clutch data can have no free throws. A NaN would break the whole JSON response.
        games = [("2026-10-20", "AAA", _box(2, 5, 0, 0, 0, 0, 5), "BBB", _box(1, 4, 0, 0, 0, 0, 0))]
        teams, league = compute_attempts_accuracy(_aggregate(games))
        values = list(league.values()) + [v for t in teams.values() for group in t.values() for v in group.values()]
        self.assertTrue(all(math.isfinite(value) for value in values))
        self.assertEqual(compute_attempts_accuracy(pd.DataFrame()), ({}, {}))

    def test_net_rating_is_rounded_after_subtracting(self):
        # 108/97 = 111.34 (shown 111.3), 100/96 = 104.17 (shown 104.2)
        box_a, box_b = _box(45, 90, 10, 30, 8, 10, 97), _box(40, 90, 10, 30, 10, 12, 96)
        frame = _frame([("2026-10-20", "AAA", box_a, "BBB", box_b)])
        stats = compute_league_aggregates(frame, None, None).set_index("team")
        self.assertAlmostEqual(stats.loc["AAA", "off_rating"], 111.3)
        self.assertAlmostEqual(stats.loc["AAA", "def_rating"], 104.2)
        self.assertAlmostEqual(stats.loc["AAA", "net_rating"], 7.2)  # 7.18, not 7.1
        self.assertAlmostEqual(stats.loc["BBB", "net_rating"], -7.2)
        period = _compute_team_period_stats(frame[frame["team"] == "AAA"])
        self.assertAlmostEqual(period["net_rating"], 7.2)
        league = compute_league_summary_averages(frame, stats.reset_index(), None, None)
        self.assertAlmostEqual(league["net_rating"], 0.0)


if __name__ == "__main__":
    unittest.main()
