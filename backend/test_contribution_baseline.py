"""Contributions must use the same team values and league averages as League Summary."""
import sys
import unittest
from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from services.calculations import (
    CONTRIBUTION_ALL_FACTORS,
    compute_contribution_analysis,
    compute_league_summary_averages,
    compute_league_aggregates,
    compute_league_top_contributors,
)

COEFFICIENTS = {"shooting": 150.0, "ball_handling": 120.0, "orebounding": 55.0, "free_throws": 25.0}
LEAGUE_SUMMARY_KEYS = {
    "shooting": "efg_pct",
    "ball_handling": "ball_handling",
    "orebounding": "oreb_pct",
    "free_throws": "ft_rate",
}


def _box(fgm, fg3m, ftm, oreb, dreb, tov):
    return {
        "fgm": fgm, "fga": 90, "fg3m": fg3m, "fg3a": 35, "ftm": ftm, "fta": 25,
        "oreb": oreb, "dreb": dreb, "tov": tov, "pts": 2 * fgm + fg3m + ftm,
    }


# Offensive rebounding is high for every team, as in 2026-27. The stored
# multi-season average (20%) is far below the average of these games.
BOXES = {
    "AAA": _box(42, 12, 18, 12, 32, 13),
    "BBB": _box(40, 14, 20, 15, 30, 15),
    "CCC": _box(38, 10, 16, 17, 34, 12),
}
GAMES = [
    ("0022600001", "2026-10-20", "AAA", "BBB", "regular_season"),
    ("0022600002", "2026-10-22", "BBB", "CCC", "regular_season"),
    ("0022600003", "2026-10-24", "CCC", "AAA", "regular_season"),
    ("0022600004", "2026-11-20", "AAA", "CCC", "regular_season"),
    ("0042600001", "2027-04-20", "BBB", "AAA", "playoffs"),
]


def _factor_items(team, opp):
    values = [
        (team["fgm"] + 0.5 * team["fg3m"]) / team["fga"] * 100,
        100 - team["tov"],
        team["oreb"] / (team["oreb"] + opp["dreb"]) * 100,
        team["ftm"] / team["fga"] * 100,
    ]
    # The stored contribution is deliberately wrong: it must not be used.
    return [{"value": value, "contribution": 99.0} for value in values]


def _fixture():
    rows, games = [], []
    for game_id, date, home, road, game_type in GAMES:
        for team, opp, side in ((home, road, "home"), (road, home, "road")):
            row = {
                "game_id": game_id, "game_date": pd.Timestamp(date), "game_type": game_type,
                "team": team, "opponent": opp, "home_away": side,
                "actual_poss": 100.0, "opp_actual_poss": 100.0,
            }
            row.update(BOXES[team])
            row.update({f"opp_{key}": value for key, value in BOXES[opp].items()})
            row["wl"] = "W" if row["pts"] > row["opp_pts"] else "L"
            rows.append(row)
        games.append({
            "game_id": game_id,
            "factors": {
                "home": _factor_items(BOXES[home], BOXES[road]),
                "road": _factor_items(BOXES[road], BOXES[home]),
            },
            "model": {
                "coefficients": COEFFICIENTS,
                "league_averages": {"efg": 50.0, "ball_handling": 86.0, "oreb": 20.0, "ft_rate": 20.0},
            },
        })
    return pd.DataFrame(rows), {"games": games}


class ContributionBaselineTest(unittest.TestCase):
    def setUp(self):
        self.df, self.contributions = _fixture()

    def _analyze(self, team, **kwargs):
        return compute_contribution_analysis(
            self.df[self.df["team"] == team], self.df, self.contributions, **kwargs
        )

    def test_baseline_matches_league_summary(self):
        windows = [
            {},
            {"exclude_playoffs": True},
            {"last_n_games": 2},
            {"start_date": "2026-10-20", "end_date": "2026-10-24"},
        ]
        for window in windows:
            args = {"start_date": None, "end_date": None, **window}
            summary = compute_league_summary_averages(
                self.df, compute_league_aggregates(self.df, **args).assign(sos=0.0, off_sos=0.0, def_sos=0.0), **args
            )
            for source in (
                self._analyze("AAA", **window)["league_averages"],
                compute_league_top_contributors(self.df, self.contributions, **window)["league_averages"],
            ):
                for factor, key in LEAGUE_SUMMARY_KEYS.items():
                    with self.subTest(window=window, factor=factor):
                        midpoint = (summary[key] + summary[f"opp_{key}"]) / 2
                        self.assertAlmostEqual(source[factor], midpoint, delta=0.06)
                        self.assertEqual(source[factor], source[f"opp_{factor}"])

    def test_sign_agrees_with_league_average(self):
        for team in BOXES:
            result = self._analyze(team)
            for factor in CONTRIBUTION_ALL_FACTORS:
                advantage = result["factor_values"][factor] - result["league_averages"][factor]
                if factor.startswith("opp_"):
                    advantage = -advantage
                if abs(advantage) > 0.05:
                    with self.subTest(team=team, factor=factor):
                        self.assertGreater(advantage * result["contributions"][factor], 0)

    def test_contribution_is_coefficient_times_difference(self):
        result = self._analyze("AAA")
        for factor in ("orebounding", "opp_orebounding"):
            sign = -1 if factor.startswith("opp_") else 1
            expected = sign * 0.55 * (result["factor_values"][factor] - result["league_averages"][factor])
            self.assertAlmostEqual(result["contributions"][factor], expected, delta=0.02)

    def test_predicted_net_rating_does_not_depend_on_baseline(self):
        result = self._analyze("AAA", last_n_games=2)
        values = result["factor_values"]
        expected = sum(
            coef / 100 * (values[factor] - values[f"opp_{factor}"]) for factor, coef in COEFFICIENTS.items()
        )
        self.assertAlmostEqual(result["predicted_net_rating"], expected, delta=0.1)

    def test_league_total_of_each_factor_is_near_zero(self):
        results = [self._analyze(team) for team in BOXES]
        for factor in CONTRIBUTION_ALL_FACTORS:
            total = sum(r["contributions"][factor] * r["games_analyzed"] for r in results)
            games = sum(r["games_analyzed"] for r in results)
            with self.subTest(factor=factor):
                self.assertAlmostEqual(total / games, 0, delta=0.1)

    def test_top_contributors_match_contribution_analysis(self):
        top = compute_league_top_contributors(self.df, self.contributions, last_n_games=2, top_n=50)
        by_team = {team: self._analyze(team, last_n_games=2)["contributions"] for team in BOXES}
        items = top["top_positive"] + top["top_negative"]
        self.assertTrue(items)
        for item in items:
            self.assertEqual(item["contribution"], by_team[item["team"]][item["factor"]])

    def test_top_contributor_values_match_contribution_analysis(self):
        top = compute_league_top_contributors(self.df, self.contributions, top_n=50)
        for item in top["top_positive"] + top["top_negative"]:
            values = self._analyze(item["team"])["factor_values"]
            self.assertAlmostEqual(item["value"], values[item["factor"]], delta=0.06)

    def test_league_games_counts_each_game_once(self):
        self.assertEqual(self._analyze("AAA")["league_games"], 5)
        self.assertEqual(self._analyze("AAA", exclude_playoffs=True)["league_games"], 4)
        top = compute_league_top_contributors(self.df, self.contributions, exclude_playoffs=True)
        self.assertEqual(top["league_games"], 4)


class ClutchSampleTest(unittest.TestCase):
    """Clutch games are tiny and can have no chances for a factor."""

    def setUp(self):
        self.df, self.contributions = _fixture()
        # AAA's first game: 1 of 1 shooting, and no rebound chance for either team.
        small = {
            "fgm": 1, "fga": 1, "fg3m": 0, "fg3a": 0, "ftm": 0, "fta": 0, "oreb": 0, "dreb": 0, "tov": 0,
            "pts": 2, "actual_poss": 1.0,
        }
        self._set_game("0022600001", {**small, **{f"opp_{k}": v for k, v in small.items() if k != "actual_poss"},
                                      "opp_actual_poss": 1.0})

    def _set_game(self, game_id, values):
        for column, value in values.items():
            self.df.loc[self.df["game_id"] == game_id, column] = value

    def _analyze(self, team, **kwargs):
        return compute_contribution_analysis(
            self.df[self.df["team"] == team], self.df, self.contributions, **kwargs
        )

    def test_small_game_has_small_weight(self):
        # 1 of 1 shooting adds one shot to about 270. A per-game average would add 100% x 1/4.
        rows = self.df[self.df["team"] == "AAA"]
        expected = (rows["fgm"].sum() + 0.5 * rows["fg3m"].sum()) / rows["fga"].sum() * 100
        self.assertAlmostEqual(self._analyze("AAA")["factor_values"]["shooting"], expected, places=2)

    def test_game_without_chances_is_not_zero_percent(self):
        rows = self.df[(self.df["team"] == "AAA") & (self.df["game_id"] != "0022600001")]
        expected = rows["oreb"].sum() / (rows["oreb"].sum() + rows["opp_dreb"].sum()) * 100
        result = self._analyze("AAA")
        self.assertAlmostEqual(result["factor_values"]["orebounding"], expected, places=2)
        for item in result["top_contributors"]:
            if item["factor"] in ("orebounding", "opp_orebounding"):
                self.assertIsNone(item["trend_data"][0]["value"])
                self.assertIsNone(item["trend_data"][0]["ma_5"])
                self.assertIsNotNone(item["trend_data"][1]["value"])

    def test_game_without_contribution_record_is_counted(self):
        # Stored contributions skip clutch games in which only one team had a possession.
        before = self._analyze("AAA")
        self.contributions["games"] = self.contributions["games"][1:]
        after = self._analyze("AAA")
        self.assertEqual(after["games_analyzed"], before["games_analyzed"])
        self.assertEqual(after["contributions"], before["contributions"])

    def test_period_without_chances_has_no_contribution(self):
        result = self._analyze("AAA", start_date="2026-10-20", end_date="2026-10-22")
        self.assertEqual(result["contributions"]["orebounding"], 0.0)
        self.assertNotIn("orebounding", result["factor_values"])
        self.assertNotIn("orebounding", [item["factor"] for item in result["top_contributors"]])


if __name__ == "__main__":
    unittest.main()
