"""Tests for the check that every final game on the NBA schedule is in our data."""
import asyncio
import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from admin import cli as admin_cli  # noqa: E402
from services import data_loader  # noqa: E402


def _schedule_row(gid, date="12/30/2026 00:00:00", status=3, home=("BOS", 110), road=("NYK", 100), **extra):
    return {"gameId": gid, "gameDate": date, "gameStatus": status,
            "gameStatusText": "Final/OT" if status == 3 else "7:00 pm ET", "ifNecessary": False,
            "homeTeam_teamTricode": home[0], "homeTeam_score": home[1],
            "awayTeam_teamTricode": road[0], "awayTeam_score": road[1], **extra}


def _schedule(*rows):
    endpoint = mock.Mock()
    endpoint.return_value.get_data_frames.return_value = [pd.DataFrame(list(rows))]
    with mock.patch.object(admin_cli.scheduleleaguev2, "ScheduleLeagueV2", endpoint):
        return admin_cli._fetch_schedule_games("2026-27")


def _log(*rows):
    cols = ["game_id", "team_abbreviation_home", "team_abbreviation_road", "pts_home", "pts_road"]
    return pd.DataFrame(list(rows), columns=cols).set_index("game_id")


class ScheduleCompareTests(unittest.TestCase):
    def compare(self, schedule_rows, log_rows):
        return admin_cli._compare_with_schedule(_schedule(*schedule_rows), _log(*log_rows), "2026-12-31")

    def test_final_game_not_in_log_is_missing(self):
        missing, not_final, wrong = self.compare(
            [_schedule_row("0022600001"), _schedule_row("0022600002")],
            [("0022600001", "BOS", "NYK", 110, 100)])
        self.assertEqual([g["game_id"] for g in missing], ["0022600002"])
        self.assertTrue(missing[0]["is_overtime"])
        self.assertEqual((not_final, wrong), ([], {}))

    def test_today_future_preseason_and_all_star_games_are_ignored(self):
        result = self.compare([
            _schedule_row("0022600003", date="12/31/2026 00:00:00"),
            _schedule_row("0022600004", date="01/02/2027 00:00:00", status=1),
            _schedule_row("0012600005"), _schedule_row("0032600001")], [])
        self.assertEqual(result, ([], [], {}))

    def test_past_game_that_is_not_final_is_reported_unless_it_was_optional(self):
        _, not_final, _ = self.compare([
            _schedule_row("0022600006", status=1),
            _schedule_row("0042600107", status=1, ifNecessary=True)], [])
        self.assertEqual([g["game_id"] for g in not_final], ["0022600006"])

    def test_scores_are_compared_by_team(self):
        _, _, wrong = self.compare(
            [_schedule_row("0062600001"), _schedule_row("0022600007")],
            [("0062600001", "NYK", "BOS", 100, 110),  # home and road swapped: fine
             ("0022600007", "BOS", "NYK", 108, 100)])
        self.assertEqual(list(wrong), ["0022600007"])

    def test_unreadable_or_empty_schedule_is_none(self):
        with mock.patch.object(admin_cli.time, "sleep"):
            self.assertIsNone(_schedule())
            with mock.patch.object(admin_cli.scheduleleaguev2, "ScheduleLeagueV2", side_effect=OSError("no net")):
                self.assertIsNone(admin_cli._fetch_schedule_games("2026-27"))


class GamesListTests(unittest.TestCase):
    MISSING = {"game_id": "0022600002", "date": "2026-12-30", "home_team": "BOS", "road_team": "NYK",
               "home_pts": 110, "road_pts": 100, "game_type": "regular_season", "is_overtime": False}

    def games(self, missing, scope="all"):
        season = pd.DataFrame([{
            "game_id": g, "game_date": pd.Timestamp(d), "home_away": "home", "team": "LAL", "opponent": "SAC",
            "pts": 99, "opp_pts": 98, "game_type": "regular_season"}
            for g, d in (("0022600001", "2026-12-29"), ("0022600009", "2026-12-31"))])

        async def value(result):
            return result
        with mock.patch.object(data_loader, "get_normalized_season_data", lambda *a, **k: value(season)), \
                mock.patch.object(data_loader, "load_linescores", lambda *a: value(None)), \
                mock.patch.object(data_loader, "load_advanced_stats", lambda *a: value(None)), \
                mock.patch.object(data_loader, "load_game_warnings",
                                  lambda *a: value({"games": {}, "missing_games": missing})):
            return asyncio.run(data_loader.get_games_list("2026-27", scope))

    def test_missing_game_is_listed_in_date_order_with_a_message(self):
        games = self.games([self.MISSING])
        self.assertEqual([g["game_id"] for g in games], ["0022600009", "0022600002", "0022600001"])
        self.assertTrue(games[1]["data_incomplete"] and games[1]["data_missing"])
        self.assertEqual(games[1]["data_warning"], data_loader.MISSING_GAME_MESSAGE)

    def test_missing_game_is_not_listed_twice_or_in_other_scopes(self):
        self.assertEqual(len(self.games([{**self.MISSING, "game_id": "0022600001"}])), 2)
        self.assertEqual(len(self.games([self.MISSING], "clutch")), 2)


if __name__ == "__main__":
    unittest.main()
