"""Tests for recording games a run could not finish (automatic retry trigger)."""
import os
import sys
import tempfile
import unittest
from datetime import datetime, timedelta
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from admin import cli as admin_cli  # noqa: E402
from test_pbp_cdn_repair import NEW_GAME, STD_GAME, _frame, _meta  # noqa: E402

YESTERDAY_GAME = "0022500010"
TODAY_GAME = "0022500011"


class IncompleteGamesFileTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.tmp.name)
        self.record_file = self.tmp_path / "incomplete_games.tsv"
        self.record_file.write_text("")
        env = mock.patch.dict(os.environ, {admin_cli.INCOMPLETE_GAMES_FILE_ENV: str(self.record_file)})
        env.start()
        self.addCleanup(env.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def _lines(self):
        return [line.split("\t") for line in self.record_file.read_text().splitlines()]

    def test_no_file_set_records_nothing(self):
        with mock.patch.dict(os.environ, {admin_cli.INCOMPLETE_GAMES_FILE_ENV: ""}):
            admin_cli._record_incomplete_game("pbp", NEW_GAME, "x")
        self.assertEqual(self._lines(), [])

    def _run_pbp(self, fetch_result, fetch_error=""):
        out_dir = self.tmp_path / "repo" / "PBPdata" / "nbastatsv3" / "regular"
        out_dir.mkdir(parents=True)
        out_path = out_dir / "nbastatsv3_2025.parquet"
        admin_cli._write_pbp_table(_frame(STD_GAME, ["period", "Made Shot", "Free Throw"], (3, 0)), out_path)
        today = datetime.now().strftime("%Y-%m-%d")
        meta = {STD_GAME: _meta(3, 0), NEW_GAME: dict(_meta(4, 2), GAME_DATE=today)}

        def fake_fetch(gid, module, timeout, retries, allow_cdn_fallback=True):
            return gid, fetch_result, "nba_api", fetch_error

        with mock.patch.object(admin_cli, "_build_game_metadata_from_local_gamelog", return_value=meta), \
                mock.patch.object(admin_cli, "_fetch_single_game_pbp", side_effect=fake_fetch):
            return admin_cli._update_pbp_for_season_type(
                season="2025-26", repo_dir=self.tmp_path / "repo", season_type="regular", backup_existing=False)

    def test_pending_pbp_is_recorded(self):
        self._run_pbp(_frame(NEW_GAME, ["period", "Made Shot"], (2, 2)))
        lines = self._lines()
        self.assertEqual(len(lines), 1)
        self.assertEqual(lines[0][:2], ["pbp", NEW_GAME])
        self.assertIn("max score 2-2", lines[0][2])

    def test_failed_pbp_fetch_is_recorded(self):
        rc = self._run_pbp(None, fetch_error="timeout\nafter 12s")
        self.assertEqual(rc, 0)  # one failed game must not stop the steps for other games
        lines = self._lines()
        self.assertEqual(lines, [["pbp", NEW_GAME, "fetch failed: timeout after 12s"]])

    def test_complete_pbp_records_nothing(self):
        self._run_pbp(_frame(NEW_GAME, ["period", "Made Shot", "Made Shot"], (4, 2)))
        self.assertEqual(self._lines(), [])

    def test_held_back_game_recorded_only_if_from_earlier_day(self):
        now = datetime.now()
        today = now.strftime("%Y-%m-%d")
        yesterday = (now - timedelta(days=1)).strftime("%Y-%m-%d")
        fresh = pd.DataFrame([
            {"game_id": YESTERDAY_GAME, "game_date": yesterday, "team_abbreviation_road": "A",
             "team_abbreviation_home": "B", "team_id_home": 1, "team_id_road": 2, "pts_home": 100, "pts_road": 90},
            {"game_id": TODAY_GAME, "game_date": today, "team_abbreviation_road": "C",
             "team_abbreviation_home": "D", "team_id_home": 3, "team_id_road": 4, "pts_home": 50, "pts_road": 40},
        ])

        def scoreboard(game_date):
            gid = YESTERDAY_GAME if game_date == yesterday else TODAY_GAME
            return {gid: {"status": 2, "status_text": "Q4", "scores": {}}}

        with mock.patch.object(admin_cli, "_fetch_scoreboard_games", side_effect=scoreboard):
            kept = admin_cli._hold_back_unfinished_games(fresh, existing_ids=set())
        self.assertTrue(kept.empty)
        lines = self._lines()
        self.assertEqual([line[:2] for line in lines], [["game_log", YESTERDAY_GAME]])


if __name__ == "__main__":
    unittest.main()
