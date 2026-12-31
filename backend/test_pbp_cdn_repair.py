"""Tests for repairing stored CDN-format PBP games with PlayByPlayV3 data."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

from admin import cli as admin_cli  # noqa: E402

STD_GAME = "0022500001"
CDN_GAME = "0022500002"


def _frame(game_id: str, action_types: list[str], final: tuple[int, int]) -> pd.DataFrame:
    rows = []
    for i, action in enumerate(action_types, start=1):
        last = i == len(action_types)
        rows.append({
            "gameId": game_id,
            "actionNumber": i,
            "actionId": i,
            "period": 1,
            "clock": "PT00M00.00S",
            "actionType": action,
            "description": action,
            "scoreHome": final[0] if last else None,
            "scoreAway": final[1] if last else None,
        })
    return admin_cli._normalize_api_pbpv3_df(pd.DataFrame(rows))


def _meta(home: int, road: int) -> dict:
    return {"GAME_DATE": "2025-10-21", "MATCHUP": "A @ B", "SEASON_TYPE": "REGULAR",
            "PTS_HOME": home, "PTS_ROAD": road}


class CdnFormatDetectionTests(unittest.TestCase):
    def test_detects_only_cdn_vocabulary(self):
        df = pd.concat([
            _frame(STD_GAME, ["period", "Made Shot", "Foul"], (2, 0)),
            _frame(CDN_GAME, ["period", "2pt", "foul"], (2, 0)),
        ])
        self.assertEqual(admin_cli._cdn_format_game_ids(df), {CDN_GAME})

    def test_no_cdn_fallback_when_disabled(self):
        failing_endpoint = mock.Mock()
        failing_endpoint.PlayByPlayV3.side_effect = RuntimeError("down")
        with mock.patch.object(admin_cli, "_fetch_pbp_from_cdnnba") as cdn, \
                mock.patch.object(admin_cli.time, "sleep"):
            gid, df, source, err = admin_cli._fetch_single_game_pbp(
                STD_GAME, failing_endpoint, 1.0, 2, allow_cdn_fallback=False)
        cdn.assert_not_called()
        self.assertIsNone(df)
        self.assertIn("nba_api", err)


class CdnRepairTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        self.out_dir = self.repo / "PBPdata" / "nbastatsv3" / "regular"
        self.out_dir.mkdir(parents=True)
        self.out_path = self.out_dir / "nbastatsv3_2025.parquet"
        stored = pd.concat([
            _frame(STD_GAME, ["period", "Made Shot", "Free Throw"], (3, 0)),
            _frame(CDN_GAME, ["period", "2pt", "2pt"], (2, 2)),
        ], ignore_index=True)
        admin_cli._write_pbp_table(stored, self.out_path)
        self.meta = {STD_GAME: _meta(3, 0), CDN_GAME: _meta(2, 2)}

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, fetch_result: pd.DataFrame):
        calls = []

        def fake_fetch(gid, module, timeout, retries, allow_cdn_fallback=True):
            calls.append((gid, allow_cdn_fallback))
            return gid, fetch_result, "nba_api", ""

        with mock.patch.object(admin_cli, "_build_game_metadata_from_local_gamelog", return_value=self.meta), \
                mock.patch.object(admin_cli, "_fetch_single_game_pbp", side_effect=fake_fetch):
            rc = admin_cli._update_pbp_for_season_type(
                season="2025-26", repo_dir=self.repo, season_type="regular", backup_existing=False)
        return rc, calls, admin_cli._read_pbp_table(self.out_path)

    def test_cdn_game_replaced_by_standard_copy(self):
        rc, calls, result = self._run(_frame(CDN_GAME, ["period", "Made Shot", "Made Shot"], (2, 2)))
        self.assertEqual(rc, 0)
        self.assertEqual(calls, [(CDN_GAME, False)])
        self.assertEqual(admin_cli._cdn_format_game_ids(result), set())
        repaired = result[result.gameId == CDN_GAME]
        self.assertEqual(list(repaired.actionType), ["period", "Made Shot", "Made Shot"])
        untouched = result[result.gameId == STD_GAME]
        self.assertEqual(list(untouched.actionType), ["period", "Made Shot", "Free Throw"])

    def test_repair_accepts_stale_score_on_appended_correction(self):
        fetched = _frame(CDN_GAME, ["period", "Made Shot", "Made Shot"], (2, 2))
        stale = _frame(CDN_GAME, ["Instant Replay"], (2, 0))
        stale["actionNumber"] = 99
        stale["actionId"] = 99
        rc, calls, result = self._run(pd.concat([fetched, stale], ignore_index=True))
        self.assertEqual(rc, 0)
        self.assertEqual(admin_cli._cdn_format_game_ids(result), set())
        self.assertIsNone(admin_cli._pbp_max_score_mismatch(result[result.gameId == CDN_GAME], self.meta[CDN_GAME]))

    def test_cdn_rows_kept_when_score_does_not_match(self):
        rc, calls, result = self._run(_frame(CDN_GAME, ["period", "Made Shot"], (2, 0)))
        self.assertEqual(rc, 0)
        self.assertEqual(admin_cli._cdn_format_game_ids(result), {CDN_GAME})
        self.assertEqual(len(result[result.gameId == CDN_GAME]), 3)


NEW_GAME = "0022500003"


class RecentGameFinalCheckTests(unittest.TestCase):
    """A just-played game is saved only when its PBP reaches the final score."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.repo = Path(self.tmp.name)
        out_dir = self.repo / "PBPdata" / "nbastatsv3" / "regular"
        out_dir.mkdir(parents=True)
        self.out_path = out_dir / "nbastatsv3_2025.parquet"
        admin_cli._write_pbp_table(_frame(STD_GAME, ["period", "Made Shot", "Free Throw"], (3, 0)), self.out_path)
        today = admin_cli.datetime.now().strftime("%Y-%m-%d")
        self.meta = {STD_GAME: _meta(3, 0), NEW_GAME: dict(_meta(4, 2), GAME_DATE=today)}

    def tearDown(self):
        self.tmp.cleanup()

    def _run(self, fetch_result: pd.DataFrame):
        def fake_fetch(gid, module, timeout, retries, allow_cdn_fallback=True):
            return gid, fetch_result, "nba_api", ""

        with mock.patch.object(admin_cli, "_build_game_metadata_from_local_gamelog", return_value=self.meta), \
                mock.patch.object(admin_cli, "_fetch_single_game_pbp", side_effect=fake_fetch):
            rc = admin_cli._update_pbp_for_season_type(
                season="2025-26", repo_dir=self.repo, season_type="regular", backup_existing=False)
        stored = admin_cli._read_pbp_table(self.out_path)
        return rc, set(stored.gameId.map(admin_cli._normalize_game_id))

    def test_complete_feed_with_stale_appended_row_is_saved(self):
        # Real case 0022601227 (2026-12-11): the feed ended at the final score,
        # then had an "Instant Replay" row from Q3 with the old score 51-78.
        complete = _frame(NEW_GAME, ["period", "Made Shot", "Made Shot"], (4, 2))
        stale = _frame(NEW_GAME, ["Instant Replay"], (2, 0))
        stale["actionNumber"] = 99
        stale["actionId"] = 99
        rc, ids = self._run(pd.concat([complete, stale], ignore_index=True))
        self.assertEqual(rc, 0)
        self.assertIn(NEW_GAME, ids)

    def test_incomplete_feed_is_held_back(self):
        rc, ids = self._run(_frame(NEW_GAME, ["period", "Made Shot"], (2, 2)))
        self.assertEqual(rc, 0)
        self.assertNotIn(NEW_GAME, ids)


def _full_frame(game_id: str, blank: bool = False, q3_subs: bool = True) -> pd.DataFrame:
    """Four quarters with one basket, one rebound and one substitution each."""
    rows = []
    for period in (1, 2, 3, 4):
        plays = [("Made Shot", "Smith 2' Layup (2 PTS)"), ("Rebound", "Smith REBOUND (Off:0 Def:1)")]
        if q3_subs or period != 3:
            plays.append(("Substitution", "SUB: Jones FOR Smith"))
        for action, text in plays:
            n = len(rows) + 1
            rows.append({
                "gameId": game_id, "actionNumber": n, "actionId": n, "period": period, "clock": "PT05M00.00S",
                "teamTricode": "AAA", "actionType": action, "description": "Unknown" if blank else text,
                "scoreHome": 2 * period, "scoreAway": 0,
            })
    return admin_cli._normalize_api_pbpv3_df(pd.DataFrame(rows))


class FeedGapTests(unittest.TestCase):
    """Real cases: 0022600265 and 0022601206 (blank text), 0022600432 (no Q3 substitutions)."""

    def test_finds_blank_text_and_missing_substitutions(self):
        df = pd.concat([
            _full_frame("0022600001"),
            _full_frame("0022600002", blank=True),
            _full_frame("0022600003", q3_subs=False),
        ], ignore_index=True)
        gaps = admin_cli._pbp_feed_gaps(df)
        self.assertEqual(set(gaps), {"0022600002", "0022600003"})
        self.assertIn("no description", gaps["0022600002"])
        self.assertIn("Q3", gaps["0022600003"])

    def _update(self, stored, fetched, game_date):
        with tempfile.TemporaryDirectory() as tmp:
            repo = Path(tmp)
            out_dir = repo / "PBPdata" / "nbastatsv3" / "regular"
            out_dir.mkdir(parents=True)
            admin_cli._write_pbp_table(stored, out_dir / "nbastatsv3_2026.parquet")
            (repo / "team_game_logs").mkdir()
            (repo / "contributions").mkdir()
            log = repo / "team_game_logs" / "team_game_logs_clutch_2026-27.csv"
            log.write_text("game_id,x\n0022600001,1\n0022600002,2\n")
            base = repo / "team_game_logs" / "team_game_logs_2026-27.csv"
            base.write_text("game_id,x\n0022600002,2\n")
            contrib = repo / "contributions" / "contributions_clutch_2026-27.json"
            contrib.write_text('{"games": [{"game_id": "0022600001"}, {"game_id": "0022600002"}]}')
            meta = {g: dict(_meta(8, 0), GAME_DATE=game_date) for g in ("0022600001", "0022600002")}
            with mock.patch.object(admin_cli, "_build_game_metadata_from_local_gamelog", return_value=meta), \
                    mock.patch.object(admin_cli, "_fetch_single_game_pbp",
                                      side_effect=lambda gid, *a, **k: (gid, fetched, "nba_api", "")):
                admin_cli._update_pbp_for_season_type(
                    season="2026-27", repo_dir=repo, season_type="regular", backup_existing=False)
            result = admin_cli._read_pbp_table(out_dir / "nbastatsv3_2026.parquet")
            return result, log.read_text(), base.read_text(), contrib.read_text()

    def test_stored_game_is_repaired_and_queued_for_rebuild(self):
        stored = pd.concat([_full_frame("0022600001"), _full_frame("0022600002", blank=True)], ignore_index=True)
        result, log, base, contrib = self._update(stored, _full_frame("0022600002"), "2026-11-18")
        self.assertEqual(admin_cli._pbp_feed_gaps(result), {})
        self.assertEqual(log, "game_id,x\n0022600001,1\n")
        self.assertIn("0022600002", base)  # the full-game log does not come from PBP
        self.assertNotIn("0022600002", contrib)

    def test_nothing_changes_while_the_nba_copy_still_has_gaps(self):
        stored = pd.concat([_full_frame("0022600001"), _full_frame("0022600002", blank=True)], ignore_index=True)
        result, log, _, contrib = self._update(stored, _full_frame("0022600002", blank=True), "2026-11-18")
        self.assertIn("0022600002", admin_cli._pbp_feed_gaps(result))
        self.assertIn("0022600002", log)
        self.assertIn("0022600002", contrib)

    def test_new_recent_game_with_gaps_is_saved_and_retried(self):
        today = admin_cli.datetime.now().strftime("%Y-%m-%d")
        with mock.patch.object(admin_cli, "_record_incomplete_game") as record:
            result, *_ = self._update(_full_frame("0022600001"), _full_frame("0022600002", blank=True), today)
            self.assertEqual(set(result.gameId), {"0022600001", "0022600002"})
            self.assertEqual(record.call_args.args[:2], ("pbp", "0022600002"))
            # Next run: the NBA copy is still not complete, so the game is retried again.
            record.reset_mock()
            self._update(result, _full_frame("0022600002", blank=True), today)
            self.assertEqual(record.call_args.args[:2], ("pbp", "0022600002"))


if __name__ == "__main__":
    unittest.main()
