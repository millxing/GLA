import sys
import tempfile
import unittest
from pathlib import Path

import pandas as pd

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

import config
from admin import backfill_player_bios_manual_overrides as manual_backfill
from admin import backfill_player_bios_basketball_reference as bbr_backfill
from admin import download_player_bios
from services import player_bios


def _write_players_csv(repo_dir: Path, season: str, rows: list[dict]) -> None:
    path = repo_dir / "box_score_traditional" / f"box_score_traditional_v3_players_{season}.csv"
    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(path, index=False)


class PlayerBiosDownloaderTest(unittest.TestCase):
    def test_build_player_universe_dedupes_and_tracks_appearances(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_dir = Path(tmpdir)
            _write_players_csv(
                repo_dir,
                "2024-25",
                [
                    {"person_id": 1, "first_name": "A", "family_name": "One", "player_slug": "a-one"},
                    {"person_id": 1, "first_name": "A", "family_name": "One", "player_slug": "a-one"},
                    {"person_id": 2, "first_name": "B", "family_name": "Two", "player_slug": "b-two"},
                ],
            )
            _write_players_csv(
                repo_dir,
                "2025-26",
                [
                    {"person_id": 1, "first_name": "A", "family_name": "One", "player_slug": "a-one"},
                    {"person_id": 0, "first_name": "Ignored", "family_name": "Zero", "player_slug": "ignored"},
                ],
            )

            universe = download_player_bios.build_player_universe(repo_dir)

            self.assertEqual(universe["person_id"].tolist(), [1, 2])
            row = universe[universe["person_id"] == 1].iloc[0]
            self.assertEqual(row["first_gla_season"], "2024-25")
            self.assertEqual(row["last_gla_season"], "2025-26")
            self.assertEqual(row["gla_seasons"], "2024-25|2025-26")
            self.assertEqual(row["gla_appearance_rows"], 3)

    def test_fetch_player_bio_row_parses_common_player_info_fields(self):
        universe_row = pd.Series(
            {
                "person_id": 203507,
                "first_name": "Giannis",
                "last_name": "Antetokounmpo",
                "player_slug": "giannis-antetokounmpo",
                "first_gla_season": "2013-14",
                "last_gla_season": "2025-26",
                "gla_seasons": "2013-14|2025-26",
                "gla_appearance_rows": 900,
            }
        )

        def fake_fetcher(person_id: int, timeout_seconds: float) -> pd.DataFrame:
            self.assertEqual(person_id, 203507)
            return pd.DataFrame(
                [
                    {
                        "PERSON_ID": 203507,
                        "DISPLAY_FIRST_LAST": "Giannis Antetokounmpo",
                        "FIRST_NAME": "Giannis",
                        "LAST_NAME": "Antetokounmpo",
                        "PLAYER_SLUG": "giannis-antetokounmpo",
                        "BIRTHDATE": "1994-12-06T00:00:00",
                        "HEIGHT": "6-11",
                        "WEIGHT": "243",
                        "POSITION": "Forward",
                        "SCHOOL": "",
                        "COUNTRY": "Greece",
                        "FROM_YEAR": "2013",
                        "TO_YEAR": "2025",
                    }
                ]
            )

        row = download_player_bios.fetch_player_bio_row(
            universe_row,
            timeout_seconds=1,
            retries=1,
            fetcher=fake_fetcher,
        )

        self.assertEqual(row["fetch_status"], "ok")
        self.assertEqual(row["height_inches"], 83)
        self.assertEqual(row["weight_lbs"], 243)
        self.assertEqual(row["birthdate"], "1994-12-06T00:00:00")

    def test_fetch_player_bio_row_does_not_retry_missing_result_set(self):
        universe_row = pd.Series(
            {
                "person_id": 1251,
                "first_name": "Missing",
                "last_name": "Player",
                "player_slug": "missing-player",
                "first_gla_season": "2000-01",
                "last_gla_season": "2000-01",
                "gla_seasons": "2000-01",
                "gla_appearance_rows": 1,
            }
        )
        calls = 0

        def fake_fetcher(person_id: int, timeout_seconds: float) -> pd.DataFrame:
            nonlocal calls
            calls += 1
            raise KeyError("resultSet")

        row = download_player_bios.fetch_player_bio_row(
            universe_row,
            timeout_seconds=1,
            retries=3,
            fetcher=fake_fetcher,
        )

        self.assertEqual(calls, 1)
        self.assertEqual(row["fetch_status"], "error")
        self.assertEqual(row["error"], "'resultSet'")

    def test_download_writes_failed_rows_and_can_resume_successes(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_dir = Path(tmpdir)
            _write_players_csv(
                repo_dir,
                "2025-26",
                [
                    {"person_id": 1, "first_name": "A", "family_name": "One", "player_slug": "a-one"},
                    {"person_id": 2, "first_name": "B", "family_name": "Two", "player_slug": "b-two"},
                ],
            )

            calls: list[int] = []

            def fake_fetcher(person_id: int, timeout_seconds: float) -> pd.DataFrame:
                calls.append(person_id)
                if person_id == 2:
                    raise RuntimeError("not found")
                return pd.DataFrame(
                    [
                        {
                            "DISPLAY_FIRST_LAST": "A One",
                            "FIRST_NAME": "A",
                            "LAST_NAME": "One",
                            "PLAYER_SLUG": "a-one",
                            "BIRTHDATE": "2000-01-01T00:00:00",
                            "HEIGHT": "6-8",
                            "WEIGHT": "220 lbs",
                            "POSITION": "Forward",
                            "SCHOOL": "State",
                            "COUNTRY": "USA",
                            "FROM_YEAR": "2025",
                            "TO_YEAR": "2025",
                        }
                    ]
                )

            status = download_player_bios.download_player_bios(
                repo_dir=repo_dir,
                force_refresh=False,
                max_players=None,
                timeout_seconds=1,
                retries=1,
                pause_seconds=0,
                save_every=1,
                dry_run=False,
                fetcher=fake_fetcher,
            )

            self.assertEqual(status, 1)
            output_path = config.get_canonical_data_file_path(config.build_player_bios_filename(), repo_dir=repo_dir)
            output = pd.read_csv(output_path)
            self.assertEqual(output["person_id"].tolist(), [1, 2])
            self.assertEqual(output.loc[output["person_id"] == 1, "height_inches"].iloc[0], 80)
            self.assertEqual(output.loc[output["person_id"] == 2, "fetch_status"].iloc[0], "error")

            calls.clear()
            status = download_player_bios.download_player_bios(
                repo_dir=repo_dir,
                force_refresh=False,
                max_players=1,
                timeout_seconds=1,
                retries=1,
                pause_seconds=0,
                save_every=1,
                dry_run=False,
                fetcher=fake_fetcher,
            )

            self.assertEqual(status, 1)
            self.assertEqual(calls, [2])

    def test_download_returns_success_for_only_confirmed_result_set_gaps(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_dir = Path(tmpdir)
            _write_players_csv(
                repo_dir,
                "2000-01",
                [
                    {"person_id": 825, "first_name": "", "family_name": "", "name_i": "", "player_slug": ""},
                ],
            )

            def fake_fetcher(person_id: int, timeout_seconds: float) -> pd.DataFrame:
                raise KeyError("resultSet")

            status = download_player_bios.download_player_bios(
                repo_dir=repo_dir,
                force_refresh=False,
                max_players=None,
                timeout_seconds=1,
                retries=3,
                pause_seconds=0,
                save_every=1,
                dry_run=False,
                fetcher=fake_fetcher,
            )

            self.assertEqual(status, 0)
            output_path = config.get_canonical_data_file_path(config.build_player_bios_filename(), repo_dir=repo_dir)
            output = pd.read_csv(output_path)
            self.assertEqual(output.loc[0, "fetch_status"], "error")
            self.assertEqual(output.loc[0, "error"], "'resultSet'")


class PlayerBiosServiceTest(unittest.TestCase):
    def test_load_and_attach_player_bios_by_player_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_dir = Path(tmpdir)
            path = config.get_canonical_data_file_path(config.build_player_bios_filename(), repo_dir=repo_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                [
                    {
                        "person_id": 1,
                        "display_first_last": "A One",
                        "birthdate": "2000-01-01T00:00:00",
                        "height": "6-8",
                        "height_inches": 80,
                        "weight_lbs": 220,
                        "fetch_status": "ok",
                    }
                ]
            ).to_csv(path, index=False)

            frame = pd.DataFrame({"player_id": [1, 2], "pts": [10, 5]})
            joined = player_bios.attach_player_bios(frame, repo_dir=repo_dir)

            self.assertEqual(joined.loc[joined["player_id"] == 1, "display_first_last"].iloc[0], "A One")
            self.assertTrue(pd.isna(joined.loc[joined["player_id"] == 2, "display_first_last"].iloc[0]))

    def test_attach_player_bios_by_person_id(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            repo_dir = Path(tmpdir)
            path = config.get_canonical_data_file_path(config.build_player_bios_filename(), repo_dir=repo_dir)
            path.parent.mkdir(parents=True, exist_ok=True)
            pd.DataFrame(
                [
                    {
                        "person_id": 7,
                        "display_first_last": "Seven Player",
                        "birthdate": "1990-01-01T00:00:00",
                        "height": "6-1",
                        "height_inches": 73,
                        "weight_lbs": 180,
                        "fetch_status": "ok",
                    }
                ]
            ).to_csv(path, index=False)

            frame = pd.DataFrame({"person_id": [7], "minutes": ["12:00"]})
            joined = player_bios.attach_player_bios(frame, player_id_column="person_id", repo_dir=repo_dir)

            self.assertEqual(joined["display_first_last"].iloc[0], "Seven Player")


class BasketballReferenceBackfillTest(unittest.TestCase):
    def test_parse_basketball_reference_index_html(self):
        html = """
        <table id="players">
          <thead><tr><th data-stat="player">Player</th></tr></thead>
          <tbody>
            <tr>
              <th data-stat="player"><a href="/players/l/laravja01.html">Jake LaRavia</a></th>
              <td data-stat="year_min">2023</td>
              <td data-stat="year_max">2026</td>
              <td data-stat="pos">F</td>
              <td data-stat="height">6-7</td>
              <td data-stat="weight">235</td>
              <td data-stat="birth_date">November 3, 2001</td>
              <td data-stat="colleges">Wake Forest</td>
            </tr>
          </tbody>
        </table>
        """

        records = bbr_backfill._parse_bbr_player_index_html(html)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["bbr_player"], "Jake LaRavia")
        self.assertEqual(records[0]["bbr_name_key"], "jake laravia")
        self.assertEqual(records[0]["bbr_height_inches"], 79)
        self.assertEqual(records[0]["bbr_weight_lbs"], 235)
        self.assertEqual(records[0]["bbr_birthdate"], "2001-11-03T00:00:00")

    def test_backfill_fills_missing_height_weight_for_existing_ok_row(self):
        bios = pd.DataFrame(
            [
                {
                    "person_id": 26,
                    "display_first_last": "Luc Longley",
                    "first_name": "Luc",
                    "last_name": "Longley",
                    "player_slug": "luc-longley",
                    "birthdate": "1969-01-19T00:00:00",
                    "height": pd.NA,
                    "height_inches": pd.NA,
                    "weight_lbs": pd.NA,
                    "position": "Center",
                    "school": "",
                    "country": "Australia",
                    "from_year": 1991,
                    "to_year": 2000,
                    "first_gla_season": "2000-01",
                    "last_gla_season": "2000-01",
                    "gla_seasons": "2000-01",
                    "gla_appearance_rows": 1,
                    "source": "commonplayerinfo",
                    "fetch_status": "ok",
                    "error": "",
                    "fetched_at": "2026-07-05T00:00:00Z",
                }
            ]
        )
        bbr_index = pd.DataFrame(
            [
                {
                    "bbr_player": "Luc Longley",
                    "bbr_name_key": "luc longley",
                    "bbr_from_year": 1992,
                    "bbr_to_year": 2001,
                    "bbr_position": "C",
                    "bbr_height": "7-2",
                    "bbr_height_inches": 86,
                    "bbr_weight_lbs": 265,
                    "bbr_birthdate": "1969-01-19T00:00:00",
                    "bbr_id": "longllu01",
                    "bbr_url": "https://www.basketball-reference.com/players/l/longllu01.html",
                }
            ]
        )

        updated, summary = bbr_backfill.backfill_player_bios_from_bbr(bios, bbr_index)

        self.assertEqual(summary["updated_rows"], 1)
        self.assertEqual(summary["heights_filled"], 1)
        self.assertEqual(summary["weights_filled"], 1)
        self.assertEqual(updated.loc[0, "height"], "7-2")
        self.assertEqual(updated.loc[0, "height_inches"], 86)
        self.assertEqual(updated.loc[0, "weight_lbs"], 265)
        self.assertEqual(updated.loc[0, "fetch_status"], "ok")
        self.assertIn("basketball_reference", updated.loc[0, "source"])

    def test_backfill_can_resolve_named_error_row_to_ok(self):
        bios = pd.DataFrame(
            [
                {
                    "person_id": 101252,
                    "display_first_last": "Sean Banks",
                    "first_name": "Sean",
                    "last_name": "Banks",
                    "player_slug": "sean-banks",
                    "birthdate": "",
                    "height": "",
                    "height_inches": pd.NA,
                    "weight_lbs": pd.NA,
                    "position": "",
                    "school": "",
                    "country": "",
                    "from_year": pd.NA,
                    "to_year": pd.NA,
                    "first_gla_season": "2005-06",
                    "last_gla_season": "2005-06",
                    "gla_seasons": "2005-06",
                    "gla_appearance_rows": 1,
                    "source": "commonplayerinfo",
                    "fetch_status": "error",
                    "error": "'resultSet'",
                    "fetched_at": "2026-07-05T00:00:00Z",
                }
            ]
        )
        bbr_index = pd.DataFrame(
            [
                {
                    "bbr_player": "Sean Banks",
                    "bbr_name_key": "sean banks",
                    "bbr_from_year": 2006,
                    "bbr_to_year": 2006,
                    "bbr_position": "F",
                    "bbr_height": "6-8",
                    "bbr_height_inches": 80,
                    "bbr_weight_lbs": 215,
                    "bbr_birthdate": "1985-01-20T00:00:00",
                    "bbr_id": "banksse01",
                    "bbr_url": "https://www.basketball-reference.com/players/b/banksse01.html",
                }
            ]
        )

        updated, summary = bbr_backfill.backfill_player_bios_from_bbr(bios, bbr_index)

        self.assertEqual(summary["birthdates_filled"], 1)
        self.assertEqual(summary["heights_filled"], 1)
        self.assertEqual(summary["weights_filled"], 1)
        self.assertEqual(updated.loc[0, "fetch_status"], "ok")
        self.assertEqual(updated.loc[0, "error"], "")

    def test_backfill_skips_ambiguous_duplicate_name_without_year_score(self):
        bios = pd.DataFrame(
            [
                {
                    "person_id": 999,
                    "display_first_last": "Chris Smith",
                    "first_name": "Chris",
                    "last_name": "Smith",
                    "player_slug": "chris-smith",
                    "birthdate": "",
                    "height": "",
                    "height_inches": pd.NA,
                    "weight_lbs": pd.NA,
                    "position": "",
                    "school": "",
                    "country": "",
                    "from_year": pd.NA,
                    "to_year": pd.NA,
                    "first_gla_season": "",
                    "last_gla_season": "",
                    "gla_seasons": "",
                    "gla_appearance_rows": 1,
                    "source": "commonplayerinfo",
                    "fetch_status": "error",
                    "error": "'resultSet'",
                    "fetched_at": "2026-07-05T00:00:00Z",
                }
            ]
        )
        bbr_index = pd.DataFrame(
            [
                {"bbr_player": "Chris Smith", "bbr_name_key": "chris smith", "bbr_from_year": 1993, "bbr_to_year": 1995},
                {"bbr_player": "Chris Smith", "bbr_name_key": "chris smith", "bbr_from_year": 2014, "bbr_to_year": 2014},
            ]
        )

        updated, summary = bbr_backfill.backfill_player_bios_from_bbr(bios, bbr_index)

        self.assertEqual(summary["updated_rows"], 0)
        self.assertEqual(summary["still_unmatched"], 1)
        self.assertEqual(updated.loc[0, "fetch_status"], "error")

    def test_backfill_uses_birthdate_and_last_name_for_name_variant(self):
        bios = pd.DataFrame(
            [
                {
                    "person_id": 1829,
                    "display_first_last": "Ike Fontaine",
                    "first_name": "Ike",
                    "last_name": "Fontaine",
                    "player_slug": "ike-fontaine",
                    "birthdate": "1975-04-16T00:00:00",
                    "height": "",
                    "height_inches": pd.NA,
                    "weight_lbs": pd.NA,
                    "position": "",
                    "school": "",
                    "country": "",
                    "from_year": 2001,
                    "to_year": 2001,
                    "first_gla_season": "2001-02",
                    "last_gla_season": "2001-02",
                    "gla_seasons": "2001-02",
                    "gla_appearance_rows": 1,
                    "source": "commonplayerinfo",
                    "fetch_status": "ok",
                    "error": "",
                    "fetched_at": "2026-07-05T00:00:00Z",
                }
            ]
        )
        bbr_index = pd.DataFrame(
            [
                {
                    "bbr_player": "Isaac Fontaine",
                    "bbr_name_key": "isaac fontaine",
                    "bbr_from_year": 2002,
                    "bbr_to_year": 2002,
                    "bbr_height": "6-4",
                    "bbr_height_inches": 76,
                    "bbr_weight_lbs": 210,
                    "bbr_birthdate": "1975-04-16T00:00:00",
                },
                {
                    "bbr_player": "Levi Fontaine",
                    "bbr_name_key": "levi fontaine",
                    "bbr_from_year": 1971,
                    "bbr_to_year": 1971,
                    "bbr_height": "6-4",
                    "bbr_height_inches": 76,
                    "bbr_weight_lbs": 190,
                    "bbr_birthdate": "1948-11-01T00:00:00",
                },
            ]
        )

        updated, summary = bbr_backfill.backfill_player_bios_from_bbr(bios, bbr_index)

        self.assertEqual(summary["updated_rows"], 1)
        self.assertEqual(updated.loc[0, "height"], "6-4")
        self.assertEqual(updated.loc[0, "weight_lbs"], 210)

    def test_backfill_rejects_last_name_fallback_without_birthdate(self):
        bios = pd.DataFrame(
            [
                {
                    "person_id": 123,
                    "display_first_last": "Unknown Fontaine",
                    "first_name": "Unknown",
                    "last_name": "Fontaine",
                    "player_slug": "",
                    "birthdate": "",
                    "height": "",
                    "height_inches": pd.NA,
                    "weight_lbs": pd.NA,
                    "position": "",
                    "school": "",
                    "country": "",
                    "from_year": 2001,
                    "to_year": 2001,
                    "first_gla_season": "2001-02",
                    "last_gla_season": "2001-02",
                    "gla_seasons": "2001-02",
                    "gla_appearance_rows": 1,
                    "source": "commonplayerinfo",
                    "fetch_status": "error",
                    "error": "'resultSet'",
                    "fetched_at": "2026-07-05T00:00:00Z",
                }
            ]
        )
        bbr_index = pd.DataFrame(
            [
                {
                    "bbr_player": "Isaac Fontaine",
                    "bbr_name_key": "isaac fontaine",
                    "bbr_from_year": 2002,
                    "bbr_to_year": 2002,
                    "bbr_height": "6-4",
                    "bbr_height_inches": 76,
                    "bbr_weight_lbs": 210,
                    "bbr_birthdate": "1975-04-16T00:00:00",
                }
            ]
        )

        updated, summary = bbr_backfill.backfill_player_bios_from_bbr(bios, bbr_index)

        self.assertEqual(summary["updated_rows"], 0)
        self.assertEqual(summary["still_unmatched"], 1)
        self.assertEqual(updated.loc[0, "fetch_status"], "error")


class ManualPlayerBioOverridesTest(unittest.TestCase):
    def test_manual_overrides_fill_gaps_and_resolve_complete_rows(self):
        bios = pd.DataFrame(
            [
                {
                    "person_id": 1626260,
                    "display_first_last": "Levi Randolph",
                    "first_name": "Levi",
                    "last_name": "Randolph",
                    "player_slug": "levi-randolph",
                    "birthdate": "1992-10-03T00:00:00",
                    "height": "",
                    "height_inches": pd.NA,
                    "weight_lbs": pd.NA,
                    "position": "Guard",
                    "school": "Alabama",
                    "country": "USA",
                    "from_year": 2021,
                    "to_year": 2021,
                    "first_gla_season": "2021-22",
                    "last_gla_season": "2021-22",
                    "gla_seasons": "2021-22",
                    "gla_appearance_rows": 5,
                    "source": "commonplayerinfo;basketball_reference",
                    "fetch_status": "ok",
                    "error": "",
                    "fetched_at": "2026-07-05T00:00:00Z",
                },
                {
                    "person_id": 2773,
                    "display_first_last": "Tim Pickett",
                    "first_name": "Tim",
                    "last_name": "Pickett",
                    "player_slug": "tim-pickett",
                    "birthdate": "",
                    "height": "",
                    "height_inches": pd.NA,
                    "weight_lbs": pd.NA,
                    "position": "",
                    "school": "",
                    "country": "",
                    "from_year": pd.NA,
                    "to_year": pd.NA,
                    "first_gla_season": "2004-05",
                    "last_gla_season": "2004-05",
                    "gla_seasons": "2004-05",
                    "gla_appearance_rows": 1,
                    "source": "commonplayerinfo",
                    "fetch_status": "error",
                    "error": "'resultSet'",
                    "fetched_at": "2026-07-05T00:00:00Z",
                },
            ]
        )

        updated, summary = manual_backfill.apply_manual_bio_overrides(bios)

        levi = updated[updated["person_id"] == 1626260].iloc[0]
        pickett = updated[updated["person_id"] == 2773].iloc[0]
        self.assertEqual(summary["updated_rows"], 2)
        self.assertEqual(summary["birthdates_filled"], 1)
        self.assertEqual(summary["heights_filled"], 2)
        self.assertEqual(summary["weights_filled"], 2)
        self.assertEqual(levi["height_inches"], 78)
        self.assertEqual(levi["weight_lbs"], 210)
        self.assertEqual(levi["fetch_status"], "ok")
        self.assertEqual(pickett["birthdate"], "1981-04-18T00:00:00")
        self.assertEqual(pickett["height_inches"], 76)
        self.assertEqual(pickett["fetch_status"], "ok")
        self.assertEqual(pickett["error"], "")
        self.assertIn("wikipedia", pickett["source"])


if __name__ == "__main__":
    unittest.main()
