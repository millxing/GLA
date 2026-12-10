import sys
import unittest
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import sparse

BACKEND_DIR = Path(__file__).resolve().parent
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from admin.xrapm.canonical import build_games, build_pbp_events
from admin.xrapm.design_matrix import build_offdef_possession_matrix, build_total_rapm_matrix
from admin.xrapm.features import build_player_features, feature_matrix
from admin.xrapm.lineups import reconstruct_game_lineups
from admin.xrapm.models import fit_prior_centered_xrapm
from admin.xrapm.possessions import parse_game_possessions
from admin.xrapm.pipeline import _game_prediction_metrics, _snapshot_dates_for_season, _team_strength_from_minutes
from admin.xrapm.reporting import coefficients_to_player_rows
from admin.xrapm.validation import accepted_model


class XRAPMPipelineTest(unittest.TestCase):
    def test_build_games_filters_regular_phase(self):
        logs = pd.DataFrame(
            [
                {
                    "game_id": "22500001",
                    "game_date": "2025-10-21",
                    "game_type": "regular_season",
                    "neutral_site": False,
                    "team_id_home": 1,
                    "team_id_road": 2,
                    "team_abbreviation_home": "AAA",
                    "team_abbreviation_road": "BBB",
                },
                {
                    "game_id": "42500001",
                    "game_date": "2026-04-20",
                    "game_type": "playoffs",
                    "neutral_site": False,
                    "team_id_home": 3,
                    "team_id_road": 4,
                    "team_abbreviation_home": "CCC",
                    "team_abbreviation_road": "DDD",
                },
            ]
        )

        games = build_games(logs, season="2025-26", phase="regular")

        self.assertEqual(games["game_id"].tolist(), ["0022500001"])
        self.assertFalse(bool(games.iloc[0]["is_playoffs"]))

    def test_pbp_events_score_from_scoreboard_delta_not_player_total(self):
        games = pd.DataFrame([{"game_id": "0022500001"}])
        pbp = pd.DataFrame(
            [
                {
                    "gameId": "0022500001",
                    "actionNumber": 1,
                    "period": 1,
                    "clock": "PT11M50.00S",
                    "actionType": "2pt",
                    "teamId": 1,
                    "personId": 10,
                    "description": "Player Layup (24 PTS)",
                    "scoreHome": 2,
                    "scoreAway": 0,
                    "pointsTotal": 24,
                },
                {
                    "gameId": "0022500001",
                    "actionNumber": 2,
                    "period": 1,
                    "clock": "PT11M50.00S",
                    "actionType": "freethrow",
                    "teamId": 1,
                    "personId": 10,
                    "description": "Player Free Throw 1 of 1 (25 PTS)",
                    "scoreHome": 3,
                    "scoreAway": 0,
                    "pointsTotal": 25,
                },
            ]
        )

        events = build_pbp_events(pbp, games)

        self.assertEqual(events["points_scored"].tolist(), [2, 1])

    def test_features_are_as_of_date_safe(self):
        box = pd.DataFrame(
            [
                {
                    "game_id": "1",
                    "player_id": 10,
                    "season": "2025-26",
                    "game_date": "2026-01-01",
                    "minutes": 20.0,
                    "starter_flag": True,
                    "points": 10,
                    "fga": 5,
                    "fta": 2,
                    "fg3a": 1,
                    "ast": 2,
                    "tov": 1,
                    "orb": 1,
                    "drb": 2,
                    "stl": 1,
                    "blk": 0,
                    "pf": 2,
                },
                {
                    "game_id": "2",
                    "player_id": 10,
                    "season": "2025-26",
                    "game_date": "2026-02-01",
                    "minutes": 30.0,
                    "starter_flag": False,
                    "points": 30,
                    "fga": 20,
                    "fta": 4,
                    "fg3a": 8,
                    "ast": 5,
                    "tov": 3,
                    "orb": 0,
                    "drb": 5,
                    "stl": 2,
                    "blk": 1,
                    "pf": 1,
                },
            ]
        )
        players = pd.DataFrame(
            [
                {
                    "player_id": 10,
                    "player_name": "Example Player",
                    "birthdate": "2000-01-01",
                    "height_inches": 78,
                    "weight_lbs": 210,
                }
            ]
        )

        features = build_player_features(box, players, season="2025-26", as_of_date="2026-01-15")

        self.assertEqual(len(features), 1)
        self.assertEqual(float(features.iloc[0]["minutes"]), 20.0)
        self.assertEqual(int(features.iloc[0]["games_played"]), 1)

    def test_lineup_reconstruction_applies_substitution(self):
        box = pd.DataFrame(
            [
                {"game_id": "0022500001", "team_id": 1, "player_id": pid, "player_name": f"Home {pid}", "starter_flag": pid <= 5, "minutes": 10.0}
                for pid in range(1, 7)
            ]
            + [
                {"game_id": "0022500001", "team_id": 2, "player_id": pid, "player_name": f"Away {pid}", "starter_flag": pid <= 105, "minutes": 10.0}
                for pid in range(101, 106)
            ]
        )
        events = pd.DataFrame(
            [
                {
                    "game_id": "0022500001",
                    "event_number": 1,
                    "period": 1,
                    "clock": "PT10M00.00S",
                    "event_type": "substitution",
                    "team_id": 1,
                    "player_id": 5,
                    "description": "SUB: Home 6 FOR Home 5",
                }
            ]
        )

        lineups = reconstruct_game_lineups(
            events,
            box,
            game_id="0022500001",
            season="2025-26",
            home_team_id=1,
            away_team_id=2,
        )

        self.assertEqual(lineups.iloc[0]["home_players"], [1, 2, 3, 4, 5])
        self.assertEqual(lineups.iloc[1]["home_players"], [1, 2, 3, 4, 6])
        self.assertTrue(bool(lineups["valid_lineup"].all()))

    def test_lineup_reconstruction_resolves_last_name_sub_alias(self):
        box = pd.DataFrame(
            [
                {"game_id": "0022500001", "team_id": 1, "player_id": 1, "player_name": "Anfernee Simons", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 2, "player_name": "Scoot Henderson", "starter_flag": False, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 3, "player_name": "Home Three", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 4, "player_name": "Home Four", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 5, "player_name": "Home Five", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 6, "player_name": "Home Six", "starter_flag": True, "minutes": 10.0},
            ]
            + [
                {"game_id": "0022500001", "team_id": 2, "player_id": pid, "player_name": f"Away {pid}", "starter_flag": True, "minutes": 10.0}
                for pid in range(101, 106)
            ]
        )
        events = pd.DataFrame(
            [
                {
                    "game_id": "0022500001",
                    "event_number": 1,
                    "period": 1,
                    "clock": "PT10M00.00S",
                    "event_type": "substitution",
                    "team_id": 1,
                    "player_id": 1,
                    "description": "SUB: Henderson FOR Simons",
                }
            ]
        )

        lineups = reconstruct_game_lineups(
            events,
            box,
            game_id="0022500001",
            season="2025-26",
            home_team_id=1,
            away_team_id=2,
        )

        self.assertEqual(lineups.iloc[1]["home_players"], [2, 3, 4, 5, 6])
        self.assertTrue(bool(lineups["valid_lineup"].all()))

    def test_lineup_reconstruction_resolves_accent_and_initial_aliases(self):
        box = pd.DataFrame(
            [
                {"game_id": "0022500001", "team_id": 1, "player_id": 1, "player_name": "Domantas Sabonis", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 2, "player_name": "Jonas Valanciunas", "starter_flag": False, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 3, "player_name": "LeBron James", "starter_flag": False, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 4, "player_name": "Home Four", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 5, "player_name": "Home Five", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 6, "player_name": "Home Six", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 7, "player_name": "Home Seven", "starter_flag": True, "minutes": 10.0},
            ]
            + [
                {"game_id": "0022500001", "team_id": 2, "player_id": pid, "player_name": f"Away {pid}", "starter_flag": True, "minutes": 10.0}
                for pid in range(101, 106)
            ]
        )
        events = pd.DataFrame(
            [
                {
                    "game_id": "0022500001",
                    "event_number": 1,
                    "period": 1,
                    "clock": "PT10M00.00S",
                    "event_type": "substitution",
                    "team_id": 1,
                    "player_id": 1,
                    "description": "SUB: Valančiūnas FOR Sabonis",
                },
                {
                    "game_id": "0022500001",
                    "event_number": 2,
                    "period": 1,
                    "clock": "PT09M00.00S",
                    "event_type": "substitution",
                    "team_id": 1,
                    "player_id": 2,
                    "description": "SUB: L. James FOR Valančiūnas",
                },
            ]
        )

        lineups = reconstruct_game_lineups(
            events,
            box,
            game_id="0022500001",
            season="2025-26",
            home_team_id=1,
            away_team_id=2,
        )

        self.assertEqual(lineups.iloc[1]["home_players"], [2, 4, 5, 6, 7])
        self.assertEqual(lineups.iloc[2]["home_players"], [3, 4, 5, 6, 7])
        self.assertTrue(bool(lineups["valid_lineup"].all()))

    def test_lineup_reconstruction_resolves_three_letter_initial_aliases(self):
        box = pd.DataFrame(
            [
                {"game_id": "0022500001", "team_id": 1, "player_id": 1, "player_name": "Isaiah Hartenstein", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 2, "player_name": "Jaylin Williams", "starter_flag": False, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 3, "player_name": "Jalen Williams", "starter_flag": False, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 4, "player_name": "Home Four", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 5, "player_name": "Home Five", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 6, "player_name": "Home Six", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 7, "player_name": "Home Seven", "starter_flag": True, "minutes": 10.0},
            ]
            + [
                {"game_id": "0022500001", "team_id": 2, "player_id": pid, "player_name": f"Away {pid}", "starter_flag": True, "minutes": 10.0}
                for pid in range(101, 106)
            ]
        )
        events = pd.DataFrame(
            [
                {
                    "game_id": "0022500001",
                    "event_number": 1,
                    "period": 1,
                    "clock": "PT10M00.00S",
                    "event_type": "substitution",
                    "team_id": 1,
                    "player_id": 1,
                    "description": "SUB: Jay. Williams FOR Hartenstein",
                },
                {
                    "game_id": "0022500001",
                    "event_number": 2,
                    "period": 1,
                    "clock": "PT09M00.00S",
                    "event_type": "substitution",
                    "team_id": 1,
                    "player_id": 2,
                    "description": "SUB: Jal. Williams FOR Jay. Williams",
                },
            ]
        )

        lineups = reconstruct_game_lineups(
            events,
            box,
            game_id="0022500001",
            season="2025-26",
            home_team_id=1,
            away_team_id=2,
        )

        self.assertEqual(lineups.iloc[1]["home_players"], [2, 4, 5, 6, 7])
        self.assertEqual(lineups.iloc[2]["home_players"], [3, 4, 5, 6, 7])
        self.assertTrue(bool(lineups["valid_lineup"].all()))

    def test_lineup_reconstruction_infers_new_period_start_lineup(self):
        box = pd.DataFrame(
            [
                {"game_id": "0022500001", "team_id": 1, "player_id": pid, "player_name": f"Home {pid}", "starter_flag": pid <= 5, "minutes": 10.0}
                for pid in range(1, 8)
            ]
            + [
                {"game_id": "0022500001", "team_id": 2, "player_id": pid, "player_name": f"Away {pid}", "starter_flag": pid <= 105, "minutes": 10.0}
                for pid in range(101, 106)
            ]
        )
        events = pd.DataFrame(
            [
                {
                    "game_id": "0022500001",
                    "event_number": 1,
                    "period": 1,
                    "clock": "PT11M00.00S",
                    "event_type": "2pt",
                    "team_id": 1,
                    "player_id": 1,
                    "description": "Home 1 made shot",
                },
                {
                    "game_id": "0022500001",
                    "event_number": 2,
                    "period": 2,
                    "clock": "PT11M30.00S",
                    "event_type": "substitution",
                    "team_id": 1,
                    "player_id": 6,
                    "description": "SUB: Home 7 FOR Home 6",
                },
                # These four participants determine the other period starters.
                *[dict(game_id="0022500001", event_number=3+i, period=2,
                       clock=f"PT10M{50-i:02d}.00S", event_type="2pt", team_id=1,
                       player_id=i, description="made shot") for i in range(1, 5)],
            ]
        )

        lineups = reconstruct_game_lineups(
            events,
            box,
            game_id="0022500001",
            season="2025-26",
            home_team_id=1,
            away_team_id=2,
        )

        period_two_after_sub = lineups.iloc[-1]["home_players"]
        self.assertIn(7, period_two_after_sub)
        self.assertNotIn(6, period_two_after_sub)
        self.assertTrue(bool(lineups["valid_lineup"].all()))

    def test_lineup_reconstruction_handles_split_sub_in_out_rows(self):
        box = pd.DataFrame(
            [
                {"game_id": "0022500001", "team_id": 1, "player_id": 1, "player_name": "Donovan Clingan", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 2, "player_name": "Robert Williams III", "starter_flag": False, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 3, "player_name": "Home Three", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 4, "player_name": "Home Four", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 5, "player_name": "Home Five", "starter_flag": True, "minutes": 10.0},
                {"game_id": "0022500001", "team_id": 1, "player_id": 6, "player_name": "Home Six", "starter_flag": True, "minutes": 10.0},
            ]
            + [
                {"game_id": "0022500001", "team_id": 2, "player_id": pid, "player_name": f"Away {pid}", "starter_flag": True, "minutes": 10.0}
                for pid in range(101, 106)
            ]
        )
        events = pd.DataFrame(
            [
                {
                    "game_id": "0022500001",
                    "event_number": 1,
                    "period": 1,
                    "clock": "PT10M00.00S",
                    "event_type": "substitution",
                    "team_id": 1,
                    "player_id": 1,
                    "description": "SUB out: D. Clingan",
                },
                {
                    "game_id": "0022500001",
                    "event_number": 2,
                    "period": 1,
                    "clock": "PT10M00.00S",
                    "event_type": "substitution",
                    "team_id": 1,
                    "player_id": 2,
                    "description": "SUB in: R. Williams III",
                },
            ]
        )

        lineups = reconstruct_game_lineups(
            events,
            box,
            game_id="0022500001",
            season="2025-26",
            home_team_id=1,
            away_team_id=2,
        )

        self.assertEqual(lineups.iloc[-1]["home_players"], [2, 3, 4, 5, 6])
        self.assertTrue(bool(lineups.iloc[-1]["valid_lineup"]))

    def test_possession_parser_handles_made_fg_and_turnover(self):
        lineups = pd.DataFrame(
            [
                {
                    "game_id": "0022500001",
                    "season": "2025-26",
                    "segment_id": 0,
                    "start_elapsed": 0.0,
                    "end_elapsed": 720.0,
                    "home_team_id": 1,
                    "away_team_id": 2,
                    "home_players": [1, 2, 3, 4, 5],
                    "away_players": [101, 102, 103, 104, 105],
                    "valid_lineup": True,
                }
            ]
        )
        events = pd.DataFrame(
            [
                {
                    "game_id": "0022500001",
                    "event_number": 1,
                    "period": 1,
                    "clock": "PT11M30.00S",
                    "event_type": "2pt",
                    "team_id": 1,
                    "player_id": 1,
                    "points_scored": 2,
                    "score_home": 2,
                    "score_away": 0,
                    "description": "Home 1 makes 2-pt shot",
                },
                {
                    "game_id": "0022500001",
                    "event_number": 2,
                    "period": 1,
                    "clock": "PT11M00.00S",
                    "event_type": "turnover",
                    "team_id": 2,
                    "player_id": 101,
                    "points_scored": 0,
                    "score_home": 2,
                    "score_away": 0,
                    "description": "Away 101 bad pass turnover",
                },
            ]
        )

        possessions = parse_game_possessions(
            events,
            lineups,
            game_id="0022500001",
            season="2025-26",
            home_team_id=1,
            away_team_id=2,
        )

        self.assertEqual(len(possessions), 2)
        self.assertEqual(int(possessions.iloc[0]["points_scored"]), 2)
        self.assertTrue(bool(possessions.iloc[1]["turnover_flag"]))
        self.assertEqual(possessions.iloc[0]["offense_players"], [1, 2, 3, 4, 5])

    def test_prior_centered_fit_shrinks_toward_prior(self):
        x = sparse.csr_matrix([[1.0], [1.0]])
        y = np.array([10.0, 10.0])
        prior = np.array([2.0])

        result = fit_prior_centered_xrapm(
            x,
            y,
            weights=np.array([1.0, 1.0]),
            player_index={99: 0},
            prior=prior,
            lambdas=np.array([1000.0]),
        )

        self.assertGreater(float(result.coefficients[0]), 2.0)
        self.assertLess(float(result.coefficients[0]), 10.0)

    def test_total_rapm_matrix_uses_home_plus_away_minus(self):
        stints = pd.DataFrame(
            [
                {
                    "home_players": np.array([1, 2, 5, 6, 7]),
                    "away_players": np.array([3, 4, 8, 9, 10]),
                    "home_possessions": 1,
                    "away_possessions": 1,
                    "points_home": 4,
                    "points_away": 2,
                    "valid_lineup": True,
                }
            ]
        )

        x, y, weights, player_index = build_total_rapm_matrix(stints)

        dense = x.toarray()[0]
        self.assertEqual(y.tolist(), [200.0])
        self.assertEqual(weights.tolist(), [1.0])
        self.assertEqual(dense[player_index[1]], 1.0)
        self.assertEqual(dense[player_index[3]], -1.0)

    def test_offdef_matrix_has_separate_offense_and_defense_columns(self):
        possessions = pd.DataFrame(
            [
                {
                    "offense_players": np.array([1, 2, 5, 6, 7]),
                    "defense_players": np.array([3, 4, 8, 9, 10]),
                    "points_scored": 2,
                },
                {
                    "offense_players": np.array([3, 4, 8, 9, 10]),
                    "defense_players": np.array([1, 2, 5, 6, 7]),
                    "points_scored": 0,
                },
            ]
        )

        x, y, weights, player_index = build_offdef_possession_matrix(possessions)

        dense = x.toarray()[0]
        self.assertEqual(y.tolist(), [100.0, -100.0])
        self.assertEqual(weights.tolist(), [1.0, 1.0])
        self.assertEqual(dense[player_index[1]], 1.0)
        self.assertEqual(dense[len(player_index) + player_index[3]], -1.0)

    def test_offdef_matrix_uses_expected_points_baseline_when_available(self):
        possessions = pd.DataFrame(
            [
                {
                    "offense_players": np.array([1, 3, 4, 5, 6]),
                    "defense_players": np.array([2, 7, 8, 9, 10]),
                    "points_scored": 2,
                    "expected_points_per_100": 110.0,
                }
            ]
        )

        x, y, _, player_index = build_offdef_possession_matrix(possessions)

        dense = x.toarray()[0]
        self.assertEqual(y.tolist(), [90.0])
        self.assertEqual(dense[player_index[1]], 1.0)
        self.assertEqual(dense[len(player_index) + player_index[2]], -1.0)

    def test_feature_matrix_uses_stable_numeric_columns(self):
        features = pd.DataFrame(
            [
                {
                    "player_id": 10,
                    "age": 25,
                    "height_inches": 80,
                    "small_guard": False,
                    "center": True,
                    "points_per_100": 30,
                }
            ]
        )

        matrix = feature_matrix(features)

        self.assertEqual(matrix.shape[0], 1)
        self.assertTrue(np.isfinite(matrix).all())
        self.assertGreater(matrix.shape[1], 10)

    def test_player_rows_preserve_prior_raw_offense_and_defense(self):
        rows = coefficients_to_player_rows(
            season="2025-26",
            player_index={10: 0},
            total=np.array([3.0]),
            offense=np.array([2.0]),
            defense=np.array([1.0]),
            raw_total=np.array([2.5]),
            raw_offense=np.array([1.5]),
            raw_defense=np.array([1.0]),
            prior_total=np.array([0.5]),
            prior_offense=np.array([0.4]),
            prior_defense=np.array([0.1]),
            uncertainty_total=np.array([1.2]),
            possessions_by_player={10: 2500.0},
        )

        row = rows.iloc[0]
        self.assertEqual(float(row["xORAPM"]), 2.0)
        self.assertEqual(float(row["xDRAPM"]), 1.0)
        self.assertEqual(float(row["xRAPM"]), 3.0)
        self.assertEqual(float(row["raw_RAPM"]), 2.5)
        self.assertEqual(float(row["prior_ORAPM"]), 0.4)
        self.assertEqual(float(row["uncertainty_RAPM"]), 1.2)
        self.assertEqual(float(row["reliability"]), 0.5)
        self.assertAlmostEqual(float(row["xRAPM_low_95"]), 3.0 - 1.96 * 1.2)
        self.assertAlmostEqual(float(row["xRAPM_high_95"]), 3.0 + 1.96 * 1.2)

    def test_snapshot_dates_support_single_weekly_and_caps(self):
        games = pd.DataFrame(
            {
                "game_date": [
                    "2025-10-21",
                    "2025-10-22",
                    "2025-10-29",
                    "2025-11-01",
                    "2025-11-06",
                ]
            }
        )

        single = _snapshot_dates_for_season(games, as_of_date="2026-01-15")
        weekly = _snapshot_dates_for_season(games, snapshot_frequency="weekly")
        capped = _snapshot_dates_for_season(games, snapshot_frequency="game-days", max_snapshots=2)

        self.assertEqual(single, ["2026-01-15"])
        self.assertEqual(weekly, ["2025-10-21", "2025-10-29", "2025-11-06"])
        self.assertEqual(capped, ["2025-10-21", "2025-10-22"])

    def test_team_strength_uses_minutes_weighted_lineup_scale(self):
        minutes = pd.DataFrame(
            [
                {"player_id": 1, "minutes": 96.0},
                {"player_id": 2, "minutes": 48.0},
                {"player_id": 3, "minutes": 96.0},
            ]
        )

        strength, coverage, covered_players = _team_strength_from_minutes(minutes, {1: 2.0, 2: -1.0})

        self.assertAlmostEqual(strength, 3.0)
        self.assertAlmostEqual(coverage, 144.0 / 240.0)
        self.assertEqual(covered_players, 2)

    def test_game_prediction_metrics_include_correlation_and_winner_accuracy(self):
        predictions = pd.DataFrame(
            [
                {"predicted_margin": 5.0, "actual_margin": 4.0},
                {"predicted_margin": -2.0, "actual_margin": -8.0},
                {"predicted_margin": 1.0, "actual_margin": -3.0},
            ]
        )

        metrics = _game_prediction_metrics(predictions)

        self.assertEqual(metrics["games"], 3)
        self.assertGreater(metrics["rmse"], 0)
        self.assertIn("correlation", metrics)
        self.assertAlmostEqual(metrics["winner_accuracy"], 2.0 / 3.0)

    def test_acceptance_requires_beating_required_baselines(self):
        metrics = pd.DataFrame(
            [
                {"season": "2025-26", "model": "xrapm", "weighted_rmse": 1.0},
                {"season": "2025-26", "model": "classic_rapm", "weighted_rmse": 1.1},
                {"season": "2025-26", "model": "box_only_prior", "weighted_rmse": 1.2},
                {"season": "2025-26", "model": "previous_season_baseline", "weighted_rmse": 1.3},
            ]
        )

        accepted, reason = accepted_model(metrics)

        self.assertTrue(accepted, reason)

    def test_acceptance_rejects_missing_baseline(self):
        metrics = pd.DataFrame(
            [
                {"season": "2025-26", "model": "xrapm", "weighted_rmse": 1.0},
                {"season": "2025-26", "model": "classic_rapm", "weighted_rmse": 1.1},
            ]
        )

        accepted, reason = accepted_model(metrics)

        self.assertFalse(accepted)
        self.assertIn("missing required baselines", reason)


if __name__ == "__main__":
    unittest.main()
