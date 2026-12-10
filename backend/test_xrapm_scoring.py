"""Scoring regression fixtures are complete NBA PBP games with loader normalization."""
import sys
import unittest
import tempfile
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from admin.xrapm.canonical import build_pbp_events
from admin.xrapm.possessions import parse_game_possessions
from admin.xrapm.stints import build_game_stints, score_game_stints, scoring_quality
from admin.xrapm.pipeline import _read_intermediate
from admin.xrapm.paths import intermediate_path
from admin.xrapm.design_matrix import build_total_rapm_matrix


class ScoringTest(unittest.TestCase):
    def lineup(self, game='0020500001', home=1, away=2):
        return pd.DataFrame([dict(game_id=game, season='2005-06', segment_id=0,
            start_elapsed=0., end_elapsed=2880., home_team_id=home, away_team_id=away,
            home_players=[1,2,3,4,5], away_players=[6,7,8,9,10], valid_lineup=True)])

    def test_real_legacy_game_keeps_three_pointers(self):
        path = Path(__file__).parent / 'fixtures/xrapm/pbp_2005-06_0020500001.csv'
        raw = pd.read_csv(path)
        events = build_pbp_events(raw, pd.DataFrame([dict(game_id='0020500001')]))
        self.assertEqual(events.points_scored.sum(), 225)

    def test_foul_cannot_assign_free_throws_to_defense(self):
        events = pd.DataFrame([
            dict(game_id='0020500001', event_number=1, period=1, clock='PT11M00S',
                 event_type='foul', team_id=2, description='Shooting foul', points_scored=0),
            dict(game_id='0020500001', event_number=2, period=1, clock='PT11M00S',
                 event_type='free throw', team_id=1, description='Free Throw 1 of 1', points_scored=1),
        ])
        p = parse_game_possessions(events, self.lineup(), game_id='0020500001',
                                   season='2005-06', home_team_id=1, away_team_id=2)
        self.assertEqual(p.offense_team_id.tolist(), [1])
        self.assertEqual(p.points_scored.tolist(), [1])
        self.assertTrue(p.shooting_foul_flag.iloc[0])

    def test_period_start_sentinel_uses_period_score(self):
        lineups = pd.concat([self.lineup().assign(period=1, end_elapsed=720., start_event_order=-1, end_event_order=2),
                             self.lineup().assign(period=2, segment_id=1, start_elapsed=720., end_elapsed=1440.,
                                                  start_event_order=-1, end_event_order=4)])
        events = pd.DataFrame([
            dict(game_id='0020500001', event_number=n, period=p, clock=c, score_home=h, score_away=a)
            for n,p,c,h,a in [(1,1,'PT11M00S',2,0), (2,1,'PT0M00S',2,0),
                              (3,2,'PT11M00S',2,3), (4,2,'PT0M00S',2,3)]])
        stints = score_game_stints(lineups, events)
        self.assertEqual(stints.points_home.tolist(), [2,0])
        self.assertEqual(stints.points_away.tolist(), [0,3])

    def test_reversed_scoreboard_requires_scoring_team_evidence(self):
        events = pd.DataFrame([dict(game_id='0020500001', event_number=i, period=1,
                                    clock=f'PT{12-i}M00S', score_home=0, score_away=i*2,
                                    event_type='made shot', team_id=1) for i in range(1,12)])
        stints = score_game_stints(self.lineup(), events)
        self.assertEqual(stints.points_home.tolist(), [22])
        self.assertEqual(stints.points_away.tolist(), [0])
        self.assertTrue(stints.scoreboard_swapped.all())

    def test_training_rejects_unversioned_cached_targets(self):
        with tempfile.TemporaryDirectory() as root:
            for stage in ('stints', 'possessions'):
                path = intermediate_path(Path(root), stage, '2005-06', phase='regular', output_root_override=root)
                path.parent.mkdir(parents=True, exist_ok=True)
                pd.DataFrame([dict(points_scored=2)]).to_parquet(path)
                with self.assertRaisesRegex(ValueError, 'Stale xRAPM scoring'):
                    _read_intermediate(Path(root), stage, '2005-06', phase='regular', output_root=root)

    def test_unreconciled_scoring_is_excluded_from_matrix(self):
        stints = self.lineup().assign(home_possessions=10, away_possessions=10,
                                      points_home=12, points_away=10, scoring_valid=False)
        x, y, w, _ = build_total_rapm_matrix(stints)
        self.assertEqual(x.shape[0], 0)
        self.assertEqual(len(y), 0)

    def test_standard_team_possession_units(self):
        stints = self.lineup().assign(home_possessions=10., away_possessions=10., points_home=12, points_away=10)
        _, y, w, _ = build_total_rapm_matrix(stints)
        self.assertEqual(y.tolist(), [20.])
        self.assertEqual(w.tolist(), [10.])


    def test_real_games_reconcile_stints_and_possession_teams(self):
        for season, gid, home, away, hp, ap, end in [
            ('2005-06', '0020500001', 1610612755, 1610612749, 108, 117, 3180),
            ('2025-26', '0022500001', 1610612760, 1610612745, 125, 124, 3480),
        ]:
            with self.subTest(season=season):
                raw = pd.read_csv(Path(__file__).parent / f'fixtures/xrapm/pbp_{season}_{gid}.csv')
                events = build_pbp_events(raw, pd.DataFrame([dict(game_id=gid)]))
                self.assertEqual(events.points_scored.sum(), hp + ap)
                lineups = self.lineup(gid, home, away).assign(end_elapsed=end, valid_lineup=False)
                poss = parse_game_possessions(events, lineups, game_id=gid, season=season,
                                               home_team_id=home, away_team_id=away)
                self.assertEqual(poss.groupby('offense_team_id').points_scored.sum().to_dict(), {home: hp, away: ap})
                box = pd.DataFrame([dict(game_id=gid, team_id=home, possessions=100.),
                                    dict(game_id=gid, team_id=away, possessions=101.)])
                stints = build_game_stints(lineups, poss, events, box)
                self.assertEqual(stints.points_home.sum(), hp)
                self.assertEqual(stints.points_away.sum(), ap)
                self.assertAlmostEqual(stints.home_possessions.sum(), 100.)
                self.assertAlmostEqual(stints.away_possessions.sum(), 101.)

    def test_time_boundaries_invalid_lineups_and_final_buzzer(self):
        lineups = pd.concat([self.lineup().assign(end_elapsed=360.),
                            self.lineup().assign(segment_id=1, start_elapsed=360., valid_lineup=False)])
        events = pd.DataFrame([
            dict(game_id='0020500001', event_number=n, period=p, clock=c, score_home=h, score_away=a)
            for n,p,c,h,a in [(1,1,'PT7M00S',2,0), (2,1,'PT6M00S',2,3),
                              (3,1,'PT6M00S',2,0), (4,4,'PT0M00S',4,3)]])
        poss = pd.DataFrame(columns=['game_id','start_elapsed','offense_team_id','points_scored','garbage_time_flag'])
        stints = build_game_stints(lineups, poss, events)
        self.assertEqual(stints.points_home.tolist(), [2,2])
        self.assertEqual(stints.points_away.tolist(), [0,3])
        games = pd.DataFrame([dict(game_id='0020500001', home_team_id=1, away_team_id=2,
                                   official_points_home=4, official_points_away=3)])
        q = scoring_quality(stints, games, poss.assign(game_id=pd.Series(dtype=str)))
        self.assertEqual(q['exact_match_share'], 1.)
        self.assertTrue(stints.scoring_valid.all())
        games['official_points_home'] = 5
        q = scoring_quality(stints, games, poss)
        self.assertEqual(q['mismatched_game_ids'], ['0020500001'])
        self.assertFalse(stints.scoring_valid.any())

if __name__ == '__main__':
    unittest.main()
