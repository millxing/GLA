"""Identity regressions for historical xRAPM lineup reconstruction."""
import sys
from pathlib import Path
import unittest
import tempfile
import numpy as np

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from admin.xrapm.design_matrix import build_offdef_possession_matrix, build_total_rapm_matrix
from admin.xrapm.possessions import parse_game_possessions
from admin.xrapm.stints import build_game_stints
from admin.xrapm.lineups import _name_index, _resolve_sub_in, reconstruct_game_lineups


class LineupIdentityTest(unittest.TestCase):
    def box(self, names=None):
        names = names or {i: f'Home {i}' for i in range(1, 8)}
        return pd.DataFrame([
            dict(game_id='0021400001', team_id=team, player_id=pid,
                 player_name=name, starter_flag=(pid <= 5 or team == 2), minutes=10.)
            for team, players in [(1, names), (2, {i: f'Away {i}' for i in range(101, 106)})]
            for pid, name in players.items()
        ])

    def events(self, actions):
        return pd.DataFrame([
            dict(game_id='0021400001', event_number=i, period=period, clock=clock,
                 event_type=kind, team_id=team, player_id=pid, description=desc)
            for i, (period, clock, kind, team, pid, desc) in enumerate(actions, 1)
        ])

    def reconstruct(self, actions, box=None):
        return reconstruct_game_lineups(self.events(actions), self.box() if box is None else box,
            game_id='0021400001', season='2014-15', home_team_id=1, away_team_id=2)

    def test_real_historical_aliases(self):
        cases = [(203493, 'Reggie Bullock Jr.', 'Bullock'),
                 (203490, 'Otto Porter Jr.', 'Porter'),
                 (202710, 'Jimmy Butler III', 'Butler'),
                 (202683, 'Enes Freedom', 'Kanter'),
                 (2403, 'Nene Hilario', 'Nene'),
                 (201601, 'Luc Mbah a Moute', 'Mbah a Moute'),
                 (200761, 'Shawne Williams', 'Shaw. Williams'),
                 (202693, 'Markieff Morris', 'Mark Morris'),
                 (1627815, 'Sheldon Mac', 'McClellan'),
                 (1897, 'Metta World Peace', 'Artest'),
                 (201965, 'Jeff Ayres', 'Pendergraph'),
                 (2397, 'Ming Yao', 'Ming'),
                 (201146, 'Jianlian Yi', 'Jianlian'),
                 (2775, 'Seung-Jin Ha', 'Seung-Jin'),
                 (1627753, 'Zhou Qi', 'Zhou'),
                 (1917, 'Wang Zhi-zhi', 'Wang'),
                 (1642905, 'Hansen Yang', 'Hansen')]
        for pid, name, short in cases:
            with self.subTest(name=name):
                b=pd.DataFrame([dict(team_id=1, player_id=pid, player_name=name)])
                self.assertEqual(_resolve_sub_in(1, f'SUB: {short} FOR Other', _name_index(b)), pid)

    def test_names_stay_ambiguous_and_first_names_are_not_general_aliases(self):
        b=self.box({1:'Marcus Morris Sr.',2:'Markieff Morris',3:'John Smith',4:'John Brown'})
        names=_name_index(b)
        self.assertIsNone(_resolve_sub_in(1,'SUB: Morris FOR Other',names))
        self.assertIsNone(_resolve_sub_in(1,'SUB: John FOR Other',names))
        self.assertEqual(_resolve_sub_in(1,'SUB: Mark Morris FOR Other',names),2)
        self.assertEqual(_resolve_sub_in(1,'SUB: Marc Morris FOR Other',names),1)

    def test_suffix_reconstruction_has_correct_identity(self):
        b=self.box({**{i:f'Home {i}' for i in range(1,6)},6:'Jimmy Butler III'})
        r=self.reconstruct([(1,'PT6M00S','substitution',1,5,'SUB: Butler FOR Home 5'),
                            (1,'PT0M00S','period',0,0,'')],b)
        self.assertEqual(r.iloc[-1].home_players,[1,2,3,4,6])
        self.assertTrue(r.valid_lineup.all())

    def test_context_resolves_same_team_surname(self):
        b=self.box({1:'Marcus Morris Sr.',2:'Home Two',3:'Home Three',4:'Home Four',5:'Home Five',6:'Markieff Morris'})
        r=self.reconstruct([(1,'PT6M00S','substitution',1,1,'SUB: Morris FOR Morris Sr.'),
                            (1,'PT0M00S','period',0,0,'')],b)
        self.assertEqual(r.iloc[-1].home_players,[2,3,4,5,6])
        self.assertTrue(r.valid_lineup.all())

    def test_future_participation_disambiguates_substitution(self):
        b=self.box({1:'Home One',2:'Home Two',3:'Home Three',4:'Home Four',5:'Home Five',6:'Thomas Robinson',7:'Glenn Robinson III'})
        actions=[(1,'PT6M00S','substitution',1,5,'SUB: Robinson FOR Home Five'),
                 (1,'PT5M00S','2pt',1,7,'Robinson made shot'),
                 (1,'PT0M00S','period',0,0,'')]
        r=self.reconstruct(actions,b)
        self.assertEqual(r.iloc[-1].home_players,[1,2,3,4,7])
        self.assertTrue(r.valid_lineup.all())

    def test_ambiguous_period_never_chooses_lowest_player_id(self):
        b=self.box(); b['starter_flag']=False
        actions=[(2,f'PT{11-i}M00S','2pt',1,i,'shot') for i in range(1,5)]
        actions.append((2,'PT0M00S','period',0,0,''))
        r=self.reconstruct(actions,b)
        self.assertFalse(r.valid_lineup.any())
        self.assertEqual(r.iloc[-1].home_players,[1,2,3,4])
        self.assertIn('ambiguous',r.iloc[-1].error)

    def test_dnp_is_excluded_from_period_candidates(self):
        b=self.box({i:f'Home {i}' for i in range(1,7)}); b['starter_flag']=False
        b.loc[b.player_id.eq(1),'minutes']=0
        actions=[(2,f'PT{12-i}M00S','2pt',1,i,'shot') for i in range(2,6)]
        actions.append((2,'PT0M00S','period',0,0,''))
        r=self.reconstruct(actions,b)
        self.assertEqual(r.iloc[-1].home_players,[2,3,4,5,6])
        self.assertTrue(r.valid_lineup.all())

    def test_missing_period_substitution_is_invalid_instead_of_carried(self):
        actions=[(2,f'PT{12-i}M00S','2pt',1,i,'shot') for i in range(1,7)]
        actions.append((2,'PT0M00S','period',0,0,''))
        r=self.reconstruct(actions)
        self.assertFalse(r.valid_lineup.any())
        self.assertIn('inconsistent',r.iloc[-1].error)

    def test_split_substitutions_change_the_inferred_state(self):
        b=self.box({i:f'Home {i}' for i in range(1,7)}); b['starter_flag']=False
        actions=[(2,'PT6M00S','substitution',1,5,'SUB out: Home 5'),
                 (2,'PT6M00S','substitution',1,6,'SUB in: Home 6')]
        actions += [(2,f'PT4M{60-i:02d}S','2pt',1,i,'shot') for i in range(1,5)]
        actions += [(2,'PT0M00S','period',0,0,'')]
        r=self.reconstruct(actions,b)
        self.assertEqual(r.iloc[0].home_players,[1,2,3,4,5])
        self.assertEqual(r.iloc[-1].home_players,[1,2,3,4,6])
        self.assertTrue(r.loc[r.end_elapsed.gt(r.start_elapsed), 'valid_lineup'].all())

    def test_same_clock_shots_use_event_order_even_after_parquet_reload(self):
        box=self.box({i:f'Home {i}' for i in range(1,7)})
        events=self.events([(1,'PT6M00S','2pt',1,5,'made shot'),
                            (1,'PT6M00S','substitution',1,5,'SUB: Home 6 FOR Home 5'),
                            (1,'PT6M00S','2pt',1,6,'made shot'),
                            (1,'PT0M00S','period',0,0,'')])
        events['points_scored']=[2,0,2,0]
        lineups=reconstruct_game_lineups(events,box,game_id='0021400001',season='2014-15',home_team_id=1,away_team_id=2)
        with tempfile.TemporaryDirectory() as folder:
            path=Path(folder)/'lineups.parquet'
            lineups.to_parquet(path)
            lineups=pd.read_parquet(path)
            possessions=parse_game_possessions(events,lineups,game_id='0021400001',season='2014-15',home_team_id=1,away_team_id=2)
            self.assertEqual(possessions.offense_players.tolist(),[[1,2,3,4,5],[1,2,3,4,6]])
            self.assertTrue(possessions.valid_lineup.all())
            stints=build_game_stints(lineups,possessions,events.assign(score_home=events.points_scored.cumsum(),score_away=0))
            self.assertEqual(stints.home_possessions.tolist(),[1,1])
            self.assertEqual(stints.points_home.tolist(),[2,2])
            self.assertEqual(stints.points_home.tolist(),[2,2])

    def test_bad_lineups_are_excluded_before_centering_both_matrices(self):
        good=dict(offense_players=[1,2,3,4,5],defense_players=[6,7,8,9,10],points_scored=2,valid_lineup=True)
        bad=[dict(good,valid_lineup=False,points_scored=100),
             dict(good,offense_players=[1,2,3,4]),
             dict(good,offense_players=[1,1,2,3,4]),
             dict(good,offense_players=[0,1,2,3,4]),
             dict(good,defense_players=[1,7,8,9,10]),
             dict(good,valid_lineup=np.nan)]
        possessions=pd.DataFrame([good,*bad])
        x,y,w,index=build_offdef_possession_matrix(possessions)
        self.assertEqual(x.shape,(1,20))
        self.assertEqual(y.tolist(),[0.])
        self.assertEqual(w.tolist(),[1.])
        stints=possessions.rename(columns={'offense_players':'home_players','defense_players':'away_players','points_scored':'points_home'})
        stints=stints.assign(home_possessions=1,away_possessions=1,points_away=0)
        x,y,w,index=build_total_rapm_matrix(stints)
        self.assertEqual(x.shape,(1,10))
        self.assertEqual(y.tolist(),[200.])
        self.assertEqual(w.tolist(),[1.])

    def test_bench_technical_does_not_force_a_player_on_court(self):
        box=self.box({i:f'Home {i}' for i in range(1,7)})
        box.loc[box.player_id.eq(6),'minutes']=0
        r=self.reconstruct([(1,'PT6M00S','foul',1,6,'Home 6 Technical foul'),
                            (1,'PT0M00S','period',0,0,'')],box)
        self.assertTrue(r.valid_lineup.all())
        self.assertEqual(r.iloc[-1].home_players,[1,2,3,4,5])

    def test_ambiguous_substitution_stays_unknown_without_supporting_evidence(self):
        box=self.box({1:'Home One',2:'Home Two',3:'Home Three',4:'Home Four',5:'Home Five',6:'Thomas Robinson',7:'Glenn Robinson III'})
        r=self.reconstruct([(1,'PT6M00S','substitution',1,5,'SUB: Robinson FOR Home Five'),
                            (1,'PT0M00S','period',0,0,'')],box)
        self.assertEqual(r.iloc[-1].home_players,[1,2,3,4])
        self.assertFalse(r.iloc[-1].valid_lineup)

    def test_late_corrected_action_at_substitution_clock_uses_departing_player(self):
        box=self.box({i:f'Home {i}' for i in range(1,7)})
        events=self.events([(1,'PT6M00S','substitution',1,5,'SUB: Home 6 FOR Home 5'),
                            (1,'PT6M00S','turnover',1,5,'Home 5 Bad Pass Turnover'),
                            (1,'PT5M00S','2pt',1,6,'Home 6 made shot'),
                            (1,'PT0M00S','period',0,0,'')])
        events['points_scored']=[0,0,2,0]
        lineups=reconstruct_game_lineups(events,box,game_id='0021400001',season='2014-15',home_team_id=1,away_team_id=2)
        self.assertTrue(lineups.valid_lineup.all())
        possessions=parse_game_possessions(events,lineups,game_id='0021400001',season='2014-15',home_team_id=1,away_team_id=2)
        self.assertEqual(possessions.offense_players.tolist(),[[1,2,3,4,5],[1,2,3,4,6]])
        self.assertTrue(possessions.valid_lineup.all())

    def test_team_turnover_and_bench_t_foul_do_not_become_player_constraints(self):
        box=self.box({i:f'Home {i}' for i in range(2,8)})
        box['starter_flag']=box.player_id.ne(7)
        r=self.reconstruct([(1,'PT6M00S','turnover',1,1,'HOME Turnover: Shot Clock'),
                            (1,'PT5M00S','foul',1,7,'Home 7 T.FOUL (P0.T2)'),
                            (1,'PT0M00S','period',0,0,'')],box)
        self.assertTrue(r.valid_lineup.all())
        self.assertEqual(r.iloc[-1].home_players,[2,3,4,5,6])

    def test_explicit_suffix_distinguishes_players_with_same_surname(self):
        b=self.box({1:'Jaren Jackson Jr.',2:'GG Jackson'})
        names=_name_index(b)
        self.assertIsNone(_resolve_sub_in(1,'SUB: Jackson FOR Other',names))
        self.assertEqual(_resolve_sub_in(1,'SUB: Jackson Jr. FOR Other',names),1)

    def test_explicit_last_second_entry_can_override_rounded_zero_minutes(self):
        box=self.box({i:f'Home {i}' for i in range(1,7)})
        box.loc[box.player_id.eq(6),'minutes']=0
        r=self.reconstruct([(1,'PT0M01S','substitution',1,5,'SUB: Home 6 FOR Home 5'),
                            (1,'PT0M00S','period',0,0,'')],box)
        self.assertEqual(r.iloc[-1].home_players,[1,2,3,4,6])
        self.assertTrue(r.valid_lineup.all())

    def test_appended_action_numbers_do_not_define_chronological_lineup_bounds(self):
        box=self.box({i:f'Home {i}' for i in range(1,7)})
        events=self.events([(1,'PT6M00S','substitution',1,5,'SUB: Home 6 FOR Home 5'),
                            (1,'PT6M00S','turnover',1,5,'Home 5 Bad Pass Turnover'),
                            (1,'PT5M00S','2pt',1,6,'Home 6 made shot'),
                            (1,'PT4M00S','substitution',1,6,'SUB: Home 5 FOR Home 6'),
                            (1,'PT3M00S','2pt',1,5,'Home 5 made shot'),
                            (1,'PT0M00S','period',0,0,'')])
        events['event_number']=[10,100,20,30,40,50]
        events['points_scored']=[0,0,2,0,2,0]
        lineups=reconstruct_game_lineups(events,box,game_id='0021400001',season='2014-15',home_team_id=1,away_team_id=2)
        possessions=parse_game_possessions(events,lineups,game_id='0021400001',season='2014-15',home_team_id=1,away_team_id=2)
        self.assertTrue(possessions.valid_lineup.all())
        self.assertEqual(possessions.offense_players.tolist(),[[1,2,3,4,5],[1,2,3,4,6],[1,2,3,4,5]])
        self.assertEqual(int(build_game_stints(lineups,possessions,events.assign(score_home=events.points_scored.cumsum(),score_away=0)).home_possessions.sum()),3)

    def test_free_throw_between_split_rows_does_not_invalidate_entire_period(self):
        box=self.box({i:f'Home {i}' for i in range(1,7)})
        events=self.events([(1,'PT6M00S','substitution',1,5,'SUB out: Home 5'),
                            (1,'PT6M00S','free throw',1,1,'Home 1 Free Throw 2 of 2'),
                            (1,'PT6M00S','substitution',1,6,'SUB in: Home 6'),
                            (1,'PT5M00S','2pt',1,6,'Home 6 made shot'),
                            (1,'PT0M00S','period',0,0,'')])
        events['points_scored']=[0,1,0,2,0]
        lineups=reconstruct_game_lineups(events,box,game_id='0021400001',season='2014-15',home_team_id=1,away_team_id=2)
        self.assertTrue(lineups.loc[lineups.end_elapsed.gt(lineups.start_elapsed),'valid_lineup'].all())
        self.assertFalse(lineups.error.str.contains('inconsistent').any())
        possessions=parse_game_possessions(events,lineups,game_id='0021400001',season='2014-15',home_team_id=1,away_team_id=2)
        self.assertTrue(possessions.iloc[-1].valid_lineup)
        self.assertEqual(possessions.iloc[-1].offense_players,[1,2,3,4,6])

    def test_event_boundaries_do_not_restart_scoreboard_at_each_period(self):
        box=self.box({i:f'Home {i}' for i in range(1,6)})
        events=self.events([(1,'PT11M00S','2pt',1,1,'Home 1 made shot'),
                            (1,'PT0M00S','period',0,0,''),
                            (2,'PT11M00S','2pt',1,1,'Home 1 made shot'),
                            (2,'PT0M00S','period',0,0,'')])
        events['points_scored']=[2,0,2,0]
        events['score_home']=[2,2,4,4];events['score_away']=0
        lineups=reconstruct_game_lineups(events,box,game_id='0021400001',season='2014-15',home_team_id=1,away_team_id=2)
        possessions=parse_game_possessions(events,lineups,game_id='0021400001',season='2014-15',home_team_id=1,away_team_id=2)
        stints=build_game_stints(lineups,possessions,events)
        self.assertEqual(stints.points_home.tolist(),[2,2])

if __name__=='__main__':
    unittest.main()
