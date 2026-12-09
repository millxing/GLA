import sys
import unittest
from pathlib import Path
from unittest import mock

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from admin import pbp_game_states as states
from services import pbp_boxscore


class PBPEventOrderingTest(unittest.TestCase):
    def test_late_action_numbers_do_not_move_third_quarter_events_to_fourth(self):
        fixture = Path(__file__).parent / 'fixtures' / 'pbp_chi_nyk_0022600177.csv'
        raw = states._load_pbp_df(fixture)
        ordered, _ = states._prepare_events_for_processing(raw)
        displaced = ordered[ordered.actionId.isin([411, 412, 413])]
        self.assertEqual(displaced.period.tolist(), [3, 3, 3])

        meta = {
            'season': '2026-27', 'game_id': '0022600177',
            'game_date': '2026-11-04', 'game_type': 'regular_season',
            'phase': 'regular', 'home_team_id': 1610612752,
            'road_team_id': 1610612741, 'home_team': 'NYK', 'road_team': 'CHI',
        }
        with (
            mock.patch.object(pbp_boxscore, '_load_game_metadata', return_value=meta),
            mock.patch.object(pbp_boxscore, '_load_game_pbp_df', return_value=(ordered, 'fixture')),
            mock.patch.object(pbp_boxscore, '_fetch_game_rotation', side_effect=RuntimeError('unavailable')),
            mock.patch.object(pbp_boxscore, '_build_segment_include_map', return_value=None),
            mock.patch.object(pbp_boxscore, '_apply_official_starter_info', side_effect=lambda **kw: kw['starter_info']),
        ):
            result = pbp_boxscore.compute_pbp_traditional_boxscore('2026-27', '0022600177', 'q4')
        self.assertEqual(result['minutes_plus_minus_source'], 'pbp_segmented:q4')
        for side, points, differential in [('home_players', 22, -20), ('road_players', 26, 20)]:
            rows = result[side]
            self.assertTrue(all(row['minutes'] != '0:00' for row in rows))
            self.assertEqual(sum(row['pts'] for row in rows), points)
            self.assertEqual(sum(row['plus_minus'] for row in rows), differential)
        # Official GameRotation Q4 stint totals, including substitutions
        # between free throws at the same clock time.
        expected = {
            'Knecht': -4, 'Wiseman': -7, 'Alvarado': -6, 'Dadiet': -6,
            'Diawara': 0, 'Clarkson': -2, 'Kolek': 2, 'Drummond': 3,
            'Miller': 4, 'Williams': 4, 'Sellers': 6, 'Hawkins': 5,
            'Swain': 5, 'Buzelis': -1, 'Giddey': -1, 'Essengue': -2,
        }
        self.assertEqual({r['player_name'].split('. ')[-1]: r['plus_minus'] for r in
                          result['home_players'] + result['road_players']}, expected)

    def test_unsupported_period_backtrack_is_still_repaired(self):
        raw = pd.DataFrame([
            {'actionNumber': 1, 'actionId': 1, 'period': 4, 'clock': 'PT01M00S', 'actionType': 'Made Shot'},
            {'actionNumber': 2, 'actionId': 2, 'period': 3, 'clock': 'PT00M50S', 'actionType': 'Rebound'},
            {'actionNumber': 3, 'actionId': 3, 'period': 4, 'clock': 'PT00M40S', 'actionType': 'Made Shot'},
        ])
        ordered, anomalies = states._prepare_events_for_processing(raw)
        self.assertEqual(ordered.period.tolist(), [4, 4, 4])
        self.assertEqual(anomalies['period_backtracks_in_feed'], 1)

    def test_buzzer_technical_free_throw_after_period_end_is_counted(self):
        # PHX @ NJN 0020200295: the technical (actionIds 124-125) is listed after
        # "End of 1st Period" but keeps period 1 and clock 0:00.
        cols = ['gameId', 'actionNumber', 'actionId', 'period', 'clock', 'teamId', 'personId',
                'description', 'actionType', 'subType', 'shotResult', 'shotValue', 'isFieldGoal',
                'scoreHome', 'scoreAway']
        rows = [
            ['0020200295', 1, 1, 1, 'PT12M00.00S', 0, 0, 'Start of 1st Period', 'period', 'start', '', 0, 0, 0, 0],
            ['0020200295', 114, 122, 1, 'PT00M00.10S', 1610612751, 2447, "MISS Slay 63' 3PT Jump Shot", 'Missed Shot', 'Jump Shot', 'Missed', 3, 1, 20, 18],
            ['0020200295', 115, 123, 1, 'PT00M00.00S', 0, 1610612751, 'NETS Rebound', 'Rebound', 'Unknown', '', 0, 0, 20, 18],
            ['0020200295', 116, 126, 1, 'PT00M00.00S', 0, 0, 'End of 1st Period', 'period', 'end', '', 0, 0, 20, 18],
            ['0020200295', 117, 127, 2, 'PT12M00.00S', 0, 0, 'Start of 2nd Period', 'period', 'start', '', 0, 0, 20, 18],
            ['0020200295', 118, 124, 1, 'PT00M00.00S', 1610612751, 467, 'Kidd T.FOUL (P1.PN)', 'Foul', 'Technical', '', 0, 0, 20, 18],
            ['0020200295', 119, 125, 1, 'PT00M00.00S', 1610612756, 950, 'Marbury Free Throw Technical (7 PTS)', 'Free Throw', 'Free Throw Technical', 'Made', 1, 0, 20, 19],
            ['0020200295', 120, 128, 2, 'PT11M36.00S', 1610612756, 448, 'MISS Outlaw  Layup', 'Missed Shot', 'Layup Shot', 'Missed', 2, 1, 20, 19],
            ['0020200295', 122, 130, 2, 'PT00M00.00S', 0, 0, 'End of 2nd Period', 'period', 'end', '', 0, 0, 20, 19],
            ['0020200295', 123, 131, 2, 'PT00M00.00S', 0, 1610612756, 'Team free throw row', 'Free Throw', 'Free Throw', '', 0, 0, None, None],
        ]
        events = pd.DataFrame(rows, columns=cols)
        game_row = pd.Series({
            'game_id': '0020200295', 'game_id_norm': '0020200295', 'game_date': '2002-11-27',
            'game_type': 'regular_season', 'team_id_home': 1610612751, 'team_abbreviation_home': 'NJN',
            'team_name_home': 'New Jersey Nets', 'team_id_road': 1610612756,
            'team_abbreviation_road': 'PHX', 'team_name_road': 'Phoenix Suns',
            **{f'{stat}_{side}': 0 for side in ('home', 'road') for stat in (
                'fgm', 'fga', 'fg3m', 'fg3a', 'ftm', 'fta', 'oreb', 'dreb', 'reb', 'ast',
                'stl', 'blk', 'tov', 'pf', 'pts', 'plus_minus')},
        })
        payload = states._build_game_payload(
            season='2002-03', phase='regular', game_row=game_row, events_df=events,
            pbp_file=Path('fixture'), pbp_source='fixture')
        by_desc = {e['description']: e for e in payload['events']}
        ft = by_desc['Marbury Free Throw Technical (7 PTS)']
        self.assertFalse(ft['event_quarantined'])
        self.assertEqual(ft['period'], 1)
        self.assertEqual((payload['final_state']['ftm_road'], payload['final_state']['fta_road']), (1, 1))
        # A team-id free-throw row after the end row (like "PACERS Free Throw" in
        # 0020500121) is junk and stays quarantined.
        self.assertTrue(by_desc['Team free throw row']['event_quarantined'])


if __name__ == '__main__':
    unittest.main()
