"""The page answers from the game that is open, never from the one before it."""
import unittest
from datetime import date
from unittest.mock import MagicMock, patch

import polars as pl

import app as page
import test_page_sql_own_tables as sql_checks

PLAYER = '1000001'
SEATS = {'N': PLAYER, 'E': '1000002', 'S': '1000003', 'W': '1000004'}


class SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


def game(session_id, boards):
    n = len(boards)
    return pl.DataFrame({
        'Board': boards, 'Contract': ['3NN'] * n, 'Result': [0] * n, 'Tricks': [9] * n, 'Score_NS': [400] * n, 'Pct_NS': [0.5] * n,
        'Par_NS': [400] * n, 'session_id': [session_id] * n, 'section_name': ['A'] * n, 'PBN': ['N:'] * n, 'Date': [date(2026, 1, 1)] * n,
        'Pair_Number_NS': [1] * n, 'Pair_Number_EW': [2] * n, 'Declarer_ID': [PLAYER] * n, 'Declarer_Direction': ['N'] * n,
        **{f'Player_ID_{seat}': [number] * n for seat, number in SEATS.items()},
        **{f'Player_Name_{seat}': [f'player {seat}'] * n for seat in SEATS},
    })


class GameSwitchTests(unittest.TestCase):
    def setUp(self):
        self.state = SessionState(single_dummy_sample_count=10, show_sql_query=False, con_register_name='self')
        self.games = {101: game(101, [1, 2, 3]), 102: game(102, [7, 8])}
        for patcher in (
            patch.object(page.st, 'session_state', self.state), patch.object(page.st, 'status', MagicMock()),
            patch.object(page.streamlitlib, 'ShowDataFrameTable'),
            patch.object(page, 'open', create=True),       # the page writes df_schema.sql
            patch.object(page.club_api, 'session_augmented_dataframe', self.fetch),
            patch.object(page.club_api, 'player_club_games', return_value={}), patch.object(page.club_api, 'player_tournament_sessions', return_value={}),
            patch.object(page, 'Predict_Game_Results', lambda df, *_: df.with_columns(pl.lit(0.6).alias('Pct_NS_Pred'))),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        page.reset_game_data()

    def fetch(self, session_id, player_id):
        if isinstance(self.games[session_id], Exception):
            raise self.games[session_id]
        return self.games[session_id], 'test'

    def boards(self):
        """Read once as a report table and once as the visitor's SQL."""
        app = object.__new__(page.BridgeGamePostmortemChatbot)
        answers = [app.ShowDataFrameTable(None, 'report', query='SELECT Board FROM self ORDER BY Board'),
                   page.ShowDataFrameTable(None, 'sql', query='SELECT Board FROM self ORDER BY Board')]
        self.assertEqual(answers[0]['Board'].to_list(), answers[1]['Board'].to_list())
        return answers[0]['Board'].to_list()

    def test_each_game_shows_its_own_boards(self):
        page.change_game_state(PLAYER, 101)
        self.assertEqual(self.boards(), [1, 2, 3])
        page.change_game_state(PLAYER, 102)
        self.assertEqual(self.boards(), [7, 8])

    def test_a_switch_that_is_stopped_shows_the_game_before(self):
        """A click ends the run that is loading a game."""
        page.change_game_state(PLAYER, 101)
        before = dict(self.state)
        for stopped_in in ('open_game_table', 'Predict_Game_Results'):
            self.state.ai_predictions_requested = stopped_in == 'Predict_Game_Results'
            with self.subTest(stopped_in=stopped_in), patch.object(page, stopped_in, side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
                page.change_game_state(PLAYER, 102)
            self.assertEqual(self.boards(), [1, 2, 3])
            for name in ('session_id', 'game_results_url', 'game_description', 'game_date', 'pair_id', 'df'):
                self.assertIs(self.state[name], before[name], name)

    def test_a_player_that_cannot_be_read_closes_the_game_before(self):
        page.change_game_state(PLAYER, 101)
        with patch.object(page, 'change_game_state', return_value=False), patch.object(page.st, 'error'), patch.object(page.st, 'info') as waiting:
            page._activate_player_id('1000009', '1000009')
            self.assertIsNone(object.__new__(page.BridgeGamePostmortemChatbot).ShowDataFrameTable(None, 'report', query='SELECT Board FROM self'))
        waiting.assert_called_once()

    def test_a_game_without_a_report_says_why(self):
        """The player stays with his list of games, and the game shown before answers for nothing."""
        why = 'There is no report for this game: ACBL does not have the hands, and a report needs them.'
        self.games[104] = page.club_api.ClubApiClientError(why, hint='unavailable_reason=no_deals', status_code=422)
        listed = {104: ('', 'https://my.acbl.org/club-results/details/104', '104, 2026-01-03, Club, Open Pairs')}
        report = object.__new__(page.BridgeGamePostmortemChatbot)
        for name, player, choose in (
            ('number entered', '1000009', lambda: page._activate_player_id('1000009', '1000009')),
            ('chosen in the list', PLAYER, page.club_session_id_change),
        ):
            page.change_game_state(PLAYER, 101)
            self.state.update(game_urls_d={PLAYER: listed}, tournament_session_urls_d={PLAYER: {}}, club_session_ids_selectbox='Latest, 104', sql_query_mode=True)
            with self.subTest(name), patch.object(page.club_api, 'player_club_games', return_value=listed), patch.object(page.st, 'info') as info, patch.object(page.st, 'error') as error:
                choose()
                self.assertFalse(self.state.get('player_id_validation_failed'))
                self.assertEqual((self.state.player_id, self.state.session_id, self.state.df), (player, 104, None))
                self.assertEqual(self.state.game_urls_d[player], listed)
                info.reset_mock()
                report.write_report()
                info.assert_called_once_with(why)
                error.assert_not_called()
                self.assertIsNone(report.ShowDataFrameTable(None, 'report', query='SELECT Board FROM self'))
                report.chat_input_on_submit()
                self.assertFalse(self.state.sql_query_mode)      # still the page with the reason
        with patch.object(page, 'open_game_table', side_effect=KeyboardInterrupt), self.assertRaises(KeyboardInterrupt):
            page.change_game_state(PLAYER, 102)                  # stopped by a click
        self.assertEqual((self.state.session_id, self.state.no_report.why), (104, why))
        page.change_game_state(PLAYER, 102)
        self.assertIsNone(self.state.no_report)
        self.assertEqual(self.boards(), [7, 8])

    def test_boards_of_a_partner_without_a_number_count(self):
        boards = [1, 2, 3, 4]
        self.games[103] = game(103, boards).with_columns(
            pl.lit(None, pl.String).alias('Player_ID_S'), pl.Series('Declarer_Direction', ['N', 'S', 'E', None]),
            pl.Series('Declarer_ID', [PLAYER, None, SEATS['E'], None]), pl.Series('Contract', ['3NN', '3NS', '3NE', 'PASS']))
        page.change_game_state(PLAYER, 103)
        expected = {'Boards_I_Declared': [1], 'Boards_Partner_Declared': [2], 'Boards_We_Declared': [1, 2], 'Boards_Opponent_Declared': [3]}
        rebuilt = page.ensure_board_flags(self.state.df.drop(*expected))
        for flag, declared in expected.items():
            self.assertEqual(self.state.df.filter(pl.col(flag))['Board'].sort().to_list(), declared, flag)
            self.assertEqual(rebuilt.filter(pl.col(flag))['Board'].sort().to_list(), declared, flag)

    def test_from_self_in_any_spacing(self):
        page.change_game_state(PLAYER, 101)
        for sql in ('SELECT Board FROM\nself', 'SELECT Board FROM  self', 'SELECT Board from "self"', 'SELECT Board', 'SELECT s.Board FROM\n  self s'):
            with self.subTest(sql=sql):
                answer = page.ShowDataFrameTable(None, 'sql', query=sql)
                self.assertEqual(sorted(answer['Board'].to_list()), [1, 2, 3])

    def test_predictions_are_added_and_the_hand_expectations_stay(self):
        page.change_game_state(PLAYER, 101)
        self.state.hand_expectations_df = pl.DataFrame({'Board': [1]})
        page.get_db_connection().register('hand_expectations', self.state.hand_expectations_df)
        self.state.hand_expectations_attached = True
        page.run_ai_predictions_now()
        self.assertEqual(page.ShowDataFrameTable(None, 'k', query='SELECT DISTINCT Pct_NS_Pred FROM self')['Pct_NS_Pred'].to_list(), [0.6])
        self.assertEqual(page.ShowDataFrameTable(None, 'k', query='SELECT Board FROM hand_expectations')['Board'].to_list(), [1])

    def test_the_connection_is_locked_after_every_switch(self):
        def locked():
            connection = self.state.db_connection
            sql_checks.PageSqlTests('test_connection_opened_by_the_page_class').check(lambda: connection)

        page.change_game_state(PLAYER, 101)
        locked()
        page.change_game_state(PLAYER, 102)
        locked()
        page.run_ai_predictions_now()
        locked()


if __name__ == '__main__':
    unittest.main()
