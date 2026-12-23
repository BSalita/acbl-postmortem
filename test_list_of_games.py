"""The list of games survives the choice of an older one, and "latest" is said only of the latest."""
import unittest
from datetime import date
from unittest.mock import MagicMock, patch

import app as page
from test_page_game_switch import PLAYER, SessionState, game

CLUB = {103: ('my', 'url 103', '103, 2026-03-01, Club C'), 102: ('my', 'url 102', '102, 2026-02-01, Club B'), 101: ('my', 'url 101', '101, 2026-01-01, Club A')}
TOURNAMENT = {'T-1': ('api', 'url T-1', '2025-12-01, Regional', {})}


class ListOfGamesTests(unittest.TestCase):
    def setUp(self):
        self.state = SessionState(single_dummy_sample_count=10, show_sql_query=False, con_register_name='self')
        self.live, self.saved = 0, 0
        self.games = {session: game(session, [1, 2]) for session in (99, 101, 102, 103, 'T-1')}
        self.fails = False

        def listing(entries):
            def fetch(player_id, prefer_fresh=True, progress=None):
                self.live, self.saved = self.live + prefer_fresh, self.saved + (not prefer_fresh)
                if self.fails:
                    raise page.club_api.ClubApiClientError('down')
                return dict(entries)
            return fetch

        for patcher in (
            patch.object(page.st, 'session_state', self.state), patch.object(page.st, 'status', MagicMock()), patch.object(page.st, 'error'),
            patch.object(page.st, 'query_params', {}), patch.object(page, 'open', create=True), patch.object(page.streamlitlib, 'ShowDataFrameTable'),
            patch.object(page.club_api, 'session_augmented_dataframe', lambda session_id, player_id: (self.games.get(session_id), 'test')),
            patch.object(page.club_api, 'player_club_games', listing(CLUB)),
            patch.object(page.club_api, 'player_tournament_sessions', listing(TOURNAMENT)),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        page.reset_game_data()

    def shown(self):
        """(ids in the club list, the first one's label, tournament sessions, the address)"""
        page.sync_url_params_from_state()
        games, sessions = self.state.game_urls_d[PLAYER], self.state.tournament_session_urls_d[PLAYER]
        return ([key for key, _ in page._ordered_result_entries(games)], page._result_select_options(games, page._lists_up_to_date(PLAYER))[0].split(',')[0],
                list(sessions), page.st.query_params.get('session_id'))

    def test_an_older_game_from_the_list(self):
        self.assertTrue(page.change_game_state(PLAYER, None))
        self.assertEqual(self.shown(), ([103, 102, 101], 'Latest', ['T-1'], 'latest'))
        self.state.club_session_ids_selectbox = '102, 102, 2026-02-01, Club B'
        page.club_session_id_change()
        self.assertEqual(self.state.session_id, 102)
        self.assertEqual(self.shown(), ([103, 102, 101], 'Latest', ['T-1'], '102'))
        self.state.tournament_session_ids_selectbox = 'Latest, 2025-12-01, Regional'
        page.tournament_session_id_change()
        self.assertEqual(self.shown(), ([103, 102, 101], 'Latest', ['T-1'], 'T-1'))
        self.assertEqual((self.live, self.saved), (2, 0))       # both lists were asked for once

    def test_a_link_to_an_older_game(self):
        self.assertTrue(page.change_game_state(PLAYER, 101))
        self.assertEqual(self.shown(), ([103, 102, 101], '103', ['T-1'], '101'))
        self.assertEqual((self.live, self.saved), (0, 2))       # saved results only, nothing is fetched live for a link
        self.assertTrue(page.change_game_state(PLAYER, None))   # the latest game needs the live lists
        self.assertEqual((self.live, self.shown()), (2, ([103, 102, 101], 'Latest', ['T-1'], 'latest')))

    def test_a_link_to_a_game_that_is_not_in_the_list(self):
        self.assertTrue(page.change_game_state(PLAYER, 99))
        self.assertEqual(self.shown(), ([103, 102, 101, 99], '103', ['T-1'], '99'))

    def test_a_link_opens_also_when_the_lists_cannot_be_read(self):
        self.fails = True
        self.assertTrue(page.change_game_state(PLAYER, 101))
        self.assertEqual(self.shown(), ([101], '101', [], '101'))

    def test_a_link_to_a_game_of_somebody_else(self):
        self.games[99] = game(99, [1]).with_columns(**{f'Player_ID_{seat}': page.pl.lit('5') for seat in 'NESW'})
        self.assertTrue(page.change_game_state(PLAYER, 99))
        self.assertEqual(self.state.session_id, 103)            # the player's latest game
        self.assertEqual(self.shown(), ([103, 102, 101], 'Latest', ['T-1'], 'latest'))

    def test_a_game_that_cannot_be_opened_closes_the_one_before(self):
        page.change_game_state(PLAYER, None)
        self.games[102] = None
        self.state.club_session_ids_selectbox = '102, 102, 2026-02-01, Club B'
        page.club_session_id_change()
        self.assertIsNone(self.state.session_id)
        self.assertIsNone(self.state.df)
        self.assertNotIn('db_connection', self.state)


if __name__ == '__main__':
    unittest.main()
