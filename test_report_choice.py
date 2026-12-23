"""The report a visitor chose stays until another game is opened."""
import pathlib
import unittest
from unittest.mock import MagicMock, patch

import app

FAVORITES = {'Buttons': {'Summarize': {'title': 'Full Postmortem', 'help': '', 'prompts': ['@a', '@b']},
                         'Summarize_Briefly': {'title': 'Brief Postmortem', 'help': '', 'prompts': ['@a']}},
             'SelectBoxes': {'Vetted_Prompts': {'a': {'title': 'a'}, 'b': {'title': 'b'}}}, 'ToolTips': {}}


class SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


class ReportChoiceTests(unittest.TestCase):
    def setUp(self):
        self.state = SessionState(player_id='1', session_id=7, game_urls_d={'1': {7: ('', '', '2026-01-01, x')}}, tournament_session_urls_d={'1': {}},
                                  favorites=FAVORITES, debug_favorites=None, button_title_default='Summarize', show_sql_query=False,
                                  player_id_default='1', app_datetime='', single_dummy_sample_count=10, sql_query_mode=False)
        sidebar = MagicMock(button=lambda title, help, key: key == self.clicked)
        for patcher in (patch.object(app.st, 'session_state', self.state), patch.object(app.st, 'sidebar', sidebar), patch.object(app, 'read_configs')):
            patcher.start()
            self.addCleanup(patcher.stop)

    def draw(self, clicked=None):
        self.clicked = clicked
        app.create_sidebar()
        return self.state.selected_button['title']

    def test_the_choice_stays(self):
        self.assertEqual(self.draw(), 'Full Postmortem')
        self.assertEqual(self.draw('Summarize_Briefly'), 'Brief Postmortem')
        self.assertEqual(self.draw(), 'Brief Postmortem')       # any other click
        self.assertEqual(self.draw('Summarize'), 'Full Postmortem')
        self.assertEqual(self.draw(), 'Full Postmortem')

    def test_another_game_opens_on_the_full_report(self):
        self.draw('Summarize_Briefly')
        with patch.object(app.club_api, 'player_club_games', return_value=None), patch.object(app.st, 'status'), patch.object(app.st, 'error'), \
                patch.object(app.st, 'markdown'):
            self.state.game_urls_d = {}
            app.change_game_state('1', None)
        self.state.update(session_id=7, game_urls_d={'1': {7: ('', '', '2026-01-01, x')}})
        self.assertEqual(self.draw(), 'Full Postmortem')


if __name__ == '__main__':
    unittest.main()
