"""The SQL box is answered by the page's class, so the time limit has to be there."""
import os
import time
import unittest
from unittest.mock import MagicMock, patch

import polars as pl

import app as page
from test_sql_limits import SessionState


class SqlBoxTimeLimitTests(unittest.TestCase):
    def test_a_slow_question_stops(self):
        slow = 'SELECT COUNT(*) AS n FROM self, range(60000) a, range(60000) b WHERE hash(a.range, b.range) = 1'
        state = SessionState(main_prompt_chat_input=slow, sql_query_mode=True, sql_queries=[], player_id='1', con_register_name='self',
                             show_sql_query=False, df=pl.DataFrame({'Board': [1, 2]}))
        with patch.dict(os.environ, {'STATS_SQL_TIMEOUT_S': '0.5'}), patch.object(page.st, 'session_state', state), \
                patch.object(page.st, 'container', MagicMock()), patch.object(page.st, 'empty'), patch.object(page.st, 'text'), \
                patch.object(page.BridgeGamePostmortemChatbot, 'process_prompt_macros', lambda app, text: text), patch.object(page.st, 'error') as error:
            page.get_db_connection().register('self', state.df)
            started = time.monotonic()
            object.__new__(page.BridgeGamePostmortemChatbot).chat_input_on_submit()
        self.assertLess(time.monotonic() - started, 5)
        self.assertIn('nterrupt', error.call_args.args[0])


if __name__ == '__main__':
    unittest.main()
