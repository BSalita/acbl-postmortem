"""The API's SQL and the page's SQL box have the statistics apps' limits on time and memory (mlBridgeApiCommon)."""
import os
import unittest
from unittest.mock import patch

import polars as pl

import acbl_postmortem_service as service
import app as page

FRAME = pl.DataFrame({'Board': [1, 2]})
META = {}
# several seconds without a limit
LONG = 'SELECT COUNT(*) AS n FROM self, range(60000) a, range(60000) b WHERE hash(a.range, b.range) = 1'
LARGE = 'SELECT list(range) AS x FROM self, range(50000000)'


class SessionState(dict):
    def __getattr__(self, name):
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name, value):
        self[name] = value


class SqlLimitTests(unittest.TestCase):
    def test_api_sql_stops_at_the_time_limit(self):
        with patch.dict(os.environ, {'STATS_SQL_TIMEOUT_S': '0.5'}), self.assertRaisesRegex(ValueError, 'stopped after'):
            service.run_sql(FRAME, LONG, META)

    def test_api_sql_stops_at_the_memory_limit(self):
        small = {'STATS_SQL_MEMORY_LIMIT': '100MB', 'STATS_SQL_LARGE_MEMORY_LIMIT': '100MB'}
        with patch.dict(os.environ, small), self.assertRaisesRegex(ValueError, 'too much memory'):
            service.run_sql(FRAME, LARGE, META)

    def test_api_sql_returns_the_rows_asked_for(self):
        payload = service.run_sql(FRAME, 'SELECT Board, range AS n FROM self, range(3) ORDER BY Board, n', META, limit=2)
        self.assertEqual(payload['rows'], [{'Board': 1, 'n': 0}, {'Board': 1, 'n': 1}])
        self.assertEqual((payload['row_count'], payload['truncated']), (2, True))

    def test_api_batch_goes_on_after_the_time_limit(self):
        with patch.dict(os.environ, {'STATS_SQL_TIMEOUT_S': '0.5'}):
            first, second = service.run_sql_batch(FRAME, [LONG, 'SELECT COUNT(*) AS n FROM self'], META)
        self.assertIn('stopped after', first['error'])
        self.assertEqual(second['rows'], [{'n': 2}])

    def test_page_sql_stops_at_the_time_limit(self):
        state = SessionState(main_prompt_chat_input=LONG, sql_query_mode=True, sql_queries=[], player_id='1', df=FRAME,
                             con_register_name='self')
        errors = []

        def show(_df, query, key):
            try:
                page.get_db_connection().sql(query).pl()
            except Exception as exc:
                errors.append(type(exc).__name__)

        with (
            patch.dict(os.environ, {'STATS_SQL_TIMEOUT_S': '0.5'}),
            patch.object(page.st, 'session_state', state),
            patch.object(page, 'process_prompt_macros', side_effect=lambda text: text),
            patch.object(page, 'ShowDataFrameTable', side_effect=show),
        ):
            page.get_db_connection().register('self', FRAME)
            page.chat_input_on_submit()
            limit = page.get_db_connection().sql("SELECT current_setting('memory_limit')").fetchall()[0][0]
        self.assertEqual(errors, ['InterruptException'])
        self.assertIn(limit, ('7.4 GiB', '8.0 GB'))


if __name__ == '__main__':
    unittest.main()
