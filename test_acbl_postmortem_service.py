from __future__ import annotations

import pathlib
import tempfile
import unittest
from unittest import mock

import polars as pl
from fastapi.testclient import TestClient

import acbl_postmortem_api_server as api
import acbl_postmortem_service as service


def _club_games(*rows: tuple[str, str]) -> dict:
    return {
        sid: ("", f"https://my.acbl.org/club-results/details/{sid}", f"{sid}, {date}, Club, Pairs, 50.00%")
        for sid, date in rows
    }


class LatestSessionTests(unittest.TestCase):
    def setUp(self) -> None:
        service._SESSION_LISTS.clear()

    def test_latest_club_session_is_ordered_by_game_date_not_session_id(self) -> None:
        games = _club_games(("99620", "2020-02-16"), ("993420", "2024-04-13"), ("985305", "2024-03-28"))
        with mock.patch.object(service.club_api, "player_club_games", return_value=games), \
                mock.patch.object(service.club_api, "player_tournament_sessions", return_value={}):
            sessions = service.list_available_postmortems("2663279")
        self.assertEqual([row["session_id"] for row in sessions], ["993420", "985305", "99620"])


class WhoDeclaredTests(unittest.TestCase):
    """A pair sits North-South at table 1 of section A; one partner has no ACBL number."""

    def session(self, north, south) -> pl.DataFrame:
        declarers = ["N", "S", "S", "E", "W", None]
        rows = {
            "section_name": ["A"] * 7,
            "Board": [1, 2, 3, 4, 5, 6, 1],
            "Pair_Number_NS": [1] * 6 + [2],
            "Pair_Number_EW": [1] * 6 + [2],
            "Contract": ["3NN", "4SS", "2HXS", "1NE", "5CW", "PASS", "3NS"],
            "Declarer_Direction": declarers + ["S"],
            "Player_ID_N": [north] * 6 + ["1000005"],
            "Player_ID_S": [south] * 6 + [None],
            "Player_ID_E": ["1000003"] * 7,
            "Player_ID_W": [None] * 7,
        }
        rows |= {f"Player_Name_{seat}": [f"Player {seat}"] * 7 for seat in "NESW"}
        numbers = {seat: rows[f"Player_ID_{seat}"][0] for seat in "NESW"}
        rows["Declarer_ID"] = [numbers.get(seat) for seat in declarers] + [None]
        return pl.DataFrame(rows)

    def declared(self, frame: pl.DataFrame, player_id: str, flag: str) -> list:
        out, _meta = service.personalize(frame, player_id)
        return out.filter(pl.col(flag))["Board"].to_list()

    def test_boards_of_a_partner_without_a_number_count(self) -> None:
        for frame, mine, partners in (
            (self.session("1000001", None), [1], [2, 3]),
            (self.session(None, "1000001"), [2, 3], [1]),
        ):
            self.assertEqual(self.declared(frame, "1000001", "Boards_I_Declared"), mine)
            self.assertEqual(self.declared(frame, "1000001", "Boards_Partner_Declared"), partners)
            self.assertEqual(self.declared(frame, "1000001", "Boards_We_Declared"), [1, 2, 3])
            self.assertEqual(self.declared(frame, "1000001", "Boards_Opponent_Declared"), [4, 5])

    def test_a_pair_with_two_numbers_is_counted_as_before(self) -> None:
        frame = self.session("1000001", "1000002")
        self.assertEqual(self.declared(frame, "1000002", "Boards_I_Declared"), [2, 3])
        self.assertEqual(self.declared(frame, "1000002", "Boards_Partner_Declared"), [1])
        self.assertEqual(self.declared(frame, "1000002", "Boards_We_Declared"), [1, 2, 3])


class SessionListCacheTests(unittest.TestCase):
    def setUp(self) -> None:
        service._SESSION_LISTS.clear()

    def test_second_lookup_within_ttl_reuses_the_list(self) -> None:
        games = _club_games(("993420", "2024-04-13"))
        with mock.patch.object(service.club_api, "player_club_games", return_value=games) as club,                 mock.patch.object(service.club_api, "player_tournament_sessions", return_value={}):
            first = service.list_available_postmortems("2663279")
            first[0]["session_id"] = "mutated"
            second = service.list_available_postmortems("2663279")
        self.assertEqual(club.call_count, 1)
        self.assertEqual(second[0]["session_id"], "993420")

    def test_expired_entry_is_fetched_again(self) -> None:
        games = _club_games(("993420", "2024-04-13"))
        with mock.patch.object(service.club_api, "player_club_games", return_value=games) as club,                 mock.patch.object(service.club_api, "player_tournament_sessions", return_value={}):
            service.list_available_postmortems("2663279")
            stamp, rows = service._SESSION_LISTS["2663279"]
            service._SESSION_LISTS["2663279"] = (stamp - service.SESSION_LIST_TTL_S - 1, rows)
            service.list_available_postmortems("2663279")
        self.assertEqual(club.call_count, 2)

    def test_the_list_says_which_tournament_sessions_have_no_report(self) -> None:
        why = "No report for this game: the player sat both North-South and East-West, and a report covers only one direction."
        sessions = {sid: ("", "", f"2026-01-0{day}, Regional, 51.25%", {"date": f"2026-01-0{day}", **extra}) for sid, day, extra in (("T-9", 3, {"no_report": why}), ("T-8", 2, {}))}
        with mock.patch.object(service.club_api, "player_club_games", return_value={}), \
                mock.patch.object(service.club_api, "player_tournament_sessions", return_value=sessions):
            rows = service.list_available_postmortems("1000001")
        self.assertEqual([(row["session_id"], row.get("no_report")) for row in rows], [("T-9", why), ("T-8", None)])

    def test_list_built_after_an_api_error_is_not_cached(self) -> None:
        games = _club_games(("993420", "2024-04-13"))
        with mock.patch.object(service.club_api, "player_club_games", return_value=games),                 mock.patch.object(
                    service.club_api,
                    "player_tournament_sessions",
                    side_effect=service.club_api.ClubApiClientError("down"),
                ):
            service.list_available_postmortems("2663279")
        self.assertNotIn("2663279", service._SESSION_LISTS)


class SqlBatchTests(unittest.TestCase):
    def test_batch_keeps_order_and_isolates_a_failing_statement(self) -> None:
        frame = pl.DataFrame({"Board": [1, 2, 3]})
        results = service.run_sql_batch(
            frame,
            ["SELECT COUNT(*) AS n FROM self", "SELECT Missing_Column FROM self", "SELECT MAX(Board) AS m"],
            {},
        )
        self.assertEqual(results[0]["rows"], [{"n": 3}])
        self.assertIn("Missing_Column", results[1]["error"])
        self.assertEqual(results[2]["rows"], [{"m": 3}])
        self.assertTrue(all("elapsed_s" in row for row in results))

    def test_endpoint_loads_once_with_predictions_when_any_statement_needs_them(self) -> None:
        frame = pl.DataFrame({"Board": [1], "Pct_NS_Pred": [0.5]})
        with mock.patch.object(service, "load_postmortem", return_value=(frame, {})) as load:
            response = TestClient(api.app).post(
                "/acbl-postmortem/sql-batch",
                json={
                    "player_id": "2663279",
                    "session_id": "993420",
                    "statements": ["SELECT Board FROM self", "SELECT AVG(Pct_NS_Pred) AS p FROM self"],
                },
            )
        self.assertEqual(response.status_code, 200)
        self.assertEqual(load.call_count, 1)
        self.assertTrue(load.call_args.kwargs["predictions"])
        self.assertEqual(len(response.json()["results"]), 2)

    def test_empty_batch_is_rejected(self) -> None:
        response = TestClient(api.app).post(
            "/acbl-postmortem/sql-batch",
            json={"player_id": "2663279", "statements": []},
        )
        self.assertEqual(response.status_code, 422)


class EloDirTests(unittest.TestCase):
    def test_elo_dir_comes_from_env(self) -> None:
        import acbl_session_predictions as predictions

        with mock.patch.dict("os.environ", {"ACBL_ELO_DIR": "/data"}):
            self.assertEqual(str(predictions.elo_dir()).replace("\\", "/"), "/data")

    def test_elo_dir_unset_fails_fast(self) -> None:
        import acbl_session_predictions as predictions

        with mock.patch.dict("os.environ", {"ACBL_ELO_DIR": ""}):
            with self.assertRaises(RuntimeError):
                predictions.elo_dir()


class ModelsInUseTests(unittest.TestCase):
    def test_without_the_file_every_model_is_the_pipelines(self) -> None:
        import acbl_session_predictions as predictions

        with tempfile.TemporaryDirectory() as folder:
            self.assertEqual(
                predictions.model_name(pathlib.Path(folder), "club", "Declarer_Direction"),
                "acbl_club_predicted_declarer_direction_torch_model",
            )

    def test_the_file_replaces_only_the_models_it_names(self) -> None:
        import acbl_session_predictions as predictions

        with tempfile.TemporaryDirectory() as folder:
            pathlib.Path(folder, predictions.MODELS_IN_USE).write_text(
                '{"acbl_club_predicted_contract_torch_model": "other"}', encoding="utf-8"
            )
            names = [
                predictions.model_name(pathlib.Path(folder), kind, "Contract")
                for kind in ("club", "tournament")
            ]
        self.assertEqual(names, ["other", "acbl_tournament_predicted_contract_torch_model"])

    def test_other_models_predict_a_remembered_session_again(self) -> None:
        import acbl_session_predictions as predictions

        frame = pl.DataFrame({"Pct_NS": [0.5]})
        service._PREDICTED_FRAMES.clear()
        with tempfile.TemporaryDirectory() as folder, mock.patch.object(
            service, "SAVED_MODELS_PATH", pathlib.Path(folder)
        ), mock.patch.object(predictions, "predict_game_results", return_value=frame) as predict:
            service._with_predictions(frame, "993420")
            service._with_predictions(frame, "993420")
            self.assertEqual(predict.call_count, 1)
            switch = pathlib.Path(folder, predictions.MODELS_IN_USE)
            switch.write_text('{"a": "b"}', encoding="utf-8")
            service._with_predictions(frame, "993420")
            self.assertEqual(predict.call_count, 2)
            switch.unlink()
            service._with_predictions(frame, "993420")
            self.assertEqual(predict.call_count, 2)
        service._PREDICTED_FRAMES.clear()

    def test_missing_ratings_get_the_mean_and_a_mark(self) -> None:
        import acbl_session_predictions as predictions

        schema = {
            "derived_features": {
                "Elo_Or_Mean": {"source": "Elo", "below": 800.0, "fill": 1500.0},
                "Elo_Missing": {"source": "Elo", "below": 800.0},
            },
            "numerical_feature_cols": ["Elo_Or_Mean", "Elo_Missing"],
            "feature_dtypes": {"Elo_Or_Mean": "Float32", "Elo_Missing": "Float32"},
        }
        for ratings in ([1600.0, None, float("nan"), 0.0, 1400.0], [1600, None, None, 0, 1400]):
            frame = predictions._model_input(pl.DataFrame({"Elo": ratings}), schema)
            self.assertEqual(frame["Elo_Or_Mean"].to_list(), [1600.0, 1500.0, 1500.0, 1500.0, 1400.0])
            self.assertEqual(frame["Elo_Missing"].to_list(), [0.0, 1.0, 1.0, 1.0, 0.0])
        self.assertEqual(frame["Elo"].to_list(), [1600, None, None, 0, 1400])


class PredictionColumnTests(unittest.TestCase):
    def test_prediction_favorites_need_predictions(self) -> None:
        for sql in (
            "SELECT AVG(Pct_NS_Pred) FROM self",
            "SELECT Pct_NS_Actual FROM self",
            "SELECT AVG(Pct_EW_Pred_Error) FROM self",
            "SELECT ANY_VALUE(Elo_R_NS_EventStart) FROM self",
            "SELECT Declarer_Direction_Pred FROM self",
        ):
            self.assertTrue(service.needs_predictions(sql), sql)

    def test_ordinary_favorites_do_not(self) -> None:
        for sql in ("SELECT Board, Contract, Pct_NS FROM self", "SELECT Predicted FROM self"):
            self.assertFalse(service.needs_predictions(sql), sql)

    def test_session_kind_matches_the_unified_api(self) -> None:
        self.assertEqual(service.session_kind("993420"), "club")
        self.assertEqual(service.session_kind("2402004-0101-1"), "tournament")


class SqlErrorTests(unittest.TestCase):
    def test_unknown_column_is_a_readable_422(self) -> None:
        frame = pl.DataFrame({"Board": [1]})
        with mock.patch.object(service, "load_postmortem", return_value=(frame, {})):
            response = TestClient(api.app).post(
                "/acbl-postmortem/sql",
                json={"player_id": "2663279", "sql": "SELECT Missing_Column FROM self"},
            )
        self.assertEqual(response.status_code, 422)
        self.assertIn("Missing_Column", response.json()["detail"])

    def test_prediction_sql_asks_for_predictions(self) -> None:
        frame = pl.DataFrame({"Pct_NS_Pred": [0.5]})
        with mock.patch.object(service, "load_postmortem", return_value=(frame, {})) as load:
            response = TestClient(api.app).post(
                "/acbl-postmortem/sql",
                json={"player_id": "2663279", "sql": "SELECT AVG(Pct_NS_Pred) AS p FROM self"},
            )
        self.assertEqual(response.status_code, 200)
        self.assertTrue(load.call_args.kwargs["predictions"])


class RawResultColumnTests(unittest.TestCase):
    def test_result_is_integer_in_sql_when_parquet_has_raw_strings(self) -> None:
        frame = pl.DataFrame(
            {
                "Result": pl.Series([0, 1, -1], dtype=pl.Int8),
                "result": ["=", "+1", "-1"],
                "Tricks": pl.Series([9, 10, 8], dtype=pl.Int16),
                "tricks_taken": ["9", "10", "8"],
            }
        )
        merged = service.club_api._merge_raw_result_columns(frame)
        self.assertEqual(merged.columns, ["Result", "Tricks"])
        result = service.run_sql(merged, "SELECT Result FROM self", {})
        self.assertEqual([row["Result"] for row in result["rows"]], [0, 1, -1])


if __name__ == "__main__":
    unittest.main()
