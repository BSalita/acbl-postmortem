"""A results service that does not answer is reported; it does not look like a player without games."""
import unittest
from unittest import mock

from fastapi.testclient import TestClient

import acbl_club_api_client as club_api
import acbl_postmortem_api_server as api
import acbl_postmortem_service as service

DOWN = club_api.ClubApiClientError("ACBL club API unreachable at http://inside:1234")
CLUB = {"200": ("", "url", "200, 2026-05-01, Club, Pairs, 50%")}
TOURNAMENT = {"T-1": ("", "url", "2026-04-01, Regional", {"date": "2026-04-01"})}


class ResultsServiceDownTests(unittest.TestCase):
    def ask(self, path, club, tournament, frame=DOWN, **params):
        service._SESSION_LISTS.clear()
        service._SESSION_LIST_STATUS.clear()
        opened = []

        def answer(value):
            def call(*args, **settings):
                opened.append(args[0])
                if isinstance(value, Exception):
                    raise value
                return value
            return call

        with mock.patch.object(club_api, "player_club_games", answer(club)), mock.patch.object(club_api, "player_tournament_sessions", answer(tournament)), \
                mock.patch.object(club_api, "session_augmented_dataframe", answer(frame)):
            got = TestClient(api.app, raise_server_exceptions=False).get(f"/acbl-postmortem/{path}", params={"player_id": "1000001", **params})
        self.assertNotIn("inside:1234", got.text)
        return got.status_code, got.json() if got.headers["content-type"].startswith("application/json") else got.text, opened

    def test_no_list_at_all(self):
        code, answer, _ = self.ask("sessions", DOWN, DOWN)
        self.assertEqual(code, 503)
        self.assertIn("club games and tournament sessions could not be read", answer["detail"])

    def test_half_a_list_says_so(self):
        code, answer, _ = self.ask("sessions", DOWN, TOURNAMENT)
        self.assertEqual((code, answer["count"]), (200, 1))
        self.assertIn("club games could not be read", answer["incomplete"])

    def test_the_other_half_without_games_is_not_an_empty_list(self):
        self.assertEqual(self.ask("sessions", DOWN, {})[0], 503)

    def test_a_whole_list_has_no_such_line(self):
        code, answer, _ = self.ask("sessions", CLUB, TOURNAMENT)
        self.assertEqual((code, answer["count"], "incomplete" in answer), (200, 2, False))
        no_tournaments = club_api.ClubApiClientError("none", status_code=404)
        code, answer, _ = self.ask("sessions", CLUB, no_tournaments)
        self.assertEqual((code, answer["count"], "incomplete" in answer), (200, 1, False))
        self.assertEqual(self.ask("sessions", {}, no_tournaments)[1]["count"], 0)

    def test_the_latest_game_is_not_taken_from_half_a_list(self):
        code, answer, opened = self.ask("boards", DOWN, TOURNAMENT)
        self.assertEqual(code, 503)
        self.assertIn("latest game is not known", answer["detail"])
        self.assertNotIn("T-1", opened)

    def test_a_named_session(self):
        code, answer, opened = self.ask("boards", DOWN, DOWN, session_id="T-1")
        self.assertEqual((code, opened), (503, ["T-1"]))
        self.assertIn("does not answer just now", answer["detail"])
        refused = club_api.ClubApiClientError("session number expected", status_code=400)
        self.assertEqual(self.ask("boards", CLUB, {}, refused, session_id="T-1")[:2], (422, {"detail": "session number expected"}))


if __name__ == "__main__":
    unittest.main()
