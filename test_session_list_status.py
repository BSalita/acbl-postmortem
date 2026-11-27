"""The session list says when ACBL's site could not be read live (refresh_failed, history_as_of)."""

from __future__ import annotations

import unittest
from unittest import mock

from fastapi.testclient import TestClient

import acbl_club_api_client as club_api
import acbl_postmortem_api_server as api
import acbl_postmortem_service as service

GAMES = {"993420": ("", "https://my.acbl.org/club-results/details/993420", "993420, 2024-04-13, Club, Pairs, 50%")}


def _club(meta):
    def fake(player_id, limit=2000, prefer_fresh=True, progress=None, meta_out=None):
        if meta_out is not None:
            meta_out.update(meta)
        return GAMES
    return fake


class SessionListStatusTests(unittest.TestCase):
    def setUp(self) -> None:
        service._SESSION_LISTS.clear()
        service._SESSION_LIST_STATUS.clear()

    def test_failed_refresh_is_reported_with_the_history_date(self) -> None:
        meta = {"refresh_failed": True, "fetched_at": "2026-11-20T06:00:00Z", "refresh_error": "browser busy"}
        with mock.patch.object(service.club_api, "player_club_games", side_effect=_club(meta)), \
                mock.patch.object(service.club_api, "player_tournament_sessions", return_value={}):
            answer = TestClient(api.app).get("/acbl-postmortem/sessions", params={"player_id": "2663279"}).json()
        self.assertEqual(answer["count"], 1)
        self.assertTrue(answer["refresh_failed"])
        self.assertEqual(answer["history_as_of"], "2026-11-20T06:00:00Z")
        self.assertEqual(answer["refresh_error"], "browser busy")

    def test_live_list_is_not_flagged(self) -> None:
        with mock.patch.object(service.club_api, "player_club_games", side_effect=_club({"source": "live"})), \
                mock.patch.object(service.club_api, "player_tournament_sessions", return_value={}):
            answer = TestClient(api.app).get("/acbl-postmortem/sessions", params={"player_id": "2663279"}).json()
        self.assertFalse(answer["refresh_failed"])
        self.assertIsNone(answer["history_as_of"])

    def test_tournament_history_alone_does_not_flag_the_list(self) -> None:
        def tournaments(player_id, limit=2000, prefer_fresh=True, progress=None, meta_out=None):
            meta_out.update(refresh_failed=True, refresh_error="HTTP 401", live_api_available=False,
                            fetched_at="2026-11-01T00:00:00Z")
            return {}

        with mock.patch.object(service.club_api, "player_club_games", side_effect=_club({"source": "live"})), \
                mock.patch.object(service.club_api, "player_tournament_sessions", side_effect=tournaments):
            answer = TestClient(api.app).get("/acbl-postmortem/sessions", params={"player_id": "2663279"}).json()
        self.assertFalse(answer["refresh_failed"])
        self.assertIsNone(answer["refresh_error"])
        self.assertEqual(answer["tournament_history_as_of"], "2026-11-01T00:00:00Z")

    def test_club_client_error_is_flagged(self) -> None:
        with mock.patch.object(service.club_api, "player_club_games",
                               side_effect=club_api.ClubApiClientError("unreachable")), \
                mock.patch.object(service.club_api, "player_tournament_sessions", return_value={}):
            service.list_available_postmortems("2663279")
        status = service.session_list_status("2663279")
        self.assertTrue(status["refresh_failed"])
        self.assertEqual(status["refresh_error"], "unreachable")

    def test_cached_list_keeps_its_status(self) -> None:
        meta = {"refresh_failed": True, "fetched_at": "2026-11-20T06:00:00Z"}
        with mock.patch.object(service.club_api, "player_club_games", side_effect=_club(meta)) as club, \
                mock.patch.object(service.club_api, "player_tournament_sessions", return_value={}):
            service.list_available_postmortems("2663279")
            service.list_available_postmortems("2663279")
        self.assertEqual(club.call_count, 1)
        self.assertTrue(service.session_list_status("2663279")["refresh_failed"])

    def test_client_marks_a_refresh_that_raised(self) -> None:
        calls = []

        def get_json(path, params=None):
            calls.append(params)
            if params.get("refresh"):
                raise club_api.ClubApiClientError("read timed out", status_code=None)
            return {"rows": [], "meta": {"source": "parquet", "fetched_at": "2026-11-20T06:00:00Z"}}

        meta: dict = {}
        with mock.patch.object(club_api, "_get_json", side_effect=get_json):
            club_api.player_club_games("2663279", meta_out=meta)
        self.assertEqual(len(calls), 2)
        self.assertTrue(meta["refresh_failed"])
        self.assertEqual(meta["fetched_at"], "2026-11-20T06:00:00Z")


if __name__ == "__main__":
    unittest.main()
