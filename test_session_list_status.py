"""The MCP's session list comes from saved history, dated by club_history_as_of / tournament_history_as_of."""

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

    def test_list_is_dated_by_the_saved_history(self) -> None:
        def tournaments(player_id, limit=2000, prefer_fresh=True, progress=None, meta_out=None):
            meta_out.update(fetched_at="2026-11-23T19:45:28")
            return {}

        with mock.patch.object(service.club_api, "player_club_games",
                               side_effect=_club({"fetched_at": "2026-11-23T01:10:21"})) as club,                 mock.patch.object(service.club_api, "player_tournament_sessions", side_effect=tournaments) as tour:
            answer = TestClient(api.app).get("/acbl-postmortem/sessions", params={"player_id": "2663279"}).json()
        self.assertEqual(answer["count"], 1)
        self.assertEqual(answer["club_history_as_of"], "2026-11-23T01:10:21")
        self.assertEqual(answer["tournament_history_as_of"], "2026-11-23T19:45:28")
        self.assertNotIn("refresh_failed", answer)
        self.assertFalse(club.call_args.kwargs["prefer_fresh"])  # saved history only
        self.assertFalse(tour.call_args.kwargs["prefer_fresh"])

    def test_cached_list_keeps_its_status(self) -> None:
        with mock.patch.object(service.club_api, "player_club_games",
                               side_effect=_club({"fetched_at": "2026-11-20T06:00:00Z"})) as club,                 mock.patch.object(service.club_api, "player_tournament_sessions", return_value={}):
            service.list_available_postmortems("2663279")
            service.list_available_postmortems("2663279")
        self.assertEqual(club.call_count, 1)
        self.assertEqual(service.session_list_status("2663279")["club_history_as_of"], "2026-11-20T06:00:00Z")

    def test_the_api_asks_for_history_only_and_the_client_sends_the_header(self) -> None:
        self.assertTrue(club_api.HISTORY_ONLY)
        response = mock.MagicMock(ok=True, status_code=200)
        response.json.return_value = {"rows": [], "meta": {}}
        with mock.patch.object(club_api.requests, "get", return_value=response) as get:
            club_api.player_club_games("2663279", prefer_fresh=False)
        self.assertEqual(get.call_args.kwargs["headers"], {"X-ACBL-History-Only": "1"})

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
