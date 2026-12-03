"""Tests for the data.nemar.org fetch path of NemarMetadataSource.

A captured live response from data.nemar.org/nm000104/metadata.json sits in
tests/test_data/sources/nemar/nm000104.data_api.json and exercises the
parse path. Live network tests are gated behind RUN_INTEGRATION_TESTS=1.
"""

from __future__ import annotations

import base64
import json
import os
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import get_args
from unittest import TestCase, skipUnless

from github import Github

from dataset_citations.sources.models import FetchError, FetchSuccess, RelationType
from dataset_citations.sources.nemar_metadata import (
    DATA_API_OUTAGE_THRESHOLD,
    NemarMetadataSource,
    parse_nemar_metadata,
)

FIXTURE = (
    Path(__file__).parent / "test_data" / "sources" / "nemar" / "nm000104.data_api.json"
)


class ParseDataApiPayload(TestCase):
    """parse_nemar_metadata on a live data.nemar.org payload."""

    def setUp(self) -> None:
        self.payload = json.loads(FIXTURE.read_text())
        self.refs = parse_nemar_metadata(self.payload)

    def test_payload_carries_related_identifiers(self) -> None:
        self.assertIn("related_identifiers", self.payload)
        self.assertGreater(len(self.payload["related_identifiers"]), 0)

    def test_emits_only_doi_refs(self) -> None:
        for ref in self.refs:
            self.assertEqual(ref.identifier_type, "doi")
            self.assertTrue(ref.identifier.startswith("10."))

    def test_relation_types_in_allow_list(self) -> None:
        # Derived from RelationType (now includes IsDescribedBy since #181) so it
        # tracks the source of truth instead of a hand-maintained copy.
        allowed = set(get_args(RelationType))
        for ref in self.refs:
            self.assertIn(ref.relation_type, allowed)

    def test_keeps_real_isdescribedby_data_paper_doi(self) -> None:
        # nm000104's live payload links a data paper via IsDescribedBy
        # (10.48550/arXiv.2410.20081, normalized to lowercase). Real-data
        # confirmation that #181 keeps it (the DOI is emitted; the two URL-typed
        # IsDescribedBy entries are not).
        described = [r for r in self.refs if r.relation_type == "IsDescribedBy"]
        self.assertEqual(
            [r.identifier for r in described], ["10.48550/arxiv.2410.20081"]
        )

    def test_source_field(self) -> None:
        for ref in self.refs:
            self.assertEqual(ref.source, "nemar_metadata")
            self.assertEqual(ref.source_field, "related_identifiers")


@skipUnless(
    os.getenv("RUN_INTEGRATION_TESTS"),
    "live data.nemar.org calls; set RUN_INTEGRATION_TESTS=1 to enable",
)
class LiveDataApiFetch(TestCase):
    """Hits data.nemar.org directly. Real network, no mocks."""

    def test_known_nm_id_returns_doi_references(self) -> None:
        source = NemarMetadataSource(prefer_data_api=True)
        result = source.get_doi_references("nm000104")
        self.assertIsInstance(result, FetchSuccess)
        assert isinstance(result, FetchSuccess)
        # nm000104 is well-populated; should yield at least one DOI ref.
        self.assertGreater(len(result.value), 0)

    def test_missing_id_returns_not_found_or_falls_back(self) -> None:
        # An obviously bogus ID. Without GH credentials the fallback also 404s,
        # so we accept FetchError of any reason.
        source = NemarMetadataSource(prefer_data_api=True)
        result = source.get_doi_references("nm999999999")
        self.assertIsInstance(result, FetchError)

    def test_prefer_data_api_skips_github_when_data_api_succeeds(self) -> None:
        # Use a non-existent GH org so any fallback would 404 audibly; the
        # data-api success must short-circuit before the fallback runs.
        source = NemarMetadataSource(prefer_data_api=True)
        result = source.get_doi_references("nm000104", org="not-a-real-org")
        self.assertIsInstance(result, FetchSuccess)


WORKER_500 = {
    "error": "Internal Server Error",
    "message": "An unexpected error occurred",
}
GITHUB_404 = {"message": "Not Found", "status": "404"}


class _ScriptedHandler(BaseHTTPRequestHandler):
    """Answers each GET with the next (status, body) in the server's script and
    records the path, so one server can stand in for data.nemar.org and for the
    GitHub REST API that PyGithub talks to."""

    def do_GET(self) -> None:
        server = self.server
        status, body = server.script.pop(0)  # type: ignore[attr-defined]
        server.paths.append(self.path)  # type: ignore[attr-defined]
        payload = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)

    def log_message(self, *args: object) -> None:
        pass


class DataApiServerErrors(TestCase):
    """data.nemar.org 5xx handling, against a local HTTP server.

    On 2026-12-03 the Worker answered about two in three requests with HTTP
    500, and a 5xx used to drop the dataset (judge-anchors then stopped the
    nightly run as untrustworthy) instead of falling back to GitHub. The
    GitHub fallback runs through a real PyGithub client pointed at the same
    server.
    """

    def setUp(self) -> None:
        server = ThreadingHTTPServer(("127.0.0.1", 0), _ScriptedHandler)
        server.script = []  # type: ignore[attr-defined]
        server.paths = []  # type: ignore[attr-defined]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        self.server = server
        base = f"http://127.0.0.1:{server.server_address[1]}"
        self.src = NemarMetadataSource(data_api_base=base, data_api_retry_delays=(0, 0))
        self.src.github = Github(base_url=base, retry=None)

    def script(self, *responses: tuple[int, dict]) -> None:
        self.server.script.extend(responses)  # type: ignore[attr-defined]

    @property
    def paths(self) -> list[str]:
        return self.server.paths  # type: ignore[attr-defined]

    def test_transient_500s_are_retried_until_the_document_loads(self) -> None:
        payload = json.loads(FIXTURE.read_text())
        self.script((500, WORKER_500), (500, WORKER_500), (200, payload))
        result = self.src.get_doi_references("nm000104")
        assert isinstance(result, FetchSuccess)
        self.assertEqual(result.value, parse_nemar_metadata(payload))
        self.assertEqual(self.paths, ["/nm000104/metadata.json"] * 3)

    def test_persistent_500_falls_back_to_github(self) -> None:
        repo = {"full_name": "nemarDatasets/nm000104", "name": "nm000104"}
        content = {
            "type": "file",
            "encoding": "base64",
            "path": ".nemar/metadata.json",
            "content": base64.b64encode(FIXTURE.read_bytes()).decode(),
        }
        self.script(*[(500, WORKER_500)] * 3, (200, repo), (200, content))
        result = self.src.get_doi_references("nm000104")
        assert isinstance(result, FetchSuccess)
        self.assertEqual(
            result.value, parse_nemar_metadata(json.loads(FIXTURE.read_text()))
        )
        self.assertEqual(self.paths[3], "/repos/nemarDatasets/nm000104")
        self.assertTrue(self.paths[4].startswith("/repos/nemarDatasets/nm000104/"))

    def test_github_404_after_a_500_keeps_the_transient_error(self) -> None:
        # A not_found stub would overwrite the existing citation file with
        # zero citations; a network error keeps it (cli/update.py).
        self.script(*[(500, WORKER_500)] * 3, (404, GITHUB_404))
        result = self.src.get_doi_references("nm000104")
        assert isinstance(result, FetchError)
        self.assertEqual(result.reason, "network")
        self.assertIn("HTTP 500", result.detail)

    def test_github_404_after_a_429_keeps_the_rate_limit(self) -> None:
        self.script((429, {"error": "rate limited"}), (404, GITHUB_404))
        result = self.src.get_doi_references("nm000104")
        assert isinstance(result, FetchError)
        self.assertEqual(result.reason, "rate_limit")

    def test_github_404_after_a_data_api_404_is_not_found(self) -> None:
        self.script((404, {"error": "not found"}), (404, GITHUB_404))
        result = self.src.get_doi_references("nm000104")
        assert isinstance(result, FetchError)
        self.assertEqual(result.reason, "not_found")

    def test_client_error_is_not_retried(self) -> None:
        self.script((403, {"error": "forbidden"}))
        result = self.src.get_doi_references("nm000104")
        assert isinstance(result, FetchError)
        self.assertEqual(result.reason, "other")
        self.assertEqual(len(self.paths), 1)

    def test_retries_stop_during_an_outage_and_resume_after(self) -> None:
        for _ in range(DATA_API_OUTAGE_THRESHOLD):
            self.script(*[(500, WORKER_500)] * 3)
            self.assertIsInstance(self.src._fetch_from_data_api("nm000104"), FetchError)
        self.assertEqual(len(self.paths), 3 * DATA_API_OUTAGE_THRESHOLD)

        # In the outage, one attempt each.
        self.script((500, WORKER_500))
        self.assertIsInstance(self.src._fetch_from_data_api("nm000104"), FetchError)
        self.assertEqual(len(self.paths), 3 * DATA_API_OUTAGE_THRESHOLD + 1)

        # A non-5xx answer ends it; the next 5xx is retried again.
        payload = json.loads(FIXTURE.read_text())
        self.script((200, payload), (500, WORKER_500), (200, payload))
        self.assertIsInstance(self.src._fetch_from_data_api("nm000104"), FetchSuccess)
        self.assertIsInstance(self.src._fetch_from_data_api("nm000104"), FetchSuccess)
        self.assertEqual(len(self.paths), 3 * DATA_API_OUTAGE_THRESHOLD + 4)
