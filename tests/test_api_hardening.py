# -*- coding: utf-8 -*-
"""Regression cases for job lifecycle, header handling and auth edge cases."""
from __future__ import annotations

import sys
import tempfile
import time
import types
import unittest
from pathlib import Path
from unittest import mock

from fastapi import HTTPException

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT / "pipeline"))

import bird_frames_service as api  # noqa: E402
import bird_cli  # noqa: E402
from api._common import authorize, redact_url, resolve_public_ip  # noqa: E402
from state_store import MemoryJobStore  # noqa: E402


class JobCleanupTests(unittest.TestCase):
    def test_cleanup_keeps_non_terminal_jobs_for_the_reaper(self):
        saved = api.PERSIST_ENABLED
        api.PERSIST_ENABLED = False
        try:
            with tempfile.TemporaryDirectory() as tmp:
                old = time.time() - api.JOB_TTL_SECONDS - 10
                store = MemoryJobStore()
                for request_id, status in (
                    ("processing", "processing"),
                    ("done", "done"),
                    ("filtered", "filtered"),
                ):
                    store[request_id] = {
                        "requestId": request_id,
                        "status": status,
                        "updatedAt": old,
                        "dir": str(Path(tmp) / request_id),
                    }
                app = types.SimpleNamespace(state=types.SimpleNamespace(jobs=store))
                api._cleanup_jobs(app)
                self.assertIsNotNone(store.get("processing"))
                self.assertIsNone(store.get("done"))
                self.assertIsNone(store.get("filtered"))
        finally:
            api.PERSIST_ENABLED = saved


class HeaderAndAuthHardeningTests(unittest.TestCase):
    def test_sensitive_header_joined_and_forwarded_forms(self):
        for name in (
            "X-ApiKey", "X-AccessToken", "X-AuthToken",
            "X-Forwarded-Authorization", "X-Forwarded-Cookie",
            "X-SessionId", "X-Amz-Security-Token",
        ):
            self.assertTrue(api._sensitive_header(name), name)
        for name in ("X-Device-Id", "X-Request-Id", "User-Agent", "X-Event-Id"):
            self.assertFalse(api._sensitive_header(name), name)

    def test_non_ascii_authorization_is_401_not_500(self):
        with self.assertRaises(HTTPException) as caught:
            authorize("Bearer é", "test-secret")
        self.assertEqual(caught.exception.status_code, 401)

    def test_redact_url_strips_query_and_fragment(self):
        self.assertEqual(
            redact_url("https://cdn.example.com/a.jpg?X-Amz-Signature=secret#frag"),
            "https://cdn.example.com/a.jpg?REDACTED#REDACTED",
        )
        self.assertEqual(redact_url("https://cdn.example.com/a.jpg"), "https://cdn.example.com/a.jpg")

    def test_geographic_summary_exposes_filter_audit(self):
        status = {
            "enabled": True, "applied": True, "reason": "hard_filter",
            "filterMode": "hard", "hardFiltering": True, "cellId": "E114_S22",
            "filter": {"applied": True, "poolSpecies": 120, "maskedSpecies": 10000},
            "source": "unit-test",
        }
        summary = api._geographic_summary(status)
        self.assertEqual(summary["filterMode"], "hard")
        self.assertEqual(summary["filter"]["poolSpecies"], 120)
        self.assertTrue(summary["hardFiltering"])

    def test_nat64_and_embedded_ipv4_prefixes_are_not_public(self):
        for address in ("64:ff9b::127.0.0.1", "2002:7f00:1::1", "2001:0:4136:e378::1"):
            infos = [(2, 1, 6, "", (address, 0, 0, 0))]
            with self.subTest(address=address), mock.patch(
                "api._common.socket.getaddrinfo", return_value=infos
            ):
                with self.assertRaises(HTTPException) as caught:
                    resolve_public_ip("https://example.com/a.jpg", "image")
                self.assertEqual(caught.exception.status_code, 400)

    def test_cached_focus_requires_focus_meta(self):
        path = str(Path("frame0.jpg").resolve())
        self.assertEqual(
            bird_cli._cached_focus(path, {path: {"focus": None}}),
            (None, None, False),
        )
        self.assertEqual(
            bird_cli._cached_focus(path, {path: {"focusMeta": None}}),
            (None, None, False),
        )
        focus = object()
        meta = {"score": 0.5}
        self.assertEqual(
            bird_cli._cached_focus(path, {path: {"focus": focus, "focusMeta": meta}}),
            (focus, meta, True),
        )


if __name__ == "__main__":
    unittest.main()
