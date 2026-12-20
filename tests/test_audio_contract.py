# -*- coding: utf-8 -*-
"""Audio service and BirdNET adapter contract tests (no model weights needed)."""
from __future__ import annotations

import asyncio
import io
import sys
import tempfile
import types
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "api"))
sys.path.insert(0, str(ROOT / "pipeline"))

import audio_cli  # noqa: E402
import bird_audio_service as audio  # noqa: E402


async def asgi_request(app, method: str, path: str, body: bytes = b"",
                       headers: dict[str, str] | None = None):
    """Minimal ASGI client so tests do not require httpx/TestClient."""
    raw_headers = [
        (key.lower().encode("latin-1"), value.encode("latin-1"))
        for key, value in (headers or {}).items()
    ]
    if body and not any(key == b"content-length" for key, _ in raw_headers):
        raw_headers.append((b"content-length", str(len(body)).encode("ascii")))
    scope = {
        "type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1",
        "method": method, "scheme": "http", "path": path,
        "raw_path": path.encode("ascii"), "query_string": b"", "root_path": "",
        "headers": raw_headers, "client": ("127.0.0.1", 12345),
        "server": ("127.0.0.1", 8001),
    }
    pending = [{"type": "http.request", "body": body, "more_body": False}]
    sent = []

    async def receive():
        return pending.pop(0) if pending else {"type": "http.disconnect"}

    async def send(message):
        sent.append(message)

    await app(scope, receive, send)
    status = next(item["status"] for item in sent if item["type"] == "http.response.start")
    payload = b"".join(item.get("body", b"") for item in sent if item["type"] == "http.response.body")
    return status, payload


class FakeResponse(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


class FakeOpener:
    def open(self, request, timeout=None):
        return FakeResponse(b"RIFF" + b"\x00" * 4 + b"WAVE" + b"\x00" * 40)


class FakeRecognizer:
    def __init__(self, labels, scores):
        self.labels = list(labels)
        self.scores = np.asarray(scores, dtype=np.float32)

    def predict(self, window):
        return self.scores.copy()


class AudioLabelAndEngineTests(unittest.TestCase):
    def test_parse_birdnet_label(self):
        self.assertEqual(
            audio_cli.parse_birdnet_label("Turdus migratorius_American Robin"),
            ("Turdus migratorius", "American Robin"),
        )
        self.assertEqual(
            audio_cli.parse_birdnet_label("Pica pica"),
            ("Pica pica", "Pica pica"),
        )
        self.assertEqual(audio_cli.parse_birdnet_label(""), ("", ""))

    def engine(self, *, require_match=True):
        taxonomy = {
            "turdus migratorius": {
                "commonName": "American Robin", "stableId": "avibase-robin",
                "family": "Turdidae", "genus": "Turdus",
            },
            "pica pica": {
                "commonName": "Eurasian Magpie", "stableId": "avibase-magpie",
                "family": "Corvidae", "genus": "Pica",
            },
        }
        recognizer = FakeRecognizer(
            ["Turdus migratorius_American Robin", "Dog_Dog", "Pica pica_Eurasian Magpie"],
            [0.9, 0.8, 0.7],
        )
        config = {
            "sampleRate": 48000, "noiseSampleRate": 16000, "chunkSeconds": 3.0,
            "hopSeconds": 1.5, "maxSeconds": 60, "minBirdScore": 0.1,
            "noiseMargin": 1.2, "minSnrDb": 3.0, "noiseGateScore": 0.35,
            "topK": 5, "sensitivity": 1.0, "numThreads": 2,
            "requireTaxonomyMatch": require_match,
        }
        engine = audio_cli.AudioEngine(config, recognizer, None, taxonomy)
        # Keep this test focused on label/taxonomy handling, not the audio gate.
        engine._accept = lambda *args: True
        return engine

    def test_engine_parses_labels_and_filters_non_bird_classes(self):
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.wav"
            sf.write(path, np.zeros(48000, dtype=np.float32), 48000)
            result = self.engine().analyze(path)
        self.assertEqual(result["status"], "ok")
        names = [item["scientificName"] for item in result["top5"]]
        self.assertEqual(names, ["Turdus migratorius", "Pica pica"])
        self.assertEqual(result["top5"][0]["commonName"], "American Robin")
        self.assertTrue(all(item["taxonomyMatched"] for item in result["top5"]))
        self.assertNotIn("Dog", names)

    def test_engine_can_keep_unmatched_labels_for_diagnostics(self):
        import soundfile as sf

        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "clip.wav"
            sf.write(path, np.zeros(48000, dtype=np.float32), 48000)
            result = self.engine(require_match=False).analyze(path)
        dog = next(item for item in result["top5"] if item["scientificName"] == "Dog")
        self.assertEqual(dog["commonName"], "Dog")
        self.assertFalse(dog["taxonomyMatched"])

    def test_engine_decodes_only_the_configured_duration(self):
        import soundfile as sf

        calls = []

        class FakeSF:
            @staticmethod
            def info(path):
                return types.SimpleNamespace(samplerate=48000)

            @staticmethod
            def read(path, frames=None, dtype=None, always_2d=None):
                calls.append(frames)
                return np.zeros((int(frames), 1), dtype=np.float32), 48000

        engine = self.engine()
        engine.config["maxSeconds"] = 1
        saved = sys.modules.get("soundfile")
        sys.modules["soundfile"] = FakeSF
        try:
            result = engine.analyze(Path("unused.wav"))
        finally:
            if saved is None:
                sys.modules.pop("soundfile", None)
            else:
                sys.modules["soundfile"] = saved
        self.assertEqual(calls, [48000])
        self.assertEqual(result["durationSeconds"], 1.0)


class AudioServiceContractTests(unittest.TestCase):
    def setUp(self):
        self.saved = (audio.API_KEY, audio.PERSIST_ENABLED, audio.DATA_DIR,
                      audio.RETENTION_DAYS, audio._download_audio)

    def tearDown(self):
        (audio.API_KEY, audio.PERSIST_ENABLED, audio.DATA_DIR,
         audio.RETENTION_DAYS, audio._download_audio) = self.saved

    def test_persist_disabled_still_creates_download_directory(self):
        audio.PERSIST_ENABLED = False
        saved_opener = audio._common_build_public_opener
        audio._common_build_public_opener = lambda *args, **kwargs: FakeOpener()
        try:
            with tempfile.TemporaryDirectory() as tmp:
                directory = Path(tmp) / "2026" / "1219" / "rid"
                path = audio._download_audio("https://example.com/a.wav", directory)
                self.assertTrue(path.is_file())
                self.assertEqual(path.name, "audio0.wav")
        finally:
            audio._common_build_public_opener = saved_opener

    def test_auth_middleware_runs_before_body_validation(self):
        audio.API_KEY = "test-secret"
        status, body = asyncio.run(asgi_request(
            audio.app, "POST", "/v1/audio/identify", b"{bad json",
            {"content-type": "application/json"},
        ))
        self.assertEqual(status, 401)
        self.assertIn(b"unauthorized", body)
        status, _ = asyncio.run(asgi_request(audio.app, "GET", "/openapi.json"))
        self.assertEqual(status, 401)
        status, _ = asyncio.run(asgi_request(audio.app, "GET", "/health/live"))
        self.assertEqual(status, 200)

    def test_invalid_audio_returns_400(self):
        audio.API_KEY = ""
        audio.PERSIST_ENABLED = False
        audio.app.state.ready = True
        audio.app.state.semaphore = asyncio.Semaphore(1)

        class BrokenEngine:
            def analyze(self, path):
                raise ValueError("audio_decode_failed: bad wav")

        audio.app.state.engine = BrokenEngine()
        audio._download_audio = lambda url, directory: directory / "audio0.wav"
        status, body = asyncio.run(asgi_request(
            audio.app, "POST", "/v1/audio/identify",
            b'{"audioUrls":["https://example.com/a.wav"]}',
            {"content-type": "application/json"},
        ))
        self.assertEqual(status, 400)
        self.assertIn(b"invalid_audio", body)

    def test_retention_zero_disables_cleanup(self):
        audio.RETENTION_DAYS = 0
        with tempfile.TemporaryDirectory() as tmp:
            audio.DATA_DIR = Path(tmp)
            job = audio.DATA_DIR / "2026" / "1219" / "rid"
            job.mkdir(parents=True)
            (job / "result.json").write_text("{}", encoding="utf-8")
            self.assertEqual(audio._prune_expired(), 0)
            self.assertTrue(job.exists())


if __name__ == "__main__":
    unittest.main()
