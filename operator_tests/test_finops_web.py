"""Offline checks; no application lifespan, network or model calls."""
import unittest
from unittest.mock import patch
from types import SimpleNamespace
from fastapi.testclient import TestClient
from finops_web import server
from finops_app.voice.audio import wav_bytes

class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = TestClient(server.app, base_url="http://127.0.0.1:8000")
        self.harness = SimpleNamespace(history=lambda sid: [{"behavior":"answer","answer":"Approved"}])
        self.patch = patch.object(server.app.state, "harness", self.harness)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        # Avoid real authentication or app startup in this isolated test.
        server.app.dependency_overrides[server.require_auth] = lambda: None
        self.addCleanup(server.app.dependency_overrides.pop, server.require_auth, None)

    def test_ui(self):
        response = self.client.get("/ui/")
        self.assertEqual(response.status_code, 200)
        self.assertIn("Ask the CFO", response.text)
        self.assertEqual(self.client.get("/ui/app.js").status_code, 200)

    def test_invalid_audio(self):
        r=self.client.post("/ui-api/transcribe", content=b"invalid", headers={"Content-Type":"audio/wav"})
        self.assertEqual(r.status_code,422)

    def test_cross_site_audio(self):
        r=self.client.post("/ui-api/transcribe", content=b"invalid", headers={"Content-Type":"audio/wav","Origin":"https://untrusted.example"})
        self.assertEqual(r.status_code,403)

    def test_transcription(self):
        with patch.object(server,"transcribe",return_value="test question") as mock:
            r=self.client.post("/ui-api/transcribe",content=wav_bytes(b"\x00\x04"*8000),headers={"Content-Type":"audio/wav"})
            self.assertEqual(r.json(),{"text":"test question"})
            mock.assert_called_once()

    def test_speech_gated(self):
        with patch.object(server,"synthesize") as mock:
            r=self.client.post("/ui-api/speech",json={"session_id":"s","answer":"unapproved"})
            self.assertEqual(r.status_code,422)
            mock.assert_not_called()

    def test_speech_approved(self):
        with patch.object(server,"synthesize",return_value=b"wav") as mock:
            r=self.client.post("/ui-api/speech",json={"session_id":"s","answer":"Approved"})
            self.assertEqual(r.status_code,200)
            self.assertEqual(r.headers["content-type"],"audio/wav")
            mock.assert_called_once_with("Approved","en")

    def test_no_remote_host(self):
        r=self.client.get("/ui/",headers={"Host":"untrusted.example"})
        self.assertEqual(r.status_code,400)

    def test_container_and_service_hosts(self):
        for host in ("api:8000", "finops-api:8000",
                     "finops-finops-api.finops.svc.cluster.local"):
            r = self.client.get("/ui/", headers={"Host": host})
            self.assertEqual(r.status_code, 200, host)

if __name__ == "__main__":
    unittest.main()
