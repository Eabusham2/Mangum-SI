"""Pure in-memory fake-server contract tests, not native/device or engine proof."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[4] / "mobile" / "android" / "ci"))
from fake_gateway import Handler, TOKEN


class FakeGatewayContractTest(unittest.TestCase):
    def request(self, method: str, path: str, body: bytes = b"", headers: dict | None = None):
        handler = Handler.__new__(Handler)
        handler.path = path
        handler.headers = {"authorization": f"Bearer {TOKEN}", "content-length": str(len(body)), **(headers or {})}
        handler.rfile = io.BytesIO(body)
        handler.wfile = io.BytesIO()
        responses = []
        handler.json_response = lambda status, value: responses.append((status, value))
        getattr(handler, f"do_{method}")()
        return responses[0]

    def test_health_and_pair_are_protocol_two(self):
        status, health = self.request("GET", "/v1/health")
        self.assertEqual(200, status)
        self.assertEqual(2, health["protocolVersion"])
        self.assertIs(True, health["samePersistentBrain"])
        status, pair = self.request("POST", "/v1/pair", json.dumps({"code": "123456"}).encode())
        self.assertEqual(201, status)
        self.assertEqual(2, pair["protocolVersion"])
        self.assertEqual(43, len(pair["token"]))

    def test_default_history_keeps_existing_native_smoke_content(self):
        status, page = self.request("GET", "/v1/brains/brain-1/messages?limit=200")
        self.assertEqual(200, status)
        self.assertEqual("Existing persisted conversation", page["messages"][0]["content"])
        self.assertIs(False, page["hasOlder"])

    def test_action_only_empty_page_still_advances_cursor(self):
        _, first = self.request("GET", "/v1/brains/brain-1/messages?limit=1")
        self.assertIs(True, first["hasOlder"])
        _, middle = self.request("GET", f'/v1/brains/brain-1/messages?limit=1&beforeSequence={first["nextBeforeSequence"]}')
        self.assertEqual([], middle["messages"])
        self.assertIs(True, middle["hasOlder"])
        self.assertLess(middle["nextBeforeSequence"], first["nextBeforeSequence"])
        _, end = self.request("GET", f'/v1/brains/brain-1/messages?limit=1&beforeSequence={middle["nextBeforeSequence"]}')
        self.assertEqual([], end["messages"])
        self.assertIs(False, end["hasOlder"])

    def test_invalid_pages_are_rejected(self):
        for query in ("limit=0", "limit=201", "beforeSequence=0", "beforeSequence=9007199254740992", "limit=1&limit=2"):
            self.assertEqual(400, self.request("GET", f"/v1/brains/brain-1/messages?{query}")[0])

    def test_skill_filename_bytes_and_digest_are_preserved(self):
        body = b"synthetic source only, no archive/model parsing"
        status, receipt = self.request("POST", "/v1/brains/brain-1/experience", body, {"x-omni-filename": "my%20skill.skill"})
        self.assertEqual(201, status)
        self.assertEqual("my skill.skill", receipt["fileName"])
        self.assertEqual(len(body), receipt["bytes"])
        self.assertEqual(hashlib.sha256(body).hexdigest(), receipt["sha256"])
        self.assertNotIn("weightsChanged", receipt)


if __name__ == "__main__":
    unittest.main()
