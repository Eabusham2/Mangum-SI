#!/usr/bin/env python3
"""Deterministic host gateway used by Android and iOS companion CI smoke tests."""

from __future__ import annotations

import hashlib
import json
import sys
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock
from urllib.parse import parse_qs, unquote, urlsplit


TOKEN = "A" * 43
LIVE_PATH = "/v1/brains/brain-1/live-observation"
LIVE_SESSIONS: dict[str, str] = {}
LIVE_LOCK = Lock()


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, format: str, *args: object) -> None:
        sys.stdout.write((format % args) + "\n")
        sys.stdout.flush()

    def json_response(self, status: int, value: object) -> None:
        body = json.dumps(value).encode("utf-8")
        self.send_response(status)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def authorized(self) -> bool:
        return self.headers.get("authorization") == f"Bearer {TOKEN}"

    def read_json(self) -> dict[str, object]:
        length = int(self.headers.get("content-length", "0"))
        return json.loads(self.rfile.read(length) or b"{}")

    def do_GET(self) -> None:  # noqa: N802
        route = urlsplit(self.path)
        if route.path == "/v1/health":
            self.json_response(200, {
                "schemaVersion": 1, "protocolVersion": 2,
                "service": "OmniCortex companion", "samePersistentBrain": True,
                "transportSecurity": "loopback-http",
            })
            return
        if not self.authorized():
            self.json_response(401, {"error": "Pair this device first."})
            return
        if route.path == "/v1/brains":
            self.json_response(
                200,
                {
                    "schemaVersion": 1,
                    "brains": [
                        {
                            "id": "brain-1",
                            "name": "Emulator persistent mind",
                            "updatedAt": "2026-08-23T00:00:00.000Z",
                            "preset": "whole-brain",
                            "generation": 1,
                            "readiness": "ready",
                        }
                    ],
                },
            )
            return
        if route.path == "/v1/brains/brain-1/messages":
            try:
                query = parse_qs(route.query, keep_blank_values=True)
                before_raw = query.get("beforeSequence", [None])
                limit_raw = query.get("limit", ["200"])
                if len(before_raw) != 1 or len(limit_raw) != 1:
                    raise ValueError("Repeated paging parameters")
                before = int(before_raw[0]) if before_raw[0] is not None else None
                limit = int(limit_raw[0])
                if not 1 <= limit <= 200 or (before is not None and not 1 <= before <= 9_007_199_254_740_991):
                    raise ValueError("Invalid page")
            except (TypeError, ValueError):
                self.json_response(400, {"error": "Invalid conversation page."})
                return
            # Action-only ledger rows exercise empty pages with a valid earlier cursor.
            rows = [sequence for sequence in (3, 2, 1) if before is None or sequence < before]
            page = rows[:limit]
            has_older = len(rows) > len(page)
            self.json_response(
                200,
                {
                    "schemaVersion": 1,
                    "messages": [
                        {
                            "id": "existing-1",
                            "role": "brain",
                            "content": "Existing persisted conversation",
                            "createdAt": "2026-08-23T00:00:00.000Z",
                        }
                    ] if 3 in page else [],
                    "hasOlder": has_older,
                    "nextBeforeSequence": min(page) if has_older else None,
                },
            )
            return
        self.json_response(404, {"error": "Not found"})

    def do_POST(self) -> None:  # noqa: N802
        route = urlsplit(self.path).path
        if route == "/v1/pair":
            body = self.read_json()
            if body.get("code") != "123456":
                self.json_response(401, {"error": "The pairing code is invalid or expired."})
                return
            self.json_response(
                201,
                {
                    "schemaVersion": 1,
                    "protocolVersion": 2,
                    "token": TOKEN,
                    "device": {
                        "id": str(uuid.uuid4()),
                        "name": body.get("deviceName", "emulator"),
                    },
                },
            )
            return
        if not self.authorized():
            self.json_response(401, {"error": "Pair this device first."})
            return
        if route == LIVE_PATH:
            body = self.read_json()
            visual_source = body.get("source") if isinstance(body, dict) else None
            if body == {"source": "microphone", "confirmed": True, "sampleRate": 16_000}:
                source, geometry = "microphone", {"sampleRate": 16_000}
            elif visual_source in ("camera", "screen") and body == {
                "source": visual_source, "confirmed": True, "width": 320, "height": 180, "fps": 1,
            }:
                # Lower than the offer, to check use of the actual lease's dimensions.
                source, geometry = visual_source, {"width": 1, "height": 1, "fps": 1}
            else:
                self.json_response(400, {"error": "Expected an explicit live-source confirmation."})
                return
            session = str(uuid.uuid4())
            with LIVE_LOCK:
                LIVE_SESSIONS[session] = source
            self.json_response(201, {"schemaVersion": 1, "brainId": "brain-1", "sessionId": session,
                                   "source": source, "retention": "working", "maxPacketBytes": 32_000, **geometry})
            return
        if route.startswith(f"{LIVE_PATH}/") and route.endswith("/frames"):
            length = self.headers.get("content-length", "")
            if not length.isdigit() or not 1 <= int(length) <= 32_000 or self.headers.get("transfer-encoding"):
                self.close_connection = True
                self.json_response(400, {"error": "Expected bounded, fixed-length live frame bytes."})
                return
            frame = self.rfile.read(int(length))
            session = route[len(LIVE_PATH) + 1:-len("/frames")]
            with LIVE_LOCK:
                source = LIVE_SESSIONS.get(session)
            if source is None:
                self.json_response(404, {"error": "Live observation ended."})
                return
            mime = self.headers.get("content-type")
            pcm = source == "microphone" and mime == "audio/pcm-f32le" and frame == bytes.fromhex("0000003f")
            png = source in ("camera", "screen") and mime == "image/png" and frame.startswith(
                bytes.fromhex("89504e470d0a1a0a0000000d494844520000000100000001"))
            if not (pcm or png):
                self.json_response(400, {"error": "Live bytes did not match the selected fixture source."})
                return
            self.json_response(200, {"schemaVersion": 1, "accepted": True, "packetsAccepted": 1, "sequence": 0})
            return
        if route == "/v1/brains/brain-1/chat":
            body = self.read_json()
            turn_id = str(body.get("turnId", "turn-1"))
            frames = [
                {
                    "type": "stream",
                    "event": {
                        "id": "state-1",
                        "brainId": "brain-1",
                        "turnId": turn_id,
                        "sequence": 0,
                        "createdAt": "2026-08-23T00:00:01.000Z",
                        "type": "chat-state",
                        "state": "started",
                    },
                },
                {
                    "type": "stream",
                    "event": {
                        "id": "token-1",
                        "brainId": "brain-1",
                        "turnId": turn_id,
                        "sequence": 1,
                        "createdAt": "2026-08-23T00:00:02.000Z",
                        "type": "chat-token",
                        "delta": "Same-brain emulator reply",
                    },
                },
                {
                    "type": "result",
                    "turnId": turn_id,
                    "brainMessage": {
                        "id": "reply-1",
                        "role": "brain",
                        "content": "Same-brain emulator reply",
                        "createdAt": "2026-08-23T00:00:02.000Z",
                    },
                },
            ]
            payload = "".join(json.dumps(frame) + "\n" for frame in frames).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/x-ndjson")
            self.send_header("content-length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return
        if route == "/v1/brains/brain-1/experience":
            length = int(self.headers.get("content-length", "0"))
            digest = hashlib.sha256()
            remaining = length
            while remaining > 0:
                chunk = self.rfile.read(min(256 * 1024, remaining))
                if not chunk:
                    break
                digest.update(chunk)
                remaining -= len(chunk)
            received = length - remaining
            self.json_response(
                201,
                {
                    "schemaVersion": 1,
                    "fileName": unquote(self.headers.get("x-omni-filename", "emulator-audio.raw")),
                    "bytes": received,
                    "sha256": digest.hexdigest(),
                    "results": [{"sourceId": "mobile-emulator-source"}],
                },
            )
            return
        if route.endswith("/cancel"):
            self.read_json()
            self.json_response(200, {"schemaVersion": 1, "cancelled": 1})
            return
        self.json_response(404, {"error": "Not found"})

    def do_DELETE(self) -> None:  # noqa: N802
        if not self.authorized():
            self.json_response(401, {"error": "Pair this device first."})
            return
        route = urlsplit(self.path).path
        if route.startswith(f"{LIVE_PATH}/"):
            session = route[len(LIVE_PATH) + 1:]
            with LIVE_LOCK:
                if LIVE_SESSIONS.pop(session, None) is not None:
                    self.json_response(200, {"schemaVersion": 1, "state": "stopped"})
                    return
        self.json_response(404, {"error": "Not found"})


def main() -> None:
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 41837
    server = ThreadingHTTPServer(("0.0.0.0", port), Handler)
    print(f"fake Omni gateway listening on {port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
