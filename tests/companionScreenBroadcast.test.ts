import { EventEmitter } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import { MobileGateway } from "../src/main/mobileGateway";
import { DEFAULT_CONFIG, type BrainDocument, type LiveObservationPacket,
  type LiveObservationSession, type LiveObservationSessionStartRequest } from "../src/shared/types";

const screen = { source: "screen", confirmed: true, width: 320, height: 180, fps: 1 };
const now = "2026-11-27T12:00:00.000Z";
const baseRoute = "/v1/brains/fixture/live-observation/broadcast";
const simplePNG = new Uint8Array([137, 80, 78, 71, 13, 10, 26, 10, 0, 0, 0, 13, 73, 72, 68, 82, 0, 0, 1, 64, 0, 0, 0, 180]);

async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-ios-broadcast-"));
  const starts: LiveObservationSessionStartRequest[] = [], packets: LiveObservationPacket[] = [], ended: string[] = [];
  const sessions = new Map<string, LiveObservationSession>();
  const gateway = new MobileGateway({
    root, list: async () => [], get: async id => ({ id, readiness: { state: "ready" }, config: DEFAULT_CONFIG } as BrainDocument)
  }, { ingestPaths: async () => { throw new Error("Screen sharing never starts Learn."); } },
    Object.assign(new EventEmitter(), { sendMobileTurn: async () => { throw new Error("No live brain."); }, cancel: () => 0 }));
  gateway.attachLiveObservations({
    startObservation: async request => {
      starts.push(request);
      const session: LiveObservationSession = {
        id: `session-${starts.length}`, brainId: request.brainId, state: "active", modalities: request.modalities,
        permission: request.permission, retention: "working", maxInFlight: 1, maxPacketBytes: 4096, inFlight: 0,
        packetsReceived: 0, packetsAccepted: 0, packetsDroppedBackpressure: 0, bytesAccepted: 0, lastSequence: -1,
        createdAt: now, updatedAt: now, capabilities: { imageNeural: true, audioNeural: true, videoNeural: false },
        capture: { ...request.capture!, revision: 7 }
      };
      sessions.set(session.id, session);
      return session;
    },
    pushObservation: async packet => {
      packets.push(packet);
      return { accepted: true, session: { ...sessions.get(packet.sessionId)!, packetsAccepted: packets.length } };
    },
    stopObservation: async id => { ended.push(`stop:${id}`); return { ...sessions.get(id)!, state: "stopped" }; },
    cancelObservation: async id => { ended.push(`cancel:${id}`); return { ...sessions.get(id)!, state: "cancelled" }; }
  });
  const { code, port } = await gateway.startPairing({ allowLan: false });
  const address = `http://127.0.0.1:${port}`;
  const paired = await (await fetch(address + "/v1/pair", { method: "POST",
    body: JSON.stringify({ code }) })).json();
  const request = (route: string, method: string, authorization: string, body?: string | Uint8Array<ArrayBuffer>,
    type = "application/json") => fetch(address + route, {
    method, body, headers: { authorization, "content-type": type }
  });
  const pairAuth = `Bearer ${paired.token}`;
  const scoped = (token: string | undefined) => `OmniScreenBroadcast ${token}`;
  const open = (body = screen) => request(baseRoute, "POST", pairAuth, JSON.stringify(body));
  return { gateway, paired, root, starts, packets, ended, request, pairAuth, scoped, open, address };
}

it("hands a single-use launch ticket to a working screen lease with no chat or pairing authority", async () => {
  const f = await fixture();
  try {
    expect((await f.open({ ...screen, confirmed: false })).status).toBe(400);
    expect((await f.open({ ...screen, source: "camera" })).status).toBe(400);
    const opened = await f.open();
    expect(opened.status).toBe(201);
    expect(opened.headers.get("cache-control")).toBe("no-store");
    const value = await opened.json();
    const { sessionId, broadcastLaunchToken } = value;
    expect(value).toMatchObject({ brainId: "fixture", source: "screen", retention: "working",
      width: 320, height: 180, fps: 1, broadcastLaunchTtlSeconds: 20 });
    expect(broadcastLaunchToken).toMatch(/^[A-Za-z0-9_-]{43}$/u);
    expect(broadcastLaunchToken).not.toBe(f.paired.token);
    expect(f.starts).toMatchObject([{ brainId: "fixture", retention: "working", permission: { source: "screen",
      granted: true, scope: "session" }, modalities: ["image"], maxInFlight: 1 }]);
    const base = `${baseRoute}/${sessionId}`, launch = f.scoped(broadcastLaunchToken);
    const frame = (auth: string, url = base + "/frames", type = "image/png") => f.request(url, "POST", auth, simplePNG, type);
    expect((await frame(launch)).status).toBe(401);
    expect((await f.request(base + "/claim", "POST", f.pairAuth)).status).toBe(401);
    expect((await f.request(base.replace("/fixture/", "/other/") + "/claim", "POST", launch)).status).toBe(401);
    const claimed = await f.request(base + "/claim", "POST", launch);
    expect(claimed.status).toBe(200);
    const { broadcastToken, ...claim } = await claimed.json();
    expect(claim).toMatchObject({ schemaVersion: 1, brainId: "fixture", sessionId, broadcastTtlSeconds: 900 });
    expect(broadcastToken).toMatch(/^[A-Za-z0-9_-]{43}$/u);
    expect(broadcastToken).not.toBe(broadcastLaunchToken);
    const scoped = f.scoped(broadcastToken);
    expect((await f.request(base + "/claim", "POST", launch)).status).toBe(401);
    expect((await f.request("/v1/brains", "GET", scoped)).status).toBe(401);
    expect((await f.request("/v1/session", "GET", `Bearer ${broadcastToken}`)).status).toBe(401);
    expect((await frame(scoped, base.replace(sessionId, "another-session") + "/frames")).status).toBe(401);
    expect((await frame(scoped, base + "/frames", "audio/pcm-f32le")).status).toBe(400);
    expect((await frame(f.pairAuth, base.replace("/broadcast", "") + "/frames")).status).toBe(409);
    expect((await frame(scoped)).status).toBe(200);
    expect(f.packets).toMatchObject([{ sessionId, captureRevision: 7, modality: "image", mimeType: "image/png",
      settings: { width: 320, height: 180 } }]);
    // An authenticated frame proves that ReplayKit received its transport credential.
    expect((await f.request(base, "DELETE", launch)).status).toBe(401);
    expect((await f.request(base, "DELETE", scoped)).status).toBe(200);
    expect(f.ended).toEqual([`stop:${sessionId}`]);
    expect((await frame(scoped)).status).toBe(401);
  } finally {
    await f.gateway.stop();
    await rm(f.root, { recursive: true, force: true });
  }
});

it.each([false, true])("stops the exact screen lease without a transport receipt (claim accepted: %s)", async claimed => {
  const f = await fixture();
  try {
    const opened = await f.open();
    expect(opened.status).toBe(201);
    const { sessionId, broadcastLaunchToken } = await opened.json();
    const base = `${baseRoute}/${sessionId}`, launch = f.scoped(broadcastLaunchToken);
    let transport: string | undefined;
    if (claimed) {
      const response = await f.request(base + "/claim", "POST", launch);
      expect(response.status).toBe(200);
      // Studio accepted the POST, but the extension has not handled this receipt.
      transport = f.scoped((await response.json()).broadcastToken);
      expect((await f.request(base + "/claim", "POST", launch)).status).toBe(401);
    }
    expect((await f.request(base + "/frames", "POST", launch, simplePNG, "image/png")).status).toBe(401);
    expect((await f.request(base.replace("/fixture/", "/other/"), "DELETE", launch)).status).toBe(401);
    expect((await f.request(base.replace(sessionId, "other-session"), "DELETE", launch)).status).toBe(401);
    const stopped = await f.request(base, "DELETE", launch);
    expect(stopped.status).toBe(200);
    expect(await stopped.json()).toEqual({ schemaVersion: 1, state: "stopped" });
    expect(f.ended).toEqual([`stop:${sessionId}`]);
    expect((await f.request(base + "/claim", "POST", launch)).status).toBe(401);
    if (transport) expect((await f.request(base + "/frames", "POST", transport, simplePNG, "image/png")).status).toBe(401);
    expect(f.packets).toHaveLength(0);
  } finally {
    await f.gateway.stop();
    await rm(f.root, { recursive: true, force: true });
  }
});

it("expires the old launch ticket's stop-only handoff without expiring the transport credential", async () => {
  const f = await fixture();
  try {
    const { sessionId, broadcastLaunchToken } = await (await f.open()).json();
    const base = `${baseRoute}/${sessionId}`, launch = f.scoped(broadcastLaunchToken);
    const { broadcastToken } = await (await f.request(base + "/claim", "POST", launch)).json();
    const clock = vi.spyOn(performance, "now").mockReturnValue(performance.now() + 23_000);
    try {
      expect((await f.request(base, "DELETE", launch)).status).toBe(401);
      expect((await f.request(base, "DELETE", f.scoped(broadcastToken))).status).toBe(200);
    } finally { clock.mockRestore(); }
    expect(f.ended).toEqual([`stop:${sessionId}`]);
  } finally {
    await f.gateway.stop();
    await rm(f.root, { recursive: true, force: true });
  }
});

it.each(["launch expiry", "frame expiry", "pairing revocation", "app stop"] as const)(
  "refuses screen frames after %s", async terminal => {
    const f = await fixture();
    try {
      const opened = await f.open();
      expect(opened.status).toBe(201);
      const { sessionId, broadcastLaunchToken } = await opened.json();
      const base = `${baseRoute}/${sessionId}`;
      const claim = () => f.request(base + "/claim", "POST", f.scoped(broadcastLaunchToken));
      if (terminal === "launch expiry") {
        const clock = vi.spyOn(performance, "now").mockReturnValue(performance.now() + 21_000);
        try {
          expect((await claim()).status).toBe(401);
          expect((await f.request(base, "DELETE", f.scoped(broadcastLaunchToken))).status).toBe(401);
        }
        finally { clock.mockRestore(); }
      } else {
        const claimed = await claim();
        expect(claimed.status).toBe(200);
        const { broadcastToken } = await claimed.json();
        if (terminal === "pairing revocation") await f.gateway.revoke(f.paired.device.id);
        if (terminal === "app stop") {
          expect((await f.request(base.replace("/broadcast", ""), "DELETE", f.pairAuth)).status).toBe(200);
        }
        const clock = terminal === "frame expiry" ? vi.spyOn(performance, "now").mockReturnValue(performance.now() + 901_000) : undefined;
        try {
          expect((await f.request(base + "/frames", "POST", f.scoped(broadcastToken), simplePNG, "image/png")).status).toBe(401);
        } finally { clock?.mockRestore(); }
      }
      expect(f.packets).toHaveLength(0);
    } finally {
      await f.gateway.stop();
      await rm(f.root, { recursive: true, force: true });
    }
  }
);
