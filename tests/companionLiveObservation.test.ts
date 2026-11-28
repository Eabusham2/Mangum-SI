import { EventEmitter } from "node:events";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium } from "@playwright/test";
import { expect, it } from "vitest";
import type { RuntimeJobManager } from "../src/main/brainService";
import { MobileGateway } from "../src/main/mobileGateway";
import { DEFAULT_CONFIG, type BrainDocument, type LiveObservationPacket, type LiveObservationSession,
  type LiveObservationSessionStartRequest } from "../src/shared/types";

type Host = Pick<RuntimeJobManager, "startObservation" | "pushObservation" | "stopObservation" | "cancelObservation">;
const now = "2026-11-27T12:00:00.000Z";
const png = (width: number, height: number): Buffer => {
  const frame = Buffer.alloc(24);
  Buffer.from("89504e470d0a1a0a", "hex").copy(frame);
  frame.writeUInt32BE(13, 8); frame.write("IHDR", 12); frame.writeUInt32BE(width, 16); frame.writeUInt32BE(height, 20);
  return frame;
};

it.each(["camera", "screen"] as const)("streams a working-only %s observation to the exact Studio session and retires it on Stop or revoke", async source => {
  const root = await mkdtemp(join(tmpdir(), "omni-companion-observe-"));
  const starts: LiveObservationSessionStartRequest[] = [], packets: LiveObservationPacket[] = [], retired: string[] = [];
  let session: LiveObservationSession | undefined, failRetirement = false;
  const jobs: Host = {
    startObservation: async input => {
      starts.push(input);
      session = { id: `fixture-${starts.length}`, brainId: input.brainId, state: "active", modalities: input.modalities,
        permission: input.permission, retention: "working", maxInFlight: 1, maxPacketBytes: 4096, inFlight: 0,
        packetsReceived: 0, packetsAccepted: 0, packetsDroppedBackpressure: 0, bytesAccepted: 0, lastSequence: -1,
        createdAt: now, updatedAt: now, capabilities: { imageNeural: true, audioNeural: true, videoNeural: false },
        capture: { ...input.capture!, revision: 1 } };
      return session;
    },
    pushObservation: async packet => {
      packets.push(packet);
      return { accepted: true, session: { ...session!, lastSequence: packet.sequence, packetsAccepted: packets.length,
        packetsReceived: packets.length, bytesAccepted: packet.data.byteLength } };
    },
    stopObservation: async id => {
      if (failRetirement) throw new Error("Stop receipt failed.");
      retired.push("stop:" + id); return { ...session!, id, state: "stopped" };
    },
    cancelObservation: async id => {
      if (failRetirement) throw new Error("Cancel receipt failed.");
      retired.push("cancel:" + id); return { ...session!, id, state: "cancelled" };
    }
  };
  const gateway = new MobileGateway({
    root, list: async () => [], get: async id => ({ id, readiness: { state: "ready" }, config: DEFAULT_CONFIG } as BrainDocument)
  }, {
    ingestPaths: async () => { throw new Error("Observation must not use Learn."); }
  }, Object.assign(new EventEmitter(), { sendMobileTurn: async () => { throw new Error("No live brain."); }, cancel: () => 0 }));
  gateway.attachLiveObservations(jobs);
  try {
    const first = await gateway.startPairing({ allowLan: false }), base = `http://127.0.0.1:${first.port}/v1`;
    const pair = async (code: string) => (await fetch(base + "/pair", {
      method: "POST", body: JSON.stringify({ code })
    })).json();
    const alice = await pair(first.code), bob = await pair((await gateway.startPairing({ allowLan: false })).code);
    const route = "/brains/fixture/live-observation";
    const call = (token: string, path: string, method: string, body?: string | Buffer, mime = "application/json") =>
      fetch(base + path, { method, body: Buffer.isBuffer(body) ? new Uint8Array(body) : body,
        headers: { "content-type": mime, authorization: `Bearer ${token}` } });
    const visual = { source, confirmed: true, width: 320, height: 180, fps: 1 };
    expect((await call(alice.token, route, "POST", JSON.stringify({ ...visual, confirmed: false }))).status).toBe(400);
    expect((await call(alice.token, route, "POST", JSON.stringify({ ...visual, retention: "neural" }))).status).toBe(400);
    expect(starts).toHaveLength(0);
    const opened = await call(alice.token, route, "POST", JSON.stringify(visual));
    expect(opened.status).toBe(201);
    const { sessionId, ...receipt } = await opened.json();
    expect(receipt).toMatchObject({ source, retention: "working", width: 320, height: 180, fps: 1 });
    expect(starts[0]).toMatchObject({ brainId: "fixture", retention: "working", maxInFlight: 1,
      modalities: ["image"], permission: { source, granted: true, scope: "session" } });
    expect((await call(bob.token, route, "POST", JSON.stringify(visual))).status).toBe(409);
    const frames = route + `/${sessionId}/frames`;
    expect((await call(bob.token, frames, "POST", png(320, 180), "image/png")).status).toBe(404);
    expect((await call(alice.token, frames.replace("fixture/", "other/"), "POST", png(320, 180), "image/png")).status).toBe(404);
    expect((await call(alice.token, frames, "POST", png(640, 360), "image/png")).status).toBe(400);
    expect((await call(alice.token, frames, "POST", Buffer.alloc(4097), "image/png")).status).toBe(413);
    const actual = png(320, 180);
    expect(await (await call(alice.token, frames, "POST", actual, "image/png")).json()).toMatchObject({ accepted: true, packetsAccepted: 1 });
    expect(packets).toHaveLength(1);
    expect(packets[0]).toMatchObject({ sessionId, captureRevision: 1, modality: "image", sequence: 0,
      mimeType: "image/png", settings: { width: 320, height: 180 } });
    expect(Buffer.from(packets[0]!.data)).toEqual(actual);
    failRetirement = true;
    const stop = () => call(alice.token, route + "/" + sessionId, "DELETE");
    expect((await stop()).status).toBe(409);
    expect((await call(alice.token, frames, "POST", actual, "image/png")).status).toBe(409);
    expect(packets).toHaveLength(1);
    failRetirement = false;
    expect((await stop()).status).toBe(200);
    expect((await call(alice.token, frames, "POST", actual, "image/png")).status).toBe(404);
    const mic = await (await call(alice.token, route, "POST", JSON.stringify({
      source: "microphone", confirmed: true, sampleRate: 16000
    }))).json();
    expect((await call(alice.token, route + `/${mic.sessionId}/frames`, "POST", Buffer.alloc(9), "audio/pcm-f32le")).status).toBe(400);
    await gateway.revoke(alice.device.id);
    await expect.poll(() => retired).toEqual([`stop:${sessionId}`, `cancel:${mic.sessionId}`]);
  } finally {
    await gateway.stop();
    await rm(root, { recursive: true, force: true });
  }
});

it.each(["native revoke", "browser disconnect", "listener stop"] as const)(
  "waits for the exact observation retirement during %s", async action => {
    const root = await mkdtemp(join(tmpdir(), "omni-companion-late-observe-"));
    const gate = () => { let release!: () => void; const ready = new Promise<void>(resolve => { release = resolve; }); return { ready, release }; };
    const entering = gate(), admit = gate(), cancelling = gate(), confirm = gate();
    let settled = false;
    let ending: Promise<void> | undefined;
    let session: LiveObservationSession;
    const gateway = new MobileGateway({ root, list: async () => [],
      get: async id => ({ id, readiness: { state: "ready" }, config: DEFAULT_CONFIG } as BrainDocument)
    }, { ingestPaths: async () => { throw new Error("Observation must not use Learn."); } },
    Object.assign(new EventEmitter(), { sendMobileTurn: async () => { throw new Error("No live brain."); }, cancel: () => 0 }));
    gateway.attachLiveObservations({
      startObservation: async input => {
        entering.release(); await admit.ready;
        session = { id: "late-fixture", brainId: input.brainId, state: "active", modalities: input.modalities,
          permission: input.permission, retention: "working", maxInFlight: 1, maxPacketBytes: 4096, inFlight: 0,
          packetsReceived: 0, packetsAccepted: 0, packetsDroppedBackpressure: 0, bytesAccepted: 0, lastSequence: -1,
          createdAt: now, updatedAt: now, capabilities: { imageNeural: true, audioNeural: true, videoNeural: false },
          capture: { ...input.capture!, revision: 1 } };
        return session;
      },
      pushObservation: async () => { throw new Error("Do not admit a frame after retirement."); },
      stopObservation: async () => { throw new Error("Use pairing cancellation."); },
      cancelObservation: async id => {
        expect(id).toBe("late-fixture"); cancelling.release(); await confirm.ready;
        return { ...session, state: "cancelled" };
      }
    });
    try {
      const pairing = await gateway.startPairing({ allowLan: false }), origin = `http://127.0.0.1:${pairing.port}`;
      const browser = action === "browser disconnect", base = origin + (browser ? "/companion/api/v1" : "/v1");
      const headers: Record<string, string> = { "content-type": "application/json",
        ...(browser ? { origin, "sec-fetch-site": "same-origin", "x-omni-browser": "1" } : {}) };
      const paired = await (await fetch(base + "/pair", { method: "POST", headers, body: JSON.stringify({ code: pairing.code }) })).json();
      headers.authorization = `Bearer ${paired.token}`;
      const opening = fetch(base + "/brains/fixture/live-observation", { method: "POST", headers,
        body: JSON.stringify({ source: "microphone", sampleRate: 16000, confirmed: true }) }).catch(() => undefined);
      await entering.ready;
      ending = (action === "native revoke" ? gateway.revoke(paired.device.id) : action === "listener stop" ? gateway.stop() :
        fetch(base + "/disconnect", { method: "POST", headers }).then(response => expect(response.status).toBe(200)))
        .then(() => { settled = true; });
      void ending.catch(() => undefined);
      if (action !== "listener stop") await expect.poll(async () => (await gateway.status()).devices).toHaveLength(0);
      admit.release(); await cancelling.ready;
      await new Promise(resolve => setTimeout(resolve, 30));
      expect(settled).toBe(false);
      if (action === "native revoke") {
        await expect.poll(async () => JSON.parse(await readFile(join(root, "mobile-pairing.json"), "utf8")).devices.length,
          { timeout: 1500 }).toBe(0);
      }
      confirm.release(); await ending;
      expect((await opening)?.status ?? 409).toBe(409);
    } finally {
      admit.release(); confirm.release();
      await ending?.catch(() => undefined);
      await gateway.stop();
      await rm(root, { recursive: true, force: true });
    }
  }
);

it.skipIf(!process.env.OMNI_BROWSER_TEST_CHROME)("streams simulated camera and microphone frames from real Chromium without storing a clip", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-browser-live-observe-")), frames: LiveObservationPacket[] = [], stopped: string[] = [];
  const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME, timeout: 8000,
    args: ["--use-fake-device-for-media-stream"] });
  let current: LiveObservationSession | undefined, generation = 0;
  const gateway = new MobileGateway({
    root, list: async () => [{ id: "fixture", name: "Live fixture", updatedAt: now }] as never,
    get: async id => ({ id, messages: [], readiness: { state: "ready" }, config: DEFAULT_CONFIG } as unknown as BrainDocument)
  }, { ingestPaths: async () => { throw new Error("Live input must not use Learn."); } },
  Object.assign(new EventEmitter(), { sendMobileTurn: async () => { throw new Error("No neural chat."); }, cancel: () => 0 }));
  gateway.attachLiveObservations({
    startObservation: async input => {
      current = { id: `browser-live-${++generation}`, brainId: input.brainId, state: "active",
        modalities: input.modalities, permission: input.permission, retention: "working", maxInFlight: 1, maxPacketBytes: 1024 * 1024,
        inFlight: 0, packetsReceived: 0, packetsAccepted: 0, packetsDroppedBackpressure: 0, bytesAccepted: 0, lastSequence: -1,
        createdAt: now, updatedAt: now, capabilities: { imageNeural: true, audioNeural: true, videoNeural: false },
        capture: { ...input.capture!, revision: 1 } };
      return current;
    },
    pushObservation: async packet => {
      frames.push(packet);
      return { accepted: true, session: { ...current!, lastSequence: packet.sequence,
        packetsReceived: packet.sequence + 1, packetsAccepted: packet.sequence + 1, bytesAccepted: packet.data.byteLength } };
    },
    stopObservation: async id => { stopped.push(id); return { ...current!, id, state: "stopped" }; },
    cancelObservation: async id => { stopped.push(id); return { ...current!, id, state: "cancelled" }; }
  });
  try {
    const pairing = await gateway.startPairing({ allowLan: false });
    const page = await browser.newPage({ permissions: ["microphone", "camera"] });
    page.setDefaultTimeout(5500);
    const errors: string[] = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.goto(`http://127.0.0.1:${pairing.port}/companion/`);
    await page.getByLabel("One-time code").fill(pairing.code);
    await page.getByRole("button", { name: "Pair", exact: true }).click();
    await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
    await page.getByText("Live observation", { exact: true }).click();
    await page.getByRole("button", { name: "Share camera live" }).click();
    await expect.poll(() => frames.some(frame => frame.modality === "image"), { timeout: 5000 }).toBe(true);
    expect(frames.find(frame => frame.modality === "image")?.mimeType).toBe("image/png");
    await page.getByRole("button", { name: "End live observation" }).click();
    await page.getByText("Live observation ended on Studio.").waitFor();
    await page.getByRole("button", { name: "Share microphone live" }).click();
    await expect.poll(() => frames.some(frame => frame.modality === "audio"), { timeout: 5000 }).toBe(true);
    expect(frames.find(frame => frame.modality === "audio")).toMatchObject({ mimeType: "audio/pcm-f32le", settings: { channels: 1 } });
    await page.getByRole("button", { name: "Disconnect", exact: true }).click();
    await expect.poll(() => stopped).toEqual(["browser-live-1", "browser-live-2"]);
    expect(errors).toEqual([]);
  } finally {
    await browser.close();
    await gateway.stop();
    await rm(root, { recursive: true, force: true });
  }
}, 22_000);
