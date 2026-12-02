import { EventEmitter } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { MobileGateway } from "../src/main/mobileGateway";
import type { RouterSpikeActivity, RouterSpikeQuery } from "../src/shared/routerActivity";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";

const privateEpoch = "8".repeat(32);
const route = "/v1/brains/fixture/map/activity";
const emptyReceipt = (brainId: string, query: RouterSpikeQuery, changes: Partial<RouterSpikeActivity> = {}): RouterSpikeActivity => ({
  brainId, captureId: query.captureId, epoch: privateEpoch, source: "actual-lif-hard-spikes", owner: "root.router.population",
  channelIdentity: "brainId:root.router.population:channelIndex", available: true, enabled: true, observed: false,
  channelStart: 0, admittedCount: 2, requestedCount: 16, totalChannels: 2, ringBytes: 64_000, frameCapacity: 2000,
  lastSequence: 0, firstAvailableSequence: 0, nextSequence: query.afterSequence ?? 0, droppedFrames: 0, missedFrames: 0,
  hasMore: false, frames: [], semanticNeuronMapping: false, synapseFiringObserved: false, ...changes
});

async function fixture(routerActivity: (brainId: string, query: RouterSpikeQuery, signal?: AbortSignal) => Promise<unknown>) {
  const root = await mkdtemp(join(tmpdir(), "omni-companion-router-test-"));
  const gateway = new MobileGateway({ root, list: async () => [], get: async id => ({ id, readiness: { state: "ready" },
    config: DEFAULT_CONFIG } as BrainDocument) }, { ingestPaths: async () => { throw new Error("Map must not train a brain."); },
    loadInstance: async () => { throw new Error("Map must not load a brain."); } }, Object.assign(new EventEmitter(), {
    sendMobileTurn: async () => { throw new Error("Map must not generate."); }, cancel: () => 0
  }));
  gateway.attachRouterActivity?.({ routerActivity });
  const first = await gateway.startPairing({ allowLan: false }), base = `http://127.0.0.1:${first.port}`;
  const send = (path: string, token?: string, body?: unknown, method = body === undefined ? "GET" : "POST", browser = false) =>
    fetch(`${base}${browser ? "/companion/api" : ""}${path}`, { method, body: body === undefined ? undefined : JSON.stringify(body), headers: {
      connection: "close", ...(token ? { authorization: `Bearer ${token}` } : {}), ...(body === undefined ? {} : { "content-type": "application/json" }),
      ...(browser ? { "x-omni-browser": "1", "sec-fetch-site": "same-origin", origin: base } : {})
    } });
  const enroll = async (code: string, browser = false) => (await send("/v1/pair", undefined, { code, deviceName: browser ? "Browser observer" : "Native observer" }, "POST", browser)).json();
  return { send, token: await enroll(first.code), gateway,
    enroll: async (browser = false) => enroll((await gateway.startPairing({ allowLan: false })).code, browser),
    close: async () => { await gateway.stop(); await rm(root, { recursive: true, force: true }); } };
}

it("streams only bounded actual frames for the exact paired capture without disclosing its private epoch", async () => {
  const queries: RouterSpikeQuery[] = [];
  const host = await fixture(async (brain, query) => {
    queries.push(query);
    if (!query.epoch || !query.enabled) return emptyReceipt(brain, query, { enabled: query.enabled });
    return emptyReceipt(brain, query, { observed: true, lastSequence: 1, firstAvailableSequence: 1, nextSequence: 1,
      frames: [{ sequence: 1, observedAtUnix: 1_792_000_000, monotonicNs: "987645321", channelStart: 0, spikes: [1, 0] }] });
  });
  try {
    const browser = await host.enroll(true);
    expect((await host.send(route, undefined, {})).status).toBe(401);
    expect((await host.send(route, browser.token, { replace: true }, "POST", true)).status).toBe(400);
    const started = await host.send(route, browser.token, {}, "POST", true);
    expect(started.status).toBe(201);
    const body = await started.json(), id: string = body.captureId;
    expect(body).toEqual({ schemaVersion: 1, brainId: "fixture", captureId: expect.stringMatching(/^[\da-f-]{36}$/),
      available: true, active: true, channelStart: 0, channelCount: 2, frames: [], droppedFrames: 0, reason: null });
    expect(queries[0]).toMatchObject({ enabled: true, captureId: id, start: 0, count: 16, nonReplacingLeaseMs: 60_000, pageSize: 24 });
    const poll = `${route}/${id}`;
    expect((await host.send(poll, host.token.token)).status).toBe(404);
    expect((await host.send(poll, host.token.token, undefined, "DELETE")).status).toBe(404);
    expect((await host.send(poll.replace("fixture", "other"), browser.token, undefined, "GET", true)).status).toBe(404);
    const next = await host.send(poll, browser.token, undefined, "GET", true);
    expect(await next.json()).toEqual({ ...body, frames: [{ sequence: 1, observedAtUnix: 1_792_000_000, spikes: [1, 0] }] });
    expect(queries[1]).toMatchObject({ enabled: true, captureId: id, epoch: privateEpoch, afterSequence: 0 });
    expect((await host.send(poll, browser.token, undefined, "GET", true)).status).toBe(429);
    const deleted = await host.send(poll, browser.token, undefined, "DELETE", true);
    expect(await deleted.json()).toEqual({ schemaVersion: 1, brainId: "fixture", captureId: id, active: false });
    expect(queries[2]).toMatchObject({ enabled: false, captureId: id, epoch: privateEpoch, afterSequence: 1 });
    expect((await host.send(poll, browser.token, undefined, "GET", true)).status).toBe(404);
  } finally { await host.close(); }
});

it("reports unsupported/busy owners without fake frames and retires an exact start that races revocation", async () => {
  let release!: () => void, entered!: () => void, mode = "unsupported";
  const inFlight = new Promise<void>(resolve => { entered = resolve; });
  const decision = new Promise<void>(resolve => { release = resolve; });
  const queries: RouterSpikeQuery[] = [];
  const host = await fixture(async (brain, query) => {
    queries.push(query);
    if (mode === "unsupported") return emptyReceipt(brain, query, { available: false, enabled: false, epoch: null, channelStart: 0,
      admittedCount: 0, reason: "router-spike-capture-busy", totalChannels: null });
    if (query.enabled) { entered(); await decision; }
    return emptyReceipt(brain, query, { enabled: query.enabled });
  });
  try {
    const native = await host.enroll();
    const unsupported = await host.send(route, host.token.token, {});
    expect(unsupported.status).toBe(200);
    expect(await unsupported.json()).toMatchObject({ available: false, active: false, captureId: null, frames: [],
      reason: expect.stringMatching(/already observing/) });
    mode = "start";
    const request = host.send(route, native.token, {});
    await Promise.race([inFlight, request.then(response => { throw new Error(`The start was not held: ${response.status}`); })]);
    // Pairing authority must be revoked while the worker still owns allocation.
    const revoking = host.gateway.revoke(native.device.id);
    await expect.poll(async () => (await host.gateway.status()).devices.some(device => device.id === native.device.id)).toBe(false);
    release();
    await revoking;
    expect((await request).status).toBe(409);
    expect(queries[2]).toMatchObject({ enabled: false, epoch: privateEpoch, captureId: queries[1]?.captureId });
  } finally { release(); await host.close(); }
});

it("keeps a selected channel range bound through polling and retirement", async () => {
  const queries: RouterSpikeQuery[] = [];
  const host = await fixture(async (brain, query) => {
    queries.push(query);
    return emptyReceipt(brain, query, { channelStart: 96, requestedCount: 32, admittedCount: 8,
      totalChannels: 104, enabled: query.enabled });
  });
  try {
    for (const payload of [{ start: 96 }, { start: -1, count: 32 }, { start: 96, count: 65 },
      { start: 96, count: 32, replace: true }, { start: 2 ** 31 - 2, count: 32 }]) {
      expect((await host.send(route, host.token.token, payload)).status).toBe(400);
    }
    expect(queries).toHaveLength(0);
    const started = await host.send(route, host.token.token, { start: 96, count: 32 });
    expect(started.status).toBe(201);
    const first = await started.json();
    expect(first).toMatchObject({ channelStart: 96, channelCount: 8 });
    const active = route + "/" + first.captureId;
    expect((await host.send(active, host.token.token)).status).toBe(200);
    expect((await host.send(active, host.token.token, undefined, "DELETE")).status).toBe(200);
    expect(queries.map(({ start, count, enabled }) => ({ start, count, enabled }))).toEqual([
      { start: 96, count: 32, enabled: true }, { start: 96, count: 32, enabled: true },
      { start: 96, count: 32, enabled: false }
    ]);
  } finally { await host.close(); }
});

it.each([16, 128])("keeps the selected %i-contact window bound to its paired observation", async size => {
  const firstOffset = size === 16 ? 2 : 128;
  const total = size === 16 ? 3 : 131;
  const queries: RouterSpikeQuery[] = [];
  const transmissionEpoch = "f".repeat(32);
  const host = await fixture(async (brain, query) => {
    queries.push(query);
    const prefix = brain + ":root.router.population:";
    const contactId = brain + ":root.router.synapses:r0_c0:1:0";
    const offset = query.contactOffset ?? 0;
    const emitted = query.transmissionEpoch && query.enabled ? 1 : 0;
    const selectedEpoch = offset === firstOffset ? transmissionEpoch : "e".repeat(32);
    const cells = { sourceChannel: 0, targetChannel: 1, sourceId: prefix + "0", targetId: prefix + "1", blockId: "r0_c0",
      effectiveWeight: 1 as const, connectionStrength: 3, connectionResistance: 0 };
    const baseContact = { ...cells, id: contactId, owner: "root.router.synapses" as const,
      parallelLayer: 0, effectiveContribution: 3, eligibility: 0, stability: 0, uses: 1,
      isRepeatedContact: false, parallelOrdinal: 0, parallelRootId: contactId, firingObserved: false as const };
    const contacts = Array.from({ length: Math.min(size, total - offset) }, (_, layer) => {
      const blockId = layer ? `r0_c0_p${layer}` : "r0_c0";
      return { ...baseContact, id: `${brain}:root.router.synapses:${blockId}:1:0`, blockId,
        parallelLayer: layer, parallelOrdinal: layer, isRepeatedContact: layer > 0 };
    });
    return emptyReceipt(brain, query, { available: true, enabled: query.enabled,
      contactSnapshot: { source: "actual-allocated-router-contacts", owner: "root.router.synapses", available: true, observed: true,
        capturedAtUnix: 1_790_000_000, topologyGeneration: 2, totalContacts: total, offset, returned: contacts.length, pageSize: size,
        hasMore: offset + contacts.length < total, synapseFiringObserved: false, contacts },
      transmissionPage: { source: "actual-packed-contact-transmissions", owner: "root.router.synapses", available: true,
        enabled: query.enabled, observed: Boolean(emitted), captureEpoch: privateEpoch, epoch: selectedEpoch,
        layoutDigest: "c".repeat(64), selectedContactOffset: offset, selectedContactCount: contacts.length, ringCapacity: 16,
        lastSequence: emitted, firstAvailableSequence: emitted, nextSequence: emitted, droppedRecords: 0, missedRecords: 0,
        pageSize: 24, hasMore: false, postsynapticFiringObserved: false, events: emitted ? [{ ...cells,
          sequence: 1, operationSequence: 1, observedAtUnix: 1_790_000_001, monotonicNs: "723", contactId,
          sourceInput: 2, effectiveContribution: 6, classification: "excitatory", transmissionObserved: true,
          postsynapticFiringObserved: false }] : [] } });
  });
  try {
    expect((await host.send(route, host.token.token, { contactOffset: 2 })).status).toBe(400);
    for (const payload of [{ contactPageSize: size }, { transmissions: true, contactPageSize: 129 },
      { transmissions: true, contactPageSize: 0 }, { transmissions: true, contactPageSize: null }]) {
      expect((await host.send(route, host.token.token, payload)).status).toBe(400);
    }
    const start = await host.send(route, host.token.token, { start: 0, count: 16, transmissions: true, contactOffset: firstOffset,
      ...(size === 16 ? {} : { contactPageSize: size }) });
    expect(start.status).toBe(201);
    const page = await start.json();
    expect(page.transmissions).toEqual({ available: true, events: [], droppedRecords: 0,
      window: { offset: firstOffset, count: total - firstOffset, total, hasPrevious: true, hasNext: false } });
    expect(JSON.stringify(page)).not.toContain(privateEpoch);
    expect(queries[0]).toMatchObject({ leasedContactTransmissions: true, nonReplacingLeaseMs: 60_000,
      contactOffset: firstOffset, contactPageSize: size, transmissionPageSize: 24 });
    const poll = await host.send(route + "/" + page.captureId, host.token.token);
    expect(poll.status).toBe(200);
    const polled = await poll.json();
    expect(polled.transmissions.events).toEqual([{ sequence: 1, observedAtUnix: 1_790_000_001,
      sourceChannel: 0, targetChannel: 1, classification: "excitatory", effectiveContribution: 6 }]);
    expect(JSON.stringify(polled)).not.toContain(transmissionEpoch);
    expect(queries[1]).not.toHaveProperty("leasedContactTransmissions");
    expect(queries[1]).toMatchObject({ transmissionEpoch, afterTransmissionSequence: 0 });
    const path = route + "/" + page.captureId;
    const other = await host.enroll();
    expect((await host.send(path, other.token, { direction: "previous" })).status).toBe(404);
    expect((await host.send(path, host.token.token, { direction: "previous", offset: 0 })).status).toBe(400);
    await new Promise(resolve => setTimeout(resolve, 525));
    const changed = await host.send(path, host.token.token, { direction: "previous" });
    expect(changed.status).toBe(200);
    expect(await changed.json()).toMatchObject({ captureId: page.captureId, active: true,
      transmissions: { window: { offset: 0, count: Math.min(size, total), total, hasPrevious: false, hasNext: size === 128 }, events: [] } });
    expect(queries[2]).toMatchObject({ enabled: true, captureId: page.captureId, epoch: privateEpoch, contactOffset: 0, contactPageSize: size });
    expect(queries[2]).not.toHaveProperty("transmissionEpoch");
    expect((await host.send(path, host.token.token, undefined, "DELETE")).status).toBe(200);
    expect(queries[3]).toMatchObject({ contactOffset: 0, contactPageSize: size, epoch: privateEpoch, enabled: false,
      transmissionEpoch: "e".repeat(32), afterTransmissionSequence: 0 });
  } finally { await host.close(); }
});
