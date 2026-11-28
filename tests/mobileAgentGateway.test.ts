import { EventEmitter } from "node:events";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, expect, it, vi } from "vitest";
import { chromium } from "@playwright/test";
import { ExternalAgentService } from "../src/main/externalAgentService";
import { MobileGateway } from "../src/main/mobileGateway";
import { NativeAgentCoordinator, type NativeAgentCoordinatorOptions } from "../src/main/nativeAgentCoordinator";
import { DEFAULT_CONFIG, type BrainDocument, type BrainSummary } from "../src/shared/types";

const TIME = "2026-11-27T18:00:00.000Z";
const PREVIEW_TOKEN = "b".repeat(64);
const SECRET = "private-fixture-material";
const cleanups: Array<() => Promise<void>> = [];
afterEach(async () => { for (const cleanup of cleanups.splice(0)) await cleanup(); });

async function fixture(enableForks = false) {
  const root = await mkdtemp(join(tmpdir(), "omni-mobile-agents-"));
  const lineage: Array<[id: string, parentId?: string]> =
    [["parent"], ["child", "parent"], ["other"], ["stranger", "other"], ["imported", "parent"]];
  const brains = new Map<string, BrainDocument>(lineage.map(([id, parentId]) => [id, {
    schemaVersion: 1, id, name: `Fixture ${id}`, createdAt: TIME, updatedAt: TIME,
    readiness: { state: "ready", startedAt: TIME, completedAt: TIME },
    config: { ...DEFAULT_CONFIG, architectureChoice: "standard", nativeArchitecture: undefined },
    lineage: { rootId: parentId ?? id, generation: parentId ? 1 : 0, ...(parentId ? { parentId } : {}) },
    concepts: {}, synapses: {}, ideas: [], workingMemory: [], liquidState: { values: [], timeConstants: [], lastUpdatedAt: TIME },
    messages: [], traces: [], trainingSources: [], counters: { plasticityEvents: 0, inferenceCount: 0, consolidationCycles: 0 }
  }]));
  for (const id of brains.keys()) await mkdir(join(root, id));
  const repository = { root, list: async () => [...brains.values()].map((row): BrainSummary => ({
    id: row.id, parentId: row.lineage.parentId, name: row.name, updatedAt: TIME, preset: row.config.preset,
    runtime: row.config.runtime, generation: row.lineage.generation, concepts: 0, synapses: 0, activeMode: false,
    instanceKind: row.id === "imported" ? "imported" : row.lineage.parentId ? "fork" : "original"
  })), get: async (id: string) => {
    const brain = brains.get(id); if (!brain) throw new Error("No fixture brain."); return brain;
  } };
  const send = vi.fn<NativeAgentCoordinatorOptions["sendChild"]>(async (_parent, childId, _text, _signal, turnId, current) => {
    await current();
    return { childId, turnId, text: SECRET };
  });
  const preview = vi.fn<NativeAgentCoordinatorOptions["previewMerge"]>(async (sourceBrainId, targetBrainId, current) => {
    await current?.();
    const counts = { neurons: 0, assemblies: 0, synapses: 0, replayExamples: 0 };
    return { sourceBrainId, targetBrainId, reviewToken: PREVIEW_TOKEN, note: SECRET,
      newConcepts: 2, newIdeas: 1, newSynapses: 3, newEvidence: 4, duplicateEvidence: 0, newFiles: 0, duplicateFiles: 0,
      skippedFiles: 0, fileBytes: 0, files: [], conflicts: [],
      substrate: { schemaVersion: 1, engineSchemaVersion: 1, digest: PREVIEW_TOKEN, sourceStateSha256: PREVIEW_TOKEN,
        targetStateSha256: PREVIEW_TOKEN, sourceParameterSha256: PREVIEW_TOKEN, targetParameterSha256: PREVIEW_TOKEN,
        sourceConfigSha256: PREVIEW_TOKEN, targetConfigSha256: PREVIEW_TOKEN, sourceCounts: counts, targetCounts: counts,
        additions: counts, duplicates: counts, divergent: { neurons: 0, assemblies: 0, synapses: 0 }, weightsAveraged: false }
    };
  });
  const merge = vi.fn<NativeAgentCoordinatorOptions["merge"]>(async (_child, parentId, token, current) => {
    await current?.();
    expect(token).toBe(PREVIEW_TOKEN);
    return { id: parentId, updatedAt: TIME };
  });
  let idle = false, enabled = true;
  const options: NativeAgentCoordinatorOptions = {
    repository, parentFor: id => brains.get(id)?.lineage.parentId, childStatus: () => idle ? "idle" : "running",
    parentReady: () => true, authority: async () => ({ epoch: "fixture-owner", revision: "fixture-policy", enabled }),
    sendChild: send, previewMerge: preview, merge,
    brainRoot: id => join(root, id), admitWrite: async () => {}, now: () => new Date(TIME)
  };
  const native = new NativeAgentCoordinator(options);
  const helper = new ExternalAgentService({
    brainRoot: id => join(root, id),
    authority: async brainId => ({ brainId, epoch: brainId, revision: "fixture", enabled: true, maxConcurrent: 2 }),
    openModel: async (_id, selection) => ({ channel: selection.channel, provider: "openai", model: SECRET, kind: "api",
      localResidentBytes: 0, maxOutputTokens: 32, assertCurrent: async () => {}, close: async () => {},
      turn: async () => ({ text: SECRET, toolCalls: [{ id: "fixture-call", toolId: "fixture", action: "read",
        arguments: { path: "/private/" + SECRET } }] }) }),
    tools: {
      discover: async () => [{ toolId: "fixture", action: "read", inputSchema: { type: "object" } }],
      execute: async ({ brainId, call }) => ({
        invocation: { brainId, toolId: call.toolId, action: call.action, arguments: call.arguments },
        result: { id: "fixture-tool", toolId: call.toolId, action: call.action, state: "approval-required",
          startedAt: TIME, approvalToken: SECRET }
      })
    },
    resources: { acquire: async () => ({ release: async () => {} }) }, admitWrite: async () => {}, now: () => new Date(TIME)
  });
  const createFork = vi.fn(async (parentId: string, name: string, _operationId: string,
    origin: { signal: AbortSignal; assertCurrent(): Promise<void> }) => {
    await origin.assertCurrent();
    const parent = await repository.get(parentId);
    const child = { ...parent, id: "created-fork", name, lineage: { parentId, rootId: parent.lineage.rootId, generation: parent.lineage.generation + 1 } };
    brains.set(child.id, child);
    return child;
  });
  const gateway = new MobileGateway(repository, { ingestPaths: async () => [] }, Object.assign(new EventEmitter(), {
    sendMobileTurn: async () => { throw new Error("This fixture never runs brain chat."); }, cancel: () => 0
  }), undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined, undefined,
  { native, helper, ...(enableForks ? { createFork } : {}) });
  cleanups.push(async () => { await gateway.stop(); await helper.close(); await native.close(); await rm(root, { force: true, recursive: true }); });
  async function pair(browser = false) {
    const session = await gateway.startPairing({ allowLan: false }), base = `http://127.0.0.1:${session.port}`;
    const client = browser ? "/companion/api" : "";
    const headers: Record<string, string> = browser ? { origin: base, "sec-fetch-site": "same-origin", "x-omni-browser": "1" } : {};
    const paired = await fetch(base + client + "/v1/pair", {
      method: "POST", headers: { ...headers, "content-type": "application/json", connection: "close" }, body: JSON.stringify({ code: session.code })
    });
    expect(paired.status).toBe(201);
    const { token, device } = await paired.json() as { token: string; device: { id: string } };
    const request = (body?: object, brain = "parent", override: { path?: string; authenticated?: boolean; site?: string } = {}) =>
      fetch(base + (override.path ?? client) + `/v1/brains/${brain}/agents`, { method: body ? "POST" : "GET",
        headers: { ...headers, ...(override.site ? { "sec-fetch-site": override.site } : {}), connection: "close",
          "content-type": "application/json", ...(override.authenticated !== false ? { authorization: `Bearer ${token}` } : {}) },
        ...(body ? { body: JSON.stringify(body) } : {}) });
    return { request, revoke: () => gateway.revoke(device.id) };
  }
  const pendingHelper = async (brainId: string) => {
    const run = await helper.start(brainId, { requestId: "desktop-helper", objective: SECRET });
    await vi.waitFor(async () => expect((await helper.history(brainId, run.id)).state).toBe("waiting-approval"));
    return run;
  };
  return { native, options, helper, send, preview, merge, pair, pendingHelper, createFork, startPairing: () => gateway.startPairing({ allowLan: false }),
    idle: () => { idle = true; }, disable: () => { enabled = false; },
    changeFork: async () => { (await repository.get("child")).updatedAt = "2026-11-27T18:03:00.000Z"; } };
}

const nativeMessage = { command: "message-native", confirmed: true, childId: "child", requestId: "message-1", text: "A synthetic message" };
const reviewMerge = { command: "review-native-merge", childId: "child", confirmed: true };
const confirmMerge = (reviewId: string) => ({ command: "confirm-native-merge", childId: "child", reviewId, confirmed: true });

it("previews only the chosen direct fork and queues its exact merge only after separate paired confirmation", async () => {
  const f = await fixture(), client = await f.pair(), other = await f.pair();
  f.idle();
  expect((await client.request({ ...reviewMerge, childId: "imported" })).status).toBe(409);
  const response = await client.request(reviewMerge);
  expect(response.status).toBe(200);
  const { review } = await response.json();
  expect(review).toMatchObject({ parentId: "parent", childId: "child", sourceName: "Fixture child", targetName: "Fixture parent",
    newConcepts: 2, newIdeas: 1, newSynapses: 3, newEvidence: 4, canApply: true, sourceRetained: true, weightsAveraged: false });
  expect(JSON.stringify(review)).not.toMatch(new RegExp(`${SECRET}|${PREVIEW_TOKEN}|reviewToken`));
  await f.native.tick("parent");
  expect(await f.native.jobs("parent")).toEqual([]);
  expect(f.merge).not.toHaveBeenCalled();
  const confirm = confirmMerge(review.id);
  expect((await other.request(confirm)).status).toBe(409);
  expect((await client.request(confirm, "other")).status).toBe(409);
  expect((await client.request({ ...confirm, reviewToken: PREVIEW_TOKEN })).status).toBe(400);
  expect((await client.request({ ...confirm, confirmed: false })).status).toBe(400);
  const accepted = await client.request(confirm);
  expect(accepted.status).toBe(202);
  const { job } = await accepted.json();
  expect(job).toMatchObject({ kind: "merge", state: "queued", childId: "child", canStop: true });
  expect((await client.request(confirm)).status).toBe(409);
  await f.native.tick("parent");
  expect(await f.native.wait("parent", job.id)).toMatchObject({ state: "applied", sourceRetained: true });
  expect(f.merge).toHaveBeenCalledOnce();
  expect(f.send).not.toHaveBeenCalled();
});

it("rejects a changed reviewed fork and cancels a queued merge when its pairing is revoked", async () => {
  const f = await fixture(), client = await f.pair();
  f.idle();
  const initial = await (await client.request(reviewMerge)).json();
  expect(initial.review?.id).toBeTruthy();
  await f.changeFork();
  expect((await client.request(confirmMerge(initial.review.id))).status).toBe(409);
  const fresh = await (await client.request(reviewMerge)).json();
  const accepted = await client.request(confirmMerge(fresh.review.id));
  expect(accepted.status).toBe(202);
  const { job } = await accepted.json();
  await client.revoke(); await f.native.tick("parent");
  expect(await f.native.status("parent", job.id)).toMatchObject({ state: "cancelled" });
  expect(f.merge).not.toHaveBeenCalled();
});

it("stops only a pre-apply merge from the exact pairing that queued it", async () => {
  const f = await fixture(), client = await f.pair(), other = await f.pair();
  f.idle();
  const { review } = await (await client.request(reviewMerge)).json();
  expect(review?.id).toBeTruthy();
  const { job } = await (await client.request(confirmMerge(review.id))).json();
  const stop = { command: "stop-native-merge", jobId: job.id, confirmed: true };
  expect((await other.request(stop)).status).toBe(409);
  expect((await client.request(stop, "other")).status).toBe(409);
  expect(await (await client.request(stop)).json()).toMatchObject({ job: { state: "cancelled", canStop: false } });
  await f.native.tick("parent");
  expect(f.merge).not.toHaveBeenCalled();
});

it("does not replace a human-reviewed merge with a fresh plan that changed before dispatch", async () => {
  const f = await fixture(), client = await f.pair();
  f.idle();
  const { review } = await (await client.request(reviewMerge)).json();
  const { job } = await (await client.request(confirmMerge(review.id))).json();
  const previouslyReviewed = await f.preview.mock.results[0]!.value;
  f.preview.mockResolvedValueOnce({ ...previouslyReviewed, reviewToken: "c".repeat(64) });
  await f.native.tick("parent");
  expect(await f.native.wait("parent", job.id)).toMatchObject({ state: "failed" });
  expect(f.merge).not.toHaveBeenCalled();
});

it("does not approve a no-op Mini learned-state return", async () => {
  const f = await fixture(), client = await f.pair();
  f.idle();
  const preview = f.preview.getMockImplementation()!;
  f.preview.mockImplementationOnce(async (...args) => ({ ...await preview(...args), learnedMiniRoles: 0 }));
  const { review } = await (await client.request(reviewMerge)).json();
  expect(review).toMatchObject({ learnedMiniRoles: 0, canApply: false });
  expect((await client.request(confirmMerge(review.id))).status).toBe(409);
  expect(await f.native.jobs("parent")).toEqual([]);
  expect(f.merge).not.toHaveBeenCalled();
});

it("reports an applying merge honestly instead of cancelling an already-dispatched effect", async () => {
  const f = await fixture(), client = await f.pair();
  f.idle();
  let enter!: () => void, release!: () => void;
  const entered = new Promise<void>(resolve => { enter = resolve; });
  const held = new Promise<void>(resolve => { release = resolve; });
  f.merge.mockImplementationOnce(async (_child, parent, _token, current, signal) => {
    await current?.(); enter();
    await held; expect(signal?.aborted).toBe(false);
    return { id: parent, updatedAt: TIME };
  });
  const { review } = await (await client.request(reviewMerge)).json();
  const { job } = await (await client.request(confirmMerge(review.id))).json();
  await f.native.tick("parent");
  try {
    await Promise.race([entered, f.native.wait("parent", job.id).then(() => { throw new Error("Apply did not enter"); })]);
    const stop = { command: "stop-native-merge", jobId: job.id, confirmed: true };
    expect(await (await client.request(stop)).json()).toMatchObject({ job: { state: "applying", canStop: false } });
  } finally { release(); }
  expect(await f.native.wait("parent", job.id)).toMatchObject({ state: "applied" });
});

it("creates only the explicitly confirmed saved fork of the reviewed exact brain and pairing", async () => {
  const f = await fixture(true), client = await f.pair(), other = await f.pair();
  const status = await (await client.request()).json();
  expect(status.forkReview?.id).toEqual(expect.stringMatching(/^[a-f0-9-]{36}$/u));
  const payload = { command: "create-native-fork", confirmed: true, reviewId: status.forkReview.id, name: "Saved branch" };
  expect((await client.request({ ...payload, confirmed: false })).status).toBe(400);
  expect((await client.request({ ...payload, parentId: "other" })).status).toBe(400);
  expect((await client.request({ ...payload, name: "x".repeat(121) })).status).toBe(400);
  expect((await client.request(payload, "other")).status).toBe(409);
  expect((await other.request(payload)).status).toBe(409);
  expect(f.createFork).not.toHaveBeenCalled();
  const result = await client.request(payload);
  expect(result.status).toBe(201);
  expect(await result.json()).toEqual({ schemaVersion: 1, brainId: "parent", fork: {
    id: "created-fork", parentId: "parent", name: "Saved branch"
  } });
  expect((await client.request(payload)).status).toBe(409);
  expect(f.createFork).toHaveBeenCalledOnce();
  expect(await f.native.jobs("parent")).toEqual([]);
  expect(f.send).not.toHaveBeenCalled();
});

it("does not dispatch a held create after the original pairing is revoked", async () => {
  const f = await fixture(true), client = await f.pair();
  const { forkReview } = await (await client.request()).json();
  let enter!: () => void, release!: () => void;
  const entered = new Promise<void>(resolve => { enter = resolve; });
  const held = new Promise<void>(resolve => { release = resolve; });
  f.createFork.mockImplementationOnce(async (_parent, _name, _id, origin) => {
    enter(); await held;
    expect(origin.signal.aborted).toBe(true);
    await origin.assertCurrent();
    throw new Error("The revoked origin must throw first.");
  });
  const completing = client.request({ command: "create-native-fork", confirmed: true, reviewId: forkReview?.id, name: "Revoked" });
  await Promise.race([entered, completing.then(async result => { throw new Error("Missing Create dispatch: " + result.status); })]);
  await client.revoke(); release();
  expect((await completing).status).toBe(409);
  expect((await f.native.list("parent")).map(fork => fork.id)).toEqual(["child"]);
});

it("refuses a reviewed fork if the underlying agent permission was disabled after review", async () => {
  const f = await fixture(true), client = await f.pair();
  const { forkReview } = await (await client.request()).json();
  expect(forkReview?.id).toBeTruthy();
  f.disable();
  expect((await client.request({ command: "create-native-fork", confirmed: true, reviewId: forkReview.id, name: "Refused" })).status).toBe(409);
  expect(f.createFork).not.toHaveBeenCalled();
});

it("lists only exact saved fork and helper statuses, without private prompts, tool approvals or merge internals", async () => {
  const f = await fixture(), client = await f.pair();
  const merge = await f.native.queueMerge("parent", "child", { requestId: "studio-merge" });
  const own = await f.pendingHelper("parent"), other = await f.pendingHelper("other");
  expect((await client.request(undefined, "parent", { authenticated: false })).status).toBe(401);
  const response = await client.request();
  expect(response.status).toBe(200);
  const view = await response.json();
  expect(view).toEqual({
    schemaVersion: 1, brainId: "parent", canMessage: true, canReviewMerge: true,
    native: [{ id: "child", name: "Fixture child", state: "running" }],
    jobs: [{ id: merge.id, childId: "child", kind: "merge", state: "queued", updatedAt: TIME, canStop: false }],
    helpers: [{ id: own.id, channel: "assistant", state: "waiting-approval", updatedAt: TIME, canStop: true }]
  });
  expect(JSON.stringify(view)).not.toMatch(new RegExp(`${SECRET}|${other.id}|stranger|approvalToken|reviewToken`));
  f.disable();
  expect(await (await client.request()).json()).toMatchObject({ canMessage: false });
  expect((await client.request(nativeMessage)).status).toBe(409);
});

it("rejects unconfirmed, unknown, oversized and wrong-brain controls without dispatch", async () => {
  const f = await fixture(), client = await f.pair(), other = await f.pendingHelper("other");
  for (const body of [{ ...nativeMessage, confirmed: false }, { ...nativeMessage, extra: "host-path" },
    { ...nativeMessage, text: "é".repeat(2050) }, { command: "start-helper", confirmed: true, connection: "cli" },
    { command: "approve", confirmed: true, token: SECRET }]) {
    expect((await client.request(body)).status).toBe(400);
  }
  expect((await client.request({ ...nativeMessage, childId: "stranger" })).status).toBe(409);
  expect((await client.request({ ...nativeMessage, childId: "imported" })).status).toBe(409);
  expect((await client.request({ command: "stop-helper", confirmed: true, helperId: other.id })).status).toBe(409);
  expect(await f.native.jobs("parent")).toEqual([]);
  expect((await f.helper.history("other", other.id)).state).toBe("waiting-approval");
  expect(f.send).not.toHaveBeenCalled();
});

it("queues and deduplicates confirmed native messages and stops only actual message jobs, not merges", async () => {
  const f = await fixture(), client = await f.pair();
  const merge = await f.native.queueMerge("parent", "child", { requestId: "studio-merge" });
  const queued = await client.request(nativeMessage);
  expect(queued.status).toBe(202);
  const { job } = await queued.json() as { job: { id: string } };
  expect(job).toMatchObject({ childId: "child", kind: "message", state: "queued", canStop: true });
  expect(await (await client.request(nativeMessage)).json()).toMatchObject({ job: { id: job.id } });
  expect((await client.request({ ...nativeMessage, text: "Do different work" })).status).toBe(409);
  const stop = (jobId: string, brain = "parent") => client.request({ command: "stop-native-message", jobId, confirmed: true }, brain);
  expect((await stop(job.id, "other")).status).toBe(409);
  expect((await stop(merge.id)).status).toBe(409);
  expect(await (await stop(job.id)).json()).toMatchObject({ job: { state: "cancelled", canStop: false } });
  expect(await f.native.status("parent", merge.id)).toMatchObject({ state: "queued" });
  expect(f.send).not.toHaveBeenCalled();
});

it("stops a helper only through its bound browser pairing and returns no private run data", async () => {
  const f = await fixture(), browser = await f.pair(true), native = await f.pair();
  const own = await f.pendingHelper("parent");
  const stop = { command: "stop-helper", helperId: own.id, confirmed: true };
  expect((await browser.request(undefined, "parent", { site: "cross-site" })).status).toBe(403);
  expect((await native.request(stop, "parent", { path: "/companion/api" })).status).toBe(403);
  const response = await browser.request(stop);
  expect(response.status).toBe(200);
  expect(await response.json()).toEqual({ schemaVersion: 1, brainId: "parent", helper: {
    id: own.id, channel: "assistant", state: "cancelled", updatedAt: TIME, canStop: false
  } });
  expect((await f.helper.history("parent", own.id)).state).toBe("cancelled");
});

it("cannot dispatch queued companion work after gateway pairing is revoked or after a coordinator restart", async () => {
  const f = await fixture(), client = await f.pair(), browser = await f.pair(true);
  expect((await client.request(nativeMessage)).status).toBe(202);
  expect((await browser.request(nativeMessage)).status).toBe(202);
  const queued = await f.native.jobs("parent");
  expect(queued).toHaveLength(2); // Same client-generated ID, different authenticated pairings.
  await client.revoke(); f.idle();
  await f.native.tick("parent");
  expect(await f.native.status("parent", queued[0]!.id)).toMatchObject({ state: "cancelled" });
  expect(await f.native.wait("parent", queued[1]!.id)).toMatchObject({ state: "complete" });
  expect(f.send).toHaveBeenCalledTimes(1);
  expect((await client.request()).status).toBe(401);

  const controller = new AbortController();
  const saved = await f.native.messageCompanion("parent", "child", { requestId: "pending-restart", text: "Do not replay" }, {
    signal: controller.signal, assertCurrent: async () => {}
  });
  await f.native.close();
  const restored = new NativeAgentCoordinator(f.options);
  try {
    await restored.tick("parent");
    expect(await restored.status("parent", saved.id)).toMatchObject({ state: "cancelled" });
    expect(f.send).toHaveBeenCalledTimes(1);
  } finally { await restored.close(); }
});

it("aborts an admitted message's runner when its browser pairing is revoked", async () => {
  const f = await fixture(), browser = await f.pair(true);
  const observed: AbortSignal[] = [];
  f.send.mockImplementation(async (_parent, _child, _text, signal, _turn, current) => {
    await current();
    observed.push(signal);
    await new Promise<never>((_resolve, reject) => {
      if (signal.aborted) reject(signal.reason);
      else signal.addEventListener("abort", () => reject(signal.reason), { once: true });
    });
    throw new Error("A revoked pairing cannot authorize a native effect.");
  });
  const response = await browser.request(nativeMessage);
  expect(response.status).toBe(202);
  const { job } = await response.json() as { job: { id: string } };
  f.idle(); await f.native.tick("parent");
  await vi.waitFor(() => expect(observed).toHaveLength(1));
  await browser.revoke();
  expect(observed[0]?.aborted).toBe(true);
  expect(await f.native.wait("parent", job.id)).toMatchObject({ state: "interrupted" });
});

it.skipIf(!process.env.OMNI_BROWSER_TEST_CHROME)("uses the browser panel to verify a native message and stop that exact job", async () => {
  const f = await fixture(), session = await f.startPairing();
  const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME, timeout: 8000 });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(3500);
    await page.goto(`http://127.0.0.1:${session.port}/companion/`);
    await page.getByLabel("One-time code").fill(session.code);
    await page.getByRole("button", { name: "Pair", exact: true }).click();
    await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
    await page.getByText("Agents & native forks", { exact: true }).click();
    await page.getByRole("button", { name: "Refresh agent status" }).click();
    await page.getByRole("list", { name: "Native forks" }).getByText("Fixture child").waitFor();
    await page.getByLabel("Native fork for task").selectOption("child");
    await page.getByLabel("Fork task instructions").fill("Review this exact synthetic message.");
    const send = page.getByRole("button", { name: "Review & queue task" });
    await Promise.all([page.waitForEvent("dialog").then(dialog => dialog.dismiss()), send.click()]);
    expect(await f.native.jobs("parent")).toEqual([]);
    await Promise.all([page.waitForEvent("dialog").then(dialog => {
      expect(dialog.message()).toContain("Fixture child");
      return dialog.accept();
    }), send.click()]);
    const jobs = page.getByRole("list", { name: "Native agent jobs" });
    await jobs.getByText(/Fork task.+Fixture child.+queued/).waitFor();
    await Promise.all([page.waitForEvent("dialog").then(dialog => dialog.accept()),
      jobs.getByRole("button", { name: "Stop task" }).click()]);
    await jobs.getByText(/Fork task.+Fixture child.+cancelled/).waitFor();
    expect(await f.native.jobs("parent")).toMatchObject([{ childId: "child", state: "cancelled" }]);
    expect(f.send).not.toHaveBeenCalled();
  } finally { await browser.close(); }
}, 15_000);

it.skipIf(!process.env.OMNI_BROWSER_TEST_CHROME)("shows the reviewed browser merge direction before requesting the merge", async () => {
  const f = await fixture(), session = await f.startPairing();
  f.idle();
  const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME, timeout: 8000 });
  try {
    const page = await browser.newPage(); page.setDefaultTimeout(3500);
    await page.goto(`http://127.0.0.1:${session.port}/companion/`);
    await page.getByLabel("One-time code").fill(session.code);
    await page.getByRole("button", { name: "Pair", exact: true }).click();
    await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
    await page.getByText("Agents & native forks", { exact: true }).click();
    await page.getByRole("button", { name: "Refresh agent status" }).click();
    const review = page.getByRole("button", { name: "Review merge for Fixture child" });
    await Promise.all([page.waitForEvent("dialog").then(dialog => {
      expect(dialog.message()).toMatch(/Fixture child.+Fixture parent/s);
      expect(dialog.message()).toContain("2 concepts");
      return dialog.dismiss();
    }), review.click()]);
    expect(await f.native.jobs("parent")).toEqual([]);
    await Promise.all([page.waitForEvent("dialog").then(dialog => dialog.accept()), review.click()]);
    await page.getByRole("list", { name: "Native agent jobs" }).getByText(/Learned-state merge.+Fixture child.+queued/).waitFor();
    expect(f.merge).not.toHaveBeenCalled();
  } finally { await browser.close(); }
}, 15_000);

it.skipIf(!process.env.OMNI_BROWSER_TEST_CHROME)("creates a saved fork only after explicit browser confirmation", async () => {
  const f = await fixture(true), session = await f.startPairing();
  const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME, timeout: 8000 });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(3500);
    await page.goto(`http://127.0.0.1:${session.port}/companion/`);
    await page.getByLabel("One-time code").fill(session.code);
    await page.getByRole("button", { name: "Pair", exact: true }).click();
    await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
    await page.getByText("Agents & native forks", { exact: true }).click();
    await page.getByRole("button", { name: "Refresh agent status" }).click();
    await page.getByLabel("Native fork name").fill("Reviewed browser fork");
    const create = page.getByRole("button", { name: "Review & create fork" });
    await Promise.all([page.waitForEvent("dialog").then(dialog => dialog.dismiss()), create.click()]);
    expect(f.createFork).not.toHaveBeenCalled();
    await Promise.all([page.waitForEvent("dialog").then(dialog => dialog.accept()), create.click()]);
    await page.getByRole("list", { name: "Native forks" }).getByText("Reviewed browser fork").waitFor();
    expect(f.createFork).toHaveBeenCalledOnce();
    expect(f.send).not.toHaveBeenCalled();
  } finally { await browser.close(); }
}, 15_000);
