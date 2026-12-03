import { mkdtemp, mkdir, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ExternalAdviceService, validateExternalAdviceWorkspace } from "../src/main/externalAdviceService";
import type { ExternalAdviceClientRequest, ExternalAdviceDeltaHandler } from "../src/main/externalAdviceClient";
import { APP_MODEL_CONNECTIONS_ID, type ExternalAdviceChannel, type ExternalAdviceChannelConfiguration } from "../src/shared/externalAdvice";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const config = (model = "shared-model"): ExternalAdviceChannelConfiguration => ({ enabled: true, provider: "openai", model,
  maxOutputTokens: 256, context: { includeTask: false, includeActivity: false, maxCharacters: 0 } });
async function fixture(fetcher: typeof fetch = vi.fn(async () => new Response(JSON.stringify({ data: [{ id: "listed-model" }] }),
  { headers: { "content-type": "application/json" } }))) {
  const root = await mkdtemp(join(tmpdir(), "omni-app-model-links-")); roots.push(root);
  const values = new Map<string, string>(), grants = new Set<string>();
  const secrets = { get: async (id: string) => values.get(id), has: async (id: string) => values.has(id),
    set: async (id: string, value: string) => { values.set(id, value); return "encrypted" as const; },
    remove: async (id: string) => values.delete(id), persistence: () => "encrypted" as const };
  const brainRoot = vi.fn(async (owner: string) => { const path = join(root, owner); await mkdir(path, { recursive: true }); return path; });
  const authority = vi.fn(async (brainId: string, channel: ExternalAdviceChannel) => ({ brainId, channel,
    enabled: grants.has(`${brainId}:${channel}`), ownerEpoch: grants.has(`${brainId}:${channel}`) ? "granted" : "unactivated",
    revision: grants.has(`${brainId}:${channel}`) ? 1 : 0 }));
  const selectContext = vi.fn(async (input: { brainId: string; channel: ExternalAdviceChannel; selection: ExternalAdviceChannelConfiguration["context"] }) => ({
    format: "omni-external-advice-selected-context" as const, version: 1 as const, ...input,
    items: [], includedCharacters: 0, omittedItems: 0, truncated: false }));
  const agentTurn = vi.fn(async () => ({ text: "fake reply", toolCalls: [] }));
  const options = { deviceDirectory: join(root, "device"), brainRoot, authority, selectContext, agentTurn,
    admitWrite: async () => undefined, admitDeviceWrite: vi.fn(async () => undefined), discoveryFetch: fetcher };
  const client = { stream: vi.fn(async (_request: ExternalAdviceClientRequest, delta: ExternalAdviceDeltaHandler) => {
    await delta("fake reply"); return { text: "fake reply", finishReason: "stop" };
  }) };
  const service = new ExternalAdviceService(client, secrets, options);
  const globalSave = async (configuration = config(), channel: ExternalAdviceChannel = "assistant") => service.configureGlobal({
    channel, configuration, expectedRevision: (await service.globalSettings()).revision });
  const activate = async (owner: string, selected: ExternalAdviceChannel = "assistant") => {
    const before = await service.settings(owner);
    return service.configureBrainActivation(owner, { channel: selected, expectedRevision: before.revision,
      configuration: { ...before[selected], enabled: true } });
  };
  return { root, service, secrets, options, brainRoot, authority, selectContext, agentTurn, grants, client, fetcher, globalSave, activate };
}

describe("installation-owned model connections", () => {
  it("configures and reloads model links and credentials without any brain, context or consent lookup", async () => {
    const f = await fixture();
    expect(await f.service.globalSettings()).toMatchObject({ brainId: APP_MODEL_CONNECTIONS_ID, revision: 1, assistant: { enabled: false } });
    await f.service.saveCredential({ provider: "openai", credential: "synthetic-device-key" });
    await f.globalSave();
    const reopened = new ExternalAdviceService(f.client, f.secrets, f.options);
    expect(await reopened.globalSettings()).toMatchObject({ connectionScope: "app", revision: 2, assistant: config() });
    expect(await reopened.credentialStatus()).toContainEqual(expect.objectContaining({ provider: "openai", configured: true }));
    expect(f.brainRoot).not.toHaveBeenCalled(); expect(f.authority).not.toHaveBeenCalled(); expect(f.selectContext).not.toHaveBeenCalled();
    expect(f.options.admitDeviceWrite).toHaveBeenCalled();
    expect(await readFile(join(f.root, "device/external-model-connections.json"), "utf8")).not.toContain("synthetic-device-key");
    reopened.close(); f.service.close();
  });
  it("shares provider/model settings across brains without granting either brain authority", async () => {
    const f = await fixture(); await f.globalSave();
    await f.activate("one"); await f.activate("two");
    for (const owner of ["one", "two"]) {
      expect(await f.service.settings(owner)).toMatchObject({ assistant: config(), deviceAuthority: { assistant: false } });
      await expect(f.service.preview(owner, { channel: "assistant", prompt: "fake task" })).rejects.toThrow(/not enabled/);
    }
    f.grants.add("one:assistant"); await f.service.saveCredential({ provider: "openai", credential: "synthetic-key" });
    const session = await f.service.openAgentSession("one");
    expect(session).toMatchObject({ provider: "openai", model: "shared-model", kind: "api", localResidentBytes: 0 });
    await expect(f.service.openAgentSession("two")).rejects.toThrow(/Enable this saved model connection/);
    session.close(); f.service.close();
  });
  it("redacts selected parent content before clipping and honors disabled sharing categories", async () => {
    const f = await fixture();
    await f.globalSave({ ...config(), context: { includeTask: true, includeActivity: false, maxCharacters: 5 } });
    await f.activate("one"); f.grants.add("one:assistant");
    await f.service.saveCredential({ provider: "openai", credential: "synthetic-key" });
    const s = await f.service.openAgentSession("one");
    try {
      const lines = [{ kind: "task" as const, text: "ABsynthetic-keyXY" }, { kind: "activity" as const, text: "private reply" }];
      expect((await s.parentExcerpt!(lines, "rolling")).text).toBe("ED]XY");
      expect((await s.parentExcerpt!(lines, "truncate-middle")).text).toBe("AB…XY");
      expect((await s.parentExcerpt!([lines[1]!], "rolling")).text).toBe("");
    } finally { await s.close(); f.service.close(); }
  });
  it("retains separate channel choices and fences previews/agents after an app-wide edit", async () => {
    const f = await fixture(); await f.globalSave(); await f.globalSave(config("review-model"), "reviewer");
    await f.activate("one"); f.grants.add("one:assistant");
    await f.service.saveCredential({ provider: "openai", credential: "synthetic-key" });
    const preview = await f.service.preview("one", { channel: "assistant", prompt: "fake task" });
    const session = await f.service.openAgentSession("one");
    await f.globalSave(config("changed-model"));
    expect(await f.service.settings("one")).toMatchObject({ assistant: { model: "changed-model" }, reviewer: { model: "review-model", enabled: false } });
    await expect(session.assertCurrent()).rejects.toThrow(/connection changed|closed|changed/i);
    await expect(f.service.start("one", { channel: "assistant", prompt: "fake task", requestId: "stale",
      expectedSettingsRevision: preview.settingsRevision, previewSha256: preview.sha256 })).rejects.toThrow(/changed/i);
    expect(f.client.stream).not.toHaveBeenCalled(); f.service.close();
  });
  it("keeps legacy choices as explicit restore candidates without choosing a migration winner", async () => {
    const f = await fixture();
    for (const owner of ["one", "two"]) {
      const before = await f.service.settings(owner);
      await f.service.configure(owner, { channel: "assistant", expectedRevision: before.revision, configuration: config(`${owner}-old-model`) });
    }
    const before = await validateExternalAdviceWorkspace(join(f.root, "one"), "one");
    const legacy = await f.service.globalSettings();
    expect(legacy.assistant).toMatchObject({ enabled: false, model: "" });
    expect(legacy.legacyConnections).toEqual(expect.arrayContaining([
      expect.objectContaining({ brainId: "one", channel: "assistant", configuration: config("one-old-model") }),
      expect.objectContaining({ brainId: "two", channel: "assistant", configuration: config("two-old-model") })
    ]));
    await f.globalSave(config("chosen-app-model"));
    expect(await f.service.settings("one")).toMatchObject({ assistant: { model: "chosen-app-model" } });
    expect(await f.service.settings("two")).toMatchObject({ assistant: { model: "chosen-app-model" } });
    const after = await validateExternalAdviceWorkspace(join(f.root, "one"), "one");
    expect(after.settings).toEqual(before.settings); expect(after.settingsRevision).toBe(before.settingsRevision);
    f.service.close();
  });
  it("discovers app-wide model metadata without creating a brain or reading any task", async () => {
    const f = await fixture(); await f.service.saveCredential({ provider: "openai", credential: "synthetic-key" });
    const settings = await f.globalSave({ ...config(), enabled: false, model: "" });
    const key = (await f.service.credentialStatus()).find(row => row.provider === "openai")!;
    const recorder = vi.fn(async () => undefined); f.service.setModelCatalogRecorder(recorder);
    const listed = await f.service.discoverGlobalModels({ channel: "assistant", requestId: "app-list",
      expectedSettingsRevision: settings.revision, expectedCredentialRevision: key.revision });
    expect(listed).toMatchObject({ brainId: APP_MODEL_CONNECTIONS_ID, channel: "assistant", models: [{ id: "listed-model" }] });
    expect(recorder).toHaveBeenCalledTimes(1); expect(f.brainRoot).not.toHaveBeenCalled();
    expect(f.authority).not.toHaveBeenCalled(); expect(f.selectContext).not.toHaveBeenCalled();
    expect(f.client.stream).not.toHaveBeenCalled(); f.service.close();
  });
  it("uses the app-wide assistant as a text-only connection without brain state or credential text", async () => {
    const f = await fixture();
    const credential = "synthetic-app-helper-key";
    await f.service.saveCredential({ provider: "openai", credential });
    await f.globalSave({ ...config(), maxOutputTokens: 65_536, context: { includeTask: true, includeActivity: true, maxCharacters: 12_000 } });
    f.client.stream.mockImplementationOnce(async (request, delta) => {
      await delta(credential); return { text: credential, finishReason: "stop" };
    });
    await expect(f.service.completeAppAssistant(`Catalog search: ${credential}`, new AbortController().signal)).resolves.toBe("[REDACTED]");
    expect(f.client.stream.mock.calls[0]?.[0]).toEqual({ scope: "app-assistant", provider: "openai", model: "shared-model",
      maxOutputTokens: 1_024, text: "Catalog search: [REDACTED]", credential });
    expect(f.brainRoot).not.toHaveBeenCalled(); expect(f.authority).not.toHaveBeenCalled();
    expect(f.selectContext).not.toHaveBeenCalled(); expect(f.agentTurn).not.toHaveBeenCalled();
    expect(await readFile(join(f.root, "device/external-model-connections.json"), "utf8")).not.toContain("Catalog search");
    f.service.close();
  });
  it("requires a configured assistant before it sends app text, regardless of reviewer availability", async () => {
    const f = await fixture();
    await f.globalSave(config("reviewer-model"), "reviewer");
    await expect(f.service.completeAppAssistant("Catalog search", new AbortController().signal)).rejects.toThrow(/enable.*helper/i);
    expect(f.client.stream).not.toHaveBeenCalled(); f.service.close();
  });
  it("does not dispatch to a local server without a positive RAM reservation", async () => {
    const f = await fixture();
    await f.globalSave({ ...config(), provider: "ollama", model: "local-model" });
    await expect(f.service.completeAppAssistant("Catalog search", new AbortController().signal)).rejects.toThrow(/memory reservation/i);
    expect(f.client.stream).not.toHaveBeenCalled(); f.service.close();
  });
  it("cancels and rejects late app helper output when the configured link changes", async () => {
    const f = await fixture();
    await f.service.saveCredential({ provider: "openai", credential: "synthetic-key" }); await f.globalSave();
    let release!: () => void;
    let activeSignal: AbortSignal | undefined;
    f.client.stream.mockImplementationOnce(async (_request, _delta, signal?: AbortSignal) => {
      activeSignal = signal; await new Promise<void>(resolve => { release = resolve; });
      return { text: "stale output", finishReason: "stop" };
    });
    const pending = f.service.completeAppAssistant("Catalog search", new AbortController().signal);
    const rejected = expect(pending).rejects.toThrow(/connection changed/i);
    await vi.waitFor(() => expect(activeSignal).toBeDefined());
    await f.globalSave(config("edited-model"));
    expect(activeSignal?.aborted).toBe(true); release();
    await rejected; f.service.close();
  });
  it("refuses to send a second turn to settings other than the user's selected app helper revision", async () => {
    const f = await fixture();
    await f.service.saveCredential({ provider: "openai", credential: "synthetic-key" });
    const selected = await f.globalSave();
    const signal = new AbortController().signal;
    await expect(f.service.completeAppAssistant("Search terms", signal, selected.revision)).resolves.toBe("fake reply");
    await f.globalSave(config("edited-model"));
    await expect(f.service.completeAppAssistant("Rank candidates", signal, selected.revision)).rejects.toThrow(/connection changed/i);
    expect(f.client.stream).toHaveBeenCalledTimes(1); f.service.close();
  });
  it("rejects stale concurrent global saves and does not mutate links from brain activation", async () => {
    const f = await fixture(), current = await f.service.globalSettings();
    const saves = await Promise.allSettled(["first", "second"].map(model => f.service.configureGlobal({
      channel: "assistant", expectedRevision: current.revision, configuration: config(model) })));
    expect(saves.filter(result => result.status === "fulfilled")).toHaveLength(1);
    const brain = await f.service.settings("one");
    await expect(f.service.configureBrainActivation("one", { channel: "assistant", expectedRevision: brain.revision,
      configuration: config("brain-specific-replacement") })).rejects.toThrow(/app-wide/);
    expect((await f.service.globalSettings()).assistant.model).toBe("first"); f.service.close();
  });
  it("keeps ordinary helper and reviewer receipts with their brain, not app configuration", async () => {
    const f = await fixture(); await f.globalSave(); await f.globalSave(config("review-model"), "reviewer");
    await f.activate("one"); await f.activate("one", "reviewer");
    f.grants.add("one:assistant"); f.grants.add("one:reviewer");
    await f.service.saveCredential({ provider: "openai", credential: "synthetic-key" });
    const preview = await f.service.preview("one", { channel: "assistant", prompt: "fake task" });
    await f.service.start("one", { channel: "assistant", prompt: "fake task", requestId: "new-scope-receipt",
      expectedSettingsRevision: preview.settingsRevision, previewSha256: preview.sha256 });
    await vi.waitFor(async () => expect((await f.service.history("one")).entries[0]?.state).toBe("complete"));
    expect(await f.service.completeReview("one", "fake proposal", new AbortController().signal)).toMatchObject({
      request: { brainId: "one", provider: "openai", model: "review-model", state: "complete" }, text: "fake reply" });
    expect((await f.service.history("one")).total).toBe(2); expect((await f.service.history("two")).total).toBe(0);
    expect(await validateExternalAdviceWorkspace(join(f.root, "one"), "one")).toMatchObject({ requests: 2 });
    expect(await readFile(join(f.root, "device/external-model-connections.json"), "utf8")).not.toContain("fake task");
    f.service.close();
  });
  it("cancels app metadata discovery on a shared connection edit, even when fetch ignores abort", async () => {
    let release!: (value: Response) => void;
    const fetcher = vi.fn<typeof fetch>(async () => new Promise<Response>(resolve => { release = resolve; }));
    const f = await fixture(fetcher); await f.service.saveCredential({ provider: "openai", credential: "synthetic-key" });
    const saved = await f.globalSave();
    const key = (await f.service.credentialStatus()).find(row => row.provider === "openai")!;
    const pending = f.service.discoverGlobalModels({ channel: "assistant", requestId: "pending-app-list",
      expectedSettingsRevision: saved.revision, expectedCredentialRevision: key.revision });
    await vi.waitFor(() => expect(fetcher).toHaveBeenCalledTimes(1));
    await f.globalSave(config("other-model")); release(new Response(JSON.stringify({ data: [{ id: "stale-model" }] }),
      { headers: { "content-type": "application/json" } }));
    await expect(pending).rejects.toThrow(/cancelled|retired/i);
    expect(f.brainRoot).not.toHaveBeenCalled(); f.service.close();
  });
  it("does not accept the app configuration identity as a runnable brain", async () => {
    const f = await fixture(); await f.globalSave();
    await expect(f.service.preview(APP_MODEL_CONNECTIONS_ID, { channel: "assistant", prompt: "no owner" })).rejects.toThrow(/cannot execute/);
    await expect(f.service.openAgentSession(APP_MODEL_CONNECTIONS_ID)).rejects.toThrow(/brain owner/);
    await expect(f.service.history(APP_MODEL_CONNECTIONS_ID)).rejects.toThrow(/not a brain/);
    expect(f.brainRoot).not.toHaveBeenCalled(); expect(f.client.stream).not.toHaveBeenCalled(); f.service.close();
  });
  it("rejects symlinked app configuration instead of reading another location", async () => {
    const f = await fixture(); await mkdir(join(f.root, "device"));
    await writeFile(join(f.root, "foreign.json"), "{}");
    await symlink(join(f.root, "foreign.json"), join(f.root, "device/external-model-connections.json"));
    await expect(f.service.globalSettings()).rejects.toThrow(/private regular/); f.service.close();
  });
});
