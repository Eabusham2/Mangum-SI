import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ExternalAdviceService, type ExternalAdviceDeviceAuthority } from "../src/main/externalAdviceService";
import type { ExternalAdviceClientRequest, ExternalAdviceDeltaHandler } from "../src/main/externalAdviceClient";
import type { ExternalAdviceProvider } from "../src/shared/externalAdvice";

const roots: string[] = [], services: ExternalAdviceService[] = [];
afterEach(async () => {
  for (const service of services.splice(0)) service.close();
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
});

async function fixture(selected: ExternalAdviceProvider = "ollama") {
  const root = await mkdtemp(join(tmpdir(), "omni-weight-advice-")); roots.push(root);
  const brainRoot = join(root, "brain"); await mkdir(brainRoot);
  const secrets = new Map<string, string>();
  const grant: ExternalAdviceDeviceAuthority = { brainId: "brain-one", channel: "assistant", enabled: true,
    revision: 1, ownerEpoch: "current-device-owner" };
  const requireCurrent = vi.fn(async () => undefined);
  const calls: ExternalAdviceClientRequest[] = [];
  const answer = '{"action":"finish","summary":"No justified edit."}';
  const client = { stream: vi.fn(async (request: ExternalAdviceClientRequest, onDelta: ExternalAdviceDeltaHandler, signal: AbortSignal) => {
    calls.push(request); signal.throwIfAborted(); await onDelta(answer); return { text: answer, finishReason: "stop" };
  }) };
  const service = new ExternalAdviceService(client, {
    get: async id => secrets.get(id), has: async id => secrets.has(id),
    set: async (id, value) => { secrets.set(id, value); return "encrypted"; },
    remove: async id => secrets.delete(id), persistence: () => "encrypted"
  }, { deviceDirectory: join(root, "device"), brainRoot: () => brainRoot,
    authority: async (_owner, channel) => ({ ...grant, channel }),
    selectContext: async ({ brainId, channel, selection }) => ({ format: "omni-external-advice-selected-context", version: 1,
      brainId, channel, selection, items: [], includedCharacters: 0, omittedItems: 0, truncated: false }),
    admitWrite: async () => undefined });
  services.push(service);
  if (selected !== "ollama" && selected !== "openai-compatible-local") {
    await service.saveCredential({ provider: selected, credential: "synthetic-provider-credential" });
  }
  const settings = await service.settings("brain-one");
  const config = { enabled: true, provider: selected, model: "chosen-model",
    ...(["ollama", "openai-compatible-local"].includes(selected) ? { endpoint: "http://127.0.0.1:11434/v1" } : {}),
    maxOutputTokens: 1024, context: { includeTask: false, includeActivity: false, maxCharacters: 4096 } };
  await service.configure("brain-one", { expectedRevision: settings.revision, channel: "assistant", configuration: config });
  return { service, client, calls, answer, config, grant, requireCurrent };
}

describe("existing provider transport for explicit weight programming", () => {
  it.each(["ollama", "openrouter", "openai-compatible-local"] as const)("uses the exact configured %s model and records a clearly tagged proposal, not host authority", async provider => {
    const f = await fixture(provider);
    const session = await f.service.openWeightProgrammingSession("brain-one", "assistant", "weights-one", new AbortController().signal, f.requireCurrent);
    const receipt = await session.complete("Inspect observed native contact data."); session.close();
    expect(f.calls).toHaveLength(1);
    expect(f.calls[0]).toMatchObject({ brainId: "brain-one", provider, model: "chosen-model", maxOutputTokens: 1024 });
    if (provider === "openrouter") expect(f.calls[0]!.credential).toBe("synthetic-provider-credential");
    else expect(f.calls[0]!.endpoint).toBe("http://127.0.0.1:11434/v1");
    expect(receipt).toMatchObject({ text: f.answer, advisoryOnly: true, hostActionAuthority: false });
    expect(receipt.request.prompt).toContain("Omni weight-programming session weights-one; step 1");
    expect(receipt.request.id).toMatch(/^weight-[a-f0-9]{64}$/);
    expect((await f.service.history("brain-one")).entries[0]).toMatchObject({ id: receipt.request.id,
      state: "complete", advisoryOnly: true, hostActionAuthority: false, automaticLearning: false });
    expect(JSON.stringify(receipt)).not.toContain("synthetic-provider-credential");
  });

  it("never treats default-on weight permission as provider consent", async () => {
    const f = await fixture(); f.grant.enabled = false;
    await expect(f.service.openWeightProgrammingSession("brain-one", "assistant", "no-consent", new AbortController().signal, f.requireCurrent))
      .rejects.toThrow(/not enabled/);
    expect(f.client.stream).not.toHaveBeenCalled();
  });

  it("rechecks the current host permission while receiving provider output", async () => {
    const f = await fixture(); let revoked = false;
    f.requireCurrent.mockImplementation(async () => { if (revoked) throw new Error("Weight editing is now off"); });
    f.client.stream.mockImplementation(async (_request, onDelta) => {
      revoked = true; await onDelta(f.answer); return { text: f.answer, finishReason: "stop" };
    });
    const session = await f.service.openWeightProgrammingSession("brain-one", "assistant", "permission-change", new AbortController().signal, f.requireCurrent);
    await expect(session.complete("No authority from provider text.")).rejects.toThrow(/now off/);
    session.close();
    expect((await f.service.history("brain-one")).entries[0]).toMatchObject({ state: "failed", hostActionAuthority: false });
  });

  it("binds all steps to the same selected model and closes on settings changes", async () => {
    const f = await fixture();
    const session = await f.service.openWeightProgrammingSession("brain-one", "assistant", "settings-change", new AbortController().signal, f.requireCurrent);
    await session.complete("Step one.");
    const settings = await f.service.settings("brain-one");
    await f.service.configure("brain-one", { expectedRevision: settings.revision, channel: "assistant",
      configuration: { ...f.config, model: "different-model" } });
    await expect(session.complete("Step two.")).rejects.toThrow(/changed|closed|ended/);
    expect(f.client.stream).toHaveBeenCalledOnce();
  });

  it("does not resurrect a helper between steps after a brain suspension", async () => {
    const f = await fixture();
    const session = await f.service.openWeightProgrammingSession("brain-one", "assistant", "suspend-between", new AbortController().signal, f.requireCurrent);
    await session.complete("Step one."); await f.service.suspend("brain-one");
    await expect(session.complete("Step two.")).rejects.toThrow(/suspended/);
    expect(f.client.stream).toHaveBeenCalledOnce();
  });

  it("cancels an active provider request when the weight-tool signal ends", async () => {
    const f = await fixture(), control = new AbortController();
    let began!: () => void; const started = new Promise<void>(resolve => { began = resolve; });
    f.client.stream.mockImplementation(async (_request, _onDelta, signal) => {
      began();
      return await new Promise((_resolve, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
    });
    const session = await f.service.openWeightProgrammingSession("brain-one", "assistant", "cancel-active", control.signal, f.requireCurrent);
    const pending = session.complete("Wait for Stop."); await started; control.abort(new Error("Weight-tool stopped"));
    await expect(pending).rejects.toThrow(/Weight-tool stopped/);
    expect((await f.service.history("brain-one")).entries[0]).toMatchObject({ state: "cancelled" });
  });

  it("invalidates an idle helper when its API credential changes", async () => {
    const f = await fixture("openrouter");
    const session = await f.service.openWeightProgrammingSession("brain-one", "assistant", "key-change", new AbortController().signal, f.requireCurrent);
    await f.service.saveCredential({ provider: "openrouter", credential: "synthetic-replacement-key" });
    await expect(session.complete("Do not switch credentials silently.")).rejects.toThrow(/credential changed/);
    expect(f.client.stream).not.toHaveBeenCalled();
  });

  it("refuses concurrent calls in one helper session", async () => {
    const f = await fixture(), control = new AbortController();
    let began!: () => void; const started = new Promise<void>(resolve => { began = resolve; });
    f.client.stream.mockImplementation(async (_request, _onDelta, signal) => {
      began(); return await new Promise((_resolve, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
    });
    const session = await f.service.openWeightProgrammingSession("brain-one", "assistant", "no-concurrent", control.signal, f.requireCurrent);
    const pending = session.complete("First."); await started;
    await expect(session.complete("Second.")).rejects.toThrow(/sequential/);
    control.abort(new Error("Done")); await expect(pending).rejects.toThrow(/Done/);
    expect(f.client.stream).toHaveBeenCalledOnce();
  });
});
