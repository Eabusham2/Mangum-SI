import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AppSettingsStore } from "../src/main/appSettingsStore";
import { registerCommonSettingsOperations, type CommonSettingsServices } from "../src/main/commonSettingsOperations";
import { StudioSettingsService } from "../src/main/studioSettingsService";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const empty = { type: "object", additionalProperties: false };
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-app-settings-join-")); roots.push(root);
  const ui = new AppSettingsStore(join(root, "interface.json"), { platform: "linux" });
  await ui.initializeLegacy({ appearance: { schemaVersion: 1, mode: "dark", palette: "violet", layout: "classic" },
    workspace: { schemaVersion: 1, arrangement: "focus", notificationsEnabled: false, profiles: [] } });
  const permissions = [{ toolId: "studio.configure", label: "Omni interface settings", level: "ask", revision: 3, updatedAt: "2026-11-15T00:00:00Z" }];
  const policySet = vi.fn(async () => permissions), voiceUpdate = vi.fn(async value => value), factsSave = vi.fn(async value => value), memoryUpdate = vi.fn(async value => value);
  const voice = { revision: 4, preferences: { schemaVersion: 1, input: "auto", output: "auto", deliveryMode: "live", pace: "normal" } };
  const helper = { revision: 1, assistant: {}, reviewer: {} }, configureAdvice = vi.fn(async () => helper);
  const service = { interface: ui, repository: { toolPermissionSnapshot: async () => ({ revision: 3, records: permissions }) },
    service: { listToolPermissions: async () => permissions, setToolPermission: policySet,
      describeTools: async () => ({ brainId: "owner", tools: [{ id: "studio.configure", source: "builtin", label: "Settings", actions: [] }] }) },
    tools: { preferences: () => ({ approvalTimeoutSeconds: 30 }), setPreferences: vi.fn(async value => value) },
    questions: { preferences: async () => ({ timeoutEnabled: false, timeoutSeconds: 1200 }), setPreferences: vi.fn(async value => value) },
    voice: { preferences: async () => voice, update: voiceUpdate }, profile: { get: async () => ({ revision: 1, fields: { notes: "Saved notes" } }), save: factsSave, clear: vi.fn() },
    processMemory: { preferences: async () => ({ revision: 2, enabled: false }), update: memoryUpdate },
    advice: { settings: async () => helper, configure: configureAdvice },
    plugins: { list: async () => [{ pluginId: "theme", enabled: true, activeContentSha256: "a".repeat(64) }],
      package: async () => ({ manifest: { themes: [{ id: "custom" }] } }) }
  } as unknown as CommonSettingsServices;
  const registry = new StudioSettingsService(); registerCommonSettingsOperations(registry, service);
  const guard = vi.fn(async () => undefined), signal = new AbortController().signal;
  const inspect = (operation: string) => registry.execute("owner", "inspect", { operation }, "read", signal, guard);
  const review = (operation: string, args: Record<string, unknown>) => registry.prepare("owner", "change", { operation, arguments: args }, signal, guard);
  const apply = (operation: string, args: Record<string, unknown>) => registry.execute("owner", "change", { operation, arguments: args }, `write-${operation}`, signal, guard);
  return { ui, registry, service, inspect, review, apply, signal, guard, policySet, voiceUpdate, factsSave, memoryUpdate, configureAdvice };
}
describe("real app preference services behind registered setting operations", () => {
  it("does not replace unknown legacy appearance choices with defaults before interface migration", async () => {
    const f = await fixture();
    f.service.interface = new AppSettingsStore(`${f.ui.path}.not-initialized`, { platform: "linux" });
    await expect(f.review("interface.update", { expectedRevision: 0, patch: { workspace: { notificationsEnabled: true } } })).rejects.toThrow("migrate");
    expect(await f.service.interface.get()).toMatchObject({ initialized: false, revision: 0 });
  });
  it("joins actual revisioned interface saves without resetting other UI choices or drafts", async () => {
    const f = await fixture();
    expect(await f.review("interface.update", { expectedRevision: 1, patch: { appearance: { palette: "graphite" } } }))
      .toMatchObject({ requiresHumanReview: false, current: { appearance: { palette: "violet" } } });
    await f.apply("interface.update", { expectedRevision: 1, patch: { appearance: { palette: "graphite" } } });
    expect(await f.ui.get()).toMatchObject({ revision: 2, appearance: { mode: "dark", palette: "graphite", layout: "classic" }, workspace: { arrangement: "focus" } });
    await expect(f.review("interface.update", { expectedRevision: 1, patch: { appearance: { mode: "light" } } })).rejects.toThrow("changed");
  });
  it("accepts only a currently installed enabled immutable plugin theme", async () => {
    const f = await fixture(), selection = { schemaVersion: 1, pluginId: "theme", contentSha256: "a".repeat(64), themeId: "custom" };
    expect(await f.review("interface.update", { expectedRevision: 1, patch: { pluginTheme: selection } })).toBeDefined();
    await expect(f.review("interface.update", { expectedRevision: 1, patch: { pluginTheme: { ...selection, themeId: "missing" } } })).rejects.toThrow("actual theme");
    expect(await f.review("interface.update", { expectedRevision: 1, patch: { pluginTheme: null } })).toBeDefined();
  });
  it("exposes and validates the dictation shortcut through the existing interface update operation", async () => {
    const f = await fixture(), shortcut = { code: "Space", ctrl: true, alt: false, shift: false, meta: false };
    expect(await f.review("interface.update", { expectedRevision: 1, patch: { dictation: { shortcut } } })).toBeDefined();
    await f.apply("interface.update", { expectedRevision: 1, patch: { dictation: { shortcut } } });
    expect(await f.ui.get()).toMatchObject({ dictation: { shortcut }, appearance: { mode: "dark", layout: "classic" } });
    await expect(f.review("interface.update", { expectedRevision: 2, patch: { dictation: { shortcut: { ...shortcut, code: "Enter" } } } })).rejects.toThrow();
    await expect(f.review("interface.update", { expectedRevision: 2, patch: { dictation: { shortcut: { ...shortcut, code: "KeyQ" } } } })).rejects.toThrow();
  });
  it("forces human review for permission, DMA, profile and approval-policy changes", async () => {
    const f = await fixture();
    for (const [operation, args] of [
      ["tool-policy.set", { toolId: "studio.configure", level: "full", expectedRevision: 3 }],
      ["process-memory.update", { enabled: true, expectedRevision: 2 }],
      ["profile.save", { expectedRevision: 1, fields: { notes: "New notes" } }],
      ["tool-preferences.update", { expectedApprovalTimeoutSeconds: 30, approvalTimeoutSeconds: 120 }]
    ] as const) expect(await f.review(operation, args)).toMatchObject({ requiresHumanReview: true });
    expect(f.policySet).not.toHaveBeenCalled(); expect(f.memoryUpdate).not.toHaveBeenCalled(); expect(f.factsSave).not.toHaveBeenCalled();
  });
  it("does not pre-grant a future tool, mutate another owner or accept credential fields", async () => {
    const f = await fixture();
    await expect(f.review("tool-policy.set", { toolId: "future.unregistered", level: "full", expectedRevision: 3 })).rejects.toThrow("registered");
    await expect(f.apply("voice.update", { brainId: "someone-else", expectedRevision: 4, preferences: {} })).rejects.toThrow("declared fields");
    await expect(f.review("advice.update", { expectedRevision: 1, channel: "assistant", configuration: { apiKey: "not-a-tool-operand" } })).rejects.toThrow("declared fields");
    expect(f.voiceUpdate).not.toHaveBeenCalled(); expect(f.configureAdvice).not.toHaveBeenCalled();
  });
  it("binds ordinary voice edits to the actual host owner and current revision", async () => {
    const f = await fixture(), preferences = { schemaVersion: 1, input: "auto", output: "platform", deliveryMode: "live", pace: "slow" };
    await f.review("voice.update", { expectedRevision: 4, preferences });
    await f.apply("voice.update", { expectedRevision: 4, preferences });
    expect(f.voiceUpdate).toHaveBeenCalledExactlyOnceWith({ brainId: "owner", expectedRevision: 4, preferences });
  });
  it("validates helper configuration before any channel can be suspended or revoked", async () => {
    const f = await fixture();
    await expect(f.review("advice.update", { expectedRevision: 1, channel: "reviewer", configuration: {
      enabled: true, provider: "openai", model: "model", endpoint: "https://arbitrary.invalid", maxOutputTokens: 100,
      context: { includeTask: true, includeActivity: false, maxCharacters: 1000 }
    } })).rejects.toThrow("fixed");
    expect(f.configureAdvice).not.toHaveBeenCalled();
  });
  it("discovers schemas on demand without materializing every schema or starting an action", async () => {
    const f = await fixture();
    const page = await f.registry.execute("owner", "catalog", { prefix: "voice." }, "catalog", f.signal, f.guard) as { operations: object[] };
    expect(page.operations).toHaveLength(2); expect(page.operations.every(value => !("inputSchema" in value))).toBe(true);
    const expanded = await f.registry.execute("owner", "catalog", { prefix: "voice.", includeSchemas: true }, "catalog-full", f.signal, f.guard) as { operations: object[] };
    expect(expanded.operations.every(value => "inputSchema" in value)).toBe(true);
    expect(f.voiceUpdate).not.toHaveBeenCalled();
    expect(() => f.registry.register({ id: "voice.get", label: "duplicate", mutates: false, inputSchema: empty, execute: async () => ({}) })).toThrow("duplicate");
  });
});
