import { mkdtemp, readdir, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AppSettingsStore } from "../src/main/appSettingsStore";
import { checkedAppSettingsPatch, type AppSettingsSeed } from "../src/shared/appSettings";
import { DEFAULT_APPEARANCE } from "../src/renderer/src/appearance";
import { DEFAULT_APPEARANCE_WORKSPACE } from "../src/renderer/src/appearanceWorkspace";

const seed = (): AppSettingsSeed => ({ appearance: { ...DEFAULT_APPEARANCE }, workspace: { ...DEFAULT_APPEARANCE_WORKSPACE, profiles: [] } });
const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() { const root = await mkdtemp(join(tmpdir(), "omni-interface-settings-")); roots.push(root); return { root, path: join(root, "interface.json") }; }
describe("installation interface settings (no model or user data)", () => {
  it("persists the app-wide composer action while rejecting unknown action names", async () => {
    const f = await fixture(), store = new AppSettingsStore(f.path);
    const current = await store.initializeLegacy(seed());
    await store.update({ expectedRevision: current.revision, requestId: "composer-queue", patch: { workspace: { busyComposerAction: "queue" } } });
    expect((await new AppSettingsStore(f.path).get()).workspace.busyComposerAction).toBe("queue");
    expect(() => checkedAppSettingsPatch({ workspace: { busyComposerAction: "stop" } })).toThrow(/busy composer action/);
  });
  it("preserves platform defaults and imports legacy choices once without resetting later Main state", async () => {
    const f = await fixture(), store = new AppSettingsStore(f.path, { platform: "darwin" });
    expect(await store.get()).toMatchObject({ initialized: false, revision: 0, appearance: { palette: "aqua", layout: "glass" } });
    const legacy = seed(); legacy.appearance.palette = "graphite"; legacy.workspace.arrangement = "stacked";
    const first = await store.initializeLegacy(legacy);
    expect(first).toMatchObject({ initialized: true, revision: 1, appearance: { palette: "graphite" }, workspace: { arrangement: "stacked" } });
    const next = await store.update({ expectedRevision: 1, requestId: "model-update", patch: { appearance: { mode: "dark" } } });
    expect(await store.initializeLegacy(seed())).toEqual(next);
    expect(await new AppSettingsStore(f.path).get()).toEqual(next);
  });

  it("defaults Acceleration on and persists explicit off without modifying other preferences", async () => {
    const f = await fixture(), store = new AppSettingsStore(f.path);
    expect(await store.accelerationEnabled()).toBe(true);
    const before = await store.initializeLegacy({ ...seed(), accelerationEnabled: false });
    expect(await store.accelerationEnabled()).toBe(true);
    const off = await store.update({ expectedRevision: before.revision, requestId: "acceleration-off", patch: { accelerationEnabled: false } });
    expect(off).toEqual({ ...before, revision: before.revision + 1, accelerationEnabled: false });
    const reopened = new AppSettingsStore(f.path);
    expect(await reopened.accelerationEnabled()).toBe(false);
    expect(await reopened.initializeLegacy({ ...seed(), accelerationEnabled: true })).toEqual(off);
    const appearance = await reopened.update({ expectedRevision: off.revision, requestId: "non-acceleration", patch: { appearance: { mode: "dark" } } });
    expect(await reopened.accelerationEnabled()).toBe(false);
    await reopened.update({ expectedRevision: appearance.revision, requestId: "acceleration-on", patch: { accelerationEnabled: true } });
    expect(await reopened.accelerationEnabled()).toBe(true);
    expect(() => checkedAppSettingsPatch({ accelerationEnabled: "off" })).toThrow(/explicitly/);
  });

  it("dispatch reads the latest committed Acceleration choice without repeated file admission", async () => {
    const f = await fixture(), admit = vi.fn(async (_bytes: number, _purpose: string) => undefined);
    await new AppSettingsStore(f.path).initializeLegacy(seed());
    const store = new AppSettingsStore(f.path, { admit });
    expect(await store.accelerationEnabled()).toBe(true);
    expect(await store.accelerationEnabled()).toBe(true);
    expect(admit).toHaveBeenCalledTimes(1);
    admit.mockImplementationOnce(async () => undefined).mockImplementationOnce(async () => { throw new Error("low headroom"); });
    await expect(store.update({ expectedRevision: 1, requestId: "unsaved-off", patch: { accelerationEnabled: false } })).rejects.toThrow(/headroom/);
    expect(await store.accelerationEnabled()).toBe(true);
    const saving = store.update({ expectedRevision: 1, requestId: "saved-off", patch: { accelerationEnabled: false } });
    const reading = store.accelerationEnabled();
    await expect(saving).resolves.toMatchObject({ accelerationEnabled: false });
    await expect(reading).resolves.toBe(false);
    expect(admit).toHaveBeenCalledTimes(6);
  });

  it("serializes CAS writes from different windows and preserves exact one-write retry identity", async () => {
    const f = await fixture(), store = new AppSettingsStore(f.path), changed = vi.fn(); store.onChanged(changed);
    const initial = seed(); initial.workspace.arrangement = "split";
    await store.initializeLegacy(initial);
    const request = { expectedRevision: 1, requestId: "same-request", patch: { appearance: { palette: "aqua" as const } } };
    const results = await Promise.allSettled([store.update(request), store.update({ expectedRevision: 1, requestId: "other-window", patch: { workspace: { arrangement: "focus" } } })]);
    expect(results[0]?.status).toBe("fulfilled"); expect(results[1]?.status).toBe("rejected");
    const snapshot = await store.get(); expect(snapshot).toMatchObject({ revision: 2, appearance: { palette: "aqua" }, workspace: { arrangement: "split" } });
    expect(await store.update(request)).toEqual(snapshot);
    await expect(store.update({ ...request, patch: { appearance: { palette: "graphite" } } })).rejects.toThrow(/reused/);
    expect(changed).toHaveBeenCalledTimes(2);
  });

  it("checks authority again immediately before atomic install and retains the prior settings on failure", async () => {
    const f = await fixture(), store = new AppSettingsStore(f.path); await store.initializeLegacy(seed());
    let checks = 0;
    await expect(store.update({ expectedRevision: 1, requestId: "revoked", patch: { appearance: { mode: "dark" } } }, () => {
      if (++checks === 3) throw new Error("Current permission was revoked");
    })).rejects.toThrow(/revoked/);
    expect(checks).toBe(3); expect((await store.get()).revision).toBe(1);
    expect((await readdir(f.root)).filter(name => name.endsWith(".tmp"))).toEqual([]);
    expect((await store.update({ expectedRevision: 1, requestId: "fresh", patch: { appearance: { mode: "dark" } } })).revision).toBe(2);
  });

  it("rejects invalid fields, stale revisions and resource-denied writes without replacing settings", async () => {
    const f = await fixture(), options = { admit: vi.fn(async (_bytes: number, _purpose: string) => undefined) }, store = new AppSettingsStore(f.path, options);
    await store.initializeLegacy(seed());
    for (const patch of [{ appearance: { palette: "invented" } }, { workspace: { notificationsEnabled: "yes" } }, { credentials: "not-interface-data" }, { appearance: { script: "not executable" } }])
      expect(() => checkedAppSettingsPatch(patch)).toThrow();
    options.admit.mockImplementation(async (_bytes, purpose) => { if (purpose.startsWith("write")) throw new Error("No resource headroom"); });
    await expect(store.update({ expectedRevision: 1, requestId: "limited", patch: { workspace: { notificationsEnabled: true } } })).rejects.toThrow(/headroom/);
    expect((await store.get()).workspace.notificationsEnabled).toBe(false);
    await expect(store.update({ expectedRevision: 0, requestId: "stale", patch: {} })).rejects.toThrow(/changed/);
  });

  it("migrates only a missing immutable theme choice and never revives one after an explicit clear", async () => {
    const f = await fixture(), store = new AppSettingsStore(f.path); await store.initializeLegacy(seed());
    await store.update({ expectedRevision: 1, requestId: "new-main-mode", patch: { appearance: { mode: "dark" } } });
    const theme = { schemaVersion: 1 as const, pluginId: "personal-theme", contentSha256: "a".repeat(64), themeId: "calm" };
    const migrated = await store.initializeLegacy({ ...seed(), pluginTheme: theme });
    expect(migrated).toMatchObject({ revision: 3, appearance: { mode: "dark" }, pluginTheme: theme });
    const cleared = await store.update({ expectedRevision: 3, requestId: "clear-theme", patch: { pluginTheme: null } });
    expect(cleared.pluginTheme).toBeNull(); expect(await store.initializeLegacy({ ...seed(), pluginTheme: theme })).toEqual(cleared);
    expect(() => checkedAppSettingsPatch({ pluginTheme: { ...theme, contentSha256: "not-a-checksum" } })).toThrow();
    expect(() => checkedAppSettingsPatch({ pluginTheme: { ...theme, css: "not a source pointer" } })).toThrow();
  });

  it("saves, reopens and clears dictation shortcuts while retaining legacy appearance and theme choices", async () => {
    const f = await fixture(), store = new AppSettingsStore(f.path);
    const theme = { schemaVersion: 1 as const, pluginId: "theme", contentSha256: "a".repeat(64), themeId: "calm" };
    const legacy = { ...seed(), pluginTheme: theme }; legacy.appearance.mode = "dark"; legacy.workspace.arrangement = "focus";
    const first = await store.initializeLegacy(legacy);
    expect(first.dictation).toBeUndefined();
    const dictation = { shortcut: { code: "Space", ctrl: true, alt: false, shift: false, meta: false } };
    const saved = await store.update({ expectedRevision: first.revision, requestId: "dictation-shortcut", patch: { dictation } });
    expect(saved).toMatchObject({ dictation, appearance: { mode: "dark" }, workspace: { arrangement: "focus" }, pluginTheme: theme });
    expect(await new AppSettingsStore(f.path).get()).toEqual(saved);
    // A later legacy renderer cannot erase or restore the saved preference.
    expect(await store.initializeLegacy(seed())).toEqual(saved);
    const appearance = await store.update({ expectedRevision: saved.revision, requestId: "appearance-only", patch: { appearance: { palette: "aqua" } } });
    expect(appearance.dictation).toEqual(dictation);
    const cleared = await store.update({ expectedRevision: appearance.revision, requestId: "clear-dictation", patch: { dictation: { shortcut: null } } });
    expect(cleared.dictation).toEqual({ shortcut: null });
    expect(await new AppSettingsStore(f.path).get()).toEqual(cleared);
    expect(() => store.update({ expectedRevision: cleared.revision, requestId: "unsafe-dictation", patch: {
      dictation: { shortcut: { ...dictation.shortcut, code: "Enter" } }
    } })).toThrow();
    expect(await store.get()).toEqual(cleared);
  });
});
