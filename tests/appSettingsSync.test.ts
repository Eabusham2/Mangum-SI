import { describe, expect, it, vi } from "vitest";
import { AppSettingsSync } from "../src/renderer/src/appSettingsSync";
import { applyAppSettingsPatch, type AppSettingsApi, type AppSettingsSeed, type AppSettingsSnapshot } from "../src/shared/appSettings";
import { DEFAULT_APPEARANCE } from "../src/renderer/src/appearance";
import { DEFAULT_APPEARANCE_WORKSPACE } from "../src/renderer/src/appearanceWorkspace";

const seed = (): AppSettingsSeed => ({ appearance: { ...DEFAULT_APPEARANCE }, workspace: { ...DEFAULT_APPEARANCE_WORKSPACE, profiles: [] } });
const flush = async () => { for (let i = 0; i < 12; i++) await Promise.resolve(); };
function fixture() {
  let current: AppSettingsSnapshot = { ...seed(), initialized: true, revision: 1 };
  const listeners = new Set<(snapshot: AppSettingsSnapshot) => void>(), order: string[] = [];
  const publish = (value: AppSettingsSnapshot) => { current = structuredClone(value); for (const listener of listeners) listener(structuredClone(current)); };
  const api = {
    get: vi.fn(async () => structuredClone(current)),
    initializeLegacy: vi.fn(async (_seed: AppSettingsSeed) => { order.push("initialize"); return structuredClone(current); }),
    onChanged: (listener: (snapshot: AppSettingsSnapshot) => void) => { order.push("subscribe"); listeners.add(listener); return () => { listeners.delete(listener); }; },
    update: vi.fn<AppSettingsApi["update"]>(async request => {
      if (request.expectedRevision !== current.revision) throw new Error("CAS conflict");
      const snapshot = { ...applyAppSettingsPatch(current, request.patch), initialized: true, revision: current.revision + 1 }; publish(snapshot); return snapshot;
    })
  };
  return { api, order, publish, current: () => current };
}
describe("revisioned interface synchronization", () => {
  it("subscribes before migration and never writes back an incoming Main snapshot", async () => {
    const f = fixture(), controller = new AppSettingsSync(seed(), f.api), stop = controller.start(); await flush();
    expect(f.order.slice(0, 2)).toEqual(["subscribe", "initialize"]);
    f.publish({ ...f.current(), revision: 2, appearance: { ...f.current().appearance, palette: "graphite" } }); await flush();
    expect(controller.view().appearance.palette).toBe("graphite"); expect(f.api.update).not.toHaveBeenCalled(); stop();
  });

  it("coalesces rapid deliberate field changes without restoring stale values of other fields", async () => {
    const f = fixture(), controller = new AppSettingsSync(seed(), f.api), stop = controller.start(); await flush();
    const from = controller.view();
    controller.change({ workspace: from.workspace, appearance: { ...from.appearance, mode: "dark" } }, from);
    controller.change({ workspace: from.workspace, appearance: { ...from.appearance, layout: "glass" } }, from);
    await flush();
    expect(f.api.update).toHaveBeenCalledTimes(1);
    expect(f.api.update.mock.calls[0]?.[0]).toMatchObject({ expectedRevision: 1, patch: { appearance: { mode: "dark", layout: "glass" } } });
    expect(controller.view().appearance).toMatchObject({ mode: "dark", layout: "glass", palette: "violet" }); stop();
  });

  it("sends the explicit Acceleration choice and does not reset it on appearance changes", async () => {
    const f = fixture(), controller = new AppSettingsSync(seed(), f.api), stop = controller.start();
    expect(controller.canPersist()).toBe(false);
    await flush(); expect(controller.canPersist()).toBe(true);
    const from = controller.view();
    controller.change({ appearance: from.appearance, workspace: from.workspace, accelerationEnabled: false }, from);
    await flush();
    expect(f.api.update.mock.calls[0]?.[0].patch).toEqual({ accelerationEnabled: false });
    expect((await controller.whenSettled())?.accelerationEnabled).toBe(false);
    const appearance = controller.view();
    controller.change({ appearance: { ...appearance.appearance, mode: "dark" }, workspace: appearance.workspace }, appearance);
    await flush();
    expect(f.api.update.mock.calls[1]?.[0].patch).toEqual({ appearance: { mode: "dark" } });
    expect(controller.view().accelerationEnabled).toBe(false);
    f.publish({ ...f.current(), revision: f.current().revision + 1, accelerationEnabled: true }); await flush();
    expect(controller.view().accelerationEnabled).toBe(true);
    expect(f.api.update).toHaveBeenCalledTimes(2); stop();
  });

  it("ignores late older acknowledgements after an external model update and rejects stale rendered handlers", async () => {
    const f = fixture(), errors = vi.fn(), controller = new AppSettingsSync(seed(), f.api, errors), stop = controller.start(); await flush();
    let finish!: (snapshot: AppSettingsSnapshot) => void;
    f.api.update.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    const old = controller.view(); controller.change({ workspace: old.workspace, appearance: { ...old.appearance, mode: "dark" } }, old); await flush();
    const own = { ...f.current(), revision: 2, appearance: { ...f.current().appearance, mode: "dark" as const } };
    f.publish({ ...own, revision: 3, appearance: { ...own.appearance, palette: "graphite" } });
    finish(own); await flush();
    expect(controller.view().appearance).toMatchObject({ mode: "dark", palette: "graphite" });
    controller.change({ workspace: old.workspace, appearance: { ...old.appearance, layout: "glass" } }, old); await flush();
    expect(f.api.update).toHaveBeenCalledTimes(1); expect(errors).toHaveBeenCalled(); stop();
  });

  it("does not automatically retry conflicted writes or overwrite newer Main settings", async () => {
    const f = fixture(), errors = vi.fn(), controller = new AppSettingsSync(seed(), f.api, errors), stop = controller.start(); await flush();
    f.api.update.mockImplementationOnce(async () => { f.publish({ ...f.current(), revision: 2, workspace: { ...f.current().workspace, arrangement: "focus" } }); throw new Error("CAS conflict"); });
    const from = controller.view(); controller.change({ workspace: from.workspace, appearance: { ...from.appearance, mode: "light" } }, from); await flush();
    expect(f.api.update).toHaveBeenCalledTimes(1); expect(controller.view().workspace.arrangement).toBe("focus");
    expect(controller.view().appearance.mode).toBe("system"); expect(errors).toHaveBeenCalled(); stop();
  });

  it("drops pre-hydration intents when an already initialized Main store differs from legacy cache", async () => {
    const f = fixture(); let finish!: (snapshot: AppSettingsSnapshot) => void;
    f.api.initializeLegacy.mockImplementationOnce(() => new Promise(resolve => { finish = resolve; }));
    const controller = new AppSettingsSync(seed(), f.api), stop = controller.start();
    const old = controller.view(); controller.change({ workspace: old.workspace, appearance: { ...old.appearance, mode: "dark" } }, old);
    finish({ ...f.current(), revision: 5, appearance: { ...f.current().appearance, palette: "aqua" } }); await flush();
    expect(f.api.update).not.toHaveBeenCalled(); expect(controller.view().appearance).toMatchObject({ mode: "system", palette: "aqua" }); stop();
  });

  it("keeps a deliberate pre-hydration change when Main confirms that same legacy base", async () => {
    const f = fixture(), controller = new AppSettingsSync(seed(), f.api), stop = controller.start();
    const from = controller.view(); controller.change({ workspace: from.workspace, appearance: { ...from.appearance, mode: "dark" } }, from); await flush();
    expect(controller.view().appearance.mode).toBe("dark"); expect(f.api.update).toHaveBeenCalledTimes(1); stop();
  });

  it("does not dispatch queued writes after closing and retains legacy local-only operation", async () => {
    const f = fixture(), controller = new AppSettingsSync(seed(), f.api), stop = controller.start(); await flush();
    const from = controller.view(); controller.change({ workspace: from.workspace, appearance: { ...from.appearance, mode: "dark" } }, from); stop(); await flush();
    expect(f.api.update).not.toHaveBeenCalled();
    const local = new AppSettingsSync(seed()), close = local.start(), before = local.view();
    local.change({ appearance: before.appearance, workspace: { ...before.workspace, arrangement: "mixed" } }, before);
    expect(local.view().workspace.arrangement).toBe("mixed"); close();
  });

  it("synchronizes immutable theme selection and explicit clear without a Main write-back loop", async () => {
    const f = fixture(), controller = new AppSettingsSync(seed(), f.api), stop = controller.start(); await flush();
    const theme = { schemaVersion: 1 as const, pluginId: "theme", contentSha256: "a".repeat(64), themeId: "calm" };
    f.publish({ ...f.current(), revision: 2, pluginTheme: theme }); await flush();
    expect(controller.view().pluginTheme).toEqual(theme); expect(f.api.update).not.toHaveBeenCalled();
    const from = controller.view(); controller.change({ appearance: from.appearance, workspace: from.workspace, pluginTheme: null }, from);
    const saved = controller.whenSettled(); await flush();
    expect((await saved)?.pluginTheme).toBeNull(); expect(f.api.update).toHaveBeenCalledTimes(1);
    expect(f.api.update.mock.calls[0]?.[0].patch).toEqual({ pluginTheme: null }); stop();
  });

  it("coalesces and synchronizes dictation-only changes without overwriting appearance or themes", async () => {
    const f = fixture(), controller = new AppSettingsSync(seed(), f.api), stop = controller.start(); await flush();
    const theme = { schemaVersion: 1 as const, pluginId: "theme", contentSha256: "a".repeat(64), themeId: "calm" };
    f.publish({ ...f.current(), revision: 2, pluginTheme: theme, appearance: { ...f.current().appearance, mode: "dark" } }); await flush();
    const dictation = { shortcut: { code: "Space", ctrl: true, alt: false, shift: false, meta: false } }, from = controller.view();
    controller.change({ appearance: from.appearance, workspace: from.workspace, dictation }, from); await flush();
    expect(f.api.update).toHaveBeenCalledTimes(1); expect(f.api.update.mock.calls[0]?.[0].patch).toEqual({ dictation });
    expect(controller.view()).toMatchObject({ dictation, pluginTheme: theme, appearance: { mode: "dark" } });
    const now = controller.view(); controller.change({ appearance: { ...now.appearance, palette: "aqua" }, workspace: now.workspace }, now); await flush();
    expect(controller.view().dictation).toEqual(dictation); expect(controller.view().pluginTheme).toEqual(theme);
    f.publish({ ...f.current(), revision: f.current().revision + 1, dictation: { shortcut: null } }); await flush();
    expect(controller.view().dictation).toEqual({ shortcut: null }); expect(f.api.update).toHaveBeenCalledTimes(2); stop();
  });

  it("does not treat a legacy missing shortcut as a conflicting reset of initialized appearance", async () => {
    const f = fixture(), initial = { ...seed(), dictation: { shortcut: null } };
    const controller = new AppSettingsSync(initial, f.api), stop = controller.start();
    const from = controller.view(); controller.change({ appearance: { ...from.appearance, mode: "dark" }, workspace: from.workspace }, from); await flush();
    expect(f.api.update).toHaveBeenCalledTimes(1); expect(controller.view().appearance.mode).toBe("dark"); stop();
  });
});
