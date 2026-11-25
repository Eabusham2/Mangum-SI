/** Fake metadata/API only: no vault, files, brain, watcher or model is opened. */
import React, { type ReactElement } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import type { LinkedObsidianVaultStatus, LinkedObsidianVaultOutcome } from "../src/shared/userProfile";
import { LinkedVaultController } from "../src/renderer/src/linkedVaultControls";
import { LinkedVaultAccess, LinkedVaultAccessView, LinkedVaultControls, LinkedVaultControlsView } from "../src/renderer/src/LinkedVaultAccess";

const status = (value: Partial<LinkedObsidianVaultStatus> = {}): LinkedObsidianVaultStatus => ({
  linked: true, vaultName: "My notes", eligible: true, enabled: false, autoSync: false, revision: 2, ...value
});
function api() {
  return {
    vaultStatus: vi.fn(async (_brainId?: string) => status()),
    linkObsidianVault: vi.fn(async (): Promise<LinkedObsidianVaultOutcome> => ({ kind: "linked", status: status() })),
    unlinkObsidianVault: vi.fn(async () => status({ linked: false, vaultName: undefined, enabled: false, revision: 3 })),
    setVaultAccess: vi.fn(async (request: { brainId: string; enabled: boolean }) => status({ enabled: request.enabled, revision: 3 })),
    setVaultAutoSync: vi.fn(async (request: { enabled: boolean }) => status({ autoSync: request.enabled, revision: 3 })),
    importObsidianVault: vi.fn(), save: vi.fn()
  };
}

describe("installation vault link and per-brain access", () => {
  it("coalesces mount/StrictMode status reads and never enables or imports notes on reading", async () => {
    const host = api(), controller = new LinkedVaultController(host, "brain-a");
    const first = controller.refresh(), second = controller.refresh();
    expect(first).toBe(second);
    await first;
    expect(host.vaultStatus).toHaveBeenCalledExactlyOnceWith("brain-a");
    expect(controller.getSnapshot().status).toEqual(status());
    expect(host.linkObsidianVault).not.toHaveBeenCalled(); expect(host.setVaultAccess).not.toHaveBeenCalled();
    expect(host.setVaultAutoSync).not.toHaveBeenCalled();
    expect(host.importObsidianVault).not.toHaveBeenCalled(); expect(host.save).not.toHaveBeenCalled();
  });

  it("links persistently through the separate API without copying or saving a profile draft", async () => {
    const host = api(), changed = vi.fn(), controller = new LinkedVaultController(host, undefined, changed);
    await controller.link();
    expect(host.linkObsidianVault).toHaveBeenCalledOnce();
    expect(controller.getSnapshot().status).toMatchObject({ linked: true, vaultName: "My notes", enabled: false });
    expect(changed).toHaveBeenCalledOnce();
    expect(host.importObsidianVault).not.toHaveBeenCalled(); expect(host.save).not.toHaveBeenCalled();
    expect(host.setVaultAccess).not.toHaveBeenCalled();
  });

  it("cancelling the native link picker leaves the existing link untouched", async () => {
    const host = api(), changed = vi.fn(), controller = new LinkedVaultController(host, undefined, changed);
    await controller.refresh();
    host.linkObsidianVault.mockResolvedValue({ kind: "cancelled" });
    await controller.link();
    expect(controller.getSnapshot().status).toEqual(status());
    expect(controller.getSnapshot().busy).toBe(false);
    expect(changed).not.toHaveBeenCalled();
  });

  it("a failed link is visible and does not falsely replace the known connection", async () => {
    const host = api(), controller = new LinkedVaultController(host);
    await controller.refresh();
    host.linkObsidianVault.mockResolvedValue({ kind: "failed", message: "Folder unavailable" });
    await controller.link();
    expect(controller.getSnapshot()).toMatchObject({ busy: false, error: "Folder unavailable", status: { vaultName: "My notes" } });
  });

  it("unlinks globally through its API and publishes invalidation, without touching vault files", async () => {
    const host = api(), changed = vi.fn(), controller = new LinkedVaultController(host, undefined, changed);
    await controller.refresh(); await controller.unlink();
    expect(host.unlinkObsidianVault).toHaveBeenCalledOnce();
    expect(controller.getSnapshot().status).toMatchObject({ linked: false, enabled: false });
    expect(changed).toHaveBeenCalledOnce();
    expect(host.importObsidianVault).not.toHaveBeenCalled(); expect(host.save).not.toHaveBeenCalled();
  });

  it("enables/disables only the exact brain and uses the authoritative returned value", async () => {
    const host = api(), controller = new LinkedVaultController(host, "brain-a");
    await controller.refresh(); await controller.setEnabled(true); await controller.setEnabled(false);
    expect(host.setVaultAccess.mock.calls).toEqual([[{ brainId: "brain-a", enabled: true }], [{ brainId: "brain-a", enabled: false }]]);
    expect(controller.getSnapshot().status?.enabled).toBe(false);
    expect(host.linkObsidianVault).not.toHaveBeenCalled(); expect(host.unlinkObsidianVault).not.toHaveBeenCalled();
    expect(host.setVaultAutoSync).not.toHaveBeenCalled();
  });

  it("changes global automatic learning only from About you with no brain identity in the request", async () => {
    const host = api(), changed = vi.fn(), controller = new LinkedVaultController(host, undefined, changed);
    await controller.refresh(); await controller.setAutoSync(true); await controller.setAutoSync(false);
    expect(host.setVaultAutoSync.mock.calls).toEqual([[{ enabled: true }], [{ enabled: false }]]);
    expect(controller.getSnapshot().status).toMatchObject({ autoSync: false, enabled: false });
    expect(changed).toHaveBeenCalledTimes(2);
    expect(host.setVaultAccess).not.toHaveBeenCalled(); expect(host.linkObsidianVault).not.toHaveBeenCalled();
    expect(host.importObsidianVault).not.toHaveBeenCalled(); expect(host.save).not.toHaveBeenCalled();
    const perBrain = new LinkedVaultController(host, "brain-a");
    await perBrain.refresh(); await perBrain.setAutoSync(true);
    expect(perBrain.getSnapshot().error).toContain("About you"); expect(host.setVaultAutoSync).toHaveBeenCalledTimes(2);
  });

  it("keeps global auto-sync independent of both brain A and brain B live-access choices", async () => {
    const host = api(), enabled = new Map([["brain-a", false], ["brain-b", false]]);
    let autoSync = false;
    const snapshot = (brainId?: string) => status({ autoSync, enabled: brainId ? enabled.get(brainId) ?? false : false });
    host.vaultStatus.mockImplementation(async brainId => snapshot(brainId));
    host.setVaultAutoSync.mockImplementation(async request => { autoSync = request.enabled; return snapshot(); });
    host.setVaultAccess.mockImplementation(async request => { enabled.set(request.brainId, request.enabled); return snapshot(request.brainId); });
    const global = new LinkedVaultController(host), first = new LinkedVaultController(host, "brain-a"), second = new LinkedVaultController(host, "brain-b");
    await Promise.all([global.refresh(), first.refresh(), second.refresh()]);
    await global.setAutoSync(true);
    expect([...enabled]).toEqual([["brain-a", false], ["brain-b", false]]); expect(host.setVaultAccess).not.toHaveBeenCalled();
    await first.setEnabled(true); await second.refresh();
    expect(first.getSnapshot().status?.enabled).toBe(true); expect(second.getSnapshot().status?.enabled).toBe(false);
    expect(autoSync).toBe(true); expect(host.setVaultAutoSync).toHaveBeenCalledOnce();
    await global.setAutoSync(false); await Promise.all([first.refresh(), second.refresh()]);
    expect(first.getSnapshot().status).toMatchObject({ enabled: true, autoSync: false });
    expect(second.getSnapshot().status).toMatchObject({ enabled: false, autoSync: false });
    await second.setEnabled(true); await first.setEnabled(false);
    expect([...enabled]).toEqual([["brain-a", false], ["brain-b", true]]); expect(autoSync).toBe(false);
  });

  it("retains authoritative global auto-sync on refusal and suppresses duplicate pending mutations", async () => {
    const host = api(), controller = new LinkedVaultController(host);
    await controller.refresh(); host.setVaultAutoSync.mockRejectedValueOnce(new Error("RCC setting refused"));
    await controller.setAutoSync(true);
    expect(controller.getSnapshot()).toMatchObject({ status: { autoSync: false }, error: "RCC setting refused", busy: false });
    let finish!: (value: LinkedObsidianVaultStatus) => void;
    host.setVaultAutoSync.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const pending = controller.setAutoSync(true); await controller.setAutoSync(true);
    expect(host.setVaultAutoSync).toHaveBeenCalledTimes(2); expect(controller.getSnapshot().busy).toBe(true);
    finish(status({ autoSync: true })); await pending;
    expect(controller.getSnapshot()).toMatchObject({ status: { autoSync: true }, error: "", busy: false });
  });

  it("does not offer global auto-sync for an unlinked vault or incomplete bridge", async () => {
    const host = api(); host.vaultStatus.mockResolvedValue(status({ linked: false }));
    const controller = new LinkedVaultController(host);
    await controller.refresh(); await controller.setAutoSync(true);
    expect(host.setVaultAutoSync).not.toHaveBeenCalled(); expect(controller.getSnapshot().error).toContain("linked vault");
    const { setVaultAutoSync: _unavailable, ...older } = host;
    const oldController = new LinkedVaultController(older);
    await oldController.refresh(); await oldController.setAutoSync(true);
    expect(oldController.getSnapshot().error).toContain("About you");
  });

  it("does not expose a mutation without an eligible personalized linked owner", async () => {
    for (const unavailable of [status({ linked: false }), status({ eligible: false })]) {
      const host = api(); host.vaultStatus.mockResolvedValue(unavailable);
      const controller = new LinkedVaultController(host, "brain-a");
      await controller.refresh(); await controller.setEnabled(true);
      expect(host.setVaultAccess).not.toHaveBeenCalled();
      expect(controller.getSnapshot().error).toContain("personalized brain");
    }
  });

  it("retains the previous checkbox state on permission/RCC failure and permits an explicit retry", async () => {
    const host = api(), controller = new LinkedVaultController(host, "brain-a");
    await controller.refresh(); host.setVaultAccess.mockRejectedValueOnce(new Error("Review file permission"));
    await controller.setEnabled(true);
    expect(controller.getSnapshot()).toMatchObject({ busy: false, error: "Review file permission", status: { enabled: false } });
    await controller.setEnabled(true);
    expect(controller.getSnapshot()).toMatchObject({ busy: false, error: "", status: { enabled: true } });
  });

  it("does not dispatch duplicate mutations while the first approval/request is pending", async () => {
    const host = api(), controller = new LinkedVaultController(host, "brain-a");
    await controller.refresh();
    let finish!: (value: LinkedObsidianVaultStatus) => void;
    host.setVaultAccess.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const pending = controller.setEnabled(true);
    await controller.setEnabled(true);
    expect(host.setVaultAccess).toHaveBeenCalledOnce();
    expect(controller.getSnapshot().busy).toBe(true);
    finish(status({ enabled: true })); await pending;
    expect(controller.getSnapshot().status?.enabled).toBe(true);
  });

  it("late status reads cannot overwrite the newly linked status", async () => {
    const host = api(), controller = new LinkedVaultController(host);
    let finish!: (value: LinkedObsidianVaultStatus) => void;
    host.vaultStatus.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const reading = controller.refresh(); await Promise.resolve();
    await controller.link();
    finish(status({ linked: false })); await reading;
    expect(controller.getSnapshot().status?.linked).toBe(true);
  });

  it("rechecks an unlink/change notification received while a per-brain mutation is pending", async () => {
    const host = api(), controller = new LinkedVaultController(host, "brain-a");
    await controller.refresh();
    let finish!: (value: LinkedObsidianVaultStatus) => void;
    host.setVaultAccess.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const mutation = controller.setEnabled(true);
    host.vaultStatus.mockResolvedValue(status({ linked: false, enabled: false, revision: 4 }));
    await controller.refresh(); // A different view has unlinked the global vault.
    finish(status({ enabled: true, revision: 3 }));
    await mutation;
    await controller.refresh();
    expect(controller.getSnapshot().status).toMatchObject({ linked: false, enabled: false, revision: 4 });
    expect(host.vaultStatus).toHaveBeenCalledTimes(2);
  });
});

describe("existing-style linked vault controls", () => {
  it("shows the checkbox only for linked eligible status and emits both requested values", () => {
    for (const unavailable of [undefined, status({ linked: false }), status({ eligible: false })]) {
      expect(renderToStaticMarkup(<LinkedVaultAccessView status={unavailable} onChange={() => {}} />)).toBe("");
    }
    const change = vi.fn();
    const root = LinkedVaultAccessView({ status: status({ enabled: true }), onChange: change })!;
    const label = React.Children.toArray(root.props.children).find(child => React.isValidElement(child) && child.type === "label") as ReactElement<{ children: React.ReactNode }>;
    const input = React.Children.toArray(label.props.children).find(child => React.isValidElement(child) && child.type === "input") as ReactElement<{ onChange(event: { target: { checked: boolean } }): void }>;
    input.props.onChange({ target: { checked: true } }); input.props.onChange({ target: { checked: false } });
    expect(change.mock.calls).toEqual([[true], [false]]);
    const html = renderToStaticMarkup(root);
    expect(html).toContain('class="toggle-row"'); expect(html).toContain('checked=""');
    expect(html).toContain("Live vault access · My notes");
    expect(html).toContain('title="Read and edit saved notes using normal tool permissions"');
    expect(html).not.toContain("for this brain"); expect(html).not.toContain("<small"); expect(html).not.toContain("Auto-sync");
    expect(html).not.toMatch(/weight updates|automatically trained|unlearn/i);
  });

  it("hides access controls completely for an unpersonalized brain or old bridge", () => {
    const host = api();
    expect(renderToStaticMarkup(<LinkedVaultAccess brainId="brain-a" personalized={false} api={host} />)).toBe("");
    expect(renderToStaticMarkup(<LinkedVaultAccess brainId="brain-a" personalized />)).toBe("");
    expect(host.vaultStatus).not.toHaveBeenCalled();
  });

  it("keeps linking separate from snapshot import and uses existing profile/button styles", () => {
    const html = renderToStaticMarkup(<LinkedVaultControls api={api()} />);
    expect(html).toContain("Link Obsidian vault…");
    expect(html).toContain("without copying them into this form");
    expect(html).toContain('class="onboarding-profile__notice"');
    expect(html).not.toContain("Save about you"); expect(html).not.toContain("<textarea");
    const profile = readFileSync(new URL("../src/renderer/src/OnboardingProfileStep.tsx", import.meta.url), "utf8");
    expect(profile).toContain("Import Obsidian vault…");
    expect(profile).toContain("<LinkedVaultControls api={api}");
    expect(profile.indexOf("</form>")).toBeLessThan(profile.indexOf("<LinkedVaultControls api={api}"));
  });

  it("shows one distinctly global auto-sync checkbox in About you only when a vault is linked", () => {
    const change = vi.fn(), onLink = vi.fn(), onUnlink = vi.fn();
    const root = LinkedVaultControlsView({ status: status({ autoSync: true, enabled: false }), onLink, onUnlink, onAutoSync: change });
    const html = renderToStaticMarkup(root);
    expect(html).toContain("Auto-sync"); expect(html).toContain('title="Automatically learn saved note changes"');
    expect(html).not.toContain("Global automatic learning"); expect(html).not.toContain("Each personalized brain"); expect(html).not.toContain("<small");
    expect(html).toContain('class="toggle-row"'); expect(html).toContain('checked=""');
    expect(html.match(/type="checkbox"/g)).toHaveLength(1); expect(html).not.toContain("Live vault access");
    const label = React.Children.toArray(root.props.children).find(child => React.isValidElement(child) && child.type === "label") as ReactElement<{ children: React.ReactNode }>;
    const input = React.Children.toArray(label.props.children).find(child => React.isValidElement(child) && child.type === "input") as ReactElement<{ onChange(event: { target: { checked: boolean } }): void }>;
    input.props.onChange({ target: { checked: false } }); input.props.onChange({ target: { checked: true } });
    expect(change.mock.calls).toEqual([[false], [true]]);
    expect(renderToStaticMarkup(<LinkedVaultControlsView status={status({ linked: false })} onLink={onLink} onUnlink={onUnlink} onAutoSync={change} />))
      .not.toContain('type="checkbox"');
    const older = renderToStaticMarkup(<LinkedVaultControlsView status={status()} onLink={onLink} onUnlink={onUnlink} />);
    expect(older).toContain('disabled=""');
  });

  it("uses open/focus/mutation refreshes without polling, browser persistence or raw note transfer", () => {
    const hook = readFileSync(new URL("../src/renderer/src/useLinkedVaultStatus.ts", import.meta.url), "utf8");
    expect(hook).toContain('window.addEventListener("focus", refresh)');
    expect(hook).toContain("LINKED_VAULT_CHANGED_EVENT");
    expect(hook).not.toMatch(/setInterval|setTimeout|localStorage|sessionStorage/);
    const app = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
    expect(app).toContain("personalized={brain.config.personalized === true}");
  });
});
