import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { OnboardingProfileStep, profileBirthdayValid, profileDraftFields, type OnboardingProfileApi, type OnboardingProfileStepProps } from "../src/renderer/src/OnboardingProfileStep";
import { type UserProfileSnapshot, type UserProfileVaultImportOutcome, type UserProfileResourceCheckOutcome, type UserProfileAiExportImportOutcome, type UserProfileAttachment, type UserProfileAttachmentOutcome } from "../src/shared/userProfile";
import { PersonalizationMaterials } from "../src/renderer/src/PersonalizationMaterials";

const bridge = vi.hoisted(() => ({ current: undefined as undefined | {
  useState(initial: unknown): [unknown, (value: unknown) => void];
  useRef(initial: unknown): { current: unknown };
  useEffect(effect: () => void | (() => void), dependencies?: readonly unknown[]): void;
  useId(): string;
} }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual,
    useState: (initial: unknown) => bridge.current ? bridge.current.useState(initial) : actual.useState(initial),
    useRef: (initial: unknown) => bridge.current ? bridge.current.useRef(initial) : actual.useRef(initial),
    useEffect: (effect: () => void | (() => void), dependencies?: readonly unknown[]) => bridge.current ? bridge.current.useEffect(effect, dependencies) : actual.useEffect(effect, dependencies),
    useId: () => bridge.current ? bridge.current.useId() : actual.useId()
  };
});

class ProfileHarness {
  private cursor = 0;
  private readonly values = new Map<number, unknown>();
  private readonly effects = new Map<number, { dependencies?: readonly unknown[]; cleanup?: void | (() => void) }>();
  private pending: Array<() => void> = [];
  useState(initial: unknown): [unknown, (value: unknown) => void] {
    const position = this.cursor++;
    if (!this.values.has(position)) this.values.set(position, typeof initial === "function" ? (initial as () => unknown)() : initial);
    return [this.values.get(position), value => this.values.set(position, typeof value === "function" ? (value as (previous: unknown) => unknown)(this.values.get(position)) : value)];
  }
  useRef(initial: unknown): { current: unknown } {
    const position = this.cursor++;
    if (!this.values.has(position)) this.values.set(position, { current: initial });
    return this.values.get(position) as { current: unknown };
  }
  useId(): string { return this.useRef("profile-test").current as string; }
  useEffect(effect: () => void | (() => void), dependencies?: readonly unknown[]): void {
    const position = this.cursor++, previous = this.effects.get(position);
    if (previous && dependencies && previous.dependencies && dependencies.length === previous.dependencies.length && dependencies.every((value, index) => Object.is(value, previous.dependencies![index]))) return;
    this.pending.push(() => {
      if (typeof previous?.cleanup === "function") previous.cleanup();
      this.effects.set(position, { dependencies, cleanup: effect() });
    });
  }
  render(props: OnboardingProfileStepProps): ReactNode {
    this.cursor = 0; bridge.current = this;
    let tree: ReactNode;
    try { tree = OnboardingProfileStep(props); } finally { bridge.current = undefined; }
    const pending = this.pending; this.pending = []; for (const run of pending) run();
    return tree;
  }
  unmount(): void {
    for (const effect of this.effects.values()) if (typeof effect.cleanup === "function") effect.cleanup();
    this.effects.clear(); this.values.clear();
  }
}
function nodes(node: ReactNode): ReactElement<Record<string, unknown>>[] {
  if (Array.isArray(node)) return node.flatMap(nodes);
  if (!isValidElement(node)) return [];
  return [node as ReactElement<Record<string, unknown>>, ...nodes((node.props as { children?: ReactNode }).children)];
}
function find(tree: ReactNode, type: string, predicate: (props: Record<string, unknown>) => boolean = () => true) {
  const element = nodes(tree).find(node => node.type === type && predicate(node.props));
  expect(element).toBeDefined(); return element!;
}
function textOf(node: ReactNode): string {
  if (typeof node === "string" || typeof node === "number") return String(node);
  if (Array.isArray(node)) return node.map(textOf).join("");
  return isValidElement(node) ? textOf((node.props as { children?: ReactNode }).children) : "";
}
function button(tree: ReactNode, text: string) { return find(tree, "button", props => textOf(props.children as ReactNode) === text); }
const click = (node: ReactElement<Record<string, unknown>>) => (node.props.onClick as () => void)();
const flush = async () => { await Promise.resolve(); await Promise.resolve(); await Promise.resolve(); };
const base = (): UserProfileSnapshot => ({ revision: 2, fields: { fullName: "Example person", preferredName: "Example" } });
function api(snapshot = base()) {
  const get = vi.fn(async () => structuredClone(snapshot));
  const save = vi.fn<OnboardingProfileApi["save"]>(async request => ({ revision: request.expectedRevision + 1, fields: structuredClone(request.fields) }));
  const clear = vi.fn<OnboardingProfileApi["clear"]>(async request => ({ revision: request.expectedRevision + 1, fields: {} }));
  return { get, save, clear };
}
function attachment(index = 1, kind: "file" | "folder" = "file"): UserProfileAttachment {
  return { id: `${String(index).padStart(8, "0")}-1111-4111-8111-111111111111`, name: kind === "file" ? `About me ${index}.pdf` : `Personal folder ${index}`,
    kind, fileCount: kind === "file" ? 1 : 3, bytes: 2500 * index };
}
function materialApi(snapshot: UserProfileSnapshot = { revision: 4, fields: { notes: "Saved notes" } }, incoming = [attachment(2)]) {
  const host = { ...api(snapshot),
    attachPersonalMaterial: vi.fn<NonNullable<OnboardingProfileApi["attachPersonalMaterial"]>>(async () => ({ kind: "attached", attachments: incoming, skippedFileCount: 0 })),
    discardPersonalMaterial: vi.fn<NonNullable<OnboardingProfileApi["discardPersonalMaterial"]>>(async () => undefined),
    cancelPersonalMaterial: vi.fn<NonNullable<OnboardingProfileApi["cancelPersonalMaterial"]>>(async () => undefined) };
  const known = new Map([...(snapshot.attachments ?? []), ...incoming].map(item => [item.id, item]));
  host.save.mockImplementation(async request => ({ revision: request.expectedRevision + 1, fields: request.fields,
    attachments: request.attachmentIds === undefined ? snapshot.attachments ?? [] : request.attachmentIds.map(id => known.get(id)!) }));
  return host;
}
function materials(tree: ReactNode): ReactNode {
  const node = nodes(tree).find(node => node.type === PersonalizationMaterials);
  expect(node).toBeDefined();
  return PersonalizationMaterials(node!.props as Parameters<typeof PersonalizationMaterials>[0]);
}

describe("optional private onboarding profile", () => {
  it("renders the existing details plus an optional multiline memory box and privacy boundary", () => {
    const markup = renderToStaticMarkup(<OnboardingProfileStep onSkip={() => {}} />);
    for (const text of ["Full name", "Preferred handle", "What should we call you?", "Birthday", "Gender", "all fields optional", "Save about you", "Skip this step", "getuserinfo", "normal tool permissions", "ordinary brain exports", "does not grant that permission", "Typing does not save"]) expect(markup).toContain(text);
    expect(markup).not.toMatch(/<input[^>]+required/);
    expect(markup).toContain('type="date"');
    expect(markup).toContain('name="omni-profile-notes"');
    expect(markup).toContain("memory export from another AI");
    expect(markup).toMatch(/<textarea[^>]+rows="6"/);
    expect(markup).not.toMatch(/<textarea[^>]+(?:required|maxLength)/i);
    expect(markup).toContain("Profile saving is unavailable");
    const preview = renderToStaticMarkup(<OnboardingProfileStep preview api={api()} />);
    expect(preview).toContain("Preview profile · simulated local state");
    expect(preview).toContain("in-memory demo adapter");
  });
  it("trims empty optional values and validates actual non-future calendar birthdays", () => {
    expect(profileDraftFields({ fullName: " Example ", preferredHandle: "", preferredName: "  ", birthday: "", gender: "self described" })).toEqual({ fullName: "Example", gender: "self described" });
    expect(profileDraftFields({ notes: "  \n\t" })).toEqual({});
    const notes = '  Preferences\n\tUse examples.\n{"memories": ["Likes maps 🗺️"]}\n';
    expect(profileDraftFields({ notes })).toEqual({ notes });
    for (const value of ["", "2000-02-29", "0001-01-01", "2026-10-25"]) expect(profileBirthdayValid(value, "2026-10-25")).toBe(true);
    for (const value of ["1900-02-29", "2025-02-29", "0000-01-01", "2026-10-26", "2000-13-01", "2000-01-00", "10/01/2000"]) expect(profileBirthdayValid(value, "2026-10-25")).toBe(false);
  });
  it("loads, edits and explicitly saves long pasted memories without stripping formatting or autosaving", async () => {
    const existing = "  Imported memories\n\tKeep this indentation.\n";
    const host = api({ revision: 4, fields: { notes: existing } }), harness = new ProfileHarness();
    const props = { api: host };
    harness.render(props); await flush(); let tree = harness.render(props);
    expect(find(tree, "textarea", value => value.name === "omni-profile-notes").props.value).toBe(existing);
    const pasted = existing + '  {"memory": "Prefers worked examples 🧠"}\n'.repeat(80);
    (find(tree, "textarea").props.onChange as (event: { target: { value: string } }) => void)({ target: { value: pasted } });
    tree = harness.render(props);
    expect(host.save).not.toHaveBeenCalled();
    expect(button(tree, "Save about you").props.disabled).toBe(false);
    (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
    await flush(); tree = harness.render(props);
    expect(host.save).toHaveBeenCalledExactlyOnceWith({ expectedRevision: 4, fields: { notes: pasted } });
    expect(find(tree, "textarea").props.value).toBe(pasted);
    expect(button(tree, "Save about you").props.disabled).toBe(true);
    harness.unmount();
  });
  it("accepts past the old character limit and only saves when the resource preflight permits it", async () => {
    const host = { ...api({ revision: 1, fields: {} }),
      checkResources: vi.fn(async (): Promise<UserProfileResourceCheckOutcome> => ({ allowed: false, message: "More RCC is needed. Your draft is unchanged." })) };
    const harness = new ProfileHarness(), props = { api: host };
    harness.render(props); await flush(); let tree = harness.render(props);
    const text = "x".repeat(1_100_000);
    (find(tree, "textarea").props.onChange as (event: { target: { value: string } }) => void)({ target: { value: text } });
    tree = harness.render(props);
    expect(find(tree, "textarea").props.value).toBe(text);
    expect(find(tree, "textarea").props["aria-invalid"]).toBeUndefined();
    expect(button(tree, "Save about you").props.disabled).toBe(false);
    (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
    await flush(); tree = harness.render(props);
    expect(host.save).not.toHaveBeenCalled();
    expect(find(tree, "textarea").props.value).toBe(text);
    expect(textOf(tree)).toContain("More RCC is needed");
    expect(host.checkResources).toHaveBeenCalledWith({ textUnits: text.length });
    host.checkResources.mockResolvedValue({ allowed: true });
    (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
    await flush(); tree = harness.render(props);
    expect(host.save).toHaveBeenCalledExactlyOnceWith({ expectedRevision: 1, fields: { notes: text } });
    expect(find(tree, "textarea").props.value).toBe(text);
    harness.unmount();
  });
  it("stages vault notes with the latest typed draft, reports excluded items and saves only on request", async () => {
    let finish!: (value: UserProfileVaultImportOutcome) => void;
    const host = { ...api({ revision: 4, fields: { preferredName: "Friend", notes: "Existing facts" } }),
      importObsidianVault: vi.fn(() => new Promise<UserProfileVaultImportOutcome>(resolve => { finish = resolve; })) };
    const harness = new ProfileHarness(), props = { api: host };
    harness.render(props); await flush(); let tree = harness.render(props);
    const importButton = button(tree, "Import Obsidian vault…");
    click(importButton); click(importButton); tree = harness.render(props);
    expect(host.importObsidianVault).toHaveBeenCalledOnce();
    expect(button(tree, "Reading vault notes…").props.disabled).toBe(true);
    expect(button(tree, "Save about you").props.disabled).toBe(true);
    (find(tree, "textarea").props.onChange as (event: { target: { value: string } }) => void)({ target: { value: "Still typing these facts" } });
    const text = "## Projects/Game.md\n---\ntags: [project]\n---\nI am building a [[Puzzle game]].\n";
    finish({ kind: "imported", vaultName: "Example vault", text, noteCount: 1, skippedFileCount: 2, excludedDirectoryCount: 1 });
    await flush(); tree = harness.render(props);
    expect(find(tree, "textarea").props.value).toBe(`Still typing these facts\n\n${text}`);
    expect(textOf(tree)).toContain("Imported 1 text note from Example vault");
    expect(textOf(tree)).toContain("2 files and 1 hidden/settings folder excluded");
    expect(host.save).not.toHaveBeenCalled();
    (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
    await flush();
    expect(host.save).toHaveBeenCalledExactlyOnceWith({ expectedRevision: 4, fields: { preferredName: "Friend", notes: `Still typing these facts\n\n${text}` } });
    harness.unmount();
  });
  it("keeps the draft on cancelled or failed vault imports", async () => {
    for (const result of [{ kind: "cancelled" }, { kind: "failed", message: "The selected vault changed; retry importing." }] as UserProfileVaultImportOutcome[]) {
      const host = { ...api({ revision: 2, fields: { notes: "Keep these facts" } }), importObsidianVault: vi.fn(async () => result) };
      const harness = new ProfileHarness(), props = { api: host };
      harness.render(props); await flush(); let tree = harness.render(props);
      click(button(tree, "Import Obsidian vault…")); await flush(); tree = harness.render(props);
      expect(find(tree, "textarea").props.value).toBe("Keep these facts");
      expect(host.save).not.toHaveBeenCalled(); expect(host.clear).not.toHaveBeenCalled();
      expect(button(tree, "Import Obsidian vault…").props.disabled).toBe(false);
      harness.unmount();
    }
  });
  it("stages multiple AI exports in the latest draft and saves only on explicit submission", async () => {
    let finish!: (value: UserProfileAiExportImportOutcome) => void;
    const host = { ...api({ revision: 3, fields: { notes: "Existing notes" } }),
      importAiExports: vi.fn(() => new Promise<UserProfileAiExportImportOutcome>(resolve => { finish = resolve; })) };
    const harness = new ProfileHarness(), props = { api: host };
    harness.render(props); await flush(); let tree = harness.render(props);
    const importButton = button(tree, "Exports from other AI interfaces…");
    click(importButton); click(importButton); tree = harness.render(props);
    expect(host.importAiExports).toHaveBeenCalledOnce();
    expect(button(tree, "Reading AI exports…").props.disabled).toBe(true);
    expect(button(tree, "Save about you").props.disabled).toBe(true);
    (find(tree, "textarea").props.onChange as (event: { target: { value: string } }) => void)({ target: { value: "Typing during import" } });
    const text = "Historical context\nUser: I enjoy chess.\nAssistant: You might like puzzles.";
    finish({ kind: "imported", text, archiveCount: 2, conversationCount: 4, messageCount: 10, skippedFileCount: 3, sourceNames: ["ChatGPT.zip", "Claude.zip"] });
    await flush(); tree = harness.render(props);
    expect(find(tree, "textarea").props.value).toBe(`Typing during import\n\n${text}`);
    expect(textOf(tree)).toContain("Imported 2 exports · 4 conversations · 10 messages");
    expect(host.save).not.toHaveBeenCalled();
    (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
    await flush();
    expect(host.save).toHaveBeenCalledExactlyOnceWith({ expectedRevision: 3, fields: { notes: `Typing during import\n\n${text}` } });
    harness.unmount();
  });
  it("preserves drafts on cancelled, failed or resource-denied AI export imports", async () => {
    for (const result of [{ kind: "cancelled" }, { kind: "failed", message: "Unsupported export. Choose JSON or Markdown." },
      { kind: "imported", text: "Large history", archiveCount: 1, conversationCount: 1, messageCount: 2, skippedFileCount: 0, sourceNames: ["History.zip"] }] as UserProfileAiExportImportOutcome[]) {
      const host = { ...api({ revision: 2, fields: { notes: "Keep these facts" } }),
        importAiExports: vi.fn(async () => result),
        checkResources: vi.fn(async (): Promise<UserProfileResourceCheckOutcome> => ({ allowed: false, message: "Increase RCC to import this history." })) };
      const harness = new ProfileHarness(), props = { api: host };
      harness.render(props); await flush(); let tree = harness.render(props);
      click(button(tree, "Exports from other AI interfaces…")); await flush(); tree = harness.render(props);
      expect(find(tree, "textarea").props.value).toBe("Keep these facts");
      expect(host.save).not.toHaveBeenCalled(); expect(host.clear).not.toHaveBeenCalled();
      expect(button(tree, "Exports from other AI interfaces…").props.disabled).toBe(false);
      if (result.kind === "imported") expect(textOf(tree)).toContain("Increase RCC");
      harness.unmount();
    }
  });
  it("ignores AI export results from a previous profile adapter", async () => {
    let finish!: (value: UserProfileAiExportImportOutcome) => void;
    const old = { ...api({ revision: 1, fields: { notes: "Old" } }),
      importAiExports: vi.fn(() => new Promise<UserProfileAiExportImportOutcome>(resolve => { finish = resolve; })) };
    const current = api({ revision: 7, fields: { notes: "Current" } }), harness = new ProfileHarness();
    harness.render({ api: old }); await flush(); let tree = harness.render({ api: old });
    click(button(tree, "Exports from other AI interfaces…"));
    harness.render({ api: current }); await flush();
    finish({ kind: "imported", text: "PRIVATE OLD HISTORY", sourceNames: ["Old.zip"], archiveCount: 1, conversationCount: 1, messageCount: 2, skippedFileCount: 0 });
    await flush(); tree = harness.render({ api: current });
    expect(find(tree, "textarea").props.value).toBe("Current");
    expect(textOf(tree)).not.toContain("PRIVATE OLD HISTORY");
    expect(old.save).not.toHaveBeenCalled(); expect(current.save).not.toHaveBeenCalled();
    harness.unmount();
  });
  it("imports larger vault text when RCC allows, without an independent combined-text ceiling", async () => {
    const text = "v".repeat(1_100_000);
    const host = { ...api({ revision: 2, fields: { notes: "Keep these facts" } }),
      checkResources: vi.fn(async (): Promise<UserProfileResourceCheckOutcome> => ({ allowed: false, message: "Increase RCC to continue." })),
      importObsidianVault: vi.fn(async (): Promise<UserProfileVaultImportOutcome> => ({ kind: "imported", vaultName: "Large vault", text, noteCount: 1, skippedFileCount: 0, excludedDirectoryCount: 0 })) };
    const harness = new ProfileHarness(), props = { api: host };
    harness.render(props); await flush(); let tree = harness.render(props);
    click(button(tree, "Import Obsidian vault…")); await flush(); tree = harness.render(props);
    expect(find(tree, "textarea").props.value).toBe("Keep these facts");
    expect(textOf(tree)).toContain("Increase RCC to continue");
    host.checkResources.mockResolvedValue({ allowed: true });
    click(button(tree, "Import Obsidian vault…")); await flush(); tree = harness.render(props);
    expect(find(tree, "textarea").props.value).toBe(`Keep these facts\n\n${text}`);
    expect(host.save).not.toHaveBeenCalled();
    harness.unmount();
  });
  it("discards a stale vault read after switching profile adapters", async () => {
    let finish!: (value: UserProfileVaultImportOutcome) => void;
    const old = { ...api({ revision: 1, fields: { notes: "Old" } }),
      importObsidianVault: vi.fn(() => new Promise<UserProfileVaultImportOutcome>(resolve => { finish = resolve; })) };
    const current = api({ revision: 7, fields: { notes: "Current" } }), harness = new ProfileHarness();
    harness.render({ api: old }); await flush(); let tree = harness.render({ api: old });
    click(button(tree, "Import Obsidian vault…"));
    harness.render({ api: current }); await flush();
    finish({ kind: "imported", vaultName: "Stale", text: "PRIVATE-OLD-VAULT", noteCount: 1, skippedFileCount: 0, excludedDirectoryCount: 0 });
    await flush(); tree = harness.render({ api: current });
    expect(find(tree, "textarea").props.value).toBe("Current");
    expect(textOf(tree)).not.toContain("PRIVATE-OLD-VAULT");
    expect(old.save).not.toHaveBeenCalled(); expect(current.save).not.toHaveBeenCalled();
    harness.unmount();
  });
  it("loads existing values, never autosaves typing or skip, and saves only explicit revision-bound submission", async () => {
    const host = api(), onSkip = vi.fn(), onInteract = vi.fn(), harness = new ProfileHarness();
    const props = { api: host, onSkip, onInteract };
    harness.render(props); await flush(); let tree = harness.render(props);
    expect(host.get).toHaveBeenCalledTimes(1);
    expect(find(tree, "input", value => value.name === "omni-profile-fullName").props.value).toBe("Example person");
    const input = find(tree, "input", value => value.name === "omni-profile-preferredName");
    (input.props.onChange as (event: { target: { value: string } }) => void)({ target: { value: "New name" } });
    tree = harness.render(props); expect(host.save).not.toHaveBeenCalled(); expect(host.clear).not.toHaveBeenCalled();
    click(button(tree, "Skip this step")); expect(onSkip).toHaveBeenCalledTimes(1); expect(host.save).not.toHaveBeenCalled();
    (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
    await flush(); tree = harness.render(props);
    expect(host.save).toHaveBeenCalledExactlyOnceWith({ expectedRevision: 2, fields: { fullName: "Example person", preferredName: "New name" } });
    expect(textOf(tree)).toContain("Your private local profile was saved");
    expect(button(tree, "Save about you").props.disabled).toBe(true);
    expect(onInteract).toHaveBeenCalled(); harness.unmount();
  });
  it("ignores a stale read after switching adapters and guards duplicate explicit saves", async () => {
    let finish!: (value: UserProfileSnapshot) => void;
    const old = { ...api(), get: vi.fn(() => new Promise<UserProfileSnapshot>(resolve => { finish = resolve; })) };
    const current = api({ revision: 7, fields: { preferredName: "Current" } }), harness = new ProfileHarness();
    harness.render({ api: old }); harness.render({ api: current }); await flush();
    finish({ revision: 99, fields: { preferredName: "Stale" } }); await flush(); let tree = harness.render({ api: current });
    expect(find(tree, "input", value => value.name === "omni-profile-preferredName").props.value).toBe("Current");
    const input = find(tree, "input", value => value.name === "omni-profile-preferredName");
    (input.props.onChange as (event: { target: { value: string } }) => void)({ target: { value: "Updated" } });
    tree = harness.render({ api: current }); const submit = find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void;
    submit({ preventDefault: vi.fn() }); submit({ preventDefault: vi.fn() }); await flush();
    expect(current.save).toHaveBeenCalledTimes(1); expect(old.save).not.toHaveBeenCalled(); harness.unmount();
  });
  it("keeps provider errors generic, retains draft after failure and never logs personal values", async () => {
    const host = api(), harness = new ProfileHarness(); host.save.mockRejectedValue(new Error("SECRET-PROFILE-CONTENT"));
    harness.render({ api: host }); await flush(); let tree = harness.render({ api: host });
    (find(tree, "input", value => value.name === "omni-profile-preferredHandle").props.onChange as (event: { target: { value: string } }) => void)({ target: { value: "example-handle" } });
    tree = harness.render({ api: host }); (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
    await flush(); tree = harness.render({ api: host });
    expect(textOf(tree)).toContain("Your edits are still here"); expect(textOf(tree)).not.toContain("SECRET-PROFILE-CONTENT");
    expect(find(tree, "input", value => value.name === "omni-profile-preferredHandle").props.value).toBe("example-handle");
    const source = readFileSync(new URL("../src/renderer/src/OnboardingProfileStep.tsx", import.meta.url), "utf8");
    expect(source).not.toMatch(/(?:console\.|localStorage\.|sessionStorage\.|JSON\.stringify\(draft)/);
    harness.unmount();
  });
  it("clears only after explicit confirmation and states that previously learned information remains", async () => {
    const host = api(), harness = new ProfileHarness(); harness.render({ api: host }); await flush(); let tree = harness.render({ api: host });
    click(button(tree, "Clear saved details")); tree = harness.render({ api: host }); expect(host.clear).not.toHaveBeenCalled();
    expect(textOf(tree)).toContain("does not erase anything a brain already learned");
    click(button(tree, "Yes, clear saved profile")); await flush(); tree = harness.render({ api: host });
    expect(host.clear).toHaveBeenCalledExactlyOnceWith({ expectedRevision: 2 });
    expect(textOf(tree)).toContain("Saved profile cleared. Information a brain already learned is not erased");
    expect(host.save).not.toHaveBeenCalled(); harness.unmount();
  });
  it("does not erase existing profile after a read failure and permits retry", async () => {
    const host = api(), harness = new ProfileHarness(); host.get.mockRejectedValueOnce(new Error("PRIVATE ERROR"));
    harness.render({ api: host }); await flush(); let tree = harness.render({ api: host });
    expect(button(tree, "Save about you").props.disabled).toBe(true);
    expect(textOf(tree)).not.toContain("PRIVATE ERROR"); click(button(tree, "Retry reading profile")); harness.render({ api: host }); await flush(); tree = harness.render({ api: host });
    expect(host.get).toHaveBeenCalledTimes(2); expect(host.save).not.toHaveBeenCalled();
    expect(find(tree, "input", value => value.name === "omni-profile-fullName").props.value).toBe("Example person"); harness.unmount();
  });
  it("keeps Skip usable without a profile adapter or attachment bridge", () => {
    const onSkip = vi.fn(), harness = new ProfileHarness();
    const tree = harness.render({ onSkip }); click(button(tree, "Skip this step"));
    expect(onSkip).toHaveBeenCalledOnce(); harness.unmount();
  });

  it("stages files with current typing and saves only explicitly selected private IDs", async () => {
    const saved = attachment(1), added = attachment(2);
    const host = materialApi({ revision: 4, fields: { notes: "Saved notes" }, attachments: [saved] }, [added]);
    let finish!: (value: UserProfileAttachmentOutcome) => void;
    host.attachPersonalMaterial.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const harness = new ProfileHarness(), props = { api: host };
    harness.render(props); await flush(); let tree = harness.render(props);
    const picker = button(materials(tree), "Attach files…"); click(picker); click(picker);
    expect(host.attachPersonalMaterial).toHaveBeenCalledExactlyOnceWith({ selection: "files", requestId: expect.any(String) });
    (find(tree, "textarea").props.onChange as (event: { target: { value: string } }) => void)({ target: { value: "Typing during native picker" } });
    finish({ kind: "attached", attachments: [added], skippedFileCount: 1 }); await flush(); tree = harness.render(props);
    expect(find(tree, "textarea").props.value).toBe("Typing during native picker");
    expect(textOf(materials(tree))).toContain(saved.name); expect(textOf(materials(tree))).toContain(added.name);
    expect(textOf(materials(tree))).toContain("Not saved"); expect(host.save).not.toHaveBeenCalled();
    (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
    await flush(); tree = harness.render(props);
    expect(host.save).toHaveBeenCalledExactlyOnceWith({ expectedRevision: 4, fields: { notes: "Typing during native picker" }, attachmentIds: [saved.id, added.id] });
    expect(button(tree, "Save about you").props.disabled).toBe(true); expect(textOf(materials(tree))).not.toContain("Not saved");
    harness.unmount(); await flush(); expect(host.discardPersonalMaterial).not.toHaveBeenCalled();
  });

  it("removes saved references only on Save and explicitly sends an empty selection", async () => {
    const saved = attachment(1), host = materialApi({ revision: 2, fields: {}, attachments: [saved] }), harness = new ProfileHarness(), props = { api: host };
    harness.render(props); await flush(); let tree = harness.render(props);
    click(find(materials(tree), "button", value => value["aria-label"] === `Remove ${saved.name}`));
    tree = harness.render(props); expect(host.save).not.toHaveBeenCalled(); expect(host.discardPersonalMaterial).not.toHaveBeenCalled();
    expect(button(tree, "Save about you").props.disabled).toBe(false);
    (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
    await flush(); expect(host.save).toHaveBeenCalledExactlyOnceWith({ expectedRevision: 2, fields: {}, attachmentIds: [] });
    harness.unmount(); expect(host.discardPersonalMaterial).not.toHaveBeenCalled();
  });

  it("discards only removed unsaved copies and keeps saved references out of cleanup", async () => {
    const saved = attachment(1), added = attachment(2), host = materialApi({ revision: 2, fields: {}, attachments: [saved] }, [added]);
    const harness = new ProfileHarness(), props = { api: host };
    harness.render(props); await flush(); let tree = harness.render(props);
    click(button(materials(tree), "Attach files…")); await flush(); tree = harness.render(props);
    click(find(materials(tree), "button", value => value["aria-label"] === `Remove ${added.name}`)); await flush(); tree = harness.render(props);
    expect(host.discardPersonalMaterial).toHaveBeenCalledExactlyOnceWith({ ids: [added.id] });
    expect(textOf(materials(tree))).toContain(saved.name); expect(textOf(materials(tree))).not.toContain(added.name);
    expect(button(tree, "Save about you").props.disabled).toBe(true);
    harness.unmount(); await flush(); expect(host.discardPersonalMaterial).toHaveBeenCalledTimes(1);
  });

  it.each(["unmount", "switch", "skip"] as const)("cancels exactly its picker and cleans a late result after %s", async ending => {
    const added = attachment(2), old = materialApi(), current = materialApi({ revision: 9, fields: { notes: "Current adapter" } });
    let finish!: (value: UserProfileAttachmentOutcome) => void;
    old.attachPersonalMaterial.mockImplementation(() => new Promise(resolve => { finish = resolve; }));
    const harness = new ProfileHarness(), skipped = vi.fn(), props = { api: old, onSkip: skipped };
    harness.render(props); await flush(); let tree = harness.render(props);
    click(button(materials(tree), "Attach folders…"));
    const requestId = old.attachPersonalMaterial.mock.calls[0]![0].requestId!;
    if (ending === "unmount") harness.unmount();
    if (ending === "switch") { harness.render({ api: current }); await flush(); }
    if (ending === "skip") click(button(tree, "Skip this step"));
    expect(old.cancelPersonalMaterial).toHaveBeenCalledExactlyOnceWith({ requestId });
    finish({ kind: "attached", attachments: [added], skippedFileCount: 0 }); await flush();
    expect(old.discardPersonalMaterial).toHaveBeenCalledExactlyOnceWith({ ids: [added.id] });
    expect(old.save).not.toHaveBeenCalled(); expect(current.save).not.toHaveBeenCalled();
    if (ending !== "unmount") {
      tree = harness.render(ending === "switch" ? { api: current } : props);
      expect(textOf(materials(tree))).not.toContain(added.name); harness.unmount();
    }
  });

  it.each([true, false])("keeps an in-flight Save's copy safe on Close, then cleans only a failed Save (success=%s)", async success => {
    const added = attachment(2), host = materialApi({ revision: 3, fields: {} }, [added]);
    let finish!: (value: UserProfileSnapshot) => void, fail!: (reason: Error) => void;
    host.save.mockImplementation(() => new Promise((resolve, reject) => { finish = resolve; fail = reject; }));
    const harness = new ProfileHarness(), props = { api: host };
    harness.render(props); await flush(); let tree = harness.render(props);
    click(button(materials(tree), "Attach files…")); await flush(); tree = harness.render(props);
    (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
    expect(host.save).toHaveBeenCalledOnce(); harness.unmount(); expect(host.discardPersonalMaterial).not.toHaveBeenCalled();
    if (success) finish({ revision: 4, fields: {}, attachments: [added] }); else fail(new Error("PRIVATE ERROR"));
    await flush();
    if (success) expect(host.discardPersonalMaterial).not.toHaveBeenCalled();
    else expect(host.discardPersonalMaterial).toHaveBeenCalledExactlyOnceWith({ ids: [added.id] });
  });

  it("retains files after a failed active Save and clears file-only saved profiles only after confirmation", async () => {
    const added = attachment(2), host = materialApi({ revision: 3, fields: {} }, [added]), harness = new ProfileHarness(), props = { api: host };
    harness.render(props); await flush(); let tree = harness.render(props);
    click(button(materials(tree), "Attach files…")); await flush(); tree = harness.render(props);
    host.save.mockRejectedValueOnce(new Error("PRIVATE FILE PATH ERROR"));
    (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
    await flush(); tree = harness.render(props);
    expect(textOf(materials(tree))).toContain(added.name); expect(textOf(tree)).not.toContain("PRIVATE FILE PATH ERROR");
    expect(host.discardPersonalMaterial).not.toHaveBeenCalled(); expect(button(tree, "Save about you").props.disabled).toBe(false);
    harness.unmount(); await flush(); expect(host.discardPersonalMaterial).toHaveBeenCalledExactlyOnceWith({ ids: [added.id] });
    const saved = attachment(1), savedHost = materialApi({ revision: 7, fields: {}, attachments: [saved] }), savedHarness = new ProfileHarness(), savedProps = { api: savedHost };
    savedHarness.render(savedProps); await flush(); tree = savedHarness.render(savedProps);
    click(button(tree, "Clear saved details")); tree = savedHarness.render(savedProps);
    expect(textOf(tree)).toContain("personal file references?"); expect(savedHost.clear).not.toHaveBeenCalled();
    click(button(tree, "Yes, clear saved profile")); await flush(); tree = savedHarness.render(savedProps);
    expect(savedHost.clear).toHaveBeenCalledExactlyOnceWith({ expectedRevision: 7 });
    expect(textOf(materials(tree))).not.toContain(saved.name); expect(savedHost.discardPersonalMaterial).not.toHaveBeenCalled(); savedHarness.unmount();
  });

  it("keeps attachment drafts on cancellation/failure and does not send an empty attachmentIds for a legacy fields-only save", async () => {
    for (const outcome of [{ kind: "cancelled" }, { kind: "failed", message: "Not enough space for this copy." }] as UserProfileAttachmentOutcome[]) {
      const saved = attachment(1), host = materialApi({ revision: 2, fields: { notes: "Keep notes" }, attachments: [saved] });
      host.attachPersonalMaterial.mockResolvedValue(outcome);
      const harness = new ProfileHarness(), props = { api: host };
      harness.render(props); await flush(); let tree = harness.render(props);
      click(button(materials(tree), "Attach files…")); await flush(); tree = harness.render(props);
      expect(textOf(materials(tree))).toContain(saved.name); expect(find(tree, "textarea").props.value).toBe("Keep notes");
      expect(host.save).not.toHaveBeenCalled(); expect(host.clear).not.toHaveBeenCalled(); harness.unmount();
    }
    const legacy = api({ revision: 7, fields: { notes: "Old" } }), harness = new ProfileHarness(), props = { api: legacy };
    harness.render(props); await flush(); let tree = harness.render(props);
    (find(tree, "textarea").props.onChange as (event: { target: { value: string } }) => void)({ target: { value: "New" } });
    tree = harness.render(props); (find(tree, "form").props.onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault: vi.fn() });
    await flush(); expect(legacy.save).toHaveBeenCalledExactlyOnceWith({ expectedRevision: 7, fields: { notes: "New" } }); harness.unmount();
  });
});
