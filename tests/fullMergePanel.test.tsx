import React, { isValidElement, type ComponentProps, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it, vi } from "vitest";
import { FullMergePanel, FullMergeReceipt, fullMergeReviewKey, mergeBestWorkDefault, miniMergeRamSettings, reviewedMergeConfig } from "../src/renderer/src/FullMergePanel";
import { DEFAULT_CONFIG, type BrainSummary, type OmniApi } from "../src/shared/types";
import type { FullMergeProgress, FullMergeStartRequest } from "../src/shared/fullMerge";
import type { ChatMergeReview } from "../src/shared/chatWorkspaceControls";
import type { DeviceResourceSettings } from "../src/shared/deviceResources";
import { miniMergeReview } from "../src/renderer/src/miniMergeReview";
import type { BrainDocument } from "../src/shared/types";

// React elements/effects and the existing bridge boundary only; no desktop or brains.
const hooks = vi.hoisted(() => ({ active: undefined as MergeHooks | undefined }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual, useState: (initial: unknown) => hooks.active ? hooks.active.state(initial) : actual.useState(initial),
    useRef: (initial: unknown) => hooks.active ? hooks.active.ref(initial) : actual.useRef(initial),
    useEffect: (effect: () => void | (() => void), deps?: readonly unknown[]) => hooks.active ? hooks.active.effect(effect, deps) : actual.useEffect(effect, deps),
    useCallback: (callback: (...args: never[]) => unknown, deps: readonly unknown[]) => hooks.active ? callback : actual.useCallback(callback, deps) };
});
vi.mock("../src/renderer/src/WorkspaceDomScope", () => ({ useWorkspaceDomIds: () => (id: string) => id }));

class MergeHooks {
  private cursor = 0;
  private values = new Map<number, unknown>();
  private effects = new Map<number, { deps?: readonly unknown[]; cleanup?: void | (() => void) }>();
  private queued: Array<() => void> = [];
  state(initial: unknown) {
    const index = this.cursor++;
    if (!this.values.has(index)) this.values.set(index, typeof initial === "function" ? initial() : initial);
    return [this.values.get(index), (value: unknown) => this.values.set(index, typeof value === "function" ? value(this.values.get(index)) : value)];
  }
  ref(initial: unknown) {
    const index = this.cursor++;
    if (!this.values.has(index)) this.values.set(index, { current: initial });
    return this.values.get(index);
  }
  effect(effect: () => void | (() => void), deps?: readonly unknown[]) {
    const index = this.cursor++, before = this.effects.get(index);
    if (before?.deps && deps && before.deps.length === deps.length && deps.every((value, i) => Object.is(value, before.deps![i]))) return;
    this.queued.push(() => { if (typeof before?.cleanup === "function") before.cleanup(); this.effects.set(index, { deps, cleanup: effect() }); });
  }
  render(props: ComponentProps<typeof FullMergePanel>) {
    this.cursor = 0; hooks.active = this;
    let tree: ReactNode;
    try { tree = FullMergePanel(props); } finally { hooks.active = undefined; }
    for (const run of this.queued.splice(0)) run();
    return tree;
  }
}
type ElementProps = Record<string, unknown>;
function nodes(value: ReactNode): ReactElement<ElementProps>[] {
  if (Array.isArray(value)) return value.flatMap(nodes);
  if (!isValidElement(value)) return [];
  const element = value as ReactElement<ElementProps>;
  return [element, ...nodes(element.props.children as ReactNode)];
}
const flushPanel = async () => { for (let i = 0; i < 8; i++) await Promise.resolve(); };
const panelElement = (tree: ReactNode, type: string, matching: (props: ElementProps) => boolean = () => true) => {
  const element = nodes(tree).find(item => item.type === type && matching(item.props));
  expect(element, type).toBeDefined();
  return element!.props;
};
const clickPanel = (tree: ReactNode, label: string) => (panelElement(tree, "button", props => props.children === label).onClick as () => void)();

const operation: FullMergeProgress = { operationId: "operation", targetBrainId: "new", name: "Connected",
  state: "paused", filesDiscovered: 8, filesCopied: 3, copiedBytes: 3072, logicalBytes: 8192, uniqueBlobBytes: 2048,
  parents: [{ brainId: "one", name: "Parent One", generationSha256: "a".repeat(64), ancestry: [] },
    { brainId: "two", name: "Parent Two", generationSha256: "b".repeat(64), ancestry: [] }],
  reviewedSettings: { ...DEFAULT_CONFIG, idleCognition: false }, reviewedAccess: { credentials: "none", mcp: "disabled", toolPermissions: [] } };

const miniReview = { hardwareTier: "personal" as const, workingMemorySlots: 344, contextWindowTokens: 2048,
  suggestedStoragePoolBytes: 2 ** 30 };
const miniConfig = { ...DEFAULT_CONFIG, name: "Merged Mini", idleCognition: false, architectureChoice: "mini" as const,
  workingMemorySlots: 344, contextWindowTokens: 2048, memoryResidentItems: 128, storagePoolBytes: 2 ** 30,
  memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0, extendedWorkingMemory: false,
  systemRamMode: "manual" as const, systemRamSharePercent: 72 };
const manualRam: DeviceResourceSettings = { version: 1,
  allocations: [{ deviceId: "ram:system", enabled: true, mode: "manual", percent: 72, autoIncrease: true }],
  allowStorageSpill: false, autoIncreaseStorage: false, storageDirectories: [] };
const autoRam: DeviceResourceSettings = { ...manualRam, allocations: [{ deviceId: "ram:system",
  enabled: true, mode: "auto", percent: 65, autoIncrease: true }] };

describe("full merge settings and receipts", () => {
  it("waits for both saved Mini parents and preserves the exact merge geometry", () => {
    const parent = (id: string, tier: string, slots: number, context: number, pool: number, version = 8) => ({
      id, readiness: { state: "ready" }, config: { ...DEFAULT_CONFIG, architectureChoice: "mini", contextWindowTokens: context,
        storagePoolBytes: pool, nativeArchitecture: { architectureChoice: "mini", formatVersion: version, hardwareTier: tier,
          shape: { workingMemoryItems: slots } } }
    } as unknown as BrainDocument);
    const first = parent("one", "gpu", 143, 2048, 2 ** 29), second = parent("two", "personal", 201, 4096, 2 ** 30);
    expect(miniMergeReview([first, second])).toEqual({ hardwareTier: "gpu", workingMemorySlots: 344,
      contextWindowTokens: 2048, suggestedStoragePoolBytes: 3 * 2 ** 29 });
    expect(() => miniMergeReview([first, parent("two", "personal", 201, 4096, 1, 9)])).toThrow(/original Mini/);
    expect(() => miniMergeReview([first, first])).toThrow(/distinct/);

    const summaries = [first, second].map(({ id }) => ({ id, name: id, runtime: "adaptive-core", architectureChoice: "mini" } as BrainSummary));
    const api = { brain: { get: () => { throw new Error("SSR must not read a brain"); }, startFullMerge: () => undefined } } as unknown as OmniApi;
    const markup = renderToStaticMarkup(<FullMergePanel summaries={summaries} selectedParentIds={["one", "two"]} open api={api} />);
    expect(markup).toContain("Reading the selected Mini checkpoints");
    expect(markup).not.toContain("Hardware policy");
    expect(markup).not.toContain("Choose destination spill drives");
    expect(markup).not.toContain("Use first selected parent");
    expect(markup).toMatch(/<button type="submit"[^>]*disabled=""[^>]*>Create merged brain/);
  });

  it("shows the Mini RAM opt-in unchecked and strips grants from a chat merge draft", () => {
    const summaries = ["one", "two"].map(id => ({ id, name: id, runtime: "adaptive-core", architectureChoice: "mini" } as BrainSummary));
    const api = { brain: { startFullMerge: () => undefined, workspaceControls: { confirmMerge: () => undefined } } } as unknown as OmniApi;
    const chatReview: ChatMergeReview = { format: "omni-chat-merge-review", id: "review", operationId: "operation", brainId: "one",
      parents: summaries.map(({ id, name }) => ({ brainId: id, name, identitySha256: "a".repeat(64), configSha256: "b".repeat(64) })),
      summaries, config: { ...miniConfig, deviceResources: manualRam }, hardwareTier: "personal", expiresAt: "2026-12-03T00:00:00.000Z" };
    const markup = renderToStaticMarkup(<FullMergePanel summaries={summaries} selectedParentIds={["one", "two"]} open api={api} chatReview={chatReview} />);
    expect(markup).toMatch(/<input type="checkbox"(?![^>]*\bchecked=)[^>]*\/> Allow automatic RAM budget increases/);
    expect(markup).not.toContain("&quot;deviceResources&quot;");
  });

  it("builds the exact CPU-only RAM opt-in from the current RAM controls", () => {
    expect(miniMergeRamSettings(miniConfig)).toEqual(manualRam);
    expect(miniMergeRamSettings({ ...miniConfig, systemRamSharePercent: 90 })).toEqual({
      ...manualRam, allocations: [{ ...manualRam.allocations[0]!, percent: 90 }]
    });
    expect(miniMergeRamSettings({ ...miniConfig, systemRamMode: "auto", systemRamSharePercent: 0 })).toEqual(autoRam);
  });

  it("accepts only JSON RAM opt-ins matching the Mini destination RAM policy", () => {
    expect(reviewedMergeConfig(miniConfig, miniReview).deviceResources).toBeUndefined();
    expect(reviewedMergeConfig({ ...miniConfig, deviceResources: manualRam }, miniReview).deviceResources).toEqual(manualRam);
    expect(reviewedMergeConfig({ ...miniConfig, systemRamMode: "auto", systemRamSharePercent: 0, deviceResources: autoRam },
      miniReview).deviceResources).toEqual(autoRam);
    const row = manualRam.allocations[0]!;
    for (const deviceResources of [
      null,
      { ...manualRam, allocations: [] },
      { ...manualRam, allocations: [row, { ...row, deviceId: "gpu:test", enabled: false }] },
      { ...manualRam, allocations: [{ ...row, deviceId: "gpu:test" }] },
      { ...manualRam, allocations: [{ ...row, autoIncrease: false }] },
      { ...manualRam, allocations: [{ ...row, enabled: false }] },
      { ...manualRam, allocations: [{ ...row, percent: 73 }] },
      { ...manualRam, allocations: [{ ...row, mode: "auto" }] },
      { ...manualRam, allocations: [{ ...row, unreviewed: true }] },
      { ...manualRam, allowStorageSpill: true },
      { ...manualRam, autoIncreaseStorage: true },
      { ...manualRam, storageDirectories: ["/other-drive"] },
      { ...manualRam, regionalExecution: { enabled: false } }
    ]) expect(() => reviewedMergeConfig({ ...miniConfig, deviceResources }, miniReview)).toThrow(/RAM/);
    expect(() => reviewedMergeConfig({ ...miniConfig, workingMemorySlots: 345, deviceResources: manualRam }, miniReview)).toThrow(/saved capacities/);
  });

  it("accepts only the native-picked Mini spill paths with optional exact RAM opt-in", () => {
    const picked = { selectionId: "fresh-picker", directories: ["/Volumes/Cold A/Omni", "/Volumes/Cold B/Omni"] };
    const storage = { ...manualRam, allocations: [], allowStorageSpill: true, storageDirectories: picked.directories };
    const combined = { ...storage, allocations: manualRam.allocations };
    expect(reviewedMergeConfig({ ...miniConfig, deviceResources: storage }, miniReview, picked).deviceResources).toEqual(storage);
    expect(reviewedMergeConfig({ ...miniConfig, deviceResources: combined }, miniReview, picked).deviceResources).toEqual(combined);
    for (const deviceResources of [undefined, { ...storage, storageDirectories: ["/typed-drive"] },
      { ...storage, storageDirectories: [...picked.directories].reverse() }, { ...storage, allowStorageSpill: false },
      { ...storage, autoIncreaseStorage: true }, { ...combined, allocations: [{ ...manualRam.allocations[0]!, enabled: false }] }]) {
      expect(() => reviewedMergeConfig({ ...miniConfig, deviceResources }, miniReview, picked)).toThrow(/picker|RAM/i);
    }
    expect(() => reviewedMergeConfig({ ...miniConfig, deviceResources: storage }, miniReview)).toThrow(/picker/i);
    expect(() => reviewedMergeConfig({ ...miniConfig, memoryOffloadBytes: 1, deviceResources: storage }, miniReview, picked)).toThrow(/saved capacities/);
  });

  it("submits only drives picked for the current Mini review and bridge", async () => {
    const summaries = ["one", "two", "three"].map(id => ({ id, name: id, runtime: "adaptive-core", architectureChoice: "mini" } as BrainSummary));
    const get = vi.fn(async (id: string) => ({ id, readiness: { state: "ready" }, config: { ...miniConfig,
      nativeArchitecture: { architectureChoice: "mini", formatVersion: 8, hardwareTier: "personal", shape: { workingMemoryItems: 172 } } } } as unknown as BrainDocument));
    const startFullMerge = vi.fn(async (request: FullMergeStartRequest) => ({ ...operation, operationId: request.operationId }));
    let finishLate!: (selection: { selectionId: string; directories: string[] }) => void;
    const olderBridge = vi.fn(() => new Promise<{ selectionId: string; directories: string[] }>(resolve => { finishLate = resolve; }));
    const finalPick = { selectionId: "current-picker-id", directories: ["/Volumes/Current/Omni", "/Volumes/Other/Omni"] };
    const choose = vi.fn().mockResolvedValueOnce({ selectionId: "old-parents", directories: ["/old-parents"] })
      .mockResolvedValueOnce({ selectionId: "old-open", directories: ["/old-open"] }).mockResolvedValueOnce(finalPick);
    const bridge = (selectSpillPools: typeof choose | typeof olderBridge) => ({ brain: { get, startFullMerge }, catalog: { selectSpillPools } } as unknown as OmniApi);
    const panel = new MergeHooks(), onClose = vi.fn();
    let props = { summaries, selectedParentIds: ["one", "two"], open: true, onClose, api: bridge(olderBridge) };
    const ready = async () => { panel.render(props); await flushPanel(); return panel.render(props); };
    const picker = "Choose destination spill drives…";
    const config = (tree: ReactNode) => JSON.parse(panelElement(tree, "textarea", p => p.className === "full-merge-json").value as string);
    let tree = await ready();
    clickPanel(tree, picker);
    props = { ...props, api: bridge(choose) }; await ready();
    finishLate({ selectionId: "old-api", directories: ["/old-api"] }); await flushPanel();
    tree = panel.render(props); expect(config(tree).deviceResources).toBeUndefined();
    clickPanel(tree, picker); await flushPanel(); tree = panel.render(props);
    expect(config(tree).deviceResources).toEqual({ ...manualRam, allocations: [], allowStorageSpill: true, storageDirectories: ["/old-parents"] });

    props = { ...props, selectedParentIds: ["one", "three"] }; tree = await ready();
    expect(config(tree).deviceResources).toBeUndefined();
    clickPanel(tree, picker); await flushPanel(); tree = panel.render(props);
    expect(config(tree).deviceResources.storageDirectories).toEqual(["/old-open"]);
    clickPanel(tree, "Cancel"); props = { ...props, open: false }; panel.render(props);
    props = { ...props, open: true }; tree = await ready();
    expect(config(tree).deviceResources).toBeUndefined();

    clickPanel(tree, picker); await flushPanel(); tree = panel.render(props);
    expect(choose.mock.calls).toEqual([[], [], []]);
    const changeBox = (required: boolean) => (panelElement(tree, "input", p => p.type === "checkbox" && Boolean(p.required) === required)
      .onChange as (event: { target: { checked: boolean } }) => void)({ target: { checked: true } });
    changeBox(false); tree = panel.render(props);
    changeBox(true); tree = panel.render(props);
    (panelElement(tree, "form").onSubmit as (event: { preventDefault(): void }) => void)({ preventDefault() {} });
    await flushPanel();
    expect(startFullMerge).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ parentIds: ["one", "three"], spillPoolSelectionId: finalPick.selectionId,
      config: expect.objectContaining({ deviceResources: { ...autoRam, allowStorageSpill: true, storageDirectories: finalPick.directories },
        workingMemorySlots: 344, contextWindowTokens: 2048, memoryOffloadBytes: 0, contextOffloadBudgetBytes: 0, extendedWorkingMemory: false }) }));
  });

  it("reviews an original Mini and a disjoint already-merged Mini together", () => {
    const original = { id: "solo", readiness: { state: "ready" }, config: { ...DEFAULT_CONFIG,
      architectureChoice: "mini", contextWindowTokens: 4096, storagePoolBytes: 8192,
      nativeArchitecture: { formatVersion: 8, architectureChoice: "mini", hardwareTier: "workstation",
        shape: { workingMemoryItems: 128 } } } } as unknown as BrainDocument;
    const connected = { id: "connected", readiness: { state: "ready" }, config: { ...original.config,
      contextWindowTokens: 2048, workingMemorySlots: 320, storagePoolBytes: 16384,
      nativeArchitecture: { formatVersion: 9, architectureChoice: "mini", hardwareTier: "workstation",
        regions: [{ sourceId: "older-one" }, { sourceId: "older-two" }] } } } as unknown as BrainDocument;
    expect(miniMergeReview([connected, original])).toEqual({ hardwareTier: "workstation", workingMemorySlots: 448,
      contextWindowTokens: 2048, suggestedStoragePoolBytes: 24576, connectedParents: true, mixedParents: true });
    expect(() => miniMergeReview([connected, { ...original, id: "older-one" }])).toThrow(/share a retained region/i);
  });

  it("enables Best Pick only for pristine Ultra merge drafts and preserves explicit settings", () => {
    const api = { brain: { startFullMerge: () => { throw new Error("SSR must not create a model"); } } } as unknown as OmniApi;
    for (const architectureChoice of ["basic", "standard", "ultra"] as const) {
      const summaries = ["one", "two"].map(id => ({ id, name: id, runtime: "adaptive-core", architectureChoice } as BrainSummary));
      const markup = renderToStaticMarkup(<FullMergePanel summaries={summaries} selectedParentIds={["one", "two"]} open api={api} />);
      expect(markup).toContain(`&quot;bestWorkEnabled&quot;: ${architectureChoice === "ultra"}`);
    }
    const draft = { ...DEFAULT_CONFIG, name: "User name", idleCognition: false };
    const inferred = mergeBestWorkDefault(draft, "ultra");
    expect(inferred.bestWorkEnabled).toBe(true);
    expect(inferred.name).toBe("User name");
    expect(draft.bestWorkEnabled).toBe(false);
    expect(mergeBestWorkDefault(inferred, "ultra")).toBe(inferred);
    expect(mergeBestWorkDefault(draft, "ultra", true)).toBe(draft);
    expect(mergeBestWorkDefault({ ...draft, bestWorkEnabled: false }, "ultra", true).bestWorkEnabled).toBe(false);
    expect(mergeBestWorkDefault(inferred, "standard", true).bestWorkEnabled).toBe(true);
  });

  it("labels selected architecture and rejects mixed parents in the existing panel", () => {
    const api = { brain: { startFullMerge: () => { throw new Error("SSR must not create a model"); } } } as unknown as OmniApi;
    for (const architectureChoice of ["basic", "standard", "ultra"] as const) {
      const summaries = ["one", "two"].map(id => ({ id, name: `Parent ${id}`, runtime: "adaptive-core", architectureChoice } as BrainSummary));
      const markup = renderToStaticMarkup(<FullMergePanel summaries={summaries} selectedParentIds={["one", "two"]} open api={api} />);
      expect(markup).toContain(`Parent one · ${architectureChoice[0]!.toUpperCase() + architectureChoice.slice(1)}`);
      expect(markup.includes("Hardware policy")).toBe(architectureChoice !== "ultra");
      expect(markup).not.toContain("Allow automatic RAM budget increases");
      const mixed = renderToStaticMarkup(<FullMergePanel summaries={[summaries[0]!, { ...summaries[1]!, architectureChoice: architectureChoice === "basic" ? "standard" : "basic" }]}
        selectedParentIds={["one", "two"]} open api={api} />);
      expect(mixed).toContain("same architecture");
      expect(mixed).toContain('role="alert"');
    }
  });

  it("shows safe-boundary controls and exact snapshot counts without calling the file count whole-merge completion", () => {
    const markup = renderToStaticMarkup(<FullMergeReceipt operation={operation} onCommand={() => undefined} />);
    expect(markup).toContain("Resume same merge"); expect(markup).toContain("Stop &amp; discard");
    expect(markup).toContain("3 of 8 snapshot files"); expect(markup).toContain("Reviewed settings and receipt");
    expect(markup).toContain("Parent One + Parent Two"); expect(markup).not.toContain("100%");
    const complete = renderToStaticMarkup(<FullMergeReceipt operation={{ ...operation, state: "complete" }} onCommand={() => undefined} onOpen={() => undefined} />);
    expect(complete).toContain("Open merged instance"); expect(complete).not.toContain("Stop &amp; discard");
    const stopped = renderToStaticMarkup(<FullMergeReceipt operation={{ ...operation, state: "cancelled" }} onCommand={() => undefined} />);
    expect(stopped).toContain("Stopped — incomplete output removed"); expect(stopped).not.toContain("Resume same merge");
    const preparing = renderToStaticMarkup(<FullMergeReceipt operation={{ ...operation, state: "preparing", filesCopied: 0, filesDiscovered: 0 }} onCommand={() => undefined} />);
    expect(preparing).toContain("Parent inventory has not finished yet."); expect(preparing).not.toContain("0 of 0");
  });
  it("refuses preview generation without a live bridge and keeps the parents-preserved contract visible", () => {
    const markup = renderToStaticMarkup(<FullMergePanel summaries={[]} initialOperations={[operation]} />);
    expect(markup).toContain("Full merging requires the desktop native runtime.");
    expect(markup).toContain("Parent instances are preserved."); expect(markup).toContain("aria-labelledby=\"full-merge-heading\"");
    expect(markup).not.toContain("Review a new merge");
    expect(renderToStaticMarkup(<FullMergePanel summaries={[]} />)).toBe("");
  });

  it("goes directly from Home's selected parents to settings and explicit access confirmation", () => {
    const summaries = ["one", "two"].map(id => ({ id, name: `Parent ${id}`, runtime: "adaptive-core" } as BrainSummary));
    const api = { brain: { startFullMerge: () => { throw new Error("SSR must not start a merge"); } } } as unknown as OmniApi;
    const markup = renderToStaticMarkup(<FullMergePanel summaries={summaries} selectedParentIds={["one", "two"]} open api={api} />);
    expect(markup).toContain("Merge selected brains"); expect(markup).toContain("Selected parents");
    expect(markup).toContain("Parent one"); expect(markup).toContain("Parent two");
    expect(markup).toContain("Create merged brain"); expect(markup).toContain("I confirm these settings and access choices");
    expect(markup).toContain("Tools start Off."); expect(markup).toContain("parent grants and approvals are not inherited");
    expect(markup).not.toContain("Review a new merge"); expect(markup).not.toContain("Maximum extra candidates");
    expect(markup).not.toContain("Recursive improvement"); expect(markup).not.toContain("Best Work inference");
    const stale = renderToStaticMarkup(<FullMergePanel summaries={summaries} selectedParentIds={["one", "removed"]} open api={api} />);
    expect(stale).toContain("A selected parent is no longer available.");
    const duplicate = renderToStaticMarkup(<FullMergePanel summaries={summaries} selectedParentIds={["one", "one"]} open api={api} />);
    expect(duplicate).toContain("Choose each parent only once.");
  });

  it("binds acknowledgement to parents, configuration, access, picker authority and review context", () => {
    const value = { parentIds: ["one", "two"], config: { ...DEFAULT_CONFIG, idleCognition: false }, settingsText: "applied settings",
      hardwareTier: "personal" as const, permissions: { "system.files": "off" as const }, spillSelectionId: "chosen-drives", contextVersion: 1 };
    const acknowledged = fullMergeReviewKey(value);
    for (const changed of [
      { ...value, parentIds: ["one", "other"] }, { ...value, config: { ...value.config, name: "Changed" } },
      { ...value, settingsText: "unapplied edit" }, { ...value, permissions: { "system.files": "full" as const } },
      { ...value, spillSelectionId: "new-native-picker" }, { ...value, contextVersion: 2 }
    ]) expect(fullMergeReviewKey(changed)).not.toBe(acknowledged);
  });
  it("validates complete capacity review without treating a parent's fixed neural shape as a new merged architecture", () => {
    expect(reviewedMergeConfig({ ...DEFAULT_CONFIG, name: " Reviewed ", idleCognition: false }).name).toBe("Reviewed");
    expect(() => reviewedMergeConfig({ ...DEFAULT_CONFIG, idleCognition: false, contextWindowTokens: 1 })).toThrow("capacities");
    expect(() => reviewedMergeConfig({ ...DEFAULT_CONFIG, idleCognition: false, nativeArchitecture: {} })).toThrow("Parent neural architecture");
    expect(() => reviewedMergeConfig(DEFAULT_CONFIG)).toThrow("Active mode");
  });
});
