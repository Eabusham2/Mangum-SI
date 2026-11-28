import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { FullMergePanel, FullMergeReceipt, fullMergeReviewKey, mergeBestWorkDefault, reviewedMergeConfig } from "../src/renderer/src/FullMergePanel";
import { DEFAULT_CONFIG, type BrainSummary, type OmniApi } from "../src/shared/types";
import type { FullMergeProgress } from "../src/shared/fullMerge";
import { miniMergeReview } from "../src/renderer/src/miniMergeReview";
import type { BrainDocument } from "../src/shared/types";

const operation: FullMergeProgress = { operationId: "operation", targetBrainId: "new", name: "Connected",
  state: "paused", filesDiscovered: 8, filesCopied: 3, copiedBytes: 3072, logicalBytes: 8192, uniqueBlobBytes: 2048,
  parents: [{ brainId: "one", name: "Parent One", generationSha256: "a".repeat(64), ancestry: [] },
    { brainId: "two", name: "Parent Two", generationSha256: "b".repeat(64), ancestry: [] }],
  reviewedSettings: { ...DEFAULT_CONFIG, idleCognition: false }, reviewedAccess: { credentials: "none", mcp: "disabled", toolPermissions: [] } };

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
