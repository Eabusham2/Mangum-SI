/** Inert import/lifecycle boundaries only; never opens or mutates saved brains. */
import { describe, expect, it } from "vitest";
import type { InstanceLifecycleState } from "../src/shared/instanceLifecycle";
import { importBrainWithOptionalReplacement } from "../src/renderer/src/brainImportReplacement";

const target = { id: "existing-ai", name: "Existing AI" };
const imported = { id: "imported-ai", name: "Imported AI" };
const unloaded = (overrides: Partial<InstanceLifecycleState> = {}): InstanceLifecycleState => ({
  brainId: target.id, phase: "unloaded", autoLoad: false, revision: 1,
  updatedAt: "2026-12-05T12:00:00.000Z", learnedRuntimeResident: false,
  pausedJobIds: [], reconnect: [], ...overrides
});

describe("native import followed by optional confirmed replacement", () => {
  it("keeps ordinary imports independent of replacement/lifecycle services", async () => {
    expect(await importBrainWithOptionalReplacement(async () => imported)).toEqual({ document: imported });
    expect(await importBrainWithOptionalReplacement(async () => null)).toEqual({ document: null });
    expect(await importBrainWithOptionalReplacement(async () => undefined)).toEqual({ document: null });
  });

  it("offers replacement only after the new archive import has fully succeeded", async () => {
    const events: string[] = [];
    let finishImport!: (value: typeof imported) => void;
    let markImportStarted!: () => void;
    const importStarted = new Promise<void>(resolve => { markImportStarted = resolve; });
    const importResult = new Promise<typeof imported>(resolve => { finishImport = resolve; });
    const operation = importBrainWithOptionalReplacement(async () => {
      events.push("validating-and-importing"); markImportStarted(); return importResult;
    }, {
      target, lifecycle: async id => { expect(id).toBe(target.id); events.push("lifecycle"); return unloaded(); },
      onReplaceImported: (document, selected) => {
        expect(document).toEqual(imported); expect(selected).toEqual(target); events.push("offer-confirmation");
      }
    });
    await importStarted;
    expect(events).toEqual(["lifecycle", "validating-and-importing"]);
    finishImport(imported);
    expect(await operation).toEqual({ document: imported });
    expect(events).toEqual(["lifecycle", "validating-and-importing", "lifecycle", "offer-confirmation"]);
  });

  it("leaves the selected identity untouched when validation fails or file selection is cancelled", async () => {
    const saved = new Map([[target.id, "original learned state"]]);
    const options = { target, lifecycle: async () => unloaded(), onReplaceImported: () => { saved.delete(target.id); } };
    await expect(importBrainWithOptionalReplacement(async () => { throw new Error("Invalid archive checksum"); }, options))
      .rejects.toThrow("Invalid archive checksum");
    expect(saved.get(target.id)).toBe("original learned state");
    expect(await importBrainWithOptionalReplacement(async () => null, options)).toEqual({ document: null });
    expect(saved.get(target.id)).toBe("original learned state");
  });

  it.each([
    ["loaded", { phase: "loaded", learnedRuntimeResident: true }],
    ["loading", { phase: "loading" }],
    ["suspended", { phase: "suspended" }],
    ["resident despite phase", { learnedRuntimeResident: true }],
    ["saved turn", { resume: { checkpointId: "c", turnId: "t", inputSha256: "s", lastStreamSequence: 0,
      sampledTokens: 1, publishedTokens: 0, phase: "native-text-token-boundary", exactSupportedResume: true } }],
    ["paused job", { pausedJobIds: ["job"] }],
    ["boundary wait", { waitingFor: { kind: "checkpoint", label: "Saving" } }],
    ["inherited work", { inheritedExecutions: { format: "omni-connected-execution-queue", pending: 1,
      rootMutationHeld: false, activeExecutionId: null, minimumContextTokens: 1, entries: [] } }],
    ["held inherited writer", { inheritedExecutions: { format: "omni-connected-execution-queue", pending: 0,
      rootMutationHeld: true, activeExecutionId: null, minimumContextTokens: 1, entries: [] } }],
    ["active inherited execution", { inheritedExecutions: { format: "omni-connected-execution-queue", pending: 0,
      rootMutationHeld: false, activeExecutionId: "still-active", minimumContextTokens: 1, entries: [] } }],
    ["explicit resume", { explicitResumeRequired: true }],
    ["lifecycle error", { error: { code: "fixture-error", message: "No idle observation", recoverable: true } }],
    ["another identity", { brainId: "different-ai" }]
  ] satisfies Array<[string, Partial<InstanceLifecycleState>]>)("refuses a %s target before even starting an import", async (_reason, state) => {
    let importedCount = 0, offeredCount = 0;
    await expect(importBrainWithOptionalReplacement(async () => { importedCount += 1; return imported; }, {
      target, lifecycle: async () => unloaded(state), onReplaceImported: () => { offeredCount += 1; }
    })).rejects.toThrow(/unloaded|idle/);
    expect(importedCount).toBe(0); expect(offeredCount).toBe(0);
  });

  it("refuses an open target and missing lifecycle/confirmation integration without importing", async () => {
    let importedCount = 0;
    const runImport = async () => { importedCount += 1; return imported; };
    await expect(importBrainWithOptionalReplacement(runImport, { target, activeBrainId: target.id,
      lifecycle: async () => unloaded(), onReplaceImported: () => {} })).rejects.toThrow(/open|active/);
    await expect(importBrainWithOptionalReplacement(runImport, { target })).rejects.toThrow(/lifecycle|confirmation/);
    expect(importedCount).toBe(0);
  });

  it("keeps the imported copy and original when the target becomes busy during import", async () => {
    const saved = new Map([[target.id, "original learned state"]]);
    let reads = 0, offeredCount = 0;
    const result = await importBrainWithOptionalReplacement(async () => { saved.set(imported.id, "validated imported state"); return imported; }, {
      target, lifecycle: async () => unloaded(++reads === 1 ? {} : { phase: "loaded", learnedRuntimeResident: true }),
      onReplaceImported: () => { offeredCount += 1; }
    });
    expect(result.document).toEqual(imported); expect(result.warning).toMatch(/kept|unchanged/);
    expect([...saved.entries()]).toEqual([["existing-ai", "original learned state"], ["imported-ai", "validated imported state"]]);
    expect(offeredCount).toBe(0);
  });

  it("does not offer deletion if the import unexpectedly returns the selected identity", async () => {
    let offeredCount = 0;
    const result = await importBrainWithOptionalReplacement(async () => target, {
      target, lifecycle: async () => unloaded(), onReplaceImported: () => { offeredCount += 1; }
    });
    expect(result.warning).toMatch(/new identity/); expect(offeredCount).toBe(0);
  });

  it("reports a failed confirmation handoff as a replacement warning without undoing the import", async () => {
    const result = await importBrainWithOptionalReplacement(async () => imported, {
      target, lifecycle: async () => unloaded(), onReplaceImported: () => { throw new Error("Confirmation already open"); }
    });
    expect(result.document).toEqual(imported); expect(result.warning).toContain("Confirmation already open");
    expect(result.warning).toMatch(/kept|unchanged/);
  });
});
