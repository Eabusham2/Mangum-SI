import React from "react";
import { readFileSync } from "node:fs";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { retainedContextSelection } from "../src/renderer/src/retainedContextSelection";
import { ContextCapacitySlider } from "../src/renderer/src/ContextCapacitySlider";
import type { InstanceLifecycleState } from "../src/shared/instanceLifecycle";

/** Presentation metadata only; no brain, Source, checkpoint or fit fixture. */
const state = (minimumContextTokens: number | undefined, phase: InstanceLifecycleState["phase"] = "suspended") => ({
  brainId: "display-owner", phase, minimumContextTokens
});
const input = { brainId: "display-owner", baselineTokens: 2048, mode: "manual" as const, manualDraft: "8192", selectedTokens: 8192 };

describe("retained context selection presentation", () => {
  it("raises only the slider bound to the actual occupied minimum, not the authored draft", () => {
    const draft = "1024";
    const result = retainedContextSelection({ ...input, lifecycle: state(6000), manualDraft: draft, selectedTokens: 1024 });
    expect(result).toMatchObject({ known: true, occupiedTokens: 6000, minimumTokens: 6000, blocked: true });
    expect(result.draftError).toMatch(/6,000.*retained execution needs 6,000/);
    expect(draft).toBe("1024");
    const html = renderToStaticMarkup(<ContextCapacitySlider scopeKey="display" pending={false}
      minimum={result.minimumTokens!} maximum={10_000} value={draft} onChange={() => { throw new Error("SSR must not change the draft"); }} ariaLabel="Context" />);
    expect(html).toContain('min="6000"');
    expect(html).toContain('value="6000"');
    expect(draft).toBe("1024");
  });

  it("keeps a known empty retained frontier distinct from an unknown one", () => {
    const empty = retainedContextSelection({ ...input, lifecycle: state(0) });
    expect(empty).toMatchObject({ known: true, occupiedTokens: 0, minimumTokens: 2048, blocked: false });
    const unknown = retainedContextSelection({ ...input, lifecycle: state(undefined) });
    expect(unknown).toMatchObject({ known: false, blocked: true });
    expect(unknown.minimumTokens).toBeUndefined();
    expect(unknown.error).toMatch(/No context reduction is assumed safe/);
  });

  it("does not use another identity, a transition, or malformed measurements as fit evidence", () => {
    for (const lifecycle of [undefined, { ...state(0), brainId: "another-owner" }, state(0, "loading"),
      state(0, "suspending"), state(-1), state(NaN), state(Infinity), state(0.5), state(Number.MAX_SAFE_INTEGER + 1)]) {
      const result = retainedContextSelection({ ...input, lifecycle });
      expect(result.known).toBe(false);
      expect(result.blocked).toBe(true);
    }
  });

  it("updates bounds after a newly observed pause or reset without mutating the text", () => {
    const draft = "5000";
    const paused = retainedContextSelection({ ...input, lifecycle: state(6000), manualDraft: draft, selectedTokens: 5000 });
    const reset = retainedContextSelection({ ...input, lifecycle: state(0, "loaded"), manualDraft: draft, selectedTokens: 5000 });
    expect(paused.minimumTokens).toBe(6000); expect(paused.blocked).toBe(true);
    expect(reset.minimumTokens).toBe(2048); expect(reset.blocked).toBe(false);
    expect(draft).toBe("5000");
  });

  it("checks the selected Auto/Extended plan even when their manual draft is hidden", () => {
    for (const mode of ["auto", "extended"] as const) {
      const result = retainedContextSelection({ ...input, lifecycle: state(9000), mode, manualDraft: "invalid", selectedTokens: 8192 });
      expect(result.draftError).toBeUndefined();
      expect(result.selectionError).toMatch(/9,000/);
      expect(result.blocked).toBe(true);
    }
    for (const draft of ["", "0", "-1", "1.5", "1e4", "9007199254740992"]) {
      expect(retainedContextSelection({ ...input, lifecycle: state(0), manualDraft: draft }).draftError).toBeDefined();
    }
  });

  it("disables the slider for unknown independent bounds despite a reported physical maximum", () => {
    const html = renderToStaticMarkup(<ContextCapacitySlider scopeKey="display" pending={false}
      disabled minimum={2048} maximum={16_384} value="8192" onChange={() => {}} ariaLabel="Context" />);
    expect(html).toContain('disabled=""');
    expect(html).toContain('aria-valuetext="Capacity unavailable"');
  });

  it("does not allow selection when the occupied frontier exceeds the physical maximum", () => {
    const result = retainedContextSelection({ ...input, lifecycle: state(12_000) });
    const html = renderToStaticMarkup(<ContextCapacitySlider scopeKey="display" pending={false}
      minimum={result.minimumTokens!} maximum={8192} value="8192" onChange={() => {}} ariaLabel="Context" />);
    expect(html).toContain('disabled=""');
    expect(result.blocked).toBe(true);
  });

  it("wires current lifecycle bounds to settings validation without replacing the Main guard", () => {
    const app = readFileSync(new URL("../src/renderer/src/App.tsx", import.meta.url), "utf8");
    const settings = app.slice(app.indexOf("function DeviceRuntimeWorkspace("), app.indexOf("function DeviceRuntimeWorkspace(") + 48_000);
    expect(settings).toContain("lifecycle: instanceState");
    expect(settings).toContain("minimum={retainedContext.minimumTokens");
    expect(settings).toContain("disabled={ramReviewActive || !retainedContext.known}");
    expect(settings).toContain("storageBudgetEditing || retainedContext.blocked || foregroundTurnActive");
    expect(settings).toContain("disabled={saveBlocked}");
    const main = readFileSync(new URL("../src/main/brainService.ts", import.meta.url), "utf8");
    expect(main).toContain("config.contextWindowTokens < native.minimumContextTokens");
  });
});
