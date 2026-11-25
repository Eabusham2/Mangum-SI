import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { afterEach, expect, it, vi } from "vitest";
import { FirstBrainGuide } from "../src/renderer/src/FirstBrainGuide";
import { FIRST_BRAIN_GUIDE_KEY, finishFirstBrainGuide, firstBrainGuideCards, firstGuideCardForStep, guideDelay, shouldOfferFirstBrainGuide } from "../src/renderer/src/firstBrainGuideState";

type HookOwner = { cursor: number; values: Map<number, unknown>; effects: Array<() => void | (() => void)> };
const hooks = vi.hoisted(() => ({ owner: undefined as HookOwner | undefined }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual,
    useId: () => hooks.owner ? "first-guide-test" : actual.useId(),
    useState: (initial: unknown) => {
      const owner = hooks.owner;
      if (!owner) return actual.useState(initial);
      const index = owner.cursor++;
      if (!owner.values.has(index)) owner.values.set(index, typeof initial === "function" ? initial() : initial);
      return [owner.values.get(index), (value: unknown) => owner.values.set(index,
        typeof value === "function" ? value(owner.values.get(index)) : value)];
    },
    useEffect: (effect: () => void | (() => void), dependencies: readonly unknown[]) => {
      if (hooks.owner) hooks.owner.effects.push(effect); else actual.useEffect(effect, dependencies);
    }
  };
});
afterEach(() => { hooks.owner = undefined; vi.useRealTimers(); vi.unstubAllGlobals(); });
function nodes(value: ReactNode): ReactElement<Record<string, any>>[] {
  if (Array.isArray(value)) return value.flatMap(nodes);
  if (!isValidElement(value)) return [];
  const element = value as ReactElement<Record<string, any>>;
  return [element, ...nodes(element.props.children)];
}
function fixture(step = 0, disabled = false) {
  vi.useFakeTimers();
  vi.stubGlobal("window", { setTimeout, clearTimeout });
  const owner: HookOwner = { cursor: 0, values: new Map(), effects: [] };
  const onStepChange = vi.fn(), onDismiss = vi.fn();
  let cleanup: Array<() => void> = [];
  return { owner, onStepChange, onDismiss,
    render() {
      cleanup.forEach(fn => fn()); cleanup = [];
      owner.cursor = 0; owner.effects = []; hooks.owner = owner;
      const tree = FirstBrainGuide({ step, disabled, onStepChange, onDismiss }); hooks.owner = undefined;
      cleanup = owner.effects.map(effect => effect()).filter((value): value is () => void => typeof value === "function");
      return nodes(tree);
    },
    unmount() { cleanup.forEach(fn => fn()); cleanup = []; }
  };
}
it("covers every real setup step and explains resources without promising extra RAM or intelligence", () => {
  expect([...new Set(firstBrainGuideCards.map(card => card.step))]).toEqual([0, 1, 2, 3]);
  const copy = firstBrainGuideCards.map(card => card.body).join(" ");
  for (const text of ["Auto", "Context", "RAM", "VRAM", "unified", "spill", "Full Authority", "add-ons", "Downloading is not training", "Only your Create click"]) expect(copy).toContain(text);
  expect(firstGuideCardForStep(2)).toBe(2);
  expect(guideDelay("paused")).toBeUndefined();
  expect(guideDelay("play")! / guideDelay("fast")!).toBe(4);
});
it("stores only a versioned completion marker and handles unavailable browser storage", () => {
  const store = new Map<string, string>();
  const storage = { getItem: (key: string) => store.get(key) ?? null, setItem: (key: string, value: string) => { store.set(key, value); } };
  expect(shouldOfferFirstBrainGuide(storage)).toBe(true);
  finishFirstBrainGuide(storage);
  expect([...store.entries()]).toEqual([[FIRST_BRAIN_GUIDE_KEY, "done"]]);
  expect(shouldOfferFirstBrainGuide(storage)).toBe(false);
  expect(shouldOfferFirstBrainGuide({ getItem() { throw new Error("blocked"); } })).toBe(true);
  expect(() => finishFirstBrainGuide({ setItem() { throw new Error("quota"); } })).not.toThrow();
});
it("renders a compact guide with Fast play and Skip for every wizard step", () => {
  for (let step = 0; step < 4; step++) {
    const html = renderToStaticMarkup(<FirstBrainGuide step={step} onStepChange={() => undefined} onDismiss={() => undefined} />);
    expect(html).toContain("Fast play"); expect(html).toContain("Skip guide");
    expect(html).toContain(firstBrainGuideCards[firstGuideCardForStep(step)]!.title.replaceAll("&", "&amp;"));
  }
});
it("Fast play advances explanation and visible setup step, never submits a build", () => {
  const value = fixture();
  value.render().find(node => node.type === "button" && node.props.children === "Fast play · 4×")!.props.onClick();
  value.render(); vi.advanceTimersByTime(1_799); expect(value.onStepChange).not.toHaveBeenCalled();
  vi.advanceTimersByTime(1); expect(value.onStepChange).toHaveBeenCalledExactlyOnceWith(1);
  expect(value.onDismiss).not.toHaveBeenCalled(); value.unmount();
});
it("Pause stops fast playback and unmount clears the owned timer", () => {
  const value = fixture();
  value.render().find(node => node.props.children === "Fast play · 4×")!.props.onClick();
  value.render().find(node => node.type === "button" && node.props.children === "Pause")!.props.onClick();
  value.render(); vi.advanceTimersByTime(20_000); expect(value.onStepChange).not.toHaveBeenCalled();
  value.render().find(node => node.props.children === "Fast play · 4×")!.props.onClick();
  value.render(); value.unmount(); vi.advanceTimersByTime(20_000); expect(value.onStepChange).not.toHaveBeenCalled();
});
it("owned downloads/building pause guidance, while Skip remains available", () => {
  const value = fixture(2, true); value.owner.values.set(1, "fast");
  const tree = value.render(); vi.advanceTimersByTime(20_000);
  expect(value.onStepChange).not.toHaveBeenCalled();
  tree.find(node => node.props.children === "Skip guide")!.props.onClick();
  expect(value.onDismiss).toHaveBeenCalledOnce(); value.unmount();
});
it("Fast play ends at the final review tip with no automatic finish or Create", () => {
  const value = fixture(3); value.owner.values.set(0, 6); value.owner.values.set(1, "fast");
  value.render(); vi.advanceTimersByTime(1_800);
  expect(value.owner.values.get(0)).toBe(7); expect(value.owner.values.get(1)).toBe("paused");
  expect(value.onStepChange).toHaveBeenCalledExactlyOnceWith(3); expect(value.onDismiss).not.toHaveBeenCalled();
  const tree = value.render();
  expect(tree.find(node => node.props.children === "Fast play · 4×")!.props.disabled).toBe(true);
  vi.advanceTimersByTime(20_000); expect(value.onStepChange).toHaveBeenCalledOnce(); value.unmount();
});
it("mounts the real guide and source selector without giving tutorial playback create authority", () => {
  const app = readFileSync("src/renderer/src/App.tsx", "utf8");
  expect(app).toContain("<FirstBrainGuide step={step} onStepChange={setStep}");
  expect(app).toContain("<InitialLearningMaterials"); expect(app).toContain("sourceOperationsBusy || building");
  const tutorial = readFileSync("src/renderer/src/FirstBrainGuide.tsx", "utf8");
  expect(tutorial).not.toMatch(/window\.omni|onCreate|\.attach\(|\.submit\(/);
});
