/** Inert React/API contracts only: no desktop, provider, worker or neural work. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { readFileSync } from "node:fs";
import { afterEach, describe, expect, it, vi } from "vitest";
import { LearningWorkspace } from "../src/renderer/src/LearningWorkspace";
import { EvolutionWorkspace } from "../src/renderer/src/EvolutionWorkspace";
import { buildConnectedMiniEvolutionStartRequest } from "../src/renderer/src/evolutionView";
import { UniversalSourcePicker } from "../src/renderer/src/UniversalSourcePicker";
import { InitialLearningMaterials } from "../src/renderer/src/InitialLearningMaterials";
import type { StarterMaterialsApi } from "../src/shared/starterMaterials";
import type { BrainDocument, DatasetManifest } from "../src/shared/types";
import type { LearningTask } from "../src/shared/learning";

const bridge = vi.hoisted(() => ({ current: undefined as undefined | { cursor: number; values: Map<number, unknown> } }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual, useState: (initial: unknown) => {
    const owner = bridge.current; if (!owner) return actual.useState(initial);
    const index = owner.cursor++; if (!owner.values.has(index)) owner.values.set(index, typeof initial === "function" ? (initial as () => unknown)() : initial);
    return [owner.values.get(index), (next: unknown) => owner.values.set(index, typeof next === "function" ? (next as (old: unknown) => unknown)(owner.values.get(index)) : next)];
  }, useRef: (initial: unknown) => {
    const owner = bridge.current; if (!owner) return actual.useRef(initial);
    const index = owner.cursor++; if (!owner.values.has(index)) owner.values.set(index, { current: initial }); return owner.values.get(index);
  }, useEffect: (effect: () => void, deps: readonly unknown[]) => bridge.current ? undefined : actual.useEffect(effect, deps),
  useId: () => bridge.current ? "inert-learning-heading" : actual.useId() };
});
afterEach(() => { bridge.current = undefined; vi.unstubAllGlobals(); });
function nodes(value: ReactNode): ReactElement<Record<string, any>>[] {
  if (Array.isArray(value)) return value.flatMap(nodes);
  if (!isValidElement(value)) return [];
  const element = value as ReactElement<Record<string, any>>;
  return [element, ...nodes(element.props.children)];
}
const brain = { id: "one", config: { recursiveImprovement: true }, toolPermissions: [{ toolId: "source.self-modify", level: "ask" }] } as BrainDocument;

describe("one Training & Evolution surface", () => {
  it("offers a single packed router append with literal text or actual retained replay", () => {
    expect(buildConnectedMiniEvolutionStartRequest("one", " append ", " facts ", 0, 0, 8)).toEqual({
      brainId: "one", objective: "append", recursive: false, candidateKind: "architecture",
      architectureChange: { mutation: "grow-router", addNeurons: 8 }, texts: ["facts"]
    });
    expect(buildConnectedMiniEvolutionStartRequest("one", "append", "", 0, 0, 8)).toMatchObject({ latentReplay: true });
    expect(() => buildConnectedMiniEvolutionStartRequest("one", "append", "", 1, 0, 8)).toThrow("Choose one native growth option");
  });

  it("renders one universal source form and no duplicate evolution goal/kind/recursive controls", () => {
    vi.stubGlobal("window", {});
    const html = renderToStaticMarkup(<LearningWorkspace brainId="one" embedded
      runtimeStatus={<section aria-label="Dataset progress">Saved progress</section>}
      renderImprovement={objective => <EvolutionWorkspace brain={brain} objective={objective} embedded onOpenPermissions={() => {}} onToast={() => {}} />} />);
    expect(html.match(/class="surface learning-workspace__form"/g)).toHaveLength(1);
    expect(html).toContain('aria-label="Add source"'); expect(html).toContain("Files &amp; media"); expect(html).toContain("Folder");
    expect(html.match(/Instructions or improvement goal/g)).toHaveLength(1);
    for (const removed of ["What may change", "Reassess recursively", "Max candidates", "Improvement objective", "Encoded source ledger"])
      expect(html).not.toContain(removed);
    expect(html).toContain("Saved progress"); expect(html).toContain("Runs &amp; candidate lineage");
    expect(html).toContain("Evaluation data"); expect(html).toContain("Start improvement run");
    expect(html).toContain("No tasks yet"); expect(html).toContain("available in the desktop app");
  });

  it("shares the exact edited goal and submits full text, manifest identity and URLs through the real component handler", async () => {
    vi.stubGlobal("requestAnimationFrame", () => 0);
    const manifest = { id: "host-owned-manifest", roots: ["/selected/material"], discoveredFiles: 3001, discoveredBytes: 900000000 } as DatasetManifest;
    const saved: LearningTask = { format: "omni-learning-task", version: 1, id: "learning-job", brainId: "one", requestId: "fixture",
      requestSha256: "fixture-only", kind: "specific-learn", revision: 1, createdAt: "2026-10-20T00:00:00Z", updatedAt: "2026-10-20T00:00:00Z",
      policy: { revision: 1, sha256: "fixture-only", constraints: {}, instructions: "", changedAt: "2026-10-20T00:00:00Z", changedBy: "user" },
      state: "queued", phase: "queued", label: "Queued", epochs: 1, pendingQuestions: [], sources: [], traversalComplete: false };
    const api = { start: vi.fn(async () => saved) } as never;
    const data = { preview: vi.fn(async () => manifest), cancelPreview: vi.fn(), onPreviewProgress: vi.fn(() => () => {}) } as never;
    const improvement = vi.fn(() => null), owner = { cursor: 0, values: new Map<number, unknown>() };
    const render = () => {
      owner.cursor = 0; bridge.current = owner;
      try { const outer = LearningWorkspace({ brainId: "one", api, data, embedded: true, renderImprovement: improvement });
        return (outer.type as (props: typeof outer.props) => ReactNode)(outer.props);
      } finally { bridge.current = undefined; }
    };
    let tree = render();
    const sourceText = "A full ordinary experience. ".repeat(1000), goal = "Improve recall of this experience";
    const textareas = nodes(tree).filter(node => node.type === "textarea");
    textareas[0]!.props.onChange({ target: { value: sourceText } });
    textareas[1]!.props.onChange({ target: { value: "https://docs.example.com/one\nhttps://docs.example.com/two" } });
    textareas[2]!.props.onChange({ target: { value: goal } });
    tree = render(); expect(improvement).toHaveBeenLastCalledWith(goal);
    nodes(tree).find(node => node.type === UniversalSourcePicker)!.props.onSelect("folder");
    await Promise.resolve(); await Promise.resolve();
    expect((data as any).preview).toHaveBeenCalledWith(expect.objectContaining({ brainId: "one", selection: "folder", policy: "pretrain" }));
    tree = render(); nodes(tree).find(node => node.type === "form")!.props.onSubmit({ preventDefault() {} });
    await Promise.resolve(); await Promise.resolve();
    expect((api as any).start).toHaveBeenCalledOnce();
    expect((api as any).start).toHaveBeenCalledWith(expect.objectContaining({ brainId: "one", instructions: goal, inputs: [
      { kind: "text", text: sourceText }, { kind: "dataset", manifestId: manifest.id },
      { kind: "web", url: "https://docs.example.com/one", followLinks: true, followExternalLinks: false, respectRobots: true },
      { kind: "web", url: "https://docs.example.com/two", followLinks: true, followExternalLinks: false, respectRobots: true }
    ] }));
    expect(JSON.stringify((api as any).start.mock.calls[0])).not.toContain("/selected/material");
    render(); expect(improvement).toHaveBeenLastCalledWith(goal);
  });

  it("keeps actual job/coverage/cursor controls without retaining the duplicate data entry or exposed ledgers", () => {
    const app = readFileSync("src/renderer/src/App.tsx", "utf8"), start = app.indexOf("function DataWorkspace({"), end = app.indexOf("\nfunction BrainMapWorkspace", start);
    expect(start).toBeGreaterThan(0); expect(end).toBeGreaterThan(start);
    const surface = app.slice(start, end);
    expect(surface.match(/<LearningWorkspace/g)).toHaveLength(1); expect(surface.match(/<EvolutionWorkspace/g)).toHaveLength(1);
    for (const required of ["api.train.onEvent", "api.data.resumable", "api.data.resume", "api.data.pause", "api.data.cancel", "runtimeJobScopedDatasetCoverage", "TrainingTelemetryMetrics"])
      expect(surface).toContain(required);
    for (const removed of ["DatasetParserPicker", "Encoded source ledger", "source-ledger-pager", "memory-health", "upload-kind-actions", "Demo source encoded", "crawler-form"])
      expect(surface).not.toContain(removed);
  });

  it("prepares starter selections without learning, then sends only their host identities through the same Learn action", async () => {
    vi.stubGlobal("requestAnimationFrame", () => 0);
    const resource = { id: "staged-material", kind: "files" as const, label: "Selected images", itemCount: 1,
      bytes: 8000, starterMaterial: { id: "images", tier: "small" as const } };
    const saved = { id: "learn-material", brainId: "one", revision: 1, kind: "specific-learn", state: "queued",
      sources: [], pendingQuestions: [], policy: { constraints: {}, instructions: "" }, phase: "queued", label: "Materials", epochs: 1 } as LearningTask;
    const api = { start: vi.fn(async () => saved) } as never;
    const data = { preview: vi.fn(), cancelPreview: vi.fn(), onPreviewProgress: vi.fn(() => () => {}),
      discardBuildResource: vi.fn(async () => true) };
    const owner = { cursor: 0, values: new Map<number, unknown>() };
    const render = () => {
      owner.cursor = 0; bridge.current = owner;
      try { const outer = LearningWorkspace({ brainId: "one", api, data,
        starterMaterials: {} as StarterMaterialsApi });
        return (outer.type as (props: typeof outer.props) => ReactNode)(outer.props);
      } finally { bridge.current = undefined; }
    };
    let tree = render(), chooser = nodes(tree).find(node => node.type === InitialLearningMaterials)!;
    expect(chooser.props.phase).toBe("learn");
    chooser.props.onAddResources([resource]);
    expect((api as any).start).not.toHaveBeenCalled();
    chooser.props.onBusyChange(true);
    tree = render(); nodes(tree).find(node => node.type === "form")!.props.onSubmit({ preventDefault() {} });
    await Promise.resolve(); expect((api as any).start).not.toHaveBeenCalled();
    nodes(tree).find(node => node.type === InitialLearningMaterials)!.props.onBusyChange(false);
    tree = render(); nodes(tree).find(node => node.type === "form")!.props.onSubmit({ preventDefault() {} });
    await Promise.resolve(); await Promise.resolve();
    expect((api as any).start).toHaveBeenCalledOnce();
    expect((api as any).start).toHaveBeenCalledWith(expect.objectContaining({ brainId: "one",
      inputs: [{ kind: "selection", selectionId: resource.id }] }));
    expect(nodes(render()).find(node => node.type === InitialLearningMaterials)!.props.resources).toEqual([]);
  });

  it("preserves a selected material when scoped removal fails", async () => {
    const owner = { cursor: 0, values: new Map<number, unknown>() };
    const resource = { id: "keep-on-error", kind: "files" as const, label: "Material", itemCount: 1 };
    const data = { preview: vi.fn(), cancelPreview: vi.fn(), onPreviewProgress: vi.fn(() => () => {}),
      discardBuildResource: vi.fn(async () => { throw new Error("Resource is already owned"); }) };
    const render = () => {
      owner.cursor = 0; bridge.current = owner;
      try { const outer = LearningWorkspace({ brainId: "one", data, starterMaterials: {} as StarterMaterialsApi });
        return (outer.type as (props: typeof outer.props) => ReactNode)(outer.props);
      } finally { bridge.current = undefined; }
    };
    nodes(render()).find(node => node.type === InitialLearningMaterials)!.props.onAddResources([resource]);
    nodes(render()).find(node => node.type === InitialLearningMaterials)!.props.onRemoveResources([resource.id]);
    await Promise.resolve(); await Promise.resolve();
    const tree = render();
    expect(nodes(tree).find(node => node.type === InitialLearningMaterials)!.props.resources).toEqual([resource]);
    expect(nodes(tree).find(node => node.props.role === "alert")!.props.children).toBe("Resource is already owned");
  });

  it("stages initial pasted text through the shared source API and keeps its draft on failure", () => {
    const app = readFileSync("src/renderer/src/App.tsx", "utf8");
    const handler = app.slice(app.indexOf("const addInitialText ="), app.indexOf("const removeInitialResource ="));
    expect(handler).toContain("window.omni.data.stageBuildText(draft)");
    expect(handler).toContain("initialResources: [...current.initialResources, resource]");
    expect(handler).toContain('setInitialText(current => current === draft ? "" : current)');
    expect(handler.indexOf("setInitialText")).toBeLessThan(handler.indexOf("catch (error)"));
    expect(handler.slice(handler.indexOf("catch (error)"))).not.toContain("setInitialText(");
    expect(handler).not.toContain("userProfile");
  });

  it("keeps parent progress callbacks stable across ordinary output and notice updates", () => {
    const app = readFileSync("src/renderer/src/App.tsx", "utf8");
    const toast = app.slice(app.indexOf("const showToast ="), app.indexOf("const showToast =") + 800);
    const update = app.slice(app.indexOf("const updateActiveBrain ="), app.indexOf("const applyActiveModeResult ="));
    expect(toast.includes("useCallback((message: string)")).toBe(true);
    expect(toast.includes("[appearanceWorkspace.notificationsEnabled]")).toBe(true);
    expect(update.includes("useCallback((document: BrainDocument)")).toBe(true);
    expect(update.trimEnd().endsWith("}, []);")).toBe(true);
  });
});
