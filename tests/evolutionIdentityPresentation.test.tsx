/** Inert component/clipboard contracts only; no browser, worker or brain. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { EvolutionTechnicalDetails, EvolutionWorkspace } from "../src/renderer/src/EvolutionWorkspace";
import type { BrainDocument, EvolutionCandidate } from "../src/shared/types";

const hooks = vi.hoisted(() => ({ current: undefined as undefined | { cursor: number; values: Map<number, unknown> } }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual,
    useState: (initial: unknown) => {
      const owner = hooks.current; if (!owner) return actual.useState(initial);
      const index = owner.cursor++;
      if (!owner.values.has(index)) owner.values.set(index, typeof initial === "function" ? (initial as () => unknown)() : initial);
      return [owner.values.get(index), (next: unknown) => owner.values.set(index, typeof next === "function" ? (next as (value: unknown) => unknown)(owner.values.get(index)) : next)];
    },
    useRef: (initial: unknown) => {
      const owner = hooks.current; if (!owner) return actual.useRef(initial);
      const index = owner.cursor++; if (!owner.values.has(index)) owner.values.set(index, { current: initial }); return owner.values.get(index);
    },
    useEffect: (effect: () => void, dependencies: readonly unknown[]) => hooks.current ? undefined : actual.useEffect(effect, dependencies),
    useMemo: (calculate: () => unknown, dependencies: readonly unknown[]) => hooks.current ? calculate() : actual.useMemo(calculate, dependencies),
    useCallback: (callback: () => unknown, dependencies: readonly unknown[]) => hooks.current ? callback : actual.useCallback(callback, dependencies)
  };
});
afterEach(() => { hooks.current = undefined; vi.unstubAllGlobals(); });
function nodes(value: ReactNode): ReactElement<Record<string, any>>[] {
  if (Array.isArray(value)) return value.flatMap(nodes);
  if (!isValidElement(value)) return [];
  const element = value as ReactElement<Record<string, any>>;
  return [element, ...nodes(element.props.children)];
}
const candidate: EvolutionCandidate = {
  id: "candidate-opaque-123456789", runId: "run-opaque-987654321", brainId: "one", parentCandidateId: "parent-opaque-111222333",
  objective: "Improve retained coding concepts", generation: 2, state: "awaiting-review",
  createdAt: "2026-10-20T00:00:00Z", updatedAt: "2026-10-20T00:00:00Z",
  evaluations: [{ id: "evaluation", createdAt: "2026-10-20T00:00:00Z", passed: true,
    checks: [{ name: "Retained skill", passed: true }], diffSha256: "a".repeat(64) } as EvolutionCandidate["evaluations"][number]]
};

describe("readable improvement identity", () => {
  it("keeps opaque IDs and hashes only in closed technical disclosures, not primary cards", () => {
    vi.stubGlobal("window", {});
    hooks.current = { cursor: 0, values: new Map<number, unknown>([[1, [candidate]], [2, []], [3, false]]) };
    const tree = EvolutionWorkspace({ brain: { id: "one", toolPermissions: [{ toolId: "source.self-modify", level: "ask" }] } as BrainDocument,
      objective: "", onOpenPermissions() {}, onToast() {} });
    hooks.current = undefined;
    const html = renderToStaticMarkup(tree);
    const primaryText = html.replace(/<details class="evolution-technical-details"[\s\S]*?<\/details>/g, "").replace(/<[^>]*>/g, "");
    expect(primaryText).toContain(candidate.objective);
    expect(primaryText).toContain("Refines an earlier candidate");
    expect(primaryText).toContain("IMPROVEMENT RUN");
    for (const identity of [candidate.id, candidate.runId, candidate.parentCandidateId!, "a".repeat(64)]) {
      expect(primaryText).not.toContain(identity);
      expect(html).toContain(identity);
    }
    expect(html).not.toMatch(/<details class="evolution-technical-details"[^>]*\bopen\b/);
    expect(html).toContain("Copy details");
    expect(html).toContain("Review, evaluate &amp; promote");
  });

  it("copies exact details only after the explicit click", async () => {
    const writeText = vi.fn(async () => undefined);
    vi.stubGlobal("navigator", { clipboard: { writeText } });
    const owner = { cursor: 0, values: new Map<number, unknown>([[1, { current: true }]]) };
    hooks.current = owner;
    const tree = EvolutionTechnicalDetails({ entries: [["Candidate ID", candidate.id], ["Run ID", candidate.runId]] });
    hooks.current = undefined;
    expect(writeText).not.toHaveBeenCalled();
    nodes(tree).find(node => node.type === "button")!.props.onClick();
    await Promise.resolve();
    expect(writeText).toHaveBeenCalledExactlyOnceWith(`Candidate ID: ${candidate.id}\nRun ID: ${candidate.runId}`);
    expect(owner.values.get(0)).toBe("Details copied.");
  });

  it("retains selectable exact values when clipboard access is unavailable", async () => {
    vi.stubGlobal("navigator", {});
    const owner = { cursor: 0, values: new Map<number, unknown>([[1, { current: true }]]) };
    hooks.current = owner;
    const tree = EvolutionTechnicalDetails({ entries: [["Candidate ID", candidate.id]] });
    hooks.current = undefined;
    expect(renderToStaticMarkup(tree)).toContain(`<code>${candidate.id}</code>`);
    expect(() => nodes(tree).find(node => node.type === "button")!.props.onClick()).not.toThrow();
    await Promise.resolve();
    expect(owner.values.get(0)).toContain("Select the details below");
  });
});
