/** Retained-log API/React fixtures only; zero worker or learning calls. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { afterEach, describe, expect, it, vi } from "vitest";
import { TrainingEventLog } from "../src/renderer/src/TrainingEventLog";
import type { JournalLedgerPage } from "../src/shared/types";

interface Owner { cursor: number; values: Map<number, unknown>; effects: Array<() => void> }
const bridge = vi.hoisted(() => ({ current: undefined as Owner | undefined }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual, useState: (initial: unknown) => {
    const owner = bridge.current; if (!owner) return actual.useState(initial);
    const index = owner.cursor++; if (!owner.values.has(index)) owner.values.set(index, typeof initial === "function" ? (initial as () => unknown)() : initial);
    return [owner.values.get(index), (next: unknown) => owner.values.set(index, typeof next === "function" ? (next as (old: unknown) => unknown)(owner.values.get(index)) : next)];
  }, useRef: (initial: unknown) => {
    const owner = bridge.current; if (!owner) return actual.useRef(initial);
    const index = owner.cursor++; if (!owner.values.has(index)) owner.values.set(index, { current: initial }); return owner.values.get(index);
  }, useCallback: (callback: unknown, deps: unknown[]) => {
    const owner = bridge.current; if (!owner) return actual.useCallback(callback as () => void, deps);
    const index = owner.cursor++, prior = owner.values.get(index) as { deps: unknown[]; callback: unknown } | undefined;
    if (prior && deps.every((value, i) => Object.is(value, prior.deps[i]))) return prior.callback;
    owner.values.set(index, { deps, callback }); return callback;
  },
  useEffect: (effect: () => void | (() => void), deps: unknown[]) => {
    const owner = bridge.current; if (!owner) return actual.useEffect(effect, deps);
    const index = owner.cursor++, prior = owner.values.get(index) as { deps: unknown[]; cleanup?: () => void } | undefined;
    if (!prior || !deps || deps.some((value, i) => !Object.is(value, prior.deps?.[i]))) owner.effects.push(() => {
      prior?.cleanup?.(); owner.values.set(index, { deps, cleanup: effect() });
    });
  } };
});
afterEach(() => { bridge.current = undefined; vi.unstubAllGlobals(); });
function nodes(value: ReactNode): ReactElement<Record<string, any>>[] {
  if (Array.isArray(value)) return value.flatMap(nodes);
  if (!isValidElement(value)) return [];
  const element = value as ReactElement<Record<string, any>>; return [element, ...nodes(element.props.children)];
}
const page = (sequence: number, nextCursor?: string): JournalLedgerPage => ({ brainId: "fixture", totalEntries: 160, nextCursor,
  entries: [{ sequence, payloadSha256: "a".repeat(64), rowSha256: "b".repeat(64), entry: { id: `saved-${sequence}`,
    kind: "learning", summary: `Actual saved event ${sequence}`, createdAt: new Date(1000 + sequence).toISOString(), detail: "Measured details" } }] });
function fixture(api: { journalPage: (brainId: string, cursor?: string, limit?: number) => Promise<JournalLedgerPage> }) {
  const owner: Owner = { cursor: 0, values: new Map(), effects: [] };
  const render = () => { owner.cursor = 0; owner.effects = []; bridge.current = owner;
    let tree: ReactNode;
    try { const outer = TrainingEventLog({ brainId: "fixture", api }); tree = (outer.type as (props: typeof outer.props) => ReactNode)(outer.props); }
    finally { bridge.current = undefined; }
    owner.effects.forEach(effect => effect()); return tree;
  };
  return { owner, render };
}
const settle = async () => { await Promise.resolve(); await Promise.resolve(); await Promise.resolve(); };

describe("mounted expandable chronological training log", () => {
  it("keeps the log collapsed and inert until opened", () => {
    const api = { journalPage: vi.fn(async () => page(80, "older")) }, view = fixture(api), tree = view.render();
    expect(api.journalPage).not.toHaveBeenCalled();
    expect(nodes(tree).find(node => node.type === "summary")!.props.children).toBe("Training log");
    expect(nodes(tree).some(node => node.type === "ol")).toBe(false);
    expect(renderToStaticMarkup(<TrainingEventLog brainId="fixture" />)).not.toContain("Actual saved event");
  });
  it("loads real saved pages, exposes older/newer history, and bounds retained UI to one page", async () => {
    const api = { journalPage: vi.fn(async (_id, cursor) => cursor ? page(1) : page(80, "older")) }, view = fixture(api);
    let tree = view.render(); nodes(tree).find(node => node.type === "details")!.props.onToggle({ currentTarget: { open: true } });
    view.render(); await settle(); tree = view.render();
    expect(api.journalPage).toHaveBeenLastCalledWith("fixture", undefined, 80);
    expect(nodes(tree).find(node => node.type === "strong")!.props.children).toBe("Actual saved event 80");
    nodes(tree).find(node => node.type === "button" && node.props.children === "Older events")!.props.onClick();
    view.render(); await settle(); tree = view.render();
    expect(api.journalPage).toHaveBeenLastCalledWith("fixture", "older", 80);
    expect(nodes(tree).filter(node => node.type === "strong").map(node => node.props.children)).toEqual(["Actual saved event 1"]);
    nodes(tree).find(node => node.type === "button" && node.props.children === "Newer events")!.props.onClick();
    view.render(); await settle(); tree = view.render();
    expect(api.journalPage).toHaveBeenLastCalledWith("fixture", undefined, 80);
    expect(nodes(tree).find(node => node.type === "strong")!.props.children).toBe("Actual saved event 80");
  });
  it("rejects a foreign-owner reply rather than displaying another brain's history", async () => {
    const api = { journalPage: vi.fn(async () => ({ ...page(1), brainId: "foreign" })) }, view = fixture(api);
    nodes(view.render()).find(node => node.type === "details")!.props.onToggle({ currentTarget: { open: true } });
    view.render(); await settle(); const tree = view.render();
    expect(nodes(tree).find(node => node.props.role === "alert")!.props.children).toMatch(/different brain/);
    expect(nodes(tree).some(node => node.type === "li")).toBe(false);
  });
});
