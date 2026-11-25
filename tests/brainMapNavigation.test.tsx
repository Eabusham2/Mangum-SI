/** Inert component handlers only; no engine, query API, or neural work. */
import React, { isValidElement, type ReactElement, type ReactNode } from "react";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainMapSubstrateGraph } from "../src/renderer/src/BrainMapSubstrateGraph";

const bridge = vi.hoisted(() => ({ current: undefined as undefined | { cursor: number; values: Map<number, unknown>; effects: Array<() => unknown> } }));
vi.mock("react", async original => {
  const actual = await original<typeof import("react")>();
  return { ...actual, useState: (initial: unknown) => {
    const owner = bridge.current; if (!owner) return actual.useState(initial);
    const index = owner.cursor++; if (!owner.values.has(index)) owner.values.set(index, typeof initial === "function" ? (initial as () => unknown)() : initial);
    return [owner.values.get(index), (next: unknown) => owner.values.set(index, typeof next === "function" ? (next as (old: unknown) => unknown)(owner.values.get(index)) : next)];
  }, useRef: (initial: unknown) => {
    const owner = bridge.current; if (!owner) return actual.useRef(initial);
    const index = owner.cursor++; if (!owner.values.has(index)) owner.values.set(index, { current: initial }); return owner.values.get(index);
  }, useEffect: (effect: () => unknown) => bridge.current ? bridge.current.effects.push(effect) : actual.useEffect(effect as () => void),
  useMemo: (factory: () => unknown) => bridge.current ? factory() : actual.useMemo(factory, []),
  useId: () => bridge.current ? "inert-brain-map" : actual.useId() };
});
afterEach(() => { bridge.current = undefined; vi.unstubAllGlobals(); });
function nodes(value: ReactNode): ReactElement<Record<string, any>>[] {
  if (Array.isArray(value)) return value.flatMap(nodes);
  if (!isValidElement(value)) return [];
  const element = value as ReactElement<Record<string, any>>; return [element, ...nodes(element.props.children)];
}
function fixture() {
  const owner = { cursor: 0, values: new Map<number, unknown>(), effects: [] as Array<() => unknown> };
  const source = [{ id: "first", label: "First", region: "fixture", importance: 0, members: ["first"], activation: 0, activationObserved: false },
    { id: "second", label: "Second", region: "fixture", importance: 0, members: ["second"], activation: 0, activationObserved: false }];
  const contacts = [{ id: "actual-contact", sourceId: "first", targetId: "second", effectiveWeight: 1, signedStrength: 1, stability: 0, pathways: 1 }];
  const onSelect = vi.fn();
  const render = () => { owner.cursor = 0; owner.effects = []; bridge.current = owner;
    try { return BrainMapSubstrateGraph({ nodes: source, edges: contacts, selectedId: "", onSelect }); } finally { bridge.current = undefined; } };
  return { owner, source, contacts, onSelect, render };
}

describe("whole-brain graphical navigation controls", () => {
  it("zooms, pans and fits the actual existing graph without changing identities or inventing firing", () => {
    const fixtureView = fixture(); let tree = fixtureView.render();
    nodes(tree).find(node => node.props["aria-label"] === "Zoom brain map in")!.props.onClick(); tree = fixtureView.render();
    expect(nodes(tree).find(node => node.props.className === "brain-map-graph__camera")!.props["data-zoom"]).toBe(1.25);
    const svg = nodes(tree).find(node => node.type === "svg")!, target = {};
    svg.props.onKeyDown({ target, currentTarget: target, key: "ArrowLeft", preventDefault() {} }); tree = fixtureView.render();
    expect(nodes(tree).find(node => node.props.className === "brain-map-graph__camera")!.props.transform).toContain("translate(540 325)");
    expect(nodes(tree).filter(node => node.props["data-node-id"]).map(node => node.props["data-node-id"])).toEqual(["first", "second"]);
    expect(nodes(tree).filter(node => node.props["data-contact-id"]).map(node => node.props["data-contact-id"])).toEqual(["actual-contact"]);
    expect(nodes(tree).filter(node => node.props["data-node-id"]).every(node => node.props["data-firing"] === "unobserved")).toBe(true);
    nodes(tree).find(node => node.props["aria-label"] === "Reset brain map view")!.props.onClick(); tree = fixtureView.render();
    expect(nodes(tree).find(node => node.props.className === "brain-map-graph__camera")!.props.transform).toContain("translate(500 325) scale(1)");
    expect(fixtureView.onSelect).not.toHaveBeenCalled();
  });
  it("supports 2D drag pan, 3D Shift-pan, and 3D rotation as separate display operations", () => {
    const view = fixture(); let tree = view.render();
    const currentTarget = { getBoundingClientRect: () => ({ left: 0, top: 0, width: 1000, height: 650 }), setPointerCapture: vi.fn() };
    const pointer = (clientX: number, shiftKey = false) => ({ clientX, clientY: 325, button: 0, pointerId: 1, shiftKey,
      target: { closest: () => null }, currentTarget });
    let svg = nodes(tree).find(node => node.type === "svg")!;
    svg.props.onPointerDown(pointer(500)); svg.props.onPointerMove(pointer(550)); svg.props.onPointerUp(); tree = view.render();
    expect(nodes(tree).find(node => node.props.className === "brain-map-graph__camera")!.props.transform).toContain("translate(550 325)");
    nodes(tree).find(node => node.type === "button" && node.props.children === "3D")!.props.onClick(); tree = view.render();
    const originalNode = nodes(tree).find(node => node.props["data-node-id"] === "first")!.props.transform;
    svg = nodes(tree).find(node => node.type === "svg")!;
    svg.props.onPointerDown(pointer(500, true)); svg.props.onPointerMove(pointer(540, true)); svg.props.onPointerUp(); tree = view.render();
    expect(nodes(tree).find(node => node.props["data-node-id"] === "first")!.props.transform).toBe(originalNode);
    svg = nodes(tree).find(node => node.type === "svg")!;
    svg.props.onPointerDown(pointer(500)); svg.props.onPointerMove(pointer(560)); svg.props.onPointerUp(); tree = view.render();
    expect(nodes(tree).find(node => node.props["data-node-id"] === "first")!.props.transform).not.toBe(originalNode);
  });
  it("binds a nonpassive pointer-anchored wheel listener and releases it", () => {
    const view = fixture(); const tree = view.render(), svg = nodes(tree).find(node => node.type === "svg")!;
    const listeners = new Map<string, (event: any) => void>(), removeEventListener = vi.fn();
    svg.props.ref.current = { getBoundingClientRect: () => ({ left: 0, top: 0, width: 1000, height: 650 }),
      addEventListener: vi.fn((name, listener, options) => { expect(options.passive).toBe(false); listeners.set(name, listener); }), removeEventListener };
    vi.stubGlobal("ResizeObserver", class { observe() {} disconnect() {} });
    const cleanup = view.owner.effects.map(effect => effect());
    const preventDefault = vi.fn(); listeners.get("wheel")!({ clientX: 650, clientY: 400, deltaY: -50, preventDefault });
    expect(preventDefault).toHaveBeenCalledOnce();
    expect(nodes(view.render()).find(node => node.props.className === "brain-map-graph__camera")!.props["data-zoom"]).toBeGreaterThan(1);
    cleanup.forEach(dispose => { if (typeof dispose === "function") dispose(); });
    expect(removeEventListener).toHaveBeenCalledWith("wheel", listeners.get("wheel"));
  });
});
