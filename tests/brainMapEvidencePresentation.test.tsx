import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { BrainMapSubstrateGraph } from "../src/renderer/src/BrainMapSubstrateGraph";
import {
  graphContactPaths,
  graphEdgeTitle,
  graphPositions,
  observedActivation,
  recordedFiring,
  type BrainMapGraphEdge,
  type BrainMapGraphNode,
  graphLabelVisibility,
  graphViewportMetrics,
  type GraphPoint,
  graphLabelOffset
} from "../src/renderer/src/brainMapGraphPresentation";
import { cortexActivityViewport, cortexInventoryLabel, cortexRecordLabel, cortexRequestKey } from "../src/renderer/src/cortexPresentation";
import type { CortexActivity, CortexModule, CortexPage } from "../src/shared/cortexInspection";
import { projectBrainMapContact, uniqueRegionLayoutNodes } from "../src/renderer/src/brainMapGraphProjection";
import type { SubstrateSynapse } from "../src/shared/types";
import { brainMapPointerPoint, initialBrainMapCamera, zoomBrainMapCamera } from "../src/renderer/src/brainMapCamera";

const node = (id: string, extra: Partial<BrainMapGraphNode> = {}): BrainMapGraphNode => ({
  id, label: id, activation: 0.9, importance: 0.5, members: [id], ...extra
});
const edge = (id: string, extra: Partial<BrainMapGraphEdge> = {}): BrainMapGraphEdge => ({
  id, sourceId: "a", targetId: "b", effectiveWeight: 1, signedStrength: 7, connectionStrength: 7,
  stability: 0.3, plasticity: 0.125, eligibility: 0.75, effectiveContribution: 7, pathways: 1, ...extra
});
const module: CortexModule = {
  id: "test._packed_forward_weight", module: "not-an-embedding-name", field: "weight", role: "core", group: "test",
  rows: 32, columns: 90, packedColumns: 23, packedBytes: 736, logicalShape: [32, 90], logicalParameters: 2880,
  layout: "row-packed", shapeEvidence: "native-connection-state-shape", activationObserved: false, activation: null,
  storageKind: "base-projection", activityOwner: "actual-owner"
};
const page = (extra: Partial<CortexPage> = {}): CortexPage => ({
  brainId: "b", revision: "native-generation", source: "committed-packed-native-cortex", entity: "elements",
  total: 90, offset: 12, returned: 4, hasMore: true, records: [], selectedModule: module, groups: ["test"], moduleCount: 1,
  packedBytes: 736, logicalParameters: 2880, logicalInventoryComplete: true,
  activity: { observed: false, reason: "committed" }, integrity: { generationManifestVerified: true, selectedTernaryCodesValidated: true, wholeRolePayloadScanned: false },
  relationships: { kind: "computational-dependencies-not-semantic-explanation", ideaInputs: [], tokenInputs: [] }, ...extra
});
const descriptor = (axis: NonNullable<CortexActivity["outputAxis"]>, size: number): CortexActivity => ({
  available: true, observed: false, observation: null, outputAxis: axis, outputSize: size
});

describe("Brain Map evidence and cortex inspection", () => {
  it("retains every passed node and independent repeated/self contact in 2D and3D", () => {
    const nodes = Array.from({ length: 173 }, (_, index) => node(index === 0 ? "a" : index === 1 ? "b" : `n${index}`));
    const edges = [edge("original"), edge("repeat1", { isRepeatedContact: true, parallelOrdinal: 1 }),
      edge("repeat2", { isRepeatedContact: true, parallelOrdinal: 2 }), edge("self", { targetId: "a" })];
    for (const dimension of ["2d", "3d"] as const) {
      const positions = graphPositions(nodes, dimension);
      expect(positions.size).toBe(173);
      const paths = graphContactPaths(edges, positions);
      expect(paths).toHaveLength(4);
      expect(new Set(paths.map((value) => value.path)).size).toBe(4);
      const html = renderToStaticMarkup(<BrainMapSubstrateGraph nodes={nodes} edges={edges} selectedId="" onSelect={() => undefined} initialDimension={dimension} />);
      expect((html.match(/data-node-id=/g) ?? []).length).toBe(173);
      expect((html.match(/data-contact-id=/g) ?? []).length).toBe(4);
      expect(html).toContain(`data-dimension="${dimension}"`);
      expect(html).toContain("layout coordinates are not anatomy");
    }
  });

  it("never equates confidence, strength or unobserved activation with spikes", () => {
    expect(observedActivation(node("a"))).toBeNull();
    expect(observedActivation(node("a", { activationObserved: true }))).toBe(0.9);
    expect(observedActivation(node("a", { activationObserved: true, activityOnly: true }))).toBeNull();
    expect(recordedFiring(undefined)).toBe(false);
    expect(recordedFiring({ source: "recorded-spike-event", observedAt: "bad", count: 1 })).toBe(false);
    const html = renderToStaticMarkup(<BrainMapSubstrateGraph nodes={[node("a"), node("b")]} edges={[edge("strong", { connectionStrength: 16 })]} selectedId="" onSelect={() => undefined} />);
    expect(html).not.toContain('data-firing="observed"');
    expect(html).not.toContain('data-activation="observed"');
    expect(html).toContain("Contact transmission: unobserved");
    expect(html).toContain("Postsynaptic/path firing: unobserved");
    const actual = { source: "recorded-spike-event" as const, observedAt: "2026-10-13T12:00:00Z", count: 2 };
    expect(recordedFiring(actual)).toBe(true);
  });

  it("preserves exact weighted/plasticity/repeat/source inspection values", () => {
    const title = graphEdgeTitle(edge("repeat", { effectiveWeight: -1, connectionStrength: 16, effectiveContribution: -16,
      isRepeatedContact: true, parallelOrdinal: 2049, parallelRootId: "original" }));
    expect(title).toContain("a → b");
    for (const text of ["Ternary sign: -1", "Strength: 16", "Effective contribution: -16", "Plasticity: 0.125", "Stability: 0.3", "Eligibility: 0.75", "ordinal: 2049", "Root: original"]) expect(title).toContain(text);
    expect(graphContactPaths([edge("off-page", { targetId: "missing" })], graphPositions([node("a")], "3d"))).toEqual([]);
    const aggregate = graphEdgeTitle(edge("region", { aggregate: true, sourceId: "assembly", targetId: "assembly",
      nativeEndpoints: { sourceId: "actual-neuron-a", targetId: "actual-neuron-b" }, aggregateSignCounts: { negative: 4, zero: 2, positive: 9 } }));
    expect(aggregate).toContain("assembly → assembly");
    expect(aggregate).not.toContain("actual-neuron-a");
    expect(aggregate).toContain("No representative ternary sign, strength, transmission or spike event is inferred");
    expect(aggregate).not.toContain("Ternary sign:");
    expect(aggregate).toContain("-1=4, 0=2, +1=9");
    const aliased = graphEdgeTitle(edge("aliased-contact", {
      sourceId: "layout-a", targetId: "layout-b", nativeEndpoints: { sourceId: "actual-neuron-a", targetId: "actual-neuron-b" } }));
    expect(aliased).toContain("actual-neuron-a → actual-neuron-b");
    expect(aliased).toContain("Layout endpoints: layout-a → layout-b; these aliases are not new neural connections");
  });

  it("makes stable3D layout independent of node activity and exposes orbit rotation", () => {
    const original = graphPositions([node("a"), node("b")], "3d");
    expect(graphPositions([node("b", { activation: 0 }), node("a", { activation: 0.1 })], "3d").get("a")).toEqual(original.get("a"));
    expect(graphPositions([node("a"), node("b")], "3d", 0.2).get("a")).not.toEqual(original.get("a"));
    const html = renderToStaticMarkup(<BrainMapSubstrateGraph nodes={[node("a")]} edges={[]} selectedId="" onSelect={() => undefined} initialDimension="3d" />);
    expect(html).toContain("Rotate brain graph left");
    expect(html).toContain("Reset brain graph rotation");
  });

  it("uses actual forward axis descriptors for embedding, ordinary, bias and repeat viewports", () => {
    expect(cortexActivityViewport(module, { entity: "elements", row: 9 }, page(), descriptor("embedding-column", 90), true))
      .toEqual({ module: "actual-owner", enabled: true, start: 12, count: 4 });
    expect(cortexActivityViewport({ ...module, module: "scale_delta" }, { entity: "elements", row: 9 }, page(), descriptor("output-row", 32), true)?.start).toBe(9);
    expect(cortexActivityViewport({ ...module, field: "bias" }, { entity: "links" }, page(), descriptor("output-row", 32), true)?.start).toBe(12);
    const repeated = { ...module, storageKind: "repeated-contact-page" as const };
    const repeatedPage = page({ records: [{ row: 7, column: 40, value: 1, activationObserved: false, activation: null, isRepeatedContact: true, ordinal: 9 }] });
    expect(cortexActivityViewport(repeated, { entity: "elements" }, repeatedPage, descriptor("output-row", 32), true)?.start).toBe(7);
    expect(cortexActivityViewport(repeated, { entity: "elements" }, repeatedPage, descriptor("embedding-column", 90), true)?.start).toBe(40);
    expect(cortexActivityViewport(module, { entity: "elements", row: 9 }, page(), descriptor("output-channel", 4), true)?.start).toBe(0);
    expect(cortexActivityViewport(module, {}, page(), { available: false, observed: false, observation: null }, true)).toBeNull();
  });

  it("separates known base inventory from allocated repeated slots and preserves role/bias labels", () => {
    const value = page({ logicalInventoryComplete: false, inventory: { baseLogicalParameters: 2880, baseLogicalInventoryComplete: true,
      repeatedContactPages: 2, allocatedRepeatedContactSlots: 2048, repeatedLiveContacts: null } });
    expect(cortexInventoryLabel(value)).toBe("2,880 base parameter slots · live repeated contacts paged separately");
    expect(cortexRecordLabel({ ...module, role: "plasticity", field: "bias" })).toContain("bias · plasticity");
    expect(cortexRecordLabel({ sourceAxis: "constant-one", sourceIndex: 0, targetAxis: "output-row", targetIndex: 19,
      moduleId: "bias", relationship: "packed-bias-addition", semanticExplanationVerified: false, value: -1, strength: 5, resistance: 12 }))
      .toBe("constant 1 → output 19: -1 × 5 · resistance 12");
  });

  it("invalidates old owner/query/generation UI result keys without reusing their selection", () => {
    const key = cortexRequestKey("b", "old", { entity: "elements", moduleId: "one", row: 3 });
    expect(cortexRequestKey("c", "old", { entity: "elements", moduleId: "one", row: 3 })).not.toBe(key);
    expect(cortexRequestKey("b", "new", { entity: "elements", moduleId: "one", row: 3 })).not.toBe(key);
    expect(cortexRequestKey("b", "old", { entity: "elements", moduleId: "two", row: 3 })).not.toBe(key);
  });
});

const contact: SubstrateSynapse = { id: "actual-contact", sourceId: "neuron-a", targetId: "neuron-b", kind: "learned",
  effectiveWeight: -1, connectionStrength: 7, effectiveContribution: -7, isRepeatedContact: true,
  parallelOrdinal: 3, parallelRootId: "contact-root", eligibility: 0.25, plasticity: 0.4, stability: 0.9, uses: 8 };
describe("actual synapse projection into existing Brain Map", () => {
  it("preserves every actual weighted/plastic contact field and original endpoints", () => {
    const edge = projectBrainMapContact(contact, new Map([["neuron-a", "assembly"], ["neuron-b", "assembly"]]));
    expect(edge).toMatchObject({ id: contact.id, sourceId: "assembly", targetId: "assembly", nativeEndpoints: { sourceId: "neuron-a", targetId: "neuron-b" },
      connectionStrength: 7, effectiveContribution: -7, effectiveWeight: -1, parallelOrdinal: 3, parallelRootId: "contact-root",
      isRepeatedContact: true, eligibility: 0.25, plasticity: 0.4, stability: 0.9, uses: 8, pathways: 1, aggregate: false });
  });
  it("does not invent off-page endpoints or missing strength/firing data", () => {
    expect(projectBrainMapContact(contact, new Map([["neuron-a", "node-a"]]))).toBeNull();
    const minimal = { id: "basic", sourceId: "a", targetId: "b", effectiveWeight: 1 as const, stability: 0, plasticity: 0, uses: 0 };
    const edge = projectBrainMapContact(minimal, new Map([["a", "a"], ["b", "b"]]))!;
    expect(edge.connectionStrength).toBeUndefined(); expect(edge.effectiveContribution).toBeUndefined(); expect(edge.firingEvent).toBeUndefined();
  });
  it("does not attach regional paths to the last arbitrary activation band", () => {
    const nodes = ["band-a", "band-b"].map(id => ({ id, label: id, region: "language", activation: 0, importance: 0, members: [id] }));
    expect(uniqueRegionLayoutNodes(nodes, []).has("language")).toBe(false);
    const region = { ...nodes[0]!, id: "region-language" };
    expect(uniqueRegionLayoutNodes([...nodes, region], [{ id: region.id, kind: "region" }]).get("language")).toBe(region.id);
  });
});

const selected: BrainMapGraphNode = { id: "selected", label: "Observed activity", activation: 0.8, activationObserved: true, importance: 0.7, members: ["selected"] };

describe("Brain Map label collisions", () => {
  it("retains selected text and suppresses only the overlapping optional cluster text/count", () => {
    const other: BrainMapGraphNode = { ...selected, id: "cluster", members: ["cluster"], label: "Overlapping cluster", clusterCount: 100000 };
    const positions = new Map<string, GraphPoint>([["selected", { x: 500, y: 250, depth: 0, scale: 1 }], ["cluster", { x: 500, y: 285, depth: 0, scale: 1 }]]);
    const visible = graphLabelVisibility([selected, other], positions, "selected", true, graphViewportMetrics(960, 440));
    expect(visible.get("selected")!.label).toBe(true);
    expect(visible.get("cluster")!.count).toBe(false);
    expect(visible.size).toBe(2);
    // Independent text can remain if it does not intersect the selected name.
    expect(positions.size).toBe(2);
  });

  it("keeps all labels in accessible records while hiding narrow optional text", () => {
    const nodes = [selected, { ...selected, id: "other", members: ["other"] }];
    const positions = new Map<string, GraphPoint>(nodes.map((node, index) => [node.id, { x: 300 + index * 300, y: 250, depth: 0, scale: 1 }]));
    const visible = graphLabelVisibility(nodes, positions, "selected", false, graphViewportMetrics(320, 440));
    expect(visible.get("selected")!.label).toBe(true);
    expect(visible.get("other")!.label).toBe(false);
    expect(visible.size).toBe(nodes.length);
  });
});

describe("measured Brain Map viewport sizing", () => {
  it("keeps selected labels12px and hit targets44px at the observed320px viewport", () => {
    const metrics = graphViewportMetrics(320, 440);
    expect(metrics.scale).toBe(0.32);
    expect(metrics.narrow).toBe(true);
    expect(metrics.labelFont * metrics.scale).toBe(12);
    expect(metrics.minimumHitRadius * 2 * metrics.scale).toBe(44);
    expect(metrics.minimumNodeRadius * metrics.scale).toBe(5);
    const x = 920, length = 20;
    const offset = graphLabelOffset(x, length, metrics);
    expect((x + offset + length * metrics.labelFont * 0.3) * metrics.scale).toBeLessThanOrEqual(312);
  });
  it("uses actual meet-scale for tall/wide desktop SVGs rather than width alone", () => {
    const metrics = graphViewportMetrics(960, 440);
    expect(metrics.narrow).toBe(false);
    expect(metrics.scale).toBe(440 / 650);
    expect(metrics.labelFont * metrics.scale).toBeCloseTo(12);
    expect(metrics.minimumHitRadius * 2 * metrics.scale).toBeCloseTo(44);
  });
});

describe("display-only brain map navigation", () => {
  it("zooms around the pointer, preserving the selected layout point", () => {
    const camera = { zoom: 2, x: 20, y: -30 }, point = { x: 650, y: 400 };
    const zoomed = zoomBrainMapCamera(camera, 1.25, point);
    expect((point.x - 500 - camera.x) / camera.zoom).toBeCloseTo((point.x - 500 - zoomed.x) / zoomed.zoom);
    expect((point.y - 325 - camera.y) / camera.zoom).toBeCloseTo((point.y - 325 - zoomed.y) / zoomed.zoom);
    expect(camera).toEqual({ zoom: 2, x: 20, y: -30 });
  });
  it("has bounded zoom and ignores invalid input instead of changing graph data", () => {
    expect(zoomBrainMapCamera(initialBrainMapCamera, 100).zoom).toBe(8);
    expect(zoomBrainMapCamera(initialBrainMapCamera, 0.001).zoom).toBe(0.4);
    expect(zoomBrainMapCamera(initialBrainMapCamera, Number.NaN)).toBe(initialBrainMapCamera);
    expect(zoomBrainMapCamera(initialBrainMapCamera, -1)).toBe(initialBrainMapCamera);
  });
  it("accounts for SVG letterboxing when converting pointer coordinates", () => {
    expect(brainMapPointerPoint(600, 400, { left: 100, top: 50, width: 1000, height: 700 })).toEqual({ x: 500, y: 325 });
    expect(brainMapPointerPoint(100, 50, { left: 100, top: 50, width: 0, height: 0 })).toBeUndefined();
  });
});

describe("router channel geometry", () => {
  const nodes: BrainMapGraphNode[] = Array.from({ length: 64 }, (_, channel) => ({
    id: `original:root.router.population:${channel}`, label: `Router channel ${channel}`,
    activation: 0, activationObserved: false, importance: 0, members: [`original:root.router.population:${channel}`]
  }));
  it("spreads similar actual channel IDs through 3D instead of collapsing their suffixes", () => {
    const points = [...graphPositions(nodes, "3d").values()];
    expect(Math.max(...points.map(p => p.x)) - Math.min(...points.map(p => p.x))).toBeGreaterThan(300);
    expect(Math.max(...points.map(p => p.y)) - Math.min(...points.map(p => p.y))).toBeGreaterThan(200);
    expect(points.every(p => Number.isFinite(p.depth) && p.x > 0 && p.x < 1000 && p.y > 0 && p.y < 650)).toBe(true);
  });
  it("keeps channel coordinates stable across contact pages, input order and activity values", () => {
    const full = graphPositions(nodes, "3d", 0.2, -0.1);
    const selected = nodes.slice(8, 16).reverse().map(node => ({ ...node, activation: 100, importance: 1 }));
    const page = graphPositions(selected, "3d", 0.2, -0.1);
    for (const node of selected) expect(page.get(node.id)).toEqual(full.get(node.id));
  });
});

describe("whole-brain contact selection", () => {
  it("offers exact connection selection without inventing a firing event", () => {
    const html = renderToStaticMarkup(<BrainMapSubstrateGraph
      nodes={["a", "b"].map(id => ({ id, label: id, activation: 0, activationObserved: false, importance: 0, members: [id] }))}
      edges={[{ id: "real-repeat", sourceId: "a", targetId: "b", effectiveWeight: -1, connectionStrength: 3,
        signedStrength: -3, stability: 0.2, pathways: 1, isRepeatedContact: true, parallelOrdinal: 2 }]}
      selectedId="" selectedEdgeId="real-repeat" onSelect={() => {}} onSelectEdge={() => {}} />);
    const contact = html.match(/<path\b[^>]*data-contact-id="real-repeat"[^>]*>/)?.[0];
    expect(contact).toContain('role="button"'); expect(contact).toContain('tabindex="0"');
    expect(contact).toContain('aria-pressed="true"'); expect(contact).toContain('data-repeated="true"');
    expect(contact).toContain('data-firing="unobserved"'); expect(contact).toContain("Ternary sign: -1");
  });
});
