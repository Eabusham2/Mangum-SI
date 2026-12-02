import { createHash, randomUUID } from "node:crypto";
import type { WholeBrainInspectionPage, WholeBrainInspectionQuery } from "../shared/wholeBrainInspection";
import type { SubstrateCluster } from "../shared/types";
import { projectWholeBrainInspection } from "../shared/wholeBrainProjection";
import { initialWholeBrainQueries, sameWholeBrainSnapshot } from "../shared/wholeBrainViewport";
import type { CompanionGraphNode } from "./companionInspectionGraph";
import { companionPathwayPair, companionRegionNeurons, companionSubstratePage, companionSubstrateQuery } from "./companionSavedSubstrate";

const display = (value: string) => value.replace(/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/gu, " ").trim().slice(0, 180);
const WINDOW_LIFETIME_MS = 120_000;
const MAX_WINDOWS = 8;
const PAGE_SIZE = 32;
type ReadMapPage = (query: WholeBrainInspectionQuery) => Promise<WholeBrainInspectionPage>;

interface CombinedWindow {
  brainId: string;
  busy: boolean;
  cursor?: string;
  pages?: WholeBrainInspectionPage[];
  pathways?: Map<string, string>;
  pathwayPage?: { selection: string; cursor: string; sourceCursor: string };
  expiresAt?: number;
  timer?: ReturnType<typeof setTimeout>;
}

/** Internal cursors and their snapshot windows never leave the gateway. */
export class CompanionCombinedViewports {
  private readonly windows = new Map<string, CombinedWindow>();

  retire(deviceId?: string): void {
    if (deviceId !== undefined) {
      clearTimeout(this.windows.get(deviceId)?.timer);
      this.windows.delete(deviceId);
    } else {
      for (const id of this.windows.keys()) this.retire(id);
    }
  }

  async read(deviceId: string, brainId: string, mini: boolean, cursor: string | null,
    read: ReadMapPage, assertPaired: () => void) {
    assertPaired();
    const previous = this.windows.get(deviceId);
    if (previous?.busy) throw new Error("A combined Brain Map page is already being read.");
    let window: CombinedWindow;
    if (cursor === null) {
      this.retire(deviceId);
      if (this.windows.size >= MAX_WINDOWS) {
        const idle = [...this.windows].find(([, value]) => !value.busy);
        if (!idle) throw new Error("Combined Brain Map windows are busy.");
        this.retire(idle[0]);
      }
      window = { brainId, busy: false };
      this.windows.set(deviceId, window);
    } else {
      if (!previous || previous.brainId !== brainId || previous.cursor !== cursor ||
          !previous.pages || (previous.expiresAt ?? 0) <= Date.now())
        throw new Error("The combined Brain Map page expired or belongs to a different pairing.");
      window = previous;
    }
    const assertCurrent = () => {
      assertPaired();
      if (this.windows.get(deviceId) !== window || window.expiresAt !== undefined && window.expiresAt <= Date.now())
        throw new Error("The combined Brain Map window was retired.");
    };
    window.busy = true;
    try {
      const pages = await readCombinedPages(brainId, mini, read, assertCurrent, window.pages);
      assertCurrent();
      const { graph, records, pathways } = combinedGraph(pages);
      const nextCursor = pages.some(page => page.hasMore) ? randomUUID() : null;
      if (!nextCursor && pathways.size === 0) {
        this.retire(deviceId);
        return { graph, records, nextCursor };
      }
      window.pages = pages;
      window.cursor = nextCursor ?? undefined;
      window.pathways = pathways;
      window.pathwayPage = undefined;
      window.expiresAt = Date.now() + WINDOW_LIFETIME_MS;
      clearTimeout(window.timer);
      window.timer = setTimeout(() => {
        if (this.windows.get(deviceId) === window) this.retire(deviceId);
      }, WINDOW_LIFETIME_MS).unref();
      // Refresh insertion order so the oldest idle viewport is discarded first.
      this.windows.delete(deviceId);
      this.windows.set(deviceId, window);
      return { graph, records, nextCursor };
    } finally {
      window.busy = false;
      if (window.expiresAt === undefined && this.windows.get(deviceId) === window) this.retire(deviceId);
    }
  }

  async readPathway(deviceId: string, brainId: string, selection: string, cursor: string | null,
    read: ReadMapPage, assertPaired: () => void) {
    assertPaired();
    const window = this.windows.get(deviceId);
    const anchor = window?.pages?.[0], pair = window?.pathways?.get(selection);
    const continuation = window?.pathwayPage;
    if (!window || window.busy || window.brainId !== brainId || (window.expiresAt ?? 0) <= Date.now() || !anchor || !pair ||
        cursor !== null && (continuation?.selection !== selection || continuation.cursor !== cursor))
      throw new Error("The saved pathway expired or does not belong to this map and pairing.");
    const sourceCursor = cursor === null ? undefined : continuation!.sourceCursor;
    window.busy = true;
    try {
      const page = await read({ entity: "substrate", substrate: companionSubstrateQuery("pathway", pair), pageSize: PAGE_SIZE,
        ...(sourceCursor ? { cursor: sourceCursor } : {}) });
      assertPaired();
      if (this.windows.get(deviceId) !== window || (window.expiresAt ?? 0) <= Date.now() ||
          page.brainId !== brainId || page.snapshot.brainId !== brainId || page.entity !== "substrate" ||
          page.scope.id !== "root" || page.scope.sourceBrainId !== brainId || page.scope.nativeRegionPath.length ||
          page.evidence.snapshotConsistent !== true || !sameWholeBrainSnapshot(anchor, page))
        throw new Error("The pathway is not from the combined map's saved snapshot.");
      assertContinuation(page, sourceCursor);
      const { records, graph } = companionSubstratePage(page, "pathway", pair);
      if (records.length > PAGE_SIZE) throw new Error("The saved pathway page exceeds its requested window.");
      const next = page.nextCursor ? { selection, cursor: randomUUID(), sourceCursor: page.nextCursor } : undefined;
      window.pathwayPage = next;
      return { records, nextCursor: next?.cursor ?? null,
        // Endpoint transitions would open an unfenced query; only describe the selected pathway here.
        graph: graph && { ...graph, nodes: graph.nodes.map(({ id, label }) => ({ id, label })) } };
    } finally {
      window.busy = false;
    }
  }
}

function assertContinuation(page: WholeBrainInspectionPage, cursor: string | undefined) {
  if (page.hasMore !== (page.nextCursor !== null) ||
      page.nextCursor !== null && (!page.nextCursor || page.nextCursor.length > 16384 ||
        /[\0\r\n]/.test(page.nextCursor) || page.nextCursor === cursor))
    throw new Error("Studio returned an invalid combined Brain Map continuation.");
}

/** A bounded view of Studio's saved layers. Do not send the projection's raw
 * data objects, source receipts or snapshot IDs to a companion. */
async function readCombinedPages(brainId: string, mini: boolean, read: ReadMapPage, assertCurrent: () => void,
  previous?: readonly WholeBrainInspectionPage[]) {
  const pages: WholeBrainInspectionPage[] = [];
  for (const [index, query] of initialWholeBrainQueries.entries()) {
    if (previous && index >= previous.length) break;
    assertCurrent();
    const oldPage = previous?.[index];
    if (oldPage && !oldPage.hasMore) {
      pages.push(oldPage);
      continue;
    }
    const cursor = oldPage?.nextCursor;
    const page = await read({ ...query, pageSize: Math.min(query.pageSize ?? PAGE_SIZE, PAGE_SIZE), ...(cursor ? { cursor } : {}) });
    assertCurrent();
    const snapshot = previous?.[0] ?? pages[0];
    if (page.brainId !== brainId || page.snapshot?.brainId !== brainId || page.entity !== query.entity ||
        page.scope.id !== "root" || page.scope.sourceBrainId !== brainId ||
        query.cortex && page.cortex?.entity !== query.cortex.entity ||
        query.substrate && page.substrate?.entity !== query.substrate.entity ||
        page.evidence.snapshotConsistent !== true || snapshot && !sameWholeBrainSnapshot(snapshot, page))
      throw new Error("Combined Brain Map layers belong to different saved snapshots.");
    assertContinuation(page, cursor ?? undefined);
    pages.push(page);
    if (mini || pages[0]?.snapshot.miniSource) break;
  }
  return pages;
}

function combinedGraph(pages: WholeBrainInspectionPage[]) {
  const graph = projectWholeBrainInspection({ pages });
  const keys = new Map<string, string>(), nodes: CompanionGraphNode[] = [];
  const pathways = new Map<string, string>();
  const records: Array<{ id: string; kind: "pathway"; label: string; detail: string; targetId: string }> = [];
  const addPathway = (item: SubstrateCluster) => {
    const label = display(item.label), pair = JSON.stringify([item.sourceRegion, item.targetRegion]);
    if (item.kind !== "pathway" || !label || !companionPathwayPair(pair)) return undefined;
    const id = randomUUID();
    pathways.set(id, pair);
    const { negative, zero, positive } = item.effectiveWeights;
    records.push({ id, kind: "pathway", label, targetId: id,
      detail: `${item.count} saved ${item.count === 1 ? "contact" : "contacts"} · ${negative} negative · ${zero} zero · ${positive} positive` });
    return id;
  };
  for (const node of graph.nodes) {
    if (node.source === "committed" && node.kind === "substrate-pathway-summary" && "effectiveWeights" in node.data)
      addPathway(node.data);
    if (node.source !== "committed" || nodes.length >= 128) continue;
    const label = display(node.label);
    if (!label) continue;
    const id = "saved-" + createHash("sha256").update(node.id).digest("hex");
    let item: CompanionGraphNode | undefined;
    if (node.kind === "region") item = { id, label, action: "owners", targetId: node.recordId, detail: "Saved region" };
    else if (node.kind === "registered-owner")
      item = { id, label, action: "owner", targetId: node.recordId, detail: "Registered storage owner" };
    else if (node.kind === "cortical-storage" && "field" in node.data && node.data.field !== "control")
      item = { id, label, action: "connections", targetId: node.recordId, detail: "Stored cortical module" };
    else if (node.kind === "substrate-assembly")
      item = { id, label, action: "assembly-members", targetId: node.recordId, detail: "Saved assembly" };
    else if (node.kind === "substrate-neuron")
      item = { id, label, action: "synapses", targetId: node.recordId, detail: "Saved neuron" };
    else if (node.kind === "substrate-cluster" && "count" in node.data)
      item = { id, label, detail: `${node.data.count} saved neurons · ${node.data.activeCount} active in saved state`,
        ...(node.data.kind === "region" ? companionRegionNeurons(node.data.region) : undefined) };
    if (item) { keys.set(node.id, id); nodes.push(item); }
  }
  const edges = graph.edges.flatMap(edge => {
    const recordId = edge.kind === "substrate-pathway-aggregate" && edge.data && "effectiveWeights" in edge.data ? addPathway(edge.data) : undefined;
    const source = keys.get(edge.sourceId), target = keys.get(edge.targetId);
    if (!source || !target) return [];
    return [{ source, target, kind: edge.kind === "regional-trainable-bridge" || edge.kind === "substrate-pathway-aggregate"
      ? "bridge" : "contains", ...(recordId ? { recordId } : {}) }];
  });
  return { graph: { kind: "combined", nodes, edges }, records, pathways };
}
