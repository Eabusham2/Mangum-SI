export interface CompanionGraphNode {
  id: string;
  label: string;
  action?: "synapses" | "assembly-members" | "owners" | "owner" | "connections" | "activation-band" | "region-neurons";
  targetId?: string;
  detail?: string;
}

export interface CompanionGraphLink {
  source: CompanionGraphNode;
  target: CompanionGraphNode;
  recordId: string;
  kind?: "bridge" | "contains" | "contact";
}

/** These links are a presentation of the current saved page, not a new query.
 * Repeated physical contacts share endpoints but keep distinct record IDs. */
export function companionInspectionGraph(kind: "aggregates" | "activation-bands" | "assembly" | "cortex" | "synapses", links: CompanionGraphLink[],
  pageNodes: CompanionGraphNode[] = []) {
  if (!links.length && !pageNodes.length) return undefined;
  const nodes = new Map(pageNodes.map(node => [node.id, node]));
  const edges = links.map(({ source, target, recordId, kind: edgeKind }) => {
    if (!nodes.has(source.id)) nodes.set(source.id, source);
    if (!nodes.has(target.id)) nodes.set(target.id, target);
    return { source: source.id, target: target.id, kind: edgeKind ?? (kind === "assembly" ? "contains" : "contact"), recordId };
  });
  return { kind, nodes: [...nodes.values()], edges };
}
