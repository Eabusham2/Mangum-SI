import type { SubstratePage, SubstrateQuery } from "../shared/types";
import type { WholeBrainInspectionPage } from "../shared/wholeBrainInspection";
import { companionInspectionGraph, type CompanionGraphLink, type CompanionGraphNode } from "./companionInspectionGraph";

const views = ["neurons", "region-neurons", "assemblies", "assembly-members", "synapses", "aggregates", "pathway", "activation-bands", "activation-band"] as const;
type View = typeof views[number];
type RecordRow = { id: string; kind: "neuron" | "assembly" | "synapse" | "aggregate" | "pathway"; label: string; detail: string; targetId?: string };
const display = (value: string) => value.replace(/[\p{Cc}\p{Cf}\p{Zl}\p{Zp}]/gu, " ").trim().slice(0, 180);
const validRegion = (item: unknown): item is string => typeof item === "string" && item.length > 0 &&
  item.length <= 180 && item === display(item);

export function companionRegionNeurons(region: unknown): { action: "region-neurons"; targetId: string } | undefined {
  return validRegion(region) && region.length <= 128 ? { action: "region-neurons", targetId: region } : undefined;
}

export function isCompanionSubstrateView(view: string): view is View {
  return views.some(value => value === view);
}

export function companionPathwayPair(subjectId: string | null) {
  if (!subjectId || subjectId.length > 512) return null;
  try {
    const pair: unknown = JSON.parse(subjectId);
    if (Array.isArray(pair) && pair.length === 2 && validRegion(pair[0]) && validRegion(pair[1]))
      return { sourceRegion: pair[0], targetRegion: pair[1] };
  } catch { /* invalid selection */ }
  return null;
}

export function companionActivationBand(subjectId: string | null):
  { region: string; activationBand: NonNullable<SubstrateQuery["activationBand"]> } | null {
  if (!subjectId || subjectId.length > 512) return null;
  try {
    const pair: unknown = JSON.parse(subjectId);
    if (Array.isArray(pair) && pair.length === 2 && validRegion(pair[0]) &&
        (pair[1] === "quiet" || pair[1] === "medium" || pair[1] === "high"))
      return { region: pair[0], activationBand: pair[1] };
  } catch { /* invalid selection */ }
  return null;
}

export function companionSubstrateQuery(view: View, subjectId: string | null): SubstrateQuery {
  if (view === "region-neurons") {
    const selection = companionRegionNeurons(subjectId);
    if (!selection) throw new Error("Invalid saved neuron region.");
    return { entity: "neurons", zoom: 1, region: selection.targetId };
  }
  if (view === "assembly-members") return { entity: "assemblies", zoom: 1, membersOf: subjectId! };
  if (view === "synapses") return { entity: "synapses", zoom: 1, connectedTo: subjectId! };
  if (view === "aggregates") return { entity: "overview", zoom: 0 };
  if (view === "activation-bands") return { entity: "overview", zoom: 0.5 };
  if (view === "activation-band") {
    const selection = companionActivationBand(subjectId);
    if (!selection) throw new Error("Invalid saved activation band.");
    return { entity: "neurons", zoom: 1, ...selection };
  }
  if (view === "pathway") {
    const pair = companionPathwayPair(subjectId);
    if (!pair) throw new Error("Invalid saved pathway.");
    return { entity: "synapses", zoom: 1, ...pair };
  }
  return { entity: view, zoom: 1 };
}

function aggregatePage(source: SubstratePage, view: "aggregates" | "activation-bands") {
  const regions = new Map([...(source.clusterAnchors ?? []), ...source.clusters].flatMap(item =>
    item.kind === "region" && item.region
      ? [[item.region, { id: item.id, label: display(item.label), ...companionRegionNeurons(item.region) }] as const] : []));
  const nodes: CompanionGraphNode[] = [], links: CompanionGraphLink[] = [];
  const records: RecordRow[] = source.clusters.filter(item => view === "aggregates" || item.kind === "activation-band").map(item => {
    const label = display(item.label);
    if (item.kind === "pathway") {
      const id = JSON.stringify([item.sourceRegion, item.targetRegion]);
      const from = item.sourceRegion && regions.get(item.sourceRegion), to = item.targetRegion && regions.get(item.targetRegion);
      if (from && to) links.push({ source: from, target: to, recordId: item.id, kind: "bridge" });
      const { negative, zero, positive } = item.effectiveWeights;
      return { id: item.id, kind: "pathway", label, detail: `${item.count} saved ${item.count === 1 ? "contact" : "contacts"} · ${negative} negative · ${zero} zero · ${positive} positive`,
        ...(companionPathwayPair(id) ? { targetId: id } : {}) };
    }
    const selection = view === "activation-bands" && item.kind === "activation-band"
      ? JSON.stringify([item.region, item.activationBand]) : null;
    const action = selection && companionActivationBand(selection) ? { action: "activation-band" as const, targetId: selection }
      : item.kind === "region" ? companionRegionNeurons(item.region) : undefined;
    const node: CompanionGraphNode = { id: item.id, label, ...action };
    nodes.push(node);
    const parent = item.region && regions.get(item.region);
    if (item.kind === "activation-band" && parent)
      links.push({ source: parent, target: node, recordId: item.id, kind: "contains" });
    return { id: item.id, kind: "aggregate", label, detail: `${item.count} saved ${item.count === 1 ? "neuron" : "neurons"} · ${item.activeCount} active in saved state`,
      ...(action ? { targetId: action.targetId } : {}) };
  });
  return { records, graph: companionInspectionGraph(view, links, nodes) };
}

/** The whole-brain reader already validates its exact committed generation and
 * endpoint anchors. Project only display labels and the fields needed to walk it. */
export function companionSubstratePage(page: WholeBrainInspectionPage, view: View, subjectId: string | null): {
  records: RecordRow[]; graph?: ReturnType<typeof companionInspectionGraph>;
} {
  const source = page.substrate;
  const requested = companionSubstrateQuery(view, subjectId);
  if (!source || source.brainId !== page.scope.sourceBrainId || source.entity !== requested.entity)
    throw new Error("Saved substrate source differs from the selected map facet.");
  if (view === "aggregates" || view === "activation-bands") {
    if (view === "activation-bands" && source.zoom !== requested.zoom) throw new Error("Saved activation groups differ from the requested view.");
    return aggregatePage(source, view);
  }
  if (view === "activation-band" && (source.activationBand !== requested.activationBand ||
      source.neurons.some(neuron => neuron.region !== requested.region ||
        (neuron.activation >= 0.66 ? "high" : neuron.activation >= 0.2 ? "medium" : "quiet") !== requested.activationBand))) {
    throw new Error("Saved neurons differ from the selected region or activation band.");
  }
  if (view === "region-neurons" && (source.zoom !== requested.zoom ||
      source.neurons.some(neuron => neuron.region !== requested.region)))
    throw new Error("Saved neurons differ from the selected region.");
  const labels = new Map([...source.neurons, ...source.assemblies].map(record => [record.id, display(record.label) || record.id]));
  const label = (id: string) => {
    const name = labels.get(id);
    if (name === undefined) throw new Error("Saved substrate is missing an exact endpoint.");
    return name;
  };
  if (view === "neurons" || view === "region-neurons" || view === "activation-band") return { records: source.neurons.map(record => ({
    id: record.id, kind: "neuron", label: label(record.id),
    detail: "Stored neuron · " + display(record.region)
  })) };
  if (view === "assemblies") return { records: source.assemblies.map(record => ({
    id: record.id, kind: "assembly", label: label(record.id),
    detail: (record.neuronCount ?? record.neuronIds.length) + " neurons · " +
      (record.childAssemblyCount ?? record.childAssemblyIds.length) + " child assemblies"
  })) };
  if (view === "assembly-members") {
    const membership = source.membershipPage;
    if (!membership || membership.assemblyId !== subjectId) throw new Error("Saved assembly membership differs from the selected assembly.");
    const records = membership.members.map(member => {
      if (member.assemblyId !== subjectId) throw new Error("Saved member belongs to a different assembly.");
      return { id: member.memberKind + ":" + member.ordinal, kind: member.memberKind, targetId: member.memberId,
        label: label(member.memberId), detail: member.memberKind === "neuron" ? "Member neuron" : "Child assembly" };
    });
    return { records, graph: companionInspectionGraph("assembly", records.map(record => ({
      source: { id: membership.assemblyId, label: labels.get(membership.assemblyId) ?? "Selected assembly" },
      target: { id: record.targetId, label: record.label, action: record.kind === "neuron" ? "synapses" : "assembly-members" },
      recordId: record.id
    }))) };
  }
  const neuronIds = new Set(source.neurons.map(record => record.id));
  const neuronRegions = new Map(source.neurons.map(record => [record.id, record.region]));
  const assemblyIds = new Set(source.assemblies.map(record => record.id));
  const pathway = view === "pathway" ? companionPathwayPair(subjectId) : null;
  if (pathway && (source.pathwayFilter?.sourceRegion !== pathway.sourceRegion || source.pathwayFilter.targetRegion !== pathway.targetRegion))
    throw new Error("Saved pathway differs from the selected ordered regions.");
  const node = (id: string): CompanionGraphNode => ({
    id, label: label(id), ...(id === subjectId ? {} : neuronIds.has(id) ? { action: "synapses" }
      : assemblyIds.has(id) ? { action: "assembly-members" } : {})
  });
  const records: RecordRow[] = source.synapses.map(contact => {
    if (pathway ? neuronRegions.get(contact.sourceId) !== pathway.sourceRegion || neuronRegions.get(contact.targetId) !== pathway.targetRegion
      : contact.sourceId !== subjectId && contact.targetId !== subjectId)
      throw new Error("Saved synapse does not touch the selected endpoint.");
    return { id: contact.id, kind: "synapse", label: label(contact.sourceId) + " → " + label(contact.targetId),
      detail: ["Sign " + (contact.effectiveWeight === -1 ? "−1" : contact.effectiveWeight),
        ...(contact.connectionStrength === undefined ? [] : ["strength " + contact.connectionStrength]),
        ...("resistance" in contact && typeof contact.resistance === "number" ? ["resistance " + contact.resistance] : []),
        ...(contact.sharedScale === undefined ? [] : ["scale " + contact.sharedScale]),
        ...(contact.effectiveContribution === undefined ? [] : ["contribution " + contact.effectiveContribution]),
        ...(contact.eligibility === undefined ? [] : ["eligibility " + contact.eligibility]),
        ...(contact.plasticity === undefined ? [] : ["plasticity " + contact.plasticity]),
        ...(contact.stability === undefined ? [] : ["stability " + contact.stability]),
        ...(contact.isRepeatedContact ? [contact.parallelOrdinal === undefined ? "repeated contact" : "repeated contact " + contact.parallelOrdinal] : []),
        "uses " + contact.uses].join(" · ") };
  });
  const graph = companionInspectionGraph("synapses", source.synapses.map(contact => ({
    source: node(contact.sourceId), target: node(contact.targetId), recordId: contact.id
  })));
  return { records, graph };
}
