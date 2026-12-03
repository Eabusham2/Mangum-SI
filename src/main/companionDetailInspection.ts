import type { WholeBrainInspectionPage, WholeBrainInspectionQuery } from "../shared/wholeBrainInspection";

/** The companion reads the same committed catalog/cortex/substrate reader as
 * Studio. Filters stay in the cursor identity; no graph or owner is invented. */
export function companionDetailQuery(subject: string | null): WholeBrainInspectionQuery {
  const value: unknown = JSON.parse(subject ?? "{}");
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Invalid inspection filters.");
  const fields = value as Record<string, unknown>;
  const allowed = ["entity", "facet", "regionId", "search", "group", "moduleId", "row", "offset", "region", "connectedTo", "membersOf", "sourceRegion", "targetRegion", "activationBand", "ownerId", "zoom"];
  if (Object.keys(fields).some(key => !allowed.includes(key)) || Object.values(fields).some(item => typeof item !== "string" || item.length > 1024 || /[\0\r\n]/.test(item)))
    throw new Error("Invalid inspection filters.");
  const f = fields as Record<string, string>;
  if (typeof f.facet !== "string") throw new Error("Choose an inspection facet.");
  const specific = f.entity === "catalog" ? ["ownerId"] : f.entity === "cortex" ? ["search", "group", "moduleId", "row", "offset"]
    : ["search", "region", "connectedTo", "membersOf", "sourceRegion", "targetRegion", "activationBand", "zoom"];
  if (Object.keys(f).some(key => !["entity", "facet", "regionId", ...specific].includes(key)))
    throw new Error("These filters do not belong to the selected source. Clear them or select their source.");
  const scope = f.regionId ? { regionId: f.regionId } : {};
  if (f.entity === "catalog") {
    if (!["overview", "all", "members", "owner"].includes(f.facet)) throw new Error("Choose a catalog facet.");
    if (f.facet === "owner" && !f.ownerId) throw new Error("Choose an exact owner.");
    return { ...scope, entity: "catalog", catalogFacet: f.facet as WholeBrainInspectionQuery["catalogFacet"], ...(f.ownerId ? { ownerId: f.ownerId } : {}) };
  }
  if (f.entity === "cortex") {
    if (!["modules", "rows", "elements", "links", "boundaries"].includes(f.facet)) throw new Error("Choose a cortical facet.");
    if (["rows", "elements", "links"].includes(f.facet) && !f.moduleId) throw new Error("Choose an exact stored module.");
    for (const key of ["row", "offset"]) {
      const operand = f[key];
      if (operand && (!/^(0|[1-9][0-9]*)$/.test(operand) || !Number.isSafeInteger(Number(operand)))) throw new Error("Invalid stored row or offset.");
    }
    return { ...scope, entity: "cortex", cortex: { entity: f.facet as NonNullable<WholeBrainInspectionQuery["cortex"]>["entity"], ...(f.moduleId ? { moduleId: f.moduleId } : {}),
      ...(f.search ? { search: f.search } : {}), ...(f.group ? { group: f.group } : {}), ...(f.row ? { row: Number(f.row) } : {}), ...(f.offset ? { offset: Number(f.offset) } : {}) } };
  }
  if (f.entity !== "substrate" || !["overview", "neurons", "assemblies", "synapses"].includes(f.facet)) throw new Error("Choose an inspection source and facet.");
  if (f.activationBand && !["quiet", "medium", "high"].includes(f.activationBand)) throw new Error("Invalid activation band.");
  const zoom = f.zoom ? Number(f.zoom) : f.facet === "overview" ? 0 : 1;
  if (!Number.isFinite(zoom) || zoom < 0 || zoom > 1) throw new Error("Invalid substrate zoom.");
  return { ...scope, entity: "substrate", substrate: { entity: f.facet as NonNullable<WholeBrainInspectionQuery["substrate"]>["entity"], zoom,
    ...Object.fromEntries(["search", "region", "connectedTo", "membersOf", "sourceRegion", "targetRegion", "activationBand"].flatMap(key => f[key] ? [[key, f[key]]] : [])) } };
}

export function companionDetailRecords(page: WholeBrainInspectionPage) {
  const metadata = { snapshot: page.snapshot, scope: page.scope, catalog: page.catalog, evidence: page.evidence,
    sparseAliases: page.sparseAliases, cortex: page.cortex ? { ...page.cortex, records: undefined } : null,
    substrate: page.substrate ? { ...page.substrate, neurons: undefined, assemblies: undefined, synapses: undefined, clusters: undefined } : null };
  const source: unknown[] = page.entity === "catalog" ? page.records
    : page.entity === "cortex" ? page.cortex?.records ?? []
    : [...(page.substrate?.neurons ?? []), ...(page.substrate?.assemblies ?? []), ...(page.substrate?.synapses ?? []), ...(page.substrate?.clusters ?? [])];
  return [metadata, ...source, ...page.anchors].map((record, index) => {
    const r = record as Record<string, unknown>;
    return { id: `detail:${index}`, kind: "detail", label: index === 0 ? "Committed source, inventory and evidence"
      : String(r.label ?? r.canonicalAlias ?? r.module ?? r.id ?? `Stored record ${index}`), detail: JSON.stringify(record, null, 2) };
  });
}
