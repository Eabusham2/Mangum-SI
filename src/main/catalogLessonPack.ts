import { catalogActionInputs } from "./catalogActionInputs";
import type { DeclaredCapabilityPack } from "./learningCapabilityPack";
import { localTeacherCanonical, localTeacherHash } from "./localTeacherFormat";

type Records = DeclaredCapabilityPack["records"];
const inputs = catalogActionInputs();

/** Declared examples, never permission grants, host calls or observations. */
export function declaredCatalogLessonPack(id: string, records: Records): DeclaredCapabilityPack {
  const routes = new Map<string, Set<string>>();
  for (const { toolId, action } of records) {
    if (!toolId || !action || !inputs.get(toolId)?.[action]) throw new Error(`No catalog input schema for ${toolId}/${action}`);
    if (!routes.has(toolId)) routes.set(toolId, new Set());
    routes.get(toolId)!.add(action);
  }
  const schemas = [...routes].map(([toolId, actions]) => ({
    // Model a reviewed example. Actual routing uses the brain's live permissions;
    // the declaration neither reads nor changes a saved grant.
    id: toolId, grant: "ask",
    actions: [...actions], actionInputSchemas: Object.fromEntries([...actions].map(action => [action, inputs.get(toolId)![action]]))
  }));
  const body = { format: "omni-declared-capability-pack", version: 1, id, sourceKind: "project-authored-declared-examples",
    executedHostActions: false, preferenceLabels: false, rewardModel: false, license: "PolyForm-Noncommercial-1.0.0-or-commercial-license",
    provenanceUrl: "https://github.com/Eabusham2/Omni-AGI", schemas, records };
  return { ...body, sha256: localTeacherHash(localTeacherCanonical(body)) } as DeclaredCapabilityPack;
}
