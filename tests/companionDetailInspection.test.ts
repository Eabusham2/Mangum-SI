import { describe, expect, it } from "vitest";
import { companionDetailQuery, companionDetailRecords } from "../src/main/companionDetailInspection";
import type { WholeBrainInspectionPage } from "../src/shared/wholeBrainInspection";

describe("complete companion committed-source inspection", () => {
  it("keeps exact cortical search/group/row/offset in the source query", () => {
    expect(companionDetailQuery(JSON.stringify({ entity: "cortex", facet: "elements", regionId: "region-1",
      moduleId: "actual.module", row: "0", offset: "96", search: "stored", group: "memory" }))).toEqual({
      entity: "cortex", regionId: "region-1", cortex: { entity: "elements", moduleId: "actual.module",
        row: 0, offset: 96, search: "stored", group: "memory" }
    });
  });
  it("retains ordered pathway and exact substrate filters without inventing identities", () => {
    expect(companionDetailQuery(JSON.stringify({ entity: "substrate", facet: "synapses", sourceRegion: "from",
      targetRegion: "to", connectedTo: "neuron-1", zoom: "1" }))).toEqual({ entity: "substrate", substrate: {
      entity: "synapses", sourceRegion: "from", targetRegion: "to", connectedTo: "neuron-1", zoom: 1
    } });
  });
  it("rejects source paths, source mismatch and unsafe ranges", () => {
    for (const filters of [{ entity: "catalog", facet: "all", search: "ignored" },
      { entity: "catalog", facet: "all", storagePath: "/tmp/other" },
      { entity: "cortex", facet: "rows", moduleId: "actual", row: "-1" }]) {
      expect(() => companionDetailQuery(JSON.stringify(filters))).toThrow();
    }
  });
  it("discloses full stored record attributes and explicit source evidence", () => {
    const record = { id: "neuron-1", label: "Actual neuron", activation: 0.25, uncertainty: 0.8, exposures: 7 };
    const page = { entity: "substrate", snapshot: { coreGeneration: "saved-generation" },
      scope: { id: "region-1" }, catalog: { available: true }, evidence: { liveActivityJoined: false }, anchors: [],
      substrate: { neurons: [record], assemblies: [], synapses: [], clusters: [], totals: { neurons: 1500000 } }
    } as unknown as WholeBrainInspectionPage;
    const details = companionDetailRecords(page);
    expect(JSON.parse(details[1]!.detail)).toEqual(record);
    expect(JSON.parse(details[0]!.detail)).toMatchObject({ snapshot: { coreGeneration: "saved-generation" },
      evidence: { liveActivityJoined: false }, substrate: { totals: { neurons: 1500000 } } });
  });
});
