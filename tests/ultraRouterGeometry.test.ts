import { describe, expect, it } from "vitest";
import { validateUltraRouterGeometry } from "../src/main/ultraRouterGeometry";

function header() {
  return { format: "omni-ultra-native-router-geometry", version: 1, domainOwner: "native-domain", targetPaths: ["router"],
    inputOwnerId: "input", outputOwnerId: "output", recurrenceOwnerId: "recurrence", baseNeurons: 3, baseRegionEnds: [3],
    neurons: 6, regionEnds: [3, 4, 6], records: [
      { ordinal: 0, neuronsBefore: 3, neuronsAfter: 4, regionEndsBefore: [3], regionSizes: [1], rngBefore: "0011", rngAfter: "2233" },
      { ordinal: 1, neuronsBefore: 4, neuronsAfter: 6, regionEndsBefore: [3, 4], regionSizes: [2], rngBefore: "4455", rngAfter: "6677" }] };
}

describe("closed actual Ultra router geometry journal", () => {
  it("preserves the original construction size and every ordered appended region", () => {
    const source = header(); expect(validateUltraRouterGeometry(source, 3)).toBe(source);
    expect(source.baseNeurons).toBe(3); expect(source.neurons).toBe(6);
    expect(() => validateUltraRouterGeometry(source, 6)).toThrow("original");
  });
  it("rejects missing, reordered, truncated and malformed construction frontiers", () => {
    const mutations = [
      (source: ReturnType<typeof header>) => { source.records[1]!.neuronsBefore = 3; },
      (source: ReturnType<typeof header>) => { source.records[1]!.ordinal = 0; },
      (source: ReturnType<typeof header>) => { source.records[1]!.regionSizes = [1]; },
      (source: ReturnType<typeof header>) => { source.records[1]!.rngAfter = "not-a-private-RNG"; },
      (source: ReturnType<typeof header>) => { source.records.pop(); },
      (source: ReturnType<typeof header>) => { source.regionEnds = [3, 6]; },
      (source: ReturnType<typeof header>) => { source.targetPaths = ["../router"]; },
      (source: ReturnType<typeof header>) => { Object.assign(source.records[0]!, { hidden: true }); },
    ];
    for (const mutate of mutations) { const source = header(); mutate(source); expect(() => validateUltraRouterGeometry(source, 3)).toThrow(); }
  });
});
