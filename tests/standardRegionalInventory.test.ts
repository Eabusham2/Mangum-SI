import { spawnSync } from "node:child_process";
import { describe, expect, it } from "vitest";
import { standardRegionalGeometry, standardRegionalInventory, standardRegionalLayout } from "../src/main/standardRegionalInventory";

describe("new Standard regional native16 layout; no runtime availability claim", () => {
  it("matches the actual Torch-free Python layout and byte inventory", () => {
    const cases = [[3, 2, 2, 1, 4, 1], [4, 3, 3, 2, 4, 7], [32, 2, 2, 1, 8, 3], [61, 3, 4, 3, 4, 9]];
    const script = ["import json,sys,types", "p=types.ModuleType('standard_inventory_fixture');p.__path__=['engine/omni_core'];sys.modules[p.__name__]=p",
      "from standard_inventory_fixture.standard_regional_layout import standard_regional_geometry,standard_regional_layout,standard_regional_inventory",
      "rows=json.loads(sys.argv[1])", "assert 'torch' not in sys.modules",
      "print(json.dumps([dict(geometry=standard_regional_geometry(w,r,n),layout=list(standard_regional_layout(w,r,n)),inventory=standard_regional_inventory(w,r,n,batch=b,element_bytes=e,sequence_tokens=s)) for w,r,n,b,e,s in rows]))"].join(";");
    const executable = process.env.OMNI_TEST_PYTHON || (process.platform === "win32" ? "python" : "python3");
    const result = spawnSync(executable, ["-c", script, JSON.stringify(cases)], { encoding: "utf8", timeout: 10000 });
    expect(result.error).toBeUndefined(); expect(result.status, result.stderr).toBe(0);
    expect(JSON.parse(result.stdout)).toEqual(cases.map(([width, regions, revisits, batch, elementBytes, sequenceTokens]) => ({
      geometry: standardRegionalGeometry(width!, regions!, revisits!), layout: [...standardRegionalLayout(width!, regions!, revisits!)],
      inventory: standardRegionalInventory(width!, regions!, revisits!, { batch, elementBytes, sequenceTokens }) })));
  });

  it("counts both directions, row padding, retained state and independent candidate storage", () => {
    const inventory = standardRegionalInventory(3);
    expect(inventory).toMatchObject({ owners: 11, logicalContacts: 135, packedSignBytes: 45, connectionStateBytes: 135,
      packedLearnedStateBytes: 180, regionalStateBytes: 48, regionalCandidateBytes: 48,
      regionalOrdinaryStateBytes: 48, regionalBestPickStateBytes: 96 });
    expect(standardRegionalInventory(3, 2, 2, { bestPick: true })).toMatchObject({ regionalStateBytes: 96,
      regionalRecentInputBytes: 24, regionalCompartmentBytes: 48 });
    expect([...standardRegionalLayout(3)].map(row => row.path)).toEqual([
      "decoder.standard_regional.input.r0", "decoder.standard_regional.input.r1",
      "decoder.standard_regional.bridge.r0_to_r1", "decoder.standard_regional.bridge.r1_to_r0",
      "decoder.standard_regional.query", "decoder.standard_regional.key", "decoder.standard_regional.output",
      "decoder.standard_regional.dynamics.r0", "decoder.standard_regional.branches.r0",
      "decoder.standard_regional.dynamics.r1", "decoder.standard_regional.branches.r1"]);
    expect(inventory).not.toHaveProperty("runtimeAvailable");
    expect(inventory).not.toHaveProperty("measuredQuality");
  });

  it("refuses invalid geometry and unsafe arithmetic without allocating a layout", () => {
    for (const width of [0, -1, 1.5, Infinity, Number.MAX_SAFE_INTEGER]) expect(() => standardRegionalGeometry(width)).toThrow();
    for (const regions of [0, 1, 2.5, Number.MAX_SAFE_INTEGER]) expect(() => standardRegionalGeometry(3, regions)).toThrow();
    expect(() => standardRegionalGeometry(3, 2, 1)).toThrow();
    expect(() => standardRegionalInventory(3, 2, 2, { batch: Number.MAX_SAFE_INTEGER })).toThrow();
    expect(() => standardRegionalInventory(3, 2, 2, { elementBytes: 0 })).toThrow();
  });
});
