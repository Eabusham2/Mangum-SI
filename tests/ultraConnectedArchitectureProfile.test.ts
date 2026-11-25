/** Pure main/engine preflight parity; no model, brain, training or UI. */
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { ultraConnectedBridgeInventory, ultraConnectedBridgeLayout,
  type UltraConnectedParentGeometry, type UltraConnectedShape } from "../src/main/ultraConnectedArchitectureProfile";

const cases: Array<{ parents: UltraConnectedParentGeometry[]; shape: UltraConnectedShape }> = [
  { parents: [{ dModel: 1, vsaDimensions: 16 }], shape: { ideaDimensions: 1, vsaDimensions: 16,
    routerNeurons: 2, modalityChannels: 1, liquidMode: "cfc" } },
  { parents: [{ dModel: 3, vsaDimensions: 17 }, { dModel: 5, vsaDimensions: 33 }],
    shape: { ideaDimensions: 8, vsaDimensions: 50, routerNeurons: 7, modalityChannels: 3, liquidMode: "ltc" } },
  { parents: [{ dModel: 64, vsaDimensions: 256 }, { dModel: 128, vsaDimensions: 512 }, { dModel: 96, vsaDimensions: 384 }],
    shape: { ideaDimensions: 288, vsaDimensions: 1152, routerNeurons: 128, modalityChannels: 32, liquidMode: "cfc" } }
];

describe("connected Ultra actual NEW bridge layout", () => {
  it("matches the Torch-free engine constructor helper, including every byte stream and bias-free recall", () => {
    const script = `import importlib,json,pathlib,sys,types
root=pathlib.Path(sys.argv[1])
package=types.ModuleType("ultra_main_connected_profile_fixture")
package.__path__=[str(root/"engine"/"omni_core")]
sys.modules[package.__name__]=package
helper=importlib.import_module(package.__name__+".ultra_connected_layout")
rows=json.loads(sys.argv[2])
result=[{"layout":list(helper.connected_bridge_layout(row["parents"],row["shape"])),"inventory":helper.connected_bridge_inventory(row["parents"],row["shape"])} for row in rows]
assert "torch" not in sys.modules, "main preflight imported the neural runtime"
print(json.dumps(result))`;
    const root = fileURLToPath(new URL("..", import.meta.url));
    const executable = process.env.OMNI_TEST_PYTHON || (process.platform === "win32" ? "python" : "python3");
    const result = spawnSync(executable, ["-B", "-c", script, root, JSON.stringify(cases)], {
      encoding: "utf8", timeout: 10000, maxBuffer: 4 * 1024 * 1024
    });
    expect(result.status, result.stderr || String(result.error ?? "")).toBe(0);
    const engine = JSON.parse(result.stdout) as Array<{ layout: unknown; inventory: unknown }>;
    expect(engine).toHaveLength(cases.length);
    for (const [index, row] of cases.entries()) {
      expect(ultraConnectedBridgeLayout(row.parents, row.shape)).toEqual(engine[index]!.layout);
      expect(ultraConnectedBridgeInventory(row.parents, row.shape)).toEqual(engine[index]!.inventory);
    }
  });

  it("counts only real new bridges while keeping all parent widths and prior owners separate", () => {
    for (const row of cases) {
      const layouts = ultraConnectedBridgeLayout(row.parents, row.shape), inventory = ultraConnectedBridgeInventory(row.parents, row.shape);
      const count = row.parents.length;
      expect(inventory.projectionOwners).toBe(3 * count * (count - 1) + count + (row.shape.liquidMode === "ltc" ? 26 : 24));
      expect(layouts.some(layout => layout.name.startsWith("decoder."))).toBe(false);
      expect(layouts.filter(layout => layout.name.startsWith("recall_projections.")).every(layout => layout.biasColumns === 0)).toBe(true);
      expect(inventory.newCorticalControlOwners).toBe(0);
      expect(inventory.newRecurrentContacts).toBe(0);
      expect(inventory.newMemoryRows).toBe(0);
      expect(inventory.newRouterActivityBytes).toBe(16 * row.shape.routerNeurons + 32);
      expect(inventory.packedConnectionBytes).toBe(inventory.packedSignBytes + inventory.packedStrengthBytes + inventory.packedResistanceBytes);
    }
  });

  it("refuses omitted/retuned parent geometry, unknown fields, executable getters and unsafe arithmetic", () => {
    const row = cases[1]!;
    expect(() => ultraConnectedBridgeInventory(row.parents, { ...row.shape, ideaDimensions: 9 })).toThrow("parent widths");
    expect(() => ultraConnectedBridgeInventory([], row.shape)).toThrow("ordered preserved parent");
    expect(() => ultraConnectedBridgeInventory([{ dModel: 0, vsaDimensions: 1 }], row.shape)).toThrow("safe integers");
    expect(() => ultraConnectedBridgeInventory([{ ...row.parents[0]!, extra: 1 }] as unknown as UltraConnectedParentGeometry[], row.shape)).toThrow("closure");
    let called = false;
    const getter = { get dModel() { called = true; return 8; }, vsaDimensions: 50 };
    expect(() => ultraConnectedBridgeInventory([getter], row.shape)).toThrow("closure");
    expect(called).toBe(false);
    expect(() => ultraConnectedBridgeInventory([{ dModel: Number.MAX_SAFE_INTEGER, vsaDimensions: 16 }], {
      ...row.shape, ideaDimensions: Number.MAX_SAFE_INTEGER, vsaDimensions: 16
    })).toThrow("safe integers");
  });
});
