import { spawnSync } from "node:child_process";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { nativeCoreInventory, nativeArchitectureSha256, type NativeArchitectureDescriptor } from "../src/main/nativeCoreInventory";
import { ultraRegionalHeadLayout } from "../src/main/ultraNativeInventory";
import { makeUltraNativeArchitecture, ultraFreshInventory, ultraNativeArchitectureSha256,
  validateUltraNativeArchitectureDescriptor, validateUltraNativeShape, type UltraNativeArchitectureDescriptor } from "../src/main/ultraNativeArchitecture";

const fixturePath = new URL("./fixtures/ultra/native-architecture-v3.json", import.meta.url);
const fixtures = JSON.parse(readFileSync(fixturePath, "utf8")) as [UltraNativeArchitectureDescriptor, UltraNativeArchitectureDescriptor];
const copy = <T>(value: T): T => JSON.parse(JSON.stringify(value)) as T;
const rehash = (value: UltraNativeArchitectureDescriptor) => ({ ...value, sha256: ultraNativeArchitectureSha256(value) });

describe("internal Ultra descriptor3: exact fresh source layout, not runtime availability", () => {
  it("matches each Python-produced padded layout and canonical SHA, including Unicode key order", () => {
    for (const fixture of fixtures) {
      expect(ultraFreshInventory(fixture.shape)).toEqual(fixture.inventory);
      expect(makeUltraNativeArchitecture(fixture.shape, fixture.sizing)).toEqual(fixture);
      expect(ultraNativeArchitectureSha256(fixture)).toBe(fixture.sha256);
      expect(validateUltraNativeArchitectureDescriptor(fixture)).toEqual(fixture);
    }
  });

  it("revalidates the fixture with the actual Torch-free Python descriptor3 implementation", () => {
    const script = [
      "import json,pathlib,sys,types",
      "p=types.ModuleType('ultra_node_architecture_fixture');p.__path__=['engine/omni_core'];sys.modules[p.__name__]=p",
      "from ultra_node_architecture_fixture.ultra_native_architecture import make_ultra_native_architecture,validate_ultra_native_architecture",
      "from ultra_node_architecture_fixture.ultra_native_regional_layout import regional_head_layout",
      "from ultra_node_architecture_fixture.native_action_kinds import ACTION_KINDS",
      "rows=json.loads(pathlib.Path(sys.argv[1]).read_text())",
      "assert all(make_ultra_native_architecture(row['shape'],row['sizing'])==row==validate_ultra_native_architecture(row) for row in rows)",
      "assert 'torch' not in sys.modules",
      "print(json.dumps([dict(sha256=row['sha256'],heads=regional_head_layout(row['shape']['dModel'],row['shape']['modalityChannels'],len(ACTION_KINDS))) for row in rows]))"
    ].join(";");
    const executable = process.env.OMNI_TEST_PYTHON || (process.platform === "win32" ? "python" : "python3");
    const result = spawnSync(executable, ["-c", script, fileURLToPath(fixturePath)], { encoding: "utf8", timeout: 10000 });
    expect(result.error).toBeUndefined();
    expect(result.status, result.stderr).toBe(0);
    expect(JSON.parse(result.stdout)).toEqual(fixtures.map((fixture) => ({ sha256: fixture.sha256,
      heads: ultraRegionalHeadLayout(fixture.shape.dModel, fixture.shape.modalityChannels, 8) })));
  });

  it("counts all shared heads/controls and no fabricated fresh memory or router contacts", () => {
    const value = ultraFreshInventory(fixtures[0].shape);
    expect(value.regionalHeadOwners).toBe(14);
    expect(value.projectionOwners).toBe(154);
    expect(value.learnedCellControlCount).toBe(6 * 20 * fixtures[0].shape.dModel);
    expect(value.packedConnectionBytes).toBe(value.packedSignBytes + value.packedStrengthBytes + value.packedResistanceBytes);
    expect(value.creditRemainderBytes).toBe(2 * value.logicalParameters);
    expect(value.freshRouterContacts).toBe(0); expect(value.freshMemoryRows).toBe(0);
    expect(value).not.toHaveProperty("runtimeAvailable"); expect(value).not.toHaveProperty("measuredQuality");
  });

  it("rejects shape fields, integer coercion, invalid native geometry and unsafe arithmetic", () => {
    for (const candidate of [null, [], { ...fixtures[0].shape, extra: 1 }, { ...fixtures[0].shape, dModel: true },
      { ...fixtures[0].shape, dModel: "64" }, { ...fixtures[0].shape, nHeads: 3 }, { ...fixtures[0].shape, dModel: 1.5 },
      { ...fixtures[0].shape, vocabSize: 262 }, { ...fixtures[0].shape, workspaceLatents: 8191 },
      { ...fixtures[0].shape, imageSize: 9 }, { ...fixtures[0].shape, liquidMode: "other" },
      { ...fixtures[0].shape, layers: Number.MAX_SAFE_INTEGER + 1 }]) {
      expect(() => validateUltraNativeShape(candidate)).toThrow();
    }
    expect(() => ultraFreshInventory({ ...fixtures[0].shape, feedForward: Number.MAX_SAFE_INTEGER })).toThrow();
    expect(() => ultraRegionalHeadLayout(2 ** 31, 16, 8)).toThrow();
  });

  it("rejects unknown top-level fields, wrong profiles, external weights and invented quality", () => {
    for (const change of [{ extra: true }, { runtimeAvailable: true }, { hardwareTier: "workstation" },
      { runtimeProfile: "another" }, { qualityEvidence: "verified" }, { externalPretrainedWeights: true },
      { architecture: "AnotherModel" }, { formatVersion: 2 }, { formatVersion: "3" }, { foundationModelId: "external" }]) {
      const candidate = { ...copy(fixtures[0]), ...change } as UltraNativeArchitectureDescriptor;
      expect(() => validateUltraNativeArchitectureDescriptor(rehash(candidate))).toThrow();
    }
  });

  it("rejects forged inventories, stale hashes and unsafe/nested sizing", () => {
    for (const change of [{ regionalHeadOwners: 13 }, { packedStrengthBytes: true }, { packedResistanceBytes: -1 },
      { freshMemoryRows: 1 }, { anotherCount: 0 }]) {
      const candidate = copy(fixtures[0]); Object.assign(candidate.inventory, change);
      expect(() => validateUltraNativeArchitectureDescriptor(rehash(candidate))).toThrow("inventory");
    }
    expect(() => validateUltraNativeArchitectureDescriptor({ ...fixtures[0], sha256: "0".repeat(64) })).toThrow("hash");
    for (const selected of [{ nested: {} }, { array: [] }, { unsafe: Number.MAX_SAFE_INTEGER + 1 }, { fraction: .5 },
      { nonfinite: Infinity }, { undefined: undefined }, { function: () => 1 }, { invalidUnicode: "\ud800" }]) {
      expect(() => makeUltraNativeArchitecture(fixtures[0].shape, selected)).toThrow();
    }
  });

  it("does not execute accessor/toJSON objects or accept hidden/symbol fields", () => {
    let called = 0;
    const accessor = Object.defineProperty({}, "dModel", { enumerable: true, get() { called += 1; return 64; } });
    expect(() => validateUltraNativeShape(accessor)).toThrow();
    expect(() => makeUltraNativeArchitecture(fixtures[0].shape, { toJSON() { called += 1; return {}; } })).toThrow();
    const symbol = { ...fixtures[0], [Symbol("hidden")]: 1 };
    const hidden = Object.defineProperty(copy(fixtures[0]), "hidden", { value: 1 });
    expect(() => validateUltraNativeArchitectureDescriptor(symbol)).toThrow();
    expect(() => validateUltraNativeArchitectureDescriptor(hidden)).toThrow();
    expect(called).toBe(0);
  });

  it("detaches/freezes trusted output and leaves v1/v2 descriptor bytes exactly unchanged", () => {
    const source = copy(fixtures[0]); const value = makeUltraNativeArchitecture(source.shape, source.sizing);
    source.shape.dModel = 128; source.sizing.policy = "changed";
    expect(value).toEqual(fixtures[0]); expect(Object.isFrozen(value)).toBe(true);
    expect(Object.isFrozen(value.shape)).toBe(true); expect(Object.isFrozen(value.inventory)).toBe(true); expect(Object.isFrozen(value.sizing)).toBe(true);
    const expected = ["7caef23bd630bb834fe0c03bad59472466ebe4814e423060b872f1cb9e9dc7a2", "461e65e7b9289a1a5a3803c44bd6cc29b7ebe170f9f64c02e56caf25ae76128d"];
    for (const version of [1, 2] as const) {
      const old: Omit<NativeArchitectureDescriptor, "sha256"> = { format: "omni-main-selected-native-architecture", formatVersion: version,
        architecture: "OmniCortex", externalPretrainedWeights: false, hardwareTier: "personal", shape: fixtures[0].shape,
        inventory: nativeCoreInventory(fixtures[0].shape, undefined, version), sizing: fixtures[0].sizing,
        qualityEvidence: "unmeasured-native-quality-deferred" };
      expect(nativeArchitectureSha256(old)).toBe(expected[version - 1]);
    }
  });
});
