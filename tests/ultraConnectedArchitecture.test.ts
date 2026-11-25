/** Structural descriptor parity only; synthetic census is NOT main authority. */
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { fileURLToPath } from "node:url";
import { describe, expect, it } from "vitest";
import { makeUltraNativeArchitecture } from "../src/main/ultraNativeArchitecture";
import { makeUltraConnectedNativeArchitecture, validateUltraConnectedNativeArchitectureDescriptor,
  type UltraConnectedArchitectureParent } from "../src/main/ultraConnectedArchitecture";
import { ULTRA_ACTUAL_INVENTORY_KEYS, type UltraActualInventory } from "../src/main/ultraPersistedResourceCensus";
import type { NativeArchitectureShape } from "../src/main/nativeCoreInventory";

const sha = (value: string) => createHash("sha256").update(value).digest("hex");
function source(width: number, id: string): UltraConnectedArchitectureParent {
  const shape: NativeArchitectureShape = { dModel: width, layers: 2, feedForward: 3 * width, nHeads: 4, vsaDimensions: 4 * width,
    routerNeurons: 4, modalityChannels: 2, imageSize: 8, audioSamples: 4, videoFrames: 2, workingMemoryItems: 32, workspaceLatents: 8, vocabSize: 261, liquidMode: "cfc" };
  const architecture = makeUltraNativeArchitecture(shape, {});
  const actualInventory = Object.fromEntries(ULTRA_ACTUAL_INVENTORY_KEYS.map(key => [key, 0])) as unknown as Record<string, number>;
  Object.assign(actualInventory, { projectionOwners: architecture.inventory.projectionOwners + 2, corticalOwners: 1, recurrentOwners: 1,
    activityOwners: 4, logicalProjectionParameters: architecture.inventory.logicalParameters + 17,
    allocatedConnectionSlots: architecture.inventory.logicalParameters + 30, parallelContactSlots: 30, activeParallelContacts: 17,
    packedSignBytes: architecture.inventory.packedSignBytes + 16, packedStrengthBytes: architecture.inventory.packedStrengthBytes + 20,
    packedResistanceBytes: architecture.inventory.packedResistanceBytes + 16, parallelEndpointBytes: 30 * 25,
    creditRemainderBytes: architecture.inventory.creditRemainderBytes + 60, rowStabilityBytes: architecture.inventory.rowStabilityBytes,
    learnedCellControlBytes: architecture.inventory.learnedCellControlBytes, neuralLogicalBinaryBytes: 1000000 + width,
    memoryLogicalBinaryBytes: 300000 + width, hostLogicalBinaryBytes: 4096, physicalPayloadBytes: 1200000 + width,
    metadataReserveBytes: 65536, residentUnpagedBytes: 4096, maximumPackedOwnerBytes: architecture.inventory.maximumPackedOwnerBytes,
    minimumPackedTileBytes: architecture.inventory.minimumPackedTileBytes, minimumPackedTileScratchBytes: architecture.inventory.minimumPackedTileScratchBytes,
    corticalReadoutBytesPerToken: architecture.inventory.corticalReadoutBytesPerToken });
  return { regionId: "r-🧠-" + id, parentIds: [id], sourceBrainId: id, architecture, sourceMetadataSha256: sha(id), sourceCatalogSha256: sha(id + ":catalog"),
    sourceComplete: { format: "omni-ultra-complete-brain-state", version: 1, metadataSha256: sha(id + ":metadata"), pointer: {
      format: "omni-ultra-state-pointer", version: 1, owner: "brain-ultra-complete:" + sha(id), generation: "gen-" + sha(id).slice(0, 32), revision: 9, manifestSha256: sha(id + ":manifest") } },
    actualInventory: actualInventory as unknown as UltraActualInventory };
}
const parents = [source(32, "source-a"), source(64, "source-b")];
const shape: NativeArchitectureShape = { ...parents[0]!.architecture.shape, dModel: 96, feedForward: 288, vsaDimensions: 384, routerNeurons: 8 };

describe("distinct preserved native descriptor4", () => {
  it("uses declared current parent width without rewriting immutable birth geometry and matches Python", () => {
    const grown = structuredClone(parents);
    const original = JSON.stringify(grown[0]!.architecture);
    grown[0]!.currentGeometry = { format: "omni-ultra-current-parent-geometry", version: 1, scope: "single",
      geometry: { d_model: 64, d_ff: 192, n_heads: 8, idea_dim: 64 }, geometryTimelineSha256: sha("synthetic-timeline-not-source-authority") };
    const selected = { ...shape, dModel: 128, feedForward: 384 };
    const value = makeUltraConnectedNativeArchitecture(selected, grown, {});
    expect(value.shape.dModel).toBe(128);
    expect(JSON.stringify(value.connected.parents[0]!.architecture)).toBe(original);
    expect(() => makeUltraConnectedNativeArchitecture(shape, grown, {})).toThrow(/geometry/);
    const script = `import importlib,json,pathlib,sys,types
root=pathlib.Path(sys.argv[1]);p=types.ModuleType("ultra_current_geometry_parity");p.__path__=[str(root/"engine"/"omni_core")];sys.modules[p.__name__]=p
h=importlib.import_module(p.__name__+".ultra_connected_architecture");v=json.loads(sys.argv[2]);r=h.make_connected_native_architecture(v["shape"],v["connected"]["parents"],v["sizing"])
assert "torch" not in sys.modules
print(json.dumps(r))`;
    const result = spawnSync(process.env.OMNI_TEST_PYTHON || (process.platform === "win32" ? "python" : "python3"),
      ["-B", "-c", script, fileURLToPath(new URL("..", import.meta.url)), JSON.stringify(value)],
      { encoding: "utf8", timeout: 10000, maxBuffer: 4 * 1024 * 1024 });
    expect(result.status, result.stderr || String(result.error ?? "")).toBe(0);
    expect(JSON.parse(result.stdout)).toEqual(value);
  });

  it("keeps bridge current axes distinct from leaf head geometry and refuses forged scope or shrinking axes", () => {
    const parent = source(32, "nested-parent");
    parent.architecture = makeUltraConnectedNativeArchitecture(shape, parents, {});
    parent.currentGeometry = { format: "omni-ultra-current-parent-geometry", version: 1, scope: "bridge",
      geometry: { d_model: 98, d_ff: 290, n_heads: 4, idea_dim: 98 }, geometryTimelineSha256: sha("synthetic-nested-timeline") };
    const other = source(32, "third-parent");
    const selected = { ...shape, dModel: 130, nHeads: 1, feedForward: 386, vsaDimensions: 512, routerNeurons: 12 };
    expect(makeUltraConnectedNativeArchitecture(selected, [parent, other], {}).shape.dModel).toBe(130);
    const wrongScope = structuredClone(parent); wrongScope.currentGeometry!.scope = "single";
    expect(() => makeUltraConnectedNativeArchitecture(selected, [wrongScope, other], {})).toThrow(/scope/);
    const shrink = structuredClone(parent); shrink.currentGeometry!.geometry.d_model = 94; shrink.currentGeometry!.geometry.idea_dim = 94;
    expect(() => makeUltraConnectedNativeArchitecture(selected, [shrink, other], {})).toThrow(/growing axes/);
    const forged = structuredClone(parent); forged.currentGeometry!.geometryTimelineSha256 = "not-a-digest";
    expect(() => makeUltraConnectedNativeArchitecture(selected, [forged, other], {})).toThrow(/digest/);
  });

  it("matches actual Python helper and canonical hashes without importing the neural runtime", () => {
    const sizing = { policy: "main-current-forest-census-v1", "": "", "𐀀": "supplementary", "\ue000": "private" };
    const result = makeUltraConnectedNativeArchitecture(shape, parents, sizing);
    const script = `import importlib,json,pathlib,sys,types
root=pathlib.Path(sys.argv[1]); package=types.ModuleType("ultra_node_connected_descriptor_fixture"); package.__path__=[str(root/"engine"/"omni_core")]; sys.modules[package.__name__]=package
helper=importlib.import_module(package.__name__+".ultra_connected_architecture")
value=json.loads(sys.argv[2]); result=helper.make_connected_native_architecture(value["shape"],value["parents"],value["sizing"])
assert "torch" not in sys.modules
print(json.dumps(result,ensure_ascii=False))`;
    const response = spawnSync(process.env.OMNI_TEST_PYTHON || (process.platform === "win32" ? "python" : "python3"),
      ["-B", "-c", script, fileURLToPath(new URL("..", import.meta.url)), JSON.stringify({ shape, parents, sizing })],
      { encoding: "utf8", timeout: 10000, maxBuffer: 4 * 1024 * 1024 });
    expect(response.status, response.stderr || String(response.error ?? "")).toBe(0);
    expect(result).toEqual(JSON.parse(response.stdout));
    expect(validateUltraConnectedNativeArchitectureDescriptor(JSON.parse(response.stdout))).toEqual(result);
    expect(result.inventory.newRootPersistedPhysicalPayloadBytes).toBeNull();
    expect(result.inventory.parentActualInventory.projectionOwners).toBe(parents.reduce((count, parent) => count + parent.actualInventory.projectionOwners, 0));
    expect(result.inventory.parentActualInventory.maximumPackedOwnerBytes).toBe(Math.max(...parents.map(parent => parent.actualInventory.maximumPackedOwnerBytes)));
    expect(result.inventory.corticalOwners).toBe(2); // no invented fresh global cortex
  });

  it("refuses omitted actual evidence, renamed source ownership, duplicate aliases and changed bridge maps", () => {
    const value = makeUltraConnectedNativeArchitecture(shape, parents, {});
    const missing = structuredClone(value); delete (missing.connected.parents[0]!.actualInventory as unknown as Record<string, unknown>).hostLogicalBinaryBytes;
    expect(() => validateUltraConnectedNativeArchitectureDescriptor(missing)).toThrow("closure");
    const renamed = structuredClone(parents); renamed[0]!.sourceComplete.pointer.owner = "brain-ultra-complete:" + sha("somebody-else");
    expect(() => makeUltraConnectedNativeArchitecture(shape, renamed, {})).toThrow("brain identity");
    const duplicates = structuredClone(parents); duplicates[1]!.parentIds.push("source-a");
    expect(() => makeUltraConnectedNativeArchitecture(shape, duplicates, {})).toThrow("historical source alias");
    const changed = structuredClone(value); (changed.connected.bridgeInventory as { creditRemainderBytes: number }).creditRemainderBytes--;
    expect(() => validateUltraConnectedNativeArchitectureDescriptor(changed)).toThrow("aggregate differs");
    expect(() => makeUltraConnectedNativeArchitecture({ ...shape, dModel: 128 }, parents, {})).toThrow("parent widths");
    let executed = false;
    const getter = { ...value, get connected() { executed = true; return value.connected; } };
    expect(() => validateUltraConnectedNativeArchitectureDescriptor(getter)).toThrow("closure"); expect(executed).toBe(false);
  });
});
