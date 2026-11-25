/** Closed structural metadata fixtures only, not live or complete-parent authority. */
import { createHash } from "node:crypto";
import { spawnSync } from "node:child_process";
import { describe, expect, it } from "vitest";
import { componentEnginePath, validateConnectedCompleteHeader } from "../src/main/ultraConnectedCompleteHeader";
import { wholeBrainCatalogCanonical } from "../src/main/wholeBrainCatalogPortability";
import { ultraAsciiJson } from "../src/shared/ultraQualifiedIdentity";

const hash = (value: string): string => createHash("sha256").update(value).digest("hex");
const pointer = (owner: string) => ({ format: "omni-ultra-state-pointer", version: 1, owner,
  generation: "gen-" + "a".repeat(32), revision: 2, manifestSha256: "b".repeat(64) });
function fixture() {
  const original = { format: "omni-ultra-complete-brain-state", version: 1,
    pointer: pointer("brain-ultra-complete:" + hash("source-A")), metadataSha256: "c".repeat(64) };
  const body = { format: "omni-ultra-connected-ownership", version: 2, bridgeRegionId: "bridge",
    components: [{ regionId: "region-é", parentIds: ["source-A"], completeSha256: "d".repeat(64), runtimeSha256: "e".repeat(64),
      nativeOwnerIds: ["native-é"], qualifiedOwnerAddresses: [["region-é", "native-é"]] },
    { regionId: "bridge", parentIds: ["bridge"], completeSha256: "f".repeat(64), runtimeSha256: "e".repeat(64),
      nativeOwnerIds: ["bridge-owner"], qualifiedOwnerAddresses: [["bridge", "bridge-owner"]] }] };
  return { format: "omni-ultra-connected-complete-components", version: 1,
    ownership: { ...body, sha256: hash(ultraAsciiJson(JSON.parse(wholeBrainCatalogCanonical(body)))) },
    neural: { format: "omni-ultra-native-neural-component", version: 1, pointer: pointer("brain-ultra:" + hash("bridge")) },
    bridge: { nativeIdentity: { format: "omni-ultra-native-construction-identity", version: 1, constructionOwner: "bridge" },
      memory: { format: "omni-ultra-native-memory-component", version: 1, pointer: pointer("bridge-memory"), counts: { neurons: 1, assemblies: 0, synapses: 0 } } },
    parents: [{ regionId: "region-é", parentIds: ["source-A"], sourceBrainId: "source-A", currentBrainId: "source-A",
      sourceEnginePath: componentEnginePath("region-é", "source"), sourceOriginalParent: original, sourceMetadataSha256: "d".repeat(64),
      currentEnginePath: componentEnginePath("region-é", "current", original.pointer.generation), currentParent: original, currentMetadataSha256: "f".repeat(64) }] };
}
describe("closed recursive Ultra current/source header", () => {
  it("matches the actual stdlib Python validator without importing Torch or constructing a runtime", () => {
    const value = fixture(); expect(validateConnectedCompleteHeader(value)).toEqual(value);
    const script = ["import json,sys,types", "p=types.ModuleType('ultra_header_fixture');p.__path__=['engine/omni_core'];sys.modules[p.__name__]=p",
      "from ultra_header_fixture.ultra_connected_complete_header import validate_connected_complete_header",
      "v=json.load(sys.stdin)", "assert validate_connected_complete_header(v)==v", "assert 'torch' not in sys.modules", "print(json.dumps(v))"].join(";");
    const result = spawnSync(process.env.OMNI_TEST_PYTHON || (process.platform === "win32" ? "python" : "python3"), ["-c", script], { input: JSON.stringify(value), encoding: "utf8", timeout: 10000 });
    expect(result.error).toBeUndefined(); expect(result.status, result.stderr).toBe(0); expect(JSON.parse(result.stdout)).toEqual(value);
  });
  it("rejects mutable current paths, renamed owners, changed source digests and mismatched bridge metadata", () => {
    const old = fixture(); old.parents[0]!.currentEnginePath = componentEnginePath("region-é", "source").replace("/source/", "/current/");
    expect(() => validateConnectedCompleteHeader(old)).toThrow("immutable path");
    const renamed = fixture(); renamed.parents[0]!.currentBrainId = "another";
    expect(() => validateConnectedCompleteHeader(renamed)).toThrow("complete parent identity");
    const source = fixture(); source.parents[0]!.sourceMetadataSha256 = "0".repeat(64);
    expect(() => validateConnectedCompleteHeader(source)).toThrow("original/current source");
    const value = fixture();
    expect(() => validateConnectedCompleteHeader(value, { ultra_connected: value, mutable_state: value.neural,
      substrate: { persistence: value.bridge.memory }, nativeIdentity: { ...value.bridge.nativeIdentity, constructionOwner: "another" } })).toThrow("global bridge");
    expect(() => componentEnginePath("region-é", "current")).toThrow("immutable parent generation");
  });
});
