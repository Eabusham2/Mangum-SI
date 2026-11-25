import { createHash } from "node:crypto";
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import { describe, expect, it } from "vitest";
import { checkedUltraStore, checkedUltraStoreSourceText } from "../src/main/executionCheckpointPortability";
import { UltraNativeHostTreeWire } from "../src/main/ultraNativeTreeWire";
import { omitNativeJsonObjectMember } from "../src/main/nativeJsonValues";

const engine = process.env.OMNI_ULTRA_METADATA_WIRE_SOURCE_ENGINE;
describe.skipIf(!engine)("actual retained native host wire, read-only and no model", () => {
  it("recovers exact metadata SHA including actual Python float lexemes", async () => {
    const text = await readFile(join(engine!, "brain.json"), "utf8"), metadata = JSON.parse(text);
    const manifest = await checkedUltraStore(engine!, "host", metadata.ultra_state.pointer);
    const tree = new UltraNativeHostTreeWire(checkedUltraStoreSourceText(manifest));
    const body = tree.json("metadata");
    expect(body).toBe(omitNativeJsonObjectMember(text, "ultra_state"));
    expect(createHash("sha256").update(body).digest("hex")).toBe(metadata.ultra_state.metadataSha256);
    expect(tree.integer("revision")).toBe(metadata.ultra_state.pointer.revision);
  }, 60_000);
});
