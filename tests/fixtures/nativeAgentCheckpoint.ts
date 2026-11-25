/** Structural Worker bytes for Main's real selected-checkpoint validation.
 * The tiny tensors are not learned state and must never run a decoder. */
import { mkdir, readFile, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { InstanceResumeFrontier } from "../../src/shared/instanceLifecycle";
import type { StructuredAction } from "../../src/shared/types";
import { chatCanonical, chatHash } from "./chatOutputReceive";

export async function writeNativeAgentCheckpoint(engine: string, brainId: string, input: string,
  frontier: InstanceResumeFrontier, selected: StructuredAction) {
  const { checkpointId, turnId, lastStreamSequence } = frontier;
  const directory = join(engine, ".execution", checkpointId), diagnostic = join(directory, "diagnostic");
  await mkdir(diagnostic, { recursive: true });
  const tensor = (name: string): Buffer => {
    const json = JSON.stringify({ [name]: { dtype: "U8", shape: [1], data_offsets: [0, 1] } });
    const header = Buffer.from(json.padEnd(Math.ceil(json.length / 8) * 8, " ")), prefix = Buffer.alloc(8);
    prefix.writeBigUInt64LE(BigInt(header.length));
    return Buffer.concat([prefix, header, Buffer.of(1)]);
  };
  const seal = (bytes: Buffer) => ({ sha256: chatHash(bytes), bytes: bytes.length });
  const writeTensor = async (path: string, name: string) => {
    const bytes = tensor(name); await writeFile(path, bytes); return seal(bytes);
  };
  const databasePath = join(diagnostic, "changed.sqlite"), database = new DatabaseSync(databasePath);
  try { database.exec("CREATE TABLE original (owner TEXT, block INTEGER, positions BLOB, codes BLOB, PRIMARY KEY(owner,block)) WITHOUT ROWID"); }
  finally { database.close(); }
  const core = await writeTensor(join(engine, "core.safetensors"), "fixture");
  const binding = { brainId, turnId, coreSha256: core.sha256, attentionEpoch: 0 }, bindingId = chatHash(chatCanonical(binding));
  const journal = chatCanonical({ format: "omni-core-delta-resume-1", bindingId, includeState: false, owners: [],
    parallelTopology: [], sparseContainers: [], files: {
      "changed.sqlite": seal(await readFile(databasePath)),
      "controls.safetensors": await writeTensor(join(diagnostic, "controls.safetensors"), "fixture")
    } });
  await writeFile(join(diagnostic, "manifest.json"), journal);
  const actionId = selected.actionId!, actions = [selected], written = "";
  const inbox = { format: "omni-chat-observation-frontier", version: 2, brainId, turnId,
    expected: { [actionId]: ["agent.fork", "start"] }, seen: [], awaiting: [actionId], pending: [], receipts: {}, waitSeconds: 30 };
  const manifest = chatCanonical({ format: "omni-native-execution-checkpoint", version: 2, brainId, checkpointId, status: "suspended",
    binding, bindingId, frontier, phase: "selected-replay", minimumContextTokens: 1, backend: "cpu",
    worker: { brainId, turnId, lastStreamSequence, publishedText: written, actions, inbox },
    presentation: { input, publishedText: written, actions },
    files: { "t-0.safetensors": { ...await writeTensor(join(directory, "t-0.safetensors"), "activity"), shape: [1], dtype: "torch.uint8", device: "cpu" } },
    payload: { kind: "map", entries: [["globalRng", { kind: "map", entries: [
      ["cpu", { kind: "tensor", file: "t-0.safetensors" }], ["device", "cpu"], ["accelerator", null]
    ] }]] }, journal: { bindingId, manifestSha256: chatHash(journal) },
    neuralFiles: { "core.safetensors": core, "plasticity.safetensors": await writeTensor(join(engine, "plasticity.safetensors"), "fixture") }
  });
  const manifestSha256 = chatHash(manifest);
  await writeFile(join(directory, `m-${manifestSha256}.json`), manifest);
  await writeFile(join(engine, ".execution", "active.json"), chatCanonical({ brainId, checkpointId, manifestSha256 }));
}
