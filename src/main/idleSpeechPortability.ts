/** Exact selected autonomous-speech files, not a chat or a directory snapshot. */
import { createHash } from "node:crypto";
import { lstat, realpath } from "node:fs/promises";
import { join, resolve } from "node:path";
import { canonicalNativeJsonMember } from "./nativeJsonValues";
import { checkedNativeExecutionPayload, nativeExecutionMember, ultraPointer, validateNativeExecutionTree } from "./executionCheckpointPortability";
import { readWholeBrainCatalogMetadata, wholeBrainCatalogCanonical as canonical, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

type Row = Record<string, any>;
const SHA = /^[a-f0-9]{64}$/, ID = /^[a-f0-9]{32}$/;
const hash = (text: string): string => createHash("sha256").update(text, "utf8").digest("hex");
const matches = (value: unknown, pattern: RegExp): value is string => typeof value === "string" && pattern.test(value);
const count = (value: unknown): value is number => Number.isSafeInteger(value) && (value as number) >= 0;
const text = (value: unknown, bytes: number): value is string => typeof value === "string" && value.length > 0 && !value.includes("\0") && Buffer.byteLength(value, "utf8") <= bytes;
const object = (value: unknown): Row => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Idle speech needs a closed metadata object.");
  return value as Row;
};
const exact = (row: Row, names: string[]): boolean => Object.keys(row).sort().join(",") === [...names].sort().join(",");

export function safeIdleSpeechPath(path: string): boolean {
  return /^idle-speech\/[a-f0-9]{32}\/[a-f0-9]{32}\/(?:m-[a-f0-9]{64}\.json|t-[0-9]+\.safetensors)$/.test(path);
}

function checkedRecord(value: unknown, metadata: Row): Row {
  const row = object(value), fields = ["format", "version", "kind", "brainId", "jobId", "checkpointId", "status", "phase",
    "promptFree", "promptTokenCount", "backend", "source", "binding", "bindingId", "minimumContextTokens", "files", "payload", "ultraRuntimeCompatibility"];
  if (!exact(row, fields) || row.format !== "omni-native-idle-speech-checkpoint" || row.version !== 1 || row.kind !== "ultra" ||
      row.brainId !== metadata.brain_id || !text(row.brainId, 4096) || !matches(row.jobId, ID) || !matches(row.checkpointId, ID) ||
      row.status !== "suspended" || row.phase !== "idle-speech" || row.promptFree !== true || row.promptTokenCount !== 0 ||
      !text(row.backend, 128) || !count(row.minimumContextTokens) || row.minimumContextTokens < 1) throw new Error("Idle speech lost its exact native owner/source frontier.");
  const source = object(row.source), binding = object(row.binding);
  if (!exact(source, ["idleCycleIndex", "attentionEpoch", "traceId", "parameterChecksumBefore", "parameterChecksumAfter"]) ||
      !count(source.idleCycleIndex) || !count(source.attentionEpoch) || !matches(source.traceId, ID) ||
      !matches(source.parameterChecksumBefore, SHA) || !matches(source.parameterChecksumAfter, SHA)) throw new Error("Idle speech lost its original completed cognition source.");
  const bindingFields = ["neural", "memory", "parameterChecksum", "attentionEpoch"];
  if (binding.trustedBackendExtensionsSha256 !== undefined) bindingFields.push("trustedBackendExtensionsSha256");
  if (!exact(binding, bindingFields) || !matches(binding.parameterChecksum, SHA) || binding.attentionEpoch !== source.attentionEpoch ||
      binding.trustedBackendExtensionsSha256 !== undefined && !matches(binding.trustedBackendExtensionsSha256, SHA)) throw new Error("Idle speech learned binding differs.");
  for (const [role, actual] of [["neural", metadata.mutable_state], ["memory", object(metadata.substrate).persistence]] as const) {
    const component = object(binding[role]);
    if (component.format !== `omni-ultra-native-${role}-component` || component.version !== 1 || canonical(component) !== canonical(actual)) throw new Error("Idle speech belongs to another actual native component generation.");
    ultraPointer(component.pointer);
  }
  if (!matches(row.bindingId, SHA) || row.bindingId !== hash(canonical({ brainId: row.brainId, jobId: row.jobId, kind: row.kind, binding }))) throw new Error("Idle speech binding checksum differs.");
  const files = object(row.files);
  for (const [name, raw] of Object.entries(files)) {
    const file = object(raw);
    if (!/^t-[0-9]+\.safetensors$/.test(name) || !exact(file, ["sha256", "bytes", "device", "shape", "dtype"]) ||
        !matches(file.sha256, SHA) || !count(file.bytes) || file.bytes < 1 || !Array.isArray(file.shape) || !file.shape.every(count) ||
        !text(file.device, 128) || !text(file.dtype, 64)) throw new Error("Idle speech has an unowned activity file descriptor.");
  }
  const payload = object(row.payload);
  if (!exact(payload, ["kind", "entries"]) || payload.kind !== "map" || !Array.isArray(payload.entries) || payload.entries.length !== 4) throw new Error("Idle speech has no exact typed owner payload.");
  validateNativeExecutionTree(payload, files, true);
  const names = payload.entries.map((pair: [string, unknown]) => pair[0]).sort();
  if (names.join(",") !== "activityClock,continuation,cursor,privateRngOwner") throw new Error("Idle speech cannot substitute global RNG or a human chat payload.");
  const rng = nativeExecutionMember(payload, "privateRngOwner");
  if (nativeExecutionMember(rng, "format") !== "omni-ultra-private-execution-rng" || nativeExecutionMember(rng, "version") !== 1 ||
      nativeExecutionMember(rng, "brainId") !== row.brainId || nativeExecutionMember(rng, "sampler") !== "typed-native-cursor" ||
      nativeExecutionMember(rng, "host") !== "complete-native-parent") throw new Error("Idle speech lost its private native RNG owner.");
  const seal = object(row.ultraRuntimeCompatibility), declaration = object(seal.declaration);
  if (!exact(seal, ["declaration", "sha256"]) || declaration.format !== "omni-ultra-exact-activity-runtime" || declaration.version !== 1 ||
      !matches(seal.sha256, SHA) || hash(canonical(declaration)) !== seal.sha256) throw new Error("Idle speech implementation seal differs.");
  return row;
}

export async function collectUltraIdleSpeechFiles(engine: string, metadata: Row, rawMetadata: string,
  options: WholeBrainCatalogReadOptions = {}): Promise<Map<string, string>> {
  const result = new Map<string, string>();
  if (metadata.ultra_idle_speech == null) return result;
  // Preserve the native descriptor's float spelling when deriving its immutable
  // selected name. The descriptor file must agree byte-for-byte, not just parse.
  const encoded = canonicalNativeJsonMember(rawMetadata, "ultra_idle_speech"), row = checkedRecord(metadata.ultra_idle_speech, metadata);
  const prefix = `idle-speech/${row.jobId}/${row.checkpointId}`, manifest = `${prefix}/m-${hash(encoded)}.json`;
  let path = engine;
  for (const part of prefix.split("/")) {
    path = join(path, part); const before = await lstat(path);
    if (!before.isDirectory() || before.isSymbolicLink() || await realpath(path) !== resolve(path)) throw new Error("Idle speech state traverses an unowned directory.");
  }
  const selected = await readWholeBrainCatalogMetadata(join(engine, manifest), options, { bytes: Buffer.byteLength(encoded), sha256: hash(encoded) });
  if (selected.raw.toString("utf8") !== encoded) throw new Error("Idle speech descriptor differs from its exact complete parent.");
  result.set(manifest, join(engine, manifest));
  for (const [name, descriptor] of Object.entries(object(row.files))) {
    options.signal?.throwIfAborted();
    const relative = `${prefix}/${name}`, file = join(engine, relative);
    const before = await lstat(file, { bigint: true });
    if (!before.isFile() || before.isSymbolicLink() || before.nlink !== 1n) throw new Error("Idle speech activity is not an independently owned regular file.");
    await checkedNativeExecutionPayload(file, descriptor, name);
    const after = await lstat(file, { bigint: true });
    if (before.dev !== after.dev || before.ino !== after.ino || before.size !== after.size || before.mtimeNs !== after.mtimeNs) throw new Error("Idle speech activity changed during file custody.");
    result.set(relative, file);
  }
  return result;
}
