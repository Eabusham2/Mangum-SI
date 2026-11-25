/** Exact owned Nap evaluation files for snapshots/exports, not learning authority. */
import { constants } from "node:fs";
import { lstat, open } from "node:fs/promises";
import { join } from "node:path";
import { createHash } from "node:crypto";
import { readWholeBrainCatalogMetadata } from "./wholeBrainCatalogPortability";

const SHA = /^[a-f0-9]{64}$/;
export function safeNapEvaluationPath(path: string): boolean {
  return path === "evaluation/nap-development.json" || /^evaluation\/nap-data\/[a-f0-9]{32}\.(?:jsonl|hashes)$/.test(path);
}
function record(value: unknown, fields: readonly string[]): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).length !== fields.length ||
      fields.some(key => !Object.hasOwn(value, key))) throw new Error("Saved Nap evaluation declaration is invalid.");
  return value as Record<string, unknown>;
}
function hash(value: unknown): string {
  if (typeof value !== "string" || !SHA.test(value)) throw new Error("Saved Nap evaluation hash is invalid.");
  return value;
}
async function checkedFile(path: string, expected: string, bytes?: bigint, signal?: AbortSignal): Promise<void> {
  signal?.throwIfAborted();
  const before = await lstat(path, { bigint: true });
  if (!before.isFile() || before.isSymbolicLink() || bytes !== undefined && before.size !== bytes)
    throw new Error("Saved Nap evaluation file extent is invalid.");
  const identity = (info: typeof before) => [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");
  const input = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
  try {
    if (identity(await input.stat({ bigint: true })) !== identity(before)) throw new Error("Saved Nap evaluation file changed.");
    const digest = createHash("sha256"), chunk = Buffer.alloc(65536);
    let remaining = before.size;
    while (remaining > 0n) {
      signal?.throwIfAborted();
      const read = await input.read(chunk, 0, Number(remaining < 65536n ? remaining : 65536n), null);
      if (!read.bytesRead) throw new Error("Saved Nap evaluation file ended before its declared extent.");
      digest.update(chunk.subarray(0, read.bytesRead)); remaining -= BigInt(read.bytesRead);
    }
    if ((await input.read(chunk, 0, 1, null)).bytesRead) throw new Error("Saved Nap evaluation file grew during verification.");
    signal?.throwIfAborted();
    if (digest.digest("hex") !== expected || identity(await input.stat({ bigint: true })) !== identity(before) ||
        identity(await lstat(path, { bigint: true })) !== identity(before)) throw new Error("Saved Nap evaluation file hash or identity changed.");
  } finally { await input.close(); }
}

export async function savedNapEvaluationFiles(state: unknown, engine: string, signal?: AbortSignal): Promise<Map<string, string>> {
  const files = new Map<string, string>();
  if (!state || typeof state !== "object" || Array.isArray(state)) return files;
  const registration = (state as Record<string, unknown>).nap_development_registration;
  if (registration == null) return files;
  signal?.throwIfAborted();
  const source = record(registration, ["format", "formatVersion", "manifestPath", "manifestSha256"]);
  if (source.format !== "omni-nap-development-registration" || source.formatVersion !== 1 ||
      source.manifestPath !== "evaluation/nap-development.json") throw new Error("Saved Nap evaluation registration is invalid.");
  for (const directory of [engine, join(engine, "evaluation"), join(engine, "evaluation", "nap-data")]) {
    signal?.throwIfAborted();
    const info = await lstat(directory);
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Saved Nap evaluation directory is unsafe.");
  }
  const path = join(engine, "evaluation", "nap-development.json");
  await checkedFile(path, hash(source.manifestSha256), undefined, signal);
  const metadata = await readWholeBrainCatalogMetadata(path, { signal });
  if (createHash("sha256").update(metadata.raw).digest("hex") !== source.manifestSha256)
    throw new Error("Saved Nap evaluation manifest changed during its admitted read.");
  const manifest = record(metadata.value, ["format", "formatVersion", "files", "holdoutBenchmarkSha256"]);
  if (manifest.format !== "omni-registered-nap-development" || manifest.formatVersion !== 1 ||
      !Array.isArray(manifest.files) || !manifest.files.length) throw new Error("Saved Nap evaluation manifest is invalid.");
  hash(manifest.holdoutBenchmarkSha256);
  if (!(state as Record<string, unknown>).geometry_holdout_registration)
    throw new Error("Saved Nap practice checks lost their protected final evaluation registration.");
  files.set("evaluation/nap-development.json", path);
  for (const value of manifest.files) {
    signal?.throwIfAborted();
    const entry = record(value, ["path", "sha256", "records", "recordIndexPath", "recordIndexSha256", "sourceName"]);
    if (typeof entry.path !== "string" || !/^evaluation\/nap-data\/[a-f0-9]{32}\.jsonl$/.test(entry.path) ||
        entry.recordIndexPath !== entry.path.slice(0, -6) + ".hashes" || !Number.isSafeInteger(entry.records) || Number(entry.records) < 1 ||
        typeof entry.sourceName !== "string" || entry.sourceName.includes("\0") || files.has(entry.path))
      throw new Error("Saved Nap evaluation source/index declaration is invalid.");
    const data = join(engine, ...entry.path.split("/")), index = join(engine, ...String(entry.recordIndexPath).split("/"));
    await checkedFile(data, hash(entry.sha256), undefined, signal);
    await checkedFile(index, hash(entry.recordIndexSha256), BigInt(entry.records as number) * 65n, signal);
    files.set(entry.path, data); files.set(String(entry.recordIndexPath), index);
  }
  // Native registration/load separately validates every JSONL text, index,
  // disjointness and current unlearning exclusions before any learning use.
  return files;
}
