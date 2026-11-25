/** Bounded transport inventory for native copies too large for one RPC line. */
import { constants } from "node:fs";
import { open, lstat, unlink } from "node:fs/promises";
import { createHash } from "node:crypto";
import { join } from "node:path";
import { admitWholeBrainCatalogMemory, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

export interface UltraRebindFileManifest {
  path: ".ultra-stage-receipt.jsonl";
  bytes: number;
  sha256: string;
  entries: number;
}
const CHUNK = 65536;
const MAX_LINE = 256 * 1024;

export async function consumeUltraRebindManifest(root: string, descriptor: UltraRebindFileManifest,
  visit: (value: unknown) => Promise<string>, options: WholeBrainCatalogReadOptions): Promise<{ names: Set<string>; dispose(): Promise<void> }> {
  const bytes = descriptor.bytes * 3 + descriptor.entries * 512 + 4 * 1024 * 1024;
  if (!Number.isSafeInteger(bytes)) throw new Error("Native transport inventory exceeds exact metadata accounting.");
  await admitWholeBrainCatalogMemory(options, bytes, "native copy streamed transport inventory and retained names");
  options.signal?.throwIfAborted();
  const path = join(root, descriptor.path), before = await lstat(path, { bigint: true });
  if (!before.isFile() || before.isSymbolicLink() || before.nlink !== 1n || before.size !== BigInt(descriptor.bytes)) {
    throw new Error("Native transport manifest is not its exact private regular file.");
  }
  const same = (value: typeof before) => value.isFile() && !value.isSymbolicLink() && value.nlink === 1n &&
    value.dev === before.dev && value.ino === before.ino && value.size === before.size &&
    value.mtimeNs === before.mtimeNs && value.ctimeNs === before.ctimeNs;
  const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  const names = new Set<string>(), digest = createHash("sha256"), decode = new TextDecoder("utf-8", { fatal: true });
  let pending: Buffer = Buffer.alloc(0), received = 0, previous = "";
  try {
    if (!same(await file.stat({ bigint: true }))) throw new Error("Native transport manifest changed before opening.");
    const scratch = Buffer.alloc(CHUNK);
    while (true) {
      options.signal?.throwIfAborted();
      const { bytesRead } = await file.read(scratch, 0, scratch.length, null);
      if (!bytesRead) break;
      received += bytesRead;
      if (received > descriptor.bytes) throw new Error("Native transport manifest grew during reading.");
      digest.update(scratch.subarray(0, bytesRead));
      pending = Buffer.concat([pending, scratch.subarray(0, bytesRead)]);
      let newline: number;
      while ((newline = pending.indexOf(10)) >= 0) {
        options.signal?.throwIfAborted();
        if (!newline || newline > MAX_LINE || names.size >= descriptor.entries) throw new Error("Native transport inventory has invalid line/count bounds.");
        const value: unknown = JSON.parse(decode.decode(pending.subarray(0, newline)));
        const name = await visit(value);
        if (names.has(name) || previous && Buffer.compare(Buffer.from(previous), Buffer.from(name)) >= 0) {
          throw new Error("Native transport inventory is not sorted and unique.");
        }
        names.add(name); previous = name;
        pending = pending.subarray(newline + 1);
      }
      if (pending.length > MAX_LINE) throw new Error("Native transport entry exceeds its bounded parser window.");
    }
    if (pending.length || received !== descriptor.bytes || names.size !== descriptor.entries || digest.digest("hex") !== descriptor.sha256 ||
        !same(await file.stat({ bigint: true })) || !same(await lstat(path, { bigint: true }))) {
      throw new Error("Native transport manifest failed its exact byte/count/source seal.");
    }
  } finally { await file.close(); }
  return { names, dispose: async () => {
    if (!same(await lstat(path, { bigint: true }))) throw new Error("Native transport ownership changed before retirement.");
    await unlink(path); // Exact verified transport-only file, never learned state.
  } };
}
