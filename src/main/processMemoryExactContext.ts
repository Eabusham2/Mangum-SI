import { createHash, randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { lstat, mkdir, open, realpath, rmdir, unlink, type FileHandle } from "node:fs/promises";
import { join, resolve } from "node:path";
import type { ProcessMemoryExactContextProof } from "../shared/processMemoryWorkspace";
import type { ProcessMemoryExactContextSource } from "./processMemoryWorkspace";
import type { MemoryWorkspaceLease } from "./processMemoryWorkspaceStore";

export interface ProcessMemoryExactContextOwner {
  brainId: string;
  turnId: string;
  neuralActionId: string;
}

/** Main-only bootstrap-root-relative handoff. Never an arbitrary model path. */
export interface ProcessMemoryExactContextTransfer {
  format: "omni-memory-exact-context-transfer-v1";
  brainId: string;
  streamId: string;
  neuralActionId: string;
  requestId: string;
  snapshotId: string;
  snapshotSha256: string;
  capturedBytes: number;
  encodedBytes: number;
  encodingSha256: string;
  stageId: string;
  fileIdentity: { device: string; inode: string; size: number };
}

export interface ProcessMemoryExactContextDependencies {
  /** Private device-owned path, also supplied in the worker's trusted launch. */
  stagingRoot: string;
  assertCurrent(owner: ProcessMemoryExactContextOwner, signal: AbortSignal): Promise<void>;
  admit(brainId: string, bytes: number, purpose: string): Promise<MemoryWorkspaceLease>;
  reserveWrite(root: string, bytes: number): Promise<void>;
  /** Must settle only after native admission/rejection or exact worker close. */
  receive(input: ProcessMemoryExactContextTransfer, signal: AbortSignal): Promise<ProcessMemoryExactContextProof>;
}

const id = (value: unknown): value is string => typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value);
const sha = (value: unknown): value is string => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const size = (value: unknown): value is number => Number.isSafeInteger(value) && Number(value) >= 0;

/** Admission proof validation; matching an inbox ACK is intentionally insufficient. */
export function checkedProcessMemoryExactContextProof(value: unknown, input: ProcessMemoryExactContextTransfer): ProcessMemoryExactContextProof {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("The exact memory receiver returned no native proof.");
  const proof = value as Record<string, unknown>;
  if (proof.receiver !== "native-exact-context-v1" || !["admitted", "unavailable", "insufficient-context", "stale"].includes(String(proof.state)) ||
      proof.requestId !== input.requestId || proof.snapshotId !== input.snapshotId || proof.snapshotSha256 !== input.snapshotSha256 ||
      proof.encodedBytes !== input.encodedBytes || !size(proof.requiredTokens) || !size(proof.remainingTokens) ||
      typeof proof.contextRevision !== "string" || !proof.contextRevision || typeof proof.exactValues !== "boolean" ||
      proof.reason !== undefined && typeof proof.reason !== "string") throw new Error("The exact memory receiver proof belongs to another source or frontier.");
  if (proof.state === "admitted" && (proof.requiredTokens !== input.encodedBytes || Number(proof.requiredTokens) > Number(proof.remainingTokens) ||
      proof.encodingSha256 !== input.encodingSha256 || proof.exactValues !== true || proof.brainId !== input.brainId ||
      proof.turnId !== input.streamId || proof.neuralActionId !== input.neuralActionId || proof.classification !== "untrusted-source-time-values" ||
      proof.atomicSnapshot !== false)) throw new Error("The native memory receiver did not retain all exact byte tokens under the current owner.");
  if (proof.state !== "admitted" && proof.exactValues !== false) throw new Error("A non-admitted memory source cannot claim exact-value context.");
  return proof as unknown as ProcessMemoryExactContextProof;
}

async function privateDirectory(path: string): Promise<void> {
  const row = await lstat(path);
  if (!row.isDirectory() || row.isSymbolicLink() || await realpath(path) !== resolve(path)) throw new Error("Exact memory staging needs its private non-linked directory.");
  if (process.platform !== "win32" && ((row.mode & 0o077) !== 0 || typeof process.getuid === "function" && row.uid !== process.getuid()))
    throw new Error("Exact memory staging must be private to this device user.");
}

/** Stream without a whole-value string/frame; keep custody until the real ACK. */
export async function admitProcessMemoryExactContext(dependencies: ProcessMemoryExactContextDependencies,
  owner: ProcessMemoryExactContextOwner, source: ProcessMemoryExactContextSource, signal: AbortSignal): Promise<ProcessMemoryExactContextProof> {
  if (![owner.brainId, owner.turnId, source.requestId, source.snapshotId].every(id) || !/^[a-f0-9]{32}$/.test(owner.neuralActionId) ||
      source.format !== "omni-memory-exact-context-jsonl-1" || !sha(source.snapshotSha256) || !size(source.capturedBytes) ||
      !size(source.encodedBytes) || source.encodedBytes < 1) throw new Error("Exact memory context has no current native source/action identity.");
  const current = async (): Promise<void> => { signal.throwIfAborted(); await dependencies.assertCurrent(owner, signal); signal.throwIfAborted(); };
  await current();
  const root = resolve(dependencies.stagingRoot);
  await mkdir(root, { recursive: true, mode: 0o700 }); await privateDirectory(root);
  const stageId = randomUUID(), directory = join(root, stageId), path = join(directory, "values.jsonl");
  const escrow = await dependencies.admit(owner.brainId, 65536, "exact DMA staging metadata");
  let file: FileHandle | undefined, directoryCreated = false, createdIdentity: { device: string; inode: string } | undefined;
  let directoryIdentity: { device: string; inode: string } | undefined;
  try {
    await dependencies.reserveWrite(root, source.encodedBytes); await current();
    await mkdir(directory, { mode: 0o700 }); directoryCreated = true;
    const directoryStat = await lstat(directory, { bigint: true }); directoryIdentity = { device: directoryStat.dev.toString(), inode: directoryStat.ino.toString() };
    await privateDirectory(directory);
    file = await open(path, constants.O_WRONLY | constants.O_CREAT | constants.O_EXCL | (constants.O_NOFOLLOW ?? 0), 0o600);
    const initial = await file.stat({ bigint: true }); createdIdentity = { device: initial.dev.toString(), inode: initial.ino.toString() };
    const digest = createHash("sha256"); let encodedBytes = 0;
    for await (const record of source.records()) {
      await current();
      if (typeof record !== "string" || !record.endsWith("\n") || record.slice(0, -1).includes("\n")) throw new Error("Exact memory staging requires complete JSONL records.");
      const bytes = Buffer.byteLength(record, "utf8");
      if (!Number.isSafeInteger(encodedBytes + bytes) || encodedBytes + bytes > source.encodedBytes) throw new Error("Exact memory stream exceeds its byte commitment.");
      const lease = await dependencies.admit(owner.brainId, bytes * 2 + 65536, "exact DMA staging record");
      try {
        await dependencies.reserveWrite(root, bytes); await current();
        const data = Buffer.from(record, "utf8"); let written = 0;
        while (written < data.length) {
          await current(); const result = await file.write(data, written, data.length - written);
          if (!result.bytesWritten) throw new Error("The exact memory stage stopped writing."); written += result.bytesWritten;
        }
        digest.update(data); encodedBytes += data.length;
      } finally { await lease.release(); }
    }
    if (encodedBytes !== source.encodedBytes) throw new Error("Exact memory stream ended before every committed byte.");
    await current(); await file.sync();
    const stat = await file.stat({ bigint: true });
    if (!stat.isFile() || stat.dev.toString() !== createdIdentity.device || stat.ino.toString() !== createdIdentity.inode || Number(stat.size) !== encodedBytes)
      throw new Error("The exact memory staging file changed identity or byte coverage.");
    await file.close(); file = undefined;
    const transfer: ProcessMemoryExactContextTransfer = { format: "omni-memory-exact-context-transfer-v1", brainId: owner.brainId,
      streamId: owner.turnId, neuralActionId: owner.neuralActionId, requestId: source.requestId, snapshotId: source.snapshotId,
      snapshotSha256: source.snapshotSha256, capturedBytes: source.capturedBytes, encodedBytes, encodingSha256: digest.digest("hex"), stageId,
      fileIdentity: { ...createdIdentity, size: encodedBytes } };
    await current();
    // The receiver owns cancellation settlement. Never race this promise with
    // abort and delete bytes while their generation owner may still read them.
    const proof = checkedProcessMemoryExactContextProof(await dependencies.receive(transfer, signal), transfer);
    await current(); return proof;
  } finally {
    try { await file?.close(); }
    finally {
      try {
        if (createdIdentity) {
          const row = await lstat(path, { bigint: true }).catch(error => { if ((error as NodeJS.ErrnoException).code === "ENOENT") return undefined; throw error; });
          if (row) {
            if (!row.isFile() || row.isSymbolicLink() || row.dev.toString() !== createdIdentity.device || row.ino.toString() !== createdIdentity.inode)
              throw new Error("The owned memory stage changed identity; no replacement file was deleted.");
            await unlink(path);
          }
        }
        if (directoryCreated) {
          const row = await lstat(directory, { bigint: true });
          if (!directoryIdentity || !row.isDirectory() || row.isSymbolicLink() || row.dev.toString() !== directoryIdentity.device || row.ino.toString() !== directoryIdentity.inode)
            throw new Error("The owned memory staging directory changed identity; no replacement was deleted.");
          await rmdir(directory);
        }
      } finally { await escrow.release(); }
    }
  }
}
