/** Preserve the immutable first same-owner host books of a connected Mini. */
import { createHash } from "node:crypto";
import { constants, type BigIntStats } from "node:fs";
import { lstat, mkdir, mkdtemp, open, readdir, realpath, rename, rm } from "node:fs/promises";
import { basename, dirname, join, resolve } from "node:path";
import { DatabaseSync } from "node:sqlite";
import type { BrainActivityLedgerSummary, BrainDocument, ConversationLedgerSummary } from "../shared/types";
import { BrainActivityLedger } from "./brainActivityLedger";
import { ConversationLedger } from "./conversationLedger";
import { sqliteFilename } from "./sqliteFilename";
import { ensureDiskReserve } from "./streamingZip";
import { admitWholeBrainCatalogMemory, readWholeBrainCatalogMetadata, wholeBrainCatalogCanonical,
  type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

export const MINI_CONNECTED_BIRTH_HOST_DIRECTORY = "mini-connected-origin-host";
const ROLES = ["conversation", "activity"] as const;
type Role = (typeof ROLES)[number];
const SIDECARS = ["-wal", "-shm", "-journal"];
const SAFE_ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const SHA = /^[a-f0-9]{64}$/;
const WINDOW = 65_536;
const record = (v: unknown): Record<string, unknown> | undefined => v && typeof v === "object" && !Array.isArray(v) ? v as Record<string, unknown> : undefined;
const stamp = (v: BigIntStats) => [v.dev, v.ino, v.mode, v.nlink, v.size, v.mtimeNs, v.ctimeNs].join(":");
const equal = (left: unknown, right: unknown) => wholeBrainCatalogCanonical(left) === wholeBrainCatalogCanonical(right);
const size = (v: bigint) => {
  if (v < 0n || v > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("Connected Mini host birth storage extent is not exact.");
  return Number(v);
};

export interface MiniConnectedBirthHostPaths {
  readonly conversationLedgerPath: string;
  readonly activityLedgerPath: string;
}
export type MiniConnectedBirthHostOptions = WholeBrainCatalogReadOptions & { checkDisk?(bytes: number): Promise<void> };
type ExpectedBirth = Pick<BrainDocument, "id" | "releaseFormat" | "config" | "readiness" | "provenance" | "conversation" | "activity">;
interface OriginBinding { id: string; architectureSha256: string; conversation: ConversationLedgerSummary; activity: BrainActivityLedgerSummary }
interface SourceFile { role: Role; path: string; info: BigIntStats; parent: BigIntStats }

class MissingBirthHost extends Error {
  readonly code = "ENOENT";
  constructor() { super("Connected Mini has no retained host birth ledger pair."); }
}
const maybeStat = (path: string) => lstat(path, { bigint: true }).catch((error: NodeJS.ErrnoException) => {
  if (error.code === "ENOENT") return undefined;
  throw error;
});
const ledgerPath = (directory: string, role: Role) => join(directory, role, "ledger.sqlite3");
const paths = (directory: string): MiniConnectedBirthHostPaths => Object.freeze({ conversationLedgerPath: ledgerPath(directory, "conversation"),
  activityLedgerPath: ledgerPath(directory, "activity") });

function binding(value: unknown, id: string): OriginBinding {
  const doc = record(value), config = record(doc?.config), architecture = record(config?.nativeArchitecture);
  if (doc?.id !== id || doc.releaseFormat !== "stable-1.0" || record(doc.readiness)?.state !== "ready" ||
      record(doc.provenance)?.originKind !== "merged-native" || config?.architectureChoice !== "mini" || architecture?.formatVersion !== 9 ||
      architecture.graphId !== id || typeof architecture.sha256 !== "string" || !SHA.test(architecture.sha256) ||
      !record(doc.conversation) || !record(doc.activity)) throw new Error("Connected Mini host birth needs its original owner's exact origin document and ledger heads.");
  return { id, architectureSha256: architecture.sha256, conversation: doc.conversation as ConversationLedgerSummary, activity: doc.activity as BrainActivityLedgerSummary };
}

async function ownerDirectory(directory: string, expected: ExpectedBirth) {
  const given = resolve(directory), id = expected.id;
  const before = await lstat(given, { bigint: true }), root = await realpath(given), parent = await lstat(dirname(root), { bigint: true });
  if (!SAFE_ID.test(id) || basename(given) !== id || basename(root) !== id || !before.isDirectory() || !parent.isDirectory() || before.dev !== parent.dev)
    throw new Error("Connected Mini host birth needs its exact owned directory and primary volume.");
  const current = async () => {
    const after = await lstat(given, { bigint: true });
    if (!after.isDirectory() || after.dev !== before.dev || after.ino !== before.ino || await realpath(given) !== root)
      throw new Error("Connected Mini host birth directory changed.");
  };
  return { root, current };
}

async function literalOrigin(root: string, expected: OriginBinding, options: MiniConnectedBirthHostOptions) {
  const path = join(root, "origin.json"), origin = await readWholeBrainCatalogMetadata(path, options);
  const actual = binding(origin.value, expected.id);
  if (!equal(actual, expected)) throw new Error("Connected Mini host birth heads disagree with the literal immutable origin document.");
  const stamp = { bytes: origin.raw.byteLength, sha256: createHash("sha256").update(origin.raw).digest("hex") };
  return { actual, current: async () => { await readWholeBrainCatalogMetadata(path, options, stamp); } };
}

async function noSidecars(path: string): Promise<void> {
  for (const suffix of SIDECARS) if (await maybeStat(path + suffix))
    throw new Error("Connected Mini host birth ledger must be standalone, without SQLite sidecars.");
}

/** Undefined means BOTH roles are absent, never missing/corrupt pieces. */
async function pairAt(directory: string, archived: boolean): Promise<SourceFile[] | undefined> {
  const scope = await maybeStat(directory);
  if (!scope) return undefined;
  if (!scope.isDirectory() || await realpath(directory) !== directory) throw new Error("Connected Mini host birth ledger directory is unsafe.");
  if (archived) for (const name of await readdir(directory)) {
    if (!(ROLES as readonly string[]).includes(name) && (name !== "engine" || !(await lstat(join(directory, name))).isDirectory()))
      throw new Error("Connected Mini host birth pair has a foreign or linked sibling.");
  }
  const result: SourceFile[] = [];
  for (const role of ROLES) {
    const parent = await maybeStat(join(directory, role)), path = ledgerPath(directory, role);
    if (!parent) continue;
    if (!parent.isDirectory()) throw new Error("Connected Mini host birth ledger path is linked or unsafe.");
    await noSidecars(path);
    const info = await maybeStat(path);
    if (!info) throw new Error("Connected Mini host birth ledger pair is incomplete.");
    if (!info.isFile() || info.nlink !== 1n || await realpath(path) !== path) throw new Error("Connected Mini host birth ledger must be independently owned and regular.");
    if (archived && (await readdir(dirname(path))).some(name => name !== "ledger.sqlite3"))
      throw new Error("Connected Mini host birth ledger contains foreign files.");
    result.push({ role, path, info, parent });
  }
  if (result.length === 1) throw new Error("Connected Mini host birth ledger pair is incomplete.");
  return result.length ? result : undefined;
}

async function requirePairCurrent(pair: SourceFile[]): Promise<void> {
  for (const source of pair) {
    await noSidecars(source.path);
    if (stamp(await lstat(source.path, { bigint: true })) !== stamp(source.info) ||
        stamp(await lstat(dirname(source.path), { bigint: true })) !== stamp(source.parent) || await realpath(source.path) !== source.path)
      throw new Error("Connected Mini host birth ledger changed during capture or read.");
  }
}

async function copyBook(source: SourceFile, target: string, options: MiniConnectedBirthHostOptions): Promise<void> {
  options.signal?.throwIfAborted();
  const handle = await open(source.path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
  try {
    if (stamp(await handle.stat({ bigint: true })) !== stamp(source.info)) throw new Error("Connected Mini host birth ledger changed before copying.");
    const header = Buffer.alloc(100), { bytesRead } = await handle.read(header, 0, header.length, 0);
    if (bytesRead !== 100 || !header.subarray(0, 16).equals(Buffer.from("SQLite format 3\0")) || header[18] !== 1 || header[19] !== 1)
      throw new Error("Connected Mini host birth ledger is not a standalone SQLite image.");
    await mkdir(dirname(target), { recursive: true, mode: 0o700 });
    const output = await open(target, "wx", 0o600);
    try {
      await output.writeFile(handle.createReadStream({ start: 0, autoClose: false, highWaterMark: WINDOW, signal: options.signal }));
      if ((await output.stat({ bigint: true })).size !== source.info.size) throw new Error("Connected Mini host birth ledger copy has another extent.");
      await output.sync();
    } finally { await output.close(); }
    if (stamp(await handle.stat({ bigint: true })) !== stamp(source.info)) throw new Error("Connected Mini host birth ledger changed during copying.");
    await requirePairCurrent([source]);
  } finally { await handle.close(); }
}

const ACTIVITY_COUNTS = ["journalCount", "journalHeadSequence", "trainingSourceCount", "trainingSourceVersionCount", "trainingSourceHeadSequence",
  "trainingSourceBytes", "learnedIdeas", "learnedConcepts", "learnedSynapses", "learnedRecords", "learnedParameterSteps", "parametersChangedSources"] as const;

/** Establish owner, already-current schema and scalar heads before the stock
 * integrity methods run on disposable copies. Never let a migration repair a
 * missing owner, stale projection, or absent chain in the selected bytes. */
function checkRawBook(path: string, role: Role, origin: OriginBinding): void {
  const db = new DatabaseSync(sqliteFilename(path), { readOnly: true });
  try {
    db.exec("PRAGMA trusted_schema=OFF; PRAGMA query_only=ON; PRAGMA cache_size=-256;");
    const read = db.prepare("SELECT value FROM meta WHERE key=? AND octet_length(value)<=128 LIMIT 2");
    const meta = (key: string, expected: string) => {
      const values = read.all(key);
      if (values.length !== 1 || values[0]?.value !== expected) throw new Error("Connected Mini host birth ledger owner or head differs from the immutable origin.");
    };
    const schema = db.prepare("SELECT type FROM sqlite_schema WHERE name=?");
    const table = (name: string) => {
      if (schema.get(name)?.type !== "table") throw new Error("Connected Mini host birth ledger lost its original schema.");
    };
    if (db.prepare("SELECT 1 FROM sqlite_schema WHERE type IN ('view','trigger') LIMIT 1").get() ||
        db.prepare("PRAGMA quick_check").get()?.quick_check !== "ok") throw new Error("Connected Mini host birth ledger integrity failed.");
    table("meta"); meta("brainId", origin.id);
    if (role === "conversation") {
      for (const name of ["entries", "cleanup_redactions", "cleanup_turns", "cleanup_operations"]) table(name);
      meta("format", "omni-conversation-ledger"); meta("actionPayloadBrainId", origin.id);
      const { totalEntries, headSequence, headSha256 } = origin.conversation;
      const head = db.prepare("SELECT sequence,row_sha256 FROM entries WHERE sequence=(SELECT MAX(sequence) FROM entries) AND octet_length(row_sha256)=64").get();
      if (db.prepare("SELECT COUNT(*) AS n FROM entries").get()?.n !== totalEntries ||
          (head?.sequence ?? 0) !== headSequence || (head?.row_sha256 ?? "0".repeat(64)) !== headSha256)
        throw new Error("Connected Mini host birth conversation head differs from its original ledger.");
    } else {
      for (const name of ["journal_entries", "training_source_versions", "training_source_current"]) table(name);
      meta("format", "omni-brain-activity-ledger"); meta("formatVersion", "1");
      if (db.prepare("PRAGMA user_version").get()?.user_version !== 2 || schema.get("training_source_current_fingerprint")?.type !== "index" ||
          db.prepare("SELECT 1 FROM training_source_current WHERE evidence_fingerprint='' OR evidence_fingerprint IS NULL LIMIT 1").get())
        throw new Error("Connected Mini host birth activity projection must already be sealed.");
      for (const key of ACTIVITY_COUNTS) meta(key, String(origin.activity[key]));
      meta("journalHeadSha256", origin.activity.journalHeadSha256);
      meta("trainingSourceHeadSha256", origin.activity.trainingSourceHeadSha256);
    }
  } finally { db.close(); }
}

async function verifyPrivateBooks(directory: string, origin: OriginBinding, options: MiniConnectedBirthHostOptions): Promise<void> {
  options.signal?.throwIfAborted();
  const conversation = await ConversationLedger.open(directory, origin.id);
  try {
    if (!equal(conversation.integrity(), origin.conversation)) throw new Error("Connected Mini immutable birth conversation head or counts differ.");
  } finally { conversation.close(); }
  options.signal?.throwIfAborted();
  const activity = await BrainActivityLedger.open(directory, origin.id);
  try {
    if (!equal(activity.integrity(), origin.activity)) throw new Error("Connected Mini immutable birth activity heads or counts differ.");
  } finally { activity.close(); }
}

async function withPrivateBooks<T>(root: string, pair: SourceFile[], origin: OriginBinding, copies: 1 | 2, options: MiniConnectedBirthHostOptions,
  work: (staging: string, input: string) => Promise<T>): Promise<T> {
  const total = pair.reduce((bytes, source) => bytes + source.info.size, 0n);
  const diskBytes = size(total * BigInt(copies) + BigInt(WINDOW * 2));
  if (options.checkDisk) await options.checkDisk(diskBytes); else await ensureDiskReserve(dirname(root), diskBytes);
  options.signal?.throwIfAborted();
  const scratch = await mkdtemp(join(dirname(root), ".mini-birth-host-proof-")), info = await lstat(scratch, { bigint: true });
  try {
    const input = join(scratch, "input");
    for (const source of pair) await copyBook(source, ledgerPath(input, source.role), options);
    const rows = origin.conversation.totalEntries;
    if (!Number.isSafeInteger(rows) || rows < 0) throw new Error("Connected Mini birth conversation has no bounded original head.");
    // Stock ConversationLedger.integrity materializes its ordered rows; admit
    // real physical bytes plus per-row and SQLite overhead before invoking it.
    await admitWholeBrainCatalogMemory(options, size(total * 12n + BigInt(rows) * 1024n + 2n * 1024n * 1024n), "Connected Mini host birth ledger verification");
    for (const role of ROLES) checkRawBook(ledgerPath(input, role), role, origin);
    await verifyPrivateBooks(input, origin, options);
    return await work(scratch, input);
  } finally {
    const current = await maybeStat(scratch);
    if (current?.isDirectory() && current.dev === info.dev && current.ino === info.ino) await rm(scratch, { recursive: true, force: true });
  }
}

/** A genuine absent pair is distinguishable from broken partial evidence.
 * Neither case may substitute newer mutable host files. */
export async function readMiniConnectedBirthHost(brainDirectory: string, expectedBrainDocument: ExpectedBirth,
  options: MiniConnectedBirthHostOptions = {}): Promise<MiniConnectedBirthHostPaths> {
  try {
    const owner = await ownerDirectory(brainDirectory, expectedBrainDocument);
    const directory = join(owner.root, MINI_CONNECTED_BIRTH_HOST_DIRECTORY), pair = await pairAt(directory, true);
    if (!pair) throw new MissingBirthHost();
    const origin = await literalOrigin(owner.root, binding(expectedBrainDocument, expectedBrainDocument.id), options);
    return await withPrivateBooks(owner.root, pair, origin.actual, 1, options, async () => {
      await origin.current(); await owner.current(); await requirePairCurrent(pair);
      options.signal?.throwIfAborted();
      return paths(directory);
    });
  } catch (error) {
    if (!(error instanceof MissingBirthHost) && (error as NodeJS.ErrnoException).code === "ENOENT")
      throw new Error("Connected Mini host birth lost some of its retained owner or origin files.", { cause: error });
    throw error;
  }
}

/** Called only from the actual unpublished merge transaction. Stock clone
 * may write its source's metadata; here it sees only private validated copies. */
export async function captureMiniConnectedBirthHost(brainDirectory: string, expectedBrainDocument: ExpectedBirth,
  options: MiniConnectedBirthHostOptions = {}): Promise<MiniConnectedBirthHostPaths> {
  const owner = await ownerDirectory(brainDirectory, expectedBrainDocument), destination = join(owner.root, MINI_CONNECTED_BIRTH_HOST_DIRECTORY);
  if (await pairAt(destination, true)) return readMiniConnectedBirthHost(brainDirectory, expectedBrainDocument, options);
  if (await maybeStat(destination)) throw new Error("Connected Mini host birth destination already exists without its ledger pair.");
  const origin = await literalOrigin(owner.root, binding(expectedBrainDocument, expectedBrainDocument.id), options);
  const pair = await pairAt(owner.root, false);
  if (!pair) throw new Error("Connected Mini unpublished assembly has no original host ledger pair.");
  return withPrivateBooks(owner.root, pair, origin.actual, 2, options, async (scratch, input) => {
    const output = join(scratch, "output"), { id } = origin.actual;
    await ConversationLedger.clone(input, output, id, id);
    await BrainActivityLedger.clone(input, output, id, id);
    await verifyPrivateBooks(output, origin.actual, options);
    if (!await pairAt(output, true)) throw new Error("Connected Mini host birth clone did not materialize both ledgers.");
    await origin.current(); await owner.current(); await requirePairCurrent(pair);
    options.signal?.throwIfAborted();
    if (await maybeStat(destination)) throw new Error("Connected Mini host birth destination already exists.");
    // A completed pair is nonempty; the same-volume directory rename can
    // never replace an existing pair. The outer coordinator publishes later.
    await rename(output, destination);
    return paths(destination);
  });
}
