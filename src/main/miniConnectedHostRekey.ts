/** Private host-books staging only. No native state, permissions or live grants are copied. */
import { createHash } from "node:crypto";
import { constants, type BigIntStats } from "node:fs";
import { lstat, mkdir, mkdtemp, open, realpath, rename, rm } from "node:fs/promises";
import { basename, dirname, join, resolve, sep } from "node:path";
import { DatabaseSync, type SQLOutputValue } from "node:sqlite";
import { isDeepStrictEqual } from "node:util";
import type { BrainActivityLedgerSummary, ConversationLedgerSummary } from "../shared/types";
import { BrainActivityLedger } from "./brainActivityLedger";
import { ConversationLedger } from "./conversationLedger";
import { sqliteFilename } from "./sqliteFilename";
import { ensureDiskReserve } from "./streamingZip";
import { admitWholeBrainCatalogMemory, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

const ROLES = ["conversation", "activity"] as const;
type Role = (typeof ROLES)[number];
const WINDOW = 65_536, ACTION_OWNER = "actionPayloadBrainId", TOMBSTONES = "journal_cleanup_tombstones";
const SAFE_ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const RESERVED_ID = /\.$|^(?:con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i;
const SAFE_ENTRY_ID = /^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$/;
const SHA = /^[a-f0-9]{64}$/;
const CLEANUP = ["cleanup_operations", "cleanup_redactions", "cleanup_turns"] as const;
const BOOKS = {
  conversation: { format: "omni-conversation-ledger", tables: [["meta", "key"], ["entries", "sequence"],
    ["cleanup_operations", "operation_id"], ["cleanup_redactions", "logical_id"], ["cleanup_turns", "turn_id"]],
    indices: ["entries_kind_sequence", "entries_created_sequence"] },
  activity: { format: "omni-brain-activity-ledger", tables: [["meta", "key"], ["journal_entries", "sequence"],
    ["training_source_versions", "sequence"], ["training_source_current", "sequence"]],
    indices: ["journal_kind_sequence", "journal_lineage_sequence", "training_source_versions_id_sequence", "training_source_current_content",
      "training_source_current_fingerprint", "training_source_current_sequence", "training_source_current_adaptation"] }
} as const;

export interface MiniConnectedHostLedgerPaths {
  readonly conversationLedgerPath: string;
  readonly activityLedgerPath: string;
}
export interface MiniConnectedHostRekeyStage extends MiniConnectedHostLedgerPaths {
  readonly conversation: ConversationLedgerSummary;
  readonly activity: BrainActivityLedgerSummary;
}
export type MiniConnectedHostRekeyOptions = WholeBrainCatalogReadOptions & { checkDisk?(bytes: number): Promise<void> };

type SqliteRow = Record<string, SQLOutputValue>;
interface SourceBook { role: Role; path: string; parent: BigIntStats; file: BigIntStats }
const pathFor = (directory: string, role: Role) => join(directory, role, "ledger.sqlite3");
const ownerStamp = (v: BigIntStats) => `${v.dev}:${v.ino}:${v.mode}`;
const fileStamp = (v: BigIntStats) => `${ownerStamp(v)}:${v.nlink}:${v.size}:${v.mtimeNs}:${v.ctimeNs}`;
const maybeStat = (path: string) => lstat(path, { bigint: true }).catch((error: NodeJS.ErrnoException) => {
  if (error.code === "ENOENT") return undefined;
  throw error;
});
const within = (path: string, directory: string) => path === directory || path.startsWith(directory + sep);
const extent = (bytes: bigint) => {
  if (bytes < 0n || bytes > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("Connected Mini host ledger byte extent is not exact.");
  return Number(bytes);
};

async function standalone(path: string): Promise<void> {
  for (const suffix of ["-wal", "-shm", "-journal"]) if (await maybeStat(path + suffix))
    throw new Error("Connected Mini host rekey needs standalone SQLite without sidecars.");
}

async function selectBook(path: string, role: Role): Promise<SourceBook> {
  const given = resolve(path), directory = dirname(given);
  const [file, parent] = await Promise.all([lstat(given, { bigint: true }), lstat(directory, { bigint: true })]);
  if (basename(given) !== "ledger.sqlite3" || basename(directory) !== role || !file.isFile() || file.nlink !== 1n ||
      !parent.isDirectory() || parent.dev !== file.dev || await realpath(given) !== given)
    throw new Error("Connected Mini host rekey needs its independently owned original role files.");
  await standalone(given);
  return { role, path: given, file, parent };
}

async function requireBookCurrent(book: SourceBook): Promise<void> {
  await standalone(book.path);
  if (fileStamp(await lstat(book.path, { bigint: true })) !== fileStamp(book.file) ||
      fileStamp(await lstat(dirname(book.path), { bigint: true })) !== fileStamp(book.parent) || await realpath(book.path) !== book.path)
    throw new Error("Connected Mini original host book changed during rekey staging.");
}

async function copyBook(book: SourceBook, target: string, signal?: AbortSignal): Promise<void> {
  signal?.throwIfAborted();
  await requireBookCurrent(book);
  const input = await open(book.path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
  try {
    if (fileStamp(await input.stat({ bigint: true })) !== fileStamp(book.file)) throw new Error("Connected Mini original host book changed before copy.");
    const header = Buffer.alloc(100), { bytesRead } = await input.read(header, 0, header.length, 0);
    if (bytesRead !== header.length || header.toString("ascii", 0, 16) !== "SQLite format 3\0" || header[18] !== 1 || header[19] !== 1)
      throw new Error("Connected Mini host rekey needs a complete standalone SQLite image.");
    await mkdir(dirname(target), { recursive: true, mode: 0o700 });
    const output = await open(target, "wx", 0o600);
    try {
      await output.writeFile(input.createReadStream({ start: 0, autoClose: false, highWaterMark: WINDOW, signal }));
      if ((await output.stat({ bigint: true })).size !== book.file.size) throw new Error("Connected Mini host book copy has a different extent.");
      await output.sync();
    } finally { await output.close(); }
    if (fileStamp(await input.stat({ bigint: true })) !== fileStamp(book.file)) throw new Error("Connected Mini original host book changed during copy.");
    await requireBookCurrent(book);
  } finally { await input.close(); }
}

/** Bind every effective stock row/version (including excluded activity IDs),
 * not just the count/heads. Predict only the permitted top-level owner edits. */
function bookProof(path: string, role: Role, owner: string, projectedOwner: string, signal?: AbortSignal) {
  const db = new DatabaseSync(sqliteFilename(path), { readOnly: true });
  const digest = createHash("sha256").update(`omni-mini-host-rekey-v1\0${role}\n`);
  const record = (row: SqliteRow) => {
    signal?.throwIfAborted();
    const values = Object.entries(row).map(([key, value]) => {
      if (typeof value === "bigint") return [key, "int", value.toString()];
      if (value !== null && typeof value !== "string" && (typeof value !== "number" || !Number.isFinite(value)))
        throw new Error("Connected Mini host book contains an unexpected SQLite value.");
      return [key, typeof value, value];
    });
    digest.update(JSON.stringify(values) + "\n");
  };
  try {
    signal?.throwIfAborted();
    db.exec("PRAGMA trusted_schema=OFF; PRAGMA query_only=ON; PRAGMA cache_size=-256;");
    const definition = BOOKS[role], tables: Array<readonly [string, string]> = [...definition.tables];
    if (role === "activity" && db.prepare("SELECT 1 FROM sqlite_schema WHERE type='table' AND name=?").get(TOMBSTONES)) tables.push([TOMBSTONES, "entry_id"]);
    const remainingTables = new Set(tables.map(([name]) => name)), indices = new Set<string>(definition.indices);
    for (const entry of db.prepare("PRAGMA table_list").iterate()) {
      if (entry.schema !== "main" || entry.name === "sqlite_schema") continue;
      if (entry.type !== "table" || typeof entry.name !== "string" || !remainingTables.delete(entry.name))
        throw new Error("Connected Mini host rekey encountered an unknown or unsafe ledger schema.");
    }
    if (remainingTables.size) throw new Error("Connected Mini host rekey needs the original stock ledger tables.");
    for (const entry of db.prepare("SELECT type,name,tbl_name,sql FROM sqlite_schema ORDER BY type,name").iterate()) {
      if (entry.type !== "table" && (entry.type !== "index" || typeof entry.name !== "string" ||
          (entry.sql === null ? !entry.name.startsWith("sqlite_autoindex_") : !indices.delete(entry.name))))
        throw new Error("Connected Mini host rekey encountered an unknown or unsafe ledger schema.");
      record(entry);
    }
    if (indices.size || db.prepare("PRAGMA integrity_check").get()?.integrity_check !== "ok" || db.prepare("PRAGMA foreign_key_check").get())
      throw new Error("Connected Mini host book SQLite integrity or stock schema failed.");
    const meta = db.prepare("SELECT value FROM meta WHERE key=? LIMIT 2");
    const hasMeta = (key: string, expected: string) => {
      const values = meta.all(key); return values.length === 1 && values[0]?.value === expected;
    };
    if (!hasMeta("brainId", owner) || !hasMeta("format", definition.format) || role === "conversation" && !hasMeta(ACTION_OWNER, owner))
      throw new Error("Connected Mini host book has the wrong original owner or format.");
    if (role === "conversation" && CLEANUP.some(table => db.prepare(`SELECT 1 FROM ${table} LIMIT 1`).get()))
      throw new Error("Connected Mini conversation cleanup exclusions cannot be proven for a fresh owner by stock clone.");
    if (role === "activity" && (!hasMeta("formatVersion", "1") || db.prepare("PRAGMA user_version").get()?.user_version !== 2 ||
        db.prepare("SELECT 1 FROM training_source_current WHERE evidence_fingerprint='' OR evidence_fingerprint IS NULL LIMIT 1").get()))
      throw new Error("Connected Mini host activity must already have its exact stock projection.");
    if (tables.some(([name]) => name === TOMBSTONES) &&
        db.prepare(`SELECT 1 FROM ${TOMBSTONES} JOIN journal_entries USING(entry_id) LIMIT 1`).get())
      throw new Error("Connected Mini host activity contains an excluded journal row.");
    let conversationRows = 0;
    for (const [table, order] of tables) {
      digest.update(`${table}\n`);
      const query = db.prepare(`SELECT * FROM ${table} ORDER BY ${order}`);
      query.setReadBigInts(true);
      for (const row of query.iterate()) {
        if (table === "meta" && (row.key === "brainId" || role === "conversation" && row.key === ACTION_OWNER)) row.value = projectedOwner;
        if (table === "entries") {
          conversationRows++;
          if (typeof row.payload_json !== "string") throw new Error("Connected Mini conversation payload is invalid.");
          const payload = JSON.parse(row.payload_json) as Record<string, unknown> | null;
          if (!payload || typeof payload !== "object" || Array.isArray(payload)) throw new Error("Connected Mini conversation payload is invalid.");
          if (row.kind === "message" && Object.hasOwn(payload, "chatCleanup")) throw new Error("Connected Mini conversation cleanup history cannot be rebound.");
          if (row.kind === "action") {
            if (payload.brainId !== owner) throw new Error("Connected Mini conversation action has the wrong original owner.");
            if (owner !== projectedOwner) row.payload_json = JSON.stringify({ ...payload, brainId: projectedOwner });
          }
          // Stock integrity independently verifies all three derived fields,
          // including the changed suffix after the first rebound action.
          delete row.payload_sha256; delete row.previous_sha256; delete row.row_sha256;
        }
        if (table === TOMBSTONES && (typeof row.entry_id !== "string" || !SAFE_ENTRY_ID.test(row.entry_id) ||
            typeof row.operation_id !== "string" || !SAFE_ENTRY_ID.test(row.operation_id) ||
            typeof row.original_sha256 !== "string" || !SHA.test(row.original_sha256)))
          throw new Error("Connected Mini host activity has an invalid journal exclusion.");
        record(row);
      }
    }
    return { sha256: digest.digest("hex"), conversationRows };
  } finally { db.close(); }
}

async function summaries(directory: string, id: string, signal?: AbortSignal) {
  signal?.throwIfAborted();
  const host = await ConversationLedger.open(directory, id);
  let conversation: ConversationLedgerSummary;
  try { conversation = host.integrity(); } finally { host.close(); }
  signal?.throwIfAborted();
  const journal = await BrainActivityLedger.open(directory, id);
  try { return { conversation, activity: journal.integrity() }; } finally { journal.close(); }
}

async function removeOwned(path: string, before: BigIntStats): Promise<void> {
  const current = await maybeStat(path);
  if (current?.isDirectory() && ownerStamp(current) === ownerStamp(before)) await rm(path, { recursive: true, force: true });
}

export async function stageMiniConnectedHostRekey(source: MiniConnectedHostLedgerPaths, sourceBrainId: string, destination: string,
  targetBrainId: string, options: MiniConnectedHostRekeyOptions = {}): Promise<MiniConnectedHostRekeyStage> {
  const signal = options.signal;
  signal?.throwIfAborted();
  if (!SAFE_ID.test(sourceBrainId) || RESERVED_ID.test(sourceBrainId) || !SAFE_ID.test(targetBrainId) || RESERVED_ID.test(targetBrainId) ||
      sourceBrainId.toUpperCase() === targetBrainId.toUpperCase())
    throw new Error("Connected Mini host rekey needs distinct safe brain identities.");
  const pair = [await selectBook(source.conversationLedgerPath, "conversation"), await selectBook(source.activityLedgerPath, "activity")];
  const scope = dirname(dirname(pair[0]!.path)), target = resolve(destination), parent = dirname(target);
  if (dirname(dirname(pair[1]!.path)) !== scope || pair[0]!.file.dev !== pair[1]!.file.dev || within(target, scope) || within(scope, target))
    throw new Error("Connected Mini host rekey needs one original ledger pair and a separate private target.");
  if (await maybeStat(target)) throw new Error("Connected Mini host rekey target already exists.");
  const parentInfo = await lstat(parent, { bigint: true });
  if (!parentInfo.isDirectory() || await realpath(parent) !== parent) throw new Error("Connected Mini host rekey has an unsafe private target parent.");
  const requireParent = async () => {
    signal?.throwIfAborted();
    if (ownerStamp(await lstat(parent, { bigint: true })) !== ownerStamp(parentInfo) || await realpath(parent) !== parent)
      throw new Error("Connected Mini host rekey private target parent changed.");
  };
  const total = pair.reduce((bytes, book) => bytes + book.file.size, 0n);
  const checkDisk = async (bytes: bigint) => {
    const capacity = extent(bytes);
    if (options.checkDisk) await options.checkDisk(capacity); else await ensureDiskReserve(parent, capacity);
    await requireParent();
  };
  await checkDisk(total + 2n * BigInt(WINDOW));
  const scratch = await mkdtemp(join(parent, ".mini-host-rekey-")), scratchInfo = await lstat(scratch, { bigint: true });
  try {
    const input = join(scratch, "input"), output = join(scratch, "output");
    for (const book of pair) await copyBook(book, pathFor(input, book.role), signal);
    const memory = total * 16n + 2n * 1024n * 1024n;
    await admitWholeBrainCatalogMemory(options, extent(memory), "Connected Mini host rekey SQLite evidence");
    const original = ROLES.map(role => bookProof(pathFor(input, role), role, sourceBrainId, targetBrainId, signal));
    const rows = BigInt(original[0]!.conversationRows);
    // The stock conversation open/migration materializes ordered JS rows.
    await admitWholeBrainCatalogMemory(options, extent(memory + rows * 2048n), "Connected Mini host rekey stock conversation rows");
    await checkDisk(2n * total + rows * 256n + 4n * BigInt(WINDOW));
    const prior = await summaries(input, sourceBrainId, signal);
    await ConversationLedger.clone(input, output, sourceBrainId, targetBrainId);
    signal?.throwIfAborted();
    await BrainActivityLedger.clone(input, output, sourceBrainId, targetBrainId);
    const rebound = await summaries(output, targetBrainId, signal);
    const { headSha256: _oldHead, ...priorCounts } = prior.conversation, { headSha256: _newHead, ...afterCounts } = rebound.conversation;
    if (!isDeepStrictEqual(priorCounts, afterCounts) || !isDeepStrictEqual(prior.activity, rebound.activity))
      throw new Error("Connected Mini host clone changed the verified ledger counts or heads.");
    const staged: SourceBook[] = [];
    for (const [index, role] of ROLES.entries()) {
      const cloned = await selectBook(pathFor(output, role), role);
      if (bookProof(cloned.path, role, targetBrainId, targetBrainId, signal).sha256 !== original[index]!.sha256)
        throw new Error("Connected Mini host clone changed effective historical rows, exclusions or stock schema.");
      await requireBookCurrent(cloned);
      staged.push(cloned);
    }
    for (const book of pair) await requireBookCurrent(book);
    await requireParent();
    // Exclusively claim the still-private target, never replacing even an
    // empty pre-existing directory. The outer caller publishes independently.
    await mkdir(target, { mode: 0o700 });
    const claimed = await lstat(target, { bigint: true });
    const requireTarget = async () => {
      signal?.throwIfAborted();
      if (ownerStamp(await lstat(target, { bigint: true })) !== ownerStamp(claimed) || await realpath(target) !== target)
        throw new Error("Connected Mini lost its exclusively staged host target.");
    };
    try {
      for (const book of staged) {
        await requireTarget(); await requireBookCurrent(book);
        await rename(join(output, book.role), join(target, book.role));
        const moved = await selectBook(pathFor(target, book.role), book.role);
        if (ownerStamp(moved.parent) !== ownerStamp(book.parent) || fileStamp(moved.file) !== fileStamp(book.file))
          throw new Error("Connected Mini staged host target differs from the verified ledger pair.");
      }
      for (const book of pair) await requireBookCurrent(book);
      await requireParent(); await requireTarget();
      return Object.freeze({ conversationLedgerPath: pathFor(target, "conversation"), activityLedgerPath: pathFor(target, "activity"), ...rebound });
    } catch (error) { await removeOwned(target, claimed); throw error; }
  } finally { await removeOwned(scratch, scratchInfo); }
}
