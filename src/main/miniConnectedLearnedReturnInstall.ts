/** Cold Root-last publication. The caller owns both writers and the real
 * runtime replacement gate; this module never unloads or adopts a Worker. */
import { createHash, randomUUID } from "node:crypto";
import { constants, lstatSync, realpathSync, renameSync, rmdirSync, unlinkSync, type BigIntStats } from "node:fs";
import { lstat, mkdir, open, realpath, type FileHandle } from "node:fs/promises";
import { dirname, join } from "node:path";
import { assertStagedMiniConnectedLearnedReturnCurrent, assertStagedMiniConnectedLearnedReturnPrecommit,
  type StagedMiniConnectedLearnedReturn } from "./miniConnectedRuntimePlan";
import { admitWholeBrainCatalogMemory, type WholeBrainCatalogReadOptions } from "./wholeBrainCatalogPortability";

const WINDOW = 64 * 1024;
const BANK = /^mini-connected-banks\/[a-f0-9]{32}\.safetensors$/;
const REGIONAL = /^mini-connected-live\/[a-f0-9]{32}\/(?:0|[1-9][0-9]*)-(?:core|activity)\.safetensors$/;
const SAME = (a: BigIntStats, b: BigIntStats) => a.dev === b.dev && a.ino === b.ino && a.birthtimeNs === b.birthtimeNs;
const EXACT = (a: BigIntStats, b: BigIntStats) => SAME(a, b) && a.size === b.size && a.mtimeNs === b.mtimeNs && a.ctimeNs === b.ctimeNs;
type ReviewedFile = Readonly<{ bytes: number; sha256: string }>;
type OwnedPath = Readonly<{ path: string; owner: BigIntStats }>;
type CreatedFile = OwnedPath & { completed?: BigIntStats };

export type MiniConnectedLearnedReturnInstallOptions = WholeBrainCatalogReadOptions & {
  checkDisk(bytes: number): Promise<void>;
  requireCurrent(): Promise<void>;
  /** Synchronous check of the original parent Worker retirement/held gate. */
  requireUnloaded(): void;
};

export interface InstalledMiniConnectedLearnedReturn {
  readonly brainId: string;
  readonly parentRootSha256: string;
  readonly childRootSha256: string;
  readonly selectedRootSha256: string;
}

export class MiniConnectedLearnedReturnPublicationUncertain extends Error {
  readonly retainNativeStage = true;
  constructor(readonly stage: StagedMiniConnectedLearnedReturn, cause: unknown) {
    super("Cannot establish the exact selected Connected Mini Root or safely retire this return; its staging evidence was retained.", { cause });
    this.name = "MiniConnectedLearnedReturnPublicationUncertain";
  }
}

async function existing(path: string): Promise<BigIntStats | undefined> {
  try { return await lstat(path, { bigint: true }); }
  catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
}

async function owned(path: string, directory: boolean, device?: bigint): Promise<BigIntStats> {
  const info = await lstat(path, { bigint: true });
  if ((directory ? !info.isDirectory() : !info.isFile() || info.nlink !== 1n) ||
      (device !== undefined && info.dev !== device) || await realpath(path) !== path)
    throw new Error("Connected Mini learned return found an aliased or foreign file owner.");
  return info;
}

function requirePinnedPath(entry: OwnedPath, directory: boolean, exact = false) {
  const info = lstatSync(entry.path, { bigint: true });
  if ((directory ? !info.isDirectory() : !info.isFile() || info.nlink !== 1n) ||
      !(exact ? EXACT(info, entry.owner) : SAME(info, entry.owner)) || realpathSync(entry.path) !== entry.path)
    throw new Error("Connected Mini learned return lost a pinned file or directory before Root publication.");
}

function checkedExtent(info: BigIntStats): number {
  if (info.size < 1n || info.size > BigInt(Number.MAX_SAFE_INTEGER)) throw new Error("Invalid Connected Mini learned return file extent.");
  return Number(info.size);
}

/** Stream from precisely the held immutable member, optionally into a newly
 * claimed output. Returns only after its bytes and pathname are unchanged. */
async function transfer(path: string, info: BigIntStats, expected: ReviewedFile, window: Buffer, signal?: AbortSignal, output?: FileHandle) {
  if (checkedExtent(info) !== expected.bytes) throw new Error("Connected Mini learned return changed a reviewed extent.");
  const input = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
  try {
    if (!EXACT(await input.stat({ bigint: true }), info)) throw new Error("Connected Mini learned return lost its held source.");
    const checksum = createHash("sha256");
    for (let offset = 0; offset < expected.bytes;) {
      signal?.throwIfAborted();
      const { bytesRead } = await input.read(window, 0, Math.min(window.length, expected.bytes - offset), offset);
      if (!bytesRead) throw new Error("Connected Mini learned return source stopped before its sealed bytes.");
      checksum.update(window.subarray(0, bytesRead));
      if (output) for (let written = 0; written < bytesRead;) {
        signal?.throwIfAborted();
        const { bytesWritten } = await output.write(window, written, bytesRead - written, offset + written);
        if (!bytesWritten) throw new Error("Connected Mini learned return could not finish its claimed immutable payload.");
        written += bytesWritten;
      }
      offset += bytesRead;
    }
    if (checksum.digest("hex") !== expected.sha256 || !EXACT(await input.stat({ bigint: true }), info) ||
        !EXACT(await owned(path, false, info.dev), info)) throw new Error("Connected Mini learned return lost verified source bytes.");
  } finally { await input.close(); }
}

export async function installStagedMiniConnectedLearnedReturn(stage: StagedMiniConnectedLearnedReturn,
  options: MiniConnectedLearnedReturnInstallOptions): Promise<InstalledMiniConnectedLearnedReturn> {
  await assertStagedMiniConnectedLearnedReturnCurrent(stage);
  await options.requireCurrent(); options.requireUnloaded();
  const parentEngine = join(stage.parentDirectory, "engine"), stagedEngine = join(stage.storageDirectory, "engine");
  const liveRoot = join(parentEngine, "brain.json"), candidateRoot = join(stagedEngine, "brain.json"), childRoot = join(stage.childDirectory, "engine", "brain.json");
  const engine = await owned(parentEngine, true), previous = await owned(liveRoot, false, engine.dev), candidate = await owned(candidateRoot, false, engine.dev);
  const childSelection = await owned(childRoot, false);
  const oldReceipt = { bytes: checkedExtent(previous), sha256: stage.parentRootSha256 };
  const newReceipt = { bytes: checkedExtent(candidate), sha256: stage.selected.selectedRootSha256 };
  const members = stage.addedFiles;
  const total = members.reduce((sum, file) => sum + BigInt(file.bytes), BigInt(newReceipt.bytes));
  if (!members.length || new Set(members.map(file => file.path)).size !== members.length ||
      members.some(file => !BANK.test(file.path) && !REGIONAL.test(file.path)) || total > BigInt(Number.MAX_SAFE_INTEGER) ||
      oldReceipt.sha256 === newReceipt.sha256) throw new Error("Connected Mini learned return stage lost its closed new native member selection.");
  await options.checkDisk(Number(total));
  await admitWholeBrainCatalogMemory(options, 2 * WINDOW, "Connected Mini learned-return installation window");
  const window = Buffer.alloc(WINDOW), files: CreatedFile[] = [], dirs: OwnedPath[] = [];
  const pins = new Map<string, OwnedPath>([[parentEngine, { path: parentEngine, owner: engine }]]);
  const temporary = join(parentEngine, `.mini-learned-return-${randomUUID()}.next`);
  let attemptedPublication = false, renamed = false, unconfirmedCreated = false;
  const result = () => Object.freeze({ brainId: stage.selected.brainId, parentRootSha256: oldReceipt.sha256,
    childRootSha256: stage.childRootSha256, selectedRootSha256: newReceipt.sha256 });
  const needDirectory = async (path: string, fresh: boolean) => {
    const prior = pins.get(path);
    if (prior) { requirePinnedPath(prior, true); return; }
    const parent = pins.get(dirname(path));
    if (!parent) throw new Error("Connected Mini learned return has no checked destination parent.");
    requirePinnedPath(parent, true);
    let created = false;
    try { await mkdir(path, { mode: 0o700 }); created = unconfirmedCreated = true; }
    catch (error) { if (fresh || (error as NodeJS.ErrnoException).code !== "EEXIST") throw error; }
    const pinned = { path, owner: await owned(path, true, engine.dev) };
    if (created) { dirs.push(pinned); unconfirmedCreated = false; }
    pins.set(path, pinned);
  };
  const write = async (source: string, target: string, receipt: ReviewedFile, input?: BigIntStats) => {
    await options.checkDisk(receipt.bytes); options.signal?.throwIfAborted();
    const directory = pins.get(dirname(target));
    if (!directory) throw new Error("Connected Mini learned return is missing a checked destination directory.");
    const sourceInfo = input ?? await owned(source, false, engine.dev);
    requirePinnedPath(directory, true);
    const output = await open(target, "wx", 0o600);
    unconfirmedCreated = true;
    let claimed: CreatedFile | undefined;
    try {
      claimed = { path: target, owner: await output.stat({ bigint: true }) };
      files.push(claimed);
      unconfirmedCreated = false;
      await transfer(source, sourceInfo, receipt, window, options.signal, output);
      await output.sync();
    } finally {
      try { if (claimed) claimed.completed = await output.stat({ bigint: true }); }
      finally { await output.close(); }
    }
    await transfer(target, await owned(target, false, engine.dev), receipt, window, options.signal);
    return claimed!;
  };
  const observe = async (): Promise<"previous" | "selected" | "unknown"> => {
    try {
      const current = await owned(liveRoot, false, engine.dev);
      if (attemptedPublication && files.at(-1)?.path === temporary && SAME(current, files.at(-1)!.owner)) {
        await transfer(liveRoot, current, newReceipt, window);
        for (const file of files) if (file.path !== temporary) {
          if (!file.completed) return "unknown";
          requirePinnedPath({ path: file.path, owner: file.completed }, false, true);
        }
        return "selected";
      }
      if (EXACT(current, previous)) { await transfer(liveRoot, current, oldReceipt, window); return "previous"; }
    } catch { /* Never infer success or remove candidate data from an unreadable Root. */ }
    return "unknown";
  };
  try {
    await transfer(liveRoot, previous, oldReceipt, window, options.signal);
    for (const file of members) {
      options.signal?.throwIfAborted();
      const path = file.path.split("/"), family = join(parentEngine, path[0]!);
      await needDirectory(family, false);
      if (path.length === 3) await needDirectory(join(family, path[1]!), true);
      await write(join(stagedEngine, ...path), join(parentEngine, ...path), file);
    }
    const root = await write(candidateRoot, temporary, newReceipt, candidate);
    await assertStagedMiniConnectedLearnedReturnPrecommit(stage);
    await transfer(liveRoot, previous, oldReceipt, window, options.signal);
    await options.requireCurrent();
    // Nothing asynchronous is allowed between these final guards and rename.
    options.signal?.throwIfAborted();
    for (const dir of pins.values()) requirePinnedPath(dir, true);
    for (const file of files) {
      if (!file.completed) throw new Error("Connected Mini learned return left an unfinished new member.");
      requirePinnedPath({ path: file.path, owner: file.completed }, false, true);
    }
    requirePinnedPath({ path: liveRoot, owner: previous }, false, true);
    requirePinnedPath({ path: childRoot, owner: childSelection }, false, true);
    options.requireUnloaded();
    options.signal?.throwIfAborted();
    if (!root.completed || root.path !== temporary) throw new Error("Connected Mini learned return is missing its Root-last candidate.");
    attemptedPublication = true;
    renameSync(temporary, liveRoot);
    renamed = true;
    if (await observe() === "selected") return result();
    throw new Error("Connected Mini learned return did not confirm its new selected Root.");
  } catch (error) {
    const observed = await observe();
    if (observed === "selected") return result(); // Cancellation after the actual commit is not a rollback.
    if (observed !== "previous" || renamed || unconfirmedCreated) throw new MiniConnectedLearnedReturnPublicationUncertain(stage, error);
    try {
      for (const file of [...files].reverse()) {
        if (!await existing(file.path)) continue;
        if (!file.completed) throw new Error("Cannot retire an unconfirmed new Connected Mini member.");
        requirePinnedPath({ path: liveRoot, owner: previous }, false, true);
        requirePinnedPath({ path: file.path, owner: file.completed }, false, true);
        unlinkSync(file.path);
      }
      for (const dir of [...dirs].reverse()) {
        if (!await existing(dir.path)) continue;
        requirePinnedPath({ path: liveRoot, owner: previous }, false, true);
        requirePinnedPath(dir, true); rmdirSync(dir.path); // Never remove unowned children recursively.
      }
    } catch (cleanup) { throw new MiniConnectedLearnedReturnPublicationUncertain(stage, new AggregateError([error, cleanup])); }
    throw error;
  }
}
