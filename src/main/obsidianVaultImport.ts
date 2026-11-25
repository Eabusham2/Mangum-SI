import { constants, type BigIntStats, type Dirent } from "node:fs";
import { lstat, open, opendir, realpath, type FileHandle } from "node:fs/promises";
import { basename, extname, isAbsolute, join, relative, sep } from "node:path";
import { TextDecoder } from "node:util";
import type { UserProfileVaultImport } from "../shared/userProfile";
import type { UserProfileResourceAdmission } from "./userProfileService";

export type ObsidianVaultImportErrorCode = "resources" | "empty" | "changed" | "invalid" | "unavailable";
export class ObsidianVaultImportError extends Error {
  readonly name = "ObsidianVaultImportError";
  constructor(readonly code: ObsidianVaultImportErrorCode, message: string) { super(message); }
}

const TEXT_EXTENSIONS = new Set([".md", ".markdown", ".txt", ".canvas", ".base"]);
const EXCLUDED_DIRECTORIES = new Set(["node_modules", "__MACOSX", "$RECYCLE.BIN", "System Volume Information"]);
const READ_CHUNK_BYTES = 64 * 1024;
const changed = () => new ObsidianVaultImportError("changed", "The vault changed during import. Please try again when its notes are saved.");
const resourcesUnavailable = () => new ObsidianVaultImportError("resources", "The vault needs more available memory or resources to import safely. Free resources or increase RCC allocation, then try again. No notes were imported.");
const intrinsicResourceFailure = (error: unknown) => error instanceof RangeError
  || ["ENOMEM", "EMFILE", "ENFILE", "ENAMETOOLONG", "ERR_BUFFER_TOO_LARGE", "ERR_STRING_TOO_LONG", "ERR_OUT_OF_RANGE"]
    .includes(String((error as NodeJS.ErrnoException)?.code));

interface ObservedPath { path: string; stamp: BigIntStats }
interface Directory extends ObservedPath { relativeName: string; parent?: Directory }
interface DirectoryFrame { directory: Directory; entries: Dirent[]; entryBytes: number; index: number }

function exact(value: number): number {
  if (!Number.isSafeInteger(value) || value < 0) throw resourcesUnavailable();
  return value;
}
function sum(...values: number[]): number { return values.reduce((total, value) => exact(total + exact(value)), 0); }
function textBytes(units: number): number { return exact(exact(units) * 2); }
function count(counts: Record<string, number>, name: string): void { counts[name] = sum(counts[name] ?? 0, 1); }

/** Conservative live text/metadata estimates, not a content or traversal quota.
 * The callback receives the prospective peak and its already-retained portion
 * so Main can admit only new growth against fresh RCC/physical resources.
 */
class ImportMemory {
  private retained = 0;
  constructor(private readonly admission: Pick<UserProfileResourceAdmission, "admitMemory">) {}
  async check(growth: number, purpose: string): Promise<void> {
    const peak = sum(this.retained, growth);
    try { await this.admission.admitMemory?.(peak, purpose, this.retained); }
    catch { throw resourcesUnavailable(); }
  }
  async retain(growth: number, purpose: string): Promise<void> {
    await this.check(growth, purpose);
    this.retained = sum(this.retained, growth);
  }
  release(bytes: number): void { this.retained = exact(this.retained - exact(bytes)); }
}

function same(left: BigIntStats, right: BigIntStats): boolean {
  return left.dev === right.dev && left.ino === right.ino && left.mode === right.mode
    && left.nlink === right.nlink && left.size === right.size
    && left.mtimeNs === right.mtimeNs && left.ctimeNs === right.ctimeNs;
}
function within(root: string, target: string): boolean {
  const suffix = relative(root, target);
  return suffix === "" || !isAbsolute(suffix) && suffix !== ".." && !suffix.startsWith(`..${sep}`);
}
async function observed<T>(operation: () => Promise<T>): Promise<T> {
  try { return await operation(); }
  catch (error) {
    if (["ENOENT", "ENOTDIR", "ELOOP"].includes(String((error as NodeJS.ErrnoException).code))) throw changed();
    throw error;
  }
}
async function check(root: string, item: ObservedPath): Promise<void> {
  const current = await observed(() => lstat(item.path, { bigint: true }));
  if (current.isSymbolicLink() || !same(current, item.stamp)) throw changed();
  const resolved = await observed(() => realpath(item.path));
  if (resolved !== item.path || !within(root, resolved)) throw changed();
}
async function checkChain(root: string, directory: Directory): Promise<void> {
  for (let item: Directory | undefined = directory; item; item = item.parent) {
    await check(root, item);
  }
}
async function readEntries(directory: Directory, counts: Record<string, number>, memory: ImportMemory): Promise<{ entries: Dirent[]; bytes: number }> {
  await memory.check(4096, "open vault directory enumeration");
  const stream = await observed(() => opendir(directory.path));
  const entries: Dirent[] = [];
  let bytes = 0;
  try {
    while (true) {
      await memory.check(1024, "read next vault directory entry");
      const entry = await stream.read();
      if (entry === null) break;
      const entryBytes = sum(512, textBytes(entry.name.length), textBytes(directory.path.length));
      await memory.retain(entryBytes, "retain vault directory entry metadata");
      count(counts, "entries"); bytes = sum(bytes, entryBytes);
      entries.push(entry);
    }
  } finally { await stream.close(); }
  await memory.check(exact(entries.length * 16), "sort vault directory entries");
  entries.sort((left, right) => left.name < right.name ? -1 : left.name > right.name ? 1 : 0);
  return { entries, bytes };
}

/** Explicit read-only text import. Links, plugins, Canvas and Base are never executed.
 * Portable Node containment/identity checks detect ordinary changes; this does
 * not claim native openat-strength protection against hostile directory races.
 */
export async function readObsidianVault(directory: string,
  admission: Pick<UserProfileResourceAdmission, "admitMemory"> = {}): Promise<UserProfileVaultImport> {
  try {
    if (typeof directory !== "string" || !isAbsolute(directory) || directory.includes("\0"))
      throw new ObsidianVaultImportError("invalid", "Choose a local vault folder to import.");
    const memory = new ImportMemory(admission);
    await memory.retain(sum(4096, textBytes(directory.length)), "inspect chosen vault folder");
    const selected = await lstat(directory, { bigint: true });
    if (!selected.isDirectory() || selected.isSymbolicLink())
      throw new ObsidianVaultImportError("invalid", "The selected vault must be a real folder, not a link.");
    const root = await realpath(directory);
    const rootStamp = await lstat(root, { bigint: true });
    if (!same(selected, rootStamp)) throw changed();
    const allDirectories: ObservedPath[] = [], notes: ObservedPath[] = [], sections: string[] = [];
    const counts = { entries: 0, noteCount: 0, skippedFileCount: 0, excludedDirectoryCount: 0 };
    const visited = new Set<string>(), stack: DirectoryFrame[] = [];
    let textLength = 0;

    async function note(path: string, stamp: BigIntStats, relativeName: string, parent: Directory): Promise<void> {
      await checkChain(root, parent);
      const resolved = await observed(() => realpath(path));
      if (resolved !== path || !within(root, resolved)) throw changed();
      await memory.check(4096, "open vault text note");
      const file = await observed(() => open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0) | (constants.O_NONBLOCK ?? 0)));
      let transientBytes = 0;
      async function transient(bytes: number, purpose: string): Promise<void> {
        await memory.retain(bytes, purpose); transientBytes = sum(transientBytes, bytes);
      }
      try {
        const before = await file.stat({ bigint: true });
        if (!before.isFile() || before.nlink !== 1n || !same(before, stamp)) throw changed();
        const size = exact(Number(before.size));
        if (BigInt(size) !== before.size) throw resourcesUnavailable();
        const end = sum(size, 1);
        const record = { path, stamp: before };
        await checkChain(root, parent); await check(root, record);
        await memory.check(textBytes(sum(16, exact(relativeName.length * 6))), "encode vault relative filename header");
        const header = `## File: ${JSON.stringify(relativeName)}\n\n`;
        await transient(textBytes(header.length), "retain vault filename header");
        const bufferBytes = Math.min(READ_CHUNK_BYTES, end);
        await transient(sum(bufferBytes, 1024), "allocate streaming vault UTF-8 decoder");
        const buffer = Buffer.allocUnsafe(bufferBytes);
        const decoder = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true });
        const fragments: string[] = [];
        let position = 0, units = 0;
        async function append(value: string): Promise<void> {
          if (!value.length) return;
          await transient(sum(textBytes(value.length), 16), "retain decoded vault note text");
          units = sum(units, value.length);
          fragments.push(value);
        }
        while (position <= size) {
          const length = Math.min(buffer.length, end - position);
          const { bytesRead } = await file.read(buffer, 0, length, position);
          exact(bytesRead);
          if (bytesRead > length) throw resourcesUnavailable();
          if (!bytesRead) break;
          position = sum(position, bytesRead);
          if (position > size) throw changed();
          await memory.check(sum(textBytes(bytesRead), 16), "decode next vault UTF-8 text chunk");
          try { await append(decoder.decode(buffer.subarray(0, bytesRead), { stream: true })); }
          catch (error) {
            if (error instanceof ObsidianVaultImportError) throw error;
            if (intrinsicResourceFailure(error)) throw resourcesUnavailable();
            throw new ObsidianVaultImportError("invalid", "A vault note is not valid UTF-8 text. No notes were imported.");
          }
        }
        await memory.check(16, "finish vault UTF-8 decoder");
        try { await append(decoder.decode()); }
        catch (error) {
          if (error instanceof ObsidianVaultImportError) throw error;
          if (intrinsicResourceFailure(error)) throw resourcesUnavailable();
          throw new ObsidianVaultImportError("invalid", "A vault note is not valid UTF-8 text. No notes were imported.");
        }
        if (position !== size || !same(await file.stat({ bigint: true }), before)) throw changed();
        await checkChain(root, parent); await check(root, record);
        await memory.retain(sum(1024, textBytes(path.length)), "retain vault note final-revalidation metadata");
        notes.push(record);
        await transient(textBytes(units), "join decoded vault note text");
        const content = fragments.join("");
        if (!/\S/u.test(content)) { count(counts, "skippedFileCount"); return; }
        const sectionLength = sum(header.length, content.length, 2);
        await memory.retain(sum(textBytes(sectionLength), 16), "retain complete vault note section");
        const section = header + content + "\n\n";
        sections.push(section); textLength = sum(textLength, section.length); count(counts, "noteCount");
      } finally { memory.release(transientBytes); await file.close(); }
    }

    async function enter(path: string, stamp: BigIntStats, relativeName: string, parent?: Directory): Promise<void> {
      const identity = `${stamp.dev}:${stamp.ino}`;
      if (visited.has(identity)) { count(counts, "excludedDirectoryCount"); return; }
      if (parent) await checkChain(root, parent);
      await memory.check(4096, "open vault directory identity");
      let handle: FileHandle | undefined;
      try { handle = await observed(() => open(path, constants.O_RDONLY | (constants.O_DIRECTORY ?? 0) | (constants.O_NOFOLLOW ?? 0))); }
      catch (error) {
        // Windows may permit directory enumeration without exposing a readable
        // directory fd. Retain the same path identity/containment checks there.
        if (process.platform !== "win32" || !["EPERM", "EISDIR", "EACCES"].includes(String((error as NodeJS.ErrnoException).code))) throw error;
      }
      try {
        const opened = handle ? await handle.stat({ bigint: true }) : await observed(() => lstat(path, { bigint: true }));
        if (!opened.isDirectory() || !same(opened, stamp)) throw changed();
        await memory.retain(sum(1024, textBytes(path.length), textBytes(relativeName.length), textBytes(identity.length)),
          "retain vault directory identity and traversal metadata");
        const current: Directory = { path, stamp: opened, relativeName, parent };
        allDirectories.push(current);
        visited.add(identity);
        await checkChain(root, current);
        const listing = await readEntries(current, counts, memory);
        if (handle && !same(await handle.stat({ bigint: true }), opened)) throw changed();
        await checkChain(root, current);
        stack.push({ directory: current, entries: listing.entries, entryBytes: listing.bytes, index: 0 });
      } finally { await handle?.close(); }
    }

    await enter(root, rootStamp, "");
    while (stack.length) {
      const frame = stack[stack.length - 1]!;
      if (frame.index >= frame.entries.length) {
        await checkChain(root, frame.directory);
        stack.pop(); memory.release(frame.entryBytes);
        continue;
      }
      const entry = frame.entries[frame.index++]!;
      const current = frame.directory;
      const childBytes = sum(2048, textBytes(sum(current.path.length, entry.name.length, 1)),
        textBytes(sum(current.relativeName.length, entry.name.length, 1)));
      await memory.retain(childBytes, "inspect vault child path and metadata");
      try {
        if (entry.name === "." || entry.name === ".." || basename(entry.name) !== entry.name) throw changed();
        const childName = current.relativeName ? `${current.relativeName}/${entry.name}` : entry.name;
        const childPath = join(current.path, entry.name), child = await observed(() => lstat(childPath, { bigint: true }));
        if (child.isSymbolicLink()) { count(counts, "skippedFileCount"); continue; }
        if (child.isDirectory()) {
          if (entry.name.startsWith(".") || EXCLUDED_DIRECTORIES.has(entry.name)) count(counts, "excludedDirectoryCount");
          else await enter(childPath, child, childName, current);
        } else if (!child.isFile() || child.nlink !== 1n || entry.name.startsWith(".")
            || !TEXT_EXTENSIONS.has(extname(entry.name).toLowerCase())) count(counts, "skippedFileCount");
        else await note(childPath, child, childName, current);
      } finally { memory.release(childBytes); }
    }

    if (!counts.noteCount) throw new ObsidianVaultImportError("empty", "This folder has no non-empty supported text notes to import.");
    await memory.retain(sum(textBytes(textLength), 16), "join complete vault text");
    const text = sections.join("");
    await memory.check(sum(512, textBytes(root.length), textBytes(textLength)), "return complete vault snapshot");
    // Recheck even early notes after later files were read. A partial snapshot
    // never escapes if an ordinary save/rename/replacement is detected, even
    // if it happened during the final resource-admission callback.
    for (const item of allDirectories) await check(root, item);
    for (const item of notes) await check(root, item);
    return { vaultName: basename(root) || "Vault", text, noteCount: counts.noteCount,
      skippedFileCount: counts.skippedFileCount, excludedDirectoryCount: counts.excludedDirectoryCount };
  } catch (error) {
    if (error instanceof ObsidianVaultImportError) throw error;
    if (intrinsicResourceFailure(error)) throw resourcesUnavailable();
    throw new ObsidianVaultImportError("unavailable", "The vault could not be read. Check that the folder is available and readable, then try again.");
  }
}
