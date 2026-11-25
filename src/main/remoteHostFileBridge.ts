import { createHash, randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { lstat, open, opendir, realpath, rename, rm } from "node:fs/promises";
import { basename, dirname, join, relative, isAbsolute } from "node:path";
import { Readable } from "node:stream";
import { requireDiskWrite } from "./diskSpace";
import type { RemoteHostFileBridge, RemoteHostUploadFile, RemoteHostUploadSelection } from "./remoteHostClient";

interface NativeDialogs {
  open(options: Record<string, unknown>): Promise<{ canceled: boolean; filePaths: string[] }>;
  save(options: Record<string, unknown>): Promise<{ canceled: boolean; filePath?: string }>;
  message(options: Record<string, unknown>): Promise<{ response: number; checkboxChecked?: boolean }>;
}
const safeOptions = (value: unknown): Record<string, unknown> => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("The host dialog is invalid.");
  const raw = value as Record<string, unknown>, out: Record<string, unknown> = {};
  for (const key of ["title", "message", "detail", "buttonLabel", "checkboxLabel"])
    if (typeof raw[key] === "string") out[key] = raw[key].slice(0, key === "detail" ? 4000 : 512);
  if (typeof raw.defaultPath === "string") out.defaultPath = basename(raw.defaultPath.replaceAll("\\", "/"));
  if (Array.isArray(raw.properties)) out.properties = raw.properties.filter(item =>
    ["openFile", "openDirectory", "multiSelections", "showHiddenFiles", "createDirectory", "dontAddToRecent"].includes(String(item)));
  if (Array.isArray(raw.filters)) out.filters = raw.filters.slice(0, 32).flatMap(value => {
    if (!value || typeof value !== "object") return [];
    const row = value as Record<string, unknown>;
    return typeof row.name === "string" && Array.isArray(row.extensions)
      ? [{ name: row.name.slice(0, 100), extensions: row.extensions.filter(value => typeof value === "string" && /^[A-Za-z0-9.*-]{1,32}$/.test(value)).slice(0, 32) }] : [];
  });
  if (Array.isArray(raw.buttons)) out.buttons = raw.buttons.filter(value => typeof value === "string").slice(0, 12).map(value => value.slice(0, 100));
  if (["none", "info", "error", "question", "warning"].includes(String(raw.type))) out.type = raw.type;
  for (const key of ["defaultId", "cancelId"]) if (Number.isInteger(raw[key]) && Number(raw[key]) >= 0 && Number(raw[key]) < 12) out[key] = raw[key];
  if (typeof raw.checkboxChecked === "boolean") out.checkboxChecked = raw.checkboxChecked;
  return out;
};

async function file(path: string, name = basename(path), relativePath?: string): Promise<RemoteHostUploadFile> {
  const info = await lstat(path);
  if (!info.isFile() || info.isSymbolicLink() || !Number.isSafeInteger(info.size)) throw new Error("Only regular, explicitly selected files can be uploaded.");
  return { kind: "file", name, bytes: info.size, ...(relativePath ? { relativePath } : {}), open: async () => {
    const current = await lstat(path);
    if (!current.isFile() || current.isSymbolicLink() || current.dev !== info.dev || current.ino !== info.ino || current.size !== info.size || current.mtimeMs !== info.mtimeMs)
      throw new Error("The selected upload changed. Select it again.");
    const input = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    const opened = await input.stat();
    if (!opened.isFile() || opened.dev !== info.dev || opened.ino !== info.ino || opened.size !== info.size || opened.mtimeMs !== info.mtimeMs) {
      await input.close(); throw new Error("The selected upload changed before it could be opened.");
    }
    return Readable.toWeb(input.createReadStream({ autoClose: true })) as ReadableStream<Uint8Array>;
  } };
}

/** Resolve only a user-picked tree. Symlinks, device files and path escapes are never followed. */
export async function selectedRemoteUpload(path: string): Promise<RemoteHostUploadSelection> {
  const info = await lstat(path);
  if (info.isSymbolicLink()) throw new Error("A remote upload cannot follow a symbolic link.");
  if (info.isFile()) return file(path);
  if (!info.isDirectory()) throw new Error("Choose a regular file or folder.");
  const root = await realpath(path);
  return { kind: "directory", name: basename(root), files: (async function* () {
    let count = 0;
    async function* walk(directory: string, depth: number): AsyncGenerator<RemoteHostUploadFile & { relativePath: string }> {
      if (depth > 128) throw new Error("The selected directory nesting is too deep.");
      const handle = await opendir(directory);
      for await (const entry of handle) {
        if (++count > 1_000_000) throw new Error("The selected directory contains too many entries for one transfer.");
        const child = join(directory, entry.name), info = await lstat(child);
        if (info.isSymbolicLink()) throw new Error("The selected directory contains a symbolic link; it was not uploaded.");
        const actual = await realpath(child), inside = relative(root, actual);
        if (inside.startsWith("..") || isAbsolute(inside)) throw new Error("The selected directory changed outside its chosen root.");
        if (info.isDirectory()) yield* walk(actual, depth + 1);
        else if (info.isFile()) yield await file(actual, entry.name, relative(root, actual).split("\\").join("/")) as RemoteHostUploadFile & { relativePath: string };
        else throw new Error("The selected directory contains a non-regular file.");
      }
    }
    yield* walk(root, 0);
  })() };
}

export function createRemoteHostFileBridge(dialogs: NativeDialogs, options: {
  /** One explicit .omni handoff; never selected by a remote request or model. */
  importBundle?: () => string | undefined;
} = {}): RemoteHostFileBridge {
  return {
    open: async (raw, context) => {
      if (context.channel === "omni:catalog:select-spill-pools") throw new Error("Choose server storage folders in the remote RCC folder editor.");
      const bundle = options.importBundle?.();
      if (bundle && context.channel !== "omni:brain:import-file") throw new Error("A brain handoff can only answer its exact import dialog.");
      const choice = bundle ? { canceled: false, filePaths: [bundle] } : await dialogs.open(safeOptions(raw));
      if (choice.canceled || !choice.filePaths.length) return { canceled: true };
      const selections: RemoteHostUploadSelection[] = [];
      for (const path of choice.filePaths) { context.signal.throwIfAborted(); selections.push(await selectedRemoteUpload(path)); }
      return { canceled: false, selections };
    },
    save: async raw => {
      const choice = await dialogs.save(safeOptions(raw));
      if (choice.canceled || !choice.filePath) return { canceled: true };
      const destination = choice.filePath;
      return { canceled: false, name: basename(destination), write: async (response, metadata) => {
        if (!response.ok || !response.body || !Number.isSafeInteger(metadata.bytes) || metadata.bytes < 0 || !/^[a-f0-9]{64}$/.test(metadata.sha256))
          throw new Error("The remote download is not a verified complete file.");
        const prior = await lstat(destination).catch((error: NodeJS.ErrnoException) => { if (error.code === "ENOENT") return undefined; throw error; });
        if (prior && (!prior.isFile() || prior.isSymbolicLink())) throw new Error("Choose a regular destination file.");
        await requireDiskWrite(dirname(destination), { operationWriteBytes: metadata.bytes });
        const temporary = join(dirname(destination), `.omni-remote-download-${randomUUID()}.partial`);
        const output = await open(temporary, "wx", 0o600), digest = createHash("sha256"); let written = 0;
        try {
          for await (const chunk of response.body) {
            if (!(chunk instanceof Uint8Array) || written + chunk.byteLength > metadata.bytes) throw new Error("Remote download exceeded its declared size.");
            let offset = 0; while (offset < chunk.byteLength) {
              const result = await output.write(chunk, offset, chunk.byteLength - offset, written + offset);
              if (!result.bytesWritten) throw new Error("The download could not be written."); offset += result.bytesWritten;
            }
            digest.update(chunk); written += chunk.byteLength;
          }
          if (written !== metadata.bytes || digest.digest("hex") !== metadata.sha256) throw new Error("Remote download failed its full-file integrity check.");
          await output.sync(); await output.close(); await rename(temporary, destination);
        } catch (error) { await output.close().catch(() => undefined); await rm(temporary, { force: true }).catch(() => undefined); throw error; }
      } };
    },
    message: async raw => dialogs.message(safeOptions(raw))
  };
}
