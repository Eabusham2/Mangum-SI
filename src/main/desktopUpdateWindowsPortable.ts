import { spawn } from "node:child_process";
import { randomBytes } from "node:crypto";
import { constants, type BigIntStats } from "node:fs";
import { lstat, mkdir, mkdtemp, open, readdir, realpath, rename, rm } from "node:fs/promises";
import { basename, dirname, isAbsolute, join, win32 } from "node:path";
import { setTimeout as delay } from "node:timers/promises";
import { requireDiskWrite } from "./diskSpace";
import { portableDirectoryIdentity, portableFile, portableOwnsDirectory, portableWriteJson, windowsPortableArchitecture, type PortableIoHooks } from "./portableWorkspaceFiles";
import { extractStreamingZip } from "./streamingZip";
import { portableProductIdentity } from "./portableRuntimeNative.mjs";

const STAGE_PREFIX = ".omni-desktop-update-";
const APP_ASAR = "resources/app.asar";
const APP_RECEIPT = "resources/portable-runtime.json";
const ENGINE_EXE = "resources/engine-runtime/omni-engine.exe";
const TOP_DIRECTORIES = new Set(["locales", "resources"]);
const COMMON_TOP_FILES = ["chrome_100_percent.pak", "chrome_200_percent.pak", "chrome_crashpad_handler.exe",
  "d3dcompiler_47.dll", "dxcompiler.dll", "dxil.dll", "ffmpeg.dll", "icudtl.dat", "libEGL.dll", "libGLESv2.dll", "resources.pak",
  "snapshot_blob.bin", "v8_context_snapshot.bin", "vk_swiftshader.dll", "vk_swiftshader_icd.json", "vulkan-1.dll", "LICENSE", "LICENSES.chromium.html"];
const runtimeFiles = (productName?: string) => new Set([portableProductIdentity(productName).windowsExe, ...COMMON_TOP_FILES]);
const RELEASE_VERSION = /^(0|[1-9]\d{0,8})\.(0|[1-9]\d{0,8})\.(0|[1-9]\d{0,8})$/;
const SHA256 = /^[a-f0-9]{64}$/;
const io: PortableIoHooks = { checkDisk: (path, bytes) => requireDiskWrite(path, { operationWriteBytes: bytes }), admit: bytes => {
  if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > 256 * 1024) throw new Error("Windows update metadata exceeds its size limit.");
} };

interface PortableUpdateInput {
  productName?: string;
  archive: string;
  executable: string;
  helperPath: string;
  version: string;
  arch: string;
  parentPid: number;
  sourceCommit?: string;
  signal?: AbortSignal;
}
interface RuntimeEntry { name: string; directory: boolean; previous: boolean; incoming: boolean }

function fileIdentity(info: BigIntStats): string {
  return [info.dev, info.ino, info.size, info.mtimeNs, info.ctimeNs].join(":");
}

async function readSmallFile(path: string, maximumBytes: number): Promise<string> {
  const before = await lstat(path, { bigint: true });
  if (!before.isFile() || before.isSymbolicLink() || before.size < 1n || before.size > BigInt(maximumBytes)) throw new Error("Windows update metadata is missing, unsafe or oversized.");
  const signature = fileIdentity(before), handle = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try {
    if (fileIdentity(await handle.stat({ bigint: true })) !== signature) throw new Error("Windows update metadata changed before reading.");
    const data = Buffer.alloc(Number(before.size));
    let read = 0;
    while (read < data.length) {
      const next = await handle.read(data, read, data.length - read, read);
      if (!next.bytesRead) break;
      read += next.bytesRead;
    }
    if (read !== data.length || fileIdentity(await handle.stat({ bigint: true })) !== signature ||
        fileIdentity(await lstat(path, { bigint: true })) !== signature) {
      throw new Error("Windows update metadata changed during reading.");
    }
    return new TextDecoder("utf-8", { fatal: true }).decode(data);
  } finally { await handle.close(); }
}

function validatePackageEntry(path: string, directory: boolean, files: ReadonlySet<string>): void {
  const slash = path.indexOf("/"), top = slash < 0 ? path : path.slice(0, slash);
  if ((slash >= 0 || directory) ? !TOP_DIRECTORIES.has(top) : !files.has(top)) {
    throw new Error(`The Windows ZIP contains an unowned runtime path: ${path}`);
  }
}

async function verifyIncoming(root: string, input: PortableUpdateInput, hooks: PortableIoHooks): Promise<void> {
  const executable = portableProductIdentity(input.productName).windowsExe;
  const receipt = JSON.parse(await readSmallFile(join(root, ...APP_RECEIPT.split("/")), 4096));
  if (!receipt || receipt.format !== "omni-portable-runtime" || receipt.version !== 1 || receipt.portableProtocol !== 1 ||
      receipt.platform !== "win32" || receipt.executable !== executable || receipt.appVersion !== input.version ||
      typeof receipt.sourceCommit !== "string" || !/^[a-f0-9]{40}$/.test(receipt.sourceCommit) ||
      (input.sourceCommit !== undefined && receipt.sourceCommit !== input.sourceCommit)) {
    throw new Error("The downloaded Windows runtime version or release identity does not match the selected update.");
  }
  if (receipt.architecture !== input.arch || !["x64", "arm64"].includes(receipt.workerArchitecture) ||
      (input.arch === "x64" && receipt.workerArchitecture !== "x64") ||
      await windowsPortableArchitecture(root, executable) !== input.arch ||
      await windowsPortableArchitecture(root, ENGINE_EXE) !== receipt.workerArchitecture) {
    throw new Error("The downloaded Windows runtime or worker architecture does not match the selected update.");
  }
  const pinned = receipt.appAsar;
  if (!pinned || pinned.path !== APP_ASAR || typeof pinned.sha256 !== "string" || !SHA256.test(pinned.sha256) ||
      !Number.isSafeInteger(pinned.bytes) || pinned.bytes < 1) throw new Error("The downloaded Windows runtime has an invalid ASAR hash receipt.");
  const actual = await portableFile(root, APP_ASAR, hooks);
  if (actual.sha256 !== pinned.sha256 || actual.bytes !== pinned.bytes) throw new Error("The downloaded Windows application ASAR hash does not match its runtime receipt.");
  for (const name of ["icudtl.dat", "resources.pak", "locales/en-US.pak"]) {
    const file = await lstat(join(root, ...name.split("/")));
    if (!file.isFile() || file.isSymbolicLink() || !file.size) throw new Error(`The downloaded Windows runtime is missing ${name}.`);
  }
}

/** Only the packaged runtime names can be operands. All other root entries stay put. */
async function runtimeEntries(root: string, productName?: string): Promise<Set<string>> {
  const folded = new Map([...TOP_DIRECTORIES, ...runtimeFiles(productName)].map(name => [name.toUpperCase(), name]));
  const names = new Set<string>();
  for (const item of await readdir(root, { withFileTypes: true })) {
    const canonical = folded.get(item.name.toUpperCase());
    if (!canonical) continue;
    if (item.name !== canonical || item.isSymbolicLink() || !(TOP_DIRECTORIES.has(canonical) ? item.isDirectory() : item.isFile())) {
      throw new Error(`The Windows installation contains an unsafe runtime entry: ${item.name}`);
    }
    names.add(canonical);
  }
  return names;
}

async function createStage(root: string): Promise<string> {
  const parent = dirname(root);
  // Prefer a sibling on the same volume. A drive-root install or a directory
  // whose parent is not writable can use a private subtree outside the payload.
  if (parent !== root) {
    try {
      const [parentInfo, rootInfo] = await Promise.all([lstat(parent, { bigint: true }), lstat(root, { bigint: true })]);
      if (parentInfo.dev === rootInfo.dev) return await mkdtemp(join(parent, STAGE_PREFIX));
    } catch (error) {
      if (!["EACCES", "EPERM", "EROFS"].includes((error as NodeJS.ErrnoException).code ?? "")) throw error;
    }
  }
  return mkdtemp(join(root, STAGE_PREFIX));
}

async function launchHelper(helper: string, stage: string, nonce: string): Promise<void> {
  if (process.platform !== "win32") throw new Error("The Windows update helper is only available on Windows.");
  const systemRoot = process.env.SystemRoot ?? "C:\\Windows";
  if (!/^[a-z]:\\/i.test(systemRoot)) throw new Error("Windows system PowerShell cannot be located safely.");
  const powershell = win32.join(systemRoot, "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
  const encoded = Buffer.from(helper, "utf16le").toString("base64");
  if (encoded.length > 29_000) throw new Error("The Windows update helper exceeds the safe command-line length.");
  const env: NodeJS.ProcessEnv = { ...process.env, OMNI_DESKTOP_UPDATE_STAGE: stage, OMNI_DESKTOP_UPDATE_NONCE: nonce };
  for (const key of Object.keys(env)) if (/^(?:ELECTRON_RUN_AS_NODE|NODE_OPTIONS|NODE_PATH|PSMODULEPATH)$/i.test(key)) delete env[key];
  env.PSModulePath = win32.join(win32.dirname(powershell), "Modules");
  const child = spawn(powershell, ["-NoLogo", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
    { cwd: stage, detached: true, windowsHide: true, stdio: "ignore", env });
  let error: Error | undefined;
  const exited = new Promise<void>(resolve => {
    child.once("error", cause => { error = cause; resolve(); });
    child.once("exit", () => { error ??= new Error("Windows update helper exited before it was ready."); resolve(); });
  });
  try {
    const start = performance.now();
    while (performance.now() - start < 25_000) {
      if (error) {
        let detail: unknown;
        try { detail = JSON.parse(await readSmallFile(join(stage, "result.json"), 16_384)).detail; } catch { /* No authenticated helper report. */ }
        if (typeof detail === "string" && detail) throw new Error(detail.slice(0, 2500));
        throw error;
      }
      try {
        if (await readSmallFile(join(stage, "ready"), 128) !== nonce) throw new Error("The Windows update helper acknowledged a different update.");
        child.unref(); return;
      } catch (cause) {
        if ((cause as NodeJS.ErrnoException).code !== "ENOENT") throw cause;
      }
      await delay(50);
    }
    throw new Error("Windows update helper did not get ready. The current app was not replaced.");
  } catch (cause) {
    child.kill(); // Only our waiting helper; Studio and its work are never forcibly stopped.
    await Promise.race([exited, delay(1000)]);
    throw cause;
  }
}

export async function prepareWindowsPortableUpdate(input: PortableUpdateInput): Promise<{ launch(): Promise<void>; discard(): Promise<void> }> {
  const product = portableProductIdentity(input.productName), files = runtimeFiles(product.productName);
  if (![input.archive, input.executable, input.helperPath].every(isAbsolute) || basename(input.executable) !== product.windowsExe ||
      !RELEASE_VERSION.test(input.version) || !["x64", "arm64"].includes(input.arch) || !Number.isInteger(input.parentPid) ||
      input.parentPid < 1 || input.parentPid > 0x7fff_ffff) throw new Error("The Windows ZIP update inputs are invalid.");
  const hooks = { ...io, signal: input.signal };
  input.signal?.throwIfAborted();
  const root = await realpath(dirname(input.executable));
  const liveExecutable = join(root, product.windowsExe);
  if (await windowsPortableArchitecture(root, product.windowsExe) !== input.arch) throw new Error("The running Windows executable has the wrong architecture for this update.");
  const liveExecutableIdentity = fileIdentity(await lstat(liveExecutable, { bigint: true }));
  const rootIdentity = await portableDirectoryIdentity(root);
  const helper = await readSmallFile(input.helperPath, 10_750);
  const archiveBefore = await lstat(input.archive, { bigint: true });
  if (!archiveBefore.isFile() || archiveBefore.isSymbolicLink() || archiveBefore.size < 22n || archiveBefore.size > 2n * 1024n ** 3n) {
    throw new Error("The Windows ZIP archive is missing, unsafe or too large.");
  }
  const stage = await createStage(root);
  const stageIdentity = await portableDirectoryIdentity(stage);
  const discardStage = async (): Promise<void> => {
    if (await portableOwnsDirectory(stage, stageIdentity)) await rm(stage, { recursive: true, force: true, maxRetries: 5 });
  };
  try {
    if (stageIdentity.device !== rootIdentity.device) throw new Error("Windows update staging must be on the installation volume.");
    const archive = await extractStreamingZip(input.archive, stage, {
      windowsApplication: { validateEntry: (path, directory) => validatePackageEntry(path, directory, files) }, signal: input.signal, checkDisk: hooks.checkDisk
    });
    if (fileIdentity(archiveBefore) !== fileIdentity(await lstat(input.archive, { bigint: true }))) throw new Error("The Windows ZIP archive was changed while staging the update.");
    await verifyIncoming(archive.root, input, hooks);
    const [previous, incoming] = await Promise.all([runtimeEntries(root, product.productName), runtimeEntries(archive.root, product.productName)]);
    const entries: RuntimeEntry[] = [...new Set([...previous, ...incoming])].map(name => ({
      name, directory: TOP_DIRECTORIES.has(name), previous: previous.has(name), incoming: incoming.has(name)
    }));
    await rename(archive.root, join(stage, "incoming"));
    await mkdir(join(stage, "previous"), { mode: 0o700 });
    const nonce = randomBytes(32).toString("hex");
    await portableWriteJson(join(stage, "plan.json"), { version: 1, target: input.version, root, nonce, parentPid: input.parentPid, entries,
      productName: product.productName }, hooks, true);
    let state: "prepared" | "handing-off" | "handed-off" | "discarded" = "prepared";
    let handoff: Promise<void> | undefined;
    return {
      launch() {
        if (state === "discarded") return Promise.reject(new Error("The staged Windows update was discarded."));
        if (handoff) return handoff;
        state = "handing-off";
        handoff = (async () => {
          if (!await portableOwnsDirectory(root, rootIdentity) || !await portableOwnsDirectory(stage, stageIdentity) ||
              fileIdentity(await lstat(liveExecutable, { bigint: true })) !== liveExecutableIdentity) {
            throw new Error("The Windows installation or update stage changed before restart.");
          }
          await launchHelper(helper, stage, nonce);
          state = "handed-off";
        })().catch(error => { state = "prepared"; throw error; });
        return handoff;
      },
      async discard() {
        if (state === "handing-off") await handoff?.catch(() => undefined);
        if (state === "handed-off" || state === "discarded") return;
        state = "discarded";
        await discardStage();
      }
    };
  } catch (error) {
    await discardStage().catch(() => undefined);
    throw error;
  }
}
