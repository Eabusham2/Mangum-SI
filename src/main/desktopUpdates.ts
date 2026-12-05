import { spawn } from "node:child_process";
import { createHash, randomUUID } from "node:crypto";
import { once } from "node:events";
import { constants, createWriteStream, type BigIntStats } from "node:fs";
import { copyFile, lstat, mkdir, mkdtemp, open, opendir, readFile, realpath, rename, rm, rmdir, statfs, unlink, writeFile, type FileHandle } from "node:fs/promises";
import { dirname, isAbsolute, join, relative, sep } from "node:path";
import { pipeline } from "node:stream/promises";
import type { DesktopUpdateState } from "../shared/desktopUpdates";
import { PRODUCT_PUBLISHED_ASSET_PREFIX, PRODUCT_RELEASE_REPOSITORY } from "../shared/productBrand";
import { portableProductIdentity } from "./portableRuntimeNative.mjs";
import { publishNewFile } from "./publishNewFile";

/** Only known products can select a feed; no renderer-selected URLs or names. */
export function desktopUpdateSource(productName?: string) {
  const product = portableProductIdentity(productName);
  const repository = product.productName === "Magnum AI" ? PRODUCT_RELEASE_REPOSITORY : "Eabusham2/Omni-AGI";
  return { ...product, repository, assetPrefix: product.productName === "Magnum AI" ? PRODUCT_PUBLISHED_ASSET_PREFIX : "Omni.AGI.Studio",
    api: `https://api.github.com/repos/${repository}`, release: `https://github.com/${repository}/releases` };
}
const cdnHosts = new Set(["release-assets.githubusercontent.com", "objects.githubusercontent.com", "github-releases.githubusercontent.com"]);
const stableVersion = /^(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})$/;
const sha256 = /^[a-f0-9]{64}$/;
const GiB = 1024 ** 3;
const MiB = 1024 ** 2;
const downloadMarker = ".omni-update-download.json";
const downloadFormat = "omni-desktop-update-download";
const publishedAssetSuffix = /^\d+\.\d+\.\d+-(?:Windows-(?:x64|arm64)\.zip|macOS-(?:x64|arm64)\.(?:zip|dmg)|Linux-(?:x86_64|amd64|arm64|x64)\.(?:AppImage|deb|tar\.gz))$/;

async function quarantinePackage(file: FileHandle, productName: string): Promise<void> {
  // Apply to our open inode, even if the destination name has been replaced.
  const child = spawn("/usr/bin/xattr", ["-w", "com.apple.quarantine",
    `0081;${Math.floor(Date.now() / 1000).toString(16)};${productName};`, "/dev/fd/3"],
    { stdio: ["ignore", "ignore", "ignore", file.fd], signal: AbortSignal.timeout(10_000) });
  const [code] = await once(child, "close");
  if (code !== 0) throw new Error("Could not quarantine the saved Mac package.");
}

type PortableWorkspaceUpdateMode = "mac-portable-workspace" | "linux-portable-workspace";
export type DesktopUpdateMode = "windows-installed" | "windows-portable" | "mac" | "mac-manual" | "linux-appimage" | "linux-managed" | "linux-portable" | PortableWorkspaceUpdateMode;
export function isPortableWorkspaceUpdateMode(mode?: DesktopUpdateMode): mode is PortableWorkspaceUpdateMode {
  return mode === "mac-portable-workspace" || mode === "linux-portable-workspace";
}
type Arch = "x64" | "arm64";
type Row = Record<string, unknown>;
export interface DesktopUpdateCandidate {
  mode: DesktopUpdateMode; arch: Arch; version: string; sourceCommit: string; name: string; size: number; sha256: string; url: string;
  productName?: string;
}
export interface PreparedDesktopUpdate {
  launch(): Promise<void>;
  discard(): Promise<void>;
}
interface Options {
  currentVersion: string;
  /** Exact recognized desktop identity. Omission retains legacy Omni behavior. */
  productName?: string;
  /** Fail closed when a product does not yet have its own verified release source. */
  disabledReason?: string;
  mode?: DesktopUpdateMode;
  arch: string;
  stagingRoot: string;
  preferencesPath: string;
  fetch?: (url: string, init?: RequestInit) => Promise<Response>;
  portablePackage?: {
    chooseDirectory(): Promise<string | undefined>;
    protectedRoots: readonly string[];
    inspectRecovery?(candidate: Readonly<DesktopUpdateCandidate>, file: string, archiveIdentity: string, signal: AbortSignal): Promise<boolean>;
  };
  prepareInstall(candidate: DesktopUpdateCandidate, file: string, archiveIdentity: string): Promise<PreparedDesktopUpdate>;
  requestQuit(): void;
  changed?(state: DesktopUpdateState): void;
}

export function desktopUpdateAssetName(mode: DesktopUpdateMode, arch: Arch, version: string, productName?: string): string {
  const prefix = `${desktopUpdateSource(productName).assetPrefix}-${version}-`;
  switch (mode) {
    // Both contain the same native shell/runtime. Avoid the NSIS uninstaller
    // path on update: it can recursively remove files outside the runtime set.
    case "windows-installed":
    case "windows-portable": return `${prefix}Windows-${arch}.zip`;
    case "mac":
    case "mac-portable-workspace": return `${prefix}macOS-${arch}.zip`;
    case "mac-manual": return `${prefix}macOS-${arch}.dmg`;
    case "linux-appimage": return `${prefix}Linux-${arch === "x64" ? "x86_64" : arch}.AppImage`;
    case "linux-managed": return `${prefix}Linux-${arch === "x64" ? "amd64" : arch}.deb`;
    case "linux-portable":
    case "linux-portable-workspace": return `${prefix}Linux-${arch}.tar.gz`;
  }
}

function row(value: unknown): Row {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("GitHub returned invalid stable release metadata.");
  return value as Row;
}
const fileIdentity = ({ dev, ino, size, ctimeNs, mtimeNs }: BigIntStats): string => [dev, ino, size, ctimeNs, mtimeNs].join(":");
function newer(version: string, current: string): boolean {
  const previous = current.split(".").map(Number);
  for (const [i, value] of version.split(".").map(Number).entries()) if (value !== previous[i]) return value > previous[i]!;
  return false;
}
function exactAsset(assets: unknown[], tag: string, name: string, max: number, release: string) {
  const matches = assets.map(row).filter(item => item.name === name);
  const item = matches[0];
  const url = `${release}/download/${tag}/${name}`;
  if (matches.length !== 1 || !item || item.state !== "uploaded" || item.browser_download_url !== url ||
      typeof item.size !== "number" || !Number.isSafeInteger(item.size) || item.size < 1 || item.size > max ||
      typeof item.digest !== "string" || !item.digest.startsWith("sha256:") || !sha256.test(item.digest.slice(7))) {
    throw new Error(`The stable release does not provide valid update metadata for ${name}.`);
  }
  return { name, url, size: item.size, sha256: item.digest.slice(7) };
}

async function* responseBytes(response: Response) {
  if (!response.body) throw new Error("GitHub returned an empty update response.");
  const reader = response.body.getReader();
  try {
    while (true) {
      const next = await reader.read();
      if (next.done) break;
      yield next.value;
    }
  } finally { await reader.cancel().catch(() => undefined); reader.releaseLock(); }
}
async function jsonResponse(response: Response, limit: number, expected?: { size: number; sha256: string }) {
  const hash = createHash("sha256"), chunks: Uint8Array[] = [];
  let total = 0;
  for await (const bytes of responseBytes(response)) {
    total += bytes.length;
    if (total > (expected?.size ?? limit)) throw new Error("Update metadata exceeds its allowed size.");
    hash.update(bytes); chunks.push(bytes);
  }
  if (expected && (total !== expected.size || hash.digest("hex") !== expected.sha256)) throw new Error("Release manifest integrity check failed.");
  return row(JSON.parse(Buffer.concat(chunks).toString("utf8")));
}

async function resolvePackageDestination(directory: string, protectedRoots: readonly string[]): Promise<string | undefined> {
  if (!isAbsolute(directory)) return;
  const target = await realpath(directory);
  const folded = (path: string) => process.platform === "linux" ? path : path.toLowerCase();
  for (const root of protectedRoots) {
    let current: string;
    try { current = await realpath(root); }
    catch (error) {
      if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error;
      continue;
    }
    const path = relative(folded(current), folded(target));
    if (!path || (path !== ".." && !path.startsWith(`..${sep}`) && !isAbsolute(path))) return;
  }
  return target;
}

export class DesktopUpdateService {
  private state: DesktopUpdateState;
  private readonly source: ReturnType<typeof desktopUpdateSource>;
  private readonly getResponse: NonNullable<Options["fetch"]>;
  private candidate?: DesktopUpdateCandidate;
  private downloadFile?: { directory: string; file: string };
  private prepared?: PreparedDesktopUpdate;
  private handoffLaunched = false;
  private portableDownloadLeased = false;
  private operation?: Promise<DesktopUpdateState>;
  private timer?: ReturnType<typeof setTimeout>;
  private timerStarted = false;
  private lastCheck = 0;
  private preferences?: Promise<void>;
  private preferenceWrites = Promise.resolve();
  private lifetime = new AbortController();

  constructor(private readonly options: Options) {
    this.source = desktopUpdateSource(options.productName);
    this.getResponse = options.fetch ?? fetch;
    const portablePackage = isPortableWorkspaceUpdateMode(options.mode);
    const supported = !options.disabledReason && !!options.mode && (!portablePackage || !!options.portablePackage) && (options.arch === "x64" || options.arch === "arm64") &&
      stableVersion.exec(options.currentVersion)?.[0] === options.currentVersion;
    this.state = { currentVersion: options.currentVersion, automatic: !options.disabledReason, phase: supported ? "idle" : "disabled",
      ...(supported && portablePackage ? { portablePackage: true } : {}),
      ...(supported ? {} : { message: options.disabledReason ?? "Updates are available in supported packaged desktop builds." }) };
  }
  get(): DesktopUpdateState { return { ...this.state }; }
  private update(state: Partial<DesktopUpdateState>): void {
    this.state = { ...this.state, ...state };
    this.options.changed?.(this.get());
  }
  private failure(error: unknown): void {
    // URLs may include signed CDN details; never expose network exceptions verbatim.
    const message = error instanceof Error && !/https?:|\n/.test(error.message) ? error.message.slice(0, 300) : "The update could not be completed.";
    this.update({ phase: "error", message, progress: undefined, portableInPlace: undefined });
  }

  initialize(): Promise<void> {
    if (this.options.disabledReason) return Promise.resolve();
    return this.preferences ??= (async () => {
      try {
        const info = await lstat(this.options.preferencesPath);
        if (!info.isFile() || info.isSymbolicLink() || info.size > 256) return;
        const data = JSON.parse(await readFile(this.options.preferencesPath, "utf8")) as { automatic?: unknown };
        if (typeof data.automatic === "boolean") this.update({ automatic: data.automatic });
      } catch { /* Missing or damaged preferences leave the default in place. */ }
    })();
  }
  async start(): Promise<void> {
    if (this.options.disabledReason) return;
    await this.initialize();
    if (this.lifetime.signal.aborted) return;
    await this.pruneDownloads().catch(() => undefined);
    this.timerStarted = true;
    this.schedule();
  }

  private async pruneDownloads(): Promise<void> {
    const root = this.options.stagingRoot;
    const rootInfo = await lstat(root);
    if (!rootInfo.isDirectory() || rootInfo.isSymbolicLink()) return;
    const limit = Date.now() - 7 * 24 * 60 * 60 * 1000;
    let visited = 0;
    for await (const item of await opendir(root)) {
      if (++visited > 128 || this.lifetime.signal.aborted) break;
      if (!/^download-[A-Za-z0-9]{6}$/.test(item.name) || !item.isDirectory() || item.isSymbolicLink()) continue;
      try {
        const directory = join(root, item.name), marker = join(directory, downloadMarker);
        const owner = await lstat(directory), info = await lstat(marker);
        if (!owner.isDirectory() || owner.isSymbolicLink() || !info.isFile() || info.isSymbolicLink() || info.size > 1024) continue;
        const receipt = row(JSON.parse(await readFile(marker, "utf8")));
        const file = receipt.file;
        const prefix = `${this.source.assetPrefix}-`;
        if (receipt.format !== downloadFormat || receipt.version !== 1 || typeof receipt.createdAt !== "number" ||
            receipt.createdAt > limit || typeof file !== "string" || !file.startsWith(prefix) ||
            publishedAssetSuffix.exec(file.slice(prefix.length))?.[0] !== file.slice(prefix.length)) continue;
        const archive = join(directory, file), archiveInfo = await lstat(archive);
        const current = await lstat(directory);
        if (!archiveInfo.isFile() || archiveInfo.isSymbolicLink() || owner.dev !== current.dev || owner.ino !== current.ino) continue;
        // Only remove these two owned files, never recovery folders or other
        // files that someone might have placed beside an update archive.
        await unlink(archive);
        await unlink(marker);
        await rmdir(directory).catch(() => undefined);
      } catch { /* One orphan cannot prevent a future update check. */ }
    }
  }
  private schedule(): void {
    if (this.timer) clearTimeout(this.timer);
    if (!this.timerStarted || this.lifetime.signal.aborted || !this.state.automatic || this.state.phase === "disabled") return;
    const wait = this.lastCheck ? Math.max(15_000, this.lastCheck + 6 * 60 * 60 * 1000 - Date.now()) : 15_000;
    this.timer = setTimeout(() => { void this.check().finally(() => this.schedule()); }, wait);
    this.timer.unref?.();
  }
  async setAutomatic(enabled: boolean): Promise<DesktopUpdateState> {
    if (typeof enabled !== "boolean") throw new Error("Invalid automatic-check setting.");
    if (this.options.disabledReason) return this.get();
    await this.initialize();
    const path = this.options.preferencesPath;
    const write = this.preferenceWrites.then(async () => {
      const temporary = `${path}.${randomUUID()}.next`;
      try {
        await mkdir(dirname(path), { recursive: true, mode: 0o700 });
        await writeFile(temporary, JSON.stringify({ automatic: enabled }), { flag: "wx", mode: 0o600 });
        await rename(temporary, path);
      } finally { await rm(temporary, { force: true }).catch(() => undefined); }
      this.update({ automatic: enabled });
      this.schedule();
    });
    this.preferenceWrites = write.catch(() => undefined);
    await write;
    return this.get();
  }

  private async request(url: string, kind: "json" | "asset", timeout: number): Promise<Response> {
    const signal = AbortSignal.any([this.lifetime.signal, AbortSignal.timeout(timeout)]);
    for (let redirects = 0; redirects <= 3; redirects++) {
      const response = await this.getResponse(url, { redirect: "manual", credentials: "omit", signal,
        headers: kind === "json" ? { Accept: "application/vnd.github+json" } : { Accept: "application/octet-stream" } });
      if ([301, 302, 303, 307, 308].includes(response.status)) {
        await response.body?.cancel().catch(() => undefined);
        const location = response.headers.get("location");
        const next = location ? new URL(location, url) : undefined;
        if (kind !== "asset" || !next || next.protocol !== "https:" || next.port || next.username || next.password ||
            !cdnHosts.has(next.hostname)) throw new Error("GitHub offered an untrusted update redirect.");
        url = next.href;
        continue;
      }
      if (!response.ok) {
        await response.body?.cancel().catch(() => undefined);
        throw new Error(`The GitHub release service returned HTTP ${response.status}.`);
      }
      return response;
    }
    throw new Error("The release service redirected too many times.");
  }

  private exclusive(work: () => Promise<void>): Promise<DesktopUpdateState> {
    if (this.operation) return this.operation;
    const operation = work().catch(error => this.failure(error)).then(() => this.get());
    this.operation = operation;
    void operation.finally(() => { if (this.operation === operation) this.operation = undefined; });
    return operation;
  }
  private async exactTagCommit(tag: string): Promise<string> {
    const get = async (path: string) => jsonResponse(await this.request(`${this.source.api}${path}`, "json", 15_000), MiB);
    const ref = await get(`/git/ref/tags/${tag}`);
    if (ref.ref !== `refs/tags/${tag}`) throw new Error("GitHub did not return the exact release tag.");
    let object = row(ref.object);
    const seen = new Set<string>();
    for (let depth = 0; depth < 4; depth++) {
      const sha = object.sha;
      if (typeof sha !== "string" || /^[a-f0-9]{40}$/.exec(sha)?.[0] !== sha || seen.has(sha)) break;
      if (object.type === "commit") return sha;
      if (object.type !== "tag") break;
      seen.add(sha);
      const named = await get(`/git/tags/${sha}`);
      if (named.sha !== sha) break;
      object = row(named.object);
    }
    throw new Error("GitHub did not identify a source commit for the stable release tag.");
  }
  check(): Promise<DesktopUpdateState> {
    this.lastCheck = Date.now();
    if (this.state.phase === "disabled" || this.state.phase === "ready" || this.state.phase === "installing" || this.lifetime.signal.aborted) return Promise.resolve(this.get());
    return this.exclusive(async () => {
      await this.initialize();
      this.candidate = undefined;
      await this.clearDownload();
      this.update({ phase: "checking", message: undefined, availableVersion: undefined,
        releaseUrl: undefined, progress: undefined, downloadedBytes: undefined, totalBytes: undefined, portableCopy: undefined, portableInPlace: undefined });
      const latest = await jsonResponse(await this.request(`${this.source.api}/releases/latest`, "json", 15_000), MiB);
      const tag = latest.tag_name;
      if (latest.draft !== false || typeof latest.prerelease !== "boolean" || typeof tag !== "string") throw new Error("GitHub did not return a published stable release.");
      const version = tag.slice(1);
      if (latest.prerelease || !tag.startsWith("v") || stableVersion.exec(version)?.[0] !== version || !newer(version, this.options.currentVersion)) {
        this.update({ phase: "current" }); return;
      }
      if (!Array.isArray(latest.assets) || latest.assets.length > 200) throw new Error("GitHub returned invalid release assets.");
      const descriptor = exactAsset(latest.assets, tag, "RELEASE-MANIFEST.json", MiB, this.source.release);
      const manifest = await jsonResponse(await this.request(descriptor.url, "asset", 15_000), MiB, descriptor);
      if (manifest.schemaVersion !== 1 || manifest.product !== this.source.productName || manifest.version !== version || manifest.tag !== tag ||
          typeof manifest.sourceCommit !== "string" || !/^[a-f0-9]{40}$/.test(manifest.sourceCommit) ||
          !Array.isArray(manifest.artifacts) || manifest.artifacts.length !== manifest.artifactCount || manifest.artifacts.length > 200) {
        throw new Error("The verified release manifest does not match the published tag.");
      }
      if (manifest.sourceCommit !== await this.exactTagCommit(tag)) throw new Error("The release manifest source commit does not match the GitHub tag.");
      const arch = this.options.arch as Arch;
      let mode = this.options.mode!;
      const signing = (manifest.platformStatus as { macOS?: Partial<Record<Arch, { signing?: string }>> } | null)?.macOS?.[arch]?.signing;
      if (mode === "mac") {
        if (signing !== "signed-and-notarized") mode = "mac-manual";
      }
      const asset = exactAsset(latest.assets, tag, desktopUpdateAssetName(mode, arch, version, this.source.productName), 2 * GiB, this.source.release);
      const matches = manifest.artifacts.map(row).filter(item => item.name === asset.name);
      if (matches.length !== 1 || matches[0]!.bytes !== asset.size || matches[0]!.sha256 !== asset.sha256) throw new Error("The download does not match the verified release manifest.");
      this.candidate = { mode, arch, version, productName: this.source.productName, sourceCommit: manifest.sourceCommit, ...asset };
      const canInstallPortable = mode === "linux-portable-workspace" || mode === "mac-portable-workspace" && signing === "signed-and-notarized";
      this.update({ phase: "available", availableVersion: version, totalBytes: asset.size, releaseUrl: `${this.source.release}/tag/${tag}`,
        ...(canInstallPortable ? { portableCopy: true } : {}),
        ...(mode === "mac-manual" ? { message: "Open the verified disk image to install with macOS." }
          : mode === "linux-managed" ? { message: "Your system package installer handles this update." } : {}) });
    });
  }

  download(): Promise<DesktopUpdateState> {
    if (this.operation) return this.operation;
    const candidate = this.candidate;
    if (this.state.phase !== "available" || !candidate || this.lifetime.signal.aborted) return Promise.resolve(this.get());
    return this.exclusive(async () => {
      this.update({ phase: "downloading", message: undefined, downloadedBytes: 0, progress: 0 });
      const root = this.options.stagingRoot;
      await mkdir(root, { recursive: true, mode: 0o700 });
      const stage = await lstat(root);
      if (!stage.isDirectory() || stage.isSymbolicLink()) throw new Error("The update cache must be a local folder, not a link.");
      const space = await statfs(root, { bigint: true });
      if (space.bavail * space.bsize < BigInt(candidate.size + 64 * MiB)) throw new Error("There is not enough free disk space to download this update.");
      const directory = await mkdtemp(join(root, "download-"));
      const file = join(directory, candidate.name);
      this.downloadFile = { directory, file };
      try {
        await writeFile(join(directory, downloadMarker), JSON.stringify({ format: downloadFormat, version: 1,
          file: candidate.name, createdAt: Date.now() }), { flag: "wx", mode: 0o600 });
        const response = await this.request(candidate.url, "asset", 60 * 60 * 1000);
        const hash = createHash("sha256");
        let length = 0, lastProgress = 0;
        const read = async function* (service: DesktopUpdateService) {
          for await (const bytes of responseBytes(response)) {
            length += bytes.length;
            if (length > candidate.size) throw new Error("The update exceeded its verified download size.");
            hash.update(bytes);
            if (Date.now() - lastProgress >= 200) {
              lastProgress = Date.now();
              service.update({ downloadedBytes: length, progress: 100 * length / candidate.size });
            }
            yield bytes;
          }
        };
        await pipeline(read(this), createWriteStream(file, { flags: "wx", mode: 0o600 }), { signal: this.lifetime.signal });
        if (length !== candidate.size || hash.digest("hex") !== candidate.sha256) throw new Error("Downloaded update integrity check failed. Nothing was installed.");
        let portableInPlace: true | undefined;
        const packageOptions = this.options.portablePackage, signal = this.lifetime.signal;
        if (this.state.portableCopy && packageOptions?.inspectRecovery) {
          const identity = await this.verifyFile(candidate, file);
          // No recognized receipt leaves the verified package available to
          // save or use for a new copy. It is not an in-place update offer.
          const recovery = await packageOptions.inspectRecovery({ ...candidate }, file, identity, signal).catch(() => false);
          signal.throwIfAborted();
          const current = await lstat(file, { bigint: true });
          if (!current.isFile() || fileIdentity(current) !== identity) throw new Error("The staged update is no longer the verified package.");
          if (recovery === true) portableInPlace = true;
        }
        this.update({ phase: "ready", progress: 100, downloadedBytes: length, portableInPlace });
      } catch (error) { await this.clearDownload(); throw error; }
    });
  }

  private async verifyFile(candidate: DesktopUpdateCandidate, path: string): Promise<string> {
    const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
    try {
      const before = await file.stat({ bigint: true });
      const link = await lstat(path, { bigint: true });
      if (!before.isFile() || !link.isFile() || link.dev !== before.dev || link.ino !== before.ino || before.size !== BigInt(candidate.size)) throw new Error("The staged update is no longer the verified package.");
      const hash = createHash("sha256");
      for await (const bytes of file.createReadStream({ autoClose: false })) hash.update(bytes);
      const after = await file.stat({ bigint: true });
      const current = await lstat(path, { bigint: true });
      if (!current.isFile() || current.dev !== before.dev || current.ino !== before.ino ||
          before.mtimeNs !== after.mtimeNs || before.ctimeNs !== after.ctimeNs || current.mtimeNs !== after.mtimeNs ||
          current.ctimeNs !== after.ctimeNs || current.size !== before.size ||
          hash.digest("hex") !== candidate.sha256) throw new Error("The staged update is no longer the verified package.");
      // Same identity vocabulary as the extractor; it refuses a substitution
      // between hashing this file and opening it in private staging.
      return fileIdentity(before);
    } finally { await file.close(); }
  }
  async withVerifiedPortableDownload<T>(version: string, use: (candidate: Readonly<DesktopUpdateCandidate>, file: string,
    identity: string, signal: AbortSignal) => Promise<T>): Promise<T> {
    const candidate = this.candidate, download = this.downloadFile, signal = this.lifetime.signal;
    if (this.portableDownloadLeased || this.operation || this.state.phase !== "ready" || !this.state.portableCopy ||
        !candidate || !isPortableWorkspaceUpdateMode(candidate.mode) || version !== candidate.version || !download || signal.aborted) {
      throw new Error("The requested verified update download is not ready for a portable copy.");
    }
    this.portableDownloadLeased = true;
    try {
      let identity: string;
      try { identity = await this.verifyFile(candidate, download.file); }
      catch (error) { this.failure(error); throw error; }
      signal.throwIfAborted();
      return await use({ ...candidate }, download.file, identity, signal);
    } finally { this.portableDownloadLeased = false; }
  }
  savePackage(): Promise<DesktopUpdateState> {
    if (this.operation) return this.operation;
    const candidate = this.candidate, downloaded = this.downloadFile, packageOptions = this.options.portablePackage;
    if (this.state.phase !== "ready" || !candidate || !isPortableWorkspaceUpdateMode(candidate.mode) || !downloaded ||
        !packageOptions || this.portableDownloadLeased || this.lifetime.signal.aborted) return Promise.resolve(this.get());
    return this.exclusive(async () => {
      await this.verifyFile(candidate, downloaded.file);
      const chosen = await packageOptions.chooseDirectory();
      if (!chosen || this.lifetime.signal.aborted) return;
      this.update({ message: "Saving the verified package…" });
      try {
        const directory = await resolvePackageDestination(chosen, packageOptions.protectedRoots);
        if (!directory) {
          this.update({ message: "Choose a folder outside this portable workspace and its saved data." });
          return;
        }
        const parent = await lstat(directory, { bigint: true });
        if (!parent.isDirectory()) throw new Error("The package destination is not a directory.");
        const scratch = await mkdtemp(join(directory, ".omni-update-package-"));
        const temporary = join(scratch, candidate.name);
        try {
          await copyFile(downloaded.file, temporary, constants.COPYFILE_EXCL);
          await this.verifyFile(candidate, temporary);
          const quarantine = process.platform === "darwin" && candidate.mode === "mac-portable-workspace"
            ? (file: FileHandle) => quarantinePackage(file, this.source.productName) : undefined;
          if (quarantine) {
            const file = await open(temporary, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
            try { await quarantine(file); } finally { await file.close(); }
          }
          const assertCurrent = async () => {
            this.lifetime.signal.throwIfAborted();
            const current = await lstat(directory, { bigint: true });
            if (!current.isDirectory() || current.dev !== parent.dev || current.ino !== parent.ino) throw new Error("The package destination changed while saving.");
          };
          await assertCurrent();
          await publishNewFile(temporary, join(directory, candidate.name), { bytes: candidate.size, sha256: candidate.sha256,
            assertCurrent, prepareCopy: quarantine, signal: this.lifetime.signal });
        } finally {
          await unlink(temporary).catch(() => undefined);
          await rmdir(scratch).catch(() => undefined);
        }
        this.update({ message: "Verified package saved. This portable workspace was not changed." });
      } catch (error) {
        const code = (error as NodeJS.ErrnoException).code;
        this.update({ message: code === "EEXIST"
          ? "The package already exists in that folder. Choose another folder; nothing was overwritten."
          : code === "ENOSPC" ? "There is not enough free disk space to save the verified package. Choose a folder with more space."
          : "Could not save the verified package. Choose another writable local folder." });
      }
    });
  }
  install(): Promise<DesktopUpdateState> {
    if (this.operation) return this.operation;
    const candidate = this.candidate, downloaded = this.downloadFile;
    if (this.state.phase !== "ready" || !candidate || isPortableWorkspaceUpdateMode(candidate.mode) && !this.state.portableInPlace ||
        this.portableDownloadLeased || !downloaded ||
        this.lifetime.signal.aborted) return Promise.resolve(this.get());
    return this.exclusive(async () => {
      this.update({ phase: "installing", message: "Preparing the verified update…" });
      const archiveIdentity = await this.verifyFile(candidate, downloaded.file);
      let prepared: PreparedDesktopUpdate;
      try { prepared = await this.options.prepareInstall(candidate, downloaded.file, archiveIdentity); }
      catch (error) {
        if (!isPortableWorkspaceUpdateMode(candidate.mode)) throw error;
        if (await this.verifyFile(candidate, downloaded.file) !== archiveIdentity) throw new Error("The staged update is no longer the verified package.");
        this.lifetime.signal.throwIfAborted();
        this.update({ phase: "ready", portableInPlace: undefined,
          message: "Could not prepare the in-place update. Save the verified package or create a new portable copy." });
        return;
      }
      this.prepared = prepared;
      this.update({ message: `Waiting for ${this.source.productName} to finish saving before installing…` });
      try { this.options.requestQuit(); }
      catch (error) {
        this.prepared = undefined;
        await prepared.discard().catch(() => undefined);
        throw error;
      }
    });
  }

  async performAfterShutdown(): Promise<boolean> {
    const pending = this.prepared;
    if (!pending) {
      if (!this.handoffLaunched && !this.operation && !this.portableDownloadLeased) await this.clearDownload().catch(() => undefined);
      return false;
    }
    this.prepared = undefined;
    try { await pending.launch(); this.handoffLaunched = true; return true; }
    catch (error) { await pending.discard().catch(() => undefined); throw error; }
  }
  async cancelInstall(reason: string): Promise<void> {
    const pending = this.prepared;
    if (!pending) return;
    this.prepared = undefined;
    try { await pending.discard(); }
    finally { this.update({ phase: "ready", message: reason }); }
  }
  private async clearDownload(): Promise<void> {
    const owned = this.downloadFile;
    this.downloadFile = undefined;
    if (owned) await rm(owned.directory, { recursive: true, force: true });
  }
  close(): void {
    if (this.timer) clearTimeout(this.timer);
    this.lifetime.abort();
  }
}
