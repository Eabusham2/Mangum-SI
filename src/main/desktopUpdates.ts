import { createHash, randomUUID } from "node:crypto";
import { constants, createWriteStream } from "node:fs";
import { lstat, mkdir, mkdtemp, open, opendir, readFile, rename, rm, rmdir, statfs, unlink, writeFile } from "node:fs/promises";
import { dirname, join } from "node:path";
import { pipeline } from "node:stream/promises";
import type { DesktopUpdateState } from "../shared/desktopUpdates";

const slug = "Eabusham2/Omni-AGI";
const api = `https://api.github.com/repos/${slug}`;
const release = `https://github.com/${slug}/releases`;
const cdnHosts = new Set(["release-assets.githubusercontent.com", "objects.githubusercontent.com", "github-releases.githubusercontent.com"]);
const stableVersion = /^(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})\.(0|[1-9]\d{0,5})$/;
const sha256 = /^[a-f0-9]{64}$/;
const GiB = 1024 ** 3;
const MiB = 1024 ** 2;
const downloadMarker = ".omni-update-download.json";
const downloadFormat = "omni-desktop-update-download";
const publishedAsset = /^Omni\.AGI\.Studio-\d+\.\d+\.\d+-(?:Windows-(?:x64|arm64)\.zip|macOS-(?:x64|arm64)\.(?:zip|dmg)|Linux-(?:x86_64|amd64|arm64|x64)\.(?:AppImage|deb|tar\.gz))$/;

export type DesktopUpdateMode = "windows-installed" | "windows-portable" | "mac" | "mac-manual" | "linux-appimage" | "linux-managed" | "linux-portable";
type Arch = "x64" | "arm64";
type Row = Record<string, unknown>;
export interface DesktopUpdateCandidate {
  mode: DesktopUpdateMode; arch: Arch; version: string; sourceCommit: string; name: string; size: number; sha256: string; url: string;
}
export interface PreparedDesktopUpdate {
  launch(): Promise<void>;
  discard(): Promise<void>;
}
interface Options {
  currentVersion: string;
  mode?: DesktopUpdateMode;
  arch: string;
  stagingRoot: string;
  preferencesPath: string;
  fetch?: (url: string, init?: RequestInit) => Promise<Response>;
  prepareInstall(candidate: DesktopUpdateCandidate, file: string): Promise<PreparedDesktopUpdate>;
  requestQuit(): void;
  changed?(state: DesktopUpdateState): void;
}

export function desktopUpdateAssetName(mode: DesktopUpdateMode, arch: Arch, version: string): string {
  const prefix = `Omni.AGI.Studio-${version}-`;
  switch (mode) {
    // Both contain the same native shell/runtime. Avoid the NSIS uninstaller
    // path on update: it can recursively remove files outside the runtime set.
    case "windows-installed":
    case "windows-portable": return `${prefix}Windows-${arch}.zip`;
    case "mac": return `${prefix}macOS-${arch}.zip`;
    case "mac-manual": return `${prefix}macOS-${arch}.dmg`;
    case "linux-appimage": return `${prefix}Linux-${arch === "x64" ? "x86_64" : arch}.AppImage`;
    case "linux-managed": return `${prefix}Linux-${arch === "x64" ? "amd64" : arch}.deb`;
    case "linux-portable": return `${prefix}Linux-${arch}.tar.gz`;
  }
}

function row(value: unknown): Row {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("GitHub returned invalid stable release metadata.");
  return value as Row;
}
function newer(version: string, current: string): boolean {
  const previous = current.split(".").map(Number);
  for (const [i, value] of version.split(".").map(Number).entries()) if (value !== previous[i]) return value > previous[i]!;
  return false;
}
function exactAsset(assets: unknown[], tag: string, name: string, max: number) {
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

export class DesktopUpdateService {
  private state: DesktopUpdateState;
  private readonly getResponse: NonNullable<Options["fetch"]>;
  private candidate?: DesktopUpdateCandidate;
  private downloadFile?: { directory: string; file: string };
  private prepared?: PreparedDesktopUpdate;
  private handoffLaunched = false;
  private operation?: Promise<DesktopUpdateState>;
  private timer?: ReturnType<typeof setTimeout>;
  private timerStarted = false;
  private lastCheck = 0;
  private preferences?: Promise<void>;
  private preferenceWrites = Promise.resolve();
  private lifetime = new AbortController();

  constructor(private readonly options: Options) {
    this.getResponse = options.fetch ?? fetch;
    const supported = !!options.mode && (options.arch === "x64" || options.arch === "arm64") &&
      stableVersion.exec(options.currentVersion)?.[0] === options.currentVersion;
    this.state = { currentVersion: options.currentVersion, automatic: true, phase: supported ? "idle" : "disabled",
      ...(supported ? {} : { message: "Updates are available in supported packaged desktop builds." }) };
  }
  get(): DesktopUpdateState { return { ...this.state }; }
  private update(state: Partial<DesktopUpdateState>): void {
    this.state = { ...this.state, ...state };
    this.options.changed?.(this.get());
  }
  private failure(error: unknown): void {
    // URLs may include signed CDN details; never expose network exceptions verbatim.
    const message = error instanceof Error && !/https?:|\n/.test(error.message) ? error.message.slice(0, 300) : "The update could not be completed.";
    this.update({ phase: "error", message, progress: undefined });
  }

  initialize(): Promise<void> {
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
        if (receipt.format !== downloadFormat || receipt.version !== 1 || typeof receipt.createdAt !== "number" ||
            receipt.createdAt > limit || typeof file !== "string" || publishedAsset.exec(file)?.[0] !== file) continue;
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
    const get = async (path: string) => jsonResponse(await this.request(`${api}${path}`, "json", 15_000), MiB);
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
        releaseUrl: undefined, progress: undefined, downloadedBytes: undefined, totalBytes: undefined });
      const latest = await jsonResponse(await this.request(`${api}/releases/latest`, "json", 15_000), MiB);
      const tag = latest.tag_name;
      if (latest.draft !== false || typeof latest.prerelease !== "boolean" || typeof tag !== "string") throw new Error("GitHub did not return a published stable release.");
      const version = tag.slice(1);
      if (latest.prerelease || !tag.startsWith("v") || stableVersion.exec(version)?.[0] !== version || !newer(version, this.options.currentVersion)) {
        this.update({ phase: "current" }); return;
      }
      if (!Array.isArray(latest.assets) || latest.assets.length > 200) throw new Error("GitHub returned invalid release assets.");
      const descriptor = exactAsset(latest.assets, tag, "RELEASE-MANIFEST.json", MiB);
      const manifest = await jsonResponse(await this.request(descriptor.url, "asset", 15_000), MiB, descriptor);
      if (manifest.schemaVersion !== 1 || manifest.product !== "Omni AGI Studio" || manifest.version !== version || manifest.tag !== tag ||
          typeof manifest.sourceCommit !== "string" || !/^[a-f0-9]{40}$/.test(manifest.sourceCommit) ||
          !Array.isArray(manifest.artifacts) || manifest.artifacts.length !== manifest.artifactCount || manifest.artifacts.length > 200) {
        throw new Error("The verified release manifest does not match the published tag.");
      }
      if (manifest.sourceCommit !== await this.exactTagCommit(tag)) throw new Error("The release manifest source commit does not match the GitHub tag.");
      const arch = this.options.arch as Arch;
      let mode = this.options.mode!;
      if (mode === "mac") {
        const status = (manifest.platformStatus as { macOS?: Partial<Record<Arch, { signing?: string }>> } | null)?.macOS?.[arch];
        if (status?.signing !== "signed-and-notarized") mode = "mac-manual";
      }
      const asset = exactAsset(latest.assets, tag, desktopUpdateAssetName(mode, arch, version), 2 * GiB);
      const matches = manifest.artifacts.map(row).filter(item => item.name === asset.name);
      if (matches.length !== 1 || matches[0]!.bytes !== asset.size || matches[0]!.sha256 !== asset.sha256) throw new Error("The download does not match the verified release manifest.");
      this.candidate = { mode, arch, version, sourceCommit: manifest.sourceCommit, ...asset };
      this.update({ phase: "available", availableVersion: version, totalBytes: asset.size, releaseUrl: `${release}/tag/${tag}`,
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
        this.update({ phase: "ready", progress: 100, downloadedBytes: length });
      } catch (error) { await this.clearDownload(); throw error; }
    });
  }

  private async verifyFile(candidate: DesktopUpdateCandidate, path: string): Promise<void> {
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
          hash.digest("hex") !== candidate.sha256) throw new Error("The staged update is no longer the verified package.");
    } finally { await file.close(); }
  }
  install(): Promise<DesktopUpdateState> {
    if (this.operation) return this.operation;
    const candidate = this.candidate, downloaded = this.downloadFile;
    if (this.state.phase !== "ready" || !candidate || !downloaded || this.lifetime.signal.aborted) return Promise.resolve(this.get());
    return this.exclusive(async () => {
      this.update({ phase: "installing", message: "Preparing the verified update…" });
      await this.verifyFile(candidate, downloaded.file);
      const prepared = await this.options.prepareInstall(candidate, downloaded.file);
      this.prepared = prepared;
      this.update({ message: "Waiting for Omni to finish saving before installing…" });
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
      if (!this.handoffLaunched && !this.operation) await this.clearDownload().catch(() => undefined);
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
