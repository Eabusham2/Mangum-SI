import { createHash, randomUUID } from "node:crypto";
import { constants } from "node:fs";
import { access, lstat, mkdir, mkdtemp, open, rename, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { dirname, isAbsolute, join, win32 } from "node:path";
import { ELEVATION_PERMISSION_ID, ELEVATION_RECEIPT_FORMAT, type ElevationCapabilities, type ElevationReceipt } from "../shared/elevation";
import { ELEVATION_OUTPUT_LIMIT, runElevationProcess, type ElevationProcessRunner } from "./elevationProcess";
import { elevationLaunch, ELEVATION_MAC_ERROR, ELEVATION_MAC_SUCCESS, ELEVATION_WINDOWS_MARKER } from "./elevationScripts";

export interface ElevationRequest {
  brainDirectory: string;
  requestId: string;
  command: string;
  cwd: string;
  timeoutMs: number;
}
export interface ElevationServiceDependencies {
  platform?: NodeJS.Platform;
  windowsRoot?: string;
  temporaryRoot?: string;
  available?(path: string): Promise<boolean>;
  run?: ElevationProcessRunner;
}
interface StoredEffect {
  version: 1;
  requestId: string;
  requestSha256: string;
  commandSha256: string;
  platform: string;
  adapter: ElevationCapabilities["adapter"];
  startedAt: string;
  phase: "prepared" | "dispatched" | "terminal";
  stage?: string;
  receipt?: ElevationReceipt;
}
const hash = (value: string): string => createHash("sha256").update(value).digest("hex");
const now = (): string => new Date().toISOString();
// Request custody is shared by executor instances in the same main process.
const inFlight = new Map<string, Promise<ElevationReceipt>>();

export class ElevationOperationError extends Error {
  constructor(message: string, readonly receipt: ElevationReceipt) { super(message); this.name = "ElevationOperationError"; }
}

async function regularFile(path: string, maximum: number): Promise<Buffer> {
  const info = await lstat(path);
  if (!info.isFile() || info.isSymbolicLink() || info.size > maximum) throw new Error("Administrator-action receipt is not a bounded regular file.");
  const file = await open(path, constants.O_RDONLY | (process.platform === "win32" ? 0 : constants.O_NOFOLLOW));
  try {
    const opened = await file.stat();
    if (!opened.isFile() || opened.dev !== info.dev || opened.ino !== info.ino || opened.size !== info.size) throw new Error("Administrator-action receipt changed while opening.");
    const bytes = Buffer.alloc(opened.size);
    let offset = 0;
    while (offset < bytes.byteLength) { const read = await file.read(bytes, offset, bytes.byteLength - offset, offset); if (!read.bytesRead) break; offset += read.bytesRead; }
    if (offset !== bytes.byteLength || (await file.stat()).size !== opened.size) throw new Error("Administrator-action receipt changed while reading.");
    return bytes;
  } finally { await file.close(); }
}
async function markerExists(path: string): Promise<boolean> {
  try { const info = await lstat(path); return info.isFile() && !info.isSymbolicLink() && info.size === 0; }
  catch (error) { if ((error as NodeJS.ErrnoException).code === "ENOENT") return false; throw error; }
}
async function persist(path: string, effect: StoredEffect): Promise<void> {
  const temporary = `${path}.${randomUUID()}.tmp`;
  try {
    const file = await open(temporary, "wx", 0o600);
    try { await file.writeFile(JSON.stringify(effect)); await file.sync(); } finally { await file.close(); }
    await rename(temporary, path);
    if (process.platform !== "win32") { const parent = await open(dirname(path), "r"); try { await parent.sync(); } finally { await parent.close(); } }
  } finally { await rm(temporary, { force: true }).catch(() => undefined); }
}
function failed(receipt: ElevationReceipt): never { throw new ElevationOperationError(receipt.error ?? `Administrator action ${receipt.state}.`, receipt); }
function validateEffect(effect: StoredEffect, request: ElevationRequest, requestSha256: string, platform: string): void {
  if (!effect || effect.version !== 1 || effect.requestId !== request.requestId || effect.requestSha256 !== requestSha256 ||
      effect.commandSha256 !== hash(request.command) || effect.platform !== platform ||
      !["windows-uac", "macos-administrator", "linux-polkit", "unavailable"].includes(effect.adapter) ||
      !["prepared", "dispatched", "terminal"].includes(effect.phase) || !Number.isFinite(Date.parse(effect.startedAt))) {
    throw new Error("This administrator-action request ID has different exact command data or an invalid retained journal. It was not repeated.");
  }
  const receipt = effect.receipt;
  if (!receipt) { if (effect.phase === "terminal") throw new Error("Administrator-action terminal journal lacks its receipt. It was not repeated."); return; }
  if (effect.phase !== "terminal" || receipt.format !== ELEVATION_RECEIPT_FORMAT || receipt.version !== 1 || receipt.requestId !== effect.requestId ||
      receipt.requestSha256 !== effect.requestSha256 || receipt.commandSha256 !== effect.commandSha256 || receipt.platform !== effect.platform ||
      receipt.adapter !== effect.adapter || receipt.startedAt !== effect.startedAt || !Number.isFinite(Date.parse(receipt.finishedAt)) ||
      !["complete", "command-failed", "denied", "cancelled", "unavailable", "uncertain"].includes(receipt.state) ||
      typeof receipt.helperLaunched !== "boolean" || typeof receipt.elevatedActionStarted !== "boolean" || typeof receipt.actionMayHaveOccurred !== "boolean" ||
      receipt.retrySafe !== false || receipt.stopGuaranteed !== false || typeof receipt.truncated !== "boolean" ||
      !["separate-text", "combined-text", "macos-shell-result"].includes(receipt.outputMode) ||
      typeof receipt.stdout !== "string" || receipt.stdout.length > ELEVATION_OUTPUT_LIMIT * 3 || typeof receipt.stderr !== "string" || receipt.stderr.length > ELEVATION_OUTPUT_LIMIT * 3 ||
      receipt.state === "complete" && (receipt.exitCode !== 0 || !receipt.helperLaunched || !receipt.elevatedActionStarted || !receipt.actionMayHaveOccurred)) {
    throw new Error("Administrator-action retained receipt failed identity/outcome validation. It was not repeated.");
  }
}
function replay(effect: StoredEffect): ElevationReceipt {
  const receipt: ElevationReceipt = effect.receipt ?? {
    format: ELEVATION_RECEIPT_FORMAT, version: 1, requestId: effect.requestId, requestSha256: effect.requestSha256,
    commandSha256: effect.commandSha256, platform: effect.platform, adapter: effect.adapter, state: "uncertain",
    startedAt: effect.startedAt, finishedAt: now(), helperLaunched: effect.phase === "dispatched", elevatedActionStarted: false,
    actionMayHaveOccurred: effect.phase === "dispatched", retrySafe: false, stopGuaranteed: false,
    outputMode: effect.adapter === "windows-uac" ? "combined-text" : effect.adapter === "macos-administrator" ? "macos-shell-result" : "separate-text",
    stdout: "", stderr: "", truncated: false,
    error: "An earlier administrator action lost its terminal acknowledgement. It was not repeated; inspect the actual host state before deciding what to do next."
  };
  const repeated = { ...receipt, repeated: true };
  return repeated.state === "complete" ? repeated : failed(repeated);
}

/** OS consent only; this service never stores passwords or changes UAC/polkit/sudo policy. */
export class SystemElevationService {
  private readonly platform: NodeJS.Platform;
  private readonly run: ElevationProcessRunner;
  constructor(private readonly dependencies: ElevationServiceDependencies = {}) {
    this.platform = dependencies.platform ?? process.platform;
    this.run = dependencies.run ?? runElevationProcess;
  }
  private executable(): string | undefined {
    if (this.platform === "darwin") return "/usr/bin/osascript";
    if (this.platform === "linux") return "/usr/bin/pkexec";
    if (this.platform === "win32") {
      const root = this.dependencies.windowsRoot ?? process.env.SystemRoot ?? "C:\\Windows";
      if (!win32.isAbsolute(root) || root.includes("\0")) return undefined;
      return win32.join(root, "System32", "WindowsPowerShell", "v1.0", "powershell.exe");
    }
    return undefined;
  }
  async capabilities(): Promise<ElevationCapabilities> {
    const executable = this.executable();
    const available = Boolean(executable) && await (this.dependencies.available ?? (async path => {
      try { await access(path, constants.X_OK); const file = await lstat(path); return file.isFile() && !file.isSymbolicLink(); } catch { return false; }
    }))(executable!);
    const adapter = this.platform === "win32" ? "windows-uac" : this.platform === "darwin" ? "macos-administrator" : this.platform === "linux" ? "linux-polkit" : "unavailable";
    return { platform: this.platform, adapter, available, authorization: available ? "os-consent-required" : "unavailable", permissionToolId: ELEVATION_PERMISSION_ID,
      detail: !available ? "The native administrator-consent launcher is unavailable. Nothing was installed or elevated."
        : this.platform === "win32" ? "Uses Windows Run as administrator (UAC). OS consent/policy still applies. Output is bounded combined PowerShell text. Stop cannot guarantee terminating an elevated process."
          : this.platform === "darwin" ? "Uses macOS administrator authorization. OS consent/policy still applies; the OS may reuse its own short-lived authorization. Shell-result output is returned; failed commands may not preserve stdout. Stop cannot guarantee terminating an elevated process."
            : "Uses polkit pkexec with an existing graphical authentication agent. No terminal/password fallback, installation, policy change or credential cache is added. Stop cannot guarantee terminating an elevated process." };
  }

  async execute(request: ElevationRequest, signal: AbortSignal, requireCurrentPermission: () => Promise<void>): Promise<ElevationReceipt> {
    if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(request.requestId) || !isAbsolute(request.brainDirectory) ||
        typeof request.command !== "string" || !request.command.trim() || request.command.includes("\0") || Buffer.byteLength(request.command) > 64 * 1024 ||
        typeof request.cwd !== "string" || request.cwd.includes("\0") || !(this.platform === "win32" ? win32.isAbsolute(request.cwd) : isAbsolute(request.cwd)) ||
        !Number.isSafeInteger(request.timeoutMs) || request.timeoutMs < 1_000 || request.timeoutMs > 600_000) throw new Error("Invalid administrator-action command, directory, request ID or timeout.");
    const directory = join(request.brainDirectory, ".elevation-effects");
    const key = join(directory, `${hash(request.requestId)}.json`);
    const requestSha256 = hash(JSON.stringify({ command: request.command, cwd: request.cwd, timeoutMs: request.timeoutMs, platform: this.platform }));
    const active = inFlight.get(key);
    if (active) { await active.catch(() => undefined); return this.execute(request, signal, requireCurrentPermission); }
    const operation = this.perform(request, requestSha256, directory, key, signal, requireCurrentPermission);
    inFlight.set(key, operation);
    try { return await operation; } finally { if (inFlight.get(key) === operation) inFlight.delete(key); }
  }

  private async perform(request: ElevationRequest, requestSha256: string, directory: string, path: string, signal: AbortSignal,
    requireCurrentPermission: () => Promise<void>): Promise<ElevationReceipt> {
    await mkdir(directory, { recursive: true, mode: 0o700 });
    const info = await lstat(directory);
    if (!info.isDirectory() || info.isSymbolicLink()) throw new Error("Administrator-action journal is not a private regular directory.");
    try {
      const effect = JSON.parse((await regularFile(path, 16 * 1024 * 1024)).toString("utf8")) as StoredEffect;
      validateEffect(effect, request, requestSha256, this.platform);
      return replay(effect);
    } catch (error) { if ((error as NodeJS.ErrnoException).code !== "ENOENT") throw error; }
    await requireCurrentPermission(); signal.throwIfAborted();
    const capabilities = await this.capabilities();
    await requireCurrentPermission(); signal.throwIfAborted();
    const effect: StoredEffect = { version: 1, requestId: request.requestId, requestSha256, commandSha256: hash(request.command),
      platform: this.platform, adapter: capabilities.adapter, startedAt: now(), phase: "prepared" };
    const receipt: ElevationReceipt = { format: ELEVATION_RECEIPT_FORMAT, version: 1, requestId: request.requestId, requestSha256,
      commandSha256: effect.commandSha256, platform: this.platform, adapter: capabilities.adapter, state: "unavailable", startedAt: effect.startedAt,
      finishedAt: now(), helperLaunched: false, elevatedActionStarted: false, actionMayHaveOccurred: false,
      retrySafe: false, stopGuaranteed: false, outputMode: this.platform === "win32" ? "combined-text" : this.platform === "darwin" ? "macos-shell-result" : "separate-text",
      stdout: "", stderr: "", truncated: false };
    if (!capabilities.available) {
      receipt.error = capabilities.detail; effect.phase = "terminal"; effect.receipt = receipt; await persist(path, effect); return failed(receipt);
    }
    const stage = await mkdtemp(join(this.dependencies.temporaryRoot ?? tmpdir(), "omni-administrator-"));
    effect.stage = stage;
    const startedPath = join(stage, "started"), outputPath = join(stage, "combined-output"), completionPath = join(stage, "completion.json");
    let removeStage = true;
    try {
      const launch = elevationLaunch({ executable: this.executable()!, adapter: capabilities.adapter, command: request.command,
        cwd: request.cwd, timeoutMs: request.timeoutMs, startedPath, outputPath, completionPath });
      if (this.platform === "win32" && launch.arguments.join(" ").length > 30_000) throw new Error("This exact command exceeds Windows' native elevation argument limit. Nothing was launched; use an explicitly reviewed shorter command.");
      await persist(path, effect); await requireCurrentPermission(); signal.throwIfAborted();
      effect.phase = "dispatched"; await persist(path, effect);
      // Last current-policy fence immediately precedes the ordinary-user consent launcher.
      await requireCurrentPermission(); signal.throwIfAborted();
      const process = await this.run(launch, signal, () => { receipt.helperLaunched = true; });
      receipt.helperLaunched ||= process.launched;
      receipt.elevatedActionStarted = await markerExists(startedPath);
      receipt.actionMayHaveOccurred = receipt.elevatedActionStarted;
      receipt.stdout = process.stdout; receipt.stderr = process.stderr; receipt.truncated = process.truncated;
      if (process.interrupted) {
        receipt.state = process.launched ? "uncertain" : "cancelled";
        receipt.actionMayHaveOccurred ||= process.launched;
        receipt.error = process.launched
          ? `The administrator-consent launcher was ${process.interrupted}; the elevated action may still be running or may have completed. Stop did not undo it. Inspect host state; it was not repeated.`
          : "Administrator action was cancelled before the consent launcher started.";
        removeStage = !process.launched;
      } else if (!process.launched || process.error) {
        receipt.state = process.launched ? "uncertain" : "unavailable";
        receipt.actionMayHaveOccurred ||= process.launched;
        receipt.error = process.error ?? "The OS administrator-consent launcher did not start.";
        removeStage = !process.launched;
      } else if (this.platform === "linux") {
        receipt.exitCode = process.exitCode ?? undefined;
        if (!receipt.elevatedActionStarted && process.exitCode === 126) { receipt.state = "cancelled"; receipt.error = "The polkit administrator-consent dialog was dismissed. The command did not start."; }
        else if (!receipt.elevatedActionStarted && process.exitCode === 127) { receipt.state = "denied"; receipt.error = "polkit did not grant authorization, or no graphical authentication agent was available. The command did not start."; }
        else if (receipt.elevatedActionStarted && process.exitCode !== null) { receipt.state = process.exitCode === 0 ? "complete" : "command-failed"; if (process.exitCode !== 0) receipt.error = `The administrator command exited with code ${process.exitCode}.`; }
        else { receipt.state = "uncertain"; receipt.actionMayHaveOccurred = true; receipt.error = "The polkit launcher ended without a verifiable command result."; removeStage = false; }
      } else if (this.platform === "darwin") {
        if (process.stdout.startsWith(ELEVATION_MAC_SUCCESS) && receipt.elevatedActionStarted) {
          receipt.state = "complete"; receipt.exitCode = 0; receipt.stdout = process.stdout.slice(ELEVATION_MAC_SUCCESS.length);
        } else if (process.stdout.startsWith(ELEVATION_MAC_ERROR)) {
          const boundary = process.stdout.indexOf("\n"), code = Number(process.stdout.slice(ELEVATION_MAC_ERROR.length, boundary));
          receipt.stdout = ""; receipt.stderr = boundary >= 0 ? process.stdout.slice(boundary + 1) : process.stderr;
          if (Number.isSafeInteger(code)) receipt.osErrorCode = code;
          if (!receipt.elevatedActionStarted && code === -128) { receipt.state = "cancelled"; receipt.error = "The macOS administrator-consent dialog was cancelled. The command did not start."; }
          else if (!receipt.elevatedActionStarted && code < 0) { receipt.state = "denied"; receipt.error = `macOS did not grant administrator access (${code}). ${receipt.stderr}`; }
          else if (receipt.elevatedActionStarted && Number.isSafeInteger(code) && code > 0 && code <= 255) { receipt.state = "command-failed"; receipt.exitCode = code; receipt.error = `The administrator command exited with code ${code}.`; }
          else { receipt.state = "uncertain"; receipt.actionMayHaveOccurred = true; receipt.error = "macOS returned no verifiable administrator-command completion."; removeStage = false; }
        } else { receipt.state = "uncertain"; receipt.actionMayHaveOccurred = true; receipt.error = "The macOS consent launcher ended without a verifiable command result."; removeStage = false; }
      } else {
        let native: { state?: string; nativeErrorCode?: number; message?: string; exitCode?: number } = {};
        if (process.stdout.startsWith(ELEVATION_WINDOWS_MARKER)) try { native = JSON.parse(process.stdout.slice(ELEVATION_WINDOWS_MARKER.length)); } catch { /* Preserve unknown instead of guessing. */ }
        receipt.stdout = "";
        if (!receipt.elevatedActionStarted && native.state === "launch-error") {
          receipt.state = native.nativeErrorCode === 1223 ? "cancelled" : "denied";
          if (Number.isSafeInteger(native.nativeErrorCode)) receipt.osErrorCode = native.nativeErrorCode;
          receipt.error = native.nativeErrorCode === 1223 ? "Windows UAC was cancelled. The command did not start." : `Windows did not grant or launch administrator access. ${native.message ?? ""}`;
        } else if (receipt.elevatedActionStarted && native.state === "returned") {
          try {
            const completion = JSON.parse((await regularFile(completionPath, 4096)).toString("utf8")) as { version?: number; exitCode?: number; truncated?: boolean };
            if (completion.version !== 1 || !Number.isInteger(completion.exitCode) || completion.exitCode !== native.exitCode || typeof completion.truncated !== "boolean") throw new Error("The elevated command completion is incomplete or inconsistent.");
            receipt.stdout = (await regularFile(outputPath, ELEVATION_OUTPUT_LIMIT)).toString("utf8");
            receipt.truncated ||= completion.truncated; receipt.exitCode = completion.exitCode;
            receipt.state = completion.exitCode === 0 ? "complete" : "command-failed";
            if (completion.exitCode !== 0) receipt.error = `The administrator command exited with code ${completion.exitCode}.`;
          } catch { receipt.state = "uncertain"; receipt.error = "The elevated process returned, but its completion/output receipt was unavailable or inconsistent. The command was not repeated."; removeStage = false; }
        } else { receipt.state = "uncertain"; receipt.actionMayHaveOccurred = true; receipt.error = "Windows returned no verifiable administrator-command completion."; removeStage = false; }
      }
    } catch (error) {
      receipt.state = receipt.helperLaunched ? "uncertain" : signal.aborted ? "cancelled" : "unavailable";
      receipt.actionMayHaveOccurred = receipt.helperLaunched;
      receipt.error = receipt.helperLaunched ? `Administrator action lost its acknowledgement: ${error instanceof Error ? error.message : String(error)}. It may have run and was not repeated.`
        : error instanceof Error ? error.message : String(error);
      removeStage = !receipt.helperLaunched;
    } finally {
      if (removeStage) await rm(stage, { recursive: true, force: true }).catch(() => undefined);
    }
    receipt.finishedAt = now(); effect.phase = "terminal"; effect.receipt = receipt;
    try { await persist(path, effect); }
    catch (error) { return failed({ ...receipt, state: "uncertain", actionMayHaveOccurred: receipt.actionMayHaveOccurred || receipt.helperLaunched,
      error: `The administrator action could not save its terminal receipt. Do not repeat it: ${error instanceof Error ? error.message : String(error)}` }); }
    return receipt.state === "complete" ? receipt : failed(receipt);
  }
}
