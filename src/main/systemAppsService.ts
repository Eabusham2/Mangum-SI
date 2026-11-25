import { spawn } from "node:child_process";
import { createHash } from "node:crypto";
import { basename, join } from "node:path";
import type { RunningApplication, SystemAppsSnapshot } from "../shared/systemApps";

export interface SystemAppsOptions {
  checkResources(brainId: string, bytes: number, purpose: string, childPids?: readonly number[]): Promise<void>;
  platform?: NodeJS.Platform;
  now?: () => Date;
  /** Inert fixtures only; callers cannot supply commands. */
  read?(platform: NodeJS.Platform, signal: AbortSignal): Promise<string>;
}

function application(pid: unknown, name: unknown, executable: unknown, started: unknown): RunningApplication | undefined {
  if (!Number.isSafeInteger(pid) || Number(pid) < 1 || typeof name !== "string" || !name.trim()) return undefined;
  const path = typeof executable === "string" ? executable : "";
  const start = typeof started === "string" && started.trim() ? started.trim() : undefined;
  const label = [...path.matchAll(/(?:^|\/)([^/]+)\.app\/Contents\/MacOS\//g)].at(-1)?.[1] ?? name;
  return { id: createHash("sha256").update(JSON.stringify([pid, path, start ?? null])).digest("hex"),
    pid: Number(pid), name: label, path, ...(start ? { startedAt: start } : {}) };
}

/** Parse only executable metadata. Command-line arguments are never requested. */
export function parseSystemApps(platform: NodeJS.Platform, text: string): RunningApplication[] {
  const values: RunningApplication[] = [];
  if (platform === "win32") {
    const parsed: unknown = text.trim() ? JSON.parse(text) : [];
    for (const row of Array.isArray(parsed) ? parsed : [parsed]) {
      if (!row || typeof row !== "object") throw new Error("Invalid Windows process metadata.");
      const value = application(row.pid, row.name, row.path, row.startedAt);
      if (value) values.push(value);
    }
  } else {
    for (const line of text.split(/\r?\n/)) {
      const row = /^\s*(\d+)\s+(.{24})\s+(.+)$/.exec(line);
      if (!row) { if (line.trim()) throw new Error("Invalid OS process metadata."); continue; }
      const executable = row[3]!.trim(), rawStart = row[2]!.trim();
      const instant = Date.parse(rawStart);
      const value = application(Number(row[1]), basename(executable), executable,
        Number.isFinite(instant) ? new Date(instant).toISOString() : rawStart);
      if (value) values.push(value);
    }
  }
  return values;
}

export class SystemAppsService {
  constructor(private readonly options: SystemAppsOptions) {}
  async list(brainId: string, signal: AbortSignal, requireCurrentPermission: () => Promise<void>): Promise<SystemAppsSnapshot> {
    signal.throwIfAborted(); await requireCurrentPermission();
    await this.options.checkResources(brainId, 65536, "read running application metadata");
    signal.throwIfAborted(); await requireCurrentPermission(); signal.throwIfAborted();
    const platform = this.options.platform ?? process.platform;
    const text = this.options.read ? await this.options.read(platform, signal)
      : await this.read(brainId, platform, signal, requireCurrentPermission);
    signal.throwIfAborted(); await requireCurrentPermission();
    await this.options.checkResources(brainId, Buffer.byteLength(text) * 10 + 65536, "parse running application metadata");
    signal.throwIfAborted(); await requireCurrentPermission(); signal.throwIfAborted();
    const applications = parseSystemApps(platform, text);
    signal.throwIfAborted(); await requireCurrentPermission();
    return { observedAt: (this.options.now?.() ?? new Date()).toISOString(), scope: "running-processes",
      applications, processResidentRequired: true };
  }
  private read(brainId: string, platform: NodeJS.Platform, signal: AbortSignal, current: () => Promise<void>): Promise<string> {
    const command = platform === "win32"
      ? join(process.env.SystemRoot ?? "C:\\Windows", "System32", "WindowsPowerShell", "v1.0", "powershell.exe") : "/bin/ps";
    const args = platform === "win32" ? ["-NoProfile", "-NonInteractive", "-Command",
      "[Console]::OutputEncoding = New-Object System.Text.UTF8Encoding($false); Get-CimInstance Win32_Process | Select-Object @{Name='pid';Expression={$_.ProcessId}},@{Name='name';Expression={$_.Name}},@{Name='path';Expression={$_.ExecutablePath}},@{Name='startedAt';Expression={if($_.CreationDate){$_.CreationDate.ToUniversalTime().ToString('o')}}} | ConvertTo-Json -Compress"]
      : ["-axo", platform === "linux" ? "pid=,lstart=,exe=" : "pid=,lstart=,comm="];
    return new Promise<string>((resolve, reject) => {
      const child = spawn(command, args, { shell: false, windowsHide: true, stdio: ["ignore", "pipe", "pipe"],
        env: { ...process.env, LC_ALL: platform === "darwin" ? "en_US.UTF-8" : "C.UTF-8" } });
      const chunks: Buffer[] = [], errors: Buffer[] = [];
      let tail = Promise.resolve(), bytes = 0, failure: unknown, closed = false;
      const stop = (error: unknown) => { failure ??= error; if (!closed) child.kill(); };
      const abort = () => stop(signal.reason ?? new Error("Application metadata read cancelled."));
      const timer = setTimeout(() => stop(new Error("OS application metadata timed out.")), 30000);
      signal.addEventListener("abort", abort, { once: true }); if (signal.aborted) abort();
      const capture = (data: Buffer, target: Buffer[]) => {
        child.stdout.pause(); child.stderr.pause();
        tail = tail.then(async () => {
          signal.throwIfAborted(); await current();
          bytes += data.byteLength;
          await this.options.checkResources(brainId, bytes * 6 + 65536, "buffer OS application metadata",
            !closed && child.exitCode === null && child.signalCode === null && child.pid ? [child.pid] : []);
          signal.throwIfAborted(); await current(); signal.throwIfAborted(); target.push(data);
        }).catch(error => stop(error)).finally(() => { child.stdout.resume(); child.stderr.resume(); });
      };
      child.stdout.on("data", (data: Buffer) => capture(data, chunks));
      child.stderr.on("data", (data: Buffer) => capture(data, errors));
      child.on("error", error => stop(error));
      child.on("close", code => {
        closed = true; clearTimeout(timer); signal.removeEventListener("abort", abort);
        void tail.then(async () => {
          if (failure) throw failure;
          signal.throwIfAborted(); await current();
          if (code !== 0) throw new Error(`OS application metadata failed (${code ?? "signal"}).`);
          resolve(Buffer.concat(chunks).toString("utf8"));
        }).catch(reject);
      });
    });
  }
}
