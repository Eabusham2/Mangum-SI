import { spawn, type ChildProcessWithoutNullStreams } from "node:child_process";
import { existsSync } from "node:fs";
import { join } from "node:path";
import type { AutomationResidencyByPid } from "./automationResources";
import { validManagedProcessBirth } from "./managedProcessIdentity";
export { validManagedProcessBirth } from "./managedProcessIdentity";

export interface ManagedMemoryProcessRow { pid: number; parentPid: number; rssBytes: number; birthToken: string }
export interface ManagedMemoryInventory { rootPid: number; rows: readonly ManagedMemoryProcessRow[] }
export interface ManagedMemoryResidency extends AutomationResidencyByPid { inventory: ManagedMemoryInventory }
export interface VerifiedOwnerProcessInventory {
  sampledAtMs: number; collectionSequence: number; rootPid: number; rootBirthToken: string;
  owners: Array<{ brainId: string; processes: Array<{ pid: number; birthToken: string }> }>;
}
export interface ManagedMemoryInventoryLaunch { command: string; arguments: readonly string[] }

const pid = (value: unknown): value is number => Number.isSafeInteger(value) && Number(value) > 0 && Number(value) <= 0x7fffffff;
/** Numeric identity/RSS only. No executable names, paths or target memory. */
export function parseManagedMemoryInventory(value: unknown, rootPid: number, requested: readonly number[]): ManagedMemoryResidency {
  if (!pid(rootPid) || !requested.length || requested.some(value => !pid(value)) || new Set(requested).size !== requested.length)
    throw new Error("Managed memory inventory needs exact owned process identities.");
  const document = value as Record<string, unknown> | null;
  if (!document || document.format !== "omni-managed-memory-inventory" || document.version !== 1 || document.rootPid !== rootPid ||
      !Array.isArray(document.rows) || !document.rows.length || document.rows.length > 32768)
    throw new Error("Managed memory inventory has no current bounded main-family frame.");
  const rows = new Map<number, ManagedMemoryProcessRow>();
  for (const raw of document.rows) {
    const row = raw as ManagedMemoryProcessRow | null;
    if (!row || !pid(row.pid) || !Number.isSafeInteger(row.parentPid) || row.parentPid < 0 || row.parentPid > 0x7fffffff ||
        !Number.isSafeInteger(row.rssBytes) || row.rssBytes < 0 || !validManagedProcessBirth(row.birthToken) || rows.has(row.pid))
      throw new Error("Managed process residency/birth inventory is invalid or repeated.");
    rows.set(row.pid, { pid: row.pid, parentPid: row.parentPid, rssBytes: row.rssBytes, birthToken: row.birthToken });
  }
  if (!rows.has(rootPid) || requested.some(id => !rows.has(id))) throw new Error("A requested live owner is absent from the main-family inventory.");
  for (const id of rows.keys()) {
    let current = id; const seen = new Set<number>();
    while (current !== rootPid) {
      if (seen.has(current)) throw new Error("Managed process ancestry has a cycle.");
      seen.add(current); const row = rows.get(current);
      if (!row || !rows.has(row.parentPid)) throw new Error("Managed process is not in the exact main family.");
      current = row.parentPid;
    }
  }
  const ordered = [...rows.values()].sort((a, b) => a.pid - b.pid);
  return { byPid: Object.fromEntries(ordered.map(row => [String(row.pid), row.rssBytes])),
    requestedProcessCount: requested.length, sampledProcessCount: rows.size, inventory: { rootPid, rows: ordered } };
}

export function managedMemoryInventoryLaunch(options: {
  appPath: string; resourcesPath?: string; packagedRequired?: boolean; pythonCommand?: string;
}): ManagedMemoryInventoryLaunch {
  const binary = options.resourcesPath ? join(options.resourcesPath, "engine-runtime", process.platform === "win32" ? "omni-engine.exe" : "omni-engine") : undefined;
  if (binary && existsSync(binary)) return { command: binary, arguments: ["--managed-memory-inventory"] };
  if (options.packagedRequired) throw new Error("The packaged numeric process inventory adapter is unavailable.");
  const helper = [options.resourcesPath ? join(options.resourcesPath, "engine", "managed_memory_inventory.py") : undefined,
    join(options.appPath, "engine", "managed_memory_inventory.py")].find((path): path is string => Boolean(path && existsSync(path)));
  if (!helper) throw new Error("The numeric process inventory helper is unavailable.");
  const embedded = options.resourcesPath ? join(options.resourcesPath, "python", process.platform === "win32" ? "python.exe" : "bin/python3") : undefined;
  return { command: options.pythonCommand?.trim() || process.env.OMNI_PYTHON?.trim() || process.env.OMNI_AGI_PYTHON?.trim() ||
    (embedded && existsSync(embedded) ? embedded : process.platform === "win32" ? "python" : "python3"), arguments: ["-u", helper] };
}

/** One bounded stdlib-only observation; never launches the neural runtime. */
export function readManagedMemoryInventory(launch: ManagedMemoryInventoryLaunch, requested: readonly number[], rootPid = process.pid,
  dependencies: { spawn?: typeof spawn } = {}): Promise<ManagedMemoryResidency> {
  if (rootPid !== process.pid || !requested.length || requested.length > 32768 || requested.some(value => !pid(value)) || new Set(requested).size !== requested.length)
    return Promise.reject(new Error("The process inventory must use this trusted main and its exact owned PIDs."));
  return new Promise((resolve, reject) => {
    let child: ChildProcessWithoutNullStreams;
    try { child = (dependencies.spawn ?? spawn)(launch.command, [...launch.arguments], { stdio: ["pipe", "pipe", "pipe"], windowsHide: true }); }
    catch (error) { reject(error); return; }
    const chunks: Buffer[] = []; let length = 0, settled = false;
    const finish = (error?: unknown, result?: ManagedMemoryResidency): void => {
      if (settled) return; settled = true; clearTimeout(timer);
      if (!child.killed && child.exitCode === null) child.kill();
      error ? reject(error) : resolve(result!);
    };
    const timer = setTimeout(() => finish(new Error("Managed process identity observation timed out.")), 4000);
    child.on("error", error => finish(error)); child.stdin.on("error", error => finish(error));
    child.stderr.on("data", () => undefined); // Never expose paths or arbitrary helper diagnostics.
    child.stdout.on("data", (chunk: Buffer) => {
      length += chunk.length;
      if (length > 4 * 1024 * 1024) { finish(new Error("Managed process metadata exceeds its bounded envelope.")); return; }
      chunks.push(chunk);
    });
    child.once("close", code => {
      if (settled) return;
      if (code !== 0) { finish(new Error("Managed process identity/residency observation failed.")); return; }
      try { finish(undefined, parseManagedMemoryInventory(JSON.parse(Buffer.concat(chunks).toString("utf8")), rootPid, requested)); }
      catch (error) { finish(error); }
    });
    child.stdin.end(`${JSON.stringify({ format: "omni-managed-memory-inventory-request", version: 1, rootPid, pids: requested })}\n`);
  });
}
