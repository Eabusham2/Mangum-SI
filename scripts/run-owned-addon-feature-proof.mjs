/** Local, bounded actual JS sandbox proof. Never imports the application/engine. */
import { spawn, execFile } from "node:child_process";
import { promisify } from "node:util";
import { createHash } from "node:crypto";
import { mkdtemp, mkdir, readFile, statfs, writeFile } from "node:fs/promises";
import { join, resolve } from "node:path";
import { build } from "esbuild";

const run = promisify(execFile), directory = await mkdtemp(resolve(".runtime/owned-addon-feature-"));
const main = join(directory, "main.cjs"), preload = join(directory, "preload.cjs"), report = join(directory, "app-report.json");
const limits = { wallMs: 30000, familyRssBytes: 768 * 1024 ** 2, freeDiskBytes: 20 * 1024 ** 3 };
const disk = await statfs(directory);
if (disk.bavail * disk.bsize < limits.freeDiskBytes) throw new Error("Owned add-on check not started: disk reserve unavailable.");
await mkdir(join(directory, "electron-profile"));
const sources = ["tests/e2e/plugin-runtime-host-main.ts", "src/main/pluginRuntimeService.ts", "src/main/pluginRuntimeValidation.ts", "src/main/pluginRuntimeProcess.ts", "src/main/pluginRuntimeBootstrap.ts", "src/main/pluginRuntimeResources.ts", "src/main/pluginRuntimeStore.ts", "src/preload/pluginRuntime.ts", "src/shared/pluginRuntime.ts"];
const hashes = async () => Object.fromEntries(await Promise.all(sources.map(async path => [path, createHash("sha256").update(await readFile(path)).digest("hex")])));
const before = await hashes();
await build({ entryPoints: [sources[0]], outfile: main, bundle: true, platform: "node", format: "cjs", external: ["electron"] });
await build({ entryPoints: ["src/preload/pluginRuntime.ts"], outfile: preload, bundle: true, platform: "node", format: "cjs", external: ["electron"] });
const env = { ...process.env, OMNI_PLUGIN_HOST_REPORT: report, OMNI_PLUGIN_HOST_PRELOAD: preload };
delete env.ELECTRON_RUN_AS_NODE;
const child = spawn(resolve("node_modules/.bin/electron"), [main, `--user-data-dir=${join(directory, "electron-profile")}`], { env, shell: false, detached: true, stdio: ["ignore", "pipe", "pipe"] });
let stdout = "", stderr = "", reason, checking = false, finished = false, peak = 0;
const samples = [], started = performance.now();
child.stdout.on("data", bytes => { stdout += bytes; process.stdout.write(bytes); });
child.stderr.on("data", bytes => { stderr += bytes; });
process.stdout.write(`Owned add-on evidence: ${directory}\n`);
async function family() {
  const { stdout: text } = await run("/bin/ps", ["-axo", "pid=,ppid=,rss="], { timeout: 1000, maxBuffer: 1024 * 1024 });
  const rows = text.trim().split("\n").map(line => line.trim().split(/\s+/).map(Number)), ids = new Set([child.pid]);
  let changed = true;
  while (changed) { changed = false; for (const [pid, parent] of rows) if (ids.has(parent) && !ids.has(pid)) { ids.add(pid); changed = true; } }
  const owned = rows.filter(([pid]) => ids.has(pid));
  return { owned, bytes: owned.reduce((total, row) => total + row[2] * 1024, 0) };
}
async function terminate(label) {
  reason ??= label;
  // Kill only this newly spawned isolated process group, never an existing app.
  try { process.kill(-child.pid, "SIGKILL"); } catch { try { child.kill("SIGKILL"); } catch {} }
}
const watchdog = setTimeout(() => void terminate("30-second-wall-watchdog"), limits.wallMs);
const monitor = setInterval(async () => {
  if (checking || finished) return; checking = true;
  try {
    const current = await family(), disk = await statfs(directory), free = disk.bavail * disk.bsize;
    peak = Math.max(peak, current.bytes); samples.push({ elapsedMs: performance.now() - started, familyRssBytes: current.bytes, freeDiskBytes: free });
    if (current.bytes > limits.familyRssBytes || free < limits.freeDiskBytes) await terminate("resource-envelope");
  } catch (error) { if (!finished) await terminate(`resource-monitor-unverified:${error.message}`); }
  finally { checking = false; }
}, 200);
const terminal = await new Promise(resolveExit => { child.once("exit", (code, signal) => resolveExit({ code, signal })); child.once("error", error => resolveExit({ error: error.message })); });
finished = true; clearTimeout(watchdog); clearInterval(monitor);
while (checking) await new Promise(resolveWait => setTimeout(resolveWait, 5));
let appReport; try { appReport = JSON.parse(await readFile(report, "utf8")); } catch {}
const after = await hashes(), unchanged = JSON.stringify(before) === JSON.stringify(after);
const complete = terminal.code === 0 && appReport?.passed === true && !reason && unchanged;
const receipt = { complete, directory, terminal, reason: reason ?? null, limits, peakSampledFamilyRssBytes: peak, elapsedMs: performance.now() - started,
  actualSandboxedJavaScript: true, neuralExecution: false, realHostActions: false, syntheticCatalog: true, interactiveIframeExecution: false,
  before, after, unchanged, samples, appReport: appReport ?? null };
await writeFile(join(directory, "watchdog-report.json"), JSON.stringify(receipt, null, 2), { flag: "wx" });
await writeFile(join(directory, "stdout.log"), stdout, { flag: "wx" }); await writeFile(join(directory, "stderr.log"), stderr, { flag: "wx" });
process.stdout.write(`Owned add-on check ${complete ? "passed" : "did not pass"}: ${directory}\n`);
process.exitCode = complete ? 0 : 1;
