/**
 * One bounded hidden native Electron run. This test bundles only its harness;
 * it never builds or launches the production app and never starts an engine.
 */
import { execFile, spawn, type ChildProcess } from "node:child_process";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, readdir, realpath, rm, stat, statfs, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { basename, join, resolve } from "node:path";
import { promisify } from "node:util";
import { build } from "esbuild";
import { describe, expect, it } from "vitest";

const execute = promisify(execFile), limitBytes = 512 * 1024 ** 2, diskReserveBytes = 1024 ** 3;
const harnessFiles = [
  "tests/e2e/chat-output-desktop-native/main.ts",
  "tests/e2e/chat-output-desktop-native/preload.ts",
  "tests/e2e/chat-output-desktop-native/renderer.tsx",
  "tests/e2e/chat-output-desktop-native/source-child.cjs",
  "tests/chatOutputDesktopNativeElectron.test.ts"
] as const;
const sha256 = (value: Buffer | string): string => createHash("sha256").update(value).digest("hex");
const timestamp = (): string => new Date().toISOString().replace(/[:.]/g, "-");

async function directoryBytes(path: string): Promise<number> {
  let total = 0;
  for (const entry of await readdir(path, { withFileTypes: true })) {
    const child = join(path, entry.name);
    total += entry.isDirectory() ? await directoryBytes(child) : (await stat(child)).size;
  }
  return total;
}

async function processFamily(rootPid: number): Promise<{ rows: number[][]; bytes: number }> {
  const output = await execute("/bin/ps", ["-axo", "pid=,ppid=,rss="], { timeout: 1000, maxBuffer: 1024 * 1024 });
  const rows = output.stdout.trim().split("\n").filter(Boolean).map(line => line.trim().split(/\s+/).map(Number));
  const owned = new Set([rootPid]);
  for (let changed = true; changed;) {
    changed = false;
    for (const [pid, parent] of rows) if (owned.has(parent!) && !owned.has(pid!)) { owned.add(pid!); changed = true; }
  }
  const selected = rows.filter(([pid]) => owned.has(pid!));
  return { rows: selected, bytes: selected.reduce((sum, row) => sum + row[2]! * 1024, 0) };
}

function stopFamily(child: ChildProcess): void {
  if (!child.pid) return;
  try { process.kill(-child.pid, "SIGKILL"); } catch { try { child.kill("SIGKILL"); } catch { /* Already stopped. */ } }
}

describe.skipIf(process.platform !== "darwin")("native desktop-output composition", () => {
  it("uses an actual hidden Electron sender, OS residency and React commit before output ACK", async () => {
    const repository = process.cwd(), temporary = await realpath(await mkdtemp(join(tmpdir(), "omni-chat-output-native-")));
    const evidenceDirectory = resolve("test-results", "chat-output-desktop-native", `${timestamp()}-${process.pid}`);
    await mkdir(evidenceDirectory, { recursive: true, mode: 0o700 });
    const disk = await statfs(temporary);
    expect(disk.bavail * disk.bsize).toBeGreaterThan(diskReserveBytes);
    const mainBundle = join(temporary, "main.cjs"), preloadBundle = join(temporary, "preload.cjs"), rendererBundle = join(temporary, "renderer.js");
    const html = join(temporary, "index.html"), reportPath = join(temporary, "app-report.json"), protocolLog = join(temporary, "source-protocol.log");
    // Match Vite's query-specific raw imports without changing ordinary JS
    // modules into text or executing the imported helper/Python sources.
    const common = { bundle: true, logLevel: "silent" as const, sourcemap: false, target: "node22",
      loader: { ".md": "text" as const, ".py": "text" as const },
      plugins: [{ name: "fixture-raw-text", setup(bundler: import("esbuild").PluginBuild) {
        bundler.onResolve({ filter: /\?raw$/ }, args => ({ path: resolve(args.resolveDir, args.path.slice(0, -4)), namespace: "fixture-raw-text" }));
        bundler.onLoad({ filter: /.*/, namespace: "fixture-raw-text" }, async args => ({ contents: await readFile(args.path, "utf8"), loader: "text" }));
      } }] };
    await build({ ...common, entryPoints: [resolve(harnessFiles[0])], outfile: mainBundle, platform: "node", format: "cjs", external: ["electron"] });
    await build({ ...common, entryPoints: [resolve(harnessFiles[1])], outfile: preloadBundle, platform: "node", format: "cjs", external: ["electron"] });
    await build({ bundle: true, logLevel: "silent", sourcemap: false, target: "chrome142", entryPoints: [resolve(harnessFiles[2])],
      outfile: rendererBundle, platform: "browser", format: "iife", jsx: "automatic", define: { "process.env.NODE_ENV": '"production"' } });
    await writeFile(html, `<!doctype html><html><head><meta charset="utf-8"><meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'self'; style-src 'none'; img-src 'none'; connect-src 'none'"></head><body><div id="root"></div><script src="${basename(rendererBundle)}"></script></body></html>`, { flag: "wx", mode: 0o600 });

    const env = Object.fromEntries(Object.entries(process.env).filter(([name, value]) => name !== "ELECTRON_RUN_AS_NODE" && value !== undefined)) as Record<string, string>;
    Object.assign(env, { OMNI_DESKTOP_NATIVE_ROOT: temporary, OMNI_DESKTOP_NATIVE_REPOSITORY: repository,
      OMNI_DESKTOP_NATIVE_PRELOAD: preloadBundle, OMNI_DESKTOP_NATIVE_HTML: html,
      OMNI_DESKTOP_NATIVE_SOURCE_CHILD: resolve(harnessFiles[3]), OMNI_DESKTOP_NATIVE_NODE: process.execPath,
      OMNI_DESKTOP_NATIVE_REPORT: reportPath, OMNI_DESKTOP_NATIVE_PROTOCOL_LOG: protocolLog });
    const electron = spawn(resolve("node_modules/.bin/electron"), [mainBundle], { env, detached: true, shell: false,
      stdio: ["ignore", "pipe", "pipe"] });
    let stdout = "", stderr = "", peakFamilyRssBytes = 0, monitorError: string | undefined, wallExpired = false, monitoring = false;
    electron.stdout?.on("data", chunk => { if (stdout.length < 1024 * 1024) stdout += chunk.toString(); });
    electron.stderr?.on("data", chunk => { if (stderr.length < 1024 * 1024) stderr += chunk.toString(); });
    const wall = setTimeout(() => { wallExpired = true; stopFamily(electron); }, 40_000);
    const monitor = setInterval(() => {
      if (monitoring || !electron.pid || electron.exitCode !== null) return;
      monitoring = true;
      void processFamily(electron.pid).then(frame => {
        peakFamilyRssBytes = Math.max(peakFamilyRssBytes, frame.bytes);
        if (frame.bytes > limitBytes) { monitorError = `Electron family exceeded ${limitBytes} bytes.`; stopFamily(electron); }
      }).catch(error => { monitorError = error instanceof Error ? error.message : String(error); stopFamily(electron); })
        .finally(() => { monitoring = false; });
    }, 100);
    const terminal = await new Promise<{ code: number | null; signal: NodeJS.Signals | null }>((resolveExit, rejectExit) => {
      electron.once("error", rejectExit); electron.once("exit", (code, signal) => resolveExit({ code, signal }));
    }).finally(() => { clearTimeout(wall); clearInterval(monitor); });
    while (monitoring) await new Promise(resolveWait => setTimeout(resolveWait, 5));

    let report: Record<string, any> | undefined, reportError: string | undefined;
    try { report = JSON.parse(await readFile(reportPath, "utf8")); }
    catch (error) { reportError = error instanceof Error ? error.message : String(error); }
    const generatedBytes = await directoryBytes(temporary);
    const hashes = Object.fromEntries(await Promise.all([...harnessFiles, mainBundle, preloadBundle, rendererBundle].map(async path =>
      [path.startsWith(temporary) ? basename(path) : path, sha256(await readFile(path))])));
    const watchdog = { format: "omni-chat-output-native-watchdog", version: 1, terminal, wallExpired, monitorError: monitorError ?? null,
      peakFamilyRssBytes, limitBytes, generatedBytes, forecastDiskBytes: 32 * 1024 ** 2, reportError: reportError ?? null, hashes };
    await writeFile(join(evidenceDirectory, "watchdog-report.json"), JSON.stringify(watchdog, null, 2), { flag: "wx", mode: 0o600 });
    await writeFile(join(evidenceDirectory, "stdout.log"), stdout, { flag: "wx", mode: 0o600 });
    await writeFile(join(evidenceDirectory, "stderr.log"), stderr, { flag: "wx", mode: 0o600 });
    await writeFile(join(evidenceDirectory, "app-report.json"), JSON.stringify(report ?? { unavailable: true, reportError }, null, 2), { flag: "wx", mode: 0o600 });
    await rm(temporary, { recursive: true, force: true });

    expect(wallExpired).toBe(false); expect(monitorError).toBeUndefined(); expect(peakFamilyRssBytes).toBeLessThanOrEqual(limitBytes);
    expect(generatedBytes).toBeLessThan(32 * 1024 ** 2); expect(terminal).toEqual({ code: 0, signal: null });
    expect(report).toMatchObject({ passed: true, neuralExecution: false, createdBrain: false, loadedBrain: false, training: false,
      quiz: false, visibleWindow: false, focusedWindow: false, actualReactCommitBeforeAck: true, finalCompletions: 1,
      ledger: { ramLeases: 0, files: 1 }, receipts: { distinct: true } });
    expect(report?.pids.main).not.toBe(report?.pids.renderer);
    expect(report?.pids.syntheticSourceChild).not.toBe(report?.pids.renderer);
    expect(report?.processBirths.main).toMatch(/^darwin:/);
    expect(report?.processBirths.renderer).toMatch(/^darwin:/);
    expect(report?.residentBytes.main).toBeGreaterThan(0);
    expect(report?.residentBytes.renderer).toBeGreaterThan(0);
    expect(report?.acknowledgements).toHaveLength(2);
  }, 45_000);
});
