import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { SystemElevationService, ElevationOperationError, type ElevationRequest } from "../src/main/elevationService";
import type { ElevationProcessRequest, ElevationProcessResult, ElevationProcessRunner } from "../src/main/elevationProcess";
import { elevationLaunch, ELEVATION_MAC_ERROR, ELEVATION_MAC_SUCCESS, ELEVATION_WINDOWS_MARKER } from "../src/main/elevationScripts";

// All launchers below are inert functions. No process or administrator dialog is opened.
describe("administrator OS adapters with inert process fixtures", () => {
  let root: string, command: ElevationRequest;
  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "omni-elevation-fixture-"));
    await mkdir(join(root, "owner"));
    command = { brainDirectory: join(root, "owner"), requestId: "admin-fixture", command: "not executed; exact 'quoted' \"text\"", cwd: "/tmp", timeoutMs: 1000 };
  });
  afterEach(async () => { await rm(root, { recursive: true, force: true }); });
  async function stage(): Promise<string> {
    const name = (await readdir(root)).find(value => value.startsWith("omni-administrator-"));
    if (!name) throw new Error("Missing fixture stage.");
    return join(root, name);
  }
  const signal = (): AbortSignal => new AbortController().signal;
  const base: ElevationProcessResult = { exitCode: 0, stdout: "", stderr: "", truncated: false, launched: true };

  it.each(["linux", "darwin", "win32"] as const)("routes %s through OS consent, preserving exact command text", async platform => {
    const run = vi.fn<ElevationProcessRunner>(async (request: ElevationProcessRequest, _signal: AbortSignal, launch: () => void) => {
      launch(); const current = await stage(); await writeFile(join(current, "started"), "");
      expect(request.executable).toBe(platform === "linux" ? "/usr/bin/pkexec" : platform === "darwin" ? "/usr/bin/osascript" : "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe");
      if (platform === "win32") {
        const launcher = Buffer.from(request.arguments.at(-1)!, "base64").toString("utf16le");
        expect(launcher).toContain("-Verb RunAs"); expect(launcher).not.toContain("ExecutionPolicy");
        const encoded = launcher.match(/'-EncodedCommand','([a-zA-Z0-9+/=]+)'/)?.[1];
        const body = Buffer.from(encoded!, "base64").toString("utf16le");
        expect(body).toContain(Buffer.from(command.command, "utf16le").toString("base64"));
        expect(body).toContain("WindowsBuiltInRole]::Administrator"); expect(body).toContain("[IO.FileMode]::CreateNew");
        await writeFile(join(current, "combined-output"), "inert combined output");
        await writeFile(join(current, "completion.json"), JSON.stringify({ version: 1, exitCode: 0, truncated: false }));
        return { ...base, stdout: ELEVATION_WINDOWS_MARKER + JSON.stringify({ state: "returned", exitCode: 0 }) };
      }
      if (platform === "darwin") { expect(request.arguments[1]).toContain("with administrator privileges"); expect(request.arguments[1]).not.toContain("password"); return { ...base, stdout: ELEVATION_MAC_SUCCESS + "inert mac output" }; }
      expect(request.arguments.slice(0, 3)).toEqual(["--disable-internal-agent", "/bin/sh", "-c"]);
      return { ...base, stdout: "inert Linux output" };
    });
    const service = new SystemElevationService({ platform, windowsRoot: "C:\\Windows", temporaryRoot: root, available: async () => true, run });
    const result = await service.execute({ ...command, cwd: platform === "win32" ? "C:\\Work" : command.cwd }, signal(), async () => undefined);
    expect(result).toMatchObject({ state: "complete", helperLaunched: true, elevatedActionStarted: true, actionMayHaveOccurred: true, retrySafe: false, stopGuaranteed: false, exitCode: 0 });
    expect(result.stdout).toContain("inert"); expect(run).toHaveBeenCalledOnce();
    expect((await readdir(root)).filter(name => name.startsWith("omni-administrator-"))).toEqual([]);
    const repeated = await service.execute({ ...command, cwd: platform === "win32" ? "C:\\Work" : command.cwd }, signal(), async () => undefined);
    expect(repeated).toMatchObject({ state: "complete", repeated: true }); expect(run).toHaveBeenCalledOnce();
  });

  it.each([
    ["linux", 126, "", "cancelled"], ["linux", 127, "", "denied"],
    ["darwin", 0, ELEVATION_MAC_ERROR + "-128\nUser cancelled.", "cancelled"],
    ["darwin", 0, ELEVATION_MAC_ERROR + "-1743\nOS policy denied.", "denied"],
    ["win32", 1, ELEVATION_WINDOWS_MARKER + '{"state":"launch-error","nativeErrorCode":1223}', "cancelled"],
    ["win32", 1, ELEVATION_WINDOWS_MARKER + '{"state":"launch-error","nativeErrorCode":5,"message":"Denied"}', "denied"]
  ] as const)("records %s refusal without pretending it ran (%s)", async (platform, exitCode, stdout, state) => {
    const run = vi.fn<ElevationProcessRunner>(async (_request, _signal, launch) => { launch(); return { ...base, exitCode, stdout }; });
    const service = new SystemElevationService({ platform, temporaryRoot: root, available: async () => true, run });
    await expect(service.execute({ ...command, cwd: platform === "win32" ? "C:\\Work" : command.cwd }, signal(), async () => undefined)).rejects.toMatchObject({ receipt: {
      state, helperLaunched: true, elevatedActionStarted: false, actionMayHaveOccurred: false, retrySafe: false } });
    expect(run).toHaveBeenCalledOnce();
  });

  it("does not confuse a command's exit 126 with a denied polkit prompt", async () => {
    const run = vi.fn<ElevationProcessRunner>(async (_request, _signal, launch) => { launch(); await writeFile(join(await stage(), "started"), ""); return { ...base, exitCode: 126, stderr: "Actual command failure." }; });
    const service = new SystemElevationService({ platform: "linux", temporaryRoot: root, available: async () => true, run });
    await expect(service.execute(command, signal(), async () => undefined)).rejects.toMatchObject({ receipt: { state: "command-failed", exitCode: 126, actionMayHaveOccurred: true } });
  });

  it("retains an uncertain Stop outcome and never repeats the same request", async () => {
    const owner = new AbortController();
    const run = vi.fn<ElevationProcessRunner>(async (_request, _signal, launch) => { launch(); await writeFile(join(await stage(), "started"), ""); owner.abort(); return { ...base, exitCode: null, interrupted: "cancelled" as const }; });
    const service = new SystemElevationService({ platform: "linux", temporaryRoot: root, available: async () => true, run });
    await expect(service.execute(command, owner.signal, async () => undefined)).rejects.toMatchObject({ receipt: { state: "uncertain", actionMayHaveOccurred: true, stopGuaranteed: false, retrySafe: false } });
    expect((await readdir(root)).some(name => name.startsWith("omni-administrator-"))).toBe(true);
    await expect(service.execute(command, signal(), async () => undefined)).rejects.toMatchObject({ receipt: { state: "uncertain", repeated: true } });
    await expect(new SystemElevationService({ platform: "linux", temporaryRoot: root, available: async () => true, run }).execute(command, signal(), async () => undefined)).rejects.toMatchObject({ receipt: { state: "uncertain", repeated: true } });
    expect(run).toHaveBeenCalledOnce();
  });

  it("retains a lost acknowledgement after launcher startup", async () => {
    const run = vi.fn<ElevationProcessRunner>(async (_request, _signal, launch): Promise<ElevationProcessResult> => { launch(); throw new Error("Lost inert IPC"); });
    const service = new SystemElevationService({ platform: "darwin", temporaryRoot: root, available: async () => true, run });
    await expect(service.execute(command, signal(), async () => undefined)).rejects.toMatchObject({ receipt: { state: "uncertain", helperLaunched: true, actionMayHaveOccurred: true } });
    await expect(service.execute(command, signal(), async () => undefined)).rejects.toBeInstanceOf(ElevationOperationError);
    expect(run).toHaveBeenCalledOnce();
  });

  it("does not report Windows completion when the privileged receipt is missing", async () => {
    const run = vi.fn<ElevationProcessRunner>(async (_request, _signal, launch) => {
      launch(); await writeFile(join(await stage(), "started"), "");
      return { ...base, stdout: ELEVATION_WINDOWS_MARKER + '{"state":"returned","exitCode":0}' };
    });
    const service = new SystemElevationService({ platform: "win32", temporaryRoot: root, available: async () => true, run });
    await expect(service.execute({ ...command, cwd: "C:\\Work" }, signal(), async () => undefined)).rejects.toMatchObject({ receipt: {
      state: "uncertain", actionMayHaveOccurred: true, error: expect.stringContaining("completion/output receipt") } });
    expect(run).toHaveBeenCalledOnce();
  });

  it("returns truthful unavailable capabilities and never starts an absent helper", async () => {
    const run = vi.fn(); const service = new SystemElevationService({ platform: "linux", temporaryRoot: root, available: async () => false, run });
    expect(await service.capabilities()).toMatchObject({ available: false, authorization: "unavailable", permissionToolId: "system.elevation" });
    await expect(service.execute(command, signal(), async () => undefined)).rejects.toMatchObject({ receipt: { state: "unavailable", actionMayHaveOccurred: false } });
    expect(run).not.toHaveBeenCalled();
  });

  it("rechecks permission after adapter discovery and before launch", async () => {
    let allowed = true; const run = vi.fn();
    const service = new SystemElevationService({ platform: "linux", temporaryRoot: root, available: async () => { allowed = false; return true; }, run });
    await expect(service.execute(command, signal(), async () => { if (!allowed) throw new Error("Revoked"); })).rejects.toThrow("Revoked");
    expect(run).not.toHaveBeenCalled();
  });

  it("blocks a substituted command under an already retained request identity", async () => {
    const run = vi.fn<ElevationProcessRunner>(async (_request, _signal, launch) => { launch(); return { ...base, exitCode: 127 }; });
    const service = new SystemElevationService({ platform: "linux", temporaryRoot: root, available: async () => true, run });
    await expect(service.execute(command, signal(), async () => undefined)).rejects.toBeInstanceOf(ElevationOperationError);
    await expect(service.execute({ ...command, command: "different" }, signal(), async () => undefined)).rejects.toThrow("different exact command");
    expect(run).toHaveBeenCalledOnce();
  });

  it("recovery of an interrupted dispatched journal never launches a replacement", async () => {
    const directory = join(command.brainDirectory, ".elevation-effects"); await mkdir(directory);
    const digest = (value: string): string => createHash("sha256").update(value).digest("hex");
    await writeFile(join(directory, `${digest(command.requestId)}.json`), JSON.stringify({ version: 1, requestId: command.requestId,
      requestSha256: digest(JSON.stringify({ command: command.command, cwd: command.cwd, timeoutMs: command.timeoutMs, platform: "linux" })),
      commandSha256: digest(command.command), platform: "linux", adapter: "linux-polkit", phase: "dispatched", startedAt: "2026-10-20T00:00:00Z" }));
    const run = vi.fn(); const service = new SystemElevationService({ platform: "linux", temporaryRoot: root, available: async () => true, run });
    await expect(service.execute(command, signal(), async () => undefined)).rejects.toMatchObject({ receipt: { state: "uncertain", repeated: true, actionMayHaveOccurred: true } });
    expect(run).not.toHaveBeenCalled();
  });

  it("builds consent-only launchers without password entry, policy editing, or protection bypass", () => {
    for (const adapter of ["linux-polkit", "macos-administrator", "windows-uac"] as const) {
      const plan = elevationLaunch({ executable: adapter === "windows-uac" ? "C:\\Windows\\System32\\WindowsPowerShell\\v1.0\\powershell.exe" : "/inert/helper",
        adapter, command: "exact inert input", cwd: "/inert/work", timeoutMs: 1000, startedPath: "/private/started", outputPath: "/private/out", completionPath: "/private/complete" });
      const text = adapter === "windows-uac" ? Buffer.from(plan.arguments.at(-1)!, "base64").toString("utf16le") : plan.arguments.join(" ");
      expect(text).not.toMatch(/ExecutionPolicy|sudoers|AUTH_ADMIN_KEEP|EnableLUA|password\s+["']/i);
    }
  });
});
