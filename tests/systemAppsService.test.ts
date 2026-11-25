/** Synthetic metadata/subprocess fixtures only; no real apps, shells or brains. */
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import { afterEach, describe, expect, it, vi } from "vitest";
import { parseSystemApps, SystemAppsService } from "../src/main/systemAppsService";

const { spawn } = vi.hoisted(() => ({ spawn: vi.fn() }));
vi.mock("node:child_process", () => ({ spawn }));
afterEach(() => { vi.clearAllMocks(); });
const started = "Mon Nov  9 12:34:56 2026";
const processLine = (pid: number, executable: string, birth = started) => ` ${pid} ${birth} ${executable}\n`;
const allow = async (_id?: string, _bytes?: number, _purpose?: string, _pids?: readonly number[]) => undefined;

function childFixture() {
  const value = Object.assign(new EventEmitter(), {
    stdout: new PassThrough(), stderr: new PassThrough(), pid: 442,
    exitCode: null as number | null, signalCode: null as string | null,
    kill: vi.fn(() => { value.signalCode = "SIGTERM"; queueMicrotask(() => value.emit("close", null)); return true; })
  });
  spawn.mockReturnValueOnce(value);
  return value;
}

describe("read-only application metadata", () => {
  it("parses paths with spaces and names the nearest Mac application bundle", () => {
    const rows = parseSystemApps("darwin", processLine(12, "/Applications/An Editor.app/Contents/MacOS/Editor")
      + processLine(13, "/Applications/An Editor.app/Contents/Frameworks/Editor Helper.app/Contents/MacOS/Helper"));
    expect(rows.map(row => row.name)).toEqual(["An Editor", "Editor Helper"]);
    expect(rows[0]).toMatchObject({ pid: 12, path: "/Applications/An Editor.app/Contents/MacOS/Editor" });
    expect(rows[0]?.startedAt).toBeTruthy();
    expect(Object.keys(rows[0]!).sort()).toEqual(["id", "name", "path", "pid", "startedAt"]);
  });

  it("uses process birth as well as executable and pid for stable identity", () => {
    const text = processLine(12, "/usr/bin/editor");
    expect(parseSystemApps("linux", text)).toEqual(parseSystemApps("linux", text));
    const first = parseSystemApps("linux", text)[0]!.id;
    expect(parseSystemApps("linux", processLine(12, "/usr/bin/editor", "Tue Nov 10 12:34:56 2026"))[0]!.id).not.toBe(first);
    expect(parseSystemApps("linux", processLine(12, "/usr/bin/other"))[0]!.id).not.toBe(first);
  });

  it("accepts Windows singleton/arrays and unavailable paths without reading arguments", () => {
    const row = { pid: 42, name: "Editor.exe", path: null, startedAt: "2026-11-09T00:00:00Z", commandLine: "not exposed" };
    const single = parseSystemApps("win32", JSON.stringify(row));
    expect(single).toEqual(parseSystemApps("win32", JSON.stringify([row])));
    expect(single[0]).toMatchObject({ pid: 42, name: "Editor.exe", path: "" });
    expect(JSON.stringify(single)).not.toContain("not exposed");
    expect(parseSystemApps("win32", "")).toEqual([]);
    expect(parseSystemApps("win32", JSON.stringify([{ ...row, pid: -1 }, { ...row, pid: 1.5 }]))).toEqual([]);
  });

  it("rejects malformed snapshots rather than reporting every app closed", () => {
    expect(() => parseSystemApps("linux", "permission denied")).toThrow(/Invalid OS/);
    expect(() => parseSystemApps("win32", "not JSON")).toThrow();
    expect(() => parseSystemApps("win32", "[null]")).toThrow(/Invalid Windows/);
  });

  it("admits read and parsing buffers, returns only the observed process scope", async () => {
    const resources = vi.fn(allow), read = vi.fn(async () => processLine(10, "/usr/bin/editor"));
    const current = vi.fn(allow), now = new Date("2026-11-09T13:00:00Z");
    const service = new SystemAppsService({ platform: "linux", now: () => now, checkResources: resources, read });
    const result = await service.list("brain", new AbortController().signal, current);
    expect(result).toMatchObject({ scope: "running-processes", processResidentRequired: true, observedAt: now.toISOString() });
    expect(read).toHaveBeenCalledOnce(); expect(spawn).not.toHaveBeenCalled();
    expect(resources.mock.calls.map(call => call[2])).toEqual(["read running application metadata", "parse running application metadata"]);
    expect(current.mock.calls.length).toBeGreaterThanOrEqual(4);
  });

  it("cancellation while admission waits prevents starting the metadata reader", async () => {
    const controller = new AbortController(), read = vi.fn(async () => "");
    let release!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    const resources = vi.fn(() => gate);
    const service = new SystemAppsService({ read, checkResources: resources });
    const pending = service.list("brain", controller.signal, allow);
    const rejected = expect(pending).rejects.toThrow("stop before read");
    await vi.waitFor(() => expect(resources).toHaveBeenCalledOnce());
    controller.abort(new Error("stop before read")); release(); await rejected;
    expect(read).not.toHaveBeenCalled(); expect(spawn).not.toHaveBeenCalled();
  });

  it("revocation during parsing admission discards completed source bytes", async () => {
    let permitted = true;
    const current = async () => { if (!permitted) throw new Error("revoked"); };
    const service = new SystemAppsService({ platform: "linux", read: async () => processLine(4, "/usr/bin/editor"),
      checkResources: async (_id, _bytes, purpose) => { if (purpose.startsWith("parse")) permitted = false; } });
    await expect(service.list("brain", new AbortController().signal, current)).rejects.toThrow("revoked");
  });

  it.each(["darwin", "linux", "win32"] as const)("runs only its fixed %s metadata query", async platform => {
    const child = childFixture(), resources = vi.fn(allow);
    const service = new SystemAppsService({ platform, checkResources: resources });
    const pending = service.list("brain", new AbortController().signal, allow);
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledOnce());
    const [command, args, options] = spawn.mock.calls[0]!;
    expect(options).toMatchObject({ shell: false, windowsHide: true });
    if (platform === "win32") {
      expect(command).toMatch(/powershell\.exe$/);
      expect(args).toEqual(expect.arrayContaining(["-NoProfile", "-NonInteractive"]));
      expect(args.join(" ")).not.toMatch(/CommandLine|Invoke-Expression/);
      child.stdout.write(JSON.stringify([{ pid: 42, name: "Editor.exe", path: "C:\\Editor.exe" }]));
    } else {
      expect(command).toBe("/bin/ps");
      expect(args).toEqual(["-axo", platform === "linux" ? "pid=,lstart=,exe=" : "pid=,lstart=,comm="]);
      child.stdout.write(processLine(42, "/usr/bin/editor"));
    }
    child.exitCode = 0; child.emit("close", 0);
    expect((await pending).applications).toHaveLength(1);
    expect(resources.mock.calls.some(call => call[2] === "buffer OS application metadata")).toBe(true);
  });

  it("kills and joins a cancelled metadata child without publishing its output", async () => {
    const child = childFixture(), controller = new AbortController();
    const service = new SystemAppsService({ platform: "linux", checkResources: allow });
    const pending = service.list("brain", controller.signal, allow);
    const rejected = expect(pending).rejects.toThrow("cancel metadata");
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledOnce());
    controller.abort(new Error("cancel metadata")); await rejected;
    expect(child.kill).toHaveBeenCalledOnce();
    expect(controller.signal.onabort).toBeNull();
  });

  it("does not turn failed OS queries into a successful empty snapshot", async () => {
    const child = childFixture();
    const pending = new SystemAppsService({ platform: "linux", checkResources: allow }).list("brain", new AbortController().signal, allow);
    const rejected = expect(pending).rejects.toThrow("OS application metadata failed (1)");
    await vi.waitFor(() => expect(spawn).toHaveBeenCalledOnce());
    child.stderr.write("private host error"); child.exitCode = 1; child.emit("close", 1); await rejected;
  });
});
