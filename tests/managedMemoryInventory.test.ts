/** Numeric records and fake pipes only: no OS query, process or neural runtime. */
import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import type { ChildProcessWithoutNullStreams, spawn } from "node:child_process";
import { afterEach, describe, expect, it, vi } from "vitest";
import { parseManagedMemoryInventory, readManagedMemoryInventory, validManagedProcessBirth } from "../src/main/managedMemoryInventory";

const root = process.pid, child = root + 10000;
const document = () => ({ format: "omni-managed-memory-inventory", version: 1, rootPid: root,
  rows: [{ pid: root, parentPid: 0, rssBytes: 100, birthToken: "darwin:1700000000:1" },
    { pid: child, parentPid: root, rssBytes: 200, birthToken: "darwin:1700000001:2" }] });
afterEach(() => vi.useRealTimers());

describe("managed numeric birth/RSS frame", () => {
  it("keeps exact birth tokens and all main-family RSS, never only requested rows", () => {
    const actual = parseManagedMemoryInventory(document(), root, [root]);
    expect(actual.requestedProcessCount).toBe(1); expect(actual.sampledProcessCount).toBe(2);
    expect(actual.byPid).toEqual({ [root]: 100, [child]: 200 });
    expect(actual.inventory.rows[1]?.birthToken).toBe("darwin:1700000001:2");
    expect(validManagedProcessBirth("linux:11111111-1111-1111-1111-111111111111:123456")).toBe(true);
    expect(validManagedProcessBirth("win32:134013723232323232")).toBe(true);
    for (const bad of ["linux:11111111-1111-1111-1111-111111111111:0", "linux:11111111-1111-1111-1111-111111111111:01",
      "darwin:1700000000:01", "darwin:1700000000:1000000", "win32:0001", `win32:${"1".repeat(21)}`]) expect(validManagedProcessBirth(bad)).toBe(false);
  });
  it("rejects absent owners, reused/duplicate identities, invalid bytes, foreign families and cycles", () => {
    for (const change of [
      (d: ReturnType<typeof document>) => { d.rows.pop(); },
      (d: ReturnType<typeof document>) => { d.rows.push({ ...d.rows[1]! }); },
      (d: ReturnType<typeof document>) => { d.rows[1]!.birthToken = "pid-only"; },
      (d: ReturnType<typeof document>) => { d.rows[1]!.rssBytes = 1.5; },
      (d: ReturnType<typeof document>) => { d.rows[1]!.parentPid = root + 20000; },
      (d: ReturnType<typeof document>) => { d.rows[1]!.parentPid = child; },
    ]) { const d = document(); change(d); expect(() => parseManagedMemoryInventory(d, root, [root, child])).toThrow(); }
    expect(() => parseManagedMemoryInventory(document(), root, [root, root])).toThrow();
  });
  it("sends only bounded numeric identities and resolves after its exact fake helper closes", async () => {
    const fake = Object.assign(new EventEmitter(), { stdin: new PassThrough(), stdout: new PassThrough(), stderr: new PassThrough(),
      killed: false, exitCode: null as number | null, kill: vi.fn(() => true) });
    let input = ""; fake.stdin.on("data", value => { input += value.toString(); });
    const launch = vi.fn(() => fake as unknown as ChildProcessWithoutNullStreams);
    const pending = readManagedMemoryInventory({ command: "inert", arguments: ["--managed-memory-inventory"] }, [root, child], root, { spawn: launch as unknown as typeof spawn });
    fake.stdout.write(JSON.stringify(document())); let done = false; void pending.then(() => { done = true; });
    await Promise.resolve(); expect(done).toBe(false); fake.exitCode = 0; fake.emit("close", 0);
    expect((await pending).byPid[String(child)]).toBe(200);
    expect(JSON.parse(input)).toEqual({ format: "omni-managed-memory-inventory-request", version: 1, rootPid: root, pids: [root, child] });
    expect(launch).toHaveBeenCalledWith("inert", ["--managed-memory-inventory"], { stdio: ["pipe", "pipe", "pipe"], windowsHide: true });
  });
  it("does not query a foreign root and only kills its own fake probe on timeout", async () => {
    const fake = Object.assign(new EventEmitter(), { stdin: new PassThrough(), stdout: new PassThrough(), stderr: new PassThrough(),
      killed: false, exitCode: null, kill: vi.fn(() => true) });
    const launch = vi.fn(() => fake as unknown as ChildProcessWithoutNullStreams);
    await expect(readManagedMemoryInventory({ command: "inert", arguments: [] }, [child], child, { spawn: launch as unknown as typeof spawn })).rejects.toThrow("trusted main");
    expect(launch).not.toHaveBeenCalled(); vi.useFakeTimers();
    const pending = readManagedMemoryInventory({ command: "inert", arguments: [] }, [root], root, { spawn: launch as unknown as typeof spawn });
    const failed = expect(pending).rejects.toThrow("timed out"); await vi.advanceTimersByTimeAsync(4000); await failed;
    expect(fake.kill).toHaveBeenCalledOnce();
  });
});
