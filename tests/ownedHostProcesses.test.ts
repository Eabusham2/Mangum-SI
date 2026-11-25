/** Handle custody only; no actual child process, clipboard or memory operation. */
import { EventEmitter } from "node:events";
import type { ChildProcess } from "node:child_process";
import { afterEach, describe, expect, it, vi } from "vitest";
import { ownedHostProcessInventory, ownedHostProcessRevision, retainOwnedHostProcess } from "../src/main/ownedHostProcesses";
const handles: Array<EventEmitter & { pid: number; kill: ReturnType<typeof vi.fn> }> = [];
const child = (pid: number) => { const result = Object.assign(new EventEmitter(), { pid, kill: vi.fn() }); handles.push(result); return result; };
afterEach(() => { handles.splice(0).forEach(value => value.emit("close")); });
describe("main-owned host helper identities", () => {
  it("retains every helper under its brain until actual close, separately from other owners", () => {
    const a = child(10001), b = child(10002), c = child(10003);
    retainOwnedHostProcess("a", a as unknown as ChildProcess); retainOwnedHostProcess("b", b as unknown as ChildProcess); retainOwnedHostProcess("a", c as unknown as ChildProcess);
    expect(ownedHostProcessInventory()).toEqual([{ brainId: "a", processIds: [10001, 10003] }, { brainId: "b", processIds: [10002] }]);
    a.emit("exit"); expect(ownedHostProcessInventory()[0]?.processIds).toContain(10001);
    a.emit("close"); expect(ownedHostProcessInventory()[0]?.processIds).toEqual([10003]);
  });
  it("does not let a late close erase a newer incarnation and refuses cross-owner handle claims", () => {
    const before = ownedHostProcessRevision(), old = child(10001), release = retainOwnedHostProcess("a", old as unknown as ChildProcess);
    expect(() => retainOwnedHostProcess("b", old as unknown as ChildProcess)).toThrow("another owner"); expect(old.kill).not.toHaveBeenCalled();
    release(); const next = child(10001); retainOwnedHostProcess("b", next as unknown as ChildProcess); old.emit("close");
    expect(ownedHostProcessRevision()).toBe(before + 3);
    expect(ownedHostProcessInventory()).toEqual([{ brainId: "b", processIds: [10001] }]);
    const collision = child(10001); expect(() => retainOwnedHostProcess("a", collision as unknown as ChildProcess)).toThrow("incarnation");
    expect(collision.kill).toHaveBeenCalledOnce(); expect(next.kill).not.toHaveBeenCalled();
  });
});
