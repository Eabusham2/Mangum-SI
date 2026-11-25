import { EventEmitter } from "node:events";
import { PassThrough } from "node:stream";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";

const mocks = vi.hoisted(() => ({ spawn: vi.fn() }));
vi.mock("node:child_process", () => ({ spawn: mocks.spawn }));
import { ELEVATION_OUTPUT_LIMIT, runElevationProcess } from "../src/main/elevationProcess";

// EventEmitter-only children: this suite cannot launch any OS command.
describe("bounded ordinary-user elevation launcher custody", () => {
  let child: EventEmitter & { stdout: PassThrough; stderr: PassThrough; exitCode: number | null; kill: ReturnType<typeof vi.fn> };
  const request = { executable: "/inert/os-consent-helper", arguments: ["synthetic"], cwd: "/tmp", timeoutMs: 1000 };
  beforeEach(() => {
    child = Object.assign(new EventEmitter(), { stdout: new PassThrough(), stderr: new PassThrough(), exitCode: null, kill: vi.fn(() => true) });
    mocks.spawn.mockReturnValue(child);
  });
  afterEach(() => { vi.useRealTimers(); vi.clearAllMocks(); child.stdout.destroy(); child.stderr.destroy(); });

  it("captures bounded text while draining output without executing a shell", async () => {
    const launched = vi.fn(); const result = runElevationProcess(request, new AbortController().signal, launched);
    child.emit("spawn"); child.stdout.write(Buffer.alloc(ELEVATION_OUTPUT_LIMIT + 100, 97)); child.stderr.write("inert warning"); child.exitCode = 0; child.emit("close", 0);
    expect(await result).toMatchObject({ exitCode: 0, launched: true, truncated: true, stderr: "inert warning" });
    expect((await result).stdout.length).toBe(ELEVATION_OUTPUT_LIMIT);
    expect(mocks.spawn).toHaveBeenCalledWith(request.executable, request.arguments, expect.objectContaining({ shell: false, stdio: ["ignore", "pipe", "pipe"] }));
    expect(launched).toHaveBeenCalledOnce();
  });

  it("never starts a helper for an already-cancelled request", async () => {
    const owner = new AbortController(); owner.abort();
    expect(await runElevationProcess(request, owner.signal, vi.fn())).toMatchObject({ interrupted: "cancelled", launched: false });
    expect(mocks.spawn).not.toHaveBeenCalled();
  });

  it("Stop is bounded and does not pretend it terminated privileged descendants", async () => {
    vi.useFakeTimers(); const owner = new AbortController(); const result = runElevationProcess(request, owner.signal, vi.fn());
    child.emit("spawn"); owner.abort(); await vi.advanceTimersByTimeAsync(100);
    expect(await result).toMatchObject({ launched: true, interrupted: "cancelled", exitCode: null });
    expect(child.kill).toHaveBeenCalledOnce();
    // There is no taskkill/sudo/second launch to gain termination authority.
    expect(mocks.spawn).toHaveBeenCalledOnce();
  });

  it("returns spawn unavailability without claiming an elevated effect", async () => {
    const result = runElevationProcess(request, new AbortController().signal, vi.fn());
    child.emit("error", Object.assign(new Error("ENOENT inert fixture"), { code: "ENOENT" }));
    expect(await result).toMatchObject({ launched: false, errorCode: "ENOENT", error: "ENOENT inert fixture" });
  });
});
