/** Registration/ownership contracts only: no Electron window, process, CLI login or model. */
import { EventEmitter } from "node:events";
import type { IpcMainInvokeEvent } from "electron";
import { afterEach, describe, expect, it, vi } from "vitest";
import { registerExternalAgentsIpc } from "../src/main/externalAgentsIpc";
import { IPC } from "../src/shared/ipc";
import type { CliModelLoginProgress, CliModelLoginRequest, CliModelProvider } from "../src/shared/cliModels";

const cleanups: Array<() => void> = [];
afterEach(() => { for (const cleanup of cleanups.splice(0)) cleanup(); });
function sender(id: number) {
  const target = Object.assign(new EventEmitter(), { id, destroyed: false, send: vi.fn(), isDestroyed() { return this.destroyed; } });
  return { target, event: (trusted = true) => ({ sender: target, trusted }) as unknown as IpcMainInvokeEvent,
    destroy() { target.destroyed = true; target.emit("destroyed"); } };
}
function fixture() {
  const callbacks = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
  const ipc = { handle: vi.fn((channel: string, handler: (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown) => { callbacks.set(channel, handler); }),
    removeHandler: vi.fn((channel: string) => { callbacks.delete(channel); }) };
  const agents = { start: vi.fn(async (...args: unknown[]) => ({ action: "start", args })), send: vi.fn(async (...args: unknown[]) => ({ action: "send", args })),
    steer: vi.fn(async (...args: unknown[]) => ({ action: "steer", args })), continue: vi.fn(async (...args: unknown[]) => ({ action: "continue", args })),
    approve: vi.fn(async (...args: unknown[]) => ({ action: "approve", args })), cancel: vi.fn(async (...args: unknown[]) => ({ action: "cancel", args })),
    list: vi.fn(async (...args: unknown[]) => ({ action: "list", args })), history: vi.fn(async (...args: unknown[]) => ({ action: "history", args })) };
  const logins: Array<{ request: CliModelLoginRequest; progress: (value: CliModelLoginProgress) => void; signal: AbortSignal; finish(): void }> = [];
  const cli = { status: vi.fn(async (provider: CliModelProvider, signal: AbortSignal, executable?: string) => ({ provider, signal, executable })),
    login: vi.fn((request: CliModelLoginRequest, progress: (value: CliModelLoginProgress) => void, signal: AbortSignal) => new Promise<object>((resolve, reject) => {
      const abort = () => reject(signal.reason); signal.addEventListener("abort", abort, { once: true });
      logins.push({ request, progress, signal, finish() { signal.removeEventListener("abort", abort); resolve({ provider: request.provider, authenticated: true }); } });
    })) };
  const trusted = vi.fn((event: IpcMainInvokeEvent) => { if ((event as unknown as { trusted: boolean }).trusted !== true) throw new Error("Untrusted sender"); });
  const dispose = registerExternalAgentsIpc({ ipc: ipc as never, requireTrustedSender: trusted, agents: agents as never, cli: cli as never });
  cleanups.push(dispose);
  return { ipc, callbacks, agents, cli, logins, trusted, dispose,
    call: (channel: string, event: IpcMainInvokeEvent, ...args: unknown[]) => callbacks.get(channel)!(event, ...args) };
}
const outcome = (value: unknown) => Promise.resolve(value).then(result => result, reason => reason);

describe("external agents and CLI trusted IPC", () => {
  it("checks sender trust before every registered agent/credential operation", () => {
    const f = fixture(), window = sender(11);
    expect(f.callbacks.size).toBe(11);
    for (const channel of f.callbacks.keys()) expect(() => f.call(channel, window.event(false), "untrusted-input")).toThrow("Untrusted sender");
    for (const method of [...Object.values(f.agents), ...Object.values(f.cli)]) expect(method).not.toHaveBeenCalled();
  });

  it("forwards exact service owner, session and human approval token without replacing arguments", async () => {
    const f = fixture(), window = sender(11), start = { requestId: "start-a", objective: "Read my note", connection: { channel: "reviewer" } };
    const send = { requestId: "send-a", text: "Continue with this detail" }, resume = { requestId: "continue-a" };
    const calls: Array<[keyof typeof f.agents, unknown[]]> = [["start", ["brain-a", start]], ["send", ["brain-a", "agent-a", send]],
      ["steer", ["brain-a", "agent-a", send]], ["continue", ["brain-a", "agent-a", resume]],
      ["approve", ["brain-a", "agent-a", "exact-human-token"]], ["cancel", ["brain-a", "agent-a"]],
      ["list", ["brain-a"]], ["history", ["brain-a", "agent-a"]]];
    for (const [action, args] of calls) {
      await f.call(IPC.externalAgents[action], window.event(), ...args);
      expect(f.agents[action]).toHaveBeenCalledExactlyOnceWith(...args);
      expect(f.agents[action].mock.contexts[0]).toBe(f.agents);
    }
    expect(f.trusted).toHaveBeenCalledTimes(calls.length); expect(f.cli.login).not.toHaveBeenCalled();
  });

  it("validates CLI providers and forwards only the selected executable to a fake status check", async () => {
    const f = fixture(), window = sender(11);
    for (const provider of ["openai", "other-cli", "claude", undefined]) {
      expect(() => f.call(IPC.cliModels.status, window.event(), provider)).toThrow(/supported installed CLI/);
      expect(() => f.call(IPC.cliModels.cancel, window.event(), provider)).toThrow(/supported installed CLI/);
      await expect(f.call(IPC.cliModels.login, window.event(), { provider })).rejects.toThrow(/supported installed CLI/);
    }
    expect(f.cli.status).not.toHaveBeenCalled(); expect(f.cli.login).not.toHaveBeenCalled();
    await f.call(IPC.cliModels.status, window.event(), "codex-cli", "/explicit/codex");
    expect(f.cli.status).toHaveBeenCalledExactlyOnceWith("codex-cli", expect.any(AbortSignal), "/explicit/codex");
    expect(f.cli.status.mock.calls[0]?.[1].aborted).toBe(false);
  });

  it("binds pending sign-ins, cancellation and progress to both sender and provider", async () => {
    const f = fixture(), a = sender(11), b = sender(22), stranger = sender(33);
    const requests: CliModelLoginRequest[] = [{ provider: "claude-cli", method: "browser", executable: "/explicit/claude" },
      { provider: "codex-cli", method: "device" }];
    const first = outcome(f.call(IPC.cliModels.login, a.event(), requests[0]));
    await expect(f.call(IPC.cliModels.login, a.event(), requests[0])).rejects.toThrow(/already in progress/);
    const otherProvider = outcome(f.call(IPC.cliModels.login, a.event(), requests[1]));
    const otherSender = outcome(f.call(IPC.cliModels.login, b.event(), requests[0]));
    expect(f.logins).toHaveLength(3); expect(f.logins[0]?.request).toBe(requests[0]);
    const progress: CliModelLoginProgress = { provider: "claude-cli", state: "waiting", message: "Fake browser sign-in", userCode: "FAKE-CODE" };
    f.logins[0]!.progress(progress);
    expect(a.target.send).toHaveBeenCalledExactlyOnceWith(IPC.cliModels.progress, progress); expect(b.target.send).not.toHaveBeenCalled();
    f.call(IPC.cliModels.cancel, stranger.event(), "claude-cli"); expect(f.logins.every(row => !row.signal.aborted)).toBe(true);
    f.call(IPC.cliModels.cancel, a.event(), "claude-cli");
    expect(f.logins.map(row => row.signal.aborted)).toEqual([true, false, false]);
    b.destroy(); expect(f.logins.map(row => row.signal.aborted)).toEqual([true, false, true]);
    f.logins[2]!.progress(progress); expect(b.target.send).not.toHaveBeenCalled();
    f.logins[1]!.finish();
    const results = await Promise.all([first, otherProvider, otherSender]);
    expect(results[0]).toBeInstanceOf(Error); expect(results[1]).toMatchObject({ authenticated: true }); expect(results[2]).toBeInstanceOf(Error);
    expect(a.target.listenerCount("destroyed")).toBe(0); expect(b.target.listenerCount("destroyed")).toBe(0);
    const again = outcome(f.call(IPC.cliModels.login, a.event(), requests[0]));
    f.logins[3]!.finish(); expect(await again).toMatchObject({ authenticated: true });
  });

  it("aborts every pending fake sign-in and removes only its owned handlers on disposal", async () => {
    const f = fixture(), a = sender(11), b = sender(22);
    const first = outcome(f.call(IPC.cliModels.login, a.event(), { provider: "codex-cli" }));
    const second = outcome(f.call(IPC.cliModels.login, b.event(), { provider: "claude-cli" }));
    f.dispose();
    expect(f.callbacks.size).toBe(0); expect(f.ipc.removeHandler).toHaveBeenCalledTimes(11);
    expect(f.logins.every(row => row.signal.aborted)).toBe(true);
    const results = await Promise.all([first, second]); expect(results.every(value => value instanceof Error && /closing/.test(value.message))).toBe(true);
    expect(a.target.listenerCount("destroyed")).toBe(0); expect(b.target.listenerCount("destroyed")).toBe(0);
  });
});
