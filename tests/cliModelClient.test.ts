/** Inert official-CLI protocol doubles only. No login, microphone, model or network. */
import { EventEmitter } from "node:events";
import { PassThrough, Writable } from "node:stream";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import type { ChildProcessWithoutNullStreams } from "node:child_process";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { CliModelClient, cliModelChildPids, type CliModelClientOptions } from "../src/main/cliModelClient";
import type { CliModelClientRequest } from "../src/shared/cliModels";
import { openCodeTextOnlyConfig, requireOpenCodeVersion, requireOpenCodeNoManagedConfig } from "../src/main/opencodeCliProtocol";

const roots: string[] = [], clients: CliModelClient[] = [], children = new Map<number, FakeChild>(); let nextPid = 800_000;
class FakeChild extends EventEmitter {
  readonly pid = ++nextPid;
  readonly stdout = new PassThrough();
  readonly stderr = new PassThrough();
  readonly stdin: Writable;
  readonly requests: Record<string, unknown>[] = [];
  input = ""; ended = false;
  constructor(readonly args: readonly string[], readonly respond: (child: FakeChild, message?: Record<string, unknown>) => void,
    readonly environment: NodeJS.ProcessEnv = {}) {
    super(); children.set(this.pid, this);
    let pending = "";
    this.stdin = new Writable({ write: (chunk, _encoding, done) => {
      this.input += String(chunk); pending += String(chunk);
      if (args.includes("app-server")) {
        for (;;) { const i = pending.indexOf("\n"); if (i < 0) break; const line = pending.slice(0, i); pending = pending.slice(i + 1);
          if (line) { const message = JSON.parse(line); this.requests.push(message); queueMicrotask(() => this.respond(this, message)); }
        }
      }
      done();
    }, final: done => { queueMicrotask(() => this.respond(this)); done(); } });
  }
  emitJson(value: unknown): void { if (!this.ended) this.stdout.write(JSON.stringify(value) + "\n"); }
  end(code: number | null = 0): void { if (this.ended) return; this.ended = true; this.stdout.end(); this.stderr.end(); this.emit("close", code); }
  kill = vi.fn((_signal?: NodeJS.Signals) => { queueMicrotask(() => this.end(null)); return true; });
}
beforeEach(() => {
  vi.spyOn(process, "kill").mockImplementation((pid, signal) => {
    const child = children.get(Math.abs(Number(pid))); if (!child) throw new Error("Only an owned inert child may be terminated in this suite.");
    child.kill(signal as NodeJS.Signals); return true as const;
  });
});
afterEach(async () => {
  for (const client of clients.splice(0)) await client.close();
  children.clear(); vi.restoreAllMocks();
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
});
const request = (provider: CliModelClientRequest["provider"] = "claude-cli"): CliModelClientRequest => ({ provider, model: "exact-model", text: "User supplied task", maxOutputTokens: 2048 });
const schema = { type: "object", properties: { text: { type: "string" }, toolCalls: { type: "array" }, complete: { type: "boolean" } }, required: ["text", "toolCalls", "complete"] };
async function fixture(respond: FakeChild["respond"], extra: Partial<CliModelClientOptions> = {}) {
  const root = await mkdtemp(join(tmpdir(), "omni-cli-protocol-")); roots.push(root);
  const launched: FakeChild[] = [], calls: { executable: string; args: readonly string[]; options: object }[] = [];
  const admit = vi.fn<NonNullable<CliModelClientOptions["admit"]>>(async () => undefined), release = vi.fn(), onProcess = vi.fn(() => release);
  const spawn = vi.fn((executable: string, args: readonly string[], options: object) => {
    calls.push({ executable, args, options }); const child = new FakeChild(args, respond, (options as { env: NodeJS.ProcessEnv }).env); launched.push(child); return child as unknown as ChildProcessWithoutNullStreams;
  });
  const client = new CliModelClient({ workingDirectory: join(root, "context"), admit, onProcess,
    spawn, environment: { PATH: "/usr/bin", HOME: root, OPENAI_API_KEY: "not-forwarded-openai", ANTHROPIC_API_KEY: "not-forwarded-claude", NODE_OPTIONS: "not-forwarded-options" }, ...extra });
  clients.push(client); return { client, launched, calls, admit, release, onProcess, spawn };
}
function codexBase(child: FakeChild, message?: Record<string, unknown>): boolean {
  if (!message) return false;
  if (message.method === "initialize") { child.emitJson({ id: message.id, result: {} }); return true; }
  if (message.method === "initialized") return true;
  if (message.method === "account/read") { child.emitJson({ id: message.id, result: { account: { type: "chatgpt", email: "owner@example.invalid" } } }); return true; }
  if (message.method === "thread/start") { child.emitJson({ id: message.id, result: { thread: { id: "owned-thread" } } }); return true; }
  return false;
}
function codexResponse(child: FakeChild, message?: Record<string, unknown>) {
  if (codexBase(child, message) || !message) return;
  if (message.method === "turn/start") {
    const text = (message.params as any)?.outputSchema ? JSON.stringify({ text: "Hello", toolCalls: [], complete: true }) : "Hello";
    child.emitJson({ id: message.id, result: { turn: { id: "owned-turn" } } });
    child.emitJson({ method: "item/agentMessage/delta", params: { threadId: "owned-thread", turnId: "owned-turn", itemId: "message", delta: text } });
    child.emitJson({ method: "item/completed", params: { threadId: "owned-thread", turnId: "owned-turn", item: { id: "message", type: "agentMessage", text } } });
    child.emitJson({ method: "turn/completed", params: { threadId: "owned-thread", turn: { id: "owned-turn", status: "completed" } } });
  }
}
const openCodeRequest = (): CliModelClientRequest => ({ ...request("opencode-cli"), model: "openai/exact-model", localResidentBytes: 768 * 1024 * 1024 });
function openCodePreflight(child: FakeChild): boolean {
  if (child.args.includes("--version")) { child.stdout.write("2.2.6\n"); child.end(); return true; }
  if (child.args[0] === "debug") {
    const directory = child.environment.OPENCODE_CONFIG_DIR!;
    child.emitJson([{ type: "directory", path: directory }, { type: "document", path: join(directory, "opencode.json"), info: openCodeTextOnlyConfig() }]); child.end(); return true;
  }
  return false;
}
function openCodeText(child: FakeChild, text = "Hello from OpenCode", reason = "stop") {
  const sessionID = "open-code-session";
  child.emitJson({ type: "step_start", sessionID, part: { type: "step-start", sessionID } });
  child.emitJson({ type: "text", sessionID, part: { type: "text", sessionID, text } });
  child.emitJson({ type: "step_finish", sessionID, part: { type: "step-finish", sessionID, reason } }); child.end();
}
describe("CLI-owned authentication and permissionless model transport", () => {
  it("snapshots Acceleration once for each generation and preserves exact CLI text and protocol settings", async () => {
    const tape = Buffer.from(JSON.stringify({ type: "stream_event", event: {
      type: "content_block_delta", delta: { type: "text_delta", text: "Déjà 🪁" }
    } }) + "\r\n" + JSON.stringify({ type: "result", subtype: "success", result: "Déjà 🪁 vu", session_id: "same" }), "utf8");
    const readAccelerationEnabled = vi.fn<() => Promise<boolean>>().mockResolvedValueOnce(false).mockResolvedValueOnce(true);
    const f = await fixture(child => {
      const respond = (position: number) => {
        if (position === tape.length) { child.end(); return; }
        child.stdout.write(tape.subarray(position, position + 1));
        setImmediate(() => respond(position + 1));
      };
      respond(0);
    }, { readAccelerationEnabled });
    const off = vi.fn(), on = vi.fn();
    const expected = await f.client.stream(request(), off, new AbortController().signal);
    expect(await f.client.stream(request(), on, new AbortController().signal)).toEqual(expected);
    expect(expected).toEqual({ text: "Déjà 🪁 vu", providerRequestId: "same", finishReason: "complete" });
    expect(on.mock.calls).toEqual(off.mock.calls);
    expect(f.calls[0]?.args).toEqual(f.calls[1]?.args);
    expect(f.launched.map(proc => proc.input)).toEqual([request().text, request().text]);
    expect(readAccelerationEnabled).toHaveBeenCalledTimes(2);
  });

  it("streams Claude text, sends only stdin prompt and disables tools/customizations without a bypass flag", async () => {
    const f = await fixture(child => {
      child.emitJson({ type: "system", subtype: "init", tools: [] });
      child.emitJson({ type: "stream_event", event: { type: "content_block_delta", delta: { type: "text_delta", text: "Hello" } } });
      child.emitJson({ type: "result", subtype: "success", result: "Hello world", session_id: "cli-session" }); child.end();
    });
    const delta = vi.fn(); expect(await f.client.stream(request(), delta, new AbortController().signal)).toEqual({ text: "Hello world", providerRequestId: "cli-session", finishReason: "complete" });
    expect(delta.mock.calls.map(call => call[0])).toEqual(["Hello", " world"]);
    expect(f.launched[0]!.input).toBe(request().text); expect(f.calls[0]!.args).not.toContain(request().text);
    expect(f.calls[0]!.args).toEqual(expect.arrayContaining(["--safe-mode", "--restricted", "--tools", "", "--disallowedTools", "mcp__*", "--permission-prompts", "none"]));
    expect(f.calls[0]!.args.join(" ")).not.toMatch(/dangerously|bypassPermissions/);
    expect(f.calls[0]!.options).toMatchObject({ shell: false, env: { HOME: expect.any(String), CLAUDE_CODE_MAX_OUTPUT_TOKENS: "2048" } });
    expect((f.calls[0]!.options as { env: object }).env).not.toHaveProperty("ANTHROPIC_API_KEY");
    expect((f.calls[0]!.options as { env: object }).env).not.toHaveProperty("OPENAI_API_KEY");
    expect((f.calls[0]!.options as { env: object }).env).not.toHaveProperty("NODE_OPTIONS");
    expect(f.admit).toHaveBeenCalledBefore(f.spawn); expect(f.release).toHaveBeenCalledOnce(); expect(cliModelChildPids()).toEqual([]);
  });
  it("uses Claude's validated structured_output, allowing only its inert StructuredOutput formatter", async () => {
    const output = { text: "Plan", toolCalls: [{ id: "proposal", toolId: "system.time", action: "now", arguments: {} }], complete: false };
    const f = await fixture(child => {
      child.emitJson({ type: "system", subtype: "init", tools: ["StructuredOutput"] });
      child.emitJson({ type: "assistant", message: { content: [{ type: "tool_use", name: "StructuredOutput", input: output }] } });
      child.emitJson({ type: "result", subtype: "success", structured_output: output }); child.end();
    });
    const delta = vi.fn(); expect(JSON.parse((await f.client.stream({ ...request(), outputSchema: schema }, delta, new AbortController().signal)).text)).toEqual(output);
    expect(f.calls[0]!.args).toContain("--json-schema"); expect(delta).toHaveBeenCalledExactlyOnceWith(JSON.stringify(output));
  });
  it("fails closed when a CLI ignores tool disabling or emits a native tool call", async () => {
    for (const event of [{ type: "system", subtype: "init", tools: ["Bash"] },
      { type: "assistant", message: { content: [{ type: "tool_use", name: "Bash", input: { command: "not executed" } }] } }]) {
      const f = await fixture(child => { child.emitJson(event); child.end(); });
      await expect(f.client.stream(request(), vi.fn(), new AbortController().signal)).rejects.toThrow(/native tool/);
    }
  });
  it("reads Claude auth JSON without returning config directories or auth material", async () => {
    const f = await fixture(child => { child.emitJson({ loggedIn: true, authMethod: "claude.ai", email: "owner@example.invalid", configDirectory: "/not-returned", accessToken: "not-returned" }); child.end(); });
    const status = await f.client.status("claude-cli", new AbortController().signal);
    expect(status).toMatchObject({ installed: true, authenticated: true, authMethod: "claude.ai", credentialsOwnedByCli: true });
    expect(JSON.stringify(status)).not.toContain("not-returned"); expect(f.calls[0]!.args).toEqual(["auth", "status"]);
  });
  it("delegates Claude login to the unmodified binary and checks CLI-owned auth afterwards", async () => {
    const f = await fixture(child => { if (child.args.includes("login")) child.end(); else { child.emitJson({ loggedIn: true, authMethod: "claude.ai" }); child.end(); } });
    const progress = vi.fn(); expect(await f.client.login({ provider: "claude-cli" }, progress, new AbortController().signal)).toMatchObject({ authenticated: true });
    expect(f.calls.map(call => call.args)).toEqual([["auth", "login"], ["auth", "status"]]);
    expect(progress.mock.calls.map(call => call[0].state)).toEqual(["starting", "waiting", "complete"]);
  });
  it("uses Codex app-server account/read rather than reading credential files", async () => {
    const f = await fixture(codexBase); const status = await f.client.status("codex-cli", new AbortController().signal);
    expect(status).toMatchObject({ authMethod: "chatgpt", authenticated: true, accountLabel: "owner@example.invalid" });
    expect(f.launched[0]!.requests.map(row => row.method)).toEqual(["initialize", "initialized", "account/read"]);
    expect(f.release).toHaveBeenCalledOnce();
  });
  it("performs Codex device login with sanitized progress and exact completion identity", async () => {
    const f = await fixture((child, message) => {
      if (codexBase(child, message) || !message) return;
      if (message.method === "account/login/start") {
        child.emitJson({ id: message.id, result: { type: "chatgptDeviceCode", loginId: "login-own", verificationUrl: "https://auth.openai.com/codex/device", userCode: "ABCD-1234" } });
        setTimeout(() => child.emitJson({ method: "account/login/completed", params: { loginId: "login-own", success: true } }), 0);
      }
    });
    const progress = vi.fn(); expect(await f.client.login({ provider: "codex-cli", method: "device" }, progress, new AbortController().signal)).toMatchObject({ authenticated: true });
    expect(progress).toHaveBeenCalledWith(expect.objectContaining({ state: "waiting", userCode: "ABCD-1234", verificationUrl: "https://auth.openai.com/codex/device" }));
    expect(f.launched[0]!.requests.find(row => row.method === "account/login/start")?.params).toEqual({ type: "chatgptDeviceCode" });
  });
  it("cancels Codex's exact login and closes only its owned process", async () => {
    const f = await fixture((child, message) => {
      if (codexBase(child, message) || !message) return;
      if (message.method === "account/login/start") child.emitJson({ id: message.id, result: { loginId: "login-own", authUrl: "https://chatgpt.com/auth/authorize" } });
    });
    const controller = new AbortController();
    await expect(f.client.login({ provider: "codex-cli" }, value => { if (value.state === "waiting") controller.abort(new Error("User cancelled")); }, controller.signal)).rejects.toThrow(/User cancelled/);
    expect(f.launched[0]!.requests.some(row => row.method === "account/login/cancel" && (row.params as any).loginId === "login-own")).toBe(true);
    expect(f.launched[0]!.ended).toBe(true); expect(f.release).toHaveBeenCalledOnce(); expect(cliModelChildPids()).toEqual([]);
  });
  it("streams Codex text through ephemeral restricted threads and never substitutes the model", async () => {
    const f = await fixture(codexResponse), delta = vi.fn();
    expect(await f.client.stream(request("codex-cli"), delta, new AbortController().signal)).toEqual({ text: "Hello", providerRequestId: "owned-turn", finishReason: "complete" });
    expect(delta).toHaveBeenCalledExactlyOnceWith("Hello");
    const calls = f.launched[0]!.requests, thread = calls.find(row => row.method === "thread/start")!.params as Record<string, unknown>;
    expect(thread).toMatchObject({ model: "exact-model", ephemeral: true, sandbox: "read-only", allowProviderModelFallback: false, environments: [], selectedCapabilityRoots: [] });
    expect(calls.find(row => row.method === "turn/start")!.params).toMatchObject({ sandboxPolicy: { type: "readOnly", access: { type: "restricted", includePlatformDefaults: false } } });
    expect(f.calls[0]!.args).toEqual(expect.arrayContaining(['features.shell_tool=false', 'features.hooks=false', 'features.apps=false', 'mcp_servers={}']));
  });
  it("passes the explicit response schema to Codex without routing proposed tools itself", async () => {
    const f = await fixture(codexResponse); await f.client.stream({ ...request("codex-cli"), outputSchema: schema }, vi.fn(), new AbortController().signal);
    expect(f.launched[0]!.requests.find(row => row.method === "turn/start")!.params).toMatchObject({ outputSchema: schema });
  });
  it("reconciles separate Codex message items and excludes commentary from structured proposals", async () => {
    const output = { text: "Final", toolCalls: [], complete: true };
    const f = await fixture((child, message) => {
      if (codexBase(child, message) || !message || message.method !== "turn/start") return;
      child.emitJson({ id: message.id, result: { turn: { id: "owned-turn" } } });
      child.emitJson({ method: "item/completed", params: { threadId: "owned-thread", item: { id: "comment", type: "agentMessage", phase: "commentary", text: "Thinking aloud" } } });
      child.emitJson({ method: "item/agentMessage/delta", params: { threadId: "owned-thread", itemId: "final", delta: JSON.stringify(output).slice(0, 6) } });
      child.emitJson({ method: "item/completed", params: { threadId: "owned-thread", item: { id: "final", type: "agentMessage", phase: "final_answer", text: JSON.stringify(output) } } });
      child.emitJson({ method: "turn/completed", params: { threadId: "owned-thread", turn: { status: "completed" } } });
    });
    const delta = vi.fn(), result = await f.client.stream({ ...request("codex-cli"), outputSchema: schema }, delta, new AbortController().signal);
    expect(JSON.parse(result.text)).toEqual(output); expect(delta).toHaveBeenCalledExactlyOnceWith(JSON.stringify(output));
  });
  it("refuses Codex native tool requests rather than approving them", async () => {
    const f = await fixture((child, message) => {
      if (codexBase(child, message) || !message) return;
      if (message.method === "turn/start") { child.emitJson({ id: message.id, result: { turn: { id: "own-turn" } } }); child.emitJson({ id: 900, method: "item/commandExecution/requestApproval", params: { command: "not executed" } }); }
    });
    await expect(f.client.stream(request("codex-cli"), vi.fn(), new AbortController().signal)).rejects.toThrow(/native action/);
    expect(f.launched[0]!.requests).toContainEqual({ id: 900, result: { decision: "decline" } });
  });
  it("does not hang when Codex exits after acknowledging a turn but before completing it", async () => {
    const f = await fixture((child, message) => { if (codexBase(child, message) || !message) return; if (message.method === "turn/start") { child.emitJson({ id: message.id, result: { turn: { id: "own" } } }); child.end(); } });
    await expect(f.client.stream(request("codex-cli"), vi.fn(), new AbortController().signal)).rejects.toThrow(/closed before completing/);
  });
  it("requires admission and forbids credential replay, arbitrary command strings and unsupported login flows", async () => {
    const f = await fixture(() => {}, { admit: undefined });
    await expect(f.client.status("claude-cli", new AbortController().signal)).rejects.toThrow(/admission/); expect(f.spawn).not.toHaveBeenCalled();
    await expect(f.client.stream({ ...request(), credential: "not accepted" } as any, vi.fn(), new AbortController().signal)).rejects.toThrow(/never accept/);
    await expect(f.client.status("claude-cli", new AbortController().signal, "claude --arbitrary-shell")).rejects.toThrow(/without shell arguments/);
    await expect(f.client.login({ provider: "claude-cli", method: "device" }, vi.fn(), new AbortController().signal)).rejects.toThrow(/own browser flow/);
  });
  it("cancels during resource admission without spawning later", async () => {
    let finish!: () => void;
    const f = await fixture(() => {}, { admit: () => new Promise<void>(yes => { finish = yes; }) });
    const controller = new AbortController(), pending = f.client.status("codex-cli", controller.signal);
    controller.abort(new Error("Stopped before spawn")); await expect(pending).rejects.toThrow(/Stopped before spawn/); finish();
    await Promise.resolve(); expect(f.spawn).not.toHaveBeenCalled();
  });
  it("reports missing installed CLIs without exposing launch errors or private paths", async () => {
    const f = await fixture(() => {});
    f.spawn.mockImplementation((command, args) => {
      const child = new FakeChild(args, () => {});
      queueMicrotask(() => { child.emit("error", Object.assign(new Error("/private/credential-path"), { code: "ENOENT" })); child.end(1); });
      return child as unknown as ChildProcessWithoutNullStreams;
    });
    for (const provider of ["claude-cli", "codex-cli"] as const) {
      const result = await f.client.status(provider, new AbortController().signal);
      expect(result).toMatchObject({ installed: false, authenticated: false, authMethod: "none" });
      expect(result.detail).not.toContain("credential-path");
    }
  });
  it("refuses a forged authentication URL before reporting it to the UI", async () => {
    const f = await fixture((child, message) => {
      if (codexBase(child, message) || !message) return;
      if (message.method === "account/login/start") child.emitJson({ id: message.id, result: { loginId: "own", authUrl: "https://evil.invalid/collect" } });
    });
    const progress = vi.fn();
    await expect(f.client.login({ provider: "codex-cli" }, progress, new AbortController().signal)).rejects.toThrow(/unsupported sign-in address/);
    expect(JSON.stringify(progress.mock.calls)).not.toContain("evil.invalid");
  });
  it("stops a CLI even when the consuming delta handler is still pending", async () => {
    const f = await fixture(codexResponse), controller = new AbortController();
    const receiving = f.client.stream(request("codex-cli"), () => {
      controller.abort(new Error("Stopped during display")); return new Promise<void>(() => {});
    }, controller.signal);
    await expect(receiving).rejects.toThrow(/Stopped during display/);
    expect(f.release).toHaveBeenCalledOnce(); expect(cliModelChildPids()).toEqual([]);
  });
  it("supports OpenCode only after version and exact isolated source proof, using the normal admitted private CLI lifecycle", async () => {
    const f = await fixture(child => { if (!openCodePreflight(child)) openCodeText(child); });
    const delta = vi.fn(), result = await f.client.stream(openCodeRequest(), delta, new AbortController().signal);
    expect(result).toEqual({ text: "Hello from OpenCode", providerRequestId: "open-code-session", finishReason: "complete" });
    expect(f.calls.map(call => call.args[0])).toEqual(["--version", "debug", "run"]);
    expect(f.calls[2]!.executable).toBe(process.platform === "win32" ? "opencode.exe" : "opencode");
    expect(f.calls[2]!.args).toEqual(["run", "--standalone", "--format", "json", "--archived", "--agent", "omni-connection", "--model", "openai/exact-model"]);
    expect(f.calls[2]!.args.join(" ")).not.toMatch(/--auto|--server|--continue|bypass|dangerously/);
    expect(f.calls[2]!.options).toMatchObject({ shell: false, env: { HOME: expect.any(String), OPENCODE_CONFIG_PROJECT_DISABLE: "1", OPENCODE_DISABLE_CLAUDE_CODE: "1", OPENCODE_CLI_CONFIG_CONTENT: '{"plugins":["-*"]}' } });
    const env = (f.calls[2]!.options as { env: NodeJS.ProcessEnv }).env, config = JSON.parse(env.OPENCODE_CONFIG_CONTENT!);
    expect(config.permissions).toEqual([{ action: "*", resource: "*", effect: "deny" }]);
    expect(config.agents["omni-connection"].permissions).toEqual(config.permissions);
    expect(config.plugins).toEqual(["-*", "opencode.provider.*"]); expect(config.policies).toContainEqual({ action: "tool.use", resource: "*", effect: "deny" });
    expect(f.admit).toHaveBeenCalledTimes(3); expect(f.admit.mock.calls[2]![0]).toMatchObject({ provider: "opencode-cli", purpose: "generation", estimatedRamBytes: 768 * 1024 * 1024 });
    expect(f.release).toHaveBeenCalledTimes(3); expect(delta).toHaveBeenCalledExactlyOnceWith("Hello from OpenCode");
  });
  it("returns only OpenCode sign-in metadata and uses an honest terminal login instruction", async () => {
    const f = await fixture(child => {
      if (openCodePreflight(child)) return;
      child.emitJson([{ id: "openai", name: "OpenAI", connections: [{ type: "credential", label: "personal", accessToken: "not-returned" }], secret: "not-returned" }]); child.end();
    });
    const result = await f.client.status("opencode-cli", new AbortController().signal);
    expect(result).toMatchObject({ installed: true, authenticated: true, authMethod: "other", accountLabel: "OpenAI", credentialsOwnedByCli: true });
    expect(JSON.stringify(result)).not.toContain("not-returned");
    expect(f.calls[2]!.args).toEqual(["auth", "list", "--standalone", "--format", "json"]);
    const before = f.calls.length;
    await expect(f.client.login({ provider: "opencode-cli" }, vi.fn(), new AbortController().signal)).rejects.toThrow(/opencode auth login/);
    expect(f.calls).toHaveLength(before);
  });
  it.each(["1.18.31", "2.0.0", "2.2.5", "2.2.6-dev", "3.0.0", "unknown", "2.9007199254740992.0", "2.2.9007199254740992"])("refuses unsupported OpenCode version %s before any model prompt", async version => {
    const f = await fixture(child => { child.stdout.write(version + "\n"); child.end(); });
    await expect(f.client.stream(openCodeRequest(), vi.fn(), new AbortController().signal)).rejects.toThrow(/requires official OpenCode/);
    expect(f.calls).toHaveLength(1); expect(f.calls.some(call => call.args[0] === "run")).toBe(false);
    expect(() => requireOpenCodeVersion(version)).toThrow();
  });
  it("refuses managed, Console, external plugin or weakened OpenCode configuration before starting a model", async () => {
    for (const mode of ["foreign", "plugins", "permission", "missing"] as const) {
      const f = await fixture(child => {
        if (child.args.includes("--version")) { child.stdout.write("2.2.6\n"); child.end(); return; }
        const directory = child.environment.OPENCODE_CONFIG_DIR!, config = openCodeTextOnlyConfig();
        if (mode === "plugins") config.plugins = ["untrusted-plugin"];
        if (mode === "permission") config.permissions = [{ action: "*", resource: "*", effect: "allow" }];
        const rows = mode === "missing" ? [{ type: "directory", path: directory }] : [{ type: "document", path: join(directory, "opencode.json"), info: config }];
        if (mode === "foreign") rows.push({ type: "document", path: "/etc/opencode/opencode.json", info: {} });
        child.emitJson(rows); child.end();
      });
      await expect(f.client.stream(openCodeRequest(), vi.fn(), new AbortController().signal)).rejects.toThrow(/configuration|no-tools/);
      expect(f.calls.some(call => call.args[0] === "run")).toBe(false);
    }
  });
  it("withholds OpenCode JSON proposals until successful completion and validates the host response schema", async () => {
    const output = { text: "Clock requested", toolCalls: [{ id: "proposal", toolId: "system.time", action: "now", arguments: {} }], complete: false };
    const f = await fixture(child => { if (!openCodePreflight(child)) openCodeText(child, JSON.stringify(output)); });
    const delta = vi.fn(), result = await f.client.stream({ ...openCodeRequest(), outputSchema: schema }, delta, new AbortController().signal);
    expect(JSON.parse(result.text)).toEqual(output); expect(delta).toHaveBeenCalledExactlyOnceWith(JSON.stringify(output));
    expect(f.calls[2]!.args).not.toContain("--json-schema"); expect(f.launched[2]!.input).toContain("Return only one JSON object matching this schema");
    const invalid = await fixture(child => { if (!openCodePreflight(child)) openCodeText(child, '{"unexpected":true}'); });
    const rejected = vi.fn(); await expect(invalid.client.stream({ ...openCodeRequest(), outputSchema: schema }, rejected, new AbortController().signal)).rejects.toThrow(/did not match/);
    expect(rejected).not.toHaveBeenCalled();
  });
  it.each(["tool_use", "background_wait", "error", "unknown_event"])("rejects OpenCode %s events without promoting a partial JSON proposal", async type => {
    const f = await fixture(child => {
      if (openCodePreflight(child)) return;
      child.emitJson({ type: "text", sessionID: "one", part: { type: "text", sessionID: "one", text: '{"text":"partial"}' } });
      child.emitJson({ type, sessionID: "one" }); child.end();
    });
    const delta = vi.fn(); await expect(f.client.stream({ ...openCodeRequest(), outputSchema: schema }, delta, new AbortController().signal)).rejects.toThrow();
    expect(delta).not.toHaveBeenCalled(); expect(cliModelChildPids()).toEqual([]);
  });
  it.each(["length", "tool-calls", "content-filter"])("rejects OpenCode partial/refused finish %s", async reason => {
    const f = await fixture(child => { if (!openCodePreflight(child)) openCodeText(child, '{}', reason); });
    const delta = vi.fn(); await expect(f.client.stream({ ...openCodeRequest(), outputSchema: schema }, delta, new AbortController().signal)).rejects.toThrow(/partial, refused or tool-calling/);
    expect(delta).not.toHaveBeenCalled();
  });
  it("does not assume unknown OpenCode local model weights use zero RAM and joins parallel profile creation", async () => {
    const f = await fixture(child => { if (!openCodePreflight(child)) openCodeText(child); });
    await expect(f.client.stream({ ...openCodeRequest(), localResidentBytes: undefined }, vi.fn(), new AbortController().signal)).rejects.toThrow(/total resident-memory reservation/);
    expect(f.spawn).not.toHaveBeenCalled();
    const results = await Promise.all([f.client.stream(openCodeRequest(), vi.fn(), new AbortController().signal), f.client.stream(openCodeRequest(), vi.fn(), new AbortController().signal)]);
    expect(results).toHaveLength(2); expect(f.calls.filter(call => call.args[0] === "run")).toHaveLength(2);
  });
  it.each(["text", "step_start", "retry", "reasoning"])("requires a new terminal ACK after OpenCode post-completion %s", async type => {
    const f = await fixture(child => {
      if (openCodePreflight(child)) return;
      const sessionID = "one";
      child.emitJson({ type: "text", sessionID, part: { type: "text", sessionID, text: JSON.stringify({ text: "answer", toolCalls: [], complete: true }) } });
      child.emitJson({ type: "step_finish", sessionID, part: { type: "step-finish", sessionID, reason: "stop" } });
      child.emitJson({ type, sessionID, part: { type, sessionID, text: " " } }); child.end();
    });
    const delta = vi.fn(); await expect(f.client.stream({ ...openCodeRequest(), outputSchema: schema }, delta, new AbortController().signal)).rejects.toThrow(/without an acknowledged successful completion/);
    expect(delta).not.toHaveBeenCalled();
  });
  it("always reserves the CLI process minimum when zero declares remote model residency", async () => {
    const openCode = await fixture(child => { if (!openCodePreflight(child)) openCodeText(child); });
    await openCode.client.stream({ ...openCodeRequest(), localResidentBytes: 0 }, vi.fn(), new AbortController().signal);
    for (const [admission] of openCode.admit.mock.calls) expect(admission.estimatedRamBytes).toBe(512 * 1024 * 1024);
    const claude = await fixture(child => { child.emitJson({ type: "result", subtype: "success", result: "answer" }); child.end(); });
    await claude.client.stream({ ...request(), localResidentBytes: 0 }, vi.fn(), new AbortController().signal);
    expect(claude.admit.mock.calls[0]![0].estimatedRamBytes).toBe(512 * 1024 * 1024);
    const invalid = await fixture(() => {});
    for (const localResidentBytes of [-1, 1.5, Number.NaN]) await expect(invalid.client.stream({ ...request(), localResidentBytes }, vi.fn(), new AbortController().signal)).rejects.toThrow(/nonnegative/);
    expect(invalid.spawn).not.toHaveBeenCalled();
  });
  it("refuses known machine-managed config before native startup rather than loading it for proof", async () => {
    const present = vi.fn(async () => ({}));
    await expect(requireOpenCodeNoManagedConfig(["/machine-policy"], present)).rejects.toThrow(/may autoload code before preflight/);
    const absent = vi.fn(async () => { throw Object.assign(new Error("absent"), { code: "ENOENT" }); });
    await expect(requireOpenCodeNoManagedConfig(["/machine-policy"], absent)).resolves.toBeUndefined();
  });
});
