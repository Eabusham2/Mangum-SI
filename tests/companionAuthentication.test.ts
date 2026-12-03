import { expect, it } from "vitest";
import { CompanionAuthentication, type CompanionAuthenticationHost } from "../src/main/companionAuthentication";
import type { CliModelAuthStatus } from "../src/shared/cliModels";

it("binds provider sign-in to its reviewed device and cancels when that pairing ends", async () => {
  let loginSignal: AbortSignal | undefined;
  const authentication = new CompanionAuthentication({ cli: {
    login: async (_request: Parameters<CompanionAuthenticationHost["cli"]["login"]>[0],
      progress: Parameters<CompanionAuthenticationHost["cli"]["login"]>[1], signal: AbortSignal) => {
      loginSignal = signal;
      progress({ provider: "codex-cli", state: "starting", message: "Owned fixture sign-in" });
      return new Promise<CliModelAuthStatus>((_resolve, reject) => signal.addEventListener("abort", () => reject(signal.reason), { once: true }));
    }
  } } as unknown as CompanionAuthenticationHost);
  const pairing = new AbortController();
  const job = authentication.start({ brainId: "brain", deviceId: "phone", provider: "codex-cli" },
    { signal: pairing.signal, assertCurrent: () => undefined });
  await expect(authentication.status(job.id, "brain", "another-phone")).rejects.toThrow(/belong/);
  pairing.abort();
  expect(loginSignal?.aborted).toBe(true);
  await expect(authentication.status(job.id, "brain", "phone")).rejects.toThrow();
  authentication.dispose();
});

it("relays an MCP callback only to the current source-owned provider flow", async () => {
  const callbacks: unknown[][] = [];
  const authentication = new CompanionAuthentication({ google: {
    beginCompanionMcpOAuthRelay: async (...args: Parameters<CompanionAuthenticationHost["google"]["beginCompanionMcpOAuthRelay"]>) => {
      const [_brain, _server, _revision, guard, onUrl] = args;
      guard.assertCurrent(); onUrl("https://provider.example/authorize?state=owned");
      return { state: "authorizing", flowId: "source-flow" };
    },
    companionMcpOAuthRelayStatus: async () => ({ state: callbacks.length ? "authorized" : "authorizing", flowId: "source-flow" }),
    completeCompanionMcpOAuthRelay: async (...args: Parameters<CompanionAuthenticationHost["google"]["completeCompanionMcpOAuthRelay"]>) => { callbacks.push(args); },
    cancelCompanionMcpOAuthRelay: () => true
  } } as unknown as CompanionAuthenticationHost);
  const job = authentication.start({ brainId: "brain", deviceId: "phone", provider: "mcp-oauth", serverId: "server", revision: "a".repeat(64) },
    { signal: new AbortController().signal, assertCurrent: () => undefined });
  await Promise.resolve();
  await expect(authentication.complete(job.id, "brain", "another-phone", "http://127.0.0.1/callback?state=owned")).rejects.toThrow(/belong/);
  expect(callbacks).toEqual([]);
  const result = await authentication.complete(job.id, "brain", "phone", "http://127.0.0.1/callback?state=owned");
  expect(result.state).toBe("complete");
  expect(callbacks).toEqual([["server", "source-flow", "http://127.0.0.1/callback?state=owned"]]);
  authentication.dispose();
});
