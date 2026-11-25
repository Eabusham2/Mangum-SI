/** Metadata-only fixtures. No remote handshake, account link, worker or tool call. */
import { describe, expect, it, vi } from "vitest";
import { availableConnectionId, checkedConnectedAppRegistry, connectedAppCapabilities, connectedAppStatus, observeConnectedAppRegistry } from "../src/renderer/src/connectedAppPresentation";
import type { McpRegistrySummary, McpServerSummary, OmniApi } from "../src/shared/types";
import type { McpCapabilityEvent } from "../src/shared/mcpCapabilities";

const server: McpServerSummary = { brainId: "one", id: "service", registryId: "service", label: "Service", transport: "http",
  endpoint: "https://fixture.invalid/mcp", connected: false, tools: [], credentialConfigured: false, scope: "all", globallyEnabled: true,
  defaultEnabled: true, accessOverride: "inherit", effectiveEnabled: true };
const registry = (patch: Partial<McpServerSummary> = {}): McpRegistrySummary => ({ enabled: true, instanceEnabled: true, servers: [{ ...server, ...patch }] });
const settle = async () => { for (let index = 0; index < 6; index++) await Promise.resolve(); };
function deferred<T>() { let resolve!: (value: T) => void; const promise = new Promise<T>(done => { resolve = done; }); return { promise, resolve }; }

describe("actual connected-app status", () => {
  it("separates account linking, credentials, transport availability and access Off", () => {
    expect(connectedAppStatus(server)).toBe("Not connected");
    expect(connectedAppStatus({ ...server, credentialConfigured: true })).toBe("Credentials saved · not connected");
    expect(connectedAppStatus({ ...server, authentication: { state: "authorized" } })).toBe("Account linked · reconnect needed");
    expect(connectedAppStatus({ ...server, connected: true, authentication: { state: "authorized" } })).toBe("Connected · account linked");
    expect(connectedAppStatus({ ...server, connected: true })).toBe("Connected");
    expect(connectedAppStatus({ ...server, connected: true, effectiveEnabled: false })).toBe("Off");
    expect(connectedAppStatus({ ...server, authentication: { state: "required" } })).toBe("Account sign-in needed");
    expect(connectedAppStatus({ ...server, authentication: { state: "authorizing" } })).toBe("Waiting for account sign-in");
  });
  it("shows only negotiated named feature groups, never a preset promise or prototype field", () => {
    expect(connectedAppCapabilities({ ...server, capabilities: { tools: {}, resources: { subscribe: true }, prompts: {}, invented: {}, constructor: {}, logging: null } })).toEqual(["Tools", "Files and resources", "Prompts"]);
    expect(connectedAppCapabilities(server)).toEqual([]);
  });
  it("fixes a unique reviewed draft ID before its first submit and rejects foreign owner status", () => {
    expect(availableConnectionId("github", [])).toBe("github");
    expect(availableConnectionId("github", [{ id: "github" }, { id: "github-2" }])).toBe("github-3");
    expect(checkedConnectedAppRegistry("one", registry())).toEqual(registry());
    expect(() => checkedConnectedAppRegistry("two", registry())).toThrow(/different or invalid/);
    expect(() => checkedConnectedAppRegistry("one", { ...registry(), servers: [server, server] })).toThrow(/different or invalid/);
  });
});

describe("source-owned capability event refresh", () => {
  it("coalesces events, ignores another instance, and publishes only the newest metadata read", async () => {
    const initial = deferred<McpRegistrySummary>(); let listener!: (event: McpCapabilityEvent) => void;
    const unsubscribe = vi.fn(), received = vi.fn(), failure = vi.fn();
    const api = { registry: vi.fn().mockReturnValueOnce(initial.promise).mockResolvedValue(registry({ connected: true })),
      onCapabilityEvent: vi.fn(handler => { listener = handler; return unsubscribe; }) } as unknown as Pick<OmniApi["mcp"], "registry" | "onCapabilityEvent">;
    const observer = observeConnectedAppRegistry("one", api, received, failure);
    const event = { brainId: "two", serverId: "service", revision: 1, observedAt: new Date().toISOString(), kind: "tools-list-changed" as const };
    listener(event); expect(api.registry).toHaveBeenCalledTimes(1);
    for (let index = 0; index < 20; index++) listener({ ...event, brainId: "one", revision: index + 1 });
    expect(api.registry).toHaveBeenCalledTimes(1);
    initial.resolve(registry()); await settle();
    expect(api.registry).toHaveBeenCalledTimes(2); expect(received).toHaveBeenCalledOnce();
    expect(received).toHaveBeenLastCalledWith(registry({ connected: true })); expect(failure).not.toHaveBeenCalled();
    observer.close(); expect(unsubscribe).toHaveBeenCalledOnce();
    listener({ ...event, brainId: "one" }); await observer.refresh(); expect(api.registry).toHaveBeenCalledTimes(2);
  });
  it("fences unmounted replies and surfaces invalid owner metadata without rebinding it", async () => {
    const pending = deferred<McpRegistrySummary>(), received = vi.fn(), failure = vi.fn(), unsubscribe = vi.fn();
    const api = { registry: vi.fn(() => pending.promise), onCapabilityEvent: vi.fn(() => unsubscribe) } as never;
    const observer = observeConnectedAppRegistry("one", api, received, failure); observer.close();
    pending.resolve(registry({ brainId: "foreign" })); await settle();
    expect(received).not.toHaveBeenCalled(); expect(failure).not.toHaveBeenCalled();
    const invalid = observeConnectedAppRegistry("one", { registry: vi.fn(async () => registry({ brainId: "foreign" })), onCapabilityEvent: vi.fn(() => () => {}) }, received, failure);
    await settle(); expect(received).not.toHaveBeenCalled(); expect(failure).toHaveBeenCalledWith(expect.objectContaining({ message: expect.stringContaining("different or invalid") })); invalid.close();
  });
});
