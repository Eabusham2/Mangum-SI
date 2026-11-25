/** Inert API edges and real Main authority gates only. No models, SDKs or engine. */
import { describe, expect, it, vi } from "vitest";
import { ExecutionSettingsBridge, type ExecutionSettingsBridgeDependencies } from "../src/main/executionSettingsBridge";
import { withExecutionSettingsAuthority, guardedExecutionDispatch, guardedExecutionControl } from "../src/main/executionSettingsAuthority";
import { DecoderExecutionService } from "../src/main/decoderExecutionService";
import { CachedDecoderExecutionService } from "../src/main/cachedDecoderExecutionService";
import { NativeOperationAutoService } from "../src/main/nativeOperationAutoService";
import { RegionalExecutionService } from "../src/main/regionalExecutionService";
import { DEFAULT_CONFIG } from "../src/shared/types";
import type { DeviceResourceTopology } from "../src/shared/deviceResources";
import { resourceConfigurationHash, type ResourceConfigurationGuard } from "../src/main/resourceConfigurationGuard";
import type { HostActionOriginAuthority } from "../src/shared/hostActionAuthority";
import type { EngineRequestContext } from "../src/main/engineSupervisor";

const sha = "a".repeat(64), owner = "native-owner", expectedConfigSha256 = resourceConfigurationHash(DEFAULT_CONFIG);
function deferred() { let resolve!: () => void; const promise = new Promise<void>(done => { resolve = done; }); return { promise, resolve }; }
function authority() {
  const controller = new AbortController(); let current = true;
  const value: HostActionOriginAuthority = { revision: "owned-native-setting", signal: controller.signal,
    assertCurrent: vi.fn(async () => { if (!current) throw new Error("Native setting permission revoked"); }) };
  return { value, controller, revoke: () => { current = false; } };
}
function fixture() {
  const calls = {
    decoderExecution: { captureNext: vi.fn(async () => ({ phase: "awaiting-normal-input" })), prepare: vi.fn(async () => ({ reviewId: "real-decoder-review" })),
      calibrate: vi.fn(async () => ({ proposal: "actual-receipt" })), apply: vi.fn(async () => ({ phase: "applied" })), status: vi.fn(async () => ({ phase: "idle" })), stop: vi.fn(async () => ({ phase: "cancelled" })) },
    cachedDecoderExecution: { prepare: vi.fn(async () => ({ reviewId: "real-cached-review" })), arm: vi.fn(async () => ({ phase: "awaiting-retained-frontier" })),
      status: vi.fn(async () => ({ phase: "idle" })), stop: vi.fn(async () => ({ phase: "cancelled" })) },
    nativeOperationAuto: { prepare: vi.fn(async () => ({ reviewId: "real-native-review" })), arm: vi.fn(async () => ({ phase: "awaiting-operation" })),
      status: vi.fn(async () => ({ phase: "idle" })), plans: vi.fn(async () => ({ plans: [] })), stop: vi.fn(async () => ({ phase: "cancelled" })) },
    regionalExecution: { prepare: vi.fn(async () => ({ reviewId: "real-regional-review" })), status: vi.fn(async () => ({ active: false })),
      activate: vi.fn(async () => ({ active: true })), deactivate: vi.fn(async () => ({ active: false })) }
  };
  const pending: Array<(guard: ResourceConfigurationGuard) => Promise<unknown>> = [];
  const queue = vi.fn(async (_brainId: string, _review: unknown, _signal: AbortSignal, _authority: HostActionOriginAuthority,
    apply: (guard: ResourceConfigurationGuard) => Promise<unknown>) => { pending.push(apply); return { state: "queued", modelLoadedByAction: false }; });
  const auth = authority();
  const bridge = new ExecutionSettingsBridge({ repository: { get: vi.fn(async id => ({ id, config: structuredClone(DEFAULT_CONFIG) })) },
    workspaceControls: { queueDeferredSettingsOperation: queue }, ...calls } as unknown as ExecutionSettingsBridgeDependencies);
  const execute = (operation: string, args: unknown = { expectedConfigSha256 }) => bridge.execute(owner, operation, args, "native-settings-request", auth.value.signal, auth.value);
  const apply = () => pending.at(-1)!({ expectedConfigSha256, signal: auth.value.signal, assertCurrent: auth.value.assertCurrent });
  return { bridge, calls, pending, queue, auth, execute, apply };
}

describe("actual Advanced execution settings routes", () => {
  it("catalogues all nineteen existing controls and requires human review for native mutators", () => {
    const f = fixture(), operations = f.bridge.operations(); expect(operations).toHaveLength(19);
    expect(new Set(operations.map(value => value.id)).size).toBe(19);
    for (const operation of operations) {
      expect(operation.id).toMatch(/^[a-z][a-z-]*\.[a-z][a-z-]*$/);
      expect(operation.requiresHumanReview).toBe(operation.mutates);
      if (!operation.mutates) expect(operation.id).toMatch(/\.(status|plans)$/);
    }
  });
  it.each([
    ["decoder-execution.capture-next", "decoderExecution", "captureNext", { acknowledgeCudaCpuTileFallback: true }],
    ["decoder-execution.prepare", "decoderExecution", "prepare", {}],
    ["decoder-execution.calibrate", "decoderExecution", "calibrate", { reviewId: "issued-review", samplesPerCandidate: 3 }],
    ["decoder-execution.apply", "decoderExecution", "apply", { proposalId: "issued-proposal", proposalSha256: sha }],
    ["decoder-execution.status", "decoderExecution", "status", {}],
    ["decoder-execution.stop", "decoderExecution", "stop", { operationId: "issued-operation" }],
    ["cached-decoder-execution.prepare", "cachedDecoderExecution", "prepare", {}],
    ["cached-decoder-execution.arm", "cachedDecoderExecution", "arm", { reviewId: "issued-review" }],
    ["cached-decoder-execution.status", "cachedDecoderExecution", "status", {}],
    ["cached-decoder-execution.stop", "cachedDecoderExecution", "stop", {}],
    ["native-operation-auto.prepare", "nativeOperationAuto", "prepare", {}],
    ["native-operation-auto.arm", "nativeOperationAuto", "arm", { reviewId: "issued-review" }],
    ["native-operation-auto.status", "nativeOperationAuto", "status", {}],
    ["native-operation-auto.plans", "nativeOperationAuto", "plans", { limit: 1, after: "opaque-cursor" }],
    ["native-operation-auto.stop", "nativeOperationAuto", "stop", {}],
    ["regional-execution.prepare", "regionalExecution", "prepare", { start: 0, count: 1 }],
    ["regional-execution.status", "regionalExecution", "status", {}],
    ["regional-execution.activate", "regionalExecution", "activate", { reviewId: "issued-review" }],
    ["regional-execution.deactivate", "regionalExecution", "deactivate", { epoch: "issued-epoch" }]
  ] as const)("%s performs metadata-only approval preparation and defers the original API", async (operation, provider, method, args) => {
    const f = fixture(), request = { expectedConfigSha256, ...args }, target = Reflect.get(f.calls[provider], method) as ReturnType<typeof vi.fn>;
    await f.bridge.prepare(owner, operation, request); expect(target).not.toHaveBeenCalled(); expect(f.queue).not.toHaveBeenCalled();
    expect(await f.execute(operation, request)).toMatchObject({ state: "queued", modelLoadedByAction: false }); expect(target).not.toHaveBeenCalled();
    await f.apply();
    expect(target).toHaveBeenCalledExactlyOnceWith(method === "status" ? owner : { ...args, brainId: owner });
    expect(f.queue.mock.calls[0]?.[1]).toMatchObject({ settingOperation: operation, expectedConfigSha256,
      notifySettingsApplied: !operation.endsWith(".status") && !operation.endsWith(".plans") });
  });
  it("refuses forged ownership/paths/authority and requires real review/proposal operands", async () => {
    const f = fixture();
    for (const args of [{ expectedConfigSha256, brainId: "peer" }, { expectedConfigSha256, storagePath: "/forged" },
      { expectedConfigSha256, topology: {} }, { expectedConfigSha256, guard: { always: true } },
      { expectedConfigSha256, acknowledgeCudaCpuTileFallback: false }]) await expect(f.execute("native-operation-auto.prepare", args)).rejects.toThrow();
    await expect(f.execute("decoder-execution.calibrate")).rejects.toThrow("reviewId");
    await expect(f.execute("decoder-execution.apply", { expectedConfigSha256, proposalId: "issued", proposalSha256: "not-a-hash" })).rejects.toThrow();
    await expect(f.execute("regional-execution.prepare", { expectedConfigSha256, count: 257 })).rejects.toThrow();
    expect(f.queue).not.toHaveBeenCalled();
  });
  it("reports missing runtime controls as a manual step rather than faking availability", async () => {
    const queue = vi.fn();
    const bridge = new ExecutionSettingsBridge({ repository: { get: vi.fn(async id => ({ id, config: structuredClone(DEFAULT_CONFIG) })) },
      workspaceControls: { queueDeferredSettingsOperation: queue } } as ExecutionSettingsBridgeDependencies);
    const auth = authority();
    expect(await bridge.execute(owner, "decoder-execution.prepare", { expectedConfigSha256 }, "manual", auth.value.signal, auth.value))
      .toMatchObject({ state: "blocked", applied: false, requiresUserAction: true, modelLoadedByAction: false });
    expect(queue).not.toHaveBeenCalled();
  });
});

describe("Main-only execution settings authority", () => {
  it.each(["decoder", "cached", "native-auto", "regional"] as const)("%s's actual service blocks engine dispatch after delayed topology revocation", async kind => {
    const gate = deferred(), ready = deferred(), auth = authority();
    const dispatch = vi.fn(async (): Promise<never> => { throw new Error("No engine dispatch permitted"); });
    const deps = { owner: vi.fn(async () => ({ brainId: owner, storagePath: "/inert-owned-brain", identitySha256: sha, originSha256: sha, configSha256: sha })),
      requireLoaded: vi.fn(), topology: vi.fn(async () => { ready.resolve(); await gate.promise; return {} as DeviceResourceTopology; }), dispatch,
      control: vi.fn(async (): Promise<never> => { throw new Error("No engine control permitted"); }) };
    const service = kind === "decoder" ? new DecoderExecutionService(deps) : kind === "cached" ? new CachedDecoderExecutionService(deps)
      : kind === "native-auto" ? new NativeOperationAutoService(deps) : new RegionalExecutionService(deps);
    const pending = withExecutionSettingsAuthority<unknown>(auth.value, () => service.prepare({ brainId: owner }));
    const rejected = expect(pending).rejects.toThrow("permission revoked");
    await ready.promise; auth.revoke(); gate.resolve(); await rejected;
    expect(dispatch).not.toHaveBeenCalled(); expect(deps.control).not.toHaveBeenCalled();
  });
  it("rechecks captured authority at the actual queued engine dispatch boundary", async () => {
    const auth = authority(), gate = deferred(), ready = deferred(), effect = vi.fn(), original = vi.fn(async () => undefined);
    const context: EngineRequestContext = { requestId: "native-request", brainId: owner, owner: "system", label: "Inert dispatch", beforeDispatch: original };
    const pending = withExecutionSettingsAuthority(auth.value, () => guardedExecutionDispatch(async (_signal, checked) => {
      ready.resolve(); await gate.promise; await checked.beforeDispatch?.(); effect(); return "actual result";
    }, new AbortController().signal, context));
    const rejected = expect(pending).rejects.toThrow("permission revoked"); await ready.promise; auth.revoke(); gate.resolve(); await rejected;
    expect(effect).not.toHaveBeenCalled(); expect(original).not.toHaveBeenCalled();
  });
  it("preserves ordinary UI calls without a dynamic authority context and retains already-dispatched receipts", async () => {
    const signal = new AbortController().signal, context: EngineRequestContext = { requestId: "ordinary", owner: "system", label: "Ordinary API" };
    const work = vi.fn(async (actual: AbortSignal, source: EngineRequestContext) => { expect(actual).toBe(signal); expect(source).toBe(context); return "ordinary"; });
    expect(await guardedExecutionDispatch(work, signal, context)).toBe("ordinary");
    const auth = authority(), ready = deferred(), finish = deferred();
    const pending = withExecutionSettingsAuthority(auth.value, () => guardedExecutionControl(async () => { ready.resolve(); await finish.promise; return { stopped: true }; }));
    await ready.promise; auth.revoke(); finish.resolve(); expect(await pending).toEqual({ stopped: true });
  });
});
