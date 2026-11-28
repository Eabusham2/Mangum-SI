import { readFileSync } from "node:fs";
import { describe, expect, it, vi } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";
import { IPC } from "../src/shared/ipc";
import { REMOTE_HOST_RPC_CHANNELS } from "../src/main/remoteHostGateway";
import { agentForkPolicy } from "../src/main/agentForkPolicy";

describe("agent configuration and host wiring (no engine or saved brain)", () => {
  it("defaults old documents to disabled/one/inherit and validates exact policy values", () => {
    const repository = Object.create(BrainRepository.prototype) as BrainRepository;
    expect(repository.prepareConfig({ ...DEFAULT_CONFIG, agentForkEnabled: undefined, agentMaxConcurrent: undefined, agentBranchOverrideEnabled: undefined }))
      .toMatchObject({ agentForkEnabled: false, agentMaxConcurrent: 1, agentBranchOverrideEnabled: false });
    for (const bad of [0, -1, 1.5, Infinity, "4", Number.MAX_SAFE_INTEGER + 1])
      expect(() => repository.prepareConfig({ ...DEFAULT_CONFIG, agentMaxConcurrent: bad })).toThrow("positive safe integer");
    expect(() => repository.prepareConfig({ ...DEFAULT_CONFIG, agentForkEnabled: "yes" })).toThrow("enabled or disabled");
    expect(repository.prepareConfig({ ...DEFAULT_CONFIG, agentMaxConcurrent: 50 }).agentMaxConcurrent).toBe(50);
  });
  it("host-only policy update merges the current document under one writer, without reloading a model", async () => {
    let saved = { id: "root", name: "Fixture", config: { ...DEFAULT_CONFIG, name: "Fixture", contextWindowTokens: 8192 } } as BrainDocument;
    const repository = Object.assign(Object.create(BrainRepository.prototype), {
      get: vi.fn(async () => structuredClone(saved)), save: vi.fn(async (brain: BrainDocument) => { saved = brain; return brain; })
    }) as BrainRepository;
    const result = await repository.updateAgentForkSettings("root", { settings: { agentForkEnabled: true, agentMaxConcurrent: 3, agentBranchOverrideEnabled: false }, expectedRevision: agentForkPolicy(saved.config).revision });
    expect(result.config).toMatchObject({ agentForkEnabled: true, agentMaxConcurrent: 3, contextWindowTokens: 8192 });
    expect(saved.id).toBe("root");
  });
  it("family guard fences normal Load, preflight and loaded dispatch, not just fork requests", async () => {
    const loaded = vi.fn(), load = vi.fn(), block = vi.fn(() => { throw new Error("resource hold"); });
    const service = Object.assign(Object.create(BrainService.prototype), { requireRuntimeAdmissionOpen: vi.fn(),
      instanceLifecycle: { requireLoaded: loaded, load } }) as BrainService;
    service.setInstanceExecutionGuard(block);
    expect(() => service.requireInstanceLoaded("root")).toThrow("resource hold");
    expect(() => service.loadInstance("root")).toThrow("resource hold");
    await expect(service.preflightStart("root")).rejects.toThrow("resource hold");
    expect(loaded).not.toHaveBeenCalled(); expect(load).not.toHaveBeenCalled();
  });
  it("hosted windows use the same policy APIs without a local-resource fallback", () => {
    for (const channel of [IPC.agentForks.status, IPC.agentForks.configure, IPC.agentForks.resume])
      expect(REMOTE_HOST_RPC_CHANNELS.has(channel)).toBe(true);
    const preload = readFileSync("src/preload/index.ts", "utf8");
    expect(preload).toContain("configure: (brainId, request) => invoke(IPC.agentForks.configure, brainId, request)");
    expect(preload).toContain("ipcRenderer.removeListener(IPC.agentForks.changed, wrapped)");
  });
  it("production resource monitor and managed lifecycle are connected to the actual executor", () => {
    const source = readFileSync("src/main/index.ts", "utf8");
    expect(source).toContain("tools.setAgentForkService(agentForks)");
    expect(source).toContain("registry.setRuntimeFamilyResolver(id => agentForks.allocationFor(id))");
    expect(source.includes("tools.setAgentChatRunner(runNativeAgent)")).toBe(true);
    expect(source.includes("run: runNativeAgent,")).toBe(true);
    expect(source.includes("prepareTools: prepareNativeAgentTools")).toBe(true);
    expect(source).toContain("service.setInstanceExecutionGuard(id => agentForks.requireRunnable(id))");
    const nativeSampler = source.match(/readResources: async \(rootBrainId, childIds\) => \{([\s\S]*?)\n    pauseBrain:/u)?.[1];
    expect(nativeSampler).toContain("const residency = await runtimeResidency()");
    expect(nativeSampler).toContain("agentResourceMeasurement({ rootBrainId, childIds, plan, residency, registry: registry.status() })");
    expect(source).toContain("agentForks.checkAll()");
    expect(source).toContain("if (agentForkMonitor) clearInterval(agentForkMonitor)");
  });
  it("chat agent controls stay editable during paused work and allocation saves use offline state", () => {
    const app = readFileSync("src/renderer/src/App.tsx", "utf8");
    expect(app).toContain("<AgentResourceNotice brainId={brain.id}");
    expect(app).toContain("<AgentForkSettings key={brain.id}");
    expect(app).toContain("window.omni.agentForks.configure(brain.id, request)");
    expect(app).toContain('onOpenMainBrain={brainId => void openBrain(brainId, "settings")}');
    expect(app).toContain("onOpenMainBrain={onOpenMainBrain}");
    expect(app).toContain("foregroundTurnActive={Boolean(runtimeLoaded) && chatActivity.turnActive");
    const ipc = readFileSync("src/main/ipc.ts", "utf8");
    expect(ipc).toContain("repository.updateAgentForkSettings(brainId, reviewed)");
    expect(ipc).toContain("await controller.check(brainId)");
  });
});
