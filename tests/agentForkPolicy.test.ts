/** Host policy/config metadata only: no saved brain, native worker or model. */
import { mkdir, mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import { agentForkPolicy, AgentForkPolicyConflictError, requireAgentForkSettingsUpdate } from "../src/main/agentForkPolicy";
import { BrainRepository } from "../src/main/brainRepository";
import { AgentForkService } from "../src/main/agentForkService";
import { resourceConfigurationHash } from "../src/main/resourceConfigurationGuard";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";
import type { AgentForkSettings } from "../src/shared/agentFork";

const selected: AgentForkSettings = { agentForkEnabled: true, agentMaxConcurrent: 3, agentBranchOverrideEnabled: false };
function fixture() {
  let saved = { id: "root", name: "Fixture", config: { ...DEFAULT_CONFIG, name: "Fixture", ...selected } } as BrainDocument;
  const get = vi.fn(async () => structuredClone(saved)), save = vi.fn(async (brain: BrainDocument) => { saved = brain; return brain; });
  const repository = Object.assign(Object.create(BrainRepository.prototype), { get, save }) as BrainRepository;
  return { repository, get, save, current: () => saved, external: (fields: Partial<BrainDocument["config"]>) => { saved = { ...saved, config: { ...saved.config, ...fields } }; } };
}

describe("revision-checked agent settings", () => {
  it("issues a deterministic revision for only the three normalized policy fields", () => {
    const initial = agentForkPolicy({});
    expect(initial.settings).toEqual({ agentForkEnabled: false, agentMaxConcurrent: 1, agentBranchOverrideEnabled: false });
    expect(initial.revision).toMatch(/^[a-f0-9]{64}$/);
    expect(agentForkPolicy({ ...DEFAULT_CONFIG, contextWindowTokens: 8192 } as Partial<AgentForkSettings>).revision).toBe(initial.revision);
    for (const fields of [{ agentForkEnabled: true }, { agentMaxConcurrent: 2 }, { agentBranchOverrideEnabled: true }])
      expect(agentForkPolicy(fields).revision).not.toBe(initial.revision);
    expect(Object.isFrozen(initial.settings)).toBe(true);
  });
  it("requires a full explicit policy and exact revision, rejecting unknown or malformed input", () => {
    const revision = agentForkPolicy(selected).revision;
    for (const value of [null, [], selected, { settings: selected }, { settings: selected, expectedRevision: "stale" },
      { settings: {}, expectedRevision: revision }, { settings: { ...selected, extra: true }, expectedRevision: revision },
      { settings: { ...selected, agentMaxConcurrent: 0 }, expectedRevision: revision },
      { settings: selected, expectedRevision: revision, bypass: true }])
      expect(() => requireAgentForkSettingsUpdate(value)).toThrow();
    expect(requireAgentForkSettingsUpdate({ settings: selected, expectedRevision: revision })).toEqual({ settings: selected, expectedRevision: revision });
  });
  it("rejects a stale window without overwriting newer enabled/max/Best Work choices", async () => {
    const f = fixture(), old = agentForkPolicy(f.current().config);
    f.external({ agentForkEnabled: false, agentMaxConcurrent: 6, agentBranchOverrideEnabled: true });
    await expect(f.repository.updateAgentForkSettings("root", { settings: { ...selected, agentMaxConcurrent: 2 }, expectedRevision: old.revision }))
      .rejects.toBeInstanceOf(AgentForkPolicyConflictError);
    expect(f.save).not.toHaveBeenCalled();
    expect(f.current().config).toMatchObject({ agentForkEnabled: false, agentMaxConcurrent: 6, agentBranchOverrideEnabled: true });
  });
  it("compares inside the existing writer so simultaneous saves cannot both consume one revision", async () => {
    const f = fixture(), expectedRevision = agentForkPolicy(f.current().config).revision;
    const results = await Promise.allSettled([
      f.repository.updateAgentForkSettings("root", { settings: { ...selected, agentMaxConcurrent: 4 }, expectedRevision }),
      f.repository.updateAgentForkSettings("root", { settings: { ...selected, agentBranchOverrideEnabled: true }, expectedRevision })
    ]);
    expect(results.filter(result => result.status === "fulfilled")).toHaveLength(1);
    expect(results.filter(result => result.status === "rejected")).toHaveLength(1);
    expect(f.save).toHaveBeenCalledOnce(); expect(f.current().config.agentMaxConcurrent).toBe(4);
    expect(f.current().config.agentBranchOverrideEnabled).toBe(false);
  });
  it("preserves newer unrelated RCC data and does not make policy review stale unnecessarily", async () => {
    const f = fixture(), expectedRevision = agentForkPolicy(f.current().config).revision;
    f.external({ contextWindowTokens: 32768, systemRamMode: "manual", systemRamSharePercent: 75 });
    const result = await f.repository.updateAgentForkSettings("root", { settings: { ...selected, agentMaxConcurrent: 4 }, expectedRevision });
    expect(result.config).toMatchObject({ contextWindowTokens: 32768, systemRamSharePercent: 75, agentMaxConcurrent: 4 });
  });
  it("snapshots mutable request arguments before awaiting the writer", async () => {
    const f = fixture(), request = { settings: { ...selected, agentMaxConcurrent: 4 }, expectedRevision: agentForkPolicy(f.current().config).revision };
    const operation = f.repository.updateAgentForkSettings("root", request);
    request.settings.agentMaxConcurrent = 100; request.expectedRevision = "0".repeat(64);
    expect((await operation).config.agentMaxConcurrent).toBe(4);
  });
  it("commits only exact Connected Mini outer policy after the staged write guard", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-mini-agent-policy-metadata-")), directory = join(root, "root");
    const outer = join(directory, "brain.json"), nativeRoot = join(directory, "engine", "brain.json");
    const descriptor = join(directory, "engine", "mini-connected-sources", "mini-connected-sources.json");
    const original = { id: "root", readiness: { state: "ready" }, lineage: { rootId: "root", generation: 0 }, hostData: { retained: true },
      config: { ...DEFAULT_CONFIG, ...selected, architectureChoice: "mini", nativeArchitecture: { formatVersion: 9, sha256: "a".repeat(64) } } } as unknown as BrainDocument;
    const get = async () => JSON.parse(await readFile(outer, "utf8")) as BrainDocument;
    const repository = Object.assign(Object.create(BrainRepository.prototype), { root, hostPolicyOptions: {},
      cloneCustody: { pending: async () => false }, get,
      // Keep descriptor validation orthogonal to this inert outer writer fixture.
      reviewMiniConnectedDocument: async (_id: string, value: unknown) => ({ brain: value as BrainDocument, source: {} }),
      assertConnectedMiniSnapshotFences: async () => undefined, readExistingBrainDocument: async () => get()
    }) as BrainRepository;
    const choose = { expectedRevision: agentForkPolicy(original.config).revision,
      settings: { ...selected, agentMaxConcurrent: 2 } };
    try {
      await mkdir(join(directory, "engine", "mini-connected-sources"), { recursive: true });
      await Promise.all([writeFile(outer, JSON.stringify(original)), writeFile(nativeRoot, "opaque native Root metadata"), writeFile(descriptor, "opaque descriptor metadata")]);
      const gate = { expectedConfigSha256: resourceConfigurationHash(original.config), signal: new AbortController().signal,
        assertCurrent: async () => { if ((await readdir(directory)).some(name => name.endsWith(".host-preference-next"))) throw new Error("Fixture pairing revoked at staged write"); } };
      await expect(repository.updateAgentForkSettings("root", choose, gate)).rejects.toThrow("Fixture pairing revoked at staged write");
      expect(await get()).toEqual(original);
      expect((await readdir(directory)).sort()).toEqual(["brain.json", "engine"]);
      const saved = await repository.updateAgentForkSettings("root", choose, { ...gate, assertCurrent: async () => undefined });
      expect(saved).toEqual({ ...original, config: { ...original.config, agentMaxConcurrent: 2 } });
      expect(await get()).toEqual(saved);
      expect(await readFile(nativeRoot, "utf8")).toBe("opaque native Root metadata");
      expect(await readFile(descriptor, "utf8")).toBe("opaque descriptor metadata");
    } finally { await rm(root, { recursive: true, force: true }); }
  });
  it("refuses ordinary agent policy publication when authority is lost after staging", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-agent-policy-metadata-")), directory = join(root, "root");
    const outer = join(directory, "brain.json");
    const original = { releaseFormat: "stable-1.0", id: "root", config: { ...DEFAULT_CONFIG, ...selected } };
    const get = async () => JSON.parse(await readFile(outer, "utf8")) as BrainDocument;
    const unchanged = async (brain: BrainDocument) => brain;
    const repository = Object.assign(Object.create(BrainRepository.prototype), { root, hostPolicyOptions: {}, get,
      compactConversationDocument: unchanged, compactActivityDocument: unchanged, observeCommittedBrain: async () => undefined,
      toolPermissionStore: { read: async () => ({ records: [] }) }
    }) as BrainRepository;
    try {
      await mkdir(directory);
      await writeFile(outer, JSON.stringify(original));
      const gate = { expectedConfigSha256: resourceConfigurationHash(original.config), signal: new AbortController().signal,
        assertCurrent: async () => { if ((await readdir(directory)).some(name => name.endsWith(".next"))) throw new Error("Fixture pairing revoked at publication"); } };
      const choose = { expectedRevision: agentForkPolicy(original.config).revision, settings: { ...selected, agentMaxConcurrent: 2 } };
      await expect(repository.updateAgentForkSettings("root", choose, gate)).rejects.toThrow("Fixture pairing revoked at publication");
      expect(await get()).toEqual(original);
      expect(await readdir(directory)).toEqual(["brain.json"]);
    } finally { await rm(root, { recursive: true, force: true }); }
  });
  it("status reads expose the current root revision, including child status, and fail closed when unavailable", async () => {
    let config = { ...selected };
    const resources = { rootBrainId: "root", sampledAtMs: 1000, verified: true, allocationBytes: 1000, familyResidentBytes: 100,
      globalHeadroomBytes: 900, physicalHeadroomBytes: 900, runtimeDemandBytes: 80, contextBytes: 20,
      spillDemandBytes: 0, spillHeadroomBytes: 1000, childResidentBytes: { child: 0 } };
    const service = new AgentForkService({ readConfig: () => config, readResources: () => resources, pauseBrain: () => undefined,
      resumeBrain: () => undefined, closeChild: () => undefined, now: () => 1000 });
    expect((await service.status("root")).policy).toEqual(agentForkPolicy(config));
    const lease = await service.acquire("root"); await lease.bindChild("child");
    config = { ...config, agentBranchOverrideEnabled: true };
    const child = await service.status("child");
    expect(child.rootBrainId).toBe("root"); expect(child.policy).toEqual(agentForkPolicy(config));
    const missing = new AgentForkService({ readConfig: () => { throw new Error("unavailable"); }, readResources: () => resources,
      pauseBrain: () => undefined, resumeBrain: () => undefined });
    expect((await missing.status("root")).policy).toBeNull();
  });
});
