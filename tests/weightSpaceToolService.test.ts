import { describe, expect, it, vi } from "vitest";
import { WeightSpaceToolService, type WeightSpaceToolDependencies } from "../src/main/weightSpaceToolService";
import type { NativeCandidateToolJob } from "../src/shared/nativeCandidateTool";
import type { HostActionOriginAuthority } from "../src/shared/hostActionAuthority";

const brainId = "weight-fixture";
const checksum = "a".repeat(64);
const patch = { format: "omni-weight-patch", version: 1, brainId, baseParameterChecksum: checksum,
  edits: [{ target: "model.layers.0.attention", component: "weight", offset: 0, values: [{ sign: 1 }] }] };

function fixture() {
  const controller = new AbortController(); let current = true, nativeReading = false;
  const authority: HostActionOriginAuthority = { revision: "permission-revision", signal: controller.signal,
    assertCurrent: vi.fn(async () => { if (!current) throw new Error("Permission revoked"); }) };
  const job = { brainId, candidateKind: "weights", id: "candidate", state: "queued" } as NativeCandidateToolJob;
  const dependencies: WeightSpaceToolDependencies = {
    candidates: { execute: vi.fn(async () => job) }, job: vi.fn(async () => job),
    assertOwner: vi.fn(async () => undefined), assertLoadedBoundary: vi.fn(async () => undefined),
    checkResources: vi.fn(async () => undefined),
    inspect: vi.fn(async (_brainId, _args, _id, _signal, requireCurrent) => {
      nativeReading = true;
      try {
        await requireCurrent();
        return { format: "omni-weight-inspection", version: 1, brainId, baseParameterChecksum: checksum, values: [{ sign: 1 }], offset: 0 };
      } finally { nativeReading = false; }
    })
  };
  return { dependencies, authority, controller, job, service: new WeightSpaceToolService(dependencies),
    revoke: () => { current = false; }, isLocked: () => nativeReading };
}

describe("weight-space host interface (component-only synthetic native transport)", () => {
  it("admits and serializes exact paged inspection without constructing a native owner", async () => {
    const f = fixture();
    const result = await f.service.execute(brainId, "inspect", { target: "model.layers.0.attention", offset: 4, count: 7,
      baseParameterChecksum: checksum }, "inspect-request", f.controller.signal, f.authority);
    expect(result).toMatchObject({ brainId, baseParameterChecksum: checksum });
    expect(f.dependencies.inspect).toHaveBeenCalledWith(brainId, { target: "model.layers.0.attention", offset: 4, count: 7, baseParameterChecksum: checksum },
      expect.stringMatching(/^[a-f0-9]{64}$/), f.controller.signal, expect.any(Function));
    expect(f.dependencies.checkResources).toHaveBeenCalledWith(brainId, expect.any(Number), "Weight inspection page");
    expect(f.dependencies.candidates.execute).not.toHaveBeenCalled();
  });

  it("refuses revoked authority, wrong owner results and stale checksums", async () => {
    const f = fixture();
    f.revoke();
    await expect(f.service.execute(brainId, "inspect", {}, "revoke", f.controller.signal, f.authority)).rejects.toThrow("Permission revoked");
    expect(f.dependencies.inspect).not.toHaveBeenCalled();
    const second = fixture();
    vi.mocked(second.dependencies.inspect).mockResolvedValueOnce({ format: "omni-weight-inspection", version: 1, brainId: "other", baseParameterChecksum: checksum });
    await expect(second.service.execute(brainId, "inspect", {}, "owner", second.controller.signal, second.authority)).rejects.toThrow("exact owner");
    await expect(second.service.execute(brainId, "inspect", { baseParameterChecksum: "b".repeat(64) }, "stale", second.controller.signal, second.authority)).rejects.toThrow("weights changed");
  });

  it("rechecks authority at the native safe-boundary callback and rejects fabricated grant-free requests", async () => {
    const f = fixture();
    vi.mocked(f.dependencies.inspect).mockImplementation(async (_owner, _input, _id, _signal, requireCurrent) => {
      f.revoke(); await requireCurrent(); throw new Error("No unguarded read");
    });
    await expect(f.service.execute(brainId, "inspect", {}, "wait", f.controller.signal, f.authority)).rejects.toThrow("Permission revoked");
    expect(f.dependencies.inspect).toHaveBeenCalledOnce();
    await expect(f.service.execute(brainId, "inspect", {}, "grant", f.controller.signal)).rejects.toThrow("main-owned");
  });

  it("routes an exact patch into RSI with deterministic proposal identity and no synchronous mutation", async () => {
    const f = fixture(); const input = { objective: "Fix measured loop", weightPatch: patch };
    await f.service.execute(brainId, "propose", input, "proposal", f.controller.signal, f.authority);
    await f.service.execute(brainId, "propose", input, "proposal", f.controller.signal, f.authority);
    const execute = vi.mocked(f.dependencies.candidates.execute);
    expect(execute).toHaveBeenCalledWith(brainId, "propose", { ...input, candidateKind: "weights", recursive: true },
      expect.any(String), f.controller.signal, f.authority);
    expect(execute.mock.calls[0]![3]).toBe(execute.mock.calls[1]![3]);
    expect(f.dependencies.inspect).not.toHaveBeenCalled();
    await expect(f.service.execute(brainId, "propose", { ...input, texts: ["Do not train"] }, "mixed", f.controller.signal, f.authority)).rejects.toThrow();
    expect(execute).toHaveBeenCalledTimes(2);
  });

  it("limits weight status and Stop to weight jobs belonging to the same owner", async () => {
    const f = fixture();
    await f.service.execute(brainId, "native-status", { jobId: "candidate" }, "status", f.controller.signal, f.authority);
    expect(f.dependencies.candidates.execute).toHaveBeenCalledOnce();
    vi.mocked(f.dependencies.job).mockResolvedValueOnce({ ...f.job, candidateKind: "neural" });
    await expect(f.service.execute(brainId, "native-stop", { jobId: "candidate" }, "stop", f.controller.signal, f.authority)).rejects.toThrow("not a weight-editing");
    expect(f.dependencies.candidates.execute).toHaveBeenCalledOnce();
  });

  it("lets a configured helper inspect and submit only through the same guarded capability without holding a writer during provider work", async () => {
    const f = fixture();
    f.dependencies.assist = vi.fn(async operation => {
      expect(f.isLocked()).toBe(false);
      await operation.admit(2000);
      await operation.inspect({ count: 1 });
      expect(f.isLocked()).toBe(false);
      return operation.propose({ objective: operation.objective, weightPatch: patch, provenance: { provider: "ollama", model: "chosen" } });
    });
    const result = await f.service.execute(brainId, "assist", { objective: "Targeted improvement" }, "helper", f.controller.signal, f.authority);
    expect(result).toBe(f.job);
    expect(f.dependencies.assist).toHaveBeenCalledWith(expect.objectContaining({ brainId, channel: "assistant", objective: "Targeted improvement" }));
    expect(f.dependencies.candidates.execute).toHaveBeenCalledWith(brainId, "propose", expect.objectContaining({ candidateKind: "weights", recursive: true,
      provenance: { provider: "ollama", model: "chosen" } }), expect.any(String), f.controller.signal, f.authority);
  });
});
