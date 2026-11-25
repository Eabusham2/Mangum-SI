/** Inert numerical saved-runtime sizing; real Service review/repository/RCC
 * leases and actual source bindings remain in use. No Worker/model is loaded. */
import { readFile, writeFile } from "node:fs/promises";
import { vi } from "vitest";
import type { ResourcePlanner } from "../../src/main/resourcePlanner";
import type { WorkingMemoryResourcePlan } from "../../src/shared/types";
import { sharedHostAvailableHeadroom, sharedHostMemoryReading } from "../../src/main/sharedHostMemoryAdmission";
import { chatCanonical } from "./chatOutputReceive";
import type { agentOutputFixture } from "./agentOutput";

type Fixture = Awaited<ReturnType<typeof agentOutputFixture>>;
export async function installAgentOutputReview(f: Fixture, budgetBytes = 384 * 1024 ** 2) {
  // Controlled inventory acquisition must occur at a genuinely later clock
  // instant than a just-issued split receipt. This is not recovery polling
  // and does not invent a future sample timestamp.
  f.p.registry.setRuntimeResidencyCollector(async () => {
    await new Promise<void>(resolve => setTimeout(resolve, 2)); return (await f.p.measure()).residency;
  });
  const config = (await f.service.repository.get("brain")).config, mib = 1024 ** 2;
  vi.spyOn(f.service.engine, "instanceStatus").mockResolvedValue({ brainId: "brain", learnedRuntimeResident: true,
    minimumContextTokens: 0, reconnect: [] } as never);
  const query = vi.spyOn(f.service.engine, "queryChatOutputRamSource").mockRejectedValue(new Error("No live Worker RAM authority is part of Main-only recovery."));
  const update = vi.spyOn(f.service.engine, "request").mockImplementation(async method => {
    if (method !== "update_config") throw new Error("No model/Worker request is admitted in this fixture."); return {} as never;
  });
  const native = JSON.parse(await readFile(f.p.parentPath, "utf8"));
  native.config = { working_memory_slots: config.workingMemorySlots };
  await writeFile(f.p.parentPath, chatCanonical(native));
  Object.defineProperty(f.service, "resourcePlanner", { value: { plan: vi.fn(async (input: { systemRamMode: string; systemRamSharePercent: number }) => ({
    allowed: true, resources: { systemRamBudgetBytes: budgetBytes, systemRamMode: input.systemRamMode,
      systemRamSharePercent: input.systemRamSharePercent, configuredMemorySpillBytes: config.memoryOffloadBytes,
      storagePoolMode: config.storagePoolMode, sharedStoragePoolBytes: 1024 ** 3, runtimeOverheadBytes: 8 * mib,
      minimumLayerResidencyBytes: 8 * mib, fullFoundationRuntimeBytes: 32 * mib, safeRamPoolBytes: 1024 ** 3,
      availableSafeRamBytes: 768 * mib }, context: { selectedTokens: config.contextWindowTokens,
      evidence: { contextOffloadBudgetBytes: config.contextOffloadBudgetBytes, selectedContextResidentBytes: mib } },
    offload: { residentMemoryItems: config.memoryResidentItems, estimatedSlowdownPercent: config.memoryOffloadSlowdownPercent,
      benchmark: { storageBytesPerSecond: config.storageBytesPerSecond } }
  } as WorkingMemoryResourcePlan)) } as unknown as ResourcePlanner });
  return { config, query, update, async increase(percent = 90) {
    const current = await f.service.repository.get("brain");
    return f.service.updateConfig("brain", { ...current.config, systemRamMode: "manual", systemRamSharePercent: percent });
  } };
}

/** Occupy only a real pending ledger promise, not a huge JS allocation. The
 * controlled residency/heap readings are the fixture's documented boundary. */
export async function occupyAgentParentHeadroom(f: Fixture, leaveBytes = 4096) {
  const reading = await f.p.measure();
  const total = f.p.db.prepare("SELECT COALESCE(SUM(bytes),0) AS n FROM leases WHERE kind='ram' AND state='pending'").get()!;
  const own = f.p.db.prepare("SELECT COALESCE(SUM(bytes),0) AS n FROM leases WHERE owner='brain' AND kind='ram' AND state='pending'").get()!;
  const room = sharedHostAvailableHeadroom(sharedHostMemoryReading({ brainId: "brain", residency: reading.residency,
    registry: f.p.registry.status(), ownerMaximumBytes: reading.ownerMaximumBytes, freeBytes: reading.freeBytes,
    heapAvailableBytes: reading.heapAvailableBytes }), { ownerBytes: Number(own.n), globalBytes: Number(total.n) }, "brain");
  if (room <= leaveBytes) throw new Error("Fixture has no genuine selected headroom to occupy.");
  const lease = await f.p.registry.reserveHostReceive("brain", f.p.child.pid!, 0, room - leaveBytes, f.p.measure, () => undefined);
  f.p.track(async () => lease.endAllocationPhase()); return lease;
}
