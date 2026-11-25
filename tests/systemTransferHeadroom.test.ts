/** Pure production availability/reserve arithmetic and actual shared-RAM
 * admission. Synthetic numbers are not an OS or physical-capacity claim. */
import { describe, expect, it } from "vitest";
import { adaptiveRamReserve, systemTransferHeadroomBytes } from "../src/main/resourcePlanner";
import { requireSharedHostMemoryHeadroom, sharedHostMemoryReading } from "../src/main/sharedHostMemoryAdmission";

const gib = 1024 ** 3, mib = 1024 ** 2;
describe("verified system transfer headroom", () => {
  it("uses verified available memory without undoing reclaimable capacity, while retaining every other RAM gate", () => {
    const memory = { totalMemoryBytes: 16 * gib, availableMemoryBytes: 8 * gib }, rawFree = 77 * mib;
    expect(rawFree).toBeLessThan(adaptiveRamReserve(memory.totalMemoryBytes));
    const freeBytes = systemTransferHeadroomBytes(memory);
    expect(freeBytes).toBe(8 * gib - adaptiveRamReserve(16 * gib));
    const residency = { sampledAtMs: Date.now(), verified: true, familyResidentBytes: 400 * mib,
      ownerResidentBytes: { brain: 240 * mib } };
    const registry = { activeRuntimeBudgets: [{ brainId: "brain", budgetBytes: gib, mode: "manual" as const }],
      globalRamCeilingBytes: 2 * gib, sharedHostOverheadBytes: 160 * mib };
    const input = { brainId: "brain", residency, registry, ownerMaximumBytes: gib, freeBytes, heapAvailableBytes: gib };
    const reading = sharedHostMemoryReading(input);
    expect(() => requireSharedHostMemoryHeadroom(16 * mib, reading, { ownerBytes: 0, globalBytes: 0 }, "brain")).not.toThrow();
    expect(() => requireSharedHostMemoryHeadroom(16 * mib, sharedHostMemoryReading({ ...input, ownerMaximumBytes: 240 * mib }),
      { ownerBytes: 0, globalBytes: 0 }, "brain")).toThrow();
    expect(() => requireSharedHostMemoryHeadroom(16 * mib, sharedHostMemoryReading({ ...input,
      registry: { ...registry, globalRamCeilingBytes: 400 * mib } }), { ownerBytes: 0, globalBytes: 0 }, "brain")).toThrow();
    expect(() => requireSharedHostMemoryHeadroom(16 * mib, reading, { ownerBytes: gib, globalBytes: gib }, "brain")).toThrow();
    expect(() => requireSharedHostMemoryHeadroom(16 * mib, sharedHostMemoryReading({ ...input, heapAvailableBytes: 8 * mib }),
      { ownerBytes: 0, globalBytes: 0 }, "brain")).toThrow();
    expect(systemTransferHeadroomBytes({ totalMemoryBytes: 16 * gib, availableMemoryBytes: 512 * mib })).toBe(0);
    expect(() => requireSharedHostMemoryHeadroom(1, sharedHostMemoryReading({ ...input, freeBytes: 0 }),
      { ownerBytes: 0, globalBytes: 0 }, "brain")).toThrow();
  });
  it("refuses missing, nonphysical or inexact availability rather than inventing headroom", () => {
    for (const memory of [{ totalMemoryBytes: 0, availableMemoryBytes: 0 },
      { totalMemoryBytes: 16 * gib, availableMemoryBytes: 17 * gib },
      { totalMemoryBytes: 16 * gib, availableMemoryBytes: -1 },
      { totalMemoryBytes: 16 * gib, availableMemoryBytes: Number.NaN },
      { totalMemoryBytes: 16 * gib, availableMemoryBytes: 1.5 }])
      expect(() => systemTransferHeadroomBytes(memory)).toThrow(/verified physical/);
  });
});
