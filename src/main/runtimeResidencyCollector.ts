import type { RuntimeResidencySnapshot } from "./sharedResourceRegistry";
import type { AutomationResidencyByPid } from "./automationResources";
import { parseManagedMemoryInventory, type ManagedMemoryResidency, type VerifiedOwnerProcessInventory } from "./managedMemoryInventory";

interface RuntimeProcessOwner { brainId: string; processIds: readonly number[] }
let collectionSequence = 0;
const issuedGlobalReadings = new WeakMap<object, Readonly<{ signature: string; rootPid: number; rootBirthToken: string;
  mainResidentBytes: number; collectionSequence: number; familyBirths: Readonly<Record<string, string>> }>>();

/** Only an actual collector frame, not a serialized `verified` flag. */
export function requireIssuedGlobalResidency(reading: RuntimeResidencySnapshot): {
  rootPid: number; rootBirthToken: string; mainResidentBytes: number; collectionSequence: number; familyBirths: Readonly<Record<string, string>>;
} {
  const proof = issuedGlobalReadings.get(reading);
  if (!proof || proof.rootPid !== process.pid || proof.signature !== JSON.stringify(reading))
    throw new Error("Host receive cleanup awaits its actual unchanged Main-inclusive process observation.");
  return proof;
}

/** One observed OS inventory, not separately timed per-brain RSS sums. */
export function createRuntimeResidencyCollector(options: {
  owners(): readonly RuntimeProcessOwner[];
  familyProcessIds(): readonly number[];
  revision(): number;
  read(processIds: readonly number[]): Promise<AutomationResidencyByPid | ManagedMemoryResidency>;
  publishOwnerProcessInventory?(inventory: VerifiedOwnerProcessInventory): void;
  now?: () => number;
}): () => Promise<RuntimeResidencySnapshot> {
  const ids = (values: readonly number[]): number[] => {
    if (values.some(value => !Number.isSafeInteger(value) || value < 1)) throw new Error("Runtime memory needs actual owned process IDs.");
    return [...new Set(values)].sort((a, b) => a - b);
  };
  const inventory = () => {
    const owners = options.owners().map(row => {
      if (typeof row.brainId !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(row.brainId)) throw new Error("Runtime memory needs valid saved brain owners.");
      return { brainId: row.brainId, processIds: ids(row.processIds) };
    })
      .sort((a, b) => a.brainId.localeCompare(b.brainId));
    if (new Set(owners.map(row => row.brainId)).size !== owners.length) throw new Error("Runtime memory inventory repeats a brain owner.");
    const seen = new Set<number>();
    for (const owner of owners) for (const pid of owner.processIds) {
      if (seen.has(pid)) throw new Error("Two brains cannot own the same mutable worker process.");
      seen.add(pid);
    }
    return { owners, family: ids([...options.familyProcessIds(), ...seen]) };
  };
  return async () => {
    // Shared by every factory (including per-call helper scopes). A slow older
    // OS read cannot overwrite the newer main-owned process custody frame.
    const sequence = ++collectionSequence;
    if (!Number.isSafeInteger(sequence)) throw new Error("Process inventory sequence is exhausted.");
    const before = inventory(), revision = options.revision(), sampledAtMs = options.now?.() ?? Date.now();
    if (!Number.isSafeInteger(revision) || revision < 0 || !Number.isSafeInteger(sampledAtMs) || sampledAtMs < 0)
      throw new Error("Runtime memory needs a current exact process revision and observation time.");
    const sample = await options.read(before.family);
    if (revision !== options.revision() || JSON.stringify(before) !== JSON.stringify(inventory()))
      throw new Error("Runtime processes changed during memory admission; retry the current resource review.");
    if (!sample || !sample.byPid || typeof sample.byPid !== "object" || Array.isArray(sample.byPid)) throw new Error("Runtime residency sample has no exact PID inventory.");
    const rich = "inventory" in sample ? parseManagedMemoryInventory({ format: "omni-managed-memory-inventory", version: 1,
      rootPid: sample.inventory.rootPid, rows: sample.inventory.rows }, process.pid, before.family) : undefined;
    if (options.publishOwnerProcessInventory && !rich) throw new Error("Publishing native process custody requires exact current process birth identities.");
    const observed = Object.entries(sample.byPid);
    if (sample.requestedProcessCount !== before.family.length || sample.sampledProcessCount !== observed.length ||
        observed.some(([pid, bytes]) => String(Number(pid)) !== pid || (!rich && !before.family.includes(Number(pid))) || !Number.isSafeInteger(bytes) || bytes < 0))
      throw new Error("Runtime residency sample lost its exact process inventory.");
    if (rich && (Object.keys(rich.byPid).length !== observed.length || observed.some(([pid, bytes]) => rich.byPid[pid] !== bytes)))
      throw new Error("Runtime birth/RSS records do not belong to the same observation frame.");
    const byPid = new Map(observed.map(([pid, bytes]) => [Number(pid), bytes]));
    const ownerResidentBytes: Record<string, number> = {};
    const ownerProcesses: VerifiedOwnerProcessInventory["owners"] = [], claimed = new Map<number, string>();
    const children = new Map<number, number[]>();
    for (const row of rich?.inventory.rows ?? []) {
      const peers = children.get(row.parentPid) ?? []; peers.push(row.pid); children.set(row.parentPid, peers);
    }
    for (const owner of before.owners) {
      const owned = new Set<number>(), pending = [...owner.processIds];
      while (pending.length) {
        const pid = pending.pop()!; if (owned.has(pid)) continue;
        if (rich && pid === rich.inventory.rootPid) throw new Error("A brain cannot claim the shared main process as its worker.");
        const other = claimed.get(pid);
        if (other && other !== owner.brainId) throw new Error("Managed brain descendant process scopes overlap.");
        claimed.set(pid, owner.brainId); owned.add(pid);
        if (rich) pending.push(...(children.get(pid) ?? []));
      }
      ownerResidentBytes[owner.brainId] = [...owned].reduce((sum, pid) => {
        const bytes = byPid.get(pid);
        if (bytes === undefined) throw new Error("A resident brain worker has no current memory measurement.");
        return sum + bytes;
      }, 0);
      if (rich) {
        const births = new Map(rich.inventory.rows.map(row => [row.pid, row.birthToken]));
        ownerProcesses.push({ brainId: owner.brainId, processes: [...owned].sort((a, b) => a - b).map(pid => ({ pid, birthToken: births.get(pid)! })) });
      }
    }
    const familyResidentBytes = observed.reduce((sum, [, bytes]) => sum + bytes, 0);
    if (!Number.isSafeInteger(familyResidentBytes) || Object.values(ownerResidentBytes).some(value => !Number.isSafeInteger(value)))
      throw new Error("Runtime memory totals exceed exact byte accounting.");
    if (rich) options.publishOwnerProcessInventory?.({ sampledAtMs, collectionSequence: sequence, rootPid: rich.inventory.rootPid,
      rootBirthToken: rich.inventory.rows.find(row => row.pid === rich.inventory.rootPid)!.birthToken, owners: ownerProcesses });
    const result: RuntimeResidencySnapshot = { sampledAtMs, verified: true, familyResidentBytes, ownerResidentBytes };
    if (rich && options.publishOwnerProcessInventory) issuedGlobalReadings.set(result, Object.freeze({
      signature: JSON.stringify(result), rootPid: rich.inventory.rootPid,
      rootBirthToken: rich.inventory.rows.find(row => row.pid === rich.inventory.rootPid)!.birthToken,
      mainResidentBytes: rich.byPid[String(process.pid)]!,
      collectionSequence: sequence,
      familyBirths: Object.freeze(Object.fromEntries(rich.inventory.rows.map(row => [String(row.pid), row.birthToken]))),
    }));
    return result;
  };
}
