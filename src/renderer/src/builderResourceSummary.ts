import type { WorkingMemoryResourcePlan } from "../../shared/types";
import type { DeviceResourceBudget, DeviceResourceTopology, ResourceDevice } from "../../shared/deviceResources";

export interface ResourceSummaryRow {
  id: string;
  label: string;
  bytes: number | null;
  note?: string;
}

const compare = (a: string, b: string): number => a < b ? -1 : a > b ? 1 : 0;
const validBytes = (value: unknown): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= 0;
const bytes = (value: unknown): number | null => validBytes(value) ? value : null;

function label(device: ResourceDevice | undefined, fallback: string): string {
  const value = device?.label?.trim();
  return value && value !== device?.id ? value : fallback;
}

/** One shared physical pool is a maximum selected ceiling, never a sum. */
function sharedCeiling(values: readonly unknown[]): number | null {
  if (!values.length) return null;
  let maximum = 0;
  for (const value of values) {
    if (!validBytes(value)) return null;
    maximum = Math.max(maximum, value);
  }
  return maximum;
}

/**
 * Metadata-only allocation presentation. Detected total/available capacities
 * never stand in for applied ceilings, and these rows grant no execution or
 * model-fit authority. In particular, RAM and unified GPU rows are not added.
 */
export function builderResourceSummary(plan: WorkingMemoryResourcePlan | null,
  topology?: DeviceResourceTopology): { memory: ResourceSummaryRow[]; storage: ResourceSummaryRow[] } {
  const devices = new Map(topology?.devices.map(device => [device.id, device]) ?? []);
  const budgets = plan?.deviceResources?.budgets.filter(budget => budget.enabled === true) ?? [];
  const memory: ResourceSummaryRow[] = [{ id: "ram:system", label: "RAM", bytes: bytes(plan?.resources?.systemRamBudgetBytes) }];
  const ramGroups = new Set([
    "ram:system",
    ...budgets.filter(budget => budget.kind === "ram").map(budget => budget.memoryGroupId),
    ...(topology?.devices.filter(device => device.kind === "ram").map(device => device.memoryGroupId) ?? [])
  ]);
  const accelerators = new Map<string, DeviceResourceBudget[]>();
  for (const budget of budgets) {
    if (budget.kind !== "gpu" && budget.kind !== "npu") continue;
    const current = accelerators.get(budget.deviceId) ?? [];
    current.push(budget); accelerators.set(budget.deviceId, current);
  }
  const ordered = [...accelerators.entries()].sort(([a], [b]) => compare(a, b));
  const kindCounts = { gpu: 0, npu: 0 };
  for (const [id, entries] of ordered) {
    const budget = entries[0]!;
    const kind = budget.kind as "gpu" | "npu";
    const ordinal = ++kindCounts[kind];
    const device = devices.get(id);
    const sharesRam = ramGroups.has(budget.memoryGroupId) || device?.unifiedMemory === true;
    const sharesAccelerator = ordered.some(([other, values]) => other !== id
      && values.some(value => value.memoryGroupId === budget.memoryGroupId));
    memory.push({
      id: `memory:${kind}:${id}`, label: label(device?.kind === kind ? device : undefined, `${kind.toUpperCase()} ${ordinal}`),
      bytes: sharedCeiling(entries.map(value => value.ceilingBytes)),
      ...(sharesRam ? { note: "Shared with RAM; not additional memory" }
        : sharesAccelerator ? { note: "Shared physical memory; not additive" } : {})
    });
  }

  const storageBudgets = budgets.filter(budget => budget.kind === "storage");
  const applied = plan?.deviceResources?.appliedStorage;
  const groups = new Map<string, { ceilings: unknown[]; locations: number }>();
  if (applied) {
    for (const group of applied.groups) {
      const current = groups.get(group.memoryGroupId) ?? { ceilings: [], locations: 0 };
      current.ceilings.push(group.ceilingBytes); current.locations += 1;
      groups.set(group.memoryGroupId, current);
    }
  } else {
    for (const budget of storageBudgets) {
      const current = groups.get(budget.memoryGroupId) ?? { ceilings: [], locations: 0 };
      current.ceilings.push(budget.ceilingBytes); current.locations += 1;
      groups.set(budget.memoryGroupId, current);
    }
  }
  const storage: ResourceSummaryRow[] = [...groups.entries()].sort(([a], [b]) => compare(a, b))
    .map(([groupId, value], index) => {
      const selectedDevices = storageBudgets.filter(budget => budget.memoryGroupId === groupId)
        .map(budget => devices.get(budget.deviceId)).filter((device): device is ResourceDevice => device?.kind === "storage");
      const names = [...new Set(selectedDevices.map(device => label(device, "")).filter(Boolean))];
      return {
        id: `storage:${groupId}`, label: names.length === 1 ? names[0]! : `Drive ${index + 1}`,
        bytes: sharedCeiling(value.ceilings),
        ...(value.locations > 1 || storageBudgets.filter(budget => budget.memoryGroupId === groupId).length > 1
          ? { note: "Shared physical drive; counted once" } : {})
      };
    });
  return { memory, storage: storage.length ? storage : [
    { id: "storage:pool", label: "Storage pool", bytes: bytes(plan?.resources?.sharedStoragePoolBytes) }
  ] };
}
