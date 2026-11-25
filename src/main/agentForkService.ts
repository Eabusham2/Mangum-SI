import { randomUUID } from "node:crypto";
import { AsyncLocalStorage } from "node:async_hooks";
import type { AgentForkStatus } from "../shared/agentFork";
import { agentForkPolicy } from "./agentForkPolicy";

export interface AgentForkConfig {
  agentForkEnabled?: boolean;
  agentMaxConcurrent?: number;
  agentBranchOverrideEnabled?: boolean;
}

/** One current, verified family observation supplied by main, without Load.
 * runtimeDemandBytes excludes context; spill is never credited as RAM.
 * childResidentBytes includes an explicit row (possibly prepared zero) for
 * every bound child and its descendants, without overlapping another row.
 */
export interface AgentForkResourceSnapshot {
  rootBrainId: string;
  verified: boolean;
  sampledAtMs: number;
  allocationBytes: number | null;
  familyResidentBytes: number | null;
  globalHeadroomBytes: number | null;
  physicalHeadroomBytes: number | null;
  runtimeDemandBytes: number | null;
  contextBytes: number | null;
  spillDemandBytes: number | null;
  spillHeadroomBytes: number | null;
  childResidentBytes: Readonly<Record<string, number>>;
}
export type AgentForkResources = AgentForkResourceSnapshot;

export interface AgentForkDependencies {
  readConfig(brainId: string): AgentForkConfig | Promise<AgentForkConfig>;
  readResources(rootBrainId: string, childIds: readonly string[]): AgentForkResourceSnapshot | Promise<AgentForkResourceSnapshot>;
  /** Request a checkpoint-preserving pause. Never cancels/deletes the work.
   * The controller does not await this while a fork tool may hold its parent.
   */
  pauseBrain(brainId: string): void | Promise<void>;
  resumeBrain(brainId: string): void | Promise<void>;
  /** Fulfil only after this exact child's native/host release is acknowledged. */
  closeChild?(brainId: string): void | Promise<void>;
  now?(): number;
  maximumSampleAgeMs?: number;
  externalActiveCount?(rootBrainId: string): number;
}

export interface AgentForkLease {
  readonly id: string;
  readonly rootBrainId: string;
  bindChild(childId: string): Promise<void>;
  /** No close acknowledgement means a resident child keeps its slot/custody. */
  release(options?: { closeChild?: boolean }): Promise<void>;
}

export class AgentForkCapacityError extends Error {
  constructor(readonly status: AgentForkStatus, message = status.reason ?? "No agent slot currently fits the selected allocation.") {
    super(message); this.name = "AgentForkCapacityError";
  }
}

interface Settings { enabled: boolean; maximum: number; override: boolean }
interface Slot {
  id: string; parentId: string; childId?: string; ordinal: number;
  estimatedBytes: number; spillBytes: number; blocked: boolean; closing?: boolean; releasing?: Promise<void>; releasingClose?: boolean;
  sideChat?: true;
}
interface Family {
  rootId: string; tracked: boolean; slots: Map<string, Slot>; ordinal: number;
  rootPaused: boolean; pauseReason?: string; unknown?: string;
  childPauses: Set<string>; pauseRequests: Map<string, Promise<void>>;
  pauseAcknowledged: Set<string>;
  last?: AgentForkStatus;
  allocationBytes?: number;
}
interface Estimate {
  allocation: number; agentBytes: number; spillBytes: number;
  capacity: number; extraSlots: number; nearLimit: boolean;
}

const MIB = 1024 * 1024;
const owner = (value: string): string => {
  if (typeof value !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(value)) throw new Error("Agents require an exact saved brain identity.");
  return value;
};
const bytes = (value: number | null): number => {
  if (!Number.isSafeInteger(value) || value === null || value < 0) throw new Error("Agent capacity is waiting for verified resource accounting.");
  return value;
};
function settings(config: AgentForkConfig): Settings {
  if (!config || config.agentForkEnabled !== undefined && typeof config.agentForkEnabled !== "boolean" ||
      config.agentBranchOverrideEnabled !== undefined && typeof config.agentBranchOverrideEnabled !== "boolean" ||
      config.agentMaxConcurrent !== undefined && (!Number.isSafeInteger(config.agentMaxConcurrent) || config.agentMaxConcurrent < 1))
    throw new Error("Agent settings need a positive whole-number maximum and explicit enabled options.");
  return { enabled: config.agentForkEnabled ?? false, maximum: config.agentMaxConcurrent ?? 1, override: config.agentBranchOverrideEnabled ?? false };
}

/** Root-scoped cooperative admission; no neural execution, Load, or extra grant.
 * One FIFO critical section per root covers config/measurement awaits and slot
 * reservation. Different families are independent. Recursive forks resolve to
 * the same root and cannot obtain a fresh limit by changing the caller.
 */
export class AgentForkService {
  private readonly families = new Map<string, Family>();
  private readonly children = new Map<string, { rootId: string; parentId: string; slotId: string }>();
  private readonly queues = new Map<string, Promise<void>>();
  private readonly listeners = new Set<(status: AgentForkStatus) => void>();
  private readonly explicitResume = new AsyncLocalStorage<string>();
  constructor(private readonly dependencies: AgentForkDependencies) {}

  rootFor(brainId: string): string { return this.children.get(owner(brainId))?.rootId ?? brainId; }
  isChild(brainId: string): boolean { return this.children.has(owner(brainId)); }
  nativeActiveCount(brainId: string): number { return this.families.get(this.rootFor(brainId))?.slots.size ?? 0; }
  nativeReservedBytes(brainId: string): number { return [...(this.families.get(this.rootFor(brainId))?.slots.values() ?? [])].reduce((sum, slot) => sum + slot.estimatedBytes, 0); }
  /** Main-only budget grouping; never sourced from a fork's copied config.
   * Retain the last reviewed family selection through transient failed reads.
   */
  allocationFor(brainId: string): { rootBrainId: string; maximumBytes: number } | undefined {
    const root = this.rootFor(brainId), family = this.families.get(root);
    if (!family?.slots.size) return undefined;
    if (family.allocationBytes === undefined || family.allocationBytes < 1) throw new Error("This live agent family has no verified root allocation.");
    return { rootBrainId: root, maximumBytes: family.allocationBytes };
  }
  trackRoot(brainId: string): void { this.family(this.rootFor(brainId)).tracked = true; }
  /** Stops periodic inspection, never discards a live child's accounting/custody. */
  untrackRoot(brainId: string): void { const family = this.families.get(this.rootFor(brainId)); if (family) family.tracked = false; }
  onChange(listener: (status: AgentForkStatus) => void): () => void { this.listeners.add(listener); return () => { this.listeners.delete(listener); }; }

  /** Synchronous dispatch/load fence. A normal Load cannot bypass a safety pause. */
  requireRunnable(brainId: string): void {
    const id = owner(brainId), root = this.rootFor(id), family = this.families.get(root);
    if (this.explicitResume.getStore() === id) return;
    if (family && (family.rootPaused || family.unknown && family.tracked || family.childPauses.has(id) ||
        id !== root && [...family.slots.values()].some(slot => slot.childId === id && (slot.blocked || slot.closing))))
      throw new AgentForkCapacityError(this.view(family, id), family.pauseReason ?? family.unknown ?? "This agent is safely paused. Review capacity and explicitly Resume.");
  }

  private family(rootId: string): Family {
    let family = this.families.get(rootId);
    if (!family) {
      family = { rootId, tracked: false, slots: new Map(), ordinal: 0, rootPaused: false,
        childPauses: new Set(), pauseRequests: new Map(), pauseAcknowledged: new Set() };
      this.families.set(rootId, family);
    }
    return family;
  }

  private async exclusive<T>(rootId: string, operation: () => Promise<T>): Promise<T> {
    const prior = this.queues.get(rootId) ?? Promise.resolve();
    let release!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; });
    const tail = prior.catch(() => undefined).then(() => gate);
    this.queues.set(rootId, tail);
    await prior.catch(() => undefined);
    try { return await operation(); }
    finally { release(); if (this.queues.get(rootId) === tail) this.queues.delete(rootId); }
  }

  private view(family: Family, brainId: string): AgentForkStatus {
    return { ...(family.last ?? { brainId, rootBrainId: family.rootId, enabled: false, maxConcurrent: 1,
      activeAgents: family.slots.size, capacity: null, availableSlots: 0, allocationBytes: null,
      estimatedAgentBytes: null, paused: Boolean(family.unknown || family.rootPaused), canReduceAgents: family.slots.size > 0, policy: null }), brainId };
  }

  private publish(family: Family, next: AgentForkStatus, force = false): AgentForkStatus {
    const previous = family.last; family.last = next;
    if (force || !previous || JSON.stringify(previous) !== JSON.stringify(next)) {
      for (const id of [family.rootId, ...[...family.slots.values()].flatMap(slot => slot.childId ? [slot.childId] : [])])
        for (const listener of this.listeners) { try { listener({ ...next, brainId: id }); } catch { /* A view cannot revoke admission. */ } }
    }
    return { ...next };
  }

  private estimate(family: Family, resource: AgentForkResourceSnapshot): Estimate {
    const now = this.dependencies.now?.() ?? Date.now(), age = this.dependencies.maximumSampleAgeMs ?? 5000;
    if (resource?.rootBrainId !== family.rootId || resource.verified !== true || !Number.isSafeInteger(resource.sampledAtMs) ||
        resource.sampledAtMs < 0 || !Number.isSafeInteger(age) || age < 1 || Math.abs(now - resource.sampledAtMs) > age)
      throw new Error("Agent capacity is waiting for a current verified family measurement.");
    const allocation = bytes(resource.allocationBytes), resident = bytes(resource.familyResidentBytes);
    const globalRoom = bytes(resource.globalHeadroomBytes), physicalRoom = bytes(resource.physicalHeadroomBytes);
    const runtime = bytes(resource.runtimeDemandBytes), context = bytes(resource.contextBytes);
    const agentBytes = bytes(runtime + context), spillBytes = bytes(resource.spillDemandBytes), spillRoom = bytes(resource.spillHeadroomBytes);
    if (agentBytes < 1 || !resource.childResidentBytes || typeof resource.childResidentBytes !== "object" || Array.isArray(resource.childResidentBytes))
      throw new Error("Agent capacity has no complete runtime/context estimate.");
    let attributed = 0;
    for (const [id, value] of Object.entries(resource.childResidentBytes)) { owner(id); attributed = bytes(attributed + bytes(value)); }
    if (attributed > resident) throw new Error("Agent family measurement contains overlapping child residency.");
    // The main brain needs its selected runtime/context too, including before
    // load and after a safe pause. Low current RSS is not free future capacity.
    let debt = Math.max(0, agentBytes - (resident - attributed)), spillDebt = 0;
    for (const slot of family.slots.values()) {
      if (slot.childId && !Object.hasOwn(resource.childResidentBytes, slot.childId)) throw new Error("Agent capacity is missing a bound child's measured or prepared residency.");
      // Reserve the part of an admitted runtime not visible in RSS yet. Once
      // resident it is already in family RSS, never charged a second time.
      const observed = slot.childId ? bytes(resource.childResidentBytes[slot.childId]!) : 0;
      debt = bytes(debt + Math.max(0, Math.max(slot.estimatedBytes, agentBytes) - observed));
      // In-flight spill demand remains reserved until child cleanup; a disk
      // estimate does not make additional RAM or enlarge a storage grant.
      spillDebt = bytes(spillDebt + Math.max(slot.spillBytes, spillBytes));
    }
    const guard = Math.min(64 * MIB, Math.max(1, Math.ceil(allocation * 0.02)));
    const room = Math.min(allocation - resident, globalRoom, physicalRoom) - debt - guard;
    const spillRemaining = spillRoom - spillDebt;
    const delta = Math.floor(room / agentBytes);
    const ramCapacity = Math.max(0, family.slots.size + delta);
    const diskDelta = spillBytes ? Math.floor(spillRemaining / spillBytes) : Number.MAX_SAFE_INTEGER;
    const diskCapacity = Math.max(0, family.slots.size + Math.min(diskDelta, Number.MAX_SAFE_INTEGER - family.slots.size));
    const capacity = Math.min(ramCapacity, bytes(diskCapacity));
    return { allocation, agentBytes, spillBytes, capacity, extraSlots: Math.max(0, Math.min(delta, diskDelta)),
      nearLimit: room < 0 || spillRemaining < 0 };
  }

  private requestPause(family: Family, ids: readonly string[]): void {
    // Queue children before parent. Do not await a checkpoint that may itself
    // be waiting for the currently executing parent fork tool to return.
    for (const id of ids) {
      if (family.pauseRequests.has(id) || family.pauseAcknowledged.has(id)) continue;
      const request = Promise.resolve().then(() => this.dependencies.pauseBrain(id)).then(() => { family.pauseAcknowledged.add(id); }, () => {
        family.pauseReason = "A safe pause is still awaiting acknowledgement. No new agent work is admitted.";
        if (family.last) this.publish(family, { ...family.last, paused: true, availableSlots: 0, reason: family.pauseReason });
      });
      family.pauseRequests.set(id, request);
      void request.finally(() => { if (family.pauseRequests.get(id) === request) family.pauseRequests.delete(id); });
    }
  }

  private async refresh(family: Family, enforce: boolean): Promise<{ status: AgentForkStatus; config?: Settings; estimate?: Estimate }> {
    let config: Settings | undefined, estimate: Estimate | undefined;
    try {
      config = settings(await this.dependencies.readConfig(family.rootId));
      const children = [...family.slots.values()].flatMap(slot => slot.childId ? [slot.childId] : []);
      const resources = await this.dependencies.readResources(family.rootId, children);
      estimate = this.estimate(family, resources); family.allocationBytes = estimate.allocation; family.unknown = undefined;
    } catch (error) {
      family.unknown = error instanceof Error ? error.message : "Agent capacity is waiting for verified resource accounting.";
      // Unknown accounting blocks NEW work but does not claim pressure or
      // start unloading every brain after a transient failed measurement.
    }
    // Persistent settings may change even while an unsuccessful OS observation
    // was awaited. Always use the latest saved checkbox/cap before admission.
    try { config = settings(await this.dependencies.readConfig(family.rootId)); }
    catch (error) { config = undefined; family.unknown = error instanceof Error ? error.message : "Agent settings are unavailable."; }
    // A persistent stop/reduction is authoritative even if its resource read
    // failed. Do not leave an explicitly disabled child running for that reason.
    if (enforce && config) {
      const allowed = config.enabled ? config.maximum : 0;
      const surplus = [...family.slots.values()].filter(slot => !slot.sideChat).sort((a, b) => a.ordinal - b.ordinal).slice(allowed);
      for (const slot of surplus) { slot.blocked = true; if (slot.childId) family.childPauses.add(slot.childId); }
      this.requestPause(family, surplus.flatMap(slot => slot.childId ? [slot.childId] : []));
      if (estimate?.nearLimit) {
        family.rootPaused = true;
        family.pauseReason = "The brain family is near its selected allocation or verified physical/spill headroom. Work is preserved; reduce agents or adjust the allocation, then Resume.";
        for (const slot of family.slots.values()) { slot.blocked = true; if (slot.childId) family.childPauses.add(slot.childId); }
        this.requestPause(family, [...family.childPauses, family.rootId]);
      }
    }
    const blockedChildren = [...family.slots.values()].some(slot => slot.blocked);
    const paused = family.rootPaused || blockedChildren || Boolean(family.unknown);
    const activeAgents = family.slots.size, maximum = config?.maximum ?? 1, enabled = config?.enabled ?? false;
    const externalAgents = this.dependencies.externalActiveCount?.(family.rootId) ?? 0;
    if (!Number.isSafeInteger(externalAgents) || externalAgents < 0) throw new Error("Independent agent slot accounting is unavailable.");
    const availableSlots = !paused && enabled && estimate ? Math.max(0, Math.min(maximum - activeAgents - externalAgents, estimate.extraSlots)) : 0;
    const reason = family.unknown ?? family.pauseReason ?? (blockedChildren ? "Agent settings were reduced or disabled. Suspended children retain their slots until safely released; explicitly Resume only after they fit." :
      !enabled ? "Agent forking is off for this brain." : activeAgents >= maximum ? "All configured agent slots are occupied." : estimate?.extraSlots === 0 ? "No additional agent fits the selected allocation and verified headroom." : undefined);
    const status = this.publish(family, { brainId: family.rootId, rootBrainId: family.rootId, enabled, maxConcurrent: maximum,
      activeAgents, capacity: estimate?.capacity ?? null, availableSlots, allocationBytes: estimate?.allocation ?? null,
      estimatedAgentBytes: estimate?.agentBytes ?? null, paused, ...(reason ? { reason } : {}), canReduceAgents: activeAgents > 0,
      policy: config ? agentForkPolicy({ agentForkEnabled: config.enabled, agentMaxConcurrent: config.maximum, agentBranchOverrideEnabled: config.override }) : null });
    return { status, config, estimate };
  }

  async status(brainId: string): Promise<AgentForkStatus> {
    const id = owner(brainId), root = this.rootFor(id);
    return this.exclusive(root, async () => { const family = this.family(root); return { ...(await this.refresh(family, family.tracked || family.slots.size > 0)).status, brainId: id }; });
  }
  async check(brainId: string): Promise<AgentForkStatus> {
    const id = owner(brainId), root = this.rootFor(id);
    return this.exclusive(root, async () => { const family = this.family(root); return { ...(await this.refresh(family, family.tracked || family.slots.size > 0)).status, brainId: id }; });
  }
  async checkAll(brainIds?: readonly string[]): Promise<AgentForkStatus[]> {
    const roots = brainIds ? [...new Set(brainIds.map(id => this.rootFor(id)))].filter(id => this.family(id).tracked || this.family(id).slots.size > 0) :
      [...this.families.values()].filter(family => family.tracked || family.slots.size > 0).map(family => family.rootId);
    return Promise.all(roots.map(id => this.check(id)));
  }

  async acquire(parentId: string, options: { signal?: AbortSignal; branchOverrideRequested?: boolean; temporarySideChat?: true } = {}): Promise<AgentForkLease> {
    const parent = owner(parentId), root = this.rootFor(parent);
    return this.exclusive(root, async () => {
      options.signal?.throwIfAborted();
      if (options.branchOverrideRequested !== undefined && typeof options.branchOverrideRequested !== "boolean") throw new Error("Branch override requests must be explicit.");
      if (this.rootFor(parent) !== root) throw new Error("This agent's exact parent/root binding changed before admission.");
      const family = this.family(root); family.tracked = true;
      const { status, config, estimate } = await this.refresh(family, true);
      options.signal?.throwIfAborted(); this.requireRunnable(parent);
      const sideChat = options.temporarySideChat === true;
      const sideAvailable = sideChat && parent === root && estimate && estimate.extraSlots > 0 &&
        ![...family.slots.values()].some(slot => slot.sideChat);
      if (!config || !estimate || status.paused ||
          (sideChat ? !sideAvailable : !status.enabled || status.availableSlots < 1) || options.branchOverrideRequested && !config.override)
        throw new AgentForkCapacityError({ ...status, brainId: parent }, options.branchOverrideRequested && !config?.override ? "Branch overrides are off for this root brain; inherit the parent settings." : status.reason);
      const slot: Slot = { id: randomUUID(), parentId: parent, ordinal: ++family.ordinal,
        estimatedBytes: estimate.agentBytes, spillBytes: estimate.spillBytes, blocked: false,
        ...(sideChat ? { sideChat: true as const } : {}) };
      family.slots.set(slot.id, slot);
      this.publish(family, { ...status, activeAgents: family.slots.size, availableSlots: Math.max(0, status.availableSlots - 1), canReduceAgents: true });
      return Object.freeze({ id: slot.id, rootBrainId: root,
        bindChild: (childId: string) => this.bind(root, slot, childId),
        release: (releaseOptions?: { closeChild?: boolean }) => this.release(root, slot, releaseOptions) });
    });
  }

  private async bind(root: string, slot: Slot, childId: string): Promise<void> {
    const child = owner(childId);
    return this.exclusive(root, async () => {
      const family = this.family(root);
      if (family.slots.get(slot.id) !== slot) throw new Error("The exact agent reservation was already released.");
      if (slot.childId === child) return;
      const priorFamily = this.families.get(child);
      if (slot.closing || slot.childId || child === root || this.children.has(child) || priorFamily &&
          (priorFamily.tracked || priorFamily.slots.size || priorFamily.rootPaused)) throw new Error("A child cannot replace or combine an existing brain family.");
      if (priorFamily) this.families.delete(child); // A harmless no-load status lookup is not a new family grant.
      slot.childId = child; this.children.set(child, { rootId: root, parentId: slot.parentId, slotId: slot.id });
      const config = settings(await this.dependencies.readConfig(root));
      if (!slot.sideChat && (!config.enabled || [...family.slots.values()].filter(value => !value.sideChat)
          .sort((a, b) => a.ordinal - b.ordinal).indexOf(slot) >= config.maximum)) slot.blocked = true;
      if (slot.blocked || family.rootPaused || family.unknown) {
        family.childPauses.add(child); this.requestPause(family, [child]);
        const reason = "This child was bound for safe cleanup, but current agent settings/capacity do not permit work.";
        const status = this.publish(family, { ...this.view(family, root), paused: true, availableSlots: 0, reason });
        throw new AgentForkCapacityError({ ...status, brainId: child }, reason);
      }
      if (family.last) this.publish(family, { ...family.last }, true);
    });
  }

  private release(root: string, slot: Slot, options: { closeChild?: boolean } = {}): Promise<void> {
    if (slot.releasing) return options.closeChild && !slot.releasingClose
      ? slot.releasing.then(() => this.release(root, slot, options)) : slot.releasing;
    const operation = (async () => {
      const child = await this.exclusive(root, async () => {
        const family = this.family(root);
        if (family.slots.get(slot.id) !== slot) return undefined;
        if (slot.childId && !options.closeChild) return undefined;
        if (slot.childId && [...family.slots.values()].some(other => other.parentId === slot.childId))
          throw new Error("Release this agent's recursive children before releasing their preserved parent.");
        if (slot.childId && !this.dependencies.closeChild) throw new Error("An agent remains accounted until its exact native/host release is acknowledged.");
        slot.closing = true;
        if (!slot.childId) this.forgetSlot(family, slot);
        return slot.childId;
      });
      if (!child) return;
      // Never hold the family mutex while lifecycle cleanup may await the
      // child's final tool/dispatch. Its occupied lease remains until ack.
      try { await this.dependencies.closeChild!(child); }
      catch (error) {
        await this.exclusive(root, async () => {
          const family = this.family(root);
          if (family.slots.get(slot.id) === slot) { slot.closing = false; slot.blocked = true; family.childPauses.add(child); }
        });
        throw error;
      }
      await this.exclusive(root, async () => { this.forgetSlot(this.family(root), slot); });
    })();
    slot.releasing = operation; slot.releasingClose = options.closeChild === true;
    void operation.finally(() => { if (slot.releasing === operation) { slot.releasing = undefined; slot.releasingClose = undefined; } }).catch(() => undefined);
    return operation;
  }

  private forgetSlot(family: Family, slot: Slot): void {
    if (family.slots.get(slot.id) !== slot) return;
    if (slot.childId) { this.children.delete(slot.childId); family.childPauses.delete(slot.childId); family.pauseAcknowledged.delete(slot.childId); }
    family.slots.delete(slot.id);
    if (family.last) this.publish(family, { ...family.last, activeAgents: family.slots.size,
      availableSlots: 0, canReduceAgents: family.slots.size > 0 });
  }

  /** Main calls only after exact native/host release; not a renderer assertion. */
  async confirmedChildUnloaded(childId: string): Promise<void> {
    const child = owner(childId), relation = this.children.get(child);
    if (!relation) return;
    await this.exclusive(relation.rootId, async () => {
      const family = this.family(relation.rootId), slot = family.slots.get(relation.slotId);
      if (!slot || slot.childId !== child) return;
      if ([...family.slots.values()].some(other => other.parentId === child)) { slot.blocked = true; family.childPauses.add(child); return; }
      this.forgetSlot(family, slot);
    });
  }

  async resume(brainId: string): Promise<AgentForkStatus> {
    const id = owner(brainId), root = this.rootFor(id);
    return this.exclusive(root, async () => {
      const family = this.family(root), result = await this.refresh(family, false);
      if (!family.rootPaused && !family.childPauses.size && ![...family.slots.values()].some(slot => slot.blocked)) return { ...result.status, brainId: id };
      if (family.pauseRequests.size || !result.estimate || result.estimate.nearLimit || !result.config ||
          [...family.slots.values()].filter(slot => !slot.sideChat).length > (result.config.enabled ? result.config.maximum : 0))
        return this.publish(family, { ...result.status, brainId: id, paused: true, availableSlots: 0,
          reason: family.pauseRequests.size ? "The safe pause is still reaching its preserved boundary. Resume again after it is acknowledged." : result.status.reason ?? "The complete family does not yet fit; reduce agents or adjust its allocation before Resume." });
      const targets = [...family.childPauses, ...(family.rootPaused ? [root] : [])];
      try {
        for (const target of targets) {
          family.pauseAcknowledged.delete(target);
          await this.explicitResume.run(target, () => this.dependencies.resumeBrain(target));
        }
        family.rootPaused = false; family.pauseReason = undefined; family.unknown = undefined; family.childPauses.clear();
        for (const slot of family.slots.values()) slot.blocked = false;
      } catch {
        family.rootPaused = true; family.pauseReason = "The family could not fully resume; work remains preserved and requires another explicit resource review.";
        this.requestPause(family, targets);
      }
      return { ...(await this.refresh(family, false)).status, brainId: id };
    });
  }
}
