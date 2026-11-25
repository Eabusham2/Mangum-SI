import type { ExternalAgentResourceRequest, ExternalAgentResourceLease } from "./externalAgentService";

export class ExternalAgentResourcePressure extends Error {
  constructor(message = "Helpers are close to the selected RCC allocation. Reduce active agents or increase allocation, then continue.") {
    super(message); this.name = "ExternalAgentResourcePressure";
  }
}
export interface ExternalAgentResourceSample {
  verified: boolean;
  allocationBytes: number;
  residentBytes: number;
  headroomBytes: number;
  nativeAgents: number;
  maximumAgents: number;
}
interface Reservation { brainId: string; agentId: string; host: number; model: number; modelKey: string; running: boolean }
/** A shared server model is charged once; transcript/tool buffers remain per agent. */
export class ExternalAgentResourcePool {
  private readonly reservations = new Map<symbol, Reservation>();
  private tail: Promise<unknown> = Promise.resolve();
  constructor(private readonly options: { sample(brainId: string): Promise<ExternalAgentResourceSample>; admit(bytes: number): Promise<void> }) {}
  private serial<T>(operation: () => Promise<T>): Promise<T> {
    const next = this.tail.then(operation, operation); this.tail = next.then(() => undefined, () => undefined); return next;
  }
  reserved(brainId: string): number {
    const models = new Map<string, number>(); let host = 0;
    for (const value of this.reservations.values()) if (value.brainId === brainId) {
      host += value.host; models.set(value.modelKey, Math.max(value.model, models.get(value.modelKey) ?? 0));
    }
    return host + [...models.values()].reduce((sum, value) => sum + value, 0);
  }
  count(brainId: string): number { return [...this.reservations.values()].filter(value => value.brainId === brainId && value.running).length; }
  private allReserved(): number {
    const models = new Map<string, number>(); let host = 0;
    for (const value of this.reservations.values()) { host += value.host; models.set(value.modelKey, Math.max(value.model, models.get(value.modelKey) ?? 0)); }
    return host + [...models.values()].reduce((sum, value) => sum + value, 0);
  }
  private async check(row: Reservation, previous: number, newSlot: boolean): Promise<void> {
    const sample = await this.options.sample(row.brainId);
    if (!sample.verified || ![sample.allocationBytes, sample.residentBytes, sample.headroomBytes, sample.nativeAgents, sample.maximumAgents].every(Number.isSafeInteger) ||
        sample.allocationBytes <= 0 || sample.residentBytes < 0 || sample.headroomBytes < 0 || sample.nativeAgents < 0 || sample.maximumAgents < 1)
      throw new ExternalAgentResourcePressure("Current RCC usage cannot be verified. Review allocation before continuing helpers.");
    const total = this.reserved(row.brainId);
    if (sample.residentBytes + total >= Math.floor(sample.allocationBytes * .9) || this.allReserved() > sample.headroomBytes ||
        newSlot && sample.nativeAgents + this.count(row.brainId) > sample.maximumAgents) throw new ExternalAgentResourcePressure();
    await this.options.admit(Math.max(0, total - previous));
  }
  async acquire(request: ExternalAgentResourceRequest, signal: AbortSignal): Promise<ExternalAgentResourceLease> {
    const model = request.purpose !== "history" && request.kind !== "api" ? request.localModelBytes : 0;
    if (model === null || !Number.isSafeInteger(model) || model < 0 || request.kind === "local" && request.purpose !== "history" && model === 0)
      throw new ExternalAgentResourcePressure("Set this local helper's model memory reservation in its connection settings before starting an agent.");
    if (!Number.isSafeInteger(request.hostBytes) || request.hostBytes < 0) throw new Error("Invalid helper context reservation.");
    const key = Symbol("helper-rcc"), modelKey = (request as ExternalAgentResourceRequest & { modelKey?: string }).modelKey;
    const row: Reservation = { brainId: request.brainId, agentId: request.agentId, host: request.hostBytes, model,
      modelKey: modelKey || request.agentId, running: request.purpose === "run" };
    await this.serial(async () => {
      signal.throwIfAborted(); const previous = this.reserved(row.brainId); this.reservations.set(key, row);
      try { await this.check(row, previous, row.running); signal.throwIfAborted(); }
      catch (error) { this.reservations.delete(key); throw error; }
    });
    return {
      check: hostBytes => this.serial(async () => {
        signal.throwIfAborted(); if (!this.reservations.has(key)) throw new Error("This helper reservation was released.");
        if (!Number.isSafeInteger(hostBytes) || hostBytes < 0) throw new Error("Invalid helper context reservation.");
        const previous = this.reserved(row.brainId), before = row.host; row.host = hostBytes;
        try { await this.check(row, previous, false); signal.throwIfAborted(); }
        catch (error) { row.host = before; throw error; }
      }),
      release: () => this.serial(async () => { this.reservations.delete(key); })
    };
  }
}
