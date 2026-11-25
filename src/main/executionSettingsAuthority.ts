import { AsyncLocalStorage } from "node:async_hooks";
import type { EngineRequestContext } from "./engineSupervisor";
import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";

type Authority = Pick<HostActionOriginAuthority, "signal" | "assertCurrent">;
const current = new AsyncLocalStorage<Authority>();
async function check(authority: Authority): Promise<void> {
  authority.signal.throwIfAborted(); await authority.assertCurrent(); authority.signal.throwIfAborted();
}
/** Main-only dynamic authority, never a model operand or a saved grant. */
export function withExecutionSettingsAuthority<T>(authority: Authority, work: () => Promise<T>): Promise<T> {
  const signal = authority.signal, assertCurrent = authority.assertCurrent;
  if (!signal || typeof signal.throwIfAborted !== "function" || typeof assertCurrent !== "function")
    throw new Error("Native settings require their actual Main authority.");
  const captured = Object.freeze({ signal, assertCurrent: async () => {
    if (authority.signal !== signal || authority.assertCurrent !== assertCurrent) throw new Error("Native settings authority changed while waiting.");
    await assertCurrent.call(authority);
  } });
  return current.run(captured, async () => { await check(captured); return work(); });
}
export async function guardedExecutionDispatch<T>(work: (signal: AbortSignal, context: EngineRequestContext) => Promise<T>,
  signal: AbortSignal, context: EngineRequestContext): Promise<T> {
  const authority = current.getStore();
  if (!authority) return work(signal, context);
  await check(authority);
  const before = context.beforeDispatch;
  return work(AbortSignal.any([signal, authority.signal]), { ...context, beforeDispatch: async () => {
    await check(authority); await before?.(); await check(authority);
  } });
}
/** Topology is metadata/probing, not a completed native setting effect. */
export async function guardedExecutionMetadata<T>(work: (signal: AbortSignal, context: EngineRequestContext) => Promise<T>,
  signal: AbortSignal, context: EngineRequestContext): Promise<T> {
  const authority = current.getStore(), result = await guardedExecutionDispatch(work, signal, context);
  if (authority) await check(authority);
  return result;
}
export async function guardedExecutionControl<T>(work: () => Promise<T>): Promise<T> {
  const authority = current.getStore();
  if (authority) await check(authority);
  // Once dispatched, retain its real receipt even if access changes while an
  // already-started flags-only Stop settles. It is not new effect authority.
  return work();
}
