import { randomUUID } from "node:crypto";
import { checkedUltraToolTiming, type UltraToolTiming } from "../shared/ultraToolTiming";

// One actual process clock domain. A restored receipt keeps its original
// namespace; a later process cannot compare its absolute ticks to this one.
const clockId = randomUUID();
interface Dispatch { readonly brainId: string; readonly executionId: string }
const active = new WeakMap<Dispatch, { start: number; receipt?: Readonly<UltraToolTiming> }>();
const now = () => {
  const value = Number(process.hrtime.bigint() / 1000n);
  if (!Number.isSafeInteger(value) || value < 0) throw new Error("Physical tool clock exceeds its exact receipt range.");
  return value;
};

/** Called only by trusted dispatch after the actual Ultra tier was resolved. */
export function beginUltraToolDispatch(brainId: string, executionId: string): Dispatch {
  const dispatch = Object.freeze({ brainId, executionId });
  active.set(dispatch, { start: now() });
  return dispatch;
}

export function finishUltraToolDispatch(dispatch: Dispatch): Readonly<UltraToolTiming> {
  const state = active.get(dispatch);
  if (!state) throw new Error("Tool interval needs its main-issued dispatch owner.");
  if (!state.receipt) {
    const completedMicros = now();
    state.receipt = checkedUltraToolTiming({ format: "omni-ultra-monotonic-tool-interval", version: 1,
      brainId: dispatch.brainId, executionId: dispatch.executionId, clockId,
      dispatchMicros: state.start, completedMicros, elapsedMicros: completedMicros - state.start });
  }
  return state.receipt;
}
