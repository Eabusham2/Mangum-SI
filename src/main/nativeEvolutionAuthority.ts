import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";
import type { InstanceLifecycleController, InstanceRuntimeReplacement } from "./instanceLifecycleController";

interface IssuedAuthority {
  readonly issuer: object;
  readonly job: object;
  readonly brainId: string;
  readonly authority: HostActionOriginAuthority;
  readonly revision: string;
  readonly signal: AbortSignal;
  readonly originalCheck: HostActionOriginAuthority["assertCurrent"];
  readonly requireCurrent: () => Promise<void>;
  readonly requireLoaded: () => Promise<void>;
  readonly isCurrent: () => boolean;
}
const issued = new WeakMap<HostActionOriginAuthority, IssuedAuthority>();
const transfers = new WeakMap<InstanceRuntimeReplacement, {
  entry: IssuedAuthority; lifecycle: InstanceLifecycleController; active: boolean;
}>();

/** Called only by the actual main-owned tool job, never from persisted input. */
export function registerNativeEvolutionAuthority(authority: HostActionOriginAuthority,
  source: Omit<IssuedAuthority, "authority" | "revision" | "signal" | "originalCheck">): () => void {
  if (issued.has(authority)) throw new Error("Native tool authority is already owned.");
  const entry: IssuedAuthority = Object.freeze({ ...source, authority, revision: authority.revision,
    signal: authority.signal, originalCheck: authority.assertCurrent });
  issued.set(authority, entry);
  return () => { if (issued.get(authority) === entry) issued.delete(authority); };
}

export interface NativeEvolutionAuthorityTransfer {
  assertCurrent(): Promise<void>;
  close(): void;
}

/** Exchanges only the loaded-boundary condition for this exact acknowledged
 * replacement operation. Permissions, source/origin and Stop remain live. */
export async function transferNativeEvolutionAuthority(authority: HostActionOriginAuthority,
  lifecycle: InstanceLifecycleController, token: InstanceRuntimeReplacement): Promise<NativeEvolutionAuthorityTransfer> {
  const entry = issued.get(authority);
  if (!entry || entry.brainId !== token.brainId || transfers.has(token)) throw new Error("Runtime replacement has no exact live native tool job.");
  const checkIdentity = (): void => {
    if (issued.get(authority) !== entry || !entry.isCurrent() || authority.revision !== entry.revision ||
        authority.signal !== entry.signal || authority.assertCurrent !== entry.originalCheck) throw new Error("Native replacement source custody changed.");
    entry.signal.throwIfAborted(); lifecycle.requireRuntimeReplacement(token);
  };
  checkIdentity(); await authority.assertCurrent(); checkIdentity();
  if (lifecycle.runtimeReplacementPhase(token) !== "captured" || !lifecycle.runtimeReplacementWasLoaded(token)) {
    throw new Error("A native tool may transfer only its actually loaded owner before replacement starts.");
  }
  const state = { entry, lifecycle, active: true };
  transfers.set(token, state);
  return Object.freeze({
    assertCurrent: async (): Promise<void> => {
      if (!state.active || transfers.get(token) !== state) throw new Error("Native replacement authority has retired.");
      checkIdentity(); await entry.requireCurrent(); checkIdentity();
      if (lifecycle.runtimeReplacementPhase(token) === "captured") await entry.requireLoaded();
      checkIdentity();
    },
    close: (): void => { state.active = false; if (transfers.get(token) === state) transfers.delete(token); }
  });
}

/** An own suspend/recovery boundary may retain exactly one transferred live
 * job. External Unload, Stop, policy changes and other jobs get no exception. */
export function nativeEvolutionJobRetained(issuer: object, job: object, brainId: string,
  token: InstanceRuntimeReplacement | undefined): boolean {
  if (!token || token.brainId !== brainId) return false;
  const state = transfers.get(token), entry = state?.entry;
  if (!state?.active || !entry || entry.issuer !== issuer || entry.job !== job || entry.brainId !== brainId ||
      issued.get(entry.authority) !== entry || !entry.isCurrent() || entry.signal.aborted) return false;
  try { return state.lifecycle.runtimeReplacementPhase(token) !== "captured"; } catch { return false; }
}
