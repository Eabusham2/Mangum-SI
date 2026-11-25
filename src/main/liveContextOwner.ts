import { contextObservation, type NativeContextMeasurement, type NativeContextObservation } from "../shared/liveContextTelemetry";

export interface LiveContextOwner {
  brainId: string; turnId: string; chatDispatched: boolean; outputEnded: boolean;
  steerSuccessor?: string; detached?: unknown; inputSignal?: Pick<AbortSignal, "aborted">;
  contextMeasurement?: NativeContextMeasurement;
}
function active(owner: LiveContextOwner): boolean {
  return owner.chatDispatched && !owner.outputEnded && !owner.steerSuccessor && !owner.detached && !owner.inputSignal?.aborted;
}
export function acceptOwnedContext(current: LiveContextOwner | undefined, expected: LiveContextOwner | undefined,
  measurement: NativeContextMeasurement): boolean {
  if (!current || current !== expected || !active(current) || current.brainId !== measurement.brainId || current.turnId !== measurement.turnId) return false;
  const prior = current.contextMeasurement;
  if (prior && (measurement.nativeSequence <= prior.nativeSequence || measurement.attentionEpoch < prior.attentionEpoch)) return false;
  current.contextMeasurement = measurement;
  return true;
}
export function ownedContextObservation(brainId: string, owners: Iterable<LiveContextOwner>, now = Date.now()): NativeContextObservation | undefined {
  const eligible = [...owners].filter(owner => owner.brainId === brainId && active(owner));
  // Ambiguous concurrent owners are not a license to add or guess occupancy.
  if (eligible.length !== 1 || !eligible[0]!.contextMeasurement) return undefined;
  return contextObservation(eligible[0]!.contextMeasurement!, now);
}
