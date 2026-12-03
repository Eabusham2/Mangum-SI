/** Closed native inherited-effect provenance. Parsing never grants execution. */
import { createHash } from "node:crypto";
import { bestWorkDeferredAgentProtocol, bestWorkQueuedNeuralRecipe } from "./bestWorkDeferredProtocol";
import { ultraPointer } from "./executionCheckpointPortability";
import { checkedImaginationChoicePointer, checkedImaginationIntentPointer } from "./ultraInheritedImagination";

type Row = Record<string, any>;
const SHA = /^[a-f0-9]{64}$/, ACTION = /^[a-f0-9]{32}$/, ID = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/;
const matches = (value: unknown, pattern: RegExp): value is string => typeof value === "string" && pattern.test(value);
const object = (value: unknown): Row => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Native inherited provenance requires closed metadata.");
  return value as Row;
};
const exact = (value: Row, names: string[]): boolean => Object.keys(value).sort().join(",") === names.sort().join(",");
const sha = (value: string): string => createHash("sha256").update(value, "utf8").digest("hex");

export function checkedUltraNativeResume(value: unknown, parentId: string): Row {
  const row = object(value), fields = ["format", "version", "currentParent", "currentMetadataSha256", "bindingId"];
  if ([2, 3, 4].includes(row.version)) fields.push("actionAliases");
  if ([3, 4].includes(row.version)) fields.push("effectOutbox", "streamSequenceFloor");
  if (row.version === 4) fields.push("imaginationChoices", "imaginationIntents");
  if (!exact(row, fields) || row.format !== "omni-ultra-connected-resume-source" || ![1, 2, 3, 4].includes(row.version) ||
      !matches(row.currentMetadataSha256, SHA) || !matches(row.bindingId, SHA) || !matches(parentId, ID)) {
    throw new Error("Native inherited resume has another exact source-proof schema.");
  }
  const parent = object(row.currentParent), pointer = ultraPointer(parent.pointer);
  if (!exact(parent, ["format", "version", "pointer", "metadataSha256"]) || parent.format !== "omni-ultra-complete-brain-state" ||
      parent.version !== 1 || !matches(parent.metadataSha256, SHA) || pointer.owner !== "brain-ultra-complete:" + sha(parentId)) {
    throw new Error("Native inherited resume belongs to another complete CURRENT parent.");
  }
  if ([2, 3, 4].includes(row.version)) {
    if (!Array.isArray(row.actionAliases)) throw new Error("Native inherited action aliases require a closed list.");
    const sources = new Set<string>(), roots = new Set<string>();
    for (const raw of row.actionAliases) {
      const alias = object(raw);
      if (!exact(alias, ["sourceActionId", "rootActionId", "rootBrainId", "rootTurnId", "rootExecutionId"]) ||
          !matches(alias.sourceActionId, ACTION) || !matches(alias.rootActionId, ACTION) || !matches(alias.rootBrainId, ID) ||
          !matches(alias.rootTurnId, ID) || !matches(alias.rootExecutionId, SHA) || sources.has(alias.sourceActionId) || roots.has(alias.rootActionId) ||
          alias.rootActionId !== sha(JSON.stringify(["inherited-new-effect-1", alias.rootBrainId, alias.rootExecutionId, alias.sourceActionId])).slice(0, 32)) {
        throw new Error("Native inherited aliases duplicate or change an original effect identity.");
      }
      sources.add(alias.sourceActionId); roots.add(alias.rootActionId);
    }
    if ([3, 4].includes(row.version)) {
      if (!Number.isSafeInteger(row.streamSequenceFloor) || row.streamSequenceFloor < 0 || !Array.isArray(row.effectOutbox)) {
        throw new Error("Native effect outbox needs its exact issued stream frontier.");
      }
      const seen = new Set<string>(); let previous = -1;
      for (const raw of row.effectOutbox) {
        const entry = object(raw);
        if (!exact(entry, ["sourceActionId", "streamSequence"]) || typeof entry.sourceActionId !== "string" ||
            !sources.has(entry.sourceActionId) || seen.has(entry.sourceActionId) || !Number.isSafeInteger(entry.streamSequence) ||
            entry.streamSequence <= previous || entry.streamSequence > row.streamSequenceFloor) {
          throw new Error("Native effect outbox duplicated or changed its sealed action/stream identity.");
        }
        seen.add(entry.sourceActionId); previous = entry.streamSequence;
      }
    }
    if (row.version === 4) {
      if (!Array.isArray(row.imaginationChoices) || !Array.isArray(row.imaginationIntents)) throw new Error("Native imagination source pointers are not closed lists.");
      const choices = new Set<string>(), intents = new Set<string>();
      for (const raw of row.imaginationChoices) {
        const choice = checkedImaginationChoicePointer(raw);
        if (choices.has(choice.fingerprint)) throw new Error("Native imagination duplicated an original producer.");
        choices.add(choice.fingerprint);
      }
      for (const raw of row.imaginationIntents) {
        const intent = checkedImaginationIntentPointer(raw);
        if (intent.participant !== undefined && intent.participant !== null && intent.participant.sourceBrainId !== parentId) {
          throw new Error("Native selected participant changed its original private child author.");
        }
        if (intents.has(intent.sourceActionId)) throw new Error("Native imagination intent duplicated its original selected identity.");
        intents.add(intent.sourceActionId);
      }
    }
  }
  return row;
}

function encodedMap(value: unknown): Row | undefined {
  if (!value || typeof value !== "object" || Array.isArray(value)) return;
  const row = value as Row;
  if (row.kind !== "map" || !Array.isArray(row.entries)) return;
  const result = Object.create(null) as Row;
  for (const pair of row.entries) {
    if (!Array.isArray(pair) || pair.length !== 2 || typeof pair[0] !== "string" || Object.hasOwn(result, pair[0])) {
      throw new Error("Native inherited encoded metadata has duplicate or malformed keys.");
    }
    result[pair[0]] = pair[1];
  }
  return result;
}
const route = (action: Row): unknown[] => [action.kind ?? null, action.toolId ?? null, action.action ?? null];

/** The few selected Best Work return lanes authenticated by the saved worker. */
function bestWorkProtocol(action: Row, args: Row, encoded = false): string[] | undefined {
  const deferred = action.bestWorkDeferredResult === true, inline = action.bestWorkInlineResult === true;
  if (!deferred && !inline) return;
  const deferredRoute = deferred && !inline ? bestWorkDeferredAgentProtocol(action, args) : undefined;
  if (deferredRoute) return [...deferredRoute];
  if (inline && !deferred) {
    if (action.kind === "agent" && action.toolId === "agent.fork" && action.action === "start" && args.backend === "helper")
      return ["agent.fork", "start"];
    if (action.kind === "learn" && args.inputs != null) return ["data.learn", "start"];
    if (action.kind === "evolve" && action.action === "propose" && typeof args.objective === "string" &&
        !!args.objective.trim() && !args.objective.includes("\0")) {
      const weightPatch = encoded ? encodedMap(args.weightPatch) : args.weightPatch;
      if (action.toolId === "brain.weights" && weightPatch && typeof weightPatch === "object" && !Array.isArray(weightPatch))
        return ["brain.weights", "propose"];
      if (action.toolId === "source.self-modify" && bestWorkQueuedNeuralRecipe(args))
        return ["source.self-modify", "propose"];
    }
  }
  throw new Error("Invalid encoded inherited Best Work return route.");
}

function regularObservationProtocol(raw: unknown[] | undefined, imagination: boolean): string[] | undefined {
  if (!raw || (raw[0] !== "tool" && !(imagination && raw[0] === "imagine" && raw[1] === "modality.imagine" && raw[2] === "generate")) ||
      typeof raw[1] !== "string" || typeof raw[2] !== "string") return;
  return [raw[1] === "windows.files" ? "system.files" : raw[1] === "windows.powershell" ? "system.shell" : raw[1], raw[2]];
}

function selectedOperands(action: Row, args: Row, protocol?: string[]): string | undefined {
  if (action.bestWorkDeferredResult === true && protocol?.[0] === "agent.fork" && protocol[1] === "start") {
    return JSON.stringify([args.objective, args.workers, args.bestWorkEnabled]);
  }
  if (action.bestWorkInlineResult === true && protocol?.[0] === "source.self-modify") return bestWorkQueuedNeuralRecipe(args);
}
const changedOperands = (protocol?: string[]) => new Error("Native inherited effect changed its " +
  (protocol?.[0] === "source.self-modify" ? "selected candidate recipe." : "selected Start operands."));

export function checkedUltraAliasReceipts(proof: unknown, selected: Row, original: Row): void {
  const value = checkedUltraNativeResume(proof, selected.brainId);
  if (value.version === 1) return; // archival schema; unresolved new tools require v3 in the worker
  const turn = selected.frontier.turnId, receipts = new Map<string, unknown[]>(), bestWorkProtocols = new Map<string, string[]>();
  const boundOperands = new Map<string, string>();
  let nodes = 0;
  const visit = (raw: unknown, depth = 0): void => {
    if (depth > 128 || ++nodes > 1_000_000) throw new Error("Native inherited action metadata exceeds its bounded nesting contract.");
    if (!raw || typeof raw !== "object" || Array.isArray(raw)) return;
    const map = encodedMap(raw);
    if (map) {
      if (map.turnId === turn && Object.hasOwn(map, "actions")) {
        const actions = encodedMap(map.actions);
        if (actions) for (const [fingerprint, rawAction] of Object.entries(actions)) {
          const action = encodedMap(rawAction), expected = sha(turn + ":" + fingerprint).slice(0, 32);
          if (!action || !SHA.test(fingerprint) || action.actionId !== expected || route(action).some(item => item !== null && typeof item !== "string")) {
            throw new Error("Native inherited encoded action ledger changed its original effect receipt.");
          }
          const previous = receipts.get(expected), current = route(action);
          if (previous && JSON.stringify(previous) !== JSON.stringify(current)) throw new Error("Native inherited effect has conflicting source routes.");
          const args = encodedMap(action.arguments) ?? {}, protocol = bestWorkProtocol(action, args, true);
          const operands = selectedOperands(action, args, protocol);
          if (previous && JSON.stringify(bestWorkProtocols.get(expected)) !== JSON.stringify(protocol)) {
            throw new Error("Native inherited effect has conflicting Best Work return routes.");
          }
          if (previous && boundOperands.get(expected) !== operands) throw changedOperands(protocol);
          if (protocol) bestWorkProtocols.set(expected, protocol);
          if (operands !== undefined) boundOperands.set(expected, operands);
          receipts.set(expected, current);
        }
      }
      for (const item of Object.values(map)) visit(item, depth + 1);
    } else if (["list", "tuple"].includes((raw as Row).kind)) {
      if (!Array.isArray((raw as Row).items)) throw new Error("Native inherited encoded sequence has no closed items.");
      for (const item of (raw as Row).items) visit(item, depth + 1);
    }
  };
  visit(selected.payload);
  if (!Array.isArray(selected.worker.actions) || !Array.isArray(original.worker.actions)) throw new Error("Native inherited worker actions are not closed receipts.");
  const known = new Set<string>(), deferredBestWork = new Set<string>();
  for (const raw of selected.worker.actions) {
    const action = object(raw), id = action.actionId ?? action.id;
    if (known.has(id) || !receipts.has(id) || JSON.stringify(route(action)) !== JSON.stringify(receipts.get(id))) {
      throw new Error("Native current worker action is not its original encoded source-ledger receipt.");
    }
    const args = action.arguments == null ? {} : object(action.arguments), protocol = bestWorkProtocol(action, args);
    if (JSON.stringify(protocol) !== JSON.stringify(bestWorkProtocols.get(id))) {
      throw new Error("Native current worker action changed its original encoded Best Work return route.");
    }
    if (selectedOperands(action, args, protocol) !== boundOperands.get(id)) {
      throw changedOperands(protocol);
    }
    if (action.bestWorkDeferredResult === true) deferredBestWork.add(id);
    known.add(id);
  }
  const previous = new Set(original.worker.actions.map((raw: unknown) => { const action = object(raw); return action.actionId ?? action.id; }));
  const aliases = new Set<string>(value.actionAliases.map((row: Row) => row.sourceActionId));
  if ([...aliases].some(id => !known.has(id)) || [...known].some(id => !previous.has(id) && !aliases.has(id))) {
    throw new Error("Native effect aliases omit a published source action or invent a new one.");
  }
  if (value.version < 4 && [...aliases].some(id => deferredBestWork.has(id))) {
    throw new Error("Native Best Work deferred return routes require their sealed v4 outbox.");
  }
  const inbox = selected.worker.inbox == null ? undefined : object(selected.worker.inbox);
  const observedReceipts = inbox === undefined ? {} : object(inbox.receipts);
  if ([3, 4].includes(value.version)) {
    const observed = new Set(Object.values(observedReceipts).flatMap((raw: unknown) =>
      raw && typeof raw === "object" && !Array.isArray(raw) ? [(raw as Row).neuralActionId] : []));
    const protocolFor = (id: string) => (value.version === 4 ? bestWorkProtocols.get(id) : undefined) ??
      regularObservationProtocol(receipts.get(id), value.version === 4);
    const expected = inbox?.expected, awaiting = inbox?.awaiting;
    if (expected && typeof expected === "object" && !Array.isArray(expected) && Array.isArray(awaiting)) {
      const pending = new Set(awaiting);
      for (const [id, protocol] of Object.entries(expected)) if (!pending.has(id) && Array.isArray(protocol) &&
          JSON.stringify(protocolFor(id)) === JSON.stringify(protocol)) observed.add(id);
    }
    const unresolved = new Set([...aliases].filter(id => protocolFor(id) !== undefined && !observed.has(id)));
    if (unresolved.size && inbox === undefined) throw new Error("Native unresolved tool outbox needs its exact saved inbox owner.");
    const issued = new Set<string>(value.effectOutbox.map((entry: Row) => entry.sourceActionId));
    if (issued.size !== unresolved.size || [...unresolved].some(id => !issued.has(id)) ||
        !Number.isSafeInteger(selected.worker.lastStreamSequence) || selected.worker.lastStreamSequence < -1 ||
        value.streamSequenceFloor < selected.worker.lastStreamSequence) {
      throw new Error("Native effect outbox omits an unresolved tool or reuses its issued stream frontier.");
    }
  }
  if (value.version === 4) {
    const imagined = new Set([...aliases].filter(id => receipts.get(id)?.[0] === "imagine"));
    const intents = new Set<string>(value.imaginationIntents.map((entry: Row) => entry.sourceActionId));
    if ([...imagined].some(id => !intents.has(id)) || [...intents].some(id => !receipts.has(id))) {
      throw new Error("Native imagination intents differ from their actual selected source ledgers/aliases.");
    }
  }
}
