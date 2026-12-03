import { createHash } from "node:crypto";
import { describe, expect, it } from "vitest";
import { checkedUltraAliasReceipts, checkedUltraNativeResume } from "../src/main/ultraConnectedResume";

// Closed metadata protocol fixtures only, not runnable brains or permissions.
const hash = (text: string): string => createHash("sha256").update(text, "utf8").digest("hex");
const map = (value: Record<string, unknown>): unknown => ({ kind: "map", entries: Object.entries(value) });
function fixture() {
  const brainId = "source", turnId = "original-turn", fingerprint = "a".repeat(64);
  const sourceActionId = hash(turnId + ":" + fingerprint).slice(0, 32);
  const action = { actionId: sourceActionId, kind: "tool", toolId: "web.search", action: "search" };
  const rootBrainId = "connected-brain", rootExecutionId = "e".repeat(64);
  const proof = { format: "omni-ultra-connected-resume-source", version: 2,
    currentParent: { format: "omni-ultra-complete-brain-state", version: 1,
      pointer: { format: "omni-ultra-state-pointer", version: 1,
        owner: "brain-ultra-complete:" + hash(brainId), generation: "gen-" + "b".repeat(32),
        revision: 7, manifestSha256: "c".repeat(64) }, metadataSha256: "d".repeat(64) },
    currentMetadataSha256: "f".repeat(64), bindingId: "1".repeat(64),
    actionAliases: [{ sourceActionId, rootBrainId, rootTurnId: "connected-turn", rootExecutionId,
      rootActionId: hash(JSON.stringify(["inherited-new-effect-1", rootBrainId, rootExecutionId, sourceActionId])).slice(0, 32) }] };
  const selected = { brainId, frontier: { turnId }, worker: { actions: [action], inbox: { receipts: {} as Record<string, unknown> }, lastStreamSequence: 0 },
    payload: map({ turnId, actions: map({ [fingerprint]: map(action) }) }) };
  const original = { worker: { actions: [] } };
  return { proof, selected, original, sourceActionId, action, fingerprint, turnId };
}

describe("native connected resume provenance", () => {
  it("preserves an empty archival null inbox without granting unresolved tool delivery", () => {
    const f = fixture(), selected = { ...f.selected, worker: { actions: [], inbox: null, lastStreamSequence: 0 },
      payload: map({ turnId: f.turnId, actions: map({}) }) }, proof = { ...f.proof, actionAliases: [] };
    expect(() => checkedUltraAliasReceipts(proof, selected, f.original)).not.toThrow();
    expect(() => checkedUltraAliasReceipts({ ...proof, version: 3, effectOutbox: [], streamSequenceFloor: 0 }, selected, f.original)).not.toThrow();
    expect(() => checkedUltraAliasReceipts({ ...f.proof, version: 3, effectOutbox: [{ sourceActionId: f.sourceActionId, streamSequence: 1 }],
      streamSequenceFloor: 1 }, { ...f.selected, worker: { ...f.selected.worker, inbox: null } }, f.original)).toThrow(/inbox owner/);
  });
  it("strictly orders distinct reserved tool sequences rather than just checking duplicate IDs", () => {
    const f = fixture(), fingerprint = "b".repeat(64), secondId = hash(f.turnId + ":" + fingerprint).slice(0, 32);
    const second = { ...f.action, actionId: secondId }, firstAlias = f.proof.actionAliases[0]!;
    const alias = { ...firstAlias, sourceActionId: secondId,
      rootActionId: hash(JSON.stringify(["inherited-new-effect-1", firstAlias.rootBrainId, firstAlias.rootExecutionId, secondId])).slice(0, 32) };
    const selected = { ...f.selected, worker: { ...f.selected.worker, actions: [f.action, second] },
      payload: map({ turnId: f.turnId, actions: map({ [f.fingerprint]: map(f.action), [fingerprint]: map(second) }) }) };
    const proof = { ...f.proof, version: 3, actionAliases: [firstAlias, alias], streamSequenceFloor: 4,
      effectOutbox: [{ sourceActionId: f.sourceActionId, streamSequence: 2 }, { sourceActionId: secondId, streamSequence: 4 }] };
    expect(() => checkedUltraAliasReceipts(proof, selected, f.original)).not.toThrow();
    expect(() => checkedUltraNativeResume({ ...proof, effectOutbox: [...proof.effectOutbox].reverse() }, "source")).toThrow(/outbox/);
  });
  it("binds the exact unresolved tool outbox and retains its issued stream floor", () => {
    const f = fixture(), proof = { ...f.proof, version: 3, streamSequenceFloor: 4,
      effectOutbox: [{ sourceActionId: f.sourceActionId, streamSequence: 4 }] };
    expect(checkedUltraNativeResume(proof, "source")).toBe(proof);
    expect(() => checkedUltraAliasReceipts(proof, f.selected, f.original)).not.toThrow();
    f.selected.worker.inbox.receipts.actual = { neuralActionId: f.sourceActionId };
    expect(() => checkedUltraAliasReceipts(proof, f.selected, f.original)).toThrow(/outbox/);
    const retired = { ...proof, effectOutbox: [] };
    expect(() => checkedUltraAliasReceipts(retired, f.selected, f.original)).not.toThrow();
    f.selected.worker.lastStreamSequence = 5;
    expect(() => checkedUltraAliasReceipts(retired, f.selected, f.original)).toThrow(/stream frontier/);
  });
  it.each(["spawn", "start"] as const)("seals an inherited %s until its exact result or no-result completion", operation => {
    const f = fixture();
    const args = { objective: "Review the evidence", ...(operation === "start" ? { workers: 2, bestWorkEnabled: false } : {}) };
    const action = { actionId: f.sourceActionId, kind: "agent", toolId: "agent.fork", action: operation,
      arguments: args, bestWorkDeferredResult: true };
    const inbox = { receipts: {}, expected: { [action.actionId]: ["agent.fork", operation] }, awaiting: [action.actionId] };
    const selected = { ...f.selected, worker: { ...f.selected.worker, actions: [action], inbox },
      payload: map({ turnId: f.turnId, actions: map({ [f.fingerprint]: map({ ...action, arguments: map(args) }) }) }) };
    const proof = { ...f.proof, version: 4, streamSequenceFloor: 4, imaginationChoices: [], imaginationIntents: [],
      effectOutbox: [{ sourceActionId: action.actionId, streamSequence: 4 }] };
    expect(() => checkedUltraAliasReceipts(f.proof, selected, f.original)).toThrow(/sealed v4 outbox/);
    expect(() => checkedUltraAliasReceipts(proof, selected, f.original)).not.toThrow();
    expect(() => checkedUltraAliasReceipts({ ...proof, effectOutbox: [] }, selected, f.original)).toThrow(/outbox/);
    expect(() => checkedUltraAliasReceipts(proof, { ...selected, worker: { ...selected.worker,
      actions: [{ ...action, bestWorkDeferredResult: false }] } }, f.original)).toThrow(/encoded Best Work return route/);
    if (operation === "start") {
      for (const replaced of [{ workers: 3 }, { bestWorkEnabled: true }, { objective: "Changed objective" }]) {
        expect(() => checkedUltraAliasReceipts(proof, { ...selected, worker: { ...selected.worker,
          actions: [{ ...action, arguments: { ...args, ...replaced } }] } }, f.original)).toThrow(/selected Start operands/);
      }
      for (const invalid of [{ workers: true }, { bestWorkEnabled: "true" }, { backend: "helper" }]) {
        expect(() => checkedUltraAliasReceipts(proof, { ...selected, worker: { ...selected.worker,
          actions: [{ ...action, arguments: { ...args, ...invalid } }] } }, f.original)).toThrow(/encoded inherited Best Work return route/);
      }
    }
    inbox.awaiting = [];
    if (operation === "start") {
      inbox.expected[action.actionId] = ["agent.fork", "spawn"];
      expect(() => checkedUltraAliasReceipts({ ...proof, effectOutbox: [] }, selected, f.original)).toThrow(/outbox/);
      inbox.expected[action.actionId] = ["agent.fork", "start"];
    }
    expect(() => checkedUltraAliasReceipts({ ...proof, effectOutbox: [] }, selected, f.original)).not.toThrow();
    expect(() => checkedUltraAliasReceipts(proof, selected, f.original)).toThrow(/outbox/);
  });
  it.each([
    ["brain.weights", { objective: "Evaluate a candidate", weightPatch: { format: "fixture" } }, { weightPatch: [] }],
    ["source.self-modify", { objective: "Evaluate a candidate", candidateKind: "neural", practice: true }, { sourceEdits: [] }],
    ["source.self-modify", { objective: "Evaluate a candidate", candidateKind: "neural", nap: true }, { sourceEdits: [] }]
  ])("recognizes only the saved %s queue proposal receipt", (toolId, args, forged) => {
    const f = fixture();
    const action = { actionId: f.sourceActionId, kind: "evolve", toolId, action: "propose", arguments: args, bestWorkInlineResult: true };
    const argsToEncode = { ...args, ...("weightPatch" in args && args.weightPatch ? { weightPatch: map(args.weightPatch) } : {}) };
    const inbox = { receipts: {}, expected: { [action.actionId]: [toolId, "propose"] }, awaiting: [action.actionId] };
    const selected = { ...f.selected, worker: { ...f.selected.worker, actions: [action], inbox },
      payload: map({ turnId: f.turnId, actions: map({ [f.fingerprint]: map({ ...action, arguments: map(argsToEncode) }) }) }) };
    const proof = { ...f.proof, version: 4, streamSequenceFloor: 4, imaginationChoices: [], imaginationIntents: [],
      effectOutbox: [{ sourceActionId: action.actionId, streamSequence: 4 }] };
    expect(() => checkedUltraAliasReceipts(proof, selected, f.original)).not.toThrow();
    expect(() => checkedUltraAliasReceipts(proof, { ...selected, worker: { ...selected.worker,
      actions: [{ ...action, arguments: { ...args, ...forged } }] } }, f.original)).toThrow(/encoded inherited Best Work return route/);
    if (toolId === "source.self-modify") {
      const swapped = { objective: args.objective, candidateKind: "neural", ["nap" in args ? "practice" : "nap"]: true };
      expect(() => checkedUltraAliasReceipts(proof, { ...selected, worker: { ...selected.worker,
        actions: [{ ...action, arguments: swapped }] } }, f.original)).toThrow(/selected candidate recipe/);
    }
    const observed = { ...selected, worker: { ...selected.worker, inbox: { ...inbox, awaiting: [], receipts: { actual: { neuralActionId: action.actionId } } } } };
    expect(() => checkedUltraAliasReceipts({ ...proof, effectOutbox: [] }, observed, f.original)).not.toThrow();
  });
  it("refuses missing, duplicated, reordered or foreign issued outbox rows", () => {
    const f = fixture(), proof = { ...f.proof, version: 3, streamSequenceFloor: 4,
      effectOutbox: [{ sourceActionId: f.sourceActionId, streamSequence: 4 }] };
    expect(() => checkedUltraAliasReceipts({ ...proof, effectOutbox: [] }, f.selected, f.original)).toThrow(/outbox/);
    for (const effectOutbox of [[{ sourceActionId: "0".repeat(32), streamSequence: 4 }],
      [{ ...proof.effectOutbox[0]!, streamSequence: 1.5 }], [{ ...proof.effectOutbox[0]!, streamSequence: -1 }],
      [{ ...proof.effectOutbox[0]!, streamSequence: 5 }], [proof.effectOutbox[0]!, proof.effectOutbox[0]!]]) {
      expect(() => checkedUltraNativeResume({ ...proof, effectOutbox }, "source")).toThrow(/outbox/);
    }
    expect(() => checkedUltraNativeResume({ ...proof, streamSequenceFloor: "4" }, "source")).toThrow(/frontier/);
    expect(() => checkedUltraNativeResume({ ...proof, version: 2 }, "source")).toThrow(/schema/);
  });
  it("retains historical effect IDs and validates newly rooted aliases", () => {
    const f = fixture(), before = JSON.stringify(f);
    expect(checkedUltraNativeResume(f.proof, "source")).toBe(f.proof);
    expect(() => checkedUltraAliasReceipts(f.proof, f.selected, f.original)).not.toThrow();
    expect(JSON.stringify(f)).toBe(before);
  });
  it("requires an alias only for effects absent from the original worker", () => {
    const f = fixture(); f.proof.actionAliases = [];
    expect(() => checkedUltraAliasReceipts(f.proof, f.selected, f.original)).toThrow(/omit/);
    expect(() => checkedUltraAliasReceipts(f.proof, f.selected, { worker: { actions: [f.action] } })).not.toThrow();
  });
  it("refuses changed routes, invented receipts and duplicate aliases", () => {
    const f = fixture(); f.selected.worker.actions[0]!.toolId = "desktop.click";
    expect(() => checkedUltraAliasReceipts(f.proof, f.selected, f.original)).toThrow(/source-ledger/);
    const g = fixture(); g.proof.actionAliases.push({ ...g.proof.actionAliases[0]! });
    expect(() => checkedUltraNativeResume(g.proof, "source")).toThrow(/duplicate/);
    const h = fixture(); h.selected.payload = map({ turnId: h.turnId, actions: map({ [h.fingerprint]: map({ ...h.action, actionId: "0".repeat(32) }) }) });
    expect(() => checkedUltraAliasReceipts(h.proof, h.selected, h.original)).toThrow(/ledger/);
  });
  it("refuses coerced strings and foreign complete parents", () => {
    const f = fixture();
    expect(() => checkedUltraNativeResume({ ...f.proof, bindingId: [f.proof.bindingId] }, "source")).toThrow(/schema/);
    expect(() => checkedUltraNativeResume(f.proof, "another-source")).toThrow(/CURRENT/);
    const alias = { ...f.proof.actionAliases[0]!, rootTurnId: ["connected-turn"] };
    expect(() => checkedUltraNativeResume({ ...f.proof, actionAliases: [alias] }, "source")).toThrow(/identity/);
  });
  it("preserves archival v1 without pretending it grants actionful execution", () => {
    const f = fixture(), { actionAliases: _, ...common } = f.proof, proof = { ...common, version: 1 };
    expect(() => checkedUltraAliasReceipts(proof, f.selected, f.original)).not.toThrow();
    expect(() => checkedUltraNativeResume({ ...proof, actionAliases: [] }, "source")).toThrow(/schema/);
  });
});
