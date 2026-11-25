import { describe, expect, it, vi } from "vitest";
import { parseWeightProgrammingCommand, runWeightProgrammingHelper, type WeightProgrammingHelperInput } from "../src/main/weightProgrammingHelper";
import type { ExternalAdviceReviewReceipt } from "../src/shared/externalAdvice";
import type { WeightInspectionRequest, WeightInspectionReceipt, WeightPatch } from "../src/shared/weightSpace";

const checksum = "a".repeat(64);
const connection = { sign: 1 as const, strength: 5, resistance: 2 };
const patch: WeightPatch = { format: "omni-weight-patch", version: 1, brainId: "brain-one", baseParameterChecksum: checksum,
  edits: [{ target: "language.projection", component: "weight", offset: 0, values: [connection] }] };
const inspectCommand = { action: "inspect", arguments: { target: "language.projection", component: "weight", offset: 0, count: 1 } };
const proposalCommand = { action: "propose", summary: "A targeted candidate, not a proved improvement.", weightPatch: patch };

function fixture(commands: unknown[]) {
  const controller = new AbortController(), prompts: string[] = [];
  const close = vi.fn(), assertCurrent = vi.fn(async () => undefined);
  let iteration = 0;
  const complete = vi.fn(async (prompt: string): Promise<ExternalAdviceReviewReceipt> => {
    prompts.push(prompt);
    const text = typeof commands[iteration] === "string" ? String(commands[iteration++]) : JSON.stringify(commands[iteration++]);
    return { text, advisoryOnly: true, hostActionAuthority: false, request: {
      id: `step-${iteration}`, brainId: "brain-one", channel: "assistant", provider: "ollama", model: "chosen-local-model",
      state: "complete", response: text, requestSha256: String(iteration).repeat(64)
    } } as ExternalAdviceReviewReceipt;
  });
  const session = { brainId: "brain-one", channel: "assistant" as const, provider: "ollama" as const,
    model: "chosen-local-model", complete, close, assertCurrent };
  const advice = { openWeightProgrammingSession: vi.fn(async () => session) };
  const inspect = vi.fn(async (input: WeightInspectionRequest): Promise<unknown> => ({ format: "omni-weight-inspection", version: 1,
    scope: "native-projection-contacts", brainId: "brain-one", baseParameterChecksum: checksum,
    offset: input.offset ?? 0, total: 1, nextOffset: null,
    ...(input.target === undefined ? { targets: [{ target: "language.projection", family: "standard-16",
      components: [{ name: "weight", shape: [1, 1], length: 1 }], strengthRange: [1, 16], resistanceRange: [0, 15], scalesEditable: false }] } :
      { target: input.target, component: input.component ?? "weight", shape: [1, 1], family: "standard-16", values: [connection] }) }));
  const candidate = { format: "omni-native-candidate-tool-job", brainId: "brain-one", state: "queued", id: "candidate-job" };
  const propose = vi.fn(async (_input: Parameters<WeightProgrammingHelperInput["propose"]>[0]) => candidate);
  const input: WeightProgrammingHelperInput = { brainId: "brain-one", objective: "Reduce a specific repetition issue", channel: "assistant",
    requestId: "helper-one", signal: controller.signal, requireCurrent: vi.fn(async () => undefined),
    admit: vi.fn(async () => undefined), inspect, propose };
  return { input, advice, session, prompts, inspect, propose, candidate, controller, complete, close, assertCurrent };
}

describe("permissioned weight programming helper loop", () => {
  it("uses actual bounded inspections and returns the real queued candidate with provider provenance", async () => {
    const f = fixture([inspectCommand, proposalCommand]);
    const result = await runWeightProgrammingHelper(f.input, f.advice);
    expect(f.inspect.mock.calls).toEqual([[{}], [inspectCommand.arguments]]);
    expect(f.propose).toHaveBeenCalledOnce();
    expect(f.propose.mock.calls[0]![0]).toMatchObject({ objective: f.input.objective, weightPatch: patch,
      provenance: { source: "external-weight-programming", provider: "ollama", model: "chosen-local-model",
        adviceRequests: [{ id: "step-1" }, { id: "step-2" }] } });
    expect(result).toMatchObject({ state: "candidate-returned", candidate: f.candidate, providerGrantedAuthority: false,
      inspections: 2, baseParameterChecksum: checksum });
    expect(f.prompts[0]).toContain('"family":"standard-16"');
    expect(f.prompts[1]).toContain('"values":[{"resistance":2,"sign":1,"strength":5}]');
    expect(f.input.admit).toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("can honestly finish without submitting any change", async () => {
    const f = fixture([{ action: "finish", summary: "There is no supported evidence for an edit." }]);
    expect(await runWeightProgrammingHelper(f.input, f.advice)).toMatchObject({ state: "finished", inspections: 1 });
    expect(f.propose).not.toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("rejects proposed weights that were never read", async () => {
    const f = fixture([proposalCommand]);
    await expect(runWeightProgrammingHelper(f.input, f.advice)).rejects.toThrow(/inspect every edited connection/);
    expect(f.propose).not.toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("rejects a state change between native pages", async () => {
    const f = fixture([inspectCommand]);
    f.inspect.mockImplementationOnce(async () => ({ format: "omni-weight-inspection", version: 1,
      scope: "native-projection-contacts", brainId: "brain-one", baseParameterChecksum: checksum,
      offset: 0, total: 1, nextOffset: null, targets: [] }));
    f.inspect.mockImplementationOnce(async () => ({ format: "omni-weight-inspection", version: 1,
      scope: "native-projection-contacts", brainId: "brain-one", baseParameterChecksum: "b".repeat(64),
      offset: 0, total: 1, nextOffset: null, target: "language.projection", component: "weight", values: [connection] }));
    await expect(runWeightProgrammingHelper(f.input, f.advice)).rejects.toThrow(/different owner, format or state/);
    expect(f.propose).not.toHaveBeenCalled();
  });

  it("rejects a helper's attempt to choose another state checksum", async () => {
    const f = fixture([{ ...inspectCommand, arguments: { ...inspectCommand.arguments, baseParameterChecksum: "b".repeat(64) } }]);
    await expect(runWeightProgrammingHelper(f.input, f.advice)).rejects.toThrow(/switch the inspected/);
    expect(f.inspect).toHaveBeenCalledOnce();
  });

  it("stops repeated unchanged reads instead of spending tokens in a loop", async () => {
    const f = fixture([inspectCommand, inspectCommand]);
    await expect(runWeightProgrammingHelper(f.input, f.advice)).rejects.toThrow(/without progress/);
    expect(f.complete).toHaveBeenCalledTimes(2); expect(f.propose).not.toHaveBeenCalled();
  });

  it("refuses a revoked main permission before applying a provider proposal", async () => {
    const f = fixture([inspectCommand, proposalCommand]);
    const original = f.complete.getMockImplementation()!;
    f.complete.mockImplementation(async prompt => {
      const result = await original(prompt);
      if (f.complete.mock.calls.length === 2) f.controller.abort(new Error("permission turned off"));
      return result;
    });
    await expect(runWeightProgrammingHelper(f.input, f.advice)).rejects.toThrow(/permission turned off/);
    expect(f.propose).not.toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("fails before provider transmission if RCC admission refuses", async () => {
    const f = fixture([inspectCommand]); f.input.admit = async () => { throw new Error("RCC paused"); };
    await expect(runWeightProgrammingHelper(f.input, f.advice)).rejects.toThrow(/RCC paused/);
    expect(f.complete).not.toHaveBeenCalled(); expect(f.propose).not.toHaveBeenCalled();
  });

  it("preserves the external provider prompt budget without truncating evidence", async () => {
    const f = fixture([{ action: "finish", summary: "No edit." }]);
    f.input.objective = "synthetic".repeat(140_000);
    await expect(runWeightProgrammingHelper(f.input, f.advice)).rejects.toThrow("provider prompt budget; no evidence was truncated");
    expect(f.complete).not.toHaveBeenCalled(); expect(f.propose).not.toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("retains a real candidate returned immediately before Stop", async () => {
    const f = fixture([inspectCommand, proposalCommand]);
    f.propose.mockImplementation(async () => { f.controller.abort(new Error("late stop")); return f.candidate; });
    expect(await runWeightProgrammingHelper(f.input, f.advice)).toMatchObject({ state: "candidate-returned", candidate: f.candidate });
    expect(f.close).toHaveBeenCalledOnce();
  });
});

describe("strict weight-programming command parser", () => {
  it("does not interpret scripts, arbitrary tools, extra fields, markdown or duplicate keys", () => {
    for (const value of ["import torch", '{"action":"shell","command":"echo no"}',
      '{"action":"finish","summary":"ok","tool":"brain.delete"}',
      '```json\n{"action":"finish","summary":"ok"}\n```',
      '{"action":"finish","action":"inspect","arguments":{}}']) {
      expect(() => parseWeightProgrammingCommand(value, "brain-one")).toThrow();
    }
  });
  it("refuses edits attributed to another brain", () => {
    expect(() => parseWeightProgrammingCommand(JSON.stringify({ ...proposalCommand, weightPatch: { ...patch, brainId: "another-brain" } }), "brain-one"))
      .toThrow(/another brain/);
  });
});

function nativeReceipt(input: Partial<WeightInspectionReceipt> = {}): WeightInspectionReceipt {
  return { format: "omni-weight-inspection-receipt", version: 1, brainId: "brain-one", ownerEpoch: "live-owner-one",
    baseParameterChecksum: checksum, target: "language.projection", component: "weight", family: "standard-16", shape: [1, 1],
    offset: 0, count: 1, valuesSha256: "c".repeat(64), mac: "d".repeat(64), ...input };
}
function nativePage(receipt: WeightInspectionReceipt, values: unknown[] = [connection]) {
  return { format: "omni-weight-inspection", version: 1, scope: "native-projection-contacts", brainId: receipt.brainId,
    baseParameterChecksum: receipt.baseParameterChecksum, offset: receipt.offset, nextOffset: null,
    target: receipt.target, component: receipt.component, family: receipt.family, shape: receipt.shape,
    total: receipt.shape[0] * receipt.shape[1], values, inspectionReceipt: receipt };
}

describe("native receipt CAS helper lineage", () => {
  it("attaches only receipts covering actual edits and preserves the explicitly chosen edited-page base", async () => {
    const explored = nativeReceipt();
    const edited = nativeReceipt({ target: "language.other", baseParameterChecksum: "b".repeat(64), mac: "e".repeat(64) });
    const proposed = { ...patch, baseParameterChecksum: edited.baseParameterChecksum,
      edits: [{ ...patch.edits[0]!, target: edited.target }] };
    const f = fixture([inspectCommand, { action: "inspect", arguments: { target: edited.target, component: "weight", count: 1 } },
      { ...proposalCommand, weightPatch: proposed }]);
    const original = f.inspect.getMockImplementation()!;
    f.inspect.mockImplementation(async input => input.target ? nativePage(input.target === edited.target ? edited : explored) : original(input));
    const result = await runWeightProgrammingHelper(f.input, f.advice);
    expect(f.propose.mock.calls[0]![0].weightPatch).toEqual({ ...proposed, inspectionReceipts: [edited] });
    expect(result.baseParameterChecksum).toBe(edited.baseParameterChecksum);
  });

  it("never silently relabels an unrelated exploratory checksum as the patch's edited-page source", async () => {
    const explored = nativeReceipt();
    const edited = nativeReceipt({ target: "language.other", baseParameterChecksum: "b".repeat(64), mac: "e".repeat(64) });
    const f = fixture([inspectCommand, { action: "inspect", arguments: { target: edited.target, component: "weight", count: 1 } },
      { ...proposalCommand, weightPatch: { ...patch, edits: [{ ...patch.edits[0]!, target: edited.target }] } }]);
    const original = f.inspect.getMockImplementation()!;
    f.inspect.mockImplementation(async input => input.target ? nativePage(input.target === edited.target ? edited : explored) : original(input));
    await expect(runWeightProgrammingHelper(f.input, f.advice)).rejects.toThrow("cannot relabel the patch base");
    expect(f.propose).not.toHaveBeenCalled();
  });

  it("attaches actual native receipts without requiring a provider to copy or manufacture a MAC", async () => {
    const f = fixture([inspectCommand, proposalCommand]), receipt = nativeReceipt();
    const original = f.inspect.getMockImplementation()!;
    f.inspect.mockImplementation(async input => input.target ? nativePage(receipt) : original(input));
    await runWeightProgrammingHelper(f.input, f.advice);
    expect(f.propose.mock.calls[0]![0].weightPatch).toEqual({ ...patch, inspectionReceipts: [receipt] });
    expect(f.prompts[1]).toContain("unrelated learning continue");
  });

  it("keeps distinct observed page checksums while ordinary unrelated learning proceeds between API steps", async () => {
    const secondCommand = { action: "inspect", arguments: { target: "language.other", component: "weight", count: 1 } };
    const first = nativeReceipt({ baseParameterChecksum: "b".repeat(64) });
    const second = nativeReceipt({ target: "language.other", baseParameterChecksum: "e".repeat(64), mac: "f".repeat(64) });
    const proposed = { ...patch, baseParameterChecksum: first.baseParameterChecksum,
      edits: [...patch.edits, { ...patch.edits[0]!, target: "language.other" }] };
    const f = fixture([inspectCommand, secondCommand, { ...proposalCommand, weightPatch: proposed }]);
    const original = f.inspect.getMockImplementation()!;
    f.inspect.mockImplementation(async input => input.target ? nativePage(input.target === first.target ? first : second) : original(input));
    await runWeightProgrammingHelper(f.input, f.advice);
    expect(f.inspect.mock.calls.slice(1).every(call => call[0].baseParameterChecksum === undefined)).toBe(true);
    expect(f.propose.mock.calls[0]![0].weightPatch).toEqual({ ...proposed, inspectionReceipts: [first, second] });
    expect(f.prompts[2]).toContain(`"baseParameterChecksum":"${first.baseParameterChecksum}"`);
  });

  it("keeps only the latest receipt for an exactly reread page and exposes its new base before proposal", async () => {
    const first = nativeReceipt(), second = nativeReceipt({ baseParameterChecksum: "b".repeat(64), valuesSha256: "e".repeat(64), mac: "f".repeat(64) });
    const f = fixture([inspectCommand, inspectCommand, { ...proposalCommand, weightPatch: { ...patch, baseParameterChecksum: second.baseParameterChecksum } }]);
    const original = f.inspect.getMockImplementation()!; let page = 0;
    f.inspect.mockImplementation(async input => input.target ? nativePage(page++ ? second : first, page > 1 ? [{ ...connection, sign: -1 }] : [connection]) : original(input));
    await runWeightProgrammingHelper(f.input, f.advice);
    expect(f.propose.mock.calls[0]![0].weightPatch.inspectionReceipts).toEqual([second]);
    expect(f.propose.mock.calls[0]![0].weightPatch.baseParameterChecksum).toBe(second.baseParameterChecksum);
  });

  it("refuses conflicting partially overlapping pages rather than silently dropping prior evidence", async () => {
    const first = nativeReceipt({ shape: [1, 2], count: 2 });
    const second = nativeReceipt({ shape: [1, 2], offset: 1, baseParameterChecksum: "b".repeat(64), valuesSha256: "e".repeat(64) });
    const f = fixture([{ ...inspectCommand, arguments: { ...inspectCommand.arguments, count: 2 } },
      { ...inspectCommand, arguments: { ...inspectCommand.arguments, offset: 1 } }]);
    const original = f.inspect.getMockImplementation()!;
    f.inspect.mockImplementation(async input => input.target ? input.offset === 1 ? nativePage(second, [{ ...connection, sign: -1 }]) : nativePage(first, [connection, connection]) : original(input));
    await expect(runWeightProgrammingHelper(f.input, f.advice)).rejects.toThrow("Overlapping inspected pages changed");
    expect(f.propose).not.toHaveBeenCalled();
  });

  it("rejects provider-supplied receipts that were never returned by the native owner", async () => {
    const actual = nativeReceipt();
    const f = fixture([inspectCommand, { ...proposalCommand, weightPatch: { ...patch, inspectionReceipts: [{ ...actual, mac: "e".repeat(64) }] } }]);
    const original = f.inspect.getMockImplementation()!;
    f.inspect.mockImplementation(async input => input.target ? nativePage(actual) : original(input));
    await expect(runWeightProgrammingHelper(f.input, f.advice)).rejects.toThrow("not actually returned");
    expect(f.propose).not.toHaveBeenCalled();
  });

  it("checks receipt coordinates, owner epoch and exact page metadata before provider disclosure", async () => {
    const f = fixture([inspectCommand]); const original = f.inspect.getMockImplementation()!;
    f.inspect.mockImplementation(async input => input.target ? { ...nativePage(nativeReceipt()), target: "other-target" } : original(input));
    await expect(runWeightProgrammingHelper(f.input, f.advice)).rejects.toThrow("requested connection range");
    expect(f.complete).toHaveBeenCalledOnce(); expect(f.propose).not.toHaveBeenCalled();
  });
});
