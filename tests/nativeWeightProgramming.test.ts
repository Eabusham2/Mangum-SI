import { createHash } from "node:crypto";
import { describe, expect, it, vi } from "vitest";
import { runNativeWeightProgramming, validateNativeWeightProgrammingStepReceipt,
  type NativeWeightProgrammingInput, type NativeWeightProgrammingStepReceipt } from "../src/main/weightProgrammingHelper";
import type { MiniFactorPatch, WeightInspectionRequest, WeightInspectionReceipt, WeightPatch } from "../src/shared/weightSpace";

const checksum = "a".repeat(64);
const connection = { sign: 1 as const, strength: 5, resistance: 2 };
const patch: WeightPatch = { format: "omni-weight-patch", version: 1, brainId: "brain-one", baseParameterChecksum: checksum,
  edits: [{ target: "language.projection", component: "weight", offset: 0, values: [{ ...connection, sign: 0 }] }] };
const inspectCommand = { action: "inspect", arguments: { target: "language.projection", component: "weight", count: 1 } };
const proposalCommand = { action: "propose", summary: "A synthetic candidate, with no unlearning claim.", weightPatch: patch };
const finishCommand = { action: "finish", summary: "No supported edit was found." };
const sha = (value: string): string => createHash("sha256").update(value).digest("hex");

function stepReceipt(prompt: string, response: string): NativeWeightProgrammingStepReceipt {
  return { format: "omni-native-weight-programming-step", version: 1, brainId: "brain-one", requestId: "native-task",
    promptSha256: sha(prompt), response, responseSha256: sha(response), parameterChecksumBefore: checksum,
    parameterChecksumAfter: checksum, learningPerformed: false, contextRetained: false, modelSource: "same-brain" };
}

/** Synthetic component fixtures only: no brain is created, loaded, trained or run. */
function fixture(commands: unknown[]) {
  const controller = new AbortController(), prompts: string[] = [];
  const close = vi.fn(), assertCurrent = vi.fn(async () => undefined);
  let iteration = 0;
  const complete = vi.fn(async (prompt: string): Promise<NativeWeightProgrammingStepReceipt> => {
    prompts.push(prompt);
    const command = commands[iteration++];
    return stepReceipt(prompt, typeof command === "string" ? command : JSON.stringify(command));
  });
  const inspectionReceipt: WeightInspectionReceipt = { format: "omni-weight-inspection-receipt", version: 1,
    brainId: "brain-one", ownerEpoch: "owner-one", baseParameterChecksum: checksum, target: "language.projection",
    component: "weight", family: "standard-16", shape: [1, 1], offset: 0, count: 1,
    valuesSha256: "b".repeat(64), mac: "c".repeat(64) };
  const inspect = vi.fn(async (input: WeightInspectionRequest): Promise<unknown> => ({ format: "omni-weight-inspection", version: 1,
    scope: "native-projection-contacts", brainId: "brain-one", baseParameterChecksum: checksum,
    offset: input.offset ?? 0, total: 1, nextOffset: null,
    ...(input.target === undefined ? { targets: [{ target: "language.projection", family: "standard-16",
      components: [{ name: "weight", shape: [1, 1], length: 1 }], strengthRange: [1, 16], resistanceRange: [0, 15], scalesEditable: false }] } :
      { target: input.target, component: input.component ?? "weight", shape: [1, 1], family: "standard-16",
        values: [connection], inspectionReceipt }) }));
  const candidate = { format: "omni-native-candidate-tool-job", brainId: "brain-one", state: "queued", id: "synthetic-candidate" };
  const propose = vi.fn(async (_input: Parameters<NativeWeightProgrammingInput["propose"]>[0]) => candidate);
  const input: NativeWeightProgrammingInput = { brainId: "brain-one", objective: "Unlearn a synthetic rehearsal topic",
    requestId: "native-task", signal: controller.signal, requireCurrent: vi.fn(async () => undefined),
    admit: vi.fn(async () => undefined), inspect, propose };
  const session = { complete, close, assertCurrent };
  return { input, session, complete, close, inspect, propose, prompts, inspectionReceipt, candidate, controller };
}

describe("private same-brain weight programming adapter", () => {
  it.each([1, -1])("joins only the actually inspected Connected Mini coefficient (expected %i)", async expectedValue => {
    const target = "mini.region.0.decoder.projection";
    const factor: MiniFactorPatch = { format: "omni-mini-factor-patch", version: 1, brainId: "brain-one",
      baseParameterChecksum: checksum, target, edits: [{ factorPath: 0, factor: "leftSign", factorIndex: 0, expectedValue, value: -expectedValue }] };
    const f = fixture([{ action: "inspect", arguments: { target, count: 1 } }, { action: "propose", summary: "A private candidate", weightPatch: factor }]);
    f.inspect.mockImplementation(async args => ({ format: "omni-weight-inspection", version: 1, brainId: "brain-one",
      scope: "native-littlebit-factors", editable: false, baseParameterChecksum: checksum, offset: 0,
      ...(args.target ? { target, family: "mini-littlebit", component: "weight",
        values: [{ factorPath: 0, factor: "leftSign", factorIndex: 0, factorShape: [1, 1], value: 1 }] } : { targets: [{ target }] }) }));
    const propose = vi.fn(async () => f.candidate);
    if (expectedValue === 1) {
      await expect(runNativeWeightProgramming(f.input, f.session, propose)).resolves.toMatchObject({ candidate: f.candidate });
      expect(propose).toHaveBeenCalledWith(expect.objectContaining({ weightPatch: factor }));
    } else {
      await expect(runNativeWeightProgramming(f.input, f.session, propose)).rejects.toThrow("every exact original inspected factor");
      expect(propose).not.toHaveBeenCalled();
    }
    expect(f.propose).not.toHaveBeenCalled();
  });

  it("uses the strict native tools and real page evidence without inventing an external advice request", async () => {
    const f = fixture([inspectCommand, proposalCommand]);
    const result = await runNativeWeightProgramming(f.input, f.session);
    expect(f.inspect.mock.calls).toEqual([[{}], [inspectCommand.arguments]]);
    expect(f.propose.mock.calls[0]![0]).toMatchObject({ objective: f.input.objective,
      weightPatch: { ...patch, inspectionReceipts: [f.inspectionReceipt] },
      provenance: { source: "native-weight-programming", modelSource: "same-brain", requestId: "native-task",
        nativeSteps: [{ promptSha256: sha(f.prompts[0]!) }, { promptSha256: sha(f.prompts[1]!) }] } });
    expect(result).toMatchObject({ format: "omni-native-weight-programming-result", state: "candidate-returned",
      modelSource: "same-brain", candidate: f.candidate, inspections: 2, modelGrantedAuthority: false });
    expect(result).not.toHaveProperty("provider"); expect(result).not.toHaveProperty("adviceRequests");
    expect(result.nativeSteps).toHaveLength(2);
    for (const evidence of result.nativeSteps) {
      expect(evidence).not.toHaveProperty("response");
      expect(evidence).toMatchObject({ learningPerformed: false, contextRetained: false });
    }
    expect(f.prompts[0]).toContain("For this one host-authorized task");
    expect(f.prompts[0]).toContain("must not learn, retain context, change your global persona");
    expect(f.close).toHaveBeenCalledOnce();
  });

  it("can finish without an edit and does not claim evaluation, promotion or erasure", async () => {
    const f = fixture([finishCommand]);
    const result = await runNativeWeightProgramming(f.input, f.session);
    expect(result).toMatchObject({ state: "finished", summary: finishCommand.summary, inspections: 1 });
    expect(result).not.toHaveProperty("candidate"); expect(f.propose).not.toHaveBeenCalled();
    expect(f.close).toHaveBeenCalledOnce();
  });

  it.each([
    ["format", { format: "external-advice" }], ["version", { version: 2 }],
    ["brain owner", { brainId: "other-brain" }], ["request owner", { requestId: "other-task" }],
    ["prompt hash", { promptSha256: "d".repeat(64) }], ["response hash", { responseSha256: "d".repeat(64) }],
    ["checksum shape", { parameterChecksumBefore: "not-a-checksum", parameterChecksumAfter: "not-a-checksum" }],
    ["changed parameters", { parameterChecksumAfter: "d".repeat(64) }],
    ["learning", { learningPerformed: true }], ["retained context", { contextRetained: true }],
    ["model source", { modelSource: "helper-model" }], ["extra authority", { hostActionAuthority: true }],
    ["empty response", { response: "" }]
  ])("rejects invalid %s evidence before parsing or proposing", async (_name, change) => {
    const f = fixture([proposalCommand]), original = f.complete.getMockImplementation()!;
    f.complete.mockImplementation(async prompt => ({ ...await original(prompt), ...change }) as NativeWeightProgrammingStepReceipt);
    await expect(runNativeWeightProgramming(f.input, f.session)).rejects.toThrow(/no-learning evidence|unsupported or missing/);
    expect(f.inspect).toHaveBeenCalledOnce(); expect(f.propose).not.toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("checks the same receipt contract for private recall text without interpreting it as a command", () => {
    const prompt = "A typed synthetic recall check", response = "I cannot recall that topic in this check.";
    expect(validateNativeWeightProgrammingStepReceipt(stepReceipt(prompt, response),
      { brainId: "brain-one", requestId: "native-task", prompt }).response).toBe(response);
    expect(() => validateNativeWeightProgrammingStepReceipt(stepReceipt(prompt, response),
      { brainId: "brain-one", requestId: "native-task", prompt: "another prompt" })).toThrow(/exact request and prompt/);
  });

  it("rejects executable or arbitrary tool commands even when the no-learning receipt is valid", async () => {
    const f = fixture(['{"action":"shell","command":"echo synthetic"}']);
    await expect(runNativeWeightProgramming(f.input, f.session)).rejects.toThrow(/only inspect, propose a weight patch, or finish/);
    expect(f.propose).not.toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("still refuses a patch for ranges the same brain has not inspected", async () => {
    const f = fixture([proposalCommand]);
    await expect(runNativeWeightProgramming(f.input, f.session)).rejects.toThrow(/inspect every edited connection range/);
    expect(f.propose).not.toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("allows unrelated state changes between samples but no learning within a sample", async () => {
    const f = fixture([inspectCommand, proposalCommand]), original = f.complete.getMockImplementation()!;
    f.complete.mockImplementation(async prompt => {
      const receipt = await original(prompt);
      const current = f.complete.mock.calls.length === 1 ? checksum : "d".repeat(64);
      return { ...receipt, parameterChecksumBefore: current, parameterChecksumAfter: current };
    });
    const result = await runNativeWeightProgramming(f.input, f.session);
    expect(result.state).toBe("candidate-returned");
    expect(result.nativeSteps.map(step => step.parameterChecksumBefore)).toEqual([checksum, "d".repeat(64)]);
    expect(f.propose.mock.calls[0]![0].weightPatch.inspectionReceipts).toEqual([f.inspectionReceipt]);
  });

  it("does not sample when RCC admission refuses", async () => {
    const f = fixture([finishCommand]); f.input.admit = async () => { throw new Error("RCC paused"); };
    await expect(runNativeWeightProgramming(f.input, f.session)).rejects.toThrow("RCC paused");
    expect(f.complete).not.toHaveBeenCalled(); expect(f.propose).not.toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("sends the full native prompt through admission without inheriting the external provider ceiling", async () => {
    const f = fixture([finishCommand]);
    f.input.objective = "synthetic".repeat(140_000);
    expect((await runNativeWeightProgramming(f.input, f.session)).state).toBe("finished");
    expect(Buffer.byteLength(f.prompts[0]!)).toBeGreaterThan(1024 * 1024);
    expect(f.prompts[0]).toContain(f.input.objective);
    expect(f.input.admit).toHaveBeenCalledWith(Buffer.byteLength(f.prompts[0]!) * 4 + 4 * 1024 * 1024);
    expect(f.complete).toHaveBeenCalledOnce(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("admits the exact full native response without an artificial provider-sized ceiling", async () => {
    const summary = "synthetic".repeat(140_000), command = { action: "finish", summary };
    const f = fixture([command]);
    const result = await runNativeWeightProgramming(f.input, f.session);
    const responseBytes = Buffer.byteLength(JSON.stringify(command));
    expect(responseBytes).toBeGreaterThan(1024 * 1024);
    expect(f.input.admit).toHaveBeenLastCalledWith((Buffer.byteLength(f.prompts[0]!) + responseBytes) * 4);
    expect(result.summary).toBe(summary); expect(result.nativeSteps[0]).not.toHaveProperty("response");
    expect(f.close).toHaveBeenCalledOnce();
  });

  it("refuses native response handling through RCC before parsing its JSON", async () => {
    const f = fixture(["not command JSON"]); let admissions = 0;
    f.input.admit = vi.fn(async () => { if (++admissions === 2) throw new Error("Native response RCC paused"); });
    await expect(runNativeWeightProgramming(f.input, f.session)).rejects.toThrow("Native response RCC paused");
    expect(f.complete).toHaveBeenCalledOnce(); expect(f.propose).not.toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("rechecks authority after a private sample before dispatching a command", async () => {
    const f = fixture([inspectCommand, proposalCommand]), original = f.complete.getMockImplementation()!;
    f.complete.mockImplementation(async prompt => {
      const receipt = await original(prompt);
      if (f.complete.mock.calls.length === 2) f.controller.abort(new Error("native task stopped"));
      return receipt;
    });
    await expect(runNativeWeightProgramming(f.input, f.session)).rejects.toThrow("native task stopped");
    expect(f.propose).not.toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("closes even when current host authority is absent before the first inspection", async () => {
    const f = fixture([finishCommand]); f.input.requireCurrent = async () => { throw new Error("weight editing disabled"); };
    await expect(runNativeWeightProgramming(f.input, f.session)).rejects.toThrow("weight editing disabled");
    expect(f.inspect).not.toHaveBeenCalled(); expect(f.complete).not.toHaveBeenCalled(); expect(f.close).toHaveBeenCalledOnce();
  });

  it("retains only the actual candidate return if Stop arrives immediately after dispatch", async () => {
    const f = fixture([inspectCommand, proposalCommand]);
    f.propose.mockImplementation(async () => { f.controller.abort(new Error("late Stop")); return f.candidate; });
    expect(await runNativeWeightProgramming(f.input, f.session)).toMatchObject({ state: "candidate-returned", candidate: f.candidate });
    expect(f.propose).toHaveBeenCalledOnce(); expect(f.close).toHaveBeenCalledOnce();
  });
});
