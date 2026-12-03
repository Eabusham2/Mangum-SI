import { readFile } from "node:fs/promises";
import Ajv from "ajv";
import { describe, expect, it, vi } from "vitest";
import { validateAutonomousPracticeRequest, requireAutonomousPracticeCompletionEvidence,
  AUTONOMOUS_PRACTICE_REQUIRED_CHECKS } from "../src/shared/autonomousPractice";
import { nativeCandidateToolRequest, nativeCandidateArgumentsJson, type NativeCandidateToolJob } from "../src/shared/nativeCandidateTool";
import { catalogActionInputs } from "../src/main/catalogActionInputs";
import { ChatActionController } from "../src/main/chatActionController";
import { ToolExecutor } from "../src/main/toolExecutor";
import { isProtectedEvolutionPath } from "../src/main/evolutionPolicy";
import type { ActionEvent, EvolutionStartRequest, ToolInvocation, ToolExecutionResult } from "../src/shared/types";
import { practiceCompletionReceipt, practiceTaskReceipt } from "./fixtures/autonomousPractice";

const base: EvolutionStartRequest = { brainId: "practice-component", objective: "Practice private data tasks", candidateKind: "neural", practice: true };
const proof = "f".repeat(64);

describe("autonomous whole-task practice protocol without an engine", () => {
  it("retains explicit native operands with no source text or selected holdout prerequisite", () => {
    const { brainId, ...operands } = base;
    expect(() => validateAutonomousPracticeRequest(base)).not.toThrow();
    expect(nativeCandidateToolRequest(brainId, operands)).toEqual(base);
    expect(nativeCandidateArgumentsJson(operands)).not.toBe(nativeCandidateArgumentsJson({ ...operands, practice: false }));
    expect(() => validateAutonomousPracticeRequest({ ...base, epochs: 1, texts: [], sourceIds: [] })).not.toThrow();
  });
  it.each(["yes", 1, null, {}, []])("rejects coerced practice flag %j", practice => {
    expect(() => validateAutonomousPracticeRequest({ ...base, practice } as EvolutionStartRequest)).toThrow(/boolean/);
  });
  it.each(["source", "weights", "architecture", "data", "substrate", undefined])("cannot silently select %s", candidateKind => {
    expect(() => validateAutonomousPracticeRequest({ ...base, candidateKind } as EvolutionStartRequest)).toThrow(/neural candidate/);
  });
  it.each([{ nap: true }, { latentReplay: true }, { weightPatch: {} }, { sourceEdits: [] },
    { architectureChange: { mutation: "grow-experts" } }, { texts: ["user-selected"] }, { sourceIds: ["stored-source"] },
    { geometryHoldouts: {} }, { napDevelopment: [] }, { epochs: 2 }])("rejects silently mixed inputs %j", patch => {
    expect(() => validateAutonomousPracticeRequest({ ...base, ...patch } as EvolutionStartRequest)).toThrow();
  });
  it("leaves absent/false flags and legacy operations unchanged", () => {
    expect(() => validateAutonomousPracticeRequest({ ...base, practice: undefined, candidateKind: "source" })).not.toThrow();
    expect(() => validateAutonomousPracticeRequest({ ...base, practice: false, nap: true, latentReplay: true })).not.toThrow();
  });
  it("requires the actual verified method and saved proof, not a normal candidate or claimed success", () => {
    const receipt = practiceCompletionReceipt();
    expect(() => requireAutonomousPracticeCompletionEvidence(receipt, false, proof)).not.toThrow();
    for (const key of Object.keys(receipt)) {
      const incomplete = { ...receipt } as Record<string, unknown>; delete incomplete[key];
      expect(() => requireAutonomousPracticeCompletionEvidence(incomplete, false, proof), key).toThrow();
    }
    for (const changed of [{ noCritic: false }, { sameBrain: false }, { architectureChanged: true },
      { completed: false }, { targetPaths: [] }, { targetPaths: ["decoder.head", "decoder.head"] },
      { targetPaths: ["decoder.blocks.0.feed_forward.nap_levels.0.experts.0.a"] },
      { discovery: [practiceTaskReceipt(false)] }, { nativeUpdate: { ...receipt.nativeUpdate, applied: false } },
      { nativeUpdate: { ...receipt.nativeUpdate, changed: false } },
      { finalParameterSha256: receipt.sourceParameterSha256 }, { creditMethod: "critic-value-model" }]) {
      expect(() => requireAutonomousPracticeCompletionEvidence({ ...receipt, ...changed }, false, proof)).toThrow();
    }
    expect(() => requireAutonomousPracticeCompletionEvidence(receipt)).toThrow();
    expect(() => requireAutonomousPracticeCompletionEvidence({ status: "ready" }, false, proof)).toThrow();
  });
  it("retains failed discovery and failed fresh replay honestly when another real demonstration produced the update", () => {
    const receipt = practiceCompletionReceipt();
    const rewrite = { reviewAccepted: true, publicReplay: true, runbookSha256: "b".repeat(64), reviewSha256: "c".repeat(64),
      freshExecution: practiceTaskReceipt(false) };
    expect(() => requireAutonomousPracticeCompletionEvidence({ ...receipt, rewrites: [rewrite] }, false, proof)).not.toThrow();
    expect(() => requireAutonomousPracticeCompletionEvidence({ ...receipt, rewrites: [{ ...rewrite, freshExecution: undefined }] }, false, proof)).toThrow();
  });
  it("accepts no admitted update only as a truthful rejected no-op", () => {
    const receipt = { method: "autonomous-whole-task-practice-v1", completed: false, sameBrain: true, noCritic: true,
      architectureChanged: false, reason: "No verified native update was admitted." };
    expect(() => requireAutonomousPracticeCompletionEvidence(receipt, true)).not.toThrow();
    expect(() => requireAutonomousPracticeCompletionEvidence(receipt)).toThrow();
    expect(() => requireAutonomousPracticeCompletionEvidence({ ...receipt, reason: "" }, true)).toThrow();
    expect(AUTONOMOUS_PRACTICE_REQUIRED_CHECKS).not.toContain("statisticallySupportedImprovement");
    expect(AUTONOMOUS_PRACTICE_REQUIRED_CHECKS).toContain("practiceStrictImprovement");
  });
  it("exposes the typed capability and baked action without enabling public host execution", async () => {
    const propose = catalogActionInputs().get("source.self-modify")?.propose;
    const curriculum = await readFile(new URL("../engine/omni_core/native_curriculum.py", import.meta.url), "utf8");
    const catalog = JSON.parse(await readFile(new URL("../tools/catalog.json", import.meta.url), "utf8"));
    expect(propose).toMatchObject({
      properties: { practice: {
        type: "boolean",
        description: expect.stringContaining("not host shell commands, arbitrary code, network, or user files")
      } }
    });
    expect(propose?.required).not.toContain("practice");
    const accepts = new Ajv().compile(propose!);
    const operands = { objective: "Practice a private task", candidateKind: "neural" };
    expect(accepts(operands)).toBe(true);
    expect(accepts({ ...operands, practice: true })).toBe(true);
    expect(accepts({ ...operands, practice: "true" })).toBe(false);
    expect(curriculum).toContain("'practice': True");
    expect(JSON.stringify(catalog)).toContain('"practice":"boolean?"');
    for (const path of ["src/shared/autonomousPractice.ts", "engine/omni_core/autonomous_practice.py",
      "engine/omni_core/autonomous_practice_policy.py", "engine/omni_core/autonomous_practice_tasks.py", "engine/omni_core/autonomous_practice_proof.py"])
      expect(isProtectedEvolutionPath(path, new Set()), path).toBe(true);
  });
});

describe("model-chosen learning operations keep the existing detached native service", () => {
  it.each(["practice", "nap"] as const)("routes organic %s to permissioned native tools, not a nested direct writer", async flag => {
    const execute = vi.fn(async (invocation: ToolInvocation) => ({ id: "tool-result", state: "complete", invocation,
      output: { format: "omni-native-candidate-tool-job", state: "queued" } }) as unknown as ToolExecutionResult);
    const direct = vi.fn(async () => { throw new Error("Nested synchronous evolution is forbidden"); });
    type Dependencies = ConstructorParameters<typeof ChatActionController>;
    const controller = new ChatActionController({} as Dependencies[0], { execute, cancel: () => 0 }, { start: direct });
    const privateController = controller as unknown as { actionChatTurns: WeakMap<ActionEvent, string>;
      executeAction(event: ActionEvent, update: (event: ActionEvent) => void, requestId?: string): Promise<unknown> };
    const event = { id: "event", brainId: base.brainId, neuralActionId: "native-action", state: "queued",
      action: { kind: "evolve", source: "organic", toolId: "source.self-modify", action: "propose",
        arguments: { objective: base.objective, candidateKind: "neural", [flag]: true, assemblyIds: [1] } } } as unknown as ActionEvent;
    privateController.actionChatTurns.set(event, "exact-turn");
    const result = await privateController.executeAction(event, () => undefined, "request");
    expect(result).toMatchObject({ state: "queued" });
    expect(direct).not.toHaveBeenCalled();
    expect(execute.mock.calls[0]?.[0]).toMatchObject({ toolId: "source.self-modify", action: "propose",
      arguments: { [flag]: true, candidateKind: "neural", provenance: { source: "same-native-cortex-action", chatTurnId: "exact-turn" } } });
    expect(execute.mock.calls[0]?.[0].arguments).not.toHaveProperty("assemblyIds");
  });
  it("rejects missing or source candidate kinds before the public source tool can enter Git", async () => {
    const executor = Object.create(ToolExecutor.prototype) as ToolExecutor;
    const git = vi.fn(), native = vi.fn(async () => ({ state: "queued" }) as NativeCandidateToolJob);
    executor.setNativeCandidateToolService({ execute: native });
    const boundary = executor as unknown as { sourceEvolution: typeof git; dispatch(invocation: ToolInvocation, ...rest: unknown[]): Promise<unknown> };
    boundary.sourceEvolution = git;
    const invoke = (args: Record<string, unknown>) => boundary.dispatch({ brainId: base.brainId, toolId: "source.self-modify", action: "propose", arguments: args },
      new AbortController().signal, "request", undefined, "ask");
    for (const candidateKind of [undefined, "source", "architecture"]) {
      await expect(invoke({ practice: true, candidateKind, objective: base.objective })).rejects.toThrow(/explicit neural candidate/);
    }
    await expect(invoke({ practice: "true", candidateKind: "neural" })).rejects.toThrow();
    expect(git).not.toHaveBeenCalled(); expect(native).not.toHaveBeenCalled();
    await invoke({ practice: true, candidateKind: "neural", objective: base.objective });
    expect(native).toHaveBeenCalledOnce(); expect(git).not.toHaveBeenCalled();
  });
});
