/** Synthetic protocol receipts only. No task/model execution is represented. */
export function practiceTaskReceipt(strictSuccess = true) {
  return { format: "omni-verified-practice-outcome", version: 1, policyBound: true, strictSuccess,
    terminalReason: strictSuccess ? "actor-finish" : "task-turn-budget",
    contractSha256: "a".repeat(64), fixtureSha256: "b".repeat(64), verifierSha256: "c".repeat(64),
    trajectorySha256: "d".repeat(64), policySha256: "e".repeat(64), outputSha256: "f".repeat(64) };
}
export function practiceCompletionReceipt() {
  return { method: "autonomous-whole-task-practice-v1", completed: true, sameBrain: true, noCritic: true,
    architectureChanged: false, manifestSha256: "a".repeat(64),
    targetPaths: ["decoder.action_argument_head.condition", "decoder.tool_route_head.internal_query"],
    sourceParameterSha256: "e".repeat(64), finalParameterSha256: "1".repeat(64),
    discovery: [practiceTaskReceipt(false), practiceTaskReceipt()], rewrites: [],
    nativeUpdate: { applied: true, changed: true, loss: .1, terms: 2, sourceSha256: "a".repeat(64),
      beforeSelectedSha256: "b".repeat(64), afterSelectedSha256: "c".repeat(64) },
    creditMethod: "turn-boundary-monte-carlo-reinforce" };
}
