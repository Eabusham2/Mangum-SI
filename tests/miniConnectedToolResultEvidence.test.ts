import { join, resolve } from "node:path";
import { expect, it } from "vitest";
import { EngineSupervisor } from "../src/main/engineSupervisor";
import { hostClockSnapshot } from "../src/main/hostClock";
import { miniTypedUtilityOutput, miniUtilityEvidenceRoute } from "../src/main/miniConnectedUtilityEvidence";

const timeZone = "America/Chicago";
const clock = {
  wallMs: () => 1_791_198_733_456,
  monotonicMs: () => 5_432.125,
  sessionId: "b06f8d2c-6b69-481e-bfaa-4989df89bfa1"
};

it("recognizes an exact stock host-clock read, including a requested time-zone alias", () => {
  const result = hostClockSnapshot(clock, timeZone);
  expect(miniUtilityEvidenceRoute("system.time", "now")).toBe(true);
  expect(miniTypedUtilityOutput("system.time", "now", { timeZone }, result)).toBe(true);
  expect(miniTypedUtilityOutput("system.time", "now", { timeZone: "US/Central" }, result)).toBe(true);
  expect(miniTypedUtilityOutput("system.time", "now", {}, result)).toBe(true);
});

it("rejects drifted, extended, or wrong-zone clock evidence rather than learning extra data", () => {
  const result = hostClockSnapshot(clock, timeZone);
  for (const [args, changed] of [
    [{ timeZone: "UTC" }, result], [{ timeZone, key: "not a clock argument" }, result],
    [{ timeZone }, { ...result, utc: "2026-10-05T11:12:13.459Z" }],
    [{ timeZone }, { ...result, utcOffsetMinutes: 0 }], [{ timeZone }, { ...result, local: "not an observed local date" }],
    [{ timeZone }, { ...result, sessionId: "foreign opaque data" }],
    [{ timeZone }, { ...result, monotonicMilliseconds: Infinity }], [{ timeZone }, { ...result, extra: "not a clock field" }]
  ] as const) expect(miniTypedUtilityOutput("system.time", "now", args, changed)).toBe(false);
});

function actionResultTransport(toolId: string, action: string, workerPid = 73) {
  const brainId = "saved-mini", storagePath = resolve("fixture", brainId), evidenceId = "a".repeat(64);
  const supervisor = new EngineSupervisor({ appPath: process.cwd(), memoryOwnerMode: "brain-worker-family", memoryOwnerBrainId: brainId });
  // Make the original-process guard visible but stop at Main's real final
  // dispatch callback. No subprocess, neural owner, or filesystem access.
  Object.defineProperty(supervisor, "child", { value: { pid: 73, killed: false, exitCode: null, stdin: { writable: true } } });
  const stopped = new Error("fixture reached the real loaded-owner pre-dispatch gate");
  const request = supervisor.requestLoadedConnectedMiniActionResult({ brainId, storagePath, evidenceId,
    executionId: "a89db586-0713-4c07-bde1-7343b2624b8d", evidencePath: join(storagePath, "engine", "action-result-learning", "evidence", `${evidenceId}.jsonl`),
    evidenceSha256: "b".repeat(64), expectedRootSha256: "c".repeat(64), provenance: { originBrainId: brainId, toolId, action },
    payloadJson: '{"output":{},"outputPresent":true}' }, workerPid, new AbortController().signal,
    { brainId, requestId: evidenceId, owner: "training", label: "Retained fixture evidence", beforeDispatch: async () => { throw stopped; } });
  return { stopped, request };
}

it.each([["utility.calculate", "evaluate"], ["utility.convert", "units"], ["system.time", "now"]] as const)(
  "routes completed evidence for %s:%s through the original-loaded-worker gate", async (tool, action) => {
    const { request, stopped } = actionResultTransport(tool, action);
    await expect(request).rejects.toBe(stopped);
  });

it("does not use the wider evidence route for an unrecognized action or a replaced worker", async () => {
  for (const sample of [actionResultTransport("system.time", "set"), actionResultTransport("mcp.fixture", "now"),
    actionResultTransport("system.time", "now", 74)]) {
    await expect(sample.request).rejects.not.toBe(sample.stopped);
  }
});
