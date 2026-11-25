/** NEW Core-only transfer faults. Actual Controller/ToolExecutor/private scope,
 * Source/Core/Registry/SQLite/FS; child inference/fork-copy/process readings are
 * inert. The explicit one-GiB micro-fixture disk floor leaves production20GiB.
 */
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { agentOutputFixture } from "./fixtures/agentOutput";
import { AgentParentOutputScope, type AgentParentOutputAdoption } from "../src/main/agentOutputTransfer";
import { chatOutputCustodyFor } from "../src/main/chatOutputCustody";
import { requireAgentParentExecution } from "../src/main/toolExecutor";

vi.mock("../src/main/diskSpace", async original => {
  const actual = await original<typeof import("../src/main/diskSpace")>();
  return { ...actual, adaptiveDiskReserve: () => 1024 ** 3,
    requireDiskWrite: async (path: string, components: Parameters<typeof actual.requireDiskWrite>[1]) => {
      const measurement = await actual.readDiskSpace(path);
      const originalReport = actual.calculateDiskSpaceReport({ ...measurement, components });
      const remaining = originalReport.projectedRemainingBytes;
      const report = { ...originalReport, mandatoryReserveBytes: 1024 ** 3,
        projectedAboveReserveBytes: Math.max(0, remaining - 1024 ** 3), paused: remaining <= 1024 ** 3 };
      if (report.paused) throw new actual.DiskReservePauseError(report);
      return report;
    } };
});
const fixtures: Awaited<ReturnType<typeof agentOutputFixture>>[] = [];
beforeAll(() => {
  expect([22, 24]).toContain(Number(process.versions.node.split(".")[0]));
  if (process.env.OMNI_AGENT_CORE_NODE_EXEC) {
    expect(process.execPath).toBe(process.env.OMNI_AGENT_CORE_NODE_EXEC);
    console.info("Agent Core fault worker runtime", { version: process.version, execPath: process.execPath });
  }
});
afterEach(async () => {
  try { for (const f of fixtures.splice(0).reverse()) await f.close(); }
  finally { vi.restoreAllMocks(); }
});
async function fixture() { const f = await agentOutputFixture(); fixtures.push(f); return f; }
type Fixture = Awaited<ReturnType<typeof fixture>>;
const rows = (f: Fixture) => f.p.db.prepare(
  "SELECT token,owner,kind,bytes,state,pid,session FROM leases WHERE owner='brain' AND kind='ram' ORDER BY token").all();

describe("actual Core agent-output registration and retirement faults", () => {
  it("settles a partial exact lease association ACK without a new scope proof, allocation or child call", async () => {
    const f = await fixture();
    let binding: AgentParentOutputAdoption | undefined, originalRows: ReturnType<typeof rows> | undefined;
    let selected: object | undefined, owner: AgentParentOutputScope | undefined, failed = false;
    const realAdoption = AgentParentOutputScope.prototype.adoption;
    const adoption = vi.spyOn(AgentParentOutputScope.prototype, "adoption").mockImplementation(function(this: AgentParentOutputScope, actualCore, result) {
      const value = realAdoption.call(this, actualCore, result);
      if (!binding) {
        expect(value.leases.length).toBeGreaterThan(1);
        binding = value; selected = value.leases[1]; owner = this; originalRows = rows(f);
      }
      return value;
    });
    const realSet = WeakMap.prototype.set;
    const association = vi.spyOn(WeakMap.prototype, "set").mockImplementation(function(this: WeakMap<object, unknown>, key, value) {
      const result = realSet.call(this, key, value);
      // The real association is installed before its ACK fails. Prevalidation
      // has completed; Core's private retained record already owns all rows.
      if (!failed && selected && key === selected && value === owner) {
        failed = true; throw new Error("actual parent lease-association ACK lost");
      }
      return result;
    });
    try { await expect(f.run()).rejects.toThrow(/lease-association ACK lost/); }
    finally { association.mockRestore(); adoption.mockRestore(); }
    expect(failed).toBe(true); expect(binding).toBeTruthy(); expect(originalRows).toBeTruthy();
    const scope = f.scopes[0]!, core = chatOutputCustodyFor(f.parentResult)!;
    expect(() => core.requireAgentParentOutputRegistration(scope, f.parentResult)).toThrow(/registration/);
    expect(rows(f)).toEqual(originalRows);
    const freshProof = vi.spyOn(scope, "requireAdoption").mockImplementation(() => { throw new Error("No fresh adoption/source proof on fixed retry."); });
    const freshTuple = vi.spyOn(scope, "adoption").mockImplementation(() => { throw new Error("No replacement adoption tuple."); });
    const reserve = vi.spyOn(f.p.registry, "reserveHostReceive").mockRejectedValue(new Error("No new allocation during exact registration retry."));
    try {
      core.adoptAgentParentOutput(scope, f.parentResult);
      expect(() => core.requireAgentParentOutputRegistration(scope, f.parentResult)).not.toThrow();
      expect(freshProof).not.toHaveBeenCalled(); expect(freshTuple).not.toHaveBeenCalled(); expect(reserve).not.toHaveBeenCalled();
      expect(rows(f)).toEqual(originalRows);
      for (const lease of binding!.leases) expect(() => lease.requireHeld()).not.toThrow();
      expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1);
    } finally { freshProof.mockRestore(); freshTuple.mockRestore(); reserve.mockRestore(); }
    await f.finish();
    for (const lease of binding!.leases) expect(() => lease.requireHeld()).toThrow(/no longer open/);
  });

  it("retains real registration after a lost mark ACK and rejects another result before the exact mark-only retry", async () => {
    const f = await fixture();
    let failed = false, originalRows: ReturnType<typeof rows> | undefined;
    const realMark = AgentParentOutputScope.prototype.markAdopted;
    const mark = vi.spyOn(AgentParentOutputScope.prototype, "markAdopted").mockImplementation(function(this: AgentParentOutputScope, actualCore, result) {
      realMark.call(this, actualCore, result);
      if (!failed) { failed = true; originalRows = rows(f); throw new Error("actual parent mark ACK lost"); }
    });
    await expect(f.run()).rejects.toThrow(/parent mark ACK lost/);
    const scope = f.scopes[0]!, core = chatOutputCustodyFor(f.parentResult)!;
    expect(() => core.requireAgentParentOutputRegistration(scope, f.parentResult)).not.toThrow();
    expect(() => core.adoptAgentParentOutput(scope, { ...f.parentResult })).toThrow(/adoption identity/);
    expect(mark).toHaveBeenCalledTimes(1); expect(rows(f)).toEqual(originalRows);
    const freshProof = vi.spyOn(scope, "requireAdoption").mockImplementation(() => { throw new Error("No fresh source proof after a mark ACK loss."); });
    const freshTuple = vi.spyOn(scope, "adoption").mockImplementation(() => { throw new Error("No new tuple after registration."); });
    const reserve = vi.spyOn(f.p.registry, "reserveHostReceive").mockRejectedValue(new Error("No new mark-retry allocation."));
    try {
      core.adoptAgentParentOutput(scope, f.parentResult);
      expect(mark).toHaveBeenCalledTimes(2); expect(rows(f)).toEqual(originalRows);
      expect(freshProof).not.toHaveBeenCalled(); expect(freshTuple).not.toHaveBeenCalled(); expect(reserve).not.toHaveBeenCalled();
      expect(() => core.requireAgentParentOutputRegistration(scope, f.parentResult)).not.toThrow();
      expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1);
    } finally { freshProof.mockRestore(); freshTuple.mockRestore(); reserve.mockRestore(); mark.mockRestore(); }
    await f.finish();
  });

  it("keeps scope retirement lexical and SavedOrigin blocked across actual receive-end and final scope ACK failures", async () => {
    const f = await fixture(); await f.run();
    const scope = f.scopes[0]!, core = chatOutputCustodyFor(f.parentResult)!, binding = scope.adoption(core, f.parentResult);
    expect(() => core.requireAgentParentOutputRetirement(scope)).toThrow(/no-future-copy/);
    await expect(scope.retireAdopted(core)).rejects.toThrow(/no-future-copy/);
    expect(() => requireAgentParentExecution(scope.execution, scope)).not.toThrow();
    const receive = vi.mocked(f.service.engine.endChatOutputReceive), realReceive = receive.getMockImplementation()!;
    let receiveFailure = true, scopeFailure = true, slotChecks = 0;
    receive.mockImplementation(async target => {
      await realReceive(target);
      if (receiveFailure) { receiveFailure = false; throw new Error("actual parent receive-end ACK lost"); }
    });
    const realRetire = AgentParentOutputScope.prototype.retireAdopted;
    const retire = vi.spyOn(scope, "retireAdopted").mockImplementation(async actualCore => {
      // All source/copy resources have ended now, but the genuine pending
      // agent scope alone still forbids saved-origin retirement.
      core.requireAgentParentOutputRetirement(scope); slotChecks++;
      expect(() => core.requireSavedOriginRetirement(f.parentExpectation)).toThrow(/no-future-copy/);
      await realRetire.call(scope, actualCore);
      if (scopeFailure) { scopeFailure = false; throw new Error("actual parent final-scope ACK lost"); }
    });
    await expect(f.finish()).rejects.toThrow(/receive-end ACK lost/);
    expect(retire).not.toHaveBeenCalled(); expect(slotChecks).toBe(0);
    expect(() => requireAgentParentExecution(scope.execution, scope)).not.toThrow();
    expect(() => core.requireAgentParentOutputRetirement(scope)).toThrow(/no-future-copy/);
    expect(() => core.requireSavedOriginRetirement(f.parentExpectation)).toThrow(/no-future-copy/);
    for (const lease of binding.leases) expect(() => lease.requireHeld()).toThrow(/no longer open/);
    const freshProof = vi.spyOn(scope, "requireAdoption").mockImplementation(() => { throw new Error("No fresh source/epoch proof in final cleanup."); });
    const reserve = vi.spyOn(f.p.registry, "reserveHostReceive").mockRejectedValue(new Error("No allocation in final cleanup."));
    try {
      await expect(core.retryCompletion()).rejects.toThrow(/final-scope ACK lost/);
      expect(slotChecks).toBe(1);
      expect(() => core.requireSavedOriginRetirement(f.parentExpectation)).toThrow(/no-future-copy/);
      expect(() => requireAgentParentExecution(scope.execution, scope)).toThrow(/private authorized ToolExecutor issuer/);
      // The scope already did its actual retirement. The original method
      // acknowledges only that same Core without a second terminal cleanup.
      retire.mockImplementation(actualCore => realRetire.call(scope, actualCore));
      await core.retryCompletion();
      expect(() => core.requireSavedOriginRetirement(f.parentExpectation)).not.toThrow();
      expect(slotChecks).toBe(1); expect(freshProof).not.toHaveBeenCalled(); expect(reserve).not.toHaveBeenCalled();
      expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1);
      await scope.retireAdopted(core);
    } finally { freshProof.mockRestore(); reserve.mockRestore(); retire.mockRestore(); }
  });
});
