/** ONE new actual Service/header-review/final-custody control. Source/Core/
 * Controller/tool/Registry/SQLite/FS are real; child inference/fork-copy and
 * process readings are controlled. Tiny fixture disk floor only:1GiB. */
import { afterEach, beforeAll, describe, expect, it, vi } from "vitest";
import { agentOutputFixture } from "./fixtures/agentOutput";
import { installAgentOutputReview, occupyAgentParentHeadroom } from "./fixtures/agentOutputReview";
import { chatOutputCustodyFor, ChatOutputReviewHold } from "../src/main/chatOutputCustody";
import { NonDesktopChatOutputParticipant } from "../src/main/chatOutputNonDesktop";
import { resourceConfigurationHash } from "../src/main/resourceConfigurationGuard";

vi.mock("../src/main/diskSpace", async original => {
  const actual = await original<typeof import("../src/main/diskSpace")>();
  return { ...actual, adaptiveDiskReserve: () => 1024 ** 3 };
});
const fixtures: Awaited<ReturnType<typeof agentOutputFixture>>[] = [];
beforeAll(() => {
  expect([22, 24]).toContain(Number(process.versions.node.split(".")[0]));
  if (process.env.OMNI_AGENT_REVIEW_NODE_EXEC) {
    expect(process.execPath).toBe(process.env.OMNI_AGENT_REVIEW_NODE_EXEC);
    console.info("Agent review worker runtime", { version: process.version, execPath: process.execPath });
  }
});
afterEach(async () => {
  try { for (const f of fixtures.splice(0).reverse()) await f.close(); }
  finally { vi.restoreAllMocks(); }
});

describe("actual adopted-agent review lifetime", () => {
  it("holds accepted header-denied scopes until awaited review settlement and drains the exact post-finish release ACK ticket", async () => {
    const f = await agentOutputFixture({ parentRamBudgetBytes: 192 * 1024 ** 2 }); fixtures.push(f);
    const result = await f.run(), scope = f.scopes[0]!, core = chatOutputCustodyFor(result)!;
    const binding = scope.adoption(core, result), participant = NonDesktopChatOutputParticipant.internal(result);
    if (!participant) throw new Error("No actual parent terminal participant.");
    await participant.prepare(result); // Admission precedes the later intentional quota pressure.
    const review = await installAgentOutputReview(f);
    const holds: ChatOutputReviewHold[] = [], realHold = core.holdReviewedOutput;
    vi.spyOn(core, "holdReviewedOutput").mockImplementation(expectation => {
      const hold = realHold.call(core, expectation); holds.push(hold); return hold;
    });
    let occupied: Awaited<ReturnType<typeof occupyAgentParentHeadroom>> | undefined, occupiedOnce = false;
    const realRefresh = core.refreshKnownResultConfiguration;
    const header = vi.spyOn(core, "refreshKnownResultConfiguration").mockImplementation(async (...args) => {
      if (!occupiedOnce) {
        occupiedOnce = true;
        // The review is genuinely accepted now. Occupy the actual new owner
        // ceiling BEFORE entering the header function/read window, rather
        // than substituting an error, a physical reading or a body-size cap.
        expect(scope.environment.runtimeEpoch).toBe(f.p.registry.activeRuntimeEpoch("brain"));
        occupied = await occupyAgentParentHeadroom(f);
      }
      return realRefresh.apply(core, args);
    });
    await expect(review.increase()).rejects.toThrow(/selected app RAM|physical transfer headroom/);
    expect(holds).toHaveLength(1); const serviceHold = holds[0]!;
    expect(serviceHold).toBeInstanceOf(ChatOutputReviewHold); expect(serviceHold.kind).toBe("live-review");
    expect((await f.service.repository.get("brain")).config.systemRamSharePercent).toBe(90);
    const parentEnds = () => vi.mocked(f.service.engine.endChatOutputReceive).mock.calls.filter(([target]) => target.brainId === "brain").length;
    const extra = core.holdReviewedOutput(f.parentExpectation);
    expect(extra).not.toBe(serviceHold); expect(extra.kind).toBe("live-review");
    await participant.close();
    expect(parentEnds()).toBe(0); expect(() => scope.parentResult).not.toThrow();
    for (const lease of binding.leases) expect(() => lease.requireHeld()).not.toThrow();
    await expect(core.retryCompletion()).rejects.toThrow(/ended copy\/receipt boundary/);
    expect(() => core.requireSavedOriginRetirement(f.parentExpectation)).toThrow(/no-future-copy/);
    await expect(core.releaseReviewedOutput(Object.create(ChatOutputReviewHold.prototype))).rejects.toThrow(/private hold\/Core/);
    await core.releaseReviewedOutput(extra);
    expect(parentEnds()).toBe(0); // Releasing one independent hold cannot erase the Service review's hold.
    for (const lease of binding.leases) expect(() => lease.requireHeld()).not.toThrow();

    if (!occupied) throw new Error("The actual header-admission pressure token was not issued.");
    await occupied.endAllocationPhase();
    header.mockRestore();
    const completionAck = new Error("actual review release ACK lost after final Core completion");
    const realRelease = core.releaseReviewedOutput; let loseAck = true;
    const release = vi.spyOn(core, "releaseReviewedOutput").mockImplementation(async hold => {
      await realRelease.call(core, hold);
      if (hold === serviceHold && loseAck) { loseAck = false; throw completionAck; }
    });
    // Exercise the private ending-cleanup distinction inside the REAL final
    // scope slot. It must not retroactively fence or await this same finish.
    const realRetire = scope.retireAdopted; let endingHold: ChatOutputReviewHold | undefined;
    vi.spyOn(scope, "retireAdopted").mockImplementation(async actualCore => {
      endingHold = core.holdReviewedOutput(f.parentExpectation);
      expect(endingHold.kind).toBe("ending-cleanup");
      await core.releaseReviewedOutput(endingHold);
      await realRetire.call(scope, actualCore);
    });
    const cap = f.service.holdChatOutputForPresentation(result, new Error("Retry the exact admitted header obligation."));
    await expect(cap.continue()).rejects.toBe(completionAck);
    expect(endingHold).toBeTruthy(); expect(parentEnds()).toBe(1);
    expect(() => scope.parentResult).toThrow(/retired/);
    expect(() => core.requireResult(result)).toThrow(/no open issued/);
    expect(f.service.chatOutputBudgetRecovery("brain")).toBeUndefined();
    expect(review.query).not.toHaveBeenCalled(); expect(review.update).toHaveBeenCalledTimes(1);
    for (const lease of binding.leases) expect(() => lease.requireHeld()).toThrow(/no longer open/);

    // The actual next settings writer drains the original release ticket
    // before its ordinary config validation. Stop that later, unrelated phase
    // with a rejecting guard; no new policy/source/runtime work is qualified.
    const current = await f.service.repository.get("brain"), stopped = new Error("fixed release ticket drained; ordinary settings intentionally unstarted");
    const reserve = vi.spyOn(f.p.registry, "reserveHostReceive").mockRejectedValue(new Error("No new allocation for a fixed review-release ACK."));
    let validations = 0;
    try {
      await expect(f.service.updateConfig("brain", current.config, { expectedConfigSha256: resourceConfigurationHash(current.config),
        signal: new AbortController().signal, async assertCurrent() { validations++; throw stopped; } })).rejects.toBe(stopped);
      expect(validations).toBe(1); expect(reserve).not.toHaveBeenCalled();
      expect(release.mock.calls.filter(([hold]) => hold === serviceHold)).toHaveLength(2);
      expect(review.update).toHaveBeenCalledTimes(1); expect(f.childSend).toHaveBeenCalledTimes(1); expect(f.fork).toHaveBeenCalledTimes(1);
      expect(() => core.requireSavedOriginRetirement(f.parentExpectation)).not.toThrow();
      expect(f.p.db.prepare("SELECT COUNT(*) AS n FROM host_agent_observations WHERE owner='brain'").get()!.n).toBe(1);
    } finally { reserve.mockRestore(); release.mockRestore(); }
  });
});
