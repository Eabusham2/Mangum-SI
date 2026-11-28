import { expect, it } from "vitest";
import { createHash } from "node:crypto";
import { checkedMiniConnectedExpertGrowth } from "../src/main/miniConnectedExpertGrowthState";
import { checkedMiniConnectedReplayEvidence } from "../src/main/miniConnectedReplayScope";

it("derives exact loaded expertise from consecutive native births only", () => {
  const parentRoots = ["a".repeat(64), "b".repeat(64)], first = { regionIndex: 1, expertIndex: 2, evidenceSha256: "e".repeat(64) };
  const value = { format: "omni-mini-connected-expert-growth", version: 1, noveltyStreak: 0,
    regions: parentRoots.map((parentRootSha256, index) => ({ parentRootSha256, retainedExpertCount: index ? 2 : 1 })), births: [first] };
  expect(checkedMiniConnectedExpertGrowth(value, parentRoots).currentCounts).toEqual([1, 3]);
  expect(() => checkedMiniConnectedExpertGrowth({ ...value, births: [{ ...first, expertIndex: 3 }] }, parentRoots)).toThrow();
  expect(() => checkedMiniConnectedExpertGrowth({ ...value, births: [first, { ...first, expertIndex: 3 }] }, parentRoots)).toThrow();
  expect(() => checkedMiniConnectedExpertGrowth(value, parentRoots.slice().reverse())).toThrow();
});

it("seals inherited expert-birth evidence to its original replay group and owner", () => {
  const d = (value: string) => createHash("sha256").update(value).digest("hex");
  const sourceGraphId = "original-scope", sourceRootSha256 = "a".repeat(64), owner = "merged-owner", turnId = "saved-turn";
  const inputSha256 = d("accepted exact message");
  const sourceJobId = d(`${sourceGraphId}\0${turnId}\0${inputSha256}\0chat-slow-learning-v1`);
  const origin = { sourceGraphId, sourceRootSha256, sourceJobId, evidenceParentId: sourceGraphId,
    sourceSequence: 1, sourcePayloadSha256: "b".repeat(64), sourceRowSha256: "c".repeat(64) };
  const job = { format: "omni-chat-slow-learning-job", formatVersion: 1, evidenceRole: "human", turnId, inputSha256,
    afterimageId: "", candidateCheckpoint: "last-atomic-neural-generation", inheritedReplay: origin,
    jobId: d(`${owner}\0${sourceGraphId}\0${sourceRootSha256}\0${sourceJobId}\0mini-inherited-replay-v1`) };
  const groups = [{ sourceGraphId, sourceRootSha256, firstRegion: 2, regionCount: 2 }];
  const queue = { version: 2, brainId: owner, pending: [job], completed: [], inheritedReplay: { streaks: { [sourceGraphId]: 0 }, completed: {} } };
  expect(checkedMiniConnectedReplayEvidence(queue, owner, groups)).toEqual([
    d(`${sourceGraphId}\0${sourceRootSha256}\0${sourceJobId}\0mini-inherited-expert-v1`)
  ]);
  expect(() => checkedMiniConnectedReplayEvidence(queue, owner, [{ ...groups[0]!, sourceRootSha256: "e".repeat(64) }])).toThrow(/scope|Root/i);
  expect(() => checkedMiniConnectedReplayEvidence({ ...queue, pending: [{ ...job, inheritedReplay: undefined }] }, owner, groups)).toThrow();
});
