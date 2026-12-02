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

it("recognizes only exact App-attributed replay evidence for both local and inherited jobs", () => {
  const d = (value: string) => createHash("sha256").update(value).digest("hex");
  const owner = "merged-owner", sourceGraphId = "original-scope", sourceRootSha256 = "a".repeat(64);
  const observationId = "reviewed-observation", turnId = `app-${observationId}`, inputSha256 = d("reviewed App text");
  const inputProvenance = { kind: "mcp-app", sourceBrainId: "historical.observer", serverId: "app-server", serverLabel: "App 🚦",
    endpoint: "https://app.example.test/mcp", resourceUri: "ui://original", artifactId: "artifact", captureSha256: d("capture"),
    originalCallBrainId: "source-call", toolId: "show-result", reviewId: "review", observationId, streamId: "stream", ordinal: 1,
    recordSha256: d("record"), dataSha256: d("data"), nativeFrontierSha256: d("frontier"), inputSha256 };
  const localJob = { format: "omni-chat-slow-learning-job", formatVersion: 1, evidenceRole: "mcp-app", turnId, inputSha256,
    jobId: d(`${owner}\0${turnId}\0${inputSha256}\0chat-slow-learning-v1`), afterimageId: "", candidateCheckpoint: "last-atomic-neural-generation" };
  const sourceJobId = d(`${sourceGraphId}\0${turnId}\0${inputSha256}\0chat-slow-learning-v1`);
  const inheritedJob = { ...localJob, jobId: d(`${owner}\0${sourceGraphId}\0${sourceRootSha256}\0${sourceJobId}\0mini-inherited-replay-v1`),
    inheritedReplay: { sourceGraphId, sourceRootSha256, sourceJobId, evidenceParentId: sourceGraphId,
      sourceSequence: 1, sourcePayloadSha256: d("payload"), sourceRowSha256: d("row") } };
  const groups = [{ sourceGraphId, sourceRootSha256, firstRegion: 2, regionCount: 2 }];
  const localQueue = (job: unknown) => ({ version: 1, brainId: owner, pending: [job], completed: [] });
  const inheritedQueue = (job: unknown) => ({ ...localQueue(job), version: 2,
    inheritedReplay: { streaks: { [sourceGraphId]: 0 }, completed: {} } });
  for (const [job, queue, evidence] of [
    [localJob, localQueue, d(`omni-mini-connected-expert-replay-v1\0mcp-app\0${turnId}\0${inputSha256}`)],
    [inheritedJob, inheritedQueue, d(`${sourceGraphId}\0${sourceRootSha256}\0${sourceJobId}\0mini-inherited-expert-v1`)],
  ] as const) {
    expect(checkedMiniConnectedReplayEvidence(queue({ ...job, inputProvenance }), owner, groups)).toEqual([evidence]);
    expect(() => checkedMiniConnectedReplayEvidence(queue(job), owner, groups)).toThrow();
    expect(() => checkedMiniConnectedReplayEvidence(queue({ ...job, evidenceRole: "human", inputProvenance }), owner, groups)).toThrow();
    for (const invalid of [{ inputSha256: d("another input") }, { observationId: "another-observation" }, { sourceBrainId: "invalid:owner" },
      { sourceBrainId: "a".repeat(129) }, { serverLabel: "" }, { endpoint: "" }, { resourceUri: "" }, { serverLabel: "\uD800" }, { extra: "unknown" }]) {
      expect(() => checkedMiniConnectedReplayEvidence(queue({ ...job, inputProvenance: { ...inputProvenance, ...invalid } }), owner, groups)).toThrow();
    }
  }
});

it("validates completed replay capacity separately for the local owner and each sealed source group", () => {
  const d = (value: string) => createHash("sha256").update(value).digest("hex");
  const owner = "merged-owner", turnId = "saved-turn", inputSha256 = d("accepted message");
  const jobId = d(`${owner}\0${turnId}\0${inputSha256}\0chat-slow-learning-v1`);
  const job = { format: "omni-chat-slow-learning-job", formatVersion: 1, evidenceRole: "human", turnId, inputSha256, jobId };
  const groups = [
    { sourceGraphId: "left-graph", sourceRootSha256: "a".repeat(64), firstRegion: 0, regionCount: 2 },
    { sourceGraphId: "right-graph", sourceRootSha256: "b".repeat(64), firstRegion: 2, regionCount: 2 },
  ];
  const local = Array.from({ length: 257 }, (_, index) => d(`local ${index}`));
  const inherited = (group: typeof groups[number], count: number) => {
    const { sourceGraphId, sourceRootSha256 } = group;
    return Object.fromEntries(Array.from({ length: count }, (_, index) => {
      const sourceJobId = d(`${sourceGraphId} completed ${index}`);
      const completedId = d(`${owner}\0${sourceGraphId}\0${sourceRootSha256}\0${sourceJobId}\0mini-inherited-replay-v1`);
      return [completedId, { sourceGraphId, sourceRootSha256, sourceJobId }] as const;
    }));
  };
  const v2 = (localIds: string[], leftCount: number, rightCount: number) => {
    const completed = { ...inherited(groups[0]!, leftCount), ...inherited(groups[1]!, rightCount) };
    return { version: 2, brainId: owner, pending: [job], completed: [...localIds, ...Object.keys(completed)],
      inheritedReplay: { streaks: { "left-graph": 0, "right-graph": 0 }, completed } };
  };
  const valid = v2(local.slice(0, 256), 256, 256);
  const unchanged = structuredClone(valid);
  expect(checkedMiniConnectedReplayEvidence(valid, owner, groups)).toEqual([
    d(`omni-mini-connected-expert-replay-v1\0human\0${turnId}\0${inputSha256}`),
  ]);
  expect(valid).toEqual(unchanged);
  const legacy = { version: 1, brainId: owner, pending: [], completed: local.slice(0, 256) };
  expect(checkedMiniConnectedReplayEvidence(legacy, owner, groups)).toEqual([]);
  expect(() => checkedMiniConnectedReplayEvidence({ ...legacy, completed: local }, owner, groups)).toThrow();
  expect(() => checkedMiniConnectedReplayEvidence(v2(local, 1, 1), owner, groups)).toThrow();
  expect(() => checkedMiniConnectedReplayEvidence(v2([], 257, 1), owner, groups)).toThrow();
  expect(() => checkedMiniConnectedReplayEvidence(v2([], 1, 257), owner, groups)).toThrow();
  expect(() => checkedMiniConnectedReplayEvidence(v2([local[0]!, local[0]!], 1, 1), owner, groups)).toThrow();
  expect(() => checkedMiniConnectedReplayEvidence(v2([jobId], 1, 1), owner, groups)).toThrow();
  const stale = v2([], 1, 1);
  const staleKey = stale.completed[0]!;
  stale.inheritedReplay.completed[staleKey] = { ...stale.inheritedReplay.completed[staleKey]!, sourceRootSha256: "f".repeat(64) };
  expect(() => checkedMiniConnectedReplayEvidence(stale, owner, groups)).toThrow(/scope|Root/i);
});
