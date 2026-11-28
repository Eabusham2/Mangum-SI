import { createHash } from "node:crypto";

interface Group { sourceGraphId: string; sourceRootSha256: string; firstRegion: number; regionCount: number }
type Row = Record<string, unknown>;
const SHA = /^[a-f0-9]{64}$/;
const sha = (value: unknown): value is string => typeof value === "string" && SHA.test(value);
const count = (value: unknown, minimum = 0): value is number => typeof value === "number" && Number.isSafeInteger(value) && value >= minimum;
const digest = (value: string) => createHash("sha256").update(value).digest("hex");
const object = (value: unknown): Row => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Connected Mini replay needs its exact owned record.");
  return value as Row;
};
const keys = (value: Row, names: readonly string[]) => Object.keys(value).length === names.length && names.every(k => Object.hasOwn(value, k));

/** Only the scheduling/evidence coordinates; native still verifies the original message and cursor. */
export function checkedMiniConnectedReplayEvidence(value: unknown, owner: string, groups: readonly Group[] = []): string[] {
  const queue = object(value), inherited = queue.version === 2 ? object(queue.inheritedReplay) : null;
  const allowed = ["version", "brainId", "pending", "completed", "trainingSteps", ...(inherited ? ["inheritedReplay"] : [])];
  if (queue.version !== 1 && queue.version !== 2 || queue.brainId !== owner || !Array.isArray(queue.pending) ||
      !Array.isArray(queue.completed) || queue.completed.length > 256 || !queue.completed.every(sha) || new Set(queue.completed).size !== queue.completed.length ||
      !Object.keys(queue).every(key => allowed.includes(key)) || queue.trainingSteps !== undefined && !count(queue.trainingSteps))
    throw new Error("Connected Mini replay lost its original retained owner.");
  const group = (key: unknown) => groups.find(g => g.sourceGraphId === key);
  const streaks = inherited ? object(inherited.streaks) : {};
  const originKeys = ["sourceGraphId", "sourceRootSha256", "sourceJobId"];
  const completed = new Set(queue.completed);
  const checkOrigin = (raw: unknown, jobId: unknown, pending: boolean) => {
    const origin = object(raw), source = group(origin.sourceGraphId);
    if (!source || !Object.hasOwn(streaks, source.sourceGraphId) || !sha(origin.sourceJobId) ||
        source.sourceRootSha256 !== origin.sourceRootSha256 || !keys(origin, pending ? [...originKeys, "evidenceParentId", "sourceSequence",
          "sourcePayloadSha256", "sourceRowSha256"] : originKeys) ||
        digest(`${owner}\0${source.sourceGraphId}\0${source.sourceRootSha256}\0${origin.sourceJobId}\0mini-inherited-replay-v1`) !== jobId)
      throw new Error("Connected Mini replay lost its exact original group scope or Root.");
    return { origin, source, originalJobId: origin.sourceJobId };
  };
  if (inherited) {
    if (!keys(inherited, ["streaks", "completed"]) || !Object.keys(streaks).length ||
        Object.entries(streaks).some(([key, n]) => !group(key) || !count(n))) throw new Error("Connected Mini replay lost its exact group novelty scopes.");
    for (const [key, origin] of Object.entries(object(inherited.completed))) {
      if (!completed.has(key)) throw new Error("Connected Mini replay lost its original group tombstone.");
      checkOrigin(origin, key, false);
    }
  }
  return queue.pending.map(value => {
    const job = object(value), { evidenceRole, turnId, inputSha256, jobId } = job;
    if (job.format !== "omni-chat-slow-learning-job" || job.formatVersion !== 1 || evidenceRole !== "human" && evidenceRole !== "brain" ||
        typeof turnId !== "string" || !turnId || Array.from(turnId).length > 133 || turnId.includes("\0") || !sha(inputSha256) || !sha(jobId) ||
        completed.has(jobId)) throw new Error("Connected Mini replay found an invalid original pending cursor.");
    completed.add(jobId);
    if (!Object.hasOwn(job, "inheritedReplay")) {
      if (digest(`${owner}\0${turnId}\0${inputSha256}\0chat-slow-learning-v1`) !== jobId)
        throw new Error("Connected Mini replay found an invalid original pending cursor.");
      return digest(`omni-mini-connected-expert-replay-v1\0${evidenceRole}\0${turnId}\0${inputSha256}`);
    }
    const { origin, source, originalJobId } = checkOrigin(job.inheritedReplay, jobId, true), evidence = group(origin.evidenceParentId);
    if (!evidence || evidence.firstRegion > source.firstRegion || source.firstRegion + source.regionCount > evidence.firstRegion + evidence.regionCount ||
        !count(origin.sourceSequence, 1) || !sha(origin.sourcePayloadSha256) || !sha(origin.sourceRowSha256) || job.afterimageId !== "" ||
        job.candidateCheckpoint !== "last-atomic-neural-generation" || Object.hasOwn(job, "inputProvenance") ||
        digest(`${source.sourceGraphId}\0${turnId}\0${inputSha256}\0chat-slow-learning-v1`) !== originalJobId)
      throw new Error("Connected Mini replay needs its original selected group message.");
    return digest(`${source.sourceGraphId}\0${source.sourceRootSha256}\0${originalJobId}\0mini-inherited-expert-v1`);
  });
}
