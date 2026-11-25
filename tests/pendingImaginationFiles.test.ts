/** Actual pending FILE-DATA helpers, synthetic dormant attempt metadata.
 * Real FS/hash/headroom checks; no Brain, Source, archive issuer, Worker,
 * generation, learning, live authorization or persistent RAM lease proof.
 */
import { createHash } from "node:crypto";
import { link, lstat, mkdir, mkdtemp, readFile, realpath, rm, statfs, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { checkedImaginationAttemptPointer } from "../src/main/ultraInheritedImagination";
import { collectPendingImaginationNamespace, requireUnsanitizedInheritedImaginationArchive,
  safeUltraStatePath, verifyPendingImaginationCensus } from "../src/main/ultraStatePortability";

const sha = (value: string | Uint8Array): string => createHash("sha256").update(value).digest("hex");
const tupleHash = (parts: string[]) => sha(JSON.stringify(parts));
function dormantAttempt() {
  const rootBrainId = "file-data-root", rootExecutionId = "a".repeat(64), sourceActionId = "b".repeat(32);
  const rootActionId = tupleHash(["inherited-new-effect-1", rootBrainId, rootExecutionId, sourceActionId]).slice(0, 32);
  const reference = (kind: string, action: string) => ({ sequence: 1, sourceRef: `trace:ultra-inherited-imagination-${kind}:${action}`,
    sourceDigest: "c".repeat(64), rowDigest: "d".repeat(64), attentionEpoch: 0, recordedAt: "synthetic dormant DATA" });
  const authorizationExecutionId = "11111111-2222-4333-8444-555555555555";
  const record = { format: "omni-ultra-inherited-imagination-attempt", version: 1, rootBrainId, rootExecutionId,
    rootTurnId: "file-data-turn", rootActionId, sourceBrainId: "file-data-source", sourceTurnId: "source-turn", sourceActionId,
    intentSha256: "e".repeat(64), choiceSha256: "f".repeat(64), generationFamilySha256: "1".repeat(64),
    authorizationExecutionId, authorizationIntentSha256: "2".repeat(64),
    operationId: tupleHash(["native-inherited-imagination-data-1", rootBrainId, rootExecutionId, rootActionId, authorizationExecutionId]),
    stage: "started", sourceIntentRef: reference("intent", sourceActionId), rootIntentRef: reference("intent", rootActionId) };
  const attempt = { record, sourceRef: reference("attempt", sourceActionId), rootRef: reference("attempt", rootActionId) };
  checkedImaginationAttemptPointer(attempt); // Schema validity is not live permission.
  return { attempt, namespace: `inherited-imagination/${rootExecutionId}/${rootActionId}` };
}

async function withTree(run: (root: string) => Promise<void>) {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-pending-file-data-")));
  let succeeded = false;
  try {
    const disk = await statfs(root);
    if (disk.bavail * disk.bsize < 1024 ** 3) throw new Error("Actual test disk has less than the 1GiB diagnostic floor.");
    await run(root);
    succeeded = true;
  } finally {
    // Catch the actual test body result rather than relying on framework state
    // which can be populated only after teardown. Keep every failed tree.
    console.info("PENDING_FILE_DATA_TREE", JSON.stringify({ root, retained: !succeeded, wholeBrain: false }));
    if (succeeded) await rm(root, { recursive: true });
  }
}

it("preserves exact UUID/final/temp/zero-byte progress without parsing or rewriting it", () => withTree(async root => {
  const { attempt, namespace } = dormantAttempt(), original = JSON.stringify(attempt), files = new Map<string, string>();
  const directory = join(root, namespace), artifacts = join(directory, "artifacts");
  await mkdir(artifacts, { recursive: true });
  const payloads = new Map([
    ["artifacts/" + "3".repeat(32) + ".png", Buffer.alloc(131079, 91)],
    ["artifacts/" + "4".repeat(64) + ".wav", Buffer.from([0, 255, 128, 10])],
    ["artifacts/." + "5".repeat(32) + ".mp4." + "6".repeat(32) + ".tmp", Buffer.from("partial codec copy")],
    ["result.json", Buffer.alloc(0)],
    ["pending-files.jsonl", Buffer.from('{"unfinished":')]
  ]);
  for (const [name, raw] of payloads) await writeFile(join(directory, name), raw);
  const admissions: number[] = [];
  const census = await collectPendingImaginationNamespace(root, attempt, files, { admit: bytes => { admissions.push(bytes); } });
  expect(files.size).toBe(payloads.size);
  for (const file of census.files) {
    const name = file.relative.slice(namespace.length + 1), expected = payloads.get(name)!;
    expect(safeUltraStatePath(file.relative)).toBe(true);
    expect(file.sha256).toBe(sha(expected));
    expect(await readFile(file.path)).toEqual(expected);
    expect(file.identity[2]).toBe(BigInt(expected.length));
  }
  expect(admissions.length).toBeGreaterThan(payloads.size);
  expect(Math.max(...admissions)).toBeLessThan(1024 ** 2);
  expect(JSON.stringify(attempt)).toBe(original);
  await verifyPendingImaginationCensus(census);
  expect(() => requireUnsanitizedInheritedImaginationArchive({} as never, { version: 1, content: "unsanitized" }))
    .toThrow("actual main-issued"); // FILE-DATA cannot manufacture an archive issuer.
}));

it("allows normal ancestor housekeeping but detects exact action-directory membership changes", () => withTree(async root => {
  const { attempt, namespace } = dormantAttempt(), directory = join(root, namespace);
  await mkdir(join(directory, "artifacts"), { recursive: true });
  await writeFile(join(directory, "result.json"), "partial");
  const census = await collectPendingImaginationNamespace(root, attempt, new Map(), {});
  await writeFile(join(root, "conversation.sqlite3"), "synthetic housekeeping DATA");
  await writeFile(join(root, "inherited-imagination", "unrelated-action-data"), "unrelated");
  await verifyPendingImaginationCensus(census);
  await writeFile(join(directory, "new-unlisted-file"), "must invalidate the captured namespace");
  await expect(verifyPendingImaginationCensus(census)).rejects.toThrow("directory changed");
}));

it("represents empty or absent preforward namespaces with the unchanged original attempt", () => withTree(async root => {
  const { attempt, namespace } = dormantAttempt(), original = JSON.stringify(attempt);
  const missing = await collectPendingImaginationNamespace(root, attempt, new Map(), {});
  expect(missing.files).toHaveLength(0);
  expect(missing.missing.length).toBeGreaterThan(0);
  await verifyPendingImaginationCensus(missing);
  await expect(lstat(join(root, namespace))).rejects.toMatchObject({ code: "ENOENT" });
  await mkdir(join(root, namespace, "artifacts"), { recursive: true });
  const empty = await collectPendingImaginationNamespace(root, attempt, new Map(), {});
  expect(empty.files).toHaveLength(0);
  await verifyPendingImaginationCensus(empty);
  expect(JSON.stringify(attempt)).toBe(original);
  await expect(verifyPendingImaginationCensus(missing)).rejects.toThrow("empty/absent");
}));

it("refuses pending hardlinks and symlinked media rather than importing a path as custody", () => withTree(async root => {
  const { attempt, namespace } = dormantAttempt(), directory = join(root, namespace, "artifacts");
  await mkdir(directory, { recursive: true });
  const outside = join(root, "outside-data"), media = join(directory, "7".repeat(32) + ".png");
  await writeFile(outside, "not owned by an imported path");
  await link(outside, media);
  await expect(collectPendingImaginationNamespace(root, attempt, new Map(), {})).rejects.toThrow("unaliased regular file");
  await rm(media);
  await symlink(outside, media);
  await expect(collectPendingImaginationNamespace(root, attempt, new Map(), {})).rejects.toThrow("Unknown/reparse/special");
  expect(await readFile(outside, "utf8")).toBe("not owned by an imported path");
}));

it("detects same-length progress mutation and refuses an admission callback without deleting data", () => withTree(async root => {
  const { attempt, namespace } = dormantAttempt(), directory = join(root, namespace);
  await mkdir(directory, { recursive: true });
  const path = join(directory, "result.json");
  await writeFile(path, "first");
  const census = await collectPendingImaginationNamespace(root, attempt, new Map(), {});
  await writeFile(path, "other");
  await expect(verifyPendingImaginationCensus(census)).rejects.toThrow("exact unaliased");
  const refused = new Map<string, string>();
  await expect(collectPendingImaginationNamespace(root, attempt, refused, {
    admit: (_bytes, purpose) => { if (purpose === "pending media retained file descriptors") throw new Error("synthetic caller refusal"); }
  })).rejects.toThrow("synthetic caller refusal");
  expect(refused.size).toBe(0);
  expect(await readFile(path, "utf8")).toBe("other");
}));
