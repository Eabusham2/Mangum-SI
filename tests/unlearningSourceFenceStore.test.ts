import { afterEach, expect, it } from "vitest";
import { createHash } from "node:crypto";
import { mkdtemp, readFile, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { UnlearningSourceFenceStore, unlearningSelectionSha256 } from "../src/main/unlearningSourceFenceStore";
import type { NativeUnlearningSourceSelection } from "../src/shared/unlearningSources";

const roots: string[] = [];
afterEach(async () => { await Promise.all(roots.splice(0).map(root => rm(root, { recursive: true, force: true }))); });
async function fixture(admit?: ConstructorParameters<typeof UnlearningSourceFenceStore>[1]) {
  const root = await mkdtemp(join(tmpdir(), "omni-forget-policy-")); roots.push(root);
  return new UnlearningSourceFenceStore(join(root, "private", "fences"), admit);
}
const selected: NativeUnlearningSourceSelection = { store: "host-message", id: "message:m1", logicalId: "message:m1", sha256: "a".repeat(64),
  replacementSha256: "b".repeat(64), spans: [{ start: 2, end: 4, textSha256: "c".repeat(64) }] };
const cutoffs = { nativeReplay: { maxSequence: 30, checkpointSha256: "d".repeat(64), count: 30 } };

it("never admits a partially checked note and stops an in-progress scan on revocation", async () => {
  const hash = (value: string) => createHash("sha256").update(value).digest("hex");
  const store = await fixture(), begun = await store.begin("brain", "embedded-text-budget");
  const forgotten = "a".repeat(128);
  const committed = await store.commitSelection(begun, [{ ...selected,
    spans: [{ start: 0, end: forgotten.length, textSha256: hash(forgotten) }] }],
    cutoffs, { chatConsent: "accepted", unknownReplayState: "unresolved" });
  await store.markHostClean(committed); await store.markNativeClean(committed);
  const allows = await store.automaticTextSourceMatcher("brain");
  const large = "b".repeat(600_000);
  expect(await allows(hash(large), large)).toBe(false);
  const safe = "b".repeat(8192);
  expect(await allows(hash(safe), safe)).toBe(true);
  const controller = new AbortController();
  const checking = allows(hash(safe), safe, controller.signal);
  controller.abort(new Error("vault permission retired"));
  await expect(checking).rejects.toThrow(/abort|retired/i);
});

it("does not return a model-facing page when its forgetting policy changes during the text check", async () => {
  let store!: UnlearningSourceFenceStore, changePolicy = false;
  store = await fixture(async (_brainId, _bytes, purpose) => {
    if (changePolicy && purpose === "Forgetting automatic text exclusion index") {
      changePolicy = false;
      await store.begin("brain", "next-forgetting-request");
    }
  });
  const begun = await store.begin("brain", "original-forgetting-request");
  const committing = await store.commitSelection(begun, [selected], {}, { chatConsent: "accepted", unknownReplayState: "none" });
  await store.markHostClean(committing); await store.markNativeClean(committing);
  changePolicy = true;
  await expect(store.filterModelSources("brain", ["recent message"], text => ({
    store: "host-message", logicalId: "unrelated-record", payloadSha256: "e".repeat(64), projection: text
  }))).rejects.toThrow(/forgetting/i);
  expect((await store.read("brain"))?.state).toBe("selecting");
});

it("keeps an over-budget structured record out of model history without returning a partial record", async () => {
  const store = await fixture(), begun = await store.begin("brain", "structured-budget");
  const committed = await store.commitSelection(begun, [selected], {}, { chatConsent: "accepted", unknownReplayState: "none" });
  await store.markHostClean(committed); await store.markNativeClean(committed);
  const tooWide = { id: "too-wide", projection: { rows: Array(40_000).fill(1) } };
  const ordinary = { id: "ordinary", projection: { rows: [1] } };
  const eligible = await store.filterModelSources("brain", [tooWide, ordinary], row => ({
    store: "host-action", logicalId: row.id, payloadSha256: "e".repeat(64), projection: row.projection
  }));
  expect(eligible.map(row => row.id)).toEqual(["ordinary"]);
});

it("keeps old replay blocked while source cleanup is incomplete, without deleting learned weights", async () => {
  const store = await fixture(); expect(await store.automaticReplayAllowed("brain")).toBe(true);
  const begun = await store.begin("brain", "operation", cutoffs);
  expect(begun.unknownReplayState).toBe("unresolved");
  expect(await store.automaticReplayAllowed("brain", 31)).toBe(false);
  const committed = await store.commitSelection(begun, [selected], cutoffs, { chatConsent: "accepted", unknownReplayState: "unresolved" });
  const host = await store.markHostClean(committed);
  expect(host.revision).toBe(committed.revision); expect(host.statusRevision).toBeGreaterThan(committed.statusRevision);
  expect(await store.automaticReplayAllowed("brain", 31)).toBe(false);
  const complete = await store.markNativeClean(committed);
  expect(complete.state).toBe("complete");
  expect(complete.revision).toBe(committed.revision); expect(complete.selectionSha256).toBe(committed.selectionSha256);
  expect(await store.automaticReplayAllowed("brain", 30)).toBe(false);
  expect(await store.automaticReplayAllowed("brain", 31)).toBe(true);
  expect(await store.automaticReplayAllowed("brain")).toBe(false);
});

it("allows only the exact cleaned replacement, never late old logical versions", async () => {
  const store = await fixture(); const begun = await store.begin("brain", "operation");
  const committed = await store.commitSelection(begun, [selected], cutoffs, { chatConsent: "accepted", unknownReplayState: "unresolved" });
  await store.markHostClean(committed); await store.markNativeClean(committed);
  expect(await store.allowsSource("brain", "host-message", selected.logicalId, selected.sha256)).toBe(false);
  expect(await store.allowsSource("brain", "host-message", selected.logicalId, "f".repeat(64))).toBe(false);
  expect(await store.allowsSource("brain", "host-message", selected.logicalId, selected.replacementSha256!)).toBe(true);
  const next = await store.begin("brain", "later-operation");
  const newest = { ...selected, sha256: selected.replacementSha256!, replacementSha256: "e".repeat(64) };
  const latest = await store.commitSelection(next, [newest], cutoffs, { chatConsent: "accepted", unknownReplayState: "unresolved" });
  await store.markHostClean(latest); await store.markNativeClean(latest);
  expect(await store.allowsSource("brain", "host-message", selected.logicalId, "b".repeat(64))).toBe(false);
  expect(await store.allowsSource("brain", "host-message", selected.logicalId, "e".repeat(64))).toBe(true);
  expect((await store.read("brain"))?.selected).toHaveLength(2);
});

it("preserves inherited replay exclusions across repeated requests and rejects older or replaced prefixes", async () => {
  const store = await fixture();
  const left = { sourceId: "inherited-left", maxSequence: 40, count: 40, checkpointSha256: "a".repeat(64) };
  const right = { sourceId: "inherited-right", maxSequence: 80, count: 80, checkpointSha256: "b".repeat(64) };
  const original = { ...cutoffs, nativeReplaySources: [left, right] };
  const first = await store.begin("brain", "first", original);
  const selected = await store.commitSelection(first, [], original, { chatConsent: "declined", unknownReplayState: "unresolved" });
  await store.markHostClean(selected); await store.markNativeClean(selected);
  const options = { chatConsent: "declined", unknownReplayState: "unresolved" } as const;
  await expect(store.begin("brain", "too-old", { ...cutoffs, nativeReplaySources: [{ ...left, maxSequence: 10, count: 10 }] }))
    .rejects.toThrow(/replay boundary/i);
  const next = await store.begin("brain", "second", {});
  expect(next.cutoffs.nativeReplay).toEqual(cutoffs.nativeReplay);
  expect(next.cutoffs.nativeReplaySources).toEqual([left, right]);
  await expect(store.commitSelection(next, [], { nativeReplaySources: [{ ...left, checkpointSha256: "f".repeat(64) }] }, options))
    .rejects.toThrow(/replay boundary/i);
  await expect(store.commitSelection(next, [], { nativeReplaySources: [{ ...left, maxSequence: 41, count: 39 }] }, options))
    .rejects.toThrow(/replay boundary/i);
  const later = { ...left, maxSequence: 42, count: 42, checkpointSha256: "c".repeat(64) };
  const commit = await store.commitSelection(next, [], { nativeReplaySources: [later] }, options);
  await store.markHostClean(commit); await store.markNativeClean(commit);
  expect(await store.automaticReplayAllowed("brain", 42, left.sourceId)).toBe(false);
  expect(await store.automaticReplayAllowed("brain", 43, left.sourceId)).toBe(true);
  expect(await store.automaticReplayAllowed("brain", 80, right.sourceId)).toBe(false);
});

it("rejects stale recovery markers even after process restart", async () => {
  const store = await fixture(); const begun = await store.begin("brain", "operation");
  const committed = await store.commitSelection(begun, [selected], cutoffs, { chatConsent: "accepted", unknownReplayState: "unresolved" });
  await expect(store.assertSnapshotAllowed("brain", { revision: committed.revision, selectionSha256: committed.selectionSha256 })).rejects.toThrow();
  await store.markHostClean(committed); const complete = await store.markNativeClean(committed);
  const restarted = new UnlearningSourceFenceStore(store.root);
  await expect(restarted.assertSnapshotAllowed("brain", undefined)).rejects.toThrow("predates");
  await expect(restarted.assertSnapshotAllowed("brain", { revision: begun.revision, selectionSha256: begun.selectionSha256 })).rejects.toThrow();
  await restarted.assertSnapshotAllowed("brain", { revision: complete.revision, selectionSha256: complete.selectionSha256 });
});

it("does not silently replace a pending operation and permits only before-write replanning", async () => {
  const store = await fixture(); const begun = await store.begin("brain", "operation");
  await expect(store.begin("brain", "other")).rejects.toThrow("interrupted");
  expect(await store.begin("brain", "operation")).toEqual(begun);
  const committed = await store.commitSelection(begun, [selected], cutoffs, { chatConsent: "accepted", unknownReplayState: "unresolved" });
  await expect(store.commitSelection(committed, [], cutoffs, { chatConsent: "accepted", unknownReplayState: "unresolved" })).rejects.toThrow();
  const replanned = await store.commitSelection(committed, [], cutoffs, { chatConsent: "accepted", unknownReplayState: "unresolved", replanBeforeWrite: true });
  await expect(store.markHostClean(committed)).rejects.toThrow("changed");
  const host = await store.markHostClean(replanned);
  await expect(store.commitSelection(host, [], cutoffs, { chatConsent: "accepted", unknownReplayState: "unresolved", replanBeforeWrite: true })).rejects.toThrow();
});

it("stores only checked IDs/hashes/offsets and detects a forged or corrupt policy", async () => {
  const store = await fixture(); const begun = await store.begin("brain", "operation");
  expect(await store.fileSha256(begun)).toMatch(/^[a-f0-9]{64}$/);
  const raw = JSON.parse(await readFile(store.path("brain"), "utf8"));
  expect(raw.selectionSha256).toBe(unlearningSelectionSha256(raw));
  await writeFile(store.path("brain"), JSON.stringify({ ...raw, target: "private facts" }));
  await expect(store.read("brain")).rejects.toThrow("Invalid saved");
  await writeFile(store.path("brain"), JSON.stringify({ ...raw, revision: 50 }));
  await expect(store.read("brain")).rejects.toThrow("integrity");
  await expect(store.begin("../escape", "operation")).rejects.toThrow();
});

it("refuses symlink replacement of the private policy file", async () => {
  const store = await fixture(); await store.begin("brain", "operation");
  const other = join(store.root, "another.json"); await writeFile(other, "{}");
  await rm(store.path("brain")); await symlink(other, store.path("brain"));
  await expect(store.read("brain")).rejects.toThrow("regular file");
});

it("cancels a pre-write first selection without leaving the unchanged brain locked", async () => {
  const store = await fixture(), begun = await store.begin("brain", "cancelled-operation", cutoffs);
  await store.cancelSelection(begun);
  expect(await store.read("brain")).toBeUndefined(); expect(await store.automaticReplayAllowed("brain")).toBe(true);
});

it("preserves an exact older completed fence on pre-write Stop and never undoes committed deletion", async () => {
  const store = await fixture(), begun = await store.begin("brain", "first");
  const committed = await store.commitSelection(begun, [selected], cutoffs, { chatConsent: "accepted", unknownReplayState: "unresolved" });
  await store.markHostClean(committed); const prior = await store.markNativeClean(committed);
  const next = await store.begin("brain", "cancelled-later", cutoffs);
  await store.cancelSelection(next, prior);
  expect(await store.read("brain")).toEqual(prior);
  expect(await store.allowsSource("brain", "host-message", selected.logicalId, selected.sha256)).toBe(false);
  const again = await store.begin("brain", "committed-later", cutoffs);
  const writesMayBegin = await store.commitSelection(again, [], cutoffs, { chatConsent: "declined", unknownReplayState: "unresolved" });
  await expect(store.cancelSelection(writesMayBegin, prior)).rejects.toThrow("committed");
});

it("does not turn an earlier No into deletion or reuse when another topic is cleaned later", async () => {
  const store = await fixture(), begun = await store.begin("brain", "first-no");
  const first = await store.commitSelection(begun, [{ ...selected, turnId: "old-turn" }], cutoffs,
    { chatConsent: "declined", unknownReplayState: "unresolved" });
  expect(first.selected[0]).toMatchObject({ eligibilityOnly: true, suppress: true });
  expect(first.selected[0]).not.toHaveProperty("spans"); expect(first.selected[0]).not.toHaveProperty("replacementSha256");
  await store.markHostClean(first); await store.markNativeClean(first);
  expect((await store.sourceMatcher("brain", "storage"))("host-message", selected.logicalId, selected.sha256, "old-turn")).toBe(true);
  expect(await store.allowsSource("brain", "host-message", selected.logicalId, selected.sha256, "old-turn")).toBe(false);
  const again = await store.begin("brain", "later-yes");
  const last = await store.commitSelection(again, [{ ...selected, turnId: "old-turn" }], cutoffs,
    { chatConsent: "accepted", unknownReplayState: "unresolved" });
  await store.markHostClean(last); await store.markNativeClean(last);
  expect((await store.sourceMatcher("brain", "storage"))("host-message", selected.logicalId, selected.replacementSha256!, "old-turn")).toBe(true);
  expect(await store.allowsSource("brain", "host-message", selected.logicalId, selected.replacementSha256!, "old-turn")).toBe(false);
});
