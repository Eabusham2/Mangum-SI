/** Owned-file archive components only: no brain, engine, provider or training. */
import { mkdtemp, mkdir, writeFile, rm, symlink } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { createHash } from "node:crypto";
import { afterEach, expect, it, vi } from "vitest";
import { savedNapEvaluationFiles, safeNapEvaluationPath } from "../src/main/napEvaluationArchive";
import { portableGeometryReference } from "../src/main/brainRepository";

const roots: string[] = [], sha = (value: string) => createHash("sha256").update(value).digest("hex");
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function fixture() {
  const root = await mkdtemp(join(tmpdir(), "omni-nap-files-")); roots.push(root);
  await mkdir(join(root, "evaluation", "nap-data"), { recursive: true });
  const dataPath = `evaluation/nap-data/${"a".repeat(32)}.jsonl`, indexPath = dataPath.slice(0, -6) + ".hashes";
  const data = JSON.stringify({ text: "selected practice check" }) + "\n", index = sha("selected practice check") + "\n";
  await writeFile(join(root, dataPath), data); await writeFile(join(root, indexPath), index);
  const manifest = { format: "omni-registered-nap-development", formatVersion: 1, holdoutBenchmarkSha256: "b".repeat(64),
    files: [{ path: dataPath, sha256: sha(data), records: 1, recordIndexPath: indexPath, recordIndexSha256: sha(index), sourceName: "dev.jsonl" }] };
  const manifestPath = "evaluation/nap-development.json";
  const state = { geometry_holdout_registration: { source: "separately verified by existing archive collector" },
    nap_development_registration: { format: "omni-nap-development-registration", formatVersion: 1, manifestPath, manifestSha256: sha(JSON.stringify(manifest)) } };
  const seal = async () => { const bytes = JSON.stringify(manifest); state.nap_development_registration.manifestSha256 = sha(bytes);
    await writeFile(join(root, manifestPath), bytes); };
  await seal(); return { root, manifest, state, seal, dataPath, indexPath };
}

it("has no filesystem activity or registration for a never-Nap state", async () => {
  expect(await savedNapEvaluationFiles({}, "/does-not-exist/never-nap")).toEqual(new Map());
});
it("carries exact data, hash index and sealed manifest without changing learning authority", async () => {
  const f = await fixture(), before = JSON.stringify(f.state);
  const files = await savedNapEvaluationFiles(f.state, f.root);
  expect([...files.keys()]).toEqual(["evaluation/nap-development.json", f.dataPath, f.indexPath]);
  expect(JSON.stringify(f.state)).toBe(before);
  for (const path of files.keys()) { expect(safeNapEvaluationPath(path)).toBe(true); expect(portableGeometryReference(path)).toBe(path); }
});
it("rejects changed data and declared-count/index mismatches", async () => {
  const f = await fixture();
  await writeFile(join(f.root, f.dataPath), "changed");
  await expect(savedNapEvaluationFiles(f.state, f.root)).rejects.toThrow(/hash|identity/);
  const g = await fixture(); g.manifest.files[0]!.records = 2; await g.seal();
  await expect(savedNapEvaluationFiles(g.state, g.root)).rejects.toThrow(/extent/);
});
it("rejects escaping names, duplicate sources and mismatched index names even when resealed", async () => {
  for (const change of [(f: Awaited<ReturnType<typeof fixture>>) => { f.manifest.files[0]!.path = "../external.jsonl"; },
    (f: Awaited<ReturnType<typeof fixture>>) => { f.manifest.files.push({ ...f.manifest.files[0]! }); },
    (f: Awaited<ReturnType<typeof fixture>>) => { f.manifest.files[0]!.recordIndexPath = "evaluation/nap-data/other.hashes"; }]) {
    const f = await fixture(); change(f); await f.seal();
    await expect(savedNapEvaluationFiles(f.state, f.root)).rejects.toThrow(/declaration/);
  }
  for (const path of ["evaluation/nap-data/../../secret", "evaluation/nap-data/not-a-uuid.jsonl", "evaluation/nap-development.json/extra"])
    expect(safeNapEvaluationPath(path)).toBe(false);
});
it("refuses symlinked data rather than following a foreign source", async () => {
  const f = await fixture(), target = join(f.root, f.dataPath);
  await rm(target); await symlink(join(f.root, f.indexPath), target);
  await expect(savedNapEvaluationFiles(f.state, f.root)).rejects.toThrow(/extent/);
});
it("acknowledges cancellation during a bounded scan without modifying registered files", async () => {
  const f = await fixture(), text = "x".repeat(2 * 1024 * 1024), data = JSON.stringify({ text }) + "\n";
  const index = sha(text) + "\n";
  await writeFile(join(f.root, f.dataPath), data); await writeFile(join(f.root, f.indexPath), index);
  f.manifest.files[0]!.sha256 = sha(data); f.manifest.files[0]!.recordIndexSha256 = sha(index); await f.seal();
  const controller = new AbortController(), original = controller.signal.throwIfAborted.bind(controller.signal);
  let checks = 0;
  const observe = vi.spyOn(controller.signal, "throwIfAborted").mockImplementation(() => {
    if (++checks === 20) controller.abort(new Error("Stopped archive scan"));
    original();
  });
  try { await expect(savedNapEvaluationFiles(f.state, f.root, controller.signal)).rejects.toThrow("Stopped archive scan"); }
  finally { observe.mockRestore(); }
  expect(checks).toBe(20);
  expect((await savedNapEvaluationFiles(f.state, f.root)).size).toBe(3);
});
