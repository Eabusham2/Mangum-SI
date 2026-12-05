/** Real private metadata/source files + synthetic job receipts only.
 * No BrainRepository, RuntimeJobManager, model or neural worker is constructed.
 */
import { createHash } from "node:crypto";
import { mkdtemp, readFile, readdir, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { BrainPersonalizationService, type BrainPersonalizationServiceOptions } from "../src/main/brainPersonalizationService";
import { UserProfileService, type UserProfileResourceAdmission } from "../src/main/userProfileService";
import { PersonalizedBuildMaterialService, type PersonalizedProfileAttachmentFile } from "../src/main/personalizedBuildMaterial";
import { BuildResourceSelectionStore } from "../src/main/buildResourceSelections";
import type { RuntimeJob } from "../src/shared/types";

const roots: string[] = [], cleanup: Array<() => Promise<void>> = [];
afterEach(async () => {
  for (const finish of cleanup.splice(0)) await finish();
  for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true });
});
async function fixture(personalized = false, notes = "Explicit current facts A 🌌", brainId = "brain-a", resources: UserProfileResourceAdmission = {},
  attachmentFiles?: (root: string) => Promise<PersonalizedProfileAttachmentFile[]>) {
  const root = await mkdtemp(join(tmpdir(), "omni-personalization-refresh-")); roots.push(root);
  const profile = new UserProfileService(join(root, "profile"));
  await profile.save({ expectedRevision: 0, fields: notes ? { notes } : {} });
  const selections = new BuildResourceSelectionStore(join(root, "selections.json"));
  const attachments = await attachmentFiles?.(root);
  const materials = new PersonalizedBuildMaterialService({ profile: attachments ? {
    get: () => profile.get(), cacheIdentity: () => profile.cacheIdentity(), attachmentFiles: async () => structuredClone(attachments)
  } : profile, selections, directory: join(root, "facts") });
  const estimate = vi.spyOn(materials, "estimate"), instances: BrainPersonalizationService[] = [];
  const flags = new Map([[brainId, personalized]]);
  const repository = { get: vi.fn(async (id: string) => ({ id, config: { personalized: flags.get(id) ?? false } })),
    markPersonalized: vi.fn(async (id: string) => { flags.set(id, true); return { id, config: { personalized: true } }; }) };
  const preflightStart = vi.fn(async () => undefined);
  const jobsById = new Map<string, RuntimeJob>();
  const pending = new Map<string, { promise: Promise<RuntimeJob>; resolve(job: RuntimeJob): void;
    manifest?: (id: string) => Promise<void>; completed?: () => Promise<void> }>();
  function makeJob(id: string, manifest?: (id: string) => Promise<void>, completed?: () => Promise<void>) {
    const job: RuntimeJob = { id: `job-${jobsById.size + 1}`, brainId: id, kind: "ingestion", state: "running", progress: 0,
      label: "Synthetic facts lesson", createdAt: new Date().toISOString(), updatedAt: new Date().toISOString() };
    let resolve!: (job: RuntimeJob) => void;
    const promise = new Promise<RuntimeJob>(done => { resolve = done; });
    jobsById.set(job.id, job); pending.set(job.id, { promise, resolve, manifest, completed }); return { ...job };
  }
  const jobs = {
    startBuildResource: vi.fn((request: { brainId: string }, _paths: string[], manifest: (id: string) => Promise<void>, completed: () => Promise<void>) => makeJob(request.brainId, manifest, completed)),
    startIngestion: vi.fn((request: { brainId: string }) => makeJob(request.brainId)),
    list: vi.fn((id: string) => [...jobsById.values()].filter(job => job.brainId === id)),
    wait: vi.fn((id: string) => pending.get(id)!.promise)
  };
  const options = { repository, materials, jobs, service: { preflightStart }, statePath: join(root, "state.json"), resources } as unknown as BrainPersonalizationServiceOptions;
  function reopen() { const service = new BrainPersonalizationService(options); instances.push(service); return service; }
  const service = reopen();
  async function finish(jobId: string, state: "complete" | "failed" | "cancelled") {
    const job = jobsById.get(jobId)!, callbacks = pending.get(jobId)!;
    await callbacks.manifest?.(`manifest-${jobId}`);
    if (state === "complete") await callbacks.completed?.();
    job.state = state; job.progress = state === "complete" ? 1 : 0; callbacks.resolve({ ...job });
  }
  async function drained() {
    await vi.waitFor(() => { for (const instance of instances) expect((instance as unknown as { running: Map<string, unknown> }).running.size).toBe(0); });
  }
  cleanup.push(async () => {
    for (const job of jobsById.values()) if (!["complete", "failed", "cancelled"].includes(job.state)) {
      job.state = "cancelled"; pending.get(job.id)!.resolve({ ...job });
    }
    await drained();
  });
  return { root, profile, selections, materials, estimate, repository, preflightStart, jobs, options, service, reopen, finish, drained, brainId, flags };
}

describe("explicit private user-facts refresh and persistent one-time prompts", () => {
  it("inventories claimed and retryable Build facts only for their saved owner while fresh Builds remain selected-only", async () => {
    const f = await fixture(true), material = (await f.materials.stage(true))!;
    const resources = [{ kind: "selection" as const, selectionId: material.selectionId }];
    await expect(f.materials.selectedSourceBytes(resources)).resolves.toBe(material.bytes);
    await f.materials.claim(material.selectionId, f.brainId);
    await expect(f.materials.selectedSourceBytes(resources, f.brainId)).resolves.toBe(material.bytes);
    await expect(f.materials.selectedSourceBytes(resources)).rejects.toThrow(/snapshot changed/i);
    await expect(f.materials.selectedSourceBytes(resources, "different-brain")).rejects.toThrow(/snapshot changed/i);
    await f.materials.prepareRetry(material.selectionId, f.brainId);
    await expect(f.materials.selectedSourceBytes(resources, f.brainId)).resolves.toBe(material.bytes);
    await expect(f.materials.selectedSourceBytes(resources)).rejects.toThrow(/snapshot changed/i);
    await expect(f.materials.selectedSourceBytes(resources, "different-brain")).rejects.toThrow(/snapshot changed/i);
    expect((await f.selections.get(material.selectionId))?.state).toBe("retryable");
    expect(f.jobs.startBuildResource).not.toHaveBeenCalled();
  });

  it("learns attachment-only profiles through ordinary jobs and offers each saved media change once", async () => {
    const bytes = Buffer.from([137, 80, 78, 71, 13, 10, 26, 10]);
    const files: PersonalizedProfileAttachmentFile[] = [];
    const f = await fixture(true, "", "brain-media", {}, async root => {
      const path = join(root, "private-profile-photo"); await writeFile(path, bytes);
      files.push({ attachmentId: "profile-photo", relativePath: "photos/me.png", name: "me.png", path, bytes: bytes.length,
        sha256: createHash("sha256").update(bytes).digest("hex") });
      return files;
    });
    expect(await f.service.check(f.brainId)).toMatchObject({ personalized: true, hasFacts: true, shouldPrompt: true });
    expect((await f.service.check(f.brainId)).shouldPrompt).toBe(false);
    const initial = await f.service.start(f.brainId);
    expect(initial.state).toBe("started"); expect(f.jobs.startBuildResource).toHaveBeenCalledTimes(1);
    const paths = f.jobs.startBuildResource.mock.calls[0]![1];
    expect(paths).toHaveLength(1); expect(paths[0]).toMatch(/me\.png$/); expect(paths[0]).not.toBe(files[0]!.path);
    expect(await readFile(paths[0]!)).toEqual(bytes);
    await f.finish(initial.jobId!, "complete"); await f.drained();
    expect((await f.service.check(f.brainId)).shouldPrompt).toBe(false);
    expect(await readFile(files[0]!.path)).toEqual(bytes);
    const extra = Buffer.from("%PDF-user-information"), path = join(f.root, "private-profile-document"); await writeFile(path, extra);
    files.push({ attachmentId: "profile-document", relativePath: "about.pdf", name: "about.pdf", path, bytes: extra.length,
      sha256: createHash("sha256").update(extra).digest("hex") });
    await f.profile.save({ expectedRevision: 1, fields: {} });
    expect(await f.reopen().check(f.brainId)).toMatchObject({ hasFacts: true, shouldPrompt: true, revision: 2 });
    expect((await f.service.check(f.brainId)).shouldPrompt).toBe(false);
    const refreshed = await f.service.start(f.brainId);
    expect(f.jobs.startBuildResource.mock.calls[1]![1]).toHaveLength(2);
    await f.finish(refreshed.jobId!, "complete"); await f.drained();
    expect(await readFile(path)).toEqual(extra);
    expect(JSON.stringify(await f.service.check(f.brainId))).not.toMatch(/sha256|selectionId|profile-document|private-profile/);
  });
  it("never reads facts while checking a non-personalized brain, but explicit manual learning is allowed", async () => {
    const f = await fixture(false);
    expect(await f.service.check(f.brainId)).toEqual({ personalized: false, revision: 0, hasFacts: false, shouldPrompt: false });
    expect(f.estimate).not.toHaveBeenCalled(); expect(f.jobs.startBuildResource).not.toHaveBeenCalled();
    const result = await f.service.start(f.brainId);
    expect(result).toMatchObject({ state: "started", revision: 1 }); expect(f.repository.markPersonalized).not.toHaveBeenCalled();
    expect(f.jobs.startBuildResource.mock.calls[0]?.[0]).toMatchObject({ policy: "pretrain", epochs: 1 });
    await f.finish(result.jobId!, "complete"); await f.drained();
    expect(f.repository.markPersonalized).toHaveBeenCalledExactlyOnceWith(f.brainId);
    expect(await f.service.check(f.brainId)).toMatchObject({ personalized: true, hasFacts: true, shouldPrompt: false });
    expect(JSON.stringify(await f.service.check(f.brainId))).not.toMatch(/sha256|selectionId|Explicit current/);
  });
  it("uses native Encode for Connected Mini both before and after the private manifest is saved", async () => {
    const f = await fixture(false);
    f.repository.get.mockImplementation(async id => ({ id, config: {
      personalized: f.flags.get(id) ?? false, nativeArchitecture: { formatVersion: 9 }
    } }));
    const first = await f.service.start(f.brainId);
    expect(f.jobs.startBuildResource.mock.calls[0]?.[0]).toMatchObject({ policy: "encode", epochs: 1 });
    await f.finish(first.jobId!, "failed"); await f.drained();
    expect(f.repository.markPersonalized).not.toHaveBeenCalled();
    const resumed = await f.service.start(f.brainId);
    expect(f.jobs.startIngestion.mock.calls[0]?.[0]).toMatchObject({ policy: "encode", resume: true, manifestId: `manifest-${first.jobId}` });
    await f.finish(resumed.jobId!, "complete"); await f.drained();
    expect(f.repository.markPersonalized).toHaveBeenCalledExactlyOnceWith(f.brainId);
  });
  it("atomically prompts once per observed content change and keeps that decision across reopen", async () => {
    const f = await fixture(true);
    const results = await Promise.all([f.service.check(f.brainId), f.service.check(f.brainId)]);
    expect(results.filter(value => value.shouldPrompt)).toHaveLength(1);
    expect((await f.reopen().check(f.brainId)).shouldPrompt).toBe(false);
    await f.profile.save({ expectedRevision: 1, fields: { notes: "Different saved facts B" } });
    expect((await f.reopen().check(f.brainId)).shouldPrompt).toBe(true);
    expect((await f.service.check(f.brainId)).shouldPrompt).toBe(false);
    const contents = await readFile(f.options.statePath, "utf8");
    expect(contents).not.toMatch(/Explicit current|Different saved|facts\//);
  });
  it("records only a completed initial frozen selection, never newly changed live facts", async () => {
    const f = await fixture(true), material = await f.materials.stage(true);
    await f.materials.claim(material!.selectionId, f.brainId);
    await expect(f.service.recordInitial(f.brainId, material!)).rejects.toThrow(/invalid|changed/);
    await f.materials.commitManifest(material!.selectionId, "initial-manifest"); await f.materials.completeSelection(material!.selectionId);
    await f.profile.save({ expectedRevision: 1, fields: { notes: "New facts changed during initial learning" } });
    await f.service.recordInitial(f.brainId, material!);
    expect((await f.service.check(f.brainId)).shouldPrompt).toBe(true);
    expect((await f.reopen().check(f.brainId)).shouldPrompt).toBe(false);
    expect(f.repository.markPersonalized).not.toHaveBeenCalled();
  });
  it("deduplicates concurrent active requests but accepts a fresh explicit lesson for an unchanged learned hash", async () => {
    const f = await fixture(false), first = f.service.start(f.brainId), second = f.service.start(f.brainId);
    expect(first).toBe(second); const started = await first;
    expect(await f.service.start(f.brainId)).toEqual(started); expect(f.jobs.startBuildResource).toHaveBeenCalledOnce();
    await f.finish(started.jobId!, "complete"); await f.drained();
    const next = await f.service.start(f.brainId);
    expect(next.state).toBe("started"); expect(next.jobId).not.toBe(started.jobId); expect(f.jobs.startBuildResource).toHaveBeenCalledTimes(2);
    await f.finish(next.jobId!, "complete"); await f.drained();
  });
  it("does not mark failed/cancelled lessons learned and supersedes an idle failed source with current saved facts", async () => {
    const f = await fixture(false), first = await f.service.start(f.brainId);
    const oldPath = f.jobs.startBuildResource.mock.calls[0]![1][0]!;
    await f.finish(first.jobId!, "failed"); await f.drained();
    expect(f.repository.markPersonalized).not.toHaveBeenCalled(); expect(await readFile(oldPath, "utf8")).toContain("facts A");
    await f.profile.save({ expectedRevision: 1, fields: { notes: "Current replacement facts B" } });
    const next = await f.service.start(f.brainId);
    expect(next.revision).toBe(2); expect(f.jobs.startBuildResource).toHaveBeenCalledTimes(2); expect(f.jobs.startIngestion).not.toHaveBeenCalled();
    const nextPath = f.jobs.startBuildResource.mock.calls[1]![1][0]!;
    expect(await readFile(nextPath, "utf8")).toContain("Current replacement facts B");
    await expect(readFile(oldPath, "utf8")).rejects.toMatchObject({ code: "ENOENT" });
    await f.finish(next.jobId!, "cancelled"); await f.drained(); expect(f.repository.markPersonalized).not.toHaveBeenCalled();
  });
  it("gates fast completed-job cleanup until source attachment and job-state persistence finish", async () => {
    const f = await fixture(false), original = f.materials.attachJob.bind(f.materials);
    let enter!: () => void, release!: () => void;
    const entered = new Promise<void>(resolve => { enter = resolve; }), gate = new Promise<void>(resolve => { release = resolve; });
    vi.spyOn(f.materials, "attachJob").mockImplementation(async (id, jobId) => { enter(); await gate; await original(id, jobId); });
    const start = f.service.start(f.brainId); await entered;
    await f.finish("job-1", "complete");
    await Promise.resolve(); await Promise.resolve(); expect(f.repository.markPersonalized).not.toHaveBeenCalled();
    release(); await expect(start).resolves.toMatchObject({ state: "started", jobId: "job-1" }); await f.drained();
    expect(f.repository.markPersonalized).toHaveBeenCalledOnce();
  });
  it("leaves a failed older source recoverable if pointer retirement cannot be committed", async () => {
    let deny = false;
    const f = await fixture(false, undefined, undefined, { checkWrite: async () => { if (deny) throw new Error("Storage resources are unavailable"); } });
    const first = await f.service.start(f.brainId), oldPath = f.jobs.startBuildResource.mock.calls[0]![1][0]!;
    await f.finish(first.jobId!, "failed"); await f.drained();
    await f.profile.save({ expectedRevision: 1, fields: { notes: "New current facts" } });
    deny = true; await expect(f.service.start(f.brainId)).rejects.toThrow(/Storage resources/);
    expect(await readFile(oldPath, "utf8")).toContain("facts A");
    deny = false; const retry = await f.service.start(f.brainId); expect(retry.revision).toBe(2);
    await f.finish(retry.jobId!, "complete"); await f.drained();
  });
  it("treats empty current facts as empty rather than unlearning or prompting, including inherited Object key IDs", async () => {
    const f = await fixture(false, "", "constructor");
    expect(await f.service.start(f.brainId)).toEqual({ state: "empty", revision: 1 });
    expect(f.repository.markPersonalized).not.toHaveBeenCalled(); expect(f.jobs.startBuildResource).not.toHaveBeenCalled(); expect(f.preflightStart).not.toHaveBeenCalled();
    f.flags.set(f.brainId, true);
    expect(await f.service.check(f.brainId)).toMatchObject({ hasFacts: false, shouldPrompt: false });
    await f.profile.save({ expectedRevision: 1, fields: { notes: "Now facts exist" } });
    expect((await f.service.check(f.brainId)).shouldPrompt).toBe(true);
    expect((await f.reopen().check(f.brainId)).shouldPrompt).toBe(false);
    expect((await readdir(f.root)).includes("state.json")).toBe(true);
  });
});
