import { createHash } from "node:crypto";
import { cp, link, lstat, mkdir, mkdtemp, open, readFile, readdir, realpath, rename, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { CALENDAR_RECEIPT_MAX_BYTES, mergeCalendarWorkspace, rekeyCalendarWorkspace, safeCalendarWorkspacePath, validateCalendarWorkspace, withCalendarWorkspaceBoundary } from "../src/main/calendarPortability";
import { adoptLearningWorkspace, snapshotLearningWorkspace } from "../src/main/learningWorkspacePortability";

const roots: string[] = [], sha = (value: string | Uint8Array): string => createHash("sha256").update(value).digest("hex");
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
async function temporary(): Promise<string> { const root = await realpath(await mkdtemp(join(tmpdir(), "omni-calendar-portability-"))); roots.push(root); return root; }
function receipt(brainId = "source", requestId = "selected-request", title = "Exact private event details🙂", observedAt = "2026-10-25T12:30:00.000Z") {
  return { format: "omni-calendar", version: 1, brainId, authority: "historical-not-live", action: "create", connectionId: "device-only-reference", provider: "google", observedAt, untrustedTaskData: true,
    data: { operationId: sha(`omni-calendar\0${brainId}\0${requestId}`), requestId, state: "complete", dispatched: true, automaticRetry: false,
      result: { event: { id: "provider-event-id", summary: title, description: "Human text about a password is ordinary retained data, not credentials." }, etag: '"event-revision"' } } };
}
async function fixture(root: string, row = receipt(), spacing = false): Promise<{ path: string; raw: Buffer; row: ReturnType<typeof receipt> }> {
  await mkdir(join(root, "calendar-operations"), { recursive: true, mode: 0o700 });
  const path = join(root, "calendar-operations", `${row.data.operationId}.json`), raw = Buffer.from(JSON.stringify(row, null, spacing ? 2 : undefined) + (spacing ? "\n" : ""));
  await writeFile(path, raw, { mode: 0o600 }); return { path, raw, row };
}

describe("calendar history portability without account or provider activity", () => {
  it("preserves real calendar receipts through the existing workspace snapshot/adopt path, including system temp-directory aliases", async () => {
    const source = await mkdtemp(join(tmpdir(), "omni-calendar-archive-alias-")); roots.push(source);
    const packageRoot = await temporary(), target = await temporary(), original = await fixture(source, receipt(), true);
    const archived = await snapshotLearningWorkspace(source, packageRoot, "source"); expect(archived).toBeDefined();
    expect(archived!.files.has(`blobs/${sha(original.raw)}.data`)).toBe(true);
    await adoptLearningWorkspace(archived!, target, "target"); await validateCalendarWorkspace(target, "target");
    const copied = JSON.parse(await readFile(join(target, "calendar-operations", `${original.row.data.operationId}.json`), "utf8"));
    expect(copied).toMatchObject({ brainId: "target", inherited: true, resumable: false, data: original.row.data });
    expect(await readFile(join(target, "calendar-operations", "archives", `${sha(original.raw)}.json`))).toEqual(original.raw);
    expect(await readFile(original.path)).toEqual(original.raw);
  });
  it("serializes each root, allows independent roots, and promptly cancels queued work without releasing someone else's lock", async () => {
    const root = await temporary(), other = await temporary(), events: string[] = [];
    let release!: () => void, started!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; }), entered = new Promise<void>(resolve => { started = resolve; });
    const first = withCalendarWorkspaceBoundary(root, async () => { events.push("first"); started(); await gate; }); await entered;
    const controller = new AbortController(), skipped = vi.fn(async () => { events.push("cancelled"); });
    const cancelled = withCalendarWorkspaceBoundary(root, skipped, controller.signal), rejection = expect(cancelled).rejects.toThrow("Cancel queued snapshot");
    controller.abort(new Error("Cancel queued snapshot")); await rejection;
    const second = withCalendarWorkspaceBoundary(root, async () => { events.push("second"); });
    await withCalendarWorkspaceBoundary(other, async () => { events.push("independent"); });
    expect(events).toEqual(["first", "independent"]); release(); await Promise.all([first, second]);
    expect(events).toEqual(["first", "independent", "second"]); expect(skipped).not.toHaveBeenCalled();
    await expect(withCalendarWorkspaceBoundary(root, async () => { throw new Error("Failed snapshot"); })).rejects.toThrow("Failed snapshot");
    await expect(withCalendarWorkspaceBoundary(root, async () => "recovered")).resolves.toBe("recovered");
  });
  it("lets a snapshot wait for owned atomic publication instead of ignoring or exporting temporary receipt bytes", async () => {
    const root = await temporary(), original = await fixture(root), temporaryPath = `${original.path}.owned.tmp`;
    let release!: () => void, started!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; }), entered = new Promise<void>(resolve => { started = resolve; });
    const writer = withCalendarWorkspaceBoundary(root, async () => {
      await writeFile(temporaryPath, original.raw, { mode: 0o600 }); started(); await gate; await rename(temporaryPath, original.path);
    }); await entered;
    let captured = false;
    const snapshot = withCalendarWorkspaceBoundary(root, async () => { await validateCalendarWorkspace(root, "source"); captured = true; return readFile(original.path); });
    await Promise.resolve(); expect(captured).toBe(false); release(); await writer;
    expect(await snapshot).toEqual(original.raw); expect(captured).toBe(true);
    await writeFile(temporaryPath, original.raw); await expect(validateCalendarWorkspace(root, "source")).rejects.toThrow(/uncommitted/);
  });
  it("awaits an already-running writer's cleanup before returning cancellation to the caller", async () => {
    const root = await temporary(), controller = new AbortController(); let release!: () => void, started!: () => void;
    const gate = new Promise<void>(resolve => { release = resolve; }), entered = new Promise<void>(resolve => { started = resolve; });
    let cleaned = false, settled = false;
    const running = withCalendarWorkspaceBoundary(root, async () => { started(); await gate; cleaned = true; }, controller.signal);
    const result = running.catch(error => { settled = true; throw error; }), rejection = expect(result).rejects.toThrow("Stop active capture");
    await entered; controller.abort(new Error("Stop active capture")); await Promise.resolve(); await Promise.resolve();
    expect(settled).toBe(false); expect(cleaned).toBe(false); release(); await rejection; expect(cleaned).toBe(true);
  });
  it("admits only receipt and checksum-sealed original paths, never connection/credential databases", () => {
    for (const name of [`calendar-operations/${"a".repeat(64)}.json`, `calendar-operations/archives/${"b".repeat(64)}.json`]) expect(safeCalendarWorkspacePath(name)).toBe(true);
    for (const name of ["calendar.sqlite3", "calendar-operations/tokens.json", `calendar-operations/../${"a".repeat(64)}.json`,
      `calendar-operations\\${"a".repeat(64)}.json`, `calendar-operations/archives/${"a".repeat(64)}.json.tmp`, "/calendar-operations/"])
      expect(safeCalendarWorkspacePath(name)).toBe(false);
  });
  it("rekeys dormant projections, preserves exact unsanitized original bytes and is idempotent", async () => {
    const source = await temporary(), target = await temporary(), original = await fixture(source, receipt(), true);
    await cp(join(source, "calendar-operations"), join(target, "calendar-operations"), { recursive: true });
    await rekeyCalendarWorkspace(target, "source", "target"); await validateCalendarWorkspace(target, "target");
    const targetPath = join(target, "calendar-operations", `${original.row.data.operationId}.json`), projected = JSON.parse(await readFile(targetPath, "utf8"));
    expect(projected).toMatchObject({ brainId: "target", authority: "historical-not-live", inherited: true, resumable: false, automaticRetry: false,
      data: original.row.data, custody: [{ brainId: "source", operationId: original.row.data.operationId, originalSha256: sha(original.raw) }] });
    expect(await readFile(join(target, "calendar-operations", "archives", `${sha(original.raw)}.json`))).toEqual(original.raw);
    const before = await readFile(targetPath); await rekeyCalendarWorkspace(target, "source", "target");
    expect(await readFile(targetPath)).toEqual(before); expect(await readFile(original.path)).toEqual(original.raw);
    expect((await lstat(targetPath)).nlink).toBe(1);
  });
  it("retains pending and uncertain effects as history rather than claiming success or restoring live authority", async () => {
    const root = await temporary(), row = receipt();
    const pending = { ...row, data: { ...row.data, state: "uncertain", message: "Provider may have applied this request." } };
    await fixture(root, pending); await rekeyCalendarWorkspace(root, "source", "target");
    const projected = JSON.parse(await readFile(join(root, "calendar-operations", `${row.data.operationId}.json`), "utf8"));
    expect(projected).toMatchObject({ inherited: true, resumable: false, data: { state: "uncertain", dispatched: true } });
    expect(await readdir(root)).toEqual(["calendar-operations"]);
  });
  it("merges equal history once, preserves divergent raw variants and never mutates the source", async () => {
    const first = await temporary(), second = await temporary(), target = await temporary();
    const a = await fixture(first, receipt("source", "same", "First retained truth", "2026-10-25T12:30:00.000Z"), true);
    const b = await fixture(second, receipt("source", "same", "Conflicting later observation", "2026-10-25T12:31:00.000Z"));
    await mergeCalendarWorkspace(first, target, "source", "target");
    const before = await readdir(join(target, "calendar-operations", "archives"));
    await mergeCalendarWorkspace(first, target, "source", "target"); expect(await readdir(join(target, "calendar-operations", "archives"))).toEqual(before);
    await mergeCalendarWorkspace(second, target, "source", "target"); await mergeCalendarWorkspace(second, target, "source", "target");
    await validateCalendarWorkspace(target, "target");
    for (const value of [a, b]) expect(await readFile(join(target, "calendar-operations", "archives", `${sha(value.raw)}.json`))).toEqual(value.raw);
    const latest = JSON.parse(await readFile(join(target, "calendar-operations", `${a.row.data.operationId}.json`), "utf8"));
    expect(latest.data.result.event.summary).toBe("Conflicting later observation");
    expect(await readFile(a.path)).toEqual(a.raw); expect(await readFile(b.path)).toEqual(b.raw);
  });
  it("keeps identical request names from different original brains distinct across merge and further rekeys", async () => {
    const a = await temporary(), b = await temporary(), target = await temporary();
    const first = await fixture(a, receipt("a", "same-request")), second = await fixture(b, receipt("b", "same-request"));
    await mergeCalendarWorkspace(a, target, "a", "target"); await mergeCalendarWorkspace(b, target, "b", "target");
    await rekeyCalendarWorkspace(target, "target", "next"); await validateCalendarWorkspace(target, "next");
    const receipts = (await readdir(join(target, "calendar-operations"))).filter(name => name.endsWith(".json"));
    expect(receipts.sort()).toEqual([`${first.row.data.operationId}.json`, `${second.row.data.operationId}.json`].sort());
  });
  it("rejects credential/configuration fields, missing historical authority and forged owner/request identity", async () => {
    const root = await temporary(), original = await fixture(root);
    const variations: unknown[] = [
      { ...original.row, accessToken: "not portable" }, { ...original.row, password: "not portable" },
      { ...original.row, authority: "live" }, { ...original.row, resumable: true }, { ...original.row, automaticRetry: true },
      { ...original.row, data: { ...original.row.data, refreshToken: "not portable" } },
      { ...original.row, data: { ...original.row.data, automaticRetry: true } },
      { ...original.row, data: { ...original.row.data, result: { accessToken: "not portable" } } },
      { ...original.row, brainId: "another" }, { ...original.row, data: { ...original.row.data, requestId: "different" } }
    ];
    for (const row of variations) { await writeFile(original.path, JSON.stringify(row)); await expect(validateCalendarWorkspace(root, "source")).rejects.toThrow(); }
    await writeFile(original.path, JSON.stringify(original.row)); await validateCalendarWorkspace(root, "source");
    await expect(validateCalendarWorkspace(root, "unrelated")).rejects.toThrow(/another brain/);
  });
  it("detects raw-original corruption and refuses a custody link to the wrong retained receipt", async () => {
    const root = await temporary(), original = await fixture(root); await rekeyCalendarWorkspace(root, "source", "target");
    const archive = join(root, "calendar-operations", "archives", `${sha(original.raw)}.json`);
    await writeFile(archive, JSON.stringify(receipt("source", "selected-request", "changed archive")));
    await expect(validateCalendarWorkspace(root, "target")).rejects.toThrow(/checksum/);
  });
  it("refuses symlinked roots, directories and files, plus hard-linked receipt inodes", async () => {
    const parent = await temporary(), root = join(parent, "source"); await mkdir(root); const original = await fixture(root);
    const rootLink = join(parent, "root-link"); await symlink(root, rootLink, "dir");
    await expect(validateCalendarWorkspace(rootLink, "source")).rejects.toThrow(/directory/);
    const alias = join(parent, "receipt-alias"); await link(original.path, alias);
    await expect(validateCalendarWorkspace(root, "source")).rejects.toThrow(/private regular/); await rm(alias);
    const outside = join(parent, "outside.json"); await writeFile(outside, original.raw); await rm(original.path); await symlink(outside, original.path);
    await expect(validateCalendarWorkspace(root, "source")).rejects.toThrow(/linked|uncommitted/);
    await rm(original.path); await writeFile(original.path, original.raw);
    const archiveLink = join(root, "calendar-operations", "archives"); await symlink(parent, archiveLink, "dir");
    await expect(validateCalendarWorkspace(root, "source")).rejects.toThrow(/linked|uncommitted/);
  });
  it("bounds file bytes/JSON nesting, respects cancellation, and checks transfer disk admission before mutation", async () => {
    const root = await temporary(), original = await fixture(root), sparse = await open(original.path, "r+");
    try { await sparse.truncate(CALENDAR_RECEIPT_MAX_BYTES + 1); } finally { await sparse.close(); }
    await expect(validateCalendarWorkspace(root, "source")).rejects.toThrow(/bounded/);
    await writeFile(original.path, original.raw);
    const deep = { ...original.row, data: { ...original.row.data, result: { event: JSON.parse("[".repeat(70) + "0" + "]".repeat(70)) } } };
    await writeFile(original.path, JSON.stringify(deep)); await expect(validateCalendarWorkspace(root, "source")).rejects.toThrow(/complexity/);
    await writeFile(original.path, original.raw);
    const controller = new AbortController(); controller.abort(new Error("Stop calendar transfer"));
    await expect(rekeyCalendarWorkspace(root, "source", "target", { signal: controller.signal })).rejects.toThrow("Stop calendar transfer");
    const checkDisk = vi.fn(async () => { throw new Error("Disk admission refused"); });
    await expect(rekeyCalendarWorkspace(root, "source", "target", { checkDisk })).rejects.toThrow("Disk admission refused");
    expect(checkDisk).toHaveBeenCalled(); expect(await readFile(original.path)).toEqual(original.raw);
    expect(await readdir(join(root, "calendar-operations"))).toEqual([`${original.row.data.operationId}.json`]);
  });
});
