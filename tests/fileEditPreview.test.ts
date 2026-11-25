import { afterEach, beforeEach, expect, it } from "vitest";
import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readFile, realpath, rename, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { FileToolService, type FileToolContext } from "../src/main/fileToolService";

let root: string, service: FileToolService;
let onAdmission: (purpose: string) => void;
const digest = (value: string | Uint8Array) => createHash("sha256").update(value).digest("hex");
const signal = () => new AbortController().signal;
const context = (assertCurrent = async () => undefined): FileToolContext => ({ policyRevision: "current-main-policy", assertCurrent });

beforeEach(async () => {
  root = await realpath(await mkdtemp(join(tmpdir(), "omni-file-edit-preview-")));
  onAdmission = () => undefined;
  service = new FileToolService({
    root: async brainId => { if (brainId !== "owner") throw new Error("wrong owner"); return root; },
    readTask: async () => { throw new Error("No task or brain fixture is involved."); },
    attachmentPermission: async () => { throw new Error("No task attachment is involved."); },
    assertTaskSource: async () => { throw new Error("No task attachment is involved."); },
    checkResources: async (_brainId, bytes, purpose) => { expect(bytes).toBeGreaterThan(0); onAdmission(purpose); },
    reserveWrite: async () => { throw new Error("Preview does not publish files."); }
  });
});
afterEach(async () => { await service.close(); await rm(root, { recursive: true, force: true }); });

it("captures complete bounded UTF-8 before/after sides from the actual file, not an advertised old value", async () => {
  const path = join(root, "source.ts"), before = "// old é\nexport const value = 1;\n", after = "// new é\nexport const value = 2;\n";
  await writeFile(path, before);
  const captured = await service.captureWritePreview("owner", path, after, signal(), context());
  expect(captured.preview).toEqual({ format: "omni-file-edit-preview", version: 1, path,
    before: { state: "text", text: before, bytes: Buffer.byteLength(before), sha256: digest(before) },
    after: { text: after, bytes: Buffer.byteLength(after), sha256: digest(after) }, consistency: "observed-before-write" });
  expect(await readFile(path, "utf8")).toBe(before); // Preparing a preview never writes.
  const next = path + ".next"; await writeFile(next, after);
  await captured.assertBeforePublish(); await rename(next, path);
  expect(digest(await readFile(path))).toBe(captured.preview.after.sha256);
  expect(captured.preview.before.text).toBe(before); // Review cannot silently reread today's file.
});

it("records a genuinely absent file and invalidates either captured side when another writer intervenes", async () => {
  const path = join(root, "new.txt");
  const absent = await service.captureWritePreview("owner", path, "created", signal(), context());
  expect(absent.preview.before).toEqual({ state: "absent", bytes: 0 });
  await absent.assertBeforePublish();
  await writeFile(path, "another writer");
  await absent.assertBeforePublish();
  expect(absent.preview.before.state).toBe("unavailable");
  expect(absent.preview.before.reason).toMatch(/changed/);

  const existing = await service.captureWritePreview("owner", path, "new text", signal(), context());
  const replacement = path + ".replacement"; await writeFile(replacement, "replaced source"); await rename(replacement, path);
  await existing.assertBeforePublish();
  expect(existing.preview.before).toEqual({ state: "unavailable", reason: "The file changed after the before-write preview was observed." });
  expect(await readFile(path, "utf8")).toBe("replaced source");
});

it("never truncates large or binary sides into a fabricated complete diff", async () => {
  const path = join(root, "large.txt"), tooBig = "é".repeat(32_769);
  await writeFile(path, tooBig);
  const large = await service.captureWritePreview("owner", path, tooBig, signal(), context());
  expect(large.preview.before).toMatchObject({ state: "unavailable", bytes: 65_538 });
  expect(large.preview.before.text).toBeUndefined();
  expect(large.preview.after).toMatchObject({ bytes: 65_538, sha256: digest(tooBig) });
  expect(large.preview.after.text).toBeUndefined(); expect(large.preview.after.reason).toMatch(/64 KiB/);
  await large.assertBeforePublish();

  await writeFile(path, Buffer.from([0xff, 0x00, 0x01]));
  const binary = await service.captureWritePreview("owner", path, "new", signal(), context());
  expect(binary.preview.before.state).toBe("unavailable"); expect(binary.preview.before.text).toBeUndefined();
  await binary.assertBeforePublish();

  await writeFile(path, "x".repeat(65_536));
  const exact = await service.captureWritePreview("owner", path, "x".repeat(65_536), signal(), context());
  expect(exact.preview.before.text?.length).toBe(65_536); expect(exact.preview.after.text?.length).toBe(65_536);
});

it("does not follow symbolic sources or treat a non-regular file as editable old text", async () => {
  const target = join(root, "target.txt"), link = join(root, "symbolic.txt"), directory = join(root, "directory");
  await writeFile(target, "do not read through link"); await symlink(target, link); await mkdir(directory);
  for (const path of [link, directory]) {
    const captured = await service.captureWritePreview("owner", path, "new", signal(), context());
    expect(captured.preview.before.state).toBe("unavailable"); expect(captured.preview.before.text).toBeUndefined();
    await captured.assertBeforePublish();
  }
  expect(await readFile(target, "utf8")).toBe("do not read through link");
});

it("propagates permission, cancellation and resource failures rather than marking them optional preview failures", async () => {
  const path = join(root, "owned.txt"); await writeFile(path, "old");
  const authorityError = Object.assign(new Error("current authority revoked"), { code: "ENOENT" });
  await expect(service.captureWritePreview("owner", path, "new", signal(), context(async () => { throw authorityError; }))).rejects.toBe(authorityError);
  const admissionError = Object.assign(new Error("allocation refused"), { code: "EACCES" });
  onAdmission = () => { throw admissionError; };
  await expect(service.captureWritePreview("owner", path, "new", signal(), context())).rejects.toBe(admissionError);
  onAdmission = () => undefined;
  const cancelled = new AbortController(), stopped = new Error("stopped before observation"); cancelled.abort(stopped);
  await expect(service.captureWritePreview("owner", path, "new", cancelled.signal, context())).rejects.toBe(stopped);
  let current = true;
  const captured = await service.captureWritePreview("owner", path, "new", signal(), context(async () => { if (!current) throw authorityError; }));
  current = false; await expect(captured.assertBeforePublish()).rejects.toBe(authorityError);
  expect(await readFile(path, "utf8")).toBe("old");
});
