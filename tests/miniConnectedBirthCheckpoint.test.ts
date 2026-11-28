import { execFile } from "node:child_process";
import { createHash } from "node:crypto";
import { cp, mkdir, mkdtemp, readFile, readdir, realpath, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { delimiter, join, resolve } from "node:path";
import { promisify } from "node:util";
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import { readSavedMiniConnectedBirthCheckpoint, readSavedMiniConnectedCheckpoint, stageSavedMiniConnectedBirthCheckpoint } from "../src/main/miniConnectedRuntimePlan";

const python = process.env.OMNI_MINI_RCC_PYTHON;
const id = "saved-connected-mini-birth";
const birthFile = (storage: string) => join(storage, "engine", "mini-connected-origin.json");
const currentFile = (storage: string) => join(storage, "engine", "brain.json");
const sha = (value: Buffer) => createHash("sha256").update(value).digest("hex");

describe.skipIf(!python)("exact retained native Connected Mini birth", () => {
  let root: string, original: string;
  beforeAll(async () => {
    root = await realpath(await mkdtemp(join(tmpdir(), "mini-connected-birth-checkpoint-")));
    original = join(root, id);
    const env: NodeJS.ProcessEnv = { ...process.env, OMNI_HOME: root, OMNI_SHARED_RESOURCE_LEDGER: join(root, "fixture-quota.sqlite3"),
      OMNI_UNLEARNING_SOURCE_FENCE_ROOT: join(root, "private-fences"), OMP_NUM_THREADS: "1", OPENBLAS_NUM_THREADS: "1",
      PYTHONPATH: [process.cwd(), join(process.cwd(), "engine"), ...(process.env.PYTHONPATH ?? "").split(delimiter).filter(Boolean).map(path => resolve(path))].join(delimiter) };
    for (const key of ["OMNI_MEMORY_OWNER_SCOPE", "OMNI_MEMORY_BRAIN_OWNER_ID", "OMNI_MEMORY_BRAIN_WORKER_PID", "OMNI_MEMORY_OWNER_SESSION", "OMNI_MEMORY_OWNER_PID"]) delete env[key];
    await promisify(execFile)(python!, ["-B", "tests/fixtures/miniConnectedBirthBridge.py", root], { env, timeout: 50_000 });
  }, 60_000);
  afterAll(async () => { if (root) await rm(root, { recursive: true, force: true }); });

  const target = async (name: string) => { const parent = join(root, name); await mkdir(parent); return join(parent, id); };
  const copy = async (name: string) => { const destination = await target(name); await cp(original, destination, { recursive: true }); return destination; };

  it("copies the authenticated first Root and original SQLite images as an ordinary same-owner checkpoint", async () => {
    const first = await readFile(birthFile(original)), later = await readFile(currentFile(original));
    expect(sha(later)).not.toBe(sha(first));
    const { applicationState, selectedRegions } = JSON.parse(first.toString("utf8"));
    const newer = JSON.parse(later.toString("utf8"));
    expect(selectedRegions).toEqual([]);
    expect(newer.selectedRegions).toHaveLength(2);
    expect((await readSavedMiniConnectedCheckpoint(original, id)).metadataSha256).toBe(sha(later));
    const proof = await readSavedMiniConnectedBirthCheckpoint(original, id);
    expect(proof).toMatchObject({ metadataSha256: sha(first), connectedMini: { applicationState, selectedRegions: [] } });
    const destination = await target("staged-birth");
    await expect(stageSavedMiniConnectedBirthCheckpoint(original, id, destination)).resolves.toEqual(proof);
    expect(await readFile(currentFile(destination))).toEqual(first);
    await expect(readSavedMiniConnectedCheckpoint(destination, id)).resolves.toEqual(proof);
    for (const image of Object.values(applicationState) as { path: string; sha256: string }[]) {
      const bytes = await readFile(join(destination, "engine", image.path));
      expect(sha(bytes)).toBe(image.sha256);
    }
    await expect(readFile(join(destination, "engine", newer.applicationState.conversation.path))).rejects.toMatchObject({ code: "ENOENT" });
    await expect(readFile(birthFile(destination))).rejects.toMatchObject({ code: "ENOENT" });
    await expect(stageSavedMiniConnectedBirthCheckpoint(original, id, destination)).rejects.toMatchObject({ code: "EEXIST" });
    expect(await readFile(currentFile(destination))).toEqual(first);
    expect(await readFile(currentFile(original))).toEqual(later);
    expect(await readFile(birthFile(original))).toEqual(first);
  });

  it("never substitutes the current Root, and refuses corrupt original selected images", async () => {
    const source = await copy("birth-only-proof"), first = await readFile(birthFile(source)), later = await readFile(currentFile(source));
    await rm(birthFile(source));
    await expect(readSavedMiniConnectedBirthCheckpoint(source, id)).rejects.toThrow(/birth|origin/i);
    const destination = await target("missing-origin-destination");
    await expect(stageSavedMiniConnectedBirthCheckpoint(source, id, destination)).rejects.toThrow(/birth|origin/i);
    expect(await readdir(join(root, "missing-origin-destination"))).toEqual([]);
    await writeFile(birthFile(source), later);
    await expect(readSavedMiniConnectedBirthCheckpoint(source, id)).rejects.toThrow(/birth.*overlay|original.*overlay/i);
    await writeFile(birthFile(source), first);
    const oldConversation = JSON.parse(first.toString("utf8")).applicationState.conversation.path;
    const image = join(source, "engine", oldConversation), bytes = await readFile(image), changed = Buffer.from(bytes);
    changed[changed.length - 1] = (changed.at(-1) ?? 0) ^ 1;
    await writeFile(image, changed);
    await expect(readSavedMiniConnectedBirthCheckpoint(source, id)).rejects.toThrow(/selected application SQLite.*checksum/i);
    expect((await readSavedMiniConnectedCheckpoint(source, id)).metadataSha256).toBe(sha(later));
  });

  it("does not require a live Root, but rejects a changed birth commit witness during copy", async () => {
    const source = await copy("unselected-live-root"), first = await readFile(birthFile(source));
    await rm(currentFile(source));
    expect((await readSavedMiniConnectedBirthCheckpoint(source, id)).metadataSha256).toBe(sha(first));
    const destination = await target("lost-birth-witness"), mutate = async () => { await writeFile(birthFile(source), Buffer.concat([first, Buffer.from("\n")])); };
    let writes = 0;
    await expect(stageSavedMiniConnectedBirthCheckpoint(source, id, destination, {
      checkDisk: async () => { if (++writes === 4) await mutate(); }
    })).rejects.toThrow(/changed.*(?:saved|file)|(?:saved|file).*changed/i);
    expect(await readdir(join(root, "lost-birth-witness"))).toEqual([]);
    await expect(readFile(currentFile(source))).rejects.toMatchObject({ code: "ENOENT" });
  });
});
