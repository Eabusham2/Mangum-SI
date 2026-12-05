import { createHash } from "node:crypto";
import { mkdir, mkdtemp, readdir, readFile, rename, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { strToU8, zipSync } from "fflate";
import { afterEach, describe, expect, it } from "vitest";
import { prepareWindowsPortableUpdate } from "../src/main/desktopUpdateWindowsPortable";

const fixtures: string[] = [];
const EXE = "Omni AGI Studio.exe";
const helpers = join(process.cwd(), "scripts", "desktop-update-windows-portable.ps1");
afterEach(async () => { await Promise.all(fixtures.splice(0).map(path => rm(path, { recursive: true, force: true }))); });

function pe(machine: number) {
  const image = Buffer.alloc(70);
  image.writeUInt16LE(0x5a4d, 0);
  image.writeUInt32LE(64, 60);
  image.writeUInt32LE(0x4550, 64);
  image.writeUInt16LE(machine, 68);
  return image;
}

async function fixture(options: { archiveVersion?: string; desktop?: number; worker?: number; additions?: Record<string, Uint8Array>; asarHash?: string; marker?: boolean;
  productName?: "Magnum AI"; receiptExecutable?: string } = {}) {
  const sibling = await mkdtemp(join(tmpdir(), "omni-windows-update-test-"));
  fixtures.push(sibling);
  const root = join(sibling, "Someone's portable workspace");
  const executableName = options.productName ? "Magnum AI.exe" : EXE, exe = join(root, executableName);
  await mkdir(join(root, "resources"), { recursive: true });
  await mkdir(join(root, "data", "brains"), { recursive: true });
  await mkdir(join(root, "portable"));
  await writeFile(exe, pe(0xaa64));
  await writeFile(join(root, "resources", "app.asar"), "old app");
  await writeFile(join(root, "icudtl.dat"), "old framework data");
  await writeFile(join(root, "data", "brains", "brain.json"), "newest private brain");
  await writeFile(join(root, "portable", "selected.omni"), "original cargo");
  await writeFile(join(root, "notes.txt"), "user note");
  if (options.marker !== false) {
    await writeFile(join(root, "omni-portable.json"), "original marker");
    await writeFile(join(root, "portable-workspace.json"), "original manifest");
  }
  const archive = join(sibling, "release.zip");
  const app = strToU8("new app ASAR bytes");
  await writeFile(archive, zipSync({
    [executableName]: pe(options.desktop ?? 0xaa64),
    "chrome_100_percent.pak": strToU8("scaled runtime assets"),
    "icudtl.dat": strToU8("new framework data"),
    "resources.pak": strToU8("runtime assets"),
    "locales/": new Uint8Array(),
    "locales/en-US.pak": strToU8("locale data"),
    "resources/": new Uint8Array(),
    "resources/app.asar": app,
    "resources/engine-runtime/": new Uint8Array(),
    "resources/engine-runtime/omni-engine.exe": pe(options.worker ?? 0x8664),
    "resources/portable-runtime.json": strToU8(JSON.stringify({ format: "omni-portable-runtime", version: 1,
      portableProtocol: 1, appVersion: options.archiveVersion ?? "2.1.0", sourceCommit: "b".repeat(40), platform: "win32",
      architecture: "arm64", workerArchitecture: "x64", executable: options.receiptExecutable ?? executableName, appAsar: { path: "resources/app.asar",
        bytes: app.length, sha256: options.asarHash ?? createHash("sha256").update(app).digest("hex") } })),
    ...options.additions
  }));
  return { root, sibling, input: { archive, executable: exe, helperPath: helpers, version: "2.1.0", arch: "arm64", parentPid: process.pid, productName: options.productName } };
}

describe("Windows portable runtime update staging (only inert PE and ZIP fixtures)", () => {
  it("stages only the Magnum runtime and binds the detached plan to the same product", async () => {
    const f = await fixture({ productName: "Magnum AI" });
    const prepared = await prepareWindowsPortableUpdate(f.input);
    const stage = join(f.sibling, (await readdir(f.sibling)).find(name => name.startsWith(".omni-desktop-update-"))!);
    expect(JSON.parse(await readFile(join(stage, "plan.json"), "utf8"))).toMatchObject({ productName: "Magnum AI",
      entries: expect.arrayContaining([expect.objectContaining({ name: "Magnum AI.exe", previous: true, incoming: true })]) });
    expect(await readFile(join(stage, "incoming/Magnum AI.exe"))).toEqual(pe(0xaa64));
    expect(await readFile(join(f.root, "data/brains/brain.json"), "utf8")).toBe("newest private brain");
    await prepared.discard();
  });

  it.each([
    { receiptExecutable: "Omni AGI Studio.exe" },
    { additions: { "Omni AGI Studio.exe": pe(0xaa64) } },
    { asarHash: "d".repeat(64) },
    { desktop: 0x8664 }
  ])("rejects foreign or invalid Magnum runtime metadata before touching saved data (%j)", async settings => {
    const f = await fixture({ productName: "Magnum AI", ...settings });
    await expect(prepareWindowsPortableUpdate(f.input)).rejects.toThrow(/identity|runtime|unowned|hash|architecture/i);
    expect(await readFile(join(f.root, "data/brains/brain.json"), "utf8")).toBe("newest private brain");
  });

  it.each([true, false])("stages a ZIP without changing the working copy (portable marker: %s)", async marker => {
    const { root, sibling, input } = await fixture({ marker });
    const prepared = await prepareWindowsPortableUpdate(input);
    const stage = (await readdir(sibling)).filter(name => name.startsWith(".omni-desktop-update-"));
    expect(stage).toHaveLength(1);
    expect(await readFile(join(sibling, stage[0]!, "incoming", "resources", "app.asar"), "utf8")).toBe("new app ASAR bytes");
    expect(await readFile(join(root, "resources", "app.asar"), "utf8")).toBe("old app");
    expect(await readFile(join(root, "data", "brains", "brain.json"), "utf8")).toBe("newest private brain");
    expect(await readFile(join(root, "portable", "selected.omni"), "utf8")).toBe("original cargo");
    expect(await readFile(join(root, "notes.txt"), "utf8")).toBe("user note");
    if (marker) {
      expect(await readFile(join(root, "omni-portable.json"), "utf8")).toBe("original marker");
      expect(await readFile(join(root, "portable-workspace.json"), "utf8")).toBe("original manifest");
    }
    await prepared.discard();
    expect((await readdir(sibling)).sort()).toEqual(["Someone's portable workspace", "release.zip"]);
    await expect(prepared.launch()).rejects.toThrow(/discard/i);
  });

  it.each([
    [{ archiveVersion: "2.0.0" }, /runtime.*version/i],
    [{ desktop: 0x8664 }, /architecture/i],
    [{ worker: 0xaa64 }, /architecture/i],
    [{ asarHash: "d".repeat(64) }, /ASAR.*(hash|checksum)/i]
  ] as const)("rejects a mismatched runtime before it can replace a working copy (%j)", async (options, message) => {
    const { root, sibling, input } = await fixture(options);
    await expect(prepareWindowsPortableUpdate(input)).rejects.toThrow(message);
    expect(await readFile(join(root, "resources", "app.asar"), "utf8")).toBe("old app");
    expect((await readdir(sibling)).sort()).toEqual(["Someone's portable workspace", "release.zip"]);
  });

  it.each([
    "data/brains/brain.json", "PORTABLE/selected.omni", "omni-portable.json", "portable-workspace.json",
    "resources/../Omni AGI Studio.exe", "resources/tools/notes.txt:payload", "resources/con.txt",
    "resources/tools/sidecar. ", "RESOURCES/tools/ambiguous.txt", "resources/app.asar/sibling"
  ])("rejects an unowned, aliased or unsafe ZIP entry: %s", async name => {
    const { root, sibling, input } = await fixture({ additions: { [name]: strToU8("must not be written") } });
    await expect(prepareWindowsPortableUpdate(input)).rejects.toThrow(/unsafe|unowned|collision/i);
    expect(await readFile(join(root, "data", "brains", "brain.json"), "utf8")).toBe("newest private brain");
    expect((await readdir(sibling)).sort()).toEqual(["Someone's portable workspace", "release.zip"]);
  });

  it("refuses a different release commit even when ZIP architecture and ASAR match", async () => {
    const { input } = await fixture();
    await expect(prepareWindowsPortableUpdate({ ...input, sourceCommit: "a".repeat(40) })).rejects.toThrow(/release identity/i);
  });

  it("neither hands off nor deletes a staging directory replaced by another owner", async () => {
    const { root, sibling, input } = await fixture();
    const prepared = await prepareWindowsPortableUpdate(input);
    const name = (await readdir(sibling)).find(entry => entry.startsWith(".omni-desktop-update-"))!;
    const stage = join(sibling, name);
    await rename(stage, join(sibling, "retained-stage"));
    await mkdir(stage);
    await writeFile(join(stage, "personal notes.txt"), "not installer-owned");
    await expect(prepared.launch()).rejects.toThrow(/stage changed/i);
    await prepared.discard();
    expect(await readFile(join(stage, "personal notes.txt"), "utf8")).toBe("not installer-owned");
    expect(await readFile(join(root, "resources", "app.asar"), "utf8")).toBe("old app");
  });
});
