import { chmod, mkdir, mkdtemp, readFile, readdir, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { resolveProductUserDataRoot } from "../src/main/productDataPaths";
import { resolveBrainDataRoot } from "../src/main/brainRepository";
import { portableProductFromPackage } from "../src/main/portableRuntimeNative.mjs";

const scratch: string[] = [];
afterEach(async () => {
  vi.unstubAllEnvs();
  vi.unstubAllGlobals();
  await Promise.all(scratch.splice(0).map(path => rm(path, { recursive: true, force: true })));
});

async function legacyDataFixture() {
  const root = await mkdtemp(join(tmpdir(), "mangum-data-compatibility-"));
  scratch.push(root);
  const legacy = join(root, "MagnumAI");
  await mkdir(join(legacy, "brains"), { recursive: true, mode: 0o700 });
  await writeFile(join(legacy, "brains", "saved.fixture"), "original saved brain bytes");
  return { root, legacy, current: join(root, "MangumSI") };
}

describe("Mangum installation data isolation", () => {
  it("rejects mixed Mangum and Omni source-package identifiers", () => {
    expect(() => portableProductFromPackage({ name: "mangum-si", build: {
      productName: "Mangum SI", appId: "ai.omniagi.studio"
    } })).toThrow(/product identity/);
    expect(() => portableProductFromPackage({ name: "mangum-si", build: {
      productName: "Omni AGI Studio", appId: "si.mangum.studio"
    } })).toThrow(/product identity/);
  });

  it("admits the renamed package only with its canonical SI bundle identity", () => {
    expect(portableProductFromPackage({ name: "mangum-si", build: {
      productName: "Mangum SI", appId: "si.mangum.studio"
    } })).toMatchObject({ productName: "Mangum SI", packageName: "mangum-si", appId: "si.mangum.studio" });
    expect(() => portableProductFromPackage({ name: "mangum-si", build: {
      productName: "Mangum SI", appId: "ai.mangum.studio"
    } })).toThrow(/product identity/);
    // Old binaries require a verified manual first install, not a larger updater allowlist.
    expect(() => portableProductFromPackage({ name: "magnum-ai", build: {
      productName: "Magnum AI", appId: "ai.magnum.studio"
    } })).toThrow(/product identity/);
  });

  it("keeps installed user and device data away from Omni on every desktop platform", () => {
    const environment = { LOCALAPPDATA: "/local-app-data", OMNI_AGI_DATA_DIR: "/omni-jem" };
    expect(resolveProductUserDataRoot("/application-support", "darwin", environment)).toBe(join(resolve("/application-support"), "MangumSI"));
    expect(resolveProductUserDataRoot("/config", "linux", environment)).toBe(join(resolve("/config"), "MangumSI"));
    expect(resolveProductUserDataRoot("/roaming", "win32", environment)).toBe(join(resolve("/local-app-data"), "MangumSI"));
    expect(resolveProductUserDataRoot("/roaming", "win32", {})).toBe(join(resolve("/roaming"), "MangumSI"));
  });

  it("allows only a deliberate Mangum-specific data override", () => {
    expect(resolveProductUserDataRoot("/app-data", "darwin", {
      MANGUM_SI_DATA_DIR: " /separate-mangum ", OMNI_AGI_DATA_DIR: "/omni-jem"
    })).toBe(resolve("/separate-mangum"));
    expect(resolveProductUserDataRoot("/app-data", "linux", { MANGUM_SI_DATA_DIR: "  " })).toBe(join(resolve("/app-data"), "MangumSI"));
  });

  it("prefers the renamed data override and otherwise honors the explicit legacy override", () => {
    expect(resolveProductUserDataRoot("/app-data", "darwin", {
      MANGUM_SI_DATA_DIR: " /current-selection ", MAGNUM_AI_DATA_DIR: " /legacy-selection "
    })).toBe(resolve("/current-selection"));
    expect(resolveProductUserDataRoot("/app-data", "darwin", {
      MAGNUM_AI_DATA_DIR: " /legacy-selection "
    })).toBe(resolve("/legacy-selection"));
    expect(resolveProductUserDataRoot("/app-data", "darwin", {
      MANGUM_SI_DATA_DIR: " ", MAGNUM_AI_DATA_DIR: " /legacy-selection "
    })).toBe(resolve("/legacy-selection"));
  });

  it.each(["darwin", "linux", "win32"] as const)("reuses owned legacy %s data in place without copying or changing it", async platform => {
    const f = await legacyDataFixture();
    expect(resolveProductUserDataRoot(f.root, platform, { LOCALAPPDATA: f.root })).toBe(f.legacy);
    expect(await readdir(f.root)).toEqual(["MagnumAI"]);
    expect(await readFile(join(f.legacy, "brains", "saved.fixture"), "utf8")).toBe("original saved brain bytes");
  });

  it("keeps an existing renamed data directory authoritative when both identities have data", async () => {
    const f = await legacyDataFixture();
    await mkdir(f.current);
    expect(resolveProductUserDataRoot(f.root, "darwin", {})).toBe(f.current);
    expect(await readFile(join(f.legacy, "brains", "saved.fixture"), "utf8")).toBe("original saved brain bytes");
  });

  it("never follows a legacy data-directory link during automatic recovery", async () => {
    const f = await legacyDataFixture(), links = join(f.root, "links");
    await mkdir(links);
    await symlink(f.legacy, join(links, "MagnumAI"), process.platform === "win32" ? "junction" : "dir");
    expect(resolveProductUserDataRoot(links, "darwin", {})).toBe(join(links, "MangumSI"));
  });

  it.skipIf(process.platform === "win32")("does not automatically adopt legacy data writable by other accounts", async () => {
    const f = await legacyDataFixture();
    await chmod(f.legacy, 0o777);
    expect(resolveProductUserDataRoot(f.root, "darwin", {})).toBe(f.current);
  });

  it("does not treat Windows synthetic Unix mode bits as filesystem ACL ownership", async () => {
    const f = await legacyDataFixture();
    await chmod(f.legacy, 0o777);
    vi.stubGlobal("process", { ...process, platform: "win32", getuid: undefined });
    expect(resolveProductUserDataRoot(f.root, "win32", { LOCALAPPDATA: f.root })).toBe(f.legacy);
  });

  it("keeps Windows brains under the selected recovered root instead of reconstructing the new default", async () => {
    const f = await legacyDataFixture();
    vi.stubGlobal("process", { ...process, platform: "win32" });
    vi.stubEnv("LOCALAPPDATA", f.root);
    vi.stubEnv("MANGUM_SI_DATA_DIR", "");
    vi.stubEnv("MAGNUM_AI_DATA_DIR", "");
    expect(resolveBrainDataRoot(f.legacy)).toBe(join(f.legacy, "brains"));
  });

  it("applies the same explicit legacy data selection to brains on every platform", () => {
    vi.stubEnv("MANGUM_SI_DATA_DIR", "");
    vi.stubEnv("MAGNUM_AI_DATA_DIR", " /selected-legacy ");
    expect(resolveBrainDataRoot("/app-data/MangumSI")).toBe(join(resolve("/selected-legacy"), "brains"));
    vi.stubEnv("MANGUM_SI_DATA_DIR", " /selected-current ");
    expect(resolveBrainDataRoot("/app-data/MangumSI")).toBe(join(resolve("/selected-current"), "brains"));
  });

  it("does not redirect Mangum brains into an inherited Omni override", () => {
    vi.stubEnv("OMNI_AGI_DATA_DIR", "/omni-jem");
    vi.stubEnv("MANGUM_SI_DATA_DIR", "");
    vi.stubEnv("MAGNUM_AI_DATA_DIR", "");
    vi.stubEnv("LOCALAPPDATA", "");
    expect(resolveBrainDataRoot("/app-data/MangumSI")).toBe(join(resolve("/app-data/MangumSI"), "brains"));
    vi.stubEnv("MANGUM_SI_DATA_DIR", " /separate-mangum ");
    expect(resolveBrainDataRoot("/app-data/MangumSI")).toBe(join(resolve("/separate-mangum"), "brains"));
  });
});
