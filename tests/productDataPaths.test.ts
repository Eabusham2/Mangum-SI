import { join, resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { resolveProductUserDataRoot } from "../src/main/productDataPaths";
import { resolveBrainDataRoot } from "../src/main/brainRepository";
import { portableProductFromPackage } from "../src/main/portableRuntimeNative.mjs";

afterEach(() => vi.unstubAllEnvs());

describe("Magnum installation data isolation", () => {
  it("rejects mixed Magnum and Omni source-package identifiers", () => {
    expect(() => portableProductFromPackage({ name: "magnum-ai", build: {
      productName: "Magnum AI", appId: "ai.omniagi.studio"
    } })).toThrow(/product identity/);
    expect(() => portableProductFromPackage({ name: "magnum-ai", build: {
      productName: "Omni AGI Studio", appId: "ai.magnum.studio"
    } })).toThrow(/product identity/);
  });

  it("keeps installed user and device data away from Omni on every desktop platform", () => {
    const environment = { LOCALAPPDATA: "/local-app-data", OMNI_AGI_DATA_DIR: "/omni-jem" };
    expect(resolveProductUserDataRoot("/application-support", "darwin", environment)).toBe("/application-support/MagnumAI");
    expect(resolveProductUserDataRoot("/config", "linux", environment)).toBe("/config/MagnumAI");
    expect(resolveProductUserDataRoot("/roaming", "win32", environment)).toBe("/local-app-data/MagnumAI");
    expect(resolveProductUserDataRoot("/roaming", "win32", {})).toBe("/roaming/MagnumAI");
  });

  it("allows only a deliberate Magnum-specific data override", () => {
    expect(resolveProductUserDataRoot("/app-data", "darwin", {
      MAGNUM_AI_DATA_DIR: " /separate-magnum ", OMNI_AGI_DATA_DIR: "/omni-jem"
    })).toBe("/separate-magnum");
    expect(resolveProductUserDataRoot("/app-data", "linux", { MAGNUM_AI_DATA_DIR: "  " })).toBe("/app-data/MagnumAI");
  });

  it("does not redirect Magnum brains into an inherited Omni override", () => {
    vi.stubEnv("OMNI_AGI_DATA_DIR", "/omni-jem");
    vi.stubEnv("MAGNUM_AI_DATA_DIR", "");
    vi.stubEnv("LOCALAPPDATA", "");
    expect(resolveBrainDataRoot("/app-data/MagnumAI")).toBe("/app-data/MagnumAI/brains");
    vi.stubEnv("MAGNUM_AI_DATA_DIR", " /separate-magnum ");
    expect(resolveBrainDataRoot("/app-data/MagnumAI")).toBe(join(resolve("/separate-magnum"), "brains"));
  });
});
