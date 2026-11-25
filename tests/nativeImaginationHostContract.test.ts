import { mkdir, mkdtemp, readFile, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { describe, expect, it, vi } from "vitest";
import * as catalogInstaller from "../src/main/catalogInstaller";
import { BrainService, persistedModalityCapabilities, RuntimeJobManager } from "../src/main/brainService";
import { IPC } from "../src/shared/ipc";
import type { ModalityGenerateRequest } from "../src/shared/types";

// Production host methods with inert transport/metadata only: no real instance,
// checkpoint, neural worker, provider, download, codec or model is invoked.
function nativeJob(modality: ModalityGenerateRequest["modality"]) {
  let operation: (() => Promise<unknown>) | undefined;
  const request = vi.fn(async (_method: string, _params: Record<string, unknown>) => ({
    brainId: "fixture-brain", modality, synthetic: true
  }));
  const service = { preflightStart: vi.fn(async () => undefined),
    repository: { brainDirectory: vi.fn(() => "/inert/fixture-brain") } };
  const owner = { createJob: vi.fn(() => ({ id: "fixture-job", brainId: "fixture-brain", kind: modality, state: "queued" })),
    launch: vi.fn((_job: unknown, run: () => Promise<unknown>) => { operation = run; }), service,
    cancellationControllers: new Map(), engine: { awaitInlineArtifact: vi.fn(async () => false), request } };
  return { request, service, owner: owner as unknown as RuntimeJobManager,
    run: () => { if (!operation) throw new Error("Fixture job was not launched"); return operation(); } };
}

describe("native imagination host boundary", () => {
  it("does not expose separate modality-weight installation through the service or IPC", async () => {
    for (const name of ["installModalityPackBuffer", "installModalityPackUrl", "installModalityPackFile", "listModalityPacks"]) {
      expect(BrainService.prototype).not.toHaveProperty(name);
      expect(IPC.catalog).not.toHaveProperty(name);
    }
    expect(Object.keys(catalogInstaller)).toEqual(["validateBuildRecipe"]);
    for (const path of ["src/main/ipc.ts", "src/preload/index.ts", "src/shared/types.ts"]) {
      expect(await readFile(join(process.cwd(), path), "utf8")).not.toMatch(/installModalityPack|listModalityPacks|ModalityPackManifest|InstalledModalityPack/);
    }
    // Whole native identities, full merges, teaching and plugin packages remain
    // distinct supported workflows; this removes only partial weight packs.
    expect(IPC.catalog.importUrl).toBe("omni:catalog:import-url");
    expect(IPC.brain.startFullMerge).toBe("omni:brain:full-merge:start");
    expect(IPC.plugins.installPackage).toBe("omni:plugins:install-package");
    expect(typeof BrainService.prototype.loadRecipeBuffer).toBe("function");
    expect(typeof BrainService.prototype.learnTeacherMediaExperience).toBe("function");
  });

  it.each(["image", "audio", "video"] as const)("dispatches %s only to the same brain's native generation RPC", async (modality) => {
    const f = nativeJob(modality);
    RuntimeJobManager.prototype.generate.call(f.owner, { brainId: "fixture-brain", modality, prompt: "same owner" });
    await expect(f.run()).resolves.toMatchObject({ brainId: "fixture-brain", modality });
    expect(f.service.preflightStart).toHaveBeenCalledExactlyOnceWith("fixture-brain");
    expect(f.request).toHaveBeenCalledExactlyOnceWith("generate_modality", expect.objectContaining({
      brainId: "fixture-brain", jobId: "fixture-job", modality, prompt: "same owner", storagePath: "/inert/fixture-brain"
    }), 3_600_000, undefined);
  });

  it("propagates native generation failure without another model or provider fallback", async () => {
    const f = nativeJob("image"); f.request.mockRejectedValueOnce(new Error("inert native generation failed"));
    RuntimeJobManager.prototype.generate.call(f.owner, { brainId: "fixture-brain", modality: "image" });
    await expect(f.run()).rejects.toThrow("inert native generation failed");
    expect(f.request).toHaveBeenCalledTimes(1);
    expect(f.request.mock.calls[0]?.[0]).toBe("generate_modality");
  });

  it("preserves historical pack provenance without using it as native modality readiness", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-native-imagination-metadata-"));
    try {
      await mkdir(join(root, "engine"));
      const path = join(root, "engine", "brain.json");
      const metadata = { brain_id: "fixture-brain", config: { vision_enabled: true, image_enabled: true,
        audio_enabled: true, video_enabled: true }, modality_training: { vision: 0, image: 0, audio: 0, video: 0 },
        installed_modality_packs: [{ id: "historical-only", modalities: ["vision", "image", "audio", "video"], provenance: "preserve me" }] };
      const before = JSON.stringify(metadata); await writeFile(path, before);
      await expect(persistedModalityCapabilities(root, "fixture-brain")).resolves.toMatchObject({
        sameBrainSubstrate: true, imagePerception: false, imageGeneration: false,
        audioPerception: false, audioGeneration: false, videoPerception: false, videoGeneration: false
      });
      expect(await readFile(path, "utf8")).toBe(before);
      metadata.modality_training.image = 1;
      await writeFile(path, JSON.stringify(metadata));
      await expect(persistedModalityCapabilities(root, "fixture-brain")).resolves.toMatchObject({
        imagePerception: true, imageGeneration: true, audioGeneration: false, videoGeneration: false
      });
      expect(JSON.parse(await readFile(path, "utf8")).installed_modality_packs).toEqual(metadata.installed_modality_packs);
    } finally { await rm(root, { recursive: true, force: true }); }
  });
});
