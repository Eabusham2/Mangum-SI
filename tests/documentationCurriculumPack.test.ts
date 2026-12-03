import { createHash } from "node:crypto";
import { EventEmitter } from "node:events";
import { readFileSync } from "node:fs";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import {
  declaredDocumentationCurriculumPack,
  type DocumentationCurriculumPack
} from "../src/main/documentationCurriculumPack";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { BuildInitializationPlanStore } from "../src/main/buildInitializationPlan";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import {
  DEFAULT_CONFIG,
  type IngestResult,
  type TrainingSource
} from "../src/shared/types";

const sha256 = (value: string): string =>
  createHash("sha256").update(value, "utf8").digest("hex");

describe("versioned ordinary documentation curriculum", () => {
  const roots: string[] = [];
  afterEach(async () => {
    await Promise.all(
      roots.splice(0).map((root) => rm(root, { recursive: true, force: true }))
    );
  });

  it("binds the public manuals without action targets, persona text, or fake outcomes", () => {
    const pack = declaredDocumentationCurriculumPack();
    expect(pack).toMatchObject({
      format: "omni-ordinary-document-curriculum",
      version: 50,
      id: "omni-v2-user-documentation-35",
      ordinaryNeuralLearning: true,
      hiddenPrompt: false,
      behavioralPersona: false,
      preferenceLabels: false,
      rewardModel: false,
      executedHostActions: false
    });
    expect(pack.sha256).toMatch(/^[a-f0-9]{64}$/);
    expect(new Set(pack.records.map(record => record.id)).size).toBe(pack.records.length);
    expect(pack.records.map((record) => record.id)).toEqual([
      "user-guide",
      "integrations",
      "plugins",
      "app-settings",
      "html-artifacts",
      "executable-training-parsers",
      "managed-environments",
      "clipboard",
      "api-teacher-model-discovery",
      "adobe-connected-apps",
      "administrator-access",
      "model-catalog", "brain-abilities", "training", "learning", "navigation", "portable-workspaces", "skill-learning", "user-profile", "agent-forks", "agent-model-connections", "remote-hosting", "google-cloud-tpu", "integrated-accelerators", "calendars", "everyday-utilities", "mobile-companions", "trusted-backend-addons", "full-app-plugins", "cooperative-projection", "mcp", "event-triggers"
    ]);
    for (const record of pack.records) {
      expect(record.contentSha256).toBe(sha256(record.content));
      expect(record.bytes).toBe(Buffer.byteLength(record.content));
      expect(record.name).toContain("Omni AGI Studio");
      expect(record.content.trim().length).toBeGreaterThan(0);
      expect(record).not.toHaveProperty("toolId");
      expect(record).not.toHaveProperty("action");
      expect(record).not.toHaveProperty("successfulOutcome");
    }
    expect(declaredDocumentationCurriculumPack()).toEqual(pack);
    const abilities = pack.records.find(record => record.id === "brain-abilities")!.content;
    const nativeModel = readFileSync(resolve(import.meta.dirname, "../engine/omni_core/model.py"), "utf8");
    const actionKinds = nativeModel.match(/ACTION_KINDS = \(([\s\S]+?)\n\)/)?.[1];
    expect(actionKinds).toBeDefined();
    for (const [, kind] of actionKinds!.matchAll(/"([a-z]+)"/g)) {
      expect(abilities.includes(`\`${kind}\``), `Built-in action ${kind} must be explained`).toBe(true);
    }
    expect(abilities).toContain("same saved brain");
    expect(abilities).toContain("illustrative situations, not records of completed actions");
    expect(pack.records.find(record => record.id === "user-profile")!.content).toContain("Exports from other AI interfaces…");
    const plugins = pack.records.find(record => record.id === "plugins")!.content;
    expect(plugins).toContain("`studio.tools`");
    expect(plugins).toContain("Create and activate require your explicit approval");
    expect(plugins).toContain("full\nplugin SDK");
    expect(plugins).toContain("installed dormant");
    const triggers = pack.records.find(record => record.id === "event-triggers")!;
    expect(triggers.path).toBe("docs/v2/event-triggers.md");
    expect(triggers.content).toBe(`${readFileSync(resolve(import.meta.dirname, "../docs/v2/event-triggers.md"), "utf8").replace(/\r\n?/g, "\n").trim()}\n`);
    expect(triggers.content).toContain("watch-sources");
    expect(triggers.content).toContain("retrySafe");
    expect(triggers.content).toContain("polling pauses with `approval-required`");
    expect(triggers.content).toContain("defaults to false for polled tool/app sources");
    expect(triggers.content).toContain("defaults to true for live topics");
  });

  it("commits exact per-content receipts and safely deduplicates a lost acknowledgement", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-doc-curriculum-"));
    roots.push(root);
    const repository = new BrainRepository(join(root, "brains"));
    await repository.initialize();
    const brain = await repository.create(
      { ...DEFAULT_CONFIG, name: "Documentation fixture" },
      { initializing: true }
    );
    const plans = new BuildInitializationPlanStore(repository);
    await plans.create(brain.id, {
      hardwareTier: "micro",
      modalities: [],
      origin: "ground-up"
    }, []);
    await plans.foundationReady(brain.id);

    const service = new BrainService(
      repository,
      new EventEmitter() as EngineSupervisor
    );
    vi.spyOn(service, "resumeFoundation").mockImplementation(async () =>
      repository.get(brain.id)
    );
    const committed = new Map<string, TrainingSource>();
    vi.spyOn(repository, "trainingSourceByContentHash").mockImplementation(
      async (_brainId, contentHash) => committed.get(contentHash)
    );
    const ordinaryLearn = vi.fn(async (
      brainId: string,
      experience: {
        content: string;
        name: string;
        provenanceUrl?: string;
        license?: string;
      }
    ): Promise<IngestResult> => {
      const contentHash = sha256(experience.content);
      const existing = committed.get(contentHash);
      if (existing) {
        return {
          brain: await repository.get(brainId),
          source: existing,
          warnings: ["This neural experience was already learned."]
        };
      }
      const source: TrainingSource = {
        id: `documentation-${committed.size + 1}`,
        name: experience.name,
        kind: "text",
        bytes: Buffer.byteLength(experience.content),
        learnedIdeas: 1,
        learnedConcepts: 1,
        learnedSynapses: 1,
        learnedParameterSteps: 1,
        parametersChanged: true,
        importedAt: new Date().toISOString(),
        rawTextRetained: false,
        contentHash,
        policy: "pretrain",
        provenanceUrl: experience.provenanceUrl,
        license: experience.license
      };
      committed.set(contentHash, source);
      const current = await repository.get(brainId);
      current.trainingSources.push(source);
      return { brain: await repository.save(current), source, warnings: [] };
    });
    Object.defineProperty(service, "learnStructuredExperienceUnlocked", {
      configurable: true,
      value: ordinaryLearn
    });

    const first = await service.teachInitialDocumentation(brain.id);
    const retried = await service.teachInitialDocumentation(brain.id);
    const currentPack = declaredDocumentationCurriculumPack();
    expect(first).toMatchObject({ complete: true, packVersion: currentPack.version });
    expect(first.records).toHaveLength(currentPack.records.length);
    expect(first.records.every((record) => !record.duplicate)).toBe(true);
    expect(retried.records.map((record) => record.trainingSourceId)).toEqual(
      first.records.map((record) => record.trainingSourceId)
    );
    expect(retried.records.every((record) => record.duplicate)).toBe(true);
    expect(committed.size).toBe(currentPack.records.length);
    const saved = await repository.get(brain.id);
    expect(
      saved.journal?.filter((entry) =>
        entry.detail?.includes(`sha256=${first.packSha256}`)
      )
    ).toHaveLength(1);

    const tampered = structuredClone(
      declaredDocumentationCurriculumPack()
    ) as DocumentationCurriculumPack;
    tampered.records[0]!.content += "tampered";
    await expect(
      service.teachInitialDocumentation(brain.id, tampered)
    ).rejects.toThrow(/declaration is invalid/i);
    expect(committed.size).toBe(currentPack.records.length);
  });
});
