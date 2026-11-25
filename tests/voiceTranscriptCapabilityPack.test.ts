import { expect, it } from "vitest";
import Ajv from "ajv";
import catalog from "../tools/catalog.json";
import { initialCapabilityCurriculumPacks } from "../src/main/initialCapabilityCurriculum";
import { BrainService } from "../src/main/brainService";
import type { BrainDocument } from "../src/shared/types";

it("bakes transcript-before-speaking examples through the actual Build curriculum", () => {
  const registered = catalog.tools.find(tool => tool.id === "studio.voice-transcript");
  const lesson = initialCapabilityCurriculumPacks().find(pack => pack.schemas.some(schema => schema.id === registered?.id));
  expect(lesson).toBeDefined();
  expect(lesson?.executedHostActions).toBe(false);
  const schema = lesson!.schemas.find(row => row.id === registered?.id);
  expect(schema?.actions).toEqual(["save"]);
  const valid = new Ajv().compile(schema!.actionInputSchemas!.save!);
  expect(valid({ text: "Hello.", turnId: "different-turn" })).toBe(false);
  expect(lesson!.records.filter(row => row.kind === "tool").length).toBeGreaterThan(1);
  for (const row of lesson!.records) {
    expect(row.utterance).toMatch(/before (speaking|replying aloud)/i);
    expect(row.toolId).toBe("studio.voice-transcript");
    expect(row.action).toBe("save");
    expect(valid(row.arguments)).toBe(true);
  }
});

it("makes the new tool available by default only in a raw-audio chat", () => {
  const brain = { toolPermissions: [] } as unknown as BrainDocument;
  const service = { externalToolSchemas: new Map() } as unknown as BrainService;
  const allowed = (audio: boolean) => BrainService.prototype.neuralToolSchemas.call(service, brain, audio)
    .find(schema => schema.id === "studio.voice-transcript");
  expect(allowed(false)).toBeUndefined();
  expect(allowed(true)).toMatchObject({ grant: "auto", actions: ["save"] });
  brain.toolPermissions = [{ toolId: "studio.voice-transcript", label: "Voice transcript", level: "off", updatedAt: new Date(0).toISOString() }];
  expect(allowed(true)).toBeUndefined();
});
