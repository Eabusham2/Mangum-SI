import { mkdtemp, mkdir, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import { UserQuestionService, validateUserQuestionRecord } from "../src/main/userQuestions";
import { UserQuestionDelivery } from "../src/main/userQuestionDelivery";
import type { UserQuestionRequest } from "../src/shared/userQuestions";

const fixtures: Array<{ directory: string; services: UserQuestionService[] }> = [];
afterEach(async () => {
  for (const fixture of fixtures.splice(0)) {
    for (const service of fixture.services) service.close();
    await rm(fixture.directory, { recursive: true, force: true });
  }
});
async function fixture() {
  const directory = await mkdtemp(join(tmpdir(), "omni-unlearning-host-consent-component-"));
  await mkdir(join(directory, "owner")); let now = Date.parse("2026-11-09T00:00:00.000Z");
  const services: UserQuestionService[] = [], make = () => {
    const service = new UserQuestionService({ brainDirectory: id => join(directory, id), now: () => now }); services.push(service); return service;
  };
  fixtures.push({ directory, services });
  const request: UserQuestionRequest = { brainId: "owner", requestId: "specific-unlearning-operation", prompt: "Clean chat too?",
    detail: "Yes replaces matching spans and this operation's request-to-cleanup suffix with counted cleanup markers.",
    mode: "single", options: [{ id: "yes", label: "Yes" }, { id: "no", label: "No" }], allowOther: false,
    source: { kind: "host", turnId: "actual-request-turn", actionId: "actual-operation" } };
  return { directory, make, service: make(), request, advance: (milliseconds: number) => { now += milliseconds; } };
}

describe("trusted host Clean chat too consent (synthetic question files only)", () => {
  it("never assumes Yes through timeout preferences, policy changes or restart", async () => {
    const f = await fixture(); await f.service.setPreferences({ brainId: "owner", timeoutEnabled: true, timeoutSeconds: 1 });
    const question = await f.service.requestExplicitChoice(f.request);
    expect(question).toMatchObject({ explicitResponseRequired: true, deliveryPolicy: "native-unlearning-consent", status: "pending", timeout: { enabled: false } });
    expect(question.timeout.deadlineAt).toBeUndefined(); expect(question.timeout.assumption).toBeUndefined();
    f.advance(24 * 60 * 60 * 1000); f.service.close(); const restarted = f.make();
    await restarted.setPreferences({ brainId: "owner", timeoutEnabled: false, timeoutSeconds: 10 });
    await restarted.setPreferences({ brainId: "owner", timeoutEnabled: true, timeoutSeconds: 2 });
    expect(await restarted.get("owner", question.id)).toMatchObject({ status: "pending", timeout: { enabled: false } });
    const saved = JSON.parse(await readFile(join(f.directory, "owner", "questions", "records", `${question.id}.json`), "utf8"));
    expect(() => validateUserQuestionRecord({ ...saved, timeout: { ...saved.timeout, enabled: true,
      deadlineAt: "2026-11-09T00:00:01.000Z", assumption: { optionIds: ["yes"] } } }, "owner")).toThrow("cannot be inferred");
  });

  it("accepts the exact actual user choice without neural result ingestion", async () => {
    const f = await fixture(), sink = { queueCompletedToolExecution: vi.fn(async () => undefined) };
    const delivery = new UserQuestionDelivery(f.service, sink, error => { throw error; });
    const question = await f.service.requestExplicitChoice(f.request), waiting = f.service.waitForResolution("owner", question.id);
    await expect(f.service.respond({ brainId: "owner", questionId: question.id, response: { text: "yes" } })).rejects.toThrow("listed options");
    const response = await f.service.respond({ brainId: "owner", questionId: question.id, response: { optionIds: ["yes"] } });
    expect(response.resolution).toMatchObject({ source: "user", response: { optionIds: ["yes"] }, permissionsGranted: false });
    expect((await waiting).status).toBe("answered"); await delivery.settle("owner");
    expect(sink.queueCompletedToolExecution).not.toHaveBeenCalled(); expect((await f.service.get("owner", question.id)).deliveredAt).toBeDefined(); delivery.close();
  });

  it("cannot enable private consent semantics through a generated ordinary question", async () => {
    const f = await fixture(); await f.service.setPreferences({ brainId: "owner", timeoutEnabled: true, timeoutSeconds: 1 });
    const generated = await f.service.request({ ...f.request, explicitResponseRequired: true, deliveryPolicy: "native-unlearning-consent" } as UserQuestionRequest);
    expect(generated.explicitResponseRequired).toBeUndefined(); expect(generated.deliveryPolicy).toBeUndefined(); expect(generated.timeout.enabled).toBe(true);
    await expect(f.service.requestExplicitChoice({ ...f.request, requestId: "untrusted-source", source: { kind: "brain" } })).rejects.toThrow("host-only");
  });

  it("preserves cancellation without pretending the user authorized cleanup", async () => {
    const f = await fixture(), question = await f.service.requestExplicitChoice(f.request);
    const result = await f.service.cancel("owner", question.id, "Operation stopped");
    expect(result).toMatchObject({ status: "cancelled", resolution: { source: "cancellation" } }); expect(result.resolution?.response).toBeUndefined();
  });
});
