import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { afterEach, beforeEach, describe, expect, it, vi } from "vitest";
import { ModelCatalogService } from "../src/main/modelCatalogService";
import { normalizeModelCatalogScope, type ModelCatalogScope } from "../src/shared/modelCatalog";
import type { ApiTeacherModelDiscoveryResult } from "../src/shared/types";
import { APP_MODEL_CONNECTIONS_ID } from "../src/shared/externalAdvice";

const teacher: ModelCatalogScope = { owner: "teacher", provider: "openai" };
const advice = (endpoint = "http://127.0.0.1:8080/custom/v1", brainId = "owner-one", channel: "assistant" | "reviewer" = "assistant"): ModelCatalogScope =>
  ({ owner: "advice", brainId, channel, provider: "openai-compatible-local", endpoint });
const discovery = (ids: string[], requestId = "observed-a"): ApiTeacherModelDiscoveryResult => ({ format: "omni-api-teacher-model-discovery", version: 1,
  provider: "openai", requestId, sourceEndpoint: "https://api.openai.com/v1/models", discoveredAt: "2026-10-20T00:00:00Z", pageCount: 1,
  complete: true, generationCompatibilityVerified: false, models: ids.map(id => ({ provider: "openai", id })) });

// Temporary catalog files only. No instance, neural engine, provider call, or model exists here.
describe("device-private maintained saved model catalog", () => {
  let root: string, service: ModelCatalogService;
  let admitted: ReturnType<typeof vi.fn>, owner: ReturnType<typeof vi.fn>;
  beforeEach(async () => {
    root = await mkdtemp(join(tmpdir(), "omni-model-catalog-fixture-"));
    admitted = vi.fn(async () => undefined); owner = vi.fn(async () => undefined);
    service = new ModelCatalogService({ root, assertAdviceOwner: owner, admitWrite: admitted });
    await service.initialize();
  });
  afterEach(async () => { service.close(); await rm(root, { recursive: true, force: true }); });

  it("provides actual saved choices for a generic local draft endpoint without any provider call", async () => {
    expect(await service.page(advice())).toMatchObject({ entries: [], revision: 0, currentAvailabilityVerified: false });
    expect(await service.save({ scope: advice(), expectedRevision: 0, id: "private/local-inert", label: "My local server" })).toMatchObject({ revision: 1, changed: 1 });
    expect(await service.page(advice())).toMatchObject({ revision: 1, source: "device-saved-catalog", entries: [{ id: "private/local-inert", label: "My local server", savedByUser: true, observations: [] }] });
    expect(owner).toHaveBeenCalledWith("owner-one");
  });

  it("keeps provider, endpoint path/port, brain and channel catalogs separate", async () => {
    await service.save({ scope: advice(), expectedRevision: 0, id: "only-this-owner" });
    for (const scope of [advice("http://127.0.0.1:8081/custom/v1"), advice("http://127.0.0.1:8080/other/v1"),
      advice(undefined, "owner-two"), advice(undefined, "owner-one", "reviewer"), { ...advice("http://127.0.0.1:8080/v1"), provider: "ollama" } as ModelCatalogScope, teacher]) {
      expect((await service.page(scope)).entries).toEqual([]);
    }
    expect(normalizeModelCatalogScope(advice("http://localhost:8080/custom/v1/"))).toMatchObject({ endpoint: "http://localhost:8080/custom/v1" });
    expect(() => normalizeModelCatalogScope(advice("http://localhost:8080/custom/v1?key=secret"))).toThrow();
    expect(() => normalizeModelCatalogScope({ ...advice(), endpoint: "https://provider.example/v1" })).toThrow();
  });

  it("maintains app-wide connection choices without requiring any brain", async () => {
    const scope: ModelCatalogScope = { owner: "connections", channel: "assistant", provider: "lm-studio", endpoint: "http://127.0.0.1:1234/v1/" };
    const normalized = { ...scope, endpoint: "http://127.0.0.1:1234/v1" };
    owner.mockRejectedValue(new Error("No brain may be opened from app-wide settings"));
    expect(await service.page(scope)).toMatchObject({ scope: normalized, revision: 0, entries: [] });
    await service.save({ scope, expectedRevision: 0, id: "local-inert", label: "Shared model" });
    const exported = await service.export({ scope, expectedRevision: 1 });
    expect(exported).toMatchObject({ scope: normalized, models: 1, credentialsIncluded: false });
    expect(exported.contents).not.toMatch(/brainId|credential|apiKey|authorization/i);
    await service.import({ scope, expectedRevision: 1, mode: "replace", contents: exported.contents });
    expect(await service.page(scope)).toMatchObject({ revision: 2, entries: [{ id: "local-inert", label: "Shared model", origin: "imported" }] });
    await service.remove({ scope, expectedRevision: 2, id: "local-inert" });
    expect(await service.page(scope)).toMatchObject({ revision: 3, entries: [] });
    expect(owner).not.toHaveBeenCalled();
  });

  it("keeps app-wide catalogs separate from legacy brain, teacher, channel and endpoint scopes", async () => {
    const scope: ModelCatalogScope = { owner: "connections", channel: "assistant", provider: "openai-compatible-local", endpoint: "http://127.0.0.1:8080/custom/v1" };
    await service.save({ scope, expectedRevision: 0, id: "app-only" });
    for (const other of [advice(), teacher, { ...scope, channel: "reviewer" as const },
      { ...scope, endpoint: "http://127.0.0.1:8081/custom/v1" }]) expect((await service.page(other)).entries).toEqual([]);
    expect(() => normalizeModelCatalogScope({ ...scope, brainId: "not-an-app-setting" } as ModelCatalogScope)).toThrow("exact model-catalog owner");
    expect(() => normalizeModelCatalogScope({ ...scope, channel: undefined } as unknown as ModelCatalogScope)).toThrow("exact channel");
    await expect(service.save({ scope, expectedRevision: 0, id: "stale" })).rejects.toThrow("changed");
    expect((await service.page(scope)).entries.map(row => row.id)).toEqual(["app-only"]);
  });

  it("records fenced app-wide discovery without brain access or leaking observations into legacy scopes", async () => {
    const scope: ModelCatalogScope = { owner: "connections", channel: "reviewer", provider: "openai" };
    const result = { ...discovery(["app-observed"]), brainId: APP_MODEL_CONNECTIONS_ID, channel: "reviewer" as const,
      settingsRevision: 2, credentialRevision: 1 };
    owner.mockRejectedValue(new Error("No brain may be opened from app-wide discovery"));
    const guard = vi.fn(async () => undefined);
    await service.observeConnections(result, guard);
    expect(await service.page(scope)).toMatchObject({ revision: 1, total: 1, entries: [{ id: "app-observed",
      observations: [{ requestId: "observed-a", sourceEndpoint: "https://api.openai.com/v1/models" }] }] });
    expect(guard).toHaveBeenCalledOnce(); expect(owner).not.toHaveBeenCalled();
    await expect(service.observeConnections({ ...result, brainId: "brain-one" }, guard)).rejects.toThrow("installation-owned");
    await expect(service.observeConnections({ ...result, requestId: "retired", models: [{ provider: "openai", id: "must-not-save" }] },
      async () => { throw new Error("App connection changed"); })).rejects.toThrow("App connection changed");
    expect((await service.page(scope)).revision).toBe(1);
    expect((await service.page(teacher)).entries).toEqual([]);
  });

  it("retains user catalog edits across service restart", async () => {
    await service.save({ scope: teacher, expectedRevision: 0, id: "durable-inert-model" }); service.close();
    service = new ModelCatalogService({ root, assertAdviceOwner: owner, admitWrite: admitted });
    expect(await service.page(teacher)).toMatchObject({ revision: 1, entries: [{ id: "durable-inert-model", origin: "user" }] });
  });

  it("rejects stale CAS edits without changing IDs, labels or revisions", async () => {
    await service.save({ scope: teacher, expectedRevision: 0, id: "existing", label: "Original" });
    await expect(service.save({ scope: teacher, expectedRevision: 0, id: "wrong" })).rejects.toThrow("changed");
    await expect(service.remove({ scope: teacher, expectedRevision: 0, id: "existing" })).rejects.toThrow("changed");
    expect(await service.page(teacher)).toMatchObject({ revision: 1, total: 1, entries: [{ id: "existing", label: "Original" }] });
  });

  it("records successful provider observations with real source/time, not live availability", async () => {
    const guard = vi.fn(async () => undefined);
    await service.observeTeacher(discovery(["observed-model"]), guard);
    const page = await service.page(teacher);
    expect(page).toMatchObject({ currentAvailabilityVerified: false, generationCompatibilityVerified: false, total: 1,
      entries: [{ id: "observed-model", origin: "provider-observed", savedByUser: false, observations: [{ kind: "provider-observed", sourceEndpoint: "https://api.openai.com/v1/models",
        discoveredAt: "2026-10-20T00:00:00.000Z", requestId: "observed-a", generationCompatibilityVerified: false }] }] });
    expect(guard).toHaveBeenCalledOnce();
    for (let index = 1; index <= 4; index++) await service.observeTeacher(discovery(["observed-model"], `observation-${index}`), guard);
    const entry = (await service.page(teacher)).entries[0]!;
    expect(entry.observations).toHaveLength(3); expect(entry.observationsTruncated).toBe(true);
    expect(entry.observations.map(value => value.requestId)).toEqual(["observation-2", "observation-3", "observation-4"]);
  });

  it("does not overwrite or restore a label the user explicitly edited or cleared", async () => {
    await service.save({ scope: teacher, expectedRevision: 0, id: "owned-label", label: "User label" });
    await service.observeTeacher({ ...discovery(["owned-label"]), models: [{ provider: "openai", id: "owned-label", displayName: "Provider label" }] }, async () => undefined);
    expect((await service.page(teacher)).entries[0]!.label).toBe("User label");
    await service.save({ scope: teacher, expectedRevision: 2, id: "owned-label" });
    await service.observeTeacher({ ...discovery(["owned-label"], "later"), models: [{ provider: "openai", id: "owned-label", displayName: "Must not restore" }] }, async () => undefined);
    expect((await service.page(teacher)).entries[0]!.label).toBeUndefined();
  });

  it("does not commit observations after the current origin/credential guard retires", async () => {
    await expect(service.observeTeacher(discovery(["stale"]), async () => { throw new Error("Owner/credential retired"); })).rejects.toThrow("retired");
    expect(await service.page(teacher)).toMatchObject({ revision: 0, entries: [] });
    await expect(service.observeTeacher({ ...discovery(["wrong-source"]), sourceEndpoint: "https://another.example/models" }, async () => undefined)).rejects.toThrow("another source");
    expect((await service.page(teacher)).revision).toBe(0);
  });

  it("byte-admission failure preserves the whole prior catalog and CAS revision", async () => {
    await service.save({ scope: teacher, expectedRevision: 0, id: "retained" });
    admitted.mockRejectedValueOnce(new Error("Inert disk reserve pause"));
    await expect(service.observeTeacher(discovery(["new-a", "new-b"]), async () => undefined)).rejects.toThrow("reserve pause");
    expect(await service.page(teacher)).toMatchObject({ revision: 1, total: 1, entries: [{ id: "retained" }] });
  });

  it("pages and searches the full saved catalog without silently truncating IDs", async () => {
    const ids = Array.from({ length: 205 }, (_, index) => `model-${String(index).padStart(3, "0")}`);
    await service.observeTeacher(discovery(ids), async () => undefined);
    const first = await service.page(teacher), second = await service.page(teacher, { after: first.nextAfter, expectedRevision: first.revision });
    const third = await service.page(teacher, { after: second.nextAfter, expectedRevision: second.revision });
    expect(first.entries).toHaveLength(100); expect(second.entries).toHaveLength(100); expect(third.entries).toHaveLength(5);
    expect([...first.entries, ...second.entries, ...third.entries].map(row => row.id)).toEqual(ids);
    expect((await service.page(teacher, { filter: "MODEL-204" })).entries.map(row => row.id)).toEqual(["model-204"]);
    await expect(service.page({ owner: "teacher", provider: "anthropic" }, { after: first.nextAfter })).rejects.toThrow("another owner");
    await service.save({ scope: teacher, expectedRevision: first.revision, id: "more" });
    await expect(service.page(teacher, { after: first.nextAfter })).rejects.toThrow("revision");
  });

  it("editing an identifier never launders an old provider observation onto the new ID", async () => {
    await service.observeTeacher(discovery(["old-observed"]), async () => undefined);
    await service.save({ scope: teacher, expectedRevision: 1, previousId: "old-observed", id: "new-user-id", label: "Renamed" });
    expect(await service.page(teacher)).toMatchObject({ revision: 2, entries: [{ id: "new-user-id", origin: "user", observations: [] }] });
    await service.remove({ scope: teacher, expectedRevision: 2, id: "new-user-id" });
    expect(await service.page(teacher)).toMatchObject({ revision: 3, entries: [] });
  });

  it("imports/exports actual catalogs without credentials or pretending imported observations are live", async () => {
    await service.observeTeacher(discovery(["portable-observation"]), async () => undefined);
    const exported = await service.export({ scope: teacher, expectedRevision: 1 });
    expect(exported).toMatchObject({ models: 1, credentialsIncluded: false });
    expect(exported.contents).not.toMatch(/brainId|credential|apiKey|authorization/i);
    await service.import({ scope: teacher, expectedRevision: 1, mode: "replace", contents: exported.contents });
    expect(await service.page(teacher)).toMatchObject({ revision: 2, currentAvailabilityVerified: false,
      entries: [{ id: "portable-observation", origin: "imported", observations: [{ kind: "imported-observation" }] }] });
    const current = await service.page(teacher);
    for (const modified of [{ ...JSON.parse(exported.contents), provider: "anthropic" }, { ...JSON.parse(exported.contents), currentAvailabilityVerified: true },
      { ...JSON.parse(exported.contents), apiKey: "must-not-import" }]) {
      await expect(service.import({ scope: teacher, expectedRevision: 2, mode: "replace", contents: JSON.stringify(modified) })).rejects.toThrow();
      expect(await service.page(teacher)).toEqual(current);
    }
  });

  it("rejects credential-shaped IDs, unknown fields, stale import and owner loss before a mutation", async () => {
    await expect(service.save({ scope: teacher, expectedRevision: 0, id: "sk-secret_key_1234567890123456789" })).rejects.toThrow("credential");
    await expect(service.save({ scope: teacher, expectedRevision: 0, id: "inert", apiKey: "secret" } as never)).rejects.toThrow("credential-bearing");
    await service.save({ scope: advice(), expectedRevision: 0, id: "inert" });
    owner.mockRejectedValueOnce(new Error("Owner deleted"));
    await expect(service.save({ scope: advice(), expectedRevision: 1, id: "must-not-save" })).rejects.toThrow("Owner deleted");
    expect(await service.page(advice())).toMatchObject({ revision: 1, total: 1 });
    expect((await service.page(teacher)).revision).toBe(0);
  });
});
