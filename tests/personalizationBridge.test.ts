/** IPC/metadata components only. All brain documents and lesson jobs are inert
 * data; no brain constructor, load, training, worker, or engine is invoked. */
import type { IpcMain, IpcMainInvokeEvent } from "electron";
import { webcrypto } from "node:crypto";
import { readFile } from "node:fs/promises";
import { resolve } from "node:path";
import { runInNewContext } from "node:vm";
import { build } from "esbuild";
import ts from "typescript";
import { beforeAll, describe, expect, it, vi } from "vitest";
import { registerUserProfileIpc } from "../src/main/userProfileIpc";
import { BrainRepository } from "../src/main/brainRepository";
import { withBrainWrite } from "../src/main/brainWriteCoordinator";
import { BuildInitializationCoordinator } from "../src/main/buildInitializationCoordinator";
import { IPC } from "../src/shared/ipc";
import { DEFAULT_CONFIG, type BrainDocument } from "../src/shared/types";
import type { UserProfileApi } from "../src/shared/userProfile";

const id = "inert-personalization-brain";
const status = { personalized: true, revision: 4, hasFacts: true, shouldPrompt: true };
const started = { state: "started" as const, revision: 4, jobId: "inert-lesson-job" };

function ipcFixture(available = true) {
  const handlers = new Map<string, (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown>();
  const ipc = { handle: (channel: string, handler: (event: IpcMainInvokeEvent, ...args: unknown[]) => unknown) => handlers.set(channel, handler),
    removeHandler: (channel: string) => { handlers.delete(channel); } } as Pick<IpcMain, "handle" | "removeHandler">;
  const service = { get: vi.fn(async () => ({ revision: 0, fields: {} })), save: vi.fn(), clear: vi.fn() };
  const personalization = { check: vi.fn(async () => status), start: vi.fn(async () => started) };
  const selectAiExports = vi.fn(async () => ({ text: "Historical context", sourceNames: ["ChatGPT.zip", "Claude.zip"],
    archiveCount: 2, conversationCount: 3, messageCount: 10, skippedFileCount: 2 }));
  const trust = vi.fn(), event = { sender: { id: 17 } } as IpcMainInvokeEvent;
  const dispose = registerUserProfileIpc({ ipc, service, requireTrustedSender: trust,
    selectAiExports, ...(available ? { personalization } : {}) });
  return { handlers, service, personalization, selectAiExports, trust, event, dispose };
}

function deferred() {
  let release!: () => void;
  const promise = new Promise<void>(resolvePromise => { release = resolvePromise; });
  return { promise, release };
}

let preload: string;
beforeAll(async () => {
  const bundled = await build({ entryPoints: [resolve("src/preload/index.ts")], bundle: true, write: false,
    platform: "browser", format: "cjs", target: "es2022", external: ["electron"], metafile: true, logLevel: "silent" });
  const external = Object.values(bundled.metafile!.outputs).flatMap(output => output.imports.filter(value => value.external).map(value => value.path));
  expect([...new Set(external)]).toEqual(["electron"]);
  preload = bundled.outputFiles![0]!.text;
});

function sandbox(isMainFrame: boolean, fixture = ipcFixture()) {
  const exposed: Record<string, unknown> = {};
  const invoke = vi.fn(async (channel: string, ...args: unknown[]) => fixture.handlers.get(channel)!(fixture.event, ...args));
  const electron = { contextBridge: { exposeInMainWorld: (name: string, api: unknown) => { exposed[name] = api; } },
    ipcRenderer: { invoke, on: vi.fn(), removeListener: vi.fn(), send: vi.fn() }, webUtils: { getPathForFile: vi.fn(() => "") } };
  const geolocation = { watchPosition: vi.fn(), clearWatch: vi.fn() };
  const requireModule = vi.fn((name: string) => { if (name !== "electron") throw new Error("Unexpected sandbox import"); return electron; });
  runInNewContext(preload, { require: requireModule, process: { isMainFrame, argv: [] }, crypto: webcrypto,
    navigator: { geolocation }, window: { addEventListener: vi.fn() },
    console: { error: vi.fn(), warn: vi.fn() } }, { filename: "personalization-preload.cjs", timeout: 1000 });
  return { api: exposed.omni as { userProfile: UserProfileApi } | undefined, exposed, invoke, requireModule, fixture, geolocation };
}

describe("explicit trusted personalization bridge", () => {
  it("rejects untrusted senders before either status metadata or explicit lesson effects", () => {
    const f = ipcFixture();
    f.trust.mockImplementation(() => { throw new Error("untrusted renderer"); });
    for (const channel of [IPC.userProfile.checkPersonalization, IPC.userProfile.personalize])
      expect(() => f.handlers.get(channel)!(f.event, id)).toThrow("untrusted renderer");
    expect(f.personalization.check).not.toHaveBeenCalled(); expect(f.personalization.start).not.toHaveBeenCalled();
    expect(f.service.get).not.toHaveBeenCalled(); expect(f.service.save).not.toHaveBeenCalled(); expect(f.service.clear).not.toHaveBeenCalled();
    f.dispose(); expect(f.handlers.size).toBe(0);
  });

  it("requires exactly one safe string identity and never coerces a renderer object into authority", () => {
    const f = ipcFixture(), toString = vi.fn(() => id);
    const invalid = [[], [id, "extra"], [undefined], [null], [false], [5], [{}], [{ toString }], [[id]], [""],
      ["../brain"], ["brain/other"], ["brain\\other"], [" spaced"], ["brain\n"], ["brain\0"], ["🌌"], ["x".repeat(129)]];
    for (const channel of [IPC.userProfile.checkPersonalization, IPC.userProfile.personalize])
      for (const args of invalid) expect(() => f.handlers.get(channel)!(f.event, ...args)).toThrow(/one valid brain identity/);
    expect(toString).not.toHaveBeenCalled();
    expect(f.personalization.check).not.toHaveBeenCalled(); expect(f.personalization.start).not.toHaveBeenCalled();
    f.dispose();
  });

  it("keeps a status check separate from the explicit lesson and fails closed without its backend", async () => {
    const f = ipcFixture();
    await expect(f.handlers.get(IPC.userProfile.checkPersonalization)!(f.event, id)).resolves.toBe(status);
    expect(f.personalization.check).toHaveBeenCalledExactlyOnceWith(id);
    expect(f.personalization.start).not.toHaveBeenCalled();
    await expect(f.handlers.get(IPC.userProfile.personalize)!(f.event, id)).resolves.toBe(started);
    expect(f.personalization.start).toHaveBeenCalledExactlyOnceWith(id);
    expect(f.service.get).not.toHaveBeenCalled(); expect(f.service.save).not.toHaveBeenCalled(); expect(f.service.clear).not.toHaveBeenCalled();
    f.dispose();
    const missing = ipcFixture(false);
    for (const channel of [IPC.userProfile.checkPersonalization, IPC.userProfile.personalize])
      expect(() => missing.handlers.get(channel)!(missing.event, id)).toThrow(/requires the current desktop app/);
    expect(missing.personalization.check).not.toHaveBeenCalled(); expect(missing.personalization.start).not.toHaveBeenCalled();
    missing.dispose();
  });

  it("executes the shipped preload with identity-only calls, no eager lesson and no subframe API", async () => {
    const value = sandbox(true);
    expect(value.requireModule.mock.calls).toEqual([["electron"]]);
    expect(value.invoke).not.toHaveBeenCalled();
    expect(value.geolocation.watchPosition).not.toHaveBeenCalled();
    await expect(value.api!.userProfile.checkPersonalization!(id)).resolves.toEqual(status);
    expect(value.fixture.personalization.start).not.toHaveBeenCalled();
    await expect(value.api!.userProfile.personalize!(id)).resolves.toEqual(started);
    expect(value.invoke.mock.calls).toEqual([[IPC.userProfile.checkPersonalization, id], [IPC.userProfile.personalize, id]]);
    for (const key of ["require", "ipcRenderer", "contextBridge", "process", "fs"])
      expect(Object.hasOwn(value.api!, key)).toBe(false);
    const subframe = sandbox(false);
    expect(subframe.exposed).toEqual({}); expect(subframe.invoke).not.toHaveBeenCalled();
    expect(subframe.fixture.personalization.start).not.toHaveBeenCalled();
    value.fixture.dispose(); subframe.fixture.dispose();
  });
  it("executes AI export import through the real preload without renderer file paths, save or learning", async () => {
    const value = sandbox(true);
    await expect(value.api!.userProfile.importAiExports!()).resolves.toMatchObject({
      kind: "imported", sourceNames: ["ChatGPT.zip", "Claude.zip"], conversationCount: 3
    });
    expect(value.invoke.mock.calls).toEqual([[IPC.userProfile.importAiExports]]);
    expect(value.fixture.selectAiExports).toHaveBeenCalledExactlyOnceWith();
    expect(value.fixture.service.save).not.toHaveBeenCalled(); expect(value.fixture.personalization.start).not.toHaveBeenCalled();
    value.fixture.dispose();
  });
});

function mockRepository() {
  // No constructor, filesystem catalog or neural inventory is created.
  const repository = Object.create(BrainRepository.prototype) as BrainRepository;
  let current = { id, config: { ...DEFAULT_CONFIG, name: "Before", personalized: false },
    messages: [{ id: "kept-chat", role: "human", createdAt: "2026-11-08T00:00:00Z", content: "Existing conversation" }],
    counters: { plasticityEvents: 99, inferenceCount: 7, consolidationCycles: 0 } } as unknown as BrainDocument;
  const get = vi.fn(async () => current);
  const update = vi.fn(async (_id: string, config: BrainDocument["config"]) => { current = { ...current, config }; return current; });
  Object.assign(repository, { get, updateConfigUnlocked: update });
  return { repository, get, update, current: () => current, replace: (value: BrainDocument) => { current = value; } };
}

describe("personalization flag is a latest-config writer merge", () => {
  it("waits behind an existing writer and preserves its newer configuration, chat and counters", async () => {
    const f = mockRepository(), gate = deferred(), entered = deferred();
    const prior = withBrainWrite(f.repository, id, async () => {
      entered.release(); await gate.promise;
      f.replace({ ...f.current(), config: { ...f.current().config, name: "Concurrent latest", contextWindowTokens: 8192 },
        messages: [{ id: "newer-message", role: "human", createdAt: "2026-11-08T00:00:01Z", content: "Newer saved conversation" }] });
    });
    await entered.promise;
    const marking = f.repository.markPersonalized(id);
    await Promise.resolve();
    expect(f.get).not.toHaveBeenCalled(); expect(f.update).not.toHaveBeenCalled();
    gate.release(); await prior;
    const result = await marking;
    expect(result.config).toMatchObject({ name: "Concurrent latest", contextWindowTokens: 8192, personalized: true });
    expect(result.messages).toEqual([{ id: "newer-message", role: "human", createdAt: "2026-11-08T00:00:01Z", content: "Newer saved conversation" }]);
    expect(result.counters).toEqual({ plasticityEvents: 99, inferenceCount: 7, consolidationCycles: 0 });
    expect(f.update).toHaveBeenCalledOnce(); expect(f.get).toHaveBeenCalledExactlyOnceWith(id);
  });

  it("is idempotent for concurrent opt-ins and does not mutate its source document on a failed write", async () => {
    const f = mockRepository(), original = f.current();
    Object.freeze(original.config);
    f.update.mockRejectedValueOnce(new Error("inert metadata write refused"));
    await expect(f.repository.markPersonalized(id)).rejects.toThrow("inert metadata write refused");
    expect(f.current()).toBe(original); expect(original.config.personalized).toBe(false);
    f.update.mockClear();
    const [first, second] = await Promise.all([f.repository.markPersonalized(id), f.repository.markPersonalized(id)]);
    expect(first.config.personalized).toBe(true); expect(second).toBe(first);
    expect(f.update).toHaveBeenCalledOnce();
  });
});

function completionFixture() {
  const phases: string[] = [];
  const record = vi.fn(async (_brainId: string, _selectionId: string) => { phases.push("baseline"); });
  const repository = { get: vi.fn(async () => ({ id, readiness: { state: "initializing" } })),
    completeInitialization: vi.fn(async () => { phases.push("ready"); return { id, readiness: { state: "ready" } }; }) };
  const service = { teachInitialDocumentation: vi.fn(async () => { phases.push("documentation"); }),
    teachInitialCapabilities: vi.fn(async () => { phases.push("capabilities"); }) };
  const tasks = [{ kind: "selection", selectionId: "private-frozen-selection", state: "complete" }, { kind: "web", state: "complete" }];
  const plans = { get: vi.fn(async () => ({ phase: "initial-learning", tasks })), remove: vi.fn(async () => { phases.push("remove-plan"); }) };
  const jobs = { completeInitialization: vi.fn(() => { phases.push("ready-job"); }) };
  const personalized = { retire: vi.fn(async () => { phases.push("retire-source"); }) };
  const selections = { delete: vi.fn(async () => { phases.push("delete-selection"); }) };
  // Execute the real completion method against inert dependency objects only.
  const coordinator = Object.assign(Object.create(BuildInitializationCoordinator.prototype), {
    repository, service, jobs, selections, plans, personalized, recordPersonalizedInitial: record
  }) as BuildInitializationCoordinator;
  return { coordinator, phases, record, repository, service, tasks, plans, jobs, personalized, selections };
}

describe("initial profile baseline precedes ready state and source retirement", () => {
  it("waits for the baseline after successful initial lessons, then marks ready before cleanup", async () => {
    const f = completionFixture(), gate = deferred(), entered = deferred();
    f.record.mockImplementation(async () => { f.phases.push("baseline"); entered.release(); await gate.promise; });
    const completing = f.coordinator.complete(id);
    await entered.promise;
    expect(f.phases).toEqual(["documentation", "capabilities", "baseline"]);
    expect(f.repository.completeInitialization).not.toHaveBeenCalled(); expect(f.personalized.retire).not.toHaveBeenCalled();
    expect(f.plans.remove).not.toHaveBeenCalled(); expect(f.selections.delete).not.toHaveBeenCalled();
    gate.release();
    await expect(completing).resolves.toMatchObject({ readiness: { state: "ready" } });
    expect(f.record).toHaveBeenCalledExactlyOnceWith(id, "private-frozen-selection");
    expect(f.phases.indexOf("baseline")).toBeLessThan(f.phases.indexOf("ready"));
    expect(f.phases.indexOf("ready")).toBeLessThan(f.phases.indexOf("retire-source"));
  });

  it("keeps baseline failures recoverable without readiness or frozen-source retirement", async () => {
    const f = completionFixture();
    f.record.mockRejectedValueOnce(new Error("inert baseline commit refused"));
    await expect(f.coordinator.complete(id)).rejects.toThrow("inert baseline commit refused");
    expect(f.repository.completeInitialization).not.toHaveBeenCalled(); expect(f.jobs.completeInitialization).not.toHaveBeenCalled();
    expect(f.personalized.retire).not.toHaveBeenCalled(); expect(f.selections.delete).not.toHaveBeenCalled(); expect(f.plans.remove).not.toHaveBeenCalled();
    await expect(f.coordinator.complete(id)).resolves.toMatchObject({ readiness: { state: "ready" } });
    expect(f.repository.completeInitialization).toHaveBeenCalledOnce();
  });

  it("does not record or clean up a profile baseline if initial learning is incomplete or fails", async () => {
    const incomplete = completionFixture(); incomplete.tasks[0]!.state = "pending";
    await expect(incomplete.coordinator.complete(id)).rejects.toThrow(/still running or requires retry/);
    expect(incomplete.service.teachInitialDocumentation).not.toHaveBeenCalled(); expect(incomplete.record).not.toHaveBeenCalled();
    const failed = completionFixture(); failed.service.teachInitialCapabilities.mockRejectedValueOnce(new Error("inert lesson failed"));
    await expect(failed.coordinator.complete(id)).rejects.toThrow("inert lesson failed");
    expect(failed.record).not.toHaveBeenCalled(); expect(failed.repository.completeInitialization).not.toHaveBeenCalled();
    expect(failed.personalized.retire).not.toHaveBeenCalled();
  });
});

describe("shipped startup personalization joins", () => {
  it("connects the existing private profile/resources to IPC and verifies managed initial material before recording", async () => {
    const source = await readFile(resolve("src/main/index.ts"), "utf8");
    const tree = ts.createSourceFile("index.ts", source, ts.ScriptTarget.Latest, true);
    const creations: ts.NewExpression[] = [], calls: ts.CallExpression[] = [];
    function visit(node: ts.Node): void {
      if (ts.isNewExpression(node)) creations.push(node);
      if (ts.isCallExpression(node)) calls.push(node);
      ts.forEachChild(node, visit);
    }
    visit(tree);
    const personalization = creations.filter(value => value.expression.getText(tree) === "BrainPersonalizationService");
    expect(personalization).toHaveLength(1);
    const options = personalization[0]!.arguments![0]!.getText(tree);
    expect(options).toMatch(/repository,\s*service,\s*jobs/);
    expect(options).toContain("materials: personalizedBuildMaterials");
    expect(options).toContain('statePath: join(app.getPath("userData"), "brain-personalization.json")');
    expect(options).toContain("resources: userProfileResources");
    const bridge = calls.filter(value => value.expression.getText(tree) === "registerUserProfileIpc");
    expect(bridge).toHaveLength(1); expect(bridge[0]!.arguments[0]!.getText(tree)).toContain("personalization: brainPersonalization");
    const coordinator = creations.find(value => value.expression.getText(tree) === "BuildInitializationCoordinator")!;
    expect(coordinator.arguments).toHaveLength(7);
    const material = { selectionId: "private-frozen-selection", revision: 4, privateFixture: "never sent through IPC" };
    const managed = vi.fn(() => true), verified = vi.fn(async () => ({ material })), record = vi.fn(async () => undefined);
    const expression = ts.transpileModule(`(${coordinator.arguments![6]!.getText(tree)})`,
      { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText;
    const callback = runInNewContext(expression, { personalizedBuildMaterials: { isManagedSelection: managed, verifiedSource: verified },
      brainPersonalization: { recordInitial: record } }, { timeout: 1000 }) as (brainId: string, selectionId: string) => Promise<void>;
    await callback(id, material.selectionId);
    expect(verified).toHaveBeenCalledExactlyOnceWith(material.selectionId, id);
    expect(record).toHaveBeenCalledExactlyOnceWith(id, material);
    verified.mockClear(); record.mockClear(); managed.mockReturnValue(false);
    await callback(id, "ordinary-user-selection");
    expect(verified).not.toHaveBeenCalled(); expect(record).not.toHaveBeenCalled();
    managed.mockReturnValue(true); verified.mockRejectedValueOnce(new Error("inert source ownership mismatch"));
    await expect(callback(id, material.selectionId)).rejects.toThrow("inert source ownership mismatch");
    expect(record).not.toHaveBeenCalled();
  });
});
