import { readFileSync } from "node:fs";
import { mkdir, mkdtemp, realpath, rm, symlink, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { runInNewContext } from "node:vm";
import ts from "typescript";
import { describe, expect, it, vi } from "vitest";
import * as shutdown from "../src/main/learningShutdown";

const main = readFileSync(resolve(process.cwd(), "src/main/index.ts"), "utf8");

function failedFoundation() {
  return { id: "never-born", readiness: { state: "failed" as const, startedAt: "2026-12-04T00:00:00Z",
    failure: { phase: "foundation" as const, message: "cache parent missing", failedAt: "2026-12-04T00:00:01Z", retryable: true as const },
    recovery: { foundation: { origin: "ground-up" as const, hardwareTier: "ultra-workstation" as const, modalities: [] }, resources: [] } },
    provenance: { originKind: "ground-up" as const }, lineage: { rootId: "never-born", generation: 0 },
    counters: { plasticityEvents: 0, inferenceCount: 0, consolidationCycles: 0 }, concepts: {}, synapses: {},
    ideas: [], workingMemory: [], messages: [], traces: [], trainingSources: [],
    liquidState: { values: [0, 0], timeConstants: [.25, .3], lastUpdatedAt: "2026-12-04T00:00:00Z" } };
}

describe("never-born failed foundation shutdown", () => {
  it("skips native status only after proving an idle failed foundation has no checkpoint authority", async () => {
    const directory = await realpath(await mkdtemp(join(tmpdir(), "omni-unborn-quit-")));
    try {
      await mkdir(join(directory, "engine/state/live-substrate-cache/session"), { recursive: true });
      const closeLearning = vi.fn(async () => undefined), stopWorker = vi.fn(async () => undefined);
      await shutdown.checkpointLearningBeforeQuit({ owners: async () => [{ id: "never-born" }],
        status: async () => { throw new Error("native execution metadata is not a regular file"); },
        unload: async () => { throw new Error("must not unload a nonexistent native owner"); }, isLearning: () => false,
        canSkipNeverBornFoundation: () => shutdown.neverBornFailedFoundationCanSkipShutdown(failedFoundation(), directory, () => false),
        closeLearning, stopWorker });
      expect(closeLearning).toHaveBeenCalledOnce(); expect(stopWorker).toHaveBeenCalledOnce();
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  it("allows a legacy failed foundation with no recovery seed only with the same empty-state absence proof", async () => {
    const directory = await realpath(await mkdtemp(join(tmpdir(), "omni-unborn-legacy-")));
    try {
      const brain = failedFoundation(); Reflect.deleteProperty(brain.readiness, "recovery");
      expect(await shutdown.neverBornFailedFoundationCanSkipShutdown(brain, directory, () => false)).toBe(true);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  it("preserves constructor-created ledgers without requiring a nonexistent native checkpoint on quit", async () => {
    const directory = await realpath(await mkdtemp(join(tmpdir(), "omni-unborn-ledgers-")));
    try {
      await mkdir(join(directory, "engine/state/live-substrate-cache/session"), { recursive: true });
      const files = ["conversation.sqlite3", "events.sqlite3", "events.sqlite3-wal", "events.sqlite3-shm",
        "state/replay.sqlite3", "state/replay.sqlite3-wal", "state/replay.sqlite3-shm",
        "state/working-memory.sqlite3", "state/working-memory.sqlite3-wal", "state/working-memory.sqlite3-shm"];
      for (const name of files) await writeFile(join(directory, "engine", name), "retained setup diagnostic");
      await shutdown.checkpointLearningBeforeQuit({ owners: async () => [{ id: "never-born" }],
        status: async () => { throw new Error("native execution metadata is not a regular file"); },
        unload: async () => { throw new Error("a failed inactive setup has no native checkpoint to unload"); },
        isLearning: () => false,
        canSkipNeverBornFoundation: () => shutdown.neverBornFailedFoundationCanSkipShutdown(failedFoundation(), directory, () => false),
        closeLearning: async () => undefined, stopWorker: async () => undefined });
      for (const name of files) expect(readFileSync(join(directory, "engine", name), "utf8")).toBe("retained setup diagnostic");
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  it.each(["link", "directory"])("does not accept a %s in place of a constructor-created ledger", async kind => {
    const directory = await realpath(await mkdtemp(join(tmpdir(), "omni-unborn-ledger-kind-")));
    try {
      await mkdir(join(directory, "engine"));
      const path = join(directory, "engine/events.sqlite3");
      if (kind === "directory") await mkdir(path);
      else { await writeFile(join(directory, "outside"), "outside"); await symlink(join(directory, "outside"), path); }
      expect(await shutdown.neverBornFailedFoundationCanSkipShutdown(failedFoundation(), directory, () => false)).toBe(false);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  it.each(["replay.sqlite3", "working-memory.sqlite3"])("does not follow a linked state/%s ledger", async name => {
    const directory = await realpath(await mkdtemp(join(tmpdir(), "omni-unborn-state-link-")));
    try {
      await mkdir(join(directory, "engine/state"), { recursive: true });
      await writeFile(join(directory, "outside"), "outside");
      await symlink(join(directory, "outside"), join(directory, "engine/state", name));
      expect(await shutdown.neverBornFailedFoundationCanSkipShutdown(failedFoundation(), directory, () => false)).toBe(false);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  it.each(["ready", "initial-learning", "learned", "merged", "conversation", "activity", "bad-origin"])("does not bypass native safety for %s metadata", async kind => {
    const directory = await realpath(await mkdtemp(join(tmpdir(), "omni-unborn-reject-")));
    try {
      const brain = failedFoundation();
      if (kind === "ready") Object.assign(brain.readiness, { state: "ready" });
      if (kind === "initial-learning") Object.assign(brain.readiness.failure, { phase: "initial-learning" });
      if (kind === "learned") brain.counters.plasticityEvents = 1;
      if (kind === "merged") Object.assign(brain.provenance, { originKind: "merged-native" });
      if (kind === "conversation") Object.assign(brain, { conversation: { totalEntries: 1 } });
      if (kind === "activity") Object.assign(brain, { activity: { learnedRecords: 1 } });
      if (kind === "bad-origin") Object.assign(brain.readiness.recovery.foundation, { origin: "imported" });
      expect(await shutdown.neverBornFailedFoundationCanSkipShutdown(brain, directory, () => false)).toBe(false);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  it.each(["engine/brain.json", "engine/core.safetensors", "engine/.execution/active.json", "engine/state/CURRENT"])("retains saved-work safety when %s exists", async path => {
    const directory = await realpath(await mkdtemp(join(tmpdir(), "omni-unborn-authority-")));
    try {
      const target = join(directory, path);
      await mkdir(resolve(target, ".."), { recursive: true }); await writeFile(target, "unvalidated saved data");
      expect(await shutdown.neverBornFailedFoundationCanSkipShutdown(failedFoundation(), directory, () => false)).toBe(false);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  it("does not follow linked engine directories or skip an owner that acquires work during inspection", async () => {
    const directory = await realpath(await mkdtemp(join(tmpdir(), "omni-unborn-race-")));
    try {
      await mkdir(join(directory, "outside")); await symlink(join(directory, "outside"), join(directory, "engine"), "dir");
      expect(await shutdown.neverBornFailedFoundationCanSkipShutdown(failedFoundation(), directory, () => false)).toBe(false);
      await rm(join(directory, "engine"));
      let checks = 0;
      expect(await shutdown.neverBornFailedFoundationCanSkipShutdown(failedFoundation(), directory, () => ++checks > 1)).toBe(false);
      expect(await shutdown.neverBornFailedFoundationCanSkipShutdown(failedFoundation(), directory, () => true)).toBe(false);
    } finally { await rm(directory, { recursive: true, force: true }); }
  });

  it("propagates normal native metadata failures instead of treating an error message as an absent checkpoint", async () => {
    const stopWorker = vi.fn(async () => undefined);
    await expect(shutdown.checkpointLearningBeforeQuit({ owners: async () => [{ id: "saved" }],
      status: async () => { throw new Error("native execution metadata is not a regular file"); },
      unload: async () => { throw new Error("unreachable"); }, isLearning: () => false,
      canSkipNeverBornFoundation: async () => false, closeLearning: async () => undefined, stopWorker }))
      .rejects.toThrow("native execution metadata is not a regular file");
    expect(stopWorker).not.toHaveBeenCalled();
  });
});

describe("desktop shutdown IPC lifecycle", () => {
  it("awaits storage cleanup before runtime teardown and reopens admission if quit is held", () => {
    const beforeQuit = main.slice(main.indexOf('app.on("before-quit"'));
    const storage = beforeQuit.indexOf("await storageOperationRuntime?.cancelAllAndWait()");
    expect(storage).toBeGreaterThan(0);
    expect(storage).toBeLessThan(beforeQuit.indexOf("await clockRuntime?.checkpointBeforeQuit()"));
    expect(storage).toBeLessThan(beforeQuit.indexOf("await checkpointLearningBeforeQuit("));
    expect(beforeQuit).toContain("storageOperationRuntime?.resumeAdmissions()");
    const optional = beforeQuit.indexOf("await idleCognition?.cancelActive()");
    expect(optional).toBeGreaterThan(beforeQuit.indexOf("idleCognition?.stop()"));
    expect(optional).toBeLessThan(beforeQuit.indexOf("await clockRuntime?.checkpointBeforeQuit()"));
    expect(beforeQuit).toContain("idleCognition?.start()");
    expect(beforeQuit.indexOf("await pluginBackendRuntime?.close()")).toBeGreaterThan(beforeQuit.indexOf("await checkpointLearningBeforeQuit("));
    expect(beforeQuit.indexOf("engine?.setTrustedBackendRequestProvider(undefined)")).toBeGreaterThan(beforeQuit.indexOf("await checkpointLearningBeforeQuit("));
    expect(main).toContain("storageOperations: storageOperationRuntime");
  });

  it.each([true, false])("retires a destroyed window from its captured identity without reading destroyed webContents (current=%s)", current => {
    const source = ts.createSourceFile("index.ts", main, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);
    let listener: ts.ArrowFunction | undefined;
    let captured: ts.VariableDeclaration | undefined;
    const visit = (node: ts.Node): void => {
      if (ts.isVariableDeclaration(node) && node.name.getText(source) === "studioWebContentsId") captured = node;
      if (ts.isCallExpression(node) && node.expression.getText(source) === "window.on"
        && ts.isStringLiteral(node.arguments[0]!) && node.arguments[0]!.text === "closed"
        && ts.isArrowFunction(node.arguments[1]!)) listener = node.arguments[1] as ts.ArrowFunction;
      ts.forEachChild(node, visit);
    };
    visit(source);
    expect(captured?.initializer?.getText(source)).toBe("window.webContents.id");
    expect(listener).toBeDefined();
    const resetOwner = vi.fn(); let destroyedReads = 0;
    const window = { get webContents(): never { destroyedReads += 1; throw new TypeError("Object has been destroyed"); } };
    const scope = { window, mainWindow: window as unknown, studioWebContentsId: 41,
      trustedStudioWebContentsId: current ? 41 : 99, touchBarController: { resetOwner } };
    const compiled = ts.transpileModule(`(${listener!.getText(source)})`, {
      compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None }
    }).outputText;
    expect(() => runInNewContext(compiled, scope)()).not.toThrow();
    expect(destroyedReads).toBe(0);
    expect(scope.trustedStudioWebContentsId).toBe(current ? undefined : 99);
    expect(scope.mainWindow).toBeUndefined();
    expect(resetOwner).toHaveBeenCalledTimes(1);
  });

  it("keeps renderer IPC handlers alive through asynchronous before-quit cleanup", () => {
    const beforeQuit = main.indexOf('app.on("before-quit"');
    const willQuit = main.indexOf('app.on("will-quit"');
    expect(beforeQuit).toBeGreaterThan(0);
    expect(willQuit).toBeGreaterThan(0);
    expect(willQuit).toBeLessThan(beforeQuit);

    const beforeQuitBody = main.slice(beforeQuit, main.indexOf("\n  });", beforeQuit));
    const willQuitBody = main.slice(willQuit, main.indexOf("\n  });", willQuit));
    expect(beforeQuitBody).not.toContain("disposeIpc?.()");
    expect(willQuitBody).toContain("disposeIpc?.()");
    expect(willQuitBody).toContain("disposeIpc = undefined");
  });
});
