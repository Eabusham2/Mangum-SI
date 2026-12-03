/** Scalar/prototype and extracted-handler contracts only. No BrainService,
 * BrainRepository or engine is constructed; Create stops at preflight.
 */
import { readFile } from "node:fs/promises";
import { join } from "node:path";
import ts from "typescript";
import { describe, expect, it, vi } from "vitest";
import { BrainService } from "../src/main/brainService";
import { DEFAULT_CONFIG, type CreateBrainRequest, type WorkingMemoryPlanRequest, type WorkingMemoryResourcePlan } from "../src/shared/types";
import { personalizedBuildChoice, INITIAL_WEB_CRAWL_RESERVE_BYTES } from "../src/shared/buildLearningMaterial";
import { requireWorkingMemoryPlanRequest } from "../src/main/resourcePlanRequest";
import { builderResourcePlanRequestKey } from "../src/renderer/src/builderArchitecture";

const STOP = "fixture stops before any brain persistence or engine request";
const ipcFile = ts.createSourceFile("ipc.ts", await readFile(join(process.cwd(), "src/main/ipc.ts"), "utf8"), ts.ScriptTarget.Latest, true);
const brainFile = ts.createSourceFile("brainService.ts", await readFile(join(process.cwd(), "src/main/brainService.ts"), "utf8"), ts.ScriptTarget.Latest, true);
function find<T extends ts.Node>(root: ts.Node, predicate: (node: ts.Node) => node is T): T {
  let result: T | undefined;
  const visit = (node: ts.Node) => { if (result) return; if (predicate(node)) result = node; else ts.forEachChild(node, visit); };
  visit(root); if (!result) throw new Error("Current production wiring was not found"); return result;
}
function evaluate(expression: string, symbols: Record<string, unknown>): (...args: any[]) => Promise<any> {
  const compiled = ts.transpileModule(`(${expression})`, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.ESNext } }).outputText;
  return Function(...Object.keys(symbols), `return ${compiled}`)(...Object.values(symbols));
}
function ipcHandler(channel: string, symbols: Record<string, unknown>) {
  const call = find(ipcFile, (node): node is ts.CallExpression => ts.isCallExpression(node) && node.expression.getText(ipcFile) === "handle"
    && node.arguments[0]?.getText(ipcFile) === channel);
  return evaluate(call.arguments[1]!.getText(ipcFile), symbols);
}
function plannerHarness() {
  const estimate = vi.fn(async () => ({ bytes: 73, revision: 7, sha256: "a".repeat(64) }));
  const plan = vi.fn(async (_request: WorkingMemoryPlanRequest, _options?: unknown) => ({ allowed: false, blockers: [STOP] } as WorkingMemoryResourcePlan));
  const repository = { get: vi.fn(), create: vi.fn(() => { throw new Error("No brain may be created in this suite"); }) };
  const host = { repository, engine: { independentBrainWorkers: false }, resourcePlanner: { plan }, personalizedBuildMaterials: { estimate }, requireRuntimeAdmissionOpen: vi.fn(),
    buildPersistenceAttempts: new WeakSet(), sharedResources: { requireSynchronized: vi.fn() } } as unknown as BrainService;
  return { host, estimate, plan, repository };
}

describe("current personalized Build host wiring without brain execution", () => {
  it("keeps omitted/off planner choices unpersonalized without consulting saved user facts", async () => {
    for (const flag of [undefined, false]) {
      const f = plannerHarness(), request: WorkingMemoryPlanRequest = { mode: "auto", trainingSourceBytes: 100, ...(flag === undefined ? {} : { personalized: flag }) };
      const result = await BrainService.prototype.planWorkingMemory.call(f.host, request, { hardwareTier: "micro" });
      expect(f.estimate).not.toHaveBeenCalled(); expect(f.repository.get).not.toHaveBeenCalled(); expect(f.repository.create).not.toHaveBeenCalled();
      expect(f.plan.mock.calls[0]?.[0].trainingSourceBytes).toBe(100);
      if (flag === false) expect(result.personalization).toEqual({ enabled: false, sourceBytes: 0 });
    }
  });
  it("adds authoritative facts bytes to each fresh scalar preview once without mutating its caller's base estimate", async () => {
    const f = plannerHarness(), request: WorkingMemoryPlanRequest = { mode: "auto", personalized: true, trainingSourceBytes: 100 };
    for (let index = 0; index < 2; index++) {
      const result = await BrainService.prototype.planWorkingMemory.call(f.host, request, { hardwareTier: "micro" });
      expect(result.personalization).toEqual({ enabled: true, sourceBytes: 73, profileRevision: 7 });
    }
    expect(f.plan.mock.calls.map(([value]) => value.trainingSourceBytes)).toEqual([173, 173]);
    expect(request.trainingSourceBytes).toBe(100); expect(f.repository.create).not.toHaveBeenCalled();
  });
  it("uses one consistent default-false choice, retains it through IPC validation and invalidates stale UI plan keys", () => {
    expect(personalizedBuildChoice({})).toBe(false);
    for (const flag of [false, true]) {
      expect(personalizedBuildChoice({ personalized: flag, config: { personalized: flag }, workingMemory: { personalized: flag } })).toBe(flag);
      expect(requireWorkingMemoryPlanRequest({ mode: "auto", personalized: flag }).personalized).toBe(flag);
    }
    expect(() => personalizedBuildChoice({ personalized: true, config: { personalized: false } })).toThrow(/consistent/);
    expect(() => personalizedBuildChoice({ workingMemory: { personalized: "false" } })).toThrow(/consistent/);
    expect(builderResourcePlanRequestKey({ mode: "auto", personalized: false })).not.toBe(builderResourcePlanRequestKey({ mode: "auto", personalized: true }));
  });
  it("uses the frozen prepared selection inventory in Create, not a second profile read or renderer total", async () => {
    const f = plannerHarness(), material = { selectionId: "personalized-fixture", bytes: 333, revision: 2, sha256: "b".repeat(64) };
    const validatePrepared = vi.fn(async () => material), selectedSourceBytes = vi.fn(async () => 1333);
    Object.assign(f.host, { personalizedBuildMaterials: { validatePrepared, selectedSourceBytes,
      estimate: vi.fn(() => { throw new Error("Create must not fetch new facts after staging"); }) } });
    const request: CreateBrainRequest = { config: { ...DEFAULT_CONFIG, personalized: true }, personalized: true, hardwareTier: "micro",
      workingMemory: { mode: "auto", personalized: true, trainingSourceBytes: 9_999_999 },
      initialResources: [{ kind: "selection", selectionId: "ordinary" }, { kind: "selection", selectionId: material.selectionId }, { kind: "web", url: "https://example.invalid" }] };
    await expect(BrainService.prototype.create.call(f.host, request)).rejects.toThrow(STOP);
    expect(validatePrepared).toHaveBeenCalledExactlyOnceWith({ personalized: true, initialResources: request.initialResources });
    expect(selectedSourceBytes).toHaveBeenCalledExactlyOnceWith(request.initialResources);
    expect(f.plan.mock.calls[0]?.[0].trainingSourceBytes).toBe(1333 + INITIAL_WEB_CRAWL_RESERVE_BYTES);
    expect(f.repository.create).not.toHaveBeenCalled();
  });
  it("stages exactly one fresh private selection at Main IPC and retires it if pre-persistence work fails", async () => {
    let prepared: CreateBrainRequest | undefined;
    const material = { selectionId: "personalized-fixture", bytes: 333, revision: 2, sha256: "b".repeat(64) };
    const materials = { validatePrepared: vi.fn(async () => null), stage: vi.fn(async () => material), retire: vi.fn(async () => undefined) };
    const initialization = { create: vi.fn(async (value: CreateBrainRequest) => { prepared = value; throw new Error(STOP); }) };
    const service = { requireRuntimeAdmissionOpen: vi.fn(), hasBuildPersistenceStarted: vi.fn(() => false) };
    const buildSelections = { isMobileSelection: vi.fn(async () => false), get: vi.fn(async () => ({ state: "selected" })) };
    const request: CreateBrainRequest = { config: { ...DEFAULT_CONFIG, personalized: true }, personalized: true,
      initialResources: [{ kind: "selection", selectionId: "ordinary" }] };
    const handler = ipcHandler("IPC.brain.create", { service, dependencies: { personalizedBuildMaterials: materials, buildSelections },
      buildSelections, initialization, isRecord: (value: unknown) => Boolean(value && typeof value === "object" && !Array.isArray(value)),
      personalizedBuildChoice, senderWindow: () => ({ isDestroyed: () => true }) });
    await expect(handler({}, request)).rejects.toThrow(STOP);
    expect(materials.validatePrepared).toHaveBeenCalledExactlyOnceWith({ personalized: false, initialResources: request.initialResources });
    expect(materials.stage).toHaveBeenCalledExactlyOnceWith(true);
    expect(prepared?.initialResources).toEqual([{ kind: "selection", selectionId: "ordinary" }, { kind: "selection", selectionId: material.selectionId }]);
    expect(prepared?.config.personalized).toBe(true); expect(prepared?.personalized).toBe(true);
    expect(request.initialResources).toHaveLength(1); expect(materials.retire).toHaveBeenCalledExactlyOnceWith(material.selectionId);
    expect(JSON.stringify(prepared)).not.toContain("sha256");
  });
  it("hides managed facts from ordinary selection listing, discard and direct ingestion routes", async () => {
    const privateId = "personalized-fixture", ordinary = { id: "ordinary", bytes: 123 }, privateSelection = { id: privateId, bytes: 333 };
    const dependencies = { personalizedBuildMaterials: { isManagedSelection: (id: string) => id.startsWith("personalized-") } };
    const buildSelections = { list: vi.fn(async () => [ordinary, privateSelection]), delete: vi.fn(), get: vi.fn(), claim: vi.fn() };
    const jobs = { startBuildResource: vi.fn() }, symbols = { dependencies, buildSelections, jobs,
      requireId: (value: string) => value, isRecord: (value: unknown) => Boolean(value && typeof value === "object"), requireNewLearningRequestPolicy: vi.fn() };
    expect(await ipcHandler("IPC.data.listBuildResources", symbols)()).toEqual([ordinary]);
    await expect(ipcHandler("IPC.data.discardBuildResource", symbols)({}, privateId)).rejects.toThrow(/private personalized/i);
    await expect(ipcHandler("IPC.data.startBuildResource", symbols)({}, { brainId: "not-a-real-brain", selectionId: privateId })).rejects.toThrow(/owned initial-learning Build/);
    expect(buildSelections.delete).not.toHaveBeenCalled(); expect(buildSelections.get).not.toHaveBeenCalled(); expect(jobs.startBuildResource).not.toHaveBeenCalled();
  });
  it("forces only initial user.info Off for an unpersonalized Full Authority choice, using the actual policy block", async () => {
    const method = find(brainFile, (node): node is ts.MethodDeclaration => ts.isMethodDeclaration(node) && node.name.getText(brainFile) === "create"
      && ts.isClassDeclaration(node.parent) && node.parent.name?.text === "BrainService");
    const policy = method.body!.statements.find(node => ts.isIfStatement(node)
      && node.expression.getText(brainFile).replace(/\s/g, "") === "request.initialToolPermissions||!personalized");
    if (!policy) throw new Error("Current initial-permission decision was not found");
    const setToolPermission = vi.fn(async () => undefined), host = { setToolPermission, repository: { get: vi.fn(async () => ({ id: "metadata-only" })) } };
    const apply = evaluate(`async function(request, personalized, brain) { ${policy.getText(brainFile)}; return brain; }`, {
      canonicalToolPermissionId: (value: string) => value, normalizeToolId: (value: string) => value, randomUUID: () => "fixture-request"
    });
    const request = { initialToolPermissions: [{ toolId: "user.info", level: "full" }, { toolId: "files", level: "full" }] };
    await apply.call(host, request, false, { id: "metadata-only" });
    expect(setToolPermission.mock.calls.map(call => call.slice(0, 3))).toEqual([["metadata-only", "user.info", "off"], ["metadata-only", "files", "full"]]);
    setToolPermission.mockClear(); await apply.call(host, request, true, { id: "metadata-only" });
    expect(setToolPermission.mock.calls.map(call => call.slice(0, 3))).toContainEqual(["metadata-only", "user.info", "full"]);
  });
});
