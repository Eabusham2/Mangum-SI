/** Actual registry/FS/SQLite/private executor/fork/Core controls. Child inference,
 * fork-copy and process/RSS inventory are controlled fixture boundaries. Real
 * statfs/free-memory/heap and SQLite quotas; explicit test-only 1GiB disk floor.
 * No model constructors or physical-capacity/whole-app acceptance claim. */
import { mkdtemp, mkdir, readFile, readdir, realpath, rename, rm, stat, statfs, writeFile } from "node:fs/promises";
import { existsSync } from "node:fs";
import { dirname, join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, describe, expect, it, vi } from "vitest";
import { AgentParentObservationSource, AgentParentOutputScope } from "../src/main/agentOutputTransfer";
import { AgentParentOperationSource } from "../src/main/agentOperationJournal";
import { chatOutputCustodyFor } from "../src/main/chatOutputCustody";
import { retryNonDesktopChatOutputCleanup } from "../src/main/chatOutputNonDesktop";
import { AgentParentObservationStorageLease, requireAgentParentObservationStorageLease,
  AgentParentOperationStorageLease, requireAgentParentOperationStorageLease,
  AgentParentOutputEpochCarry, requireAgentParentOutputEpochCarry, HostReceiveRamLease, SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { agentOutputFixture } from "./fixtures/agentOutput";
import { chatHash } from "./fixtures/chatOutputReceive";

const io = vi.hoisted(() => ({
  beforeWrite: undefined as ((path: string, chunk: Uint8Array) => void) | undefined,
  beforeOperationWrite: undefined as ((path: string, chunk: Uint8Array) => void) | undefined,
  partialWrite: false, lostLinkAck: false, partialOperationWrite: false, lostOperationLinkAck: false
}));
vi.mock("node:fs/promises", async original => {
  const actual = await original<typeof import("node:fs/promises")>();
  return { ...actual,
    open: async (...args: Parameters<typeof actual.open>) => {
      const handle = await actual.open(...args), path = String(args[0]);
      const observation = path.includes("/agent-observations/"), operation = path.includes("/agent-operations/");
      if ((observation || operation) && /\/\.pending-[^/]+\.(jsonl|json|utf8)$/.test(path)) {
        const write = handle.write.bind(handle);
        handle.write = (async (chunk: Uint8Array, offset: number, length: number, position: number) => {
          (observation ? io.beforeWrite : io.beforeOperationWrite)?.(path, chunk.subarray(offset, offset + length));
          if ((observation ? io.partialWrite : io.partialOperationWrite) && length >= 16) {
            if (observation) io.partialWrite = false; else io.partialOperationWrite = false;
            await write(chunk, offset, 8, position);
            throw Object.assign(new Error("controlled write ACK lost after eight actual bytes"), { code: "EIO" });
          }
          return write(chunk, offset, length, position);
        }) as typeof handle.write;
      }
      return handle;
    },
    link: async (...args: Parameters<typeof actual.link>) => {
      await actual.link(...args);
      if (io.lostLinkAck && String(args[0]).includes("/agent-observations/")) {
        io.lostLinkAck = false;
        throw Object.assign(new Error("controlled link ACK lost after actual immutable name publication"), { code: "EIO" });
      }
      if (io.lostOperationLinkAck && String(args[0]).includes("/agent-operations/")) {
        io.lostOperationLinkAck = false;
        throw Object.assign(new Error("controlled operation link ACK lost after actual immutable name publication"), { code: "EIO" });
      }
    }
  };
});

describe("new reviewed agent RAM carry issuer controls", () => {
  it("cannot issue a carry or an accepted row from Scope/epoch-shaped data", async () => {
    const f = await fixture(), scope = Object.create(AgentParentOutputScope.prototype) as AgentParentOutputScope;
    expect(() => f.registry.prepareAgentParentOutputEpochCarry(scope, {} as never)).toThrow(/privately issued parent scope/);
    expect(() => new AgentParentOutputEpochCarry({}, f.registry, scope, {} as never, {} as never,
      {} as never, {} as never)).toThrow(/actual registry issuer/);
    const forged = Object.create(AgentParentOutputEpochCarry.prototype) as AgentParentOutputEpochCarry;
    expect(() => requireAgentParentOutputEpochCarry(forged, scope, {} as never)).toThrow(/private registry issuer/);
    const database = (f.registry as unknown as { database: { prepare(sql: string): { get(): { n: number } } } }).database;
    expect(database.prepare("SELECT COUNT(*) AS n FROM active_runtime_ram").get().n).toBe(0);
  });
});
vi.mock("../src/main/diskSpace", async original => {
  const actual = await original<typeof import("../src/main/diskSpace")>();
  return { ...actual, adaptiveDiskReserve: () => 1024 ** 3,
    requireDiskWrite: async (path: string, components: Parameters<typeof actual.requireDiskWrite>[1]) => {
      const measurement = await actual.readDiskSpace(path), originalReport = actual.calculateDiskSpaceReport({ ...measurement, components });
      const remaining = originalReport.projectedRemainingBytes, report = { ...originalReport, mandatoryReserveBytes: 1024 ** 3,
        projectedAboveReserveBytes: Math.max(0, remaining - 1024 ** 3), paused: remaining <= 1024 ** 3 };
      if (report.paused) throw new actual.DiskReservePauseError(report);
      return report;
    }
  };
});

const fixtures: Array<{ root: string; registry: SharedResourceRegistry }> = [];
const transfers: Awaited<ReturnType<typeof agentOutputFixture>>[] = [];
let failedOperationProgress: { stage: string; fixture?: Transfer; refusals: string[]; heldAt?: string } | undefined;
afterEach(async () => {
  if (failedOperationProgress && failedOperationProgress.stage !== "done") {
    const progress = failedOperationProgress, f = progress.fixture;
    process.stderr.write(`Operation storage diagnostic: ${JSON.stringify({ stage: progress.stage, refusals: progress.refusals,
      heldAt: progress.heldAt, childSends: f?.childSend.mock.calls.length, forks: f?.fork.mock.calls.length,
      activity: f?.p.registry.hostReceiveMeasurementActivity("brain"),
      rows: f?.p.db.prepare("SELECT token,owner,kind,bytes,state,path,held FROM leases ORDER BY kind,token LIMIT 32").all() })}\n`);
  }
  failedOperationProgress = undefined;
  io.beforeWrite = undefined; io.beforeOperationWrite = undefined; io.partialWrite = false; io.lostLinkAck = false;
  io.partialOperationWrite = false; io.lostOperationLinkAck = false;
  for (const f of transfers.splice(0).reverse()) await f.close();
  vi.restoreAllMocks();
  for (const f of fixtures.splice(0).reverse()) { f.registry.close(); await rm(f.root, { recursive: true, force: true }); }
});
async function fixture() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-agent-observation-storage-")));
  const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined);
  const result = { root, registry }; fixtures.push(result); return result;
}
async function transfer(options?: Parameters<typeof agentOutputFixture>[0]) {
  const f = await agentOutputFixture(options); transfers.push(f); return f;
}
type Transfer = Awaited<ReturnType<typeof transfer>>;
const realReserve = SharedResourceRegistry.prototype.reserveAgentParentObservationStorage;
const realOperationReserve = SharedResourceRegistry.prototype.reserveAgentParentOperationStorage;
function observeReserve(f: Transfer, operation: (source: AgentParentObservationSource,
  reserve: () => Promise<AgentParentObservationStorageLease>) => Promise<AgentParentObservationStorageLease>) {
  vi.spyOn(f.p.registry, "reserveAgentParentObservationStorage").mockImplementation(async source => {
    if (!f.sources.includes(source)) f.sources.push(source);
    return operation(source, () => realReserve.call(f.p.registry, source));
  });
}
function spillRows(f: Transfer) {
  return f.p.db.prepare("SELECT token,bytes,state,path,identity,held FROM leases WHERE session LIKE 'main-agent-observation:%' ORDER BY token").all();
}
function observeOperationReserve(f: Transfer, operation: (source: AgentParentOperationSource,
  reserve: () => Promise<AgentParentOperationStorageLease>) => Promise<AgentParentOperationStorageLease>) {
  vi.spyOn(f.p.registry, "reserveAgentParentOperationStorage").mockImplementation(async source => {
    if (!f.operationSources.includes(source)) f.operationSources.push(source);
    return operation(source, () => realOperationReserve.call(f.p.registry, source));
  });
}
function operationRows(f: Transfer) {
  return f.p.db.prepare("SELECT token,bytes,state,path,identity,held FROM leases WHERE session LIKE 'main-agent-operation:%' ORDER BY token").all();
}
async function reviewStoragePool(f: Transfer, bytes: number) {
  const saved = await f.service.repository.get("brain", false);
  const reviewed = await f.service.repository.save({ ...saved, config: { ...saved.config, storagePoolMode: "manual", storagePoolBytes: bytes } });
  expect(reviewed.config.storagePoolBytes).toBe(bytes);
  f.p.registry.observeSaved("brain", reviewed.config.storagePoolBytes); f.p.registry.requireSynchronized();
}
/** One finite real-holder retry for a recoverable strict-clock refusal. The
 * original participant stays in production's private retirement set; never
 * create a second participant, fabricate a sample or weaken the Registry. */
async function finishWithRetainedFreshSampleRetry(f: Transfer) {
  const core = chatOutputCustodyFor(f.parentResult); expect(core).toBeDefined();
  try { await f.finish(); }
  catch (error) {
    if (!(error instanceof Error) || error.message !== "Host receive allocation needs a newer actual Main-inclusive sample.") throw error;
    expect(error).toMatchObject({ recoverable: true, retirementOwner: expect.any(HostReceiveRamLease) });
    await retryNonDesktopChatOutputCleanup("brain", core);
  }
}

describe("typed parent-agent observation storage", () => {
  it("refuses plain and prototype-forged source authority before opening a read or changing the actual registry/files", async () => {
    const f = await fixture(), before = await readdir(f.root), read = vi.fn(), binding = vi.fn();
    const plain = { registry: f.registry, openRead: read, binding };
    const forged = Object.assign(Object.create(AgentParentObservationSource.prototype), plain) as AgentParentObservationSource;
    for (const value of [plain, forged])
      await expect(f.registry.reserveAgentParentObservationStorage(value as unknown as AgentParentObservationSource)).rejects.toThrow(/privately issued registry\/source pair/);
    expect(read).not.toHaveBeenCalled(); expect(binding).not.toHaveBeenCalled();
    expect(await readdir(f.root)).toEqual(before);
    const database = (f.registry as unknown as { database: { prepare(sql: string): { get(): { n: number } } } }).database;
    expect(database.prepare("SELECT COUNT(*) AS n FROM owners").get().n).toBe(0);
    expect(database.prepare("SELECT COUNT(*) AS n FROM sqlite_master WHERE name='host_agent_observations'").get().n).toBe(0);
  });

  it("cannot issue a storage or closed-publication grant from constructor arguments/callbacks", async () => {
    const f = await fixture(), operation = vi.fn();
    expect(() => new AgentParentObservationStorageLease({}, {} as AgentParentObservationSource,
      join(f.root, "not-a-source.jsonl"), f.registry, operation, operation, operation, operation))
      .toThrow(/private registry issuer/);
    expect(operation).not.toHaveBeenCalled();
    const fake = Object.create(AgentParentObservationStorageLease.prototype) as AgentParentObservationStorageLease;
    expect(() => fake.requireClosedPublication({} as AgentParentObservationSource)).toThrow(/closed publication acknowledgement/);
    expect(() => requireAgentParentObservationStorageLease(fake, {} as AgentParentObservationSource)).toThrow(/private source\/cleanup owner/);
  });
});

describe("new separately typed parent-agent operation storage", () => {
  it("refuses operation-shaped data and forged private sources without borrowing or creating storage authority", async () => {
    const f = await fixture(), before = await readdir(f.root), read = vi.fn(), binding = vi.fn();
    const plain = { scope: { environment: { registry: f.registry } }, openRead: read, binding };
    const forged = Object.assign(Object.create(AgentParentOperationSource.prototype), plain) as AgentParentOperationSource;
    for (const value of [plain, forged]) {
      await expect(f.registry.reserveAgentParentOperationStorage(value as AgentParentOperationSource)).rejects.toThrow(/actual private Scope-issued source/);
      await expect(f.registry.reserveAgentParentObservationStorage(value as unknown as AgentParentObservationSource)).rejects.toThrow(/privately issued registry\/source pair/);
    }
    expect(read).not.toHaveBeenCalled(); expect(binding).not.toHaveBeenCalled();
    expect(await readdir(f.root)).toEqual(before);
    const database = (f.registry as unknown as { database: { prepare(sql: string): { get(): { n: number } } } }).database;
    expect(database.prepare("SELECT COUNT(*) AS n FROM owners").get().n).toBe(0);
    expect(database.prepare("SELECT COUNT(*) AS n FROM sqlite_master WHERE name IN ('host_agent_observations','host_agent_operations')").get().n).toBe(0);
  });

  it("cannot forge an operation lease or convert an observation-shaped receipt into operation publication custody", async () => {
    const f = await fixture(), operation = vi.fn();
    expect(() => new AgentParentOperationStorageLease({}, {} as AgentParentOperationSource,
      join(f.root, "not-an-operation.json"), f.registry, operation, operation, operation, operation)).toThrow(/private registry issuer/);
    expect(operation).not.toHaveBeenCalled();
    const fake = Object.create(AgentParentOperationStorageLease.prototype) as AgentParentOperationStorageLease;
    expect(() => fake.requireClosedPublication({} as AgentParentOperationSource)).toThrow(/closed publication acknowledgement/);
    expect(() => requireAgentParentOperationStorageLease(fake, {} as AgentParentOperationSource)).toThrow(/private source\/cleanup owner/);
    const packet = Object.create(AgentParentObservationStorageLease.prototype) as AgentParentObservationStorageLease;
    expect(() => requireAgentParentOperationStorageLease(packet, {} as AgentParentOperationSource)).toThrow(/private source\/cleanup owner/);
    expect(() => requireAgentParentObservationStorageLease(fake, {} as AgentParentObservationSource)).toThrow(/private source\/cleanup owner/);
  });
});

describe("new actual parent-agent operation quota/file/cleanup controls", () => {
  it("admits bounded actual operation bytes under a separate source/index and retains file charges after the closed ACK", async () => {
    const objective = " €𐐀\n".repeat(16384), f = await transfer({ objective });
    const owners = new Map<AgentParentOperationSource, AgentParentOperationStorageLease>(); let writes = 0;
    io.beforeOperationWrite = (path, chunk) => {
      const row = operationRows(f).find(value => value.path === path);
      expect(row).toMatchObject({ state: "pending", identity: null });
      expect(Number(row!.bytes)).toBeGreaterThan(chunk.byteLength); expect(chunk.byteLength).toBeLessThanOrEqual(65536); writes++;
    };
    observeOperationReserve(f, async (source, reserve) => {
      const binding = source.binding(f.p.registry);
      if (binding.kind === "objective" || binding.kind === "request") {
        expect(f.fork).not.toHaveBeenCalled(); expect(f.childSend).not.toHaveBeenCalled();
      }
      await expect(f.p.registry.reserveAgentParentObservationStorage(source as unknown as AgentParentObservationSource))
        .rejects.toThrow(/privately issued registry\/source pair/);
      const owner = await reserve(); owner.requirePublished(source);
      expect(() => requireAgentParentObservationStorageLease(owner, {} as AgentParentObservationSource)).toThrow(/private source\/cleanup owner/);
      owners.set(source, owner); return owner;
    });
    await f.run(); io.beforeOperationWrite = undefined;
    expect(owners.size).toBe(4); expect(writes).toBeGreaterThan(4);
    const kinds = new Set<string>();
    for (const [source, owner] of owners) {
      const binding = source.binding(f.p.registry), body = await readFile(owner.path), info = await stat(owner.path); kinds.add(binding.kind);
      expect(body.length).toBe(binding.bytes); expect(chatHash(body)).toBe(binding.sha256);
      expect(binding.operationId).toBe(binding.parentExecutionId); expect(owner.path).toBe(join(binding.parentDirectory, "engine", binding.relativePath));
      const row = operationRows(f).find(value => value.path === owner.path)!;
      expect(row).toMatchObject({ state: "allocated", bytes: 0, held: 0 });
      const index = f.p.db.prepare("SELECT source_sha,ordinal,identity,path,binding_json FROM host_agent_operations WHERE owner=? AND parent_execution=? AND kind=? AND ordinal=?")
        .get(binding.parentBrainId, binding.parentExecutionId, binding.kind, binding.ordinal ?? -1)!;
      expect(index).toMatchObject({ source_sha: binding.sha256, ordinal: binding.ordinal ?? -1, identity: row.identity, path: owner.path });
      expect(JSON.parse(String(index.binding_json))).toEqual(binding);
      const file = f.p.db.prepare("SELECT bytes,physical FROM files WHERE identity=?").get(row.identity!)!;
      expect(Number(file.bytes)).toBeGreaterThanOrEqual(Math.max(info.size, info.blocks * 512));
      expect(Number(file.physical)).toBe(info.blocks * 512); owner.requireClosedPublication(source);
      if (binding.kind === "objective") expect(body.toString("utf8")).toBe(objective);
      else expect(JSON.parse(body.toString("utf8")).operationId).toBe(binding.operationId);
    }
    expect(kinds).toEqual(new Set(["objective", "request", "dispatch-intent", "packet-reference"]));
    expect(spillRows(f)).toHaveLength(1); expect(f.p.db.prepare("SELECT COUNT(*) AS n FROM host_agent_observations").get()!.n).toBe(1);
    const charges = f.p.db.prepare("SELECT identity,bytes,physical,path FROM files ORDER BY identity").all();
    await f.finish(); expect(f.p.db.prepare("SELECT identity,bytes,physical,path FROM files ORDER BY identity").all()).toEqual(charges);
    for (const [source, owner] of owners) owner.requireClosedPublication(source);
    expect(f.childSend).toHaveBeenCalledOnce(); expect(f.fork).toHaveBeenCalledOnce();
  });

  it("refuses the first operation at its real reviewed pool before any fork then retries the exact owner only after durable review", async () => {
    const f = await transfer(); let refused = false, original!: AgentParentOperationStorageLease;
    observeOperationReserve(f, async (source, reserve) => {
      const binding = source.binding(f.p.registry);
      if (binding.kind !== "objective") return reserve();
      await reviewStoragePool(f, 1);
      try { await reserve(); throw new Error("the actual one-byte pool must refuse the first operation"); }
      catch (error) {
        expect(error).toMatchObject({ message: expect.stringMatching(/reviewed app-data pool ceiling/), agentOperationStoragePending: true });
        const owner = (error as { storageOwner?: unknown }).storageOwner;
        requireAgentParentOperationStorageLease(owner, source); original = owner;
        expect(operationRows(f)).toHaveLength(0); expect(spillRows(f)).toHaveLength(0);
        expect(existsSync(owner.path)).toBe(false); expect(f.fork).not.toHaveBeenCalled(); expect(f.childSend).not.toHaveBeenCalled(); refused = true;
      }
      await reviewStoragePool(f, 1024 ** 3);
      const current = await reserve(); expect(current).toBe(original); return current;
    });
    await f.run(); expect(refused).toBe(true); original.requireClosedPublication(f.operationSources[0]!);
    expect(operationRows(f)).toHaveLength(4); await finishWithRetainedFreshSampleRetry(f);
    expect(f.fork).toHaveBeenCalledOnce(); expect(f.childSend).toHaveBeenCalledOnce();
  });

  it.each(["partial-write", "lost-link-ack"] as const)("retains genuine first-operation custody for %s without permitting a fork or erasing uncertain publication", async fault => {
    const progress = { stage: "fixture", refusals: [] as string[], fixture: undefined as Transfer | undefined, heldAt: undefined as string | undefined };
    if (fault === "partial-write") failedOperationProgress = progress;
    const f = await transfer({ objective: "unchanged Unicode €𐐀 objective" }); progress.fixture = f;
    let refused = false, originalToken = "";
    const pending = AgentParentOutputScope.prototype.pending;
    if (fault === "partial-write") {
      vi.spyOn(AgentParentOutputScope.prototype, "pending").mockImplementation(function(this: AgentParentOutputScope, error) {
        if (progress.refusals.length < 8) progress.refusals.push(error instanceof Error ? error.message : "non-error");
        return pending.call(this, error);
      });
      f.actions.on("stream", event => { if (event.type === "chat-output-recovery" && event.state === "held") progress.heldAt = progress.stage; });
    }
    observeOperationReserve(f, async (source, reserve) => {
      const kind = source.binding(f.p.registry).kind; progress.stage = `reserve-${kind}`;
      if (kind !== "objective") { const owner = await reserve(); progress.stage = `published-${kind}`; return owner; }
      if (fault === "partial-write") io.partialOperationWrite = true; else io.lostOperationLinkAck = true;
      try { await reserve(); throw new Error("the injected actual first-operation IO must fail once"); }
      catch (error) {
        expect(error).toMatchObject({ message: expect.stringMatching(/controlled .* ACK lost/), agentOperationStoragePending: true });
        const owner = (error as { storageOwner?: unknown }).storageOwner;
        requireAgentParentOperationStorageLease(owner, source);
        const pending = operationRows(f); expect(pending).toHaveLength(1); originalToken = String(pending[0]!.token);
        expect(pending[0]!.state).toBe("pending"); expect(f.fork).not.toHaveBeenCalled(); expect(f.childSend).not.toHaveBeenCalled();
        if (fault === "partial-write") expect((await stat(String(pending[0]!.path))).size).toBe(8);
        else {
          const published = await readFile(owner.path);
          await expect(owner.retireFailedCopy()).rejects.toThrow(/uncertain final publication/);
          expect(await readFile(owner.path)).toEqual(published); expect(operationRows(f)[0]!.token).toBe(originalToken);
        }
        refused = true; progress.stage = "retry-original-objective";
        const retry = await reserve(); progress.stage = "published-original-objective"; expect(retry).toBe(owner); return retry;
      }
    });
    progress.stage = "run"; await f.run(); progress.stage = "run-settled"; expect(refused).toBe(true);
    expect(operationRows(f).find(row => row.token === originalToken)).toMatchObject({ state: "allocated", bytes: 0, held: 0 });
    progress.stage = "finish";
    if (fault === "partial-write") await finishWithRetainedFreshSampleRetry(f); else await f.finish();
    expect(f.fork).toHaveBeenCalledOnce(); expect(f.childSend).toHaveBeenCalledOnce();
    progress.stage = "done";
  });

  it("preserves a foreign operation destination and retires only the actual failed private copy before new admission", async () => {
    const f = await transfer(); let discarded!: AgentParentOperationStorageLease, published!: AgentParentOperationStorageLease, preserved = "";
    observeOperationReserve(f, async (source, reserve) => {
      const binding = source.binding(f.p.registry); if (binding.kind !== "objective") return reserve();
      const destination = join(binding.parentDirectory, "engine", binding.relativePath);
      await mkdir(dirname(destination), { recursive: true }); const foreign = Buffer.alloc(binding.bytes, 120);
      await writeFile(destination, foreign, { flag: "wx" });
      try { await reserve(); throw new Error("the real foreign operation bytes must refuse"); }
      catch (error) {
        expect(error).toMatchObject({ message: expect.stringMatching(/actual file bytes differ/), agentOperationStoragePending: true });
        const owner = (error as { storageOwner?: unknown }).storageOwner;
        requireAgentParentOperationStorageLease(owner, source); discarded = owner;
        await owner.retireFailedCopy(); expect(await readFile(destination)).toEqual(foreign);
        expect(operationRows(f)).toHaveLength(0); expect(f.fork).not.toHaveBeenCalled(); expect(f.childSend).not.toHaveBeenCalled();
        expect(() => owner.requireClosedPublication(source)).toThrow(/closed publication acknowledgement/);
        preserved = destination + ".foreign-kept"; await rename(destination, preserved);
        published = await reserve(); expect(published).not.toBe(discarded); return published;
      }
    });
    await f.run(); expect((await readFile(preserved)).every(value => value === 120)).toBe(true);
    expect(await readFile(published.path)).not.toEqual(await readFile(preserved)); published.requireClosedPublication(f.operationSources[0]!);
    await f.finish(); expect(f.childSend).toHaveBeenCalledOnce();
  });
});

describe("new actual terminal-Scope RAM carry component", () => {
  it("carries only actual held rows while retaining original source epoch, bytes, disk identity and closed receipt", async () => {
    const f = await transfer(), result = await f.run();
    expect(result.actionEvents?.[0]?.execution?.state, JSON.stringify(result.actionEvents?.[0]?.execution)).toBe("complete");
    const scope = f.scopes[0]!, source = f.sources[0]!, binding = source.binding(f.p.registry);
    const path = join(binding.parentDirectory, "engine", binding.relativePath), body = await readFile(path);
    const diskBefore = spillRows(f), rowsBefore = f.p.db.prepare("SELECT token,bytes,state,pid,session FROM leases WHERE kind='ram' ORDER BY token").all();
    const previous = await f.p.expectation.prepareReviewedBudgetIncrease();
    const carry = f.p.registry.prepareAgentParentOutputEpochCarry(scope, f.p.expectation);
    scope.stageEpochCarry(carry);
    expect(() => carry.acceptedSelection(f.p.registry, scope, f.p.expectation)).toThrow(/actual accepted Host selection/);
    const selection = f.p.registry.selectActiveRuntime("brain", 1024 ** 3, 9 * 1024 ** 3);
    f.p.expectation.acceptReviewedBudgetEpoch(previous, selection.epoch);
    scope.acceptEpochCarry(carry);
    expect(scope.environment.runtimeEpoch).toBe(selection.epoch);
    expect(source.binding(f.p.registry)).toBe(binding);
    expect(binding.parentRuntimeEpoch).toBe(previous);
    expect(await readFile(path)).toEqual(body); expect(chatHash(body)).toBe(binding.sha256);
    expect(spillRows(f)).toEqual(diskBefore);
    expect(f.p.db.prepare("SELECT token,bytes,state,pid,session FROM leases WHERE kind='ram' ORDER BY token").all()).toEqual(rowsBefore);
    expect(f.childSend).toHaveBeenCalledOnce(); expect(f.fork).toHaveBeenCalledOnce();
    await f.finish();
  });
});

describe("new actual parent-agent spool quota/file/cleanup controls", () => {
  it("holds a genuine pending promise before every bounded write and retains actual inode charge after the closed publication", async () => {
    const f = await transfer({ text: " \n€𐐀\t".repeat(16384) }); let writes = 0;
    io.beforeWrite = (path, chunk) => {
      const rows = spillRows(f); expect(rows).toHaveLength(1);
      expect(rows[0]).toMatchObject({ state: "pending", path, identity: null });
      expect(Number(rows[0]!.bytes)).toBeGreaterThan(chunk.byteLength);
      expect(chunk.byteLength).toBeLessThanOrEqual(65536); writes++;
    };
    let owner!: AgentParentObservationStorageLease;
    observeReserve(f, async (_source, reserve) => { owner = await reserve(); return owner; });
    await f.run(); io.beforeWrite = undefined;
    expect(writes).toBeGreaterThan(1); expect(f.sources).toHaveLength(1);
    const source = f.sources[0]!, binding = source.binding(f.p.registry), body = await readFile(owner.path), info = await stat(owner.path);
    expect(body.byteLength).toBe(binding.bytes); expect(chatHash(body)).toBe(binding.sha256);
    expect(JSON.parse(body.toString()).projection.response).toBe(" \n€𐐀\t".repeat(16384));
    const lease = spillRows(f)[0]!; expect(lease).toMatchObject({ state: "allocated", bytes: 0, held: 0, path: owner.path });
    const stored = f.p.db.prepare("SELECT bytes,physical,path FROM files WHERE identity=?").get(lease.identity!)!;
    expect(stored.path).toBe(owner.path); expect(Number(stored.physical)).toBe(info.blocks * 512);
    expect(Number(stored.bytes)).toBeGreaterThanOrEqual(Math.max(info.size, info.blocks * 512));
    owner.requireClosedPublication(source);
    const disk = await statfs(f.p.root); expect(disk.bavail * disk.bsize).toBeGreaterThan(1024 ** 3);
    await finishWithRetainedFreshSampleRetry(f);
    expect(await readFile(owner.path)).toEqual(body);
    expect(f.p.db.prepare("SELECT bytes FROM files WHERE identity=?").get(lease.identity!)!.bytes).toBe(stored.bytes);
    expect(f.childSend).toHaveBeenCalledOnce(); expect(f.closed).toHaveLength(1);
  });

  it("pauses at the actual reviewed pool, retains its exact source, then publishes only after a durable storage review", async () => {
    const f = await transfer(); let refused = false, retained!: AgentParentObservationStorageLease;
    observeReserve(f, async (source, reserve) => {
      const binding = source.binding(f.p.registry), path = join(binding.parentDirectory, "engine", binding.relativePath);
      await reviewStoragePool(f, 1);
      try { await reserve(); throw new Error("the real one-byte reviewed pool must refuse"); }
      catch (error) {
        expect(error).toMatchObject({ message: expect.stringMatching(/reviewed app-data pool ceiling/), agentObservationStoragePending: true });
        const owner = (error as { storageOwner?: unknown }).storageOwner;
        requireAgentParentObservationStorageLease(owner, source); retained = owner;
        expect(spillRows(f)).toHaveLength(0); expect(existsSync(path)).toBe(false);
        expect(f.closed).toHaveLength(0); expect(f.childSend).toHaveBeenCalledOnce(); refused = true;
      }
      await reviewStoragePool(f, 1024 ** 3);
      const published = await reserve(); expect(published).toBe(retained); return published;
    });
    await f.run(); expect(refused).toBe(true); expect(spillRows(f)).toHaveLength(1);
    retained.requireClosedPublication(f.sources[0]!);
    await f.finish(); expect(f.childSend).toHaveBeenCalledOnce(); expect(f.fork).toHaveBeenCalledOnce();
  });

  it.each(["partial-write", "lost-link-ack"] as const)("retains the same genuine token/backing for %s and retries no child work", async fault => {
    const f = await transfer(); let failed = false, firstToken = "";
    observeReserve(f, async (source, reserve) => {
      if (fault === "partial-write") io.partialWrite = true; else io.lostLinkAck = true;
      try { await reserve(); throw new Error("the injected real IO boundary must refuse once"); }
      catch (error) {
        expect(error).toMatchObject({ message: expect.stringMatching(/controlled .* ACK lost/), agentObservationStoragePending: true });
        const owner = (error as { storageOwner?: unknown }).storageOwner;
        requireAgentParentObservationStorageLease(owner, source);
        const pending = spillRows(f); expect(pending).toHaveLength(1); firstToken = String(pending[0]!.token);
        expect(pending[0]!.state).toBe("pending"); expect(f.closed).toHaveLength(0);
        if (fault === "partial-write") expect((await stat(String(pending[0]!.path))).size).toBeGreaterThan(0);
        else {
          expect(existsSync(owner.path)).toBe(true);
          await expect(owner.retireFailedCopy()).rejects.toThrow(/uncertain final publication/);
          expect(existsSync(owner.path)).toBe(true); expect(String(spillRows(f)[0]!.token)).toBe(firstToken);
        }
        failed = true;
        const retry = await reserve(); expect(retry).toBe(owner); return retry;
      }
    });
    await f.run(); expect(failed).toBe(true);
    const rows = spillRows(f); expect(rows).toHaveLength(1);
    expect(rows[0]).toMatchObject({ token: firstToken, state: "allocated", bytes: 0, held: 0 });
    expect(f.childSend).toHaveBeenCalledOnce(); expect(f.fork).toHaveBeenCalledOnce();
    await f.finish();
  });

  it("does not overwrite or delete a foreign destination and closes only its failed copy before fresh real admission", async () => {
    const f = await transfer(); let first!: AgentParentObservationStorageLease, last!: AgentParentObservationStorageLease;
    let preserved = "";
    observeReserve(f, async (source, reserve) => {
      const binding = source.binding(f.p.registry), destination = join(binding.parentDirectory, "engine", binding.relativePath);
      await mkdir(dirname(destination), { recursive: true });
      const foreign = Buffer.alloc(binding.bytes, 120); await writeFile(destination, foreign, { flag: "wx" });
      try { await reserve(); throw new Error("foreign exact-name bytes must refuse"); }
      catch (error) {
        expect(error).toMatchObject({ message: expect.stringMatching(/actual file bytes differ/), agentObservationStoragePending: true });
        const owner = (error as { storageOwner?: unknown }).storageOwner;
        requireAgentParentObservationStorageLease(owner, source); first = owner;
        expect(await readFile(destination)).toEqual(foreign);
        await owner.retireFailedCopy(); expect(await readFile(destination)).toEqual(foreign);
        expect(spillRows(f)).toHaveLength(0);
        expect(() => owner.requireClosedPublication(source)).toThrow(/closed publication acknowledgement/);
        // This test-created foreign file is preserved, not removed by the app.
        preserved = destination + ".foreign-kept"; await rename(destination, preserved);
        last = await reserve(); expect(last).not.toBe(first); return last;
      }
    });
    await f.run(); expect((await readFile(preserved)).every(value => value === 120)).toBe(true);
    expect(await readFile(last.path)).not.toEqual(await readFile(preserved));
    last.requireClosedPublication(f.sources[0]!);
    expect(f.childSend).toHaveBeenCalledOnce(); await f.finish();
  });
});

describe("new actual host measurement gate controls", () => {
  it("serializes concurrent real parent reservations and retirements without replacing a fresh frame or admitting a busy carry", async () => {
    const f = await transfer(); let completed = false;
    observeReserve(f, async (source, reserve) => {
      const scope = source.child.scope, environment = scope.environment, registry = f.p.registry;
      let entered!: () => void, release!: () => void, secondReads = 0;
      const started = new Promise<void>(done => { entered = done; }), held = new Promise<void>(done => { release = done; });
      const first = registry.reserveHostReceive("brain", environment.workerPid, 0, 65536,
        async () => { entered(); await held; return environment.measure(); }, () => scope.require(), scope);
      await started;
      const second = registry.reserveHostReceive("brain", environment.workerPid, 0, 65536,
        async () => { secondReads++; return environment.measure(); }, () => scope.require(), scope);
      expect(registry.hostReceiveMeasurementActivity("brain")).toMatchObject({ active: 1, queued: 1, registryActive: 1, registryQueued: 1 });
      expect(secondReads).toBe(0);
      expect(() => registry.prepareHostReceiveEpochCarry(f.p.expectation, "brain", environment.runtimeEpoch)).toThrow(/quiescent actual host/);
      release(); const leases = await Promise.all([first, second]);
      expect(secondReads).toBe(1); for (const lease of leases) lease.requireHeld();
      await Promise.all(leases.map(lease => lease.endAllocationPhase()));
      expect(registry.hostReceiveMeasurementActivity("brain")).toEqual({ active: 0, queued: 0, registryActive: 0, registryQueued: 0 });
      completed = true; return reserve();
    });
    await f.run(); expect(completed).toBe(true); expect(f.childSend).toHaveBeenCalledOnce(); await f.finish();
  });

  it("rejects actual measurement/current callback reservation reentrancy, releases counts, and permits the next genuine owner", async () => {
    const f = await transfer(); let completed = false;
    observeReserve(f, async (source, reserve) => {
      const scope = source.child.scope, environment = scope.environment, registry = f.p.registry;
      const current = () => scope.require();
      const allocate = () => registry.reserveHostReceive("brain", environment.workerPid, 0, 65536, environment.measure, current, scope);
      const first = await registry.reserveHostReceive("brain", environment.workerPid, 0, 65536, async () => {
        await expect(allocate()).rejects.toThrow(/cannot reenter its actual active measurement callback/);
        return environment.measure();
      }, current, scope);
      await first.endAllocationPhase();
      const asynchronousCurrent = async () => { current(); await allocate(); };
      await expect(registry.reserveHostReceive("brain", environment.workerPid, 0, 65536, environment.measure,
        asynchronousCurrent, scope)).rejects.toThrow(/current guard must be synchronous/);
      expect(registry.hostReceiveMeasurementActivity("brain")).toEqual({ active: 0, queued: 0, registryActive: 0, registryQueued: 0 });
      const next = await allocate(); next.requireHeld(); await next.endAllocationPhase();
      completed = true; return reserve();
    });
    await f.run(); expect(completed).toBe(true); expect(f.childSend).toHaveBeenCalledOnce(); await f.finish();
  });

  it("drains unawaited owned collectors and queues stale inherited ALS work instead of publishing into the next reservation", async () => {
    const f = await transfer(); let completed = false;
    observeReserve(f, async (source, reserve) => {
      const scope = source.child.scope, environment = scope.environment, registry = f.p.registry, current = () => scope.require();
      let readEntered!: () => void, releaseRead!: () => void, releaseStale!: () => void;
      const reading = new Promise<void>(done => { readEntered = done; }), readGate = new Promise<void>(done => { releaseRead = done; });
      const staleGate = new Promise<void>(done => { releaseStale = done; });
      let stale!: Promise<unknown>, settled = false, staleReads = 0;
      const first = registry.reserveHostReceive("brain", environment.workerPid, 0, 65536, async () => {
        // One real published frame, with its return ACK deliberately held.
        // Starting a competing inline collector would correctly make it stale.
        const actual = await environment.measure();
        void registry.withProcessInventoryMeasurement(async () => { readEntered(); await readGate; return actual; }, ["brain"]);
        stale = (async () => { await staleGate; return registry.withProcessInventoryMeasurement(async () => {
          staleReads++; return environment.measure();
        }, ["brain"]); })();
        void stale.catch(() => undefined);
        return actual;
      }, current, scope);
      void first.then(() => { settled = true; }, () => undefined);
      let releaseSecond: () => void = () => undefined;
      try {
        await reading; await Promise.resolve(); expect(settled).toBe(false);
        expect(registry.hostReceiveMeasurementActivity("brain").active).toBe(1);
        releaseRead(); const firstLease = await first;
        let secondEntered!: () => void;
        const secondStarted = new Promise<void>(done => { secondEntered = done; }), secondGate = new Promise<void>(done => { releaseSecond = done; });
        const second = registry.reserveHostReceive("brain", environment.workerPid, 0, 65536, async () => {
          secondEntered(); await secondGate; return environment.measure();
        }, current, scope);
        void second.catch(() => undefined);
        await secondStarted; releaseStale(); await Promise.resolve(); await Promise.resolve();
        expect(staleReads).toBe(0); expect(registry.hostReceiveMeasurementActivity("brain").queued).toBe(1);
        releaseSecond(); const secondLease = await second; await stale; expect(staleReads).toBe(1);
        await Promise.all([firstLease.endAllocationPhase(), secondLease.endAllocationPhase()]);
        expect(registry.hostReceiveMeasurementActivity("brain")).toEqual({ active: 0, queued: 0, registryActive: 0, registryQueued: 0 });
        completed = true; return reserve();
      } finally { releaseRead(); releaseStale(); releaseSecond(); }
    });
    await f.run(); expect(completed).toBe(true); expect(f.childSend).toHaveBeenCalledOnce(); await f.finish();
  });
});
