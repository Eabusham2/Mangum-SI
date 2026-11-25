/** Real beginImport -> Repository-issued installation -> storage-only planner
 * -> native SQLite aliases -> actual cleanup hooks. No neural model/Worker,
 * public ZIP install, runtime permission or physical-capacity claim. */
import { createHash } from "node:crypto";
import { lstat, readFile, readdir, stat, writeFile } from "node:fs/promises";
import { join } from "node:path";
import { afterEach, describe, expect, it, vi } from "vitest";
import type { BrainDocument } from "../src/shared/types";
import { repositoryAgentAccountingFixture } from "./fixtures/repositoryAgentAccounting";

vi.mock("../src/main/diskSpace", async original => ({ ...await original<typeof import("../src/main/diskSpace")>(),
  adaptiveDiskReserve: () => 1024 ** 3 })); // Approved tiny-fixture floor only; real statfs is unchanged.

let fixture: Awaited<ReturnType<typeof repositoryAgentAccountingFixture>> | undefined;
afterEach(async () => { vi.restoreAllMocks(); await fixture?.close(); fixture = undefined; });
const hash = (raw: Uint8Array) => createHash("sha256").update(raw).digest("hex");
function uiDocument(accounted: BrainDocument): BrainDocument {
  const now = new Date().toISOString();
  return { ...accounted, schemaVersion: 1, releaseFormat: "stable-1.0", createdAt: now, updatedAt: now,
    readiness: { state: "initializing", startedAt: now }, lineage: { rootId: accounted.id, generation: 0 },
    concepts: {}, synapses: {}, ideas: [], workingMemory: [], liquidState: { values: [], timeConstants: [], lastUpdatedAt: now },
    messages: [], traces: [], trainingSources: [], counters: { plasticityEvents: 0, inferenceCount: 0, consolidationCycles: 0 } };
}

describe("integrated data-only installation cancellation accounting", () => {
  it("retires only the removed import's exact aliases and preserves its published source hardlink and charge", async () => {
    const f = fixture = await repositoryAgentAccountingFixture(), sourceId = "published-source", targetId = "archived-original";
    const source = await f.createImport(sourceId), packet = await f.packet(source);
    const sourceDocument = uiDocument(await f.account(source)), sourceRaw = Buffer.from(JSON.stringify(sourceDocument, null, 2));
    await source.expectPublication(hash(sourceRaw)); await writeFile(join(f.root, sourceId, "brain.json"), sourceRaw); await source.complete();
    f.registry.observeSaved(sourceId, sourceDocument.config.storagePoolBytes); f.registry.requireSynchronized();
    const sourceAlias = f.db.prepare("SELECT * FROM leases WHERE owner=? AND kind='spill' ORDER BY token").all(sourceId);
    expect(sourceAlias).toHaveLength(1); expect(sourceAlias[0]).toMatchObject({ state: "allocated", held: 0 });
    const originalCharge = Number(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes);
    expect(originalCharge).toBeGreaterThan(0);

    const target = await f.createImport(targetId), alias = await f.packet(target, { linkFrom: packet.path, raw: packet.raw });
    const targetDocument = uiDocument(await f.account(target)), targetRaw = Buffer.from(JSON.stringify(targetDocument, null, 2));
    await target.expectPublication(hash(targetRaw)); // Cancellation occurs before this final document is written.
    expect(target.binding()).toMatchObject({ kind: "import", sourceId: targetId, targetId });
    expect(f.installations).toHaveLength(2); expect(f.installations[1]!.binding().custody).toBe(target);
    const sourceStat = await stat(packet.path), targetStat = await stat(alias.path);
    expect([targetStat.dev, targetStat.ino]).toEqual([sourceStat.dev, sourceStat.ino]); expect(targetStat.nlink).toBe(2);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM files").get()!.n).toBe(1);
    expect(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes).toBe(originalCharge);
    const targetAlias = f.db.prepare("SELECT * FROM leases WHERE owner=? AND kind='spill'").get(targetId)!;
    expect(targetAlias).toMatchObject({ state: "allocated", held: 0, path: alias.path, identity: sourceAlias[0]!.identity });
    expect(f.db.prepare("SELECT state FROM repository_agent_installs WHERE operation_id=?").get(target.binding().operationId)!.state).toBe("accounted");

    // Wrappers observe ordering, but BOTH core ledger decisions execute the
    // real Registry methods. They are not substituted authorization callbacks.
    const authorize = f.registry.authorizeRepositoryAgentDataRemoval.bind(f.registry);
    const before = vi.spyOn(f.registry, "authorizeRepositoryAgentDataRemoval").mockImplementation(async intent => {
      intent.require(); expect(intent.binding().operationId).toBe(target.binding().operationId);
      expect((await lstat(join(f.root, targetId))).isDirectory()).toBe(true);
      expect(await readFile(alias.path)).toEqual(packet.raw);
      expect(f.db.prepare("SELECT token FROM leases WHERE token=?").get(targetAlias.token!)).toMatchObject({ token: targetAlias.token });
      return authorize(intent);
    });
    const retire = f.registry.retireRepositoryAgentData.bind(f.registry);
    const after = vi.spyOn(f.registry, "retireRepositoryAgentData").mockImplementation(async proof => {
      proof.require(); expect(proof.binding().operationId).toBe(target.binding().operationId);
      await expect(lstat(join(f.root, targetId))).rejects.toMatchObject({ code: "ENOENT" });
      await expect(lstat(join(f.root, ".clone-operations", `discard-${target.binding().operationId}`))).rejects.toMatchObject({ code: "ENOENT" });
      expect(f.db.prepare("SELECT token FROM leases WHERE token=?").get(targetAlias.token!)).toMatchObject({ token: targetAlias.token });
      return retire(proof);
    });
    await target.writerUnwound();
    expect(await target.abort()).toEqual({ state: "removed" });
    expect(before).toHaveBeenCalledOnce(); expect(after).toHaveBeenCalledOnce();
    expect(f.intents).toHaveLength(1); expect(f.proofs).toHaveLength(1);
    expect(f.db.prepare("SELECT * FROM leases WHERE owner=? AND kind='spill' ORDER BY token").all(sourceId)).toEqual(sourceAlias);
    expect(f.db.prepare("SELECT token FROM leases WHERE token=?").get(targetAlias.token!)).toBeUndefined();
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM files").get()!.n).toBe(1);
    expect(f.db.prepare("SELECT path,bytes FROM files").get()).toMatchObject({ path: packet.path, bytes: originalCharge });
    expect(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes).toBe(originalCharge);
    expect(f.db.prepare("SELECT state FROM repository_agent_installs WHERE operation_id=?").get(target.binding().operationId)!.state).toBe("retired");
    expect(f.db.prepare("SELECT state FROM repository_agent_installs WHERE operation_id=?").get(source.binding().operationId)!.state).toBe("accounted");
    expect(await readFile(packet.path)).toEqual(packet.raw); expect(await readFile(join(f.root, sourceId, "brain.json"))).toEqual(sourceRaw);
    expect((await stat(packet.path)).nlink).toBe(1); expect(await readdir(join(f.root, ".clone-operations"))).toEqual([]);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM active_runtime_ram").get()!.n).toBe(0);
    expect(f.db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
  });
});
