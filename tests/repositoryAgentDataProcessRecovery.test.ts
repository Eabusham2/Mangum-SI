/** Opt-in genuine sequential-process qualification. Producer and consumers run
 * in separate Node24 invocations; no fake PID/liveness or cold Source is used.
 * Tiny UI/data-only custody/SQLite fixtures, NOT native/model restart proof. */
import { createHash } from "node:crypto";
import { open, readFile, rename, stat, statfs, writeFile } from "node:fs/promises";
import { freemem } from "node:os";
import { dirname, isAbsolute, join } from "node:path";
import { performance } from "node:perf_hooks";
import { getHeapStatistics } from "node:v8";
import { DatabaseSync } from "node:sqlite";
import { describe, expect, it, vi } from "vitest";
import { BrainCloneCustody } from "../src/main/brainCloneCustody";
import { SharedResourceRegistry } from "../src/main/sharedResourceRegistry";
import { repositoryAgentAccountingFixture } from "./fixtures/repositoryAgentAccounting";

vi.mock("../src/main/diskSpace", async original => ({ ...await original<typeof import("../src/main/diskSpace")>(),
  adaptiveDiskReserve: () => 1024 ** 3 }));
const evidence = process.env.OMNI_REPOSITORY_RECOVERY_EVIDENCE;
const mode = process.env.OMNI_REPOSITORY_RECOVERY_PHASE;
const hash = (raw: Uint8Array | string) => createHash("sha256").update(raw).digest("hex");
type Case = { name: "unpublished" | "published"; root: string; target: string; operationId: string;
  ownerPid: number; ownerBirthToken: string; ownerSession: string; registrySession: string;
  packetPath: string; packetSha256: string; finalDocumentSha256?: string;
  aliases: unknown[]; install: unknown; used: number };
async function snapshot() {
  if (!evidence || !isAbsolute(evidence)) throw new Error("This explicit process qualifier needs its exact evidence directory.");
  const path = join(evidence, "producer.json"), info = await stat(path);
  if (info.size > 65536) throw new Error("Producer assertion metadata is not bounded.");
  return JSON.parse(await readFile(path, "utf8")) as { producerPid: number; producerBirth: number; cases: Case[] };
}
async function atomicDocument(path: string, raw: Buffer) {
  const temporary = path + ".actual-publication-next", file = await open(temporary, "wx", 0o600);
  try { await file.writeFile(raw); await file.sync(); } finally { await file.close(); }
  await rename(temporary, path);
  if (process.platform !== "win32") { const directory = await open(dirname(path), "r"); try { await directory.sync(); } finally { await directory.close(); } }
}

describe.skipIf(!evidence || !["produce", "recover"].includes(mode ?? ""))("new genuine owner-death repository accounting process qualifier", () => {
  it.runIf(mode === "produce")("produces two authentic incomplete installations then closes only its actual backing before normal process exit", async () => {
    const cases: Case[] = [];
    for (const [index, name] of (["unpublished", "published"] as const).entries()) {
      const f = await repositoryAgentAccountingFixture();
      const target = index ? "22222222-2222-4222-8222-222222222222" : "11111111-1111-4111-8111-111111111111";
      const handle = await f.createImport(target), packet = await f.packet(handle), document = await f.account(handle);
      let finalDocumentSha256: string | undefined;
      if (name === "published") {
        const raw = Buffer.from(JSON.stringify(document, null, 2)); finalDocumentSha256 = hash(raw);
        await handle.expectPublication(finalDocumentSha256);
        await expect((async () => {
          await atomicDocument(join(f.root, target, "brain.json"), raw);
          throw new Error("controlled completion ACK loss after actual final-document fsync/rename");
        })()).rejects.toThrow(/completion ACK loss/);
        // Deliberately do NOT call complete(): restart must resolve the real
        // document against the journal selector, not a success flag.
      }
      const binding = handle.binding(), aliases = f.db.prepare("SELECT token,owner,pid,session,identity,path,held FROM leases WHERE kind='spill' ORDER BY token").all();
      expect(aliases.every(row => row.pid === process.pid && row.held === 0)).toBe(true);
      cases.push({ name, root: f.root, target, operationId: binding.operationId, ownerPid: binding.ownerPid,
        ownerBirthToken: binding.ownerBirthToken, ownerSession: binding.ownerSession, registrySession: f.registry.inventorySession,
        packetPath: packet.path, packetSha256: hash(packet.raw), finalDocumentSha256, aliases,
        install: f.db.prepare("SELECT * FROM repository_agent_installs WHERE operation_id=?").get(binding.operationId),
        used: Number(f.db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes) });
      const fs = await statfs(f.root); expect(fs.bavail * fs.bsize).toBeGreaterThan(1024 ** 3);
      for (const preparation of f.preparations) await preparation.close();
      f.db.close(); f.registry.close(); // Keep exact owned files/journal for the NEW process.
    }
    await writeFile(join(evidence!, "producer.json"), JSON.stringify({ producerPid: process.pid, producerBirth: performance.timeOrigin, cases }, null, 2), { flag: "wx" });
  });

  it.runIf(mode === "recover").each(["unpublished", "published"] as const)("recovers the real dead-owner %s installation through authentic journal and Registry hooks only", async name => {
    const before = await snapshot(), selected = before.cases.find(value => value.name === name)!;
    expect(before.producerPid).not.toBe(process.pid);
    let gone = false;
    try { process.kill(before.producerPid, 0); } catch (error) { if ((error as NodeJS.ErrnoException).code === "ESRCH") gone = true; else throw error; }
    if (!gone) throw new Error("Prior actual producer PID is not proved dead; all files remain retained.");
    const registry = new SharedResourceRegistry(join(selected.root, "quota.sqlite3"), () => undefined), db = new DatabaseSync(registry.ledgerPath);
    registry.setRepositoryAgentDataMetadataAdmission(async bytes => {
      const heap = getHeapStatistics();
      if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > Math.min(freemem(), heap.heap_size_limit - heap.used_heap_size)) throw new Error("Actual recovery metadata memory is unavailable.");
    });
    const intents: unknown[] = [], proofs: unknown[] = [], warnings: string[] = [];
    const custody = new BrainCloneCustody(selected.root, {
      beforeRemove: async intent => { intents.push(intent.binding()); return registry.authorizeRepositoryAgentDataRemoval(intent); },
      removedProof: async proof => { proofs.push(proof.binding()); return registry.retireRepositoryAgentData(proof); },
      removed: async () => true, warning: error => { warnings.push(String(error)); }
    });
    try {
      expect(registry.inventorySession).not.toBe(selected.registrySession);
      expect(db.prepare("SELECT token,owner,pid,session,identity,path,held FROM leases WHERE kind='spill' ORDER BY token").all()).toEqual(selected.aliases);
      expect(hash(await readFile(selected.packetPath))).toBe(selected.packetSha256);
      await custody.recover(); expect(warnings).toEqual([]);
      const aliases = db.prepare("SELECT token,owner,pid,session,identity,path,held FROM leases WHERE kind='spill' ORDER BY token").all();
      const used = Number(db.prepare("SELECT bytes FROM policy WHERE key='spill_used'").get()!.bytes);
      if (name === "unpublished") {
        expect(intents).toHaveLength(1); expect(proofs).toHaveLength(1); expect(aliases).toEqual([]); expect(used).toBe(0);
        await expect(stat(join(selected.root, selected.target))).rejects.toMatchObject({ code: "ENOENT" });
        expect(db.prepare("SELECT state FROM repository_agent_installs WHERE operation_id=?").get(selected.operationId)!.state).toBe("retired");
      } else {
        expect(intents).toEqual([]); expect(proofs).toEqual([]); expect(aliases).toEqual(selected.aliases); expect(used).toBe(selected.used);
        expect(hash(await readFile(selected.packetPath))).toBe(selected.packetSha256);
        expect(hash(await readFile(join(selected.root, selected.target, "brain.json")))).toBe(selected.finalDocumentSha256);
      }
      expect(db.prepare("SELECT COUNT(*) AS n FROM active_runtime_ram").get()!.n).toBe(0);
      expect(db.prepare("SELECT COUNT(*) AS n FROM leases WHERE kind='ram'").get()!.n).toBe(0);
      await writeFile(join(evidence!, `recovery-${name}.json`), JSON.stringify({ scenario: name, actualProducerPid: before.producerPid,
        actualRecoveryPid: process.pid, actualRecoveryBirth: performance.timeOrigin, actualRecoverySession: registry.inventorySession,
        actualPriorOwnerGone: gone, before: selected, aliasesAfter: aliases, usedAfter: used, intents, proofs,
        evidenceScope: "actual sequential-process UI-data accounting only; no model/Source/runtime restoration" }, null, 2), { flag: "wx" });
    } finally { db.close(); registry.close(); }
  });
});
