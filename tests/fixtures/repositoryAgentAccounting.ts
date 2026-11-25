/** Actual Repository/custody/Registry/SQLite/data fixture. UI metadata only;
 * never creates a neural model, Worker, actor or fake physical/quota reading.
 * The caller may scope its disk watermark to the approved test-only 1GiB. */
import { createHash } from "node:crypto";
import { link, mkdir, mkdtemp, realpath, rm, statfs, writeFile } from "node:fs/promises";
import { freemem, tmpdir, totalmem } from "node:os";
import { dirname, join } from "node:path";
import { DatabaseSync } from "node:sqlite";
import { getHeapStatistics } from "node:v8";
import { BrainRepository, type RepositoryAgentDataInstallation } from "../../src/main/brainRepository";
import { BrainCloneCustody, type BrainCloneHandle, type BrainCloneRemovalProof, type BrainCloneRemovalIntent } from "../../src/main/brainCloneCustody";
import { ResourcePlanner } from "../../src/main/resourcePlanner";
import { SharedResourceRegistry, type RepositoryAgentDataPreparation, type RepositoryAgentDataAccountingReceipt } from "../../src/main/sharedResourceRegistry";
import { DEFAULT_CONFIG, type BrainDocument } from "../../src/shared/types";

export const repositoryPacketOperation = "33333333-3333-4333-8333-333333333333";
export async function repositoryAgentAccountingFixture() {
  const root = await realpath(await mkdtemp(join(tmpdir(), "omni-durable-agent-accounting-")));
  const registry = new SharedResourceRegistry(join(root, "quota.sqlite3"), () => undefined), db = new DatabaseSync(registry.ledgerPath);
  const preparations: RepositoryAgentDataPreparation[] = [], installations: RepositoryAgentDataInstallation[] = [];
  const receipts: RepositoryAgentDataAccountingReceipt[] = [], proofs: BrainCloneRemovalProof[] = [], intents: BrainCloneRemovalIntent[] = [];
  const admit = async (bytes: number) => {
    const heap = getHeapStatistics();
    if (!Number.isSafeInteger(bytes) || bytes < 0 || bytes > Math.min(freemem(), heap.heap_size_limit - heap.used_heap_size))
      throw new Error("Actual fixture metadata memory is unavailable.");
  };
  registry.setRepositoryAgentDataMetadataAdmission(admit);
  const planner = new ResourcePlanner(root, { readResources: async () => {
    const fs = await statfs(root); return { totalMemoryBytes: totalmem(), availableMemoryBytes: freemem(),
      diskTotalBytes: fs.blocks * fs.bsize, diskFreeBytes: fs.bavail * fs.bsize, diskBlockSizeBytes: fs.bsize };
  }, benchmark: async () => { throw new Error("A data-accounting test must not benchmark or size a model."); } });
  const beforeRemove = async (intent: BrainCloneRemovalIntent) => { intents.push(intent); return registry.authorizeRepositoryAgentDataRemoval(intent); };
  const removedProof = async (proof: BrainCloneRemovalProof) => { proofs.push(proof); return registry.retireRepositoryAgentData(proof); };
  const repository = new BrainRepository(root, undefined, { catalogAdmission: admit, beforeRemoveAgentData: beforeRemove,
    retireAgentData: removedProof, accountAgentData: async installation => {
      installations.push(installation); const preparation = registry.prepareRepositoryAgentData(installation);
      if (!preparations.includes(preparation)) preparations.push(preparation);
      try {
        const prior = await preparation.settleCommitted(); if (prior) return prior;
        await preparation.prepare(); const envelope = await planner.reviewedStorageEnvelope(preparation);
        const receipt = await preparation.adopt(envelope); receipts.push(receipt); return receipt;
      } catch (error) { await preparation.close(); throw error; }
    } });
  await repository.initialize();
  const custody = new BrainCloneCustody(root, { beforeRemove, removedProof, removed: async () => true });
  const accountCopied = (repository as unknown as { accountCopiedAgentData(document: BrainDocument, kind: "import" | "clone",
    source: BrainDocument | undefined, operation: undefined, custody: BrainCloneHandle): Promise<BrainDocument> }).accountCopiedAgentData.bind(repository);
  const document = (id: string): BrainDocument => ({ id, name: "Unpublished data-only fixture", config: { ...DEFAULT_CONFIG,
    storagePoolMode: "manual", storagePoolBytes: 1024 ** 4 } } as BrainDocument);
  return { root, registry, db, planner, repository, custody, preparations, installations, receipts, proofs, intents, admit, beforeRemove, removedProof,
    createImport: (id: string) => custody.beginImport("archived-original", id),
    createClone: (source: BrainDocument, id: string) => custody.begin(source.id, id, "duplicate"),
    async packet(handle: BrainCloneHandle, options: { raw?: Buffer; linkFrom?: string } = {}) {
      const raw = options.raw ?? Buffer.from(" \tunchanged opaque agent data €𐐀\0\n"), sha = createHash("sha256").update(raw).digest("hex");
      const path = join(root, handle.binding().targetId, "engine", "agent-observations", repositoryPacketOperation, `0-${sha}.jsonl`);
      await mkdir(dirname(path), { recursive: true });
      if (options.linkFrom) await link(options.linkFrom, path); else await writeFile(path, raw, { flag: "wx" });
      return { path, raw };
    },
    account: (handle: BrainCloneHandle, source?: BrainDocument) => accountCopied(document(handle.binding().targetId), source ? "clone" : "import", source, undefined, handle),
    async close() {
      for (const preparation of preparations) await preparation.close(); db.close(); registry.close(); await rm(root, { recursive: true, force: true });
    } };
}
