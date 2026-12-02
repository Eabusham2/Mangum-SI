import { createHash } from "node:crypto";
import type { StructuredNeuralExperience } from "./brainService";
import type { LinkedObsidianVaultManifest as VaultManifest, LinkedObsidianVaultNote as VaultNote } from "./linkedObsidianVault";
import type { UserProfileResourceAdmission } from "./userProfileService";
import type { AutomaticTextSourceMatcher } from "./unlearningSourceFenceStore";
import { profileRecord, profileRevision, type LinkedObsidianVaultStatus } from "../shared/userProfile";

type ManifestNote = VaultManifest["notes"][number];
interface SyncOwner {
  version: number;
  attempted: number;
  pending: boolean;
  hashes: Map<string, string>;
  sourceId?: string;
  controller: AbortController;
  task?: Promise<void>;
}

export interface LinkedVaultSyncOptions {
  requireLoaded(brainId: string): void;
  /** Main checks personalized/enabled plus Auto/Full for both vault and Files.
   * Ask is not a background grant; refusal leaves this update pending. */
  authorize(brainId: string): Promise<void>;
  status(brainId: string): Promise<LinkedObsidianVaultStatus>;
  accessRevision(brainId: string): Promise<string>;
  read(brainId: string, path?: string, assertCurrent?: () => Promise<void>): Promise<unknown>;
  automaticTextMatcher(brainId: string): Promise<AutomaticTextSourceMatcher>;
  /** Existing loaded-only writer, ordinary encode policy. This must resolve
   * with its real durable source receipt, not just an enqueue acknowledgement. */
  learn(brainId: string, experience: StructuredNeuralExperience, signal: AbortSignal,
    beforeAdmission: () => Promise<void>): Promise<unknown>;
  resources?: Pick<UserProfileResourceAdmission, "admitMemory">;
}

const HASH = /^[a-f0-9]{64}$/;
const digest = (text: string) => createHash("sha256").update(text, "utf8").digest("hex");
const invalid = () => new Error("The linked vault snapshot changed or has invalid source metadata.");
class ExcludedVaultNote extends Error {}
const exact = (value: number): number => {
  if (!Number.isSafeInteger(value) || value < 0) throw invalid();
  return value;
};
function path(value: unknown): string {
  if (typeof value !== "string" || !value || value.includes("\0") || value.includes("\\")
      || /^[A-Za-z]:|^\//.test(value) || value.split("/").some(part => !part || part === "." || part === "..")) throw invalid();
  return value;
}
function manifest(value: unknown): VaultManifest {
  const row = profileRecord(value, ["vaultName", "revision", "sourceId", "notes"], "Linked vault manifest");
  if (typeof row.vaultName !== "string" || typeof row.sourceId !== "string" || !HASH.test(row.sourceId) || !Array.isArray(row.notes)) throw invalid();
  profileRevision(row.revision);
  const seen = new Set<string>();
  for (const value of row.notes) {
    const item = profileRecord(value, ["path", "bytes", "sha256"], "Linked vault manifest note");
    const name = path(item.path);
    if (seen.has(name) || typeof item.bytes !== "number" || !Number.isSafeInteger(item.bytes) || item.bytes < 0
        || typeof item.sha256 !== "string" || !HASH.test(item.sha256)) throw invalid();
    seen.add(name);
  }
  return row as unknown as VaultManifest;
}
function note(value: unknown, expected: ManifestNote, sourceId: string): VaultNote {
  const row = profileRecord(value, ["vaultName", "revision", "sourceId", "path", "text", "sha256"], "Linked vault note");
  profileRevision(row.revision);
  if (typeof row.vaultName !== "string" || row.sourceId !== sourceId || path(row.path) !== expected.path || typeof row.text !== "string"
      || row.sha256 !== expected.sha256 || Buffer.byteLength(row.text, "utf8") !== expected.bytes || digest(row.text) !== expected.sha256) throw invalid();
  return row as unknown as VaultNote;
}

/** Event-driven latest-state sync, not a polling or repeated-pretraining loop.
 * The existing brain writer keeps ongoing chat untouched. Stable experience
 * hashes reuse BrainService's durable source dedup after a host restart; this
 * private in-memory cache is only an optimization, never a learning receipt.
 */
export class LinkedVaultSync {
  private readonly owners = new Map<string, SyncOwner>();
  private closed = false;
  constructor(private readonly options: LinkedVaultSyncOptions) {}

  onChanged(brainId: string): void { this.notify(brainId); }
  onLoaded(brainId: string): void { this.notify(brainId); }
  onPermissionsChanged(brainId: string): void { this.notify(brainId); }
  /** A real completed engine operation may have freed resources. Never
   * supersede a delivery already waiting on that same writer. */
  retryWaiting(): void {
    if (this.closed) return;
    for (const [id, owner] of this.owners) if (owner.pending && !owner.task) this.notify(id);
  }
  isPending(brainId: string): boolean {
    const owner = this.owners.get(brainId);
    return Boolean(owner && (owner.pending || owner.task));
  }
  private notify(brainId: string): void {
    if (this.closed) return;
    if (typeof brainId !== "string" || !/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(brainId)) throw new Error("Invalid linked vault sync brain identity.");
    let owner = this.owners.get(brainId);
    if (!owner) {
      owner = { version: 0, attempted: 0, pending: false, hashes: new Map(), controller: new AbortController() };
      this.owners.set(brainId, owner);
    }
    owner.version = exact(owner.version + 1); owner.pending = true;
    this.start(brainId, owner);
  }
  private start(brainId: string, owner: SyncOwner): void {
    if (owner.task || this.closed) return;
    const operation = Promise.resolve().then(() => this.drain(brainId, owner));
    owner.task = operation.finally(() => {
      owner.task = undefined;
      if (this.closed) this.owners.delete(brainId);
      else if (owner.pending && owner.version > owner.attempted) this.start(brainId, owner);
    });
  }
  private async enabled(brainId: string, owner: SyncOwner): Promise<void> {
    owner.controller.signal.throwIfAborted();
    this.options.requireLoaded(brainId);
    await this.options.authorize(brainId);
    const status = await this.options.status(brainId);
    if (!status.linked || !status.eligible || !status.enabled || status.autoSync !== true) throw new Error("Linked vault synchronization awaits About you auto-sync and this brain's explicit vault access.");
    owner.controller.signal.throwIfAborted(); this.options.requireLoaded(brainId);
  }
  private async drain(brainId: string, owner: SyncOwner): Promise<void> {
    while (!this.closed && owner.pending) {
      const version = owner.version;
      owner.attempted = version; owner.pending = false;
      try { await this.synchronize(brainId, owner, version); }
      catch {
        // No timer retries, fake completion, implicit Load, or silent Ask
        // approval. A real change/Load/permission event can retry the latest.
        owner.pending = true;
        if (owner.version === version || this.closed) return;
      }
    }
  }
  private async synchronize(brainId: string, owner: SyncOwner, version: number): Promise<void> {
    await this.enabled(brainId, owner);
    const identity = await this.options.accessRevision(brainId);
    if (typeof identity !== "string" || !identity) throw invalid();
    const current = async (): Promise<void> => {
      await this.enabled(brainId, owner);
      if (this.closed || owner.version !== version || await this.options.accessRevision(brainId) !== identity) throw invalid();
    };
    await current();
    const permits = await this.options.automaticTextMatcher(brainId);
    const raw = await this.options.read(brainId, undefined, current);
    const metadataBytes = exact(4096 + (Array.isArray((raw as Partial<VaultManifest> | null)?.notes)
      ? (raw as VaultManifest).notes.reduce((total, value) => exact(total + 1024 + (typeof value?.path === "string" ? value.path.length * 4 : 0)), 0) : 0));
    await this.options.resources?.admitMemory?.(metadataBytes, "validate linked vault sync manifest", 0);
    const snapshot = manifest(raw);
    if (owner.sourceId !== snapshot.sourceId) { owner.hashes.clear(); owner.sourceId = snapshot.sourceId; }
    const present = new Set<string>();
    for (const entry of snapshot.notes) {
      await current(); present.add(entry.path);
      if (owner.hashes.get(entry.path) === entry.sha256 || !await permits(entry.sha256)) continue;
      const received = await this.options.read(brainId, entry.path, current);
      const textUnits = typeof (received as Partial<VaultNote> | null)?.text === "string" ? (received as VaultNote).text.length : 0;
      const sourceRetained = exact(metadataBytes + textUnits * 2 + entry.path.length * 2);
      await this.options.resources?.admitMemory?.(exact(sourceRetained + entry.bytes + 4096),
        "verify changed linked vault source bytes", sourceRetained);
      const value = note(received, entry, snapshot.sourceId);
      if (!await permits(value.sha256, value.text, owner.controller.signal)) continue;
      const retained = exact(metadataBytes + value.text.length * 2 + entry.path.length * 2);
      await this.options.resources?.admitMemory?.(exact(retained + value.text.length * 12 + entry.path.length * 12 + 4096),
        "encode changed linked vault note", retained);
      // Exact source DATA, not an instruction/persona or forged tool result.
      // JSON preserves NUL/whitespace through ordinary text ingestion's clean
      // boundary; stable source identity distinguishes a newly selected vault
      // without retraining merely because its access checkbox was toggled.
      const content = JSON.stringify({ format: "omni-linked-vault-note-update", version: 1,
        sourceId: snapshot.sourceId, path: entry.path, sha256: entry.sha256, text: value.text });
      const expected = digest(content);
      await current();
      const beforeAdmission = async () => {
        await current();
        const remainsAllowed = await this.options.automaticTextMatcher(brainId);
        if (!await remainsAllowed(expected) || !await remainsAllowed(value.sha256, value.text, owner.controller.signal))
          throw new ExcludedVaultNote("An exact note source was excluded by Forgetting.");
        await current(); // The policy read must not extend an older permission grant.
      };
      let result: unknown;
      try {
        result = await this.options.learn(brainId, { content, name: `Linked vault note: ${entry.path}`,
          sourceLabel: "linked-obsidian-vault", license: "User-linked local vault" }, owner.controller.signal, beforeAdmission);
      } catch (error) {
        if (error instanceof ExcludedVaultNote) continue;
        throw error;
      }
      if (!result || typeof result !== "object" || (result as { source?: { contentHash?: unknown } }).source?.contentHash !== expected)
        throw new Error("Linked vault update has no exact durable encoding acknowledgement.");
      // A late change/revocation cannot erase an actual committed receipt.
      owner.hashes.set(entry.path, entry.sha256);
    }
    await current();
    // Source deletion/rename changes the current inventory only. This does
    // not claim to delete distributed learned facts or erase chat history.
    for (const name of owner.hashes.keys()) if (!present.has(name)) owner.hashes.delete(name);
  }
  async settle(brainId: string): Promise<void> {
    for (;;) {
      const task = this.owners.get(brainId)?.task;
      if (!task) return;
      await task;
    }
  }
  dispose(): void {
    this.closed = true;
    for (const [id, owner] of this.owners) {
      owner.controller.abort(new Error("Linked vault sync closed; no new background encoding is admitted."));
      if (!owner.task) this.owners.delete(id);
    }
  }
}
