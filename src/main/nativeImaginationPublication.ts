/** Main-issued host-publication witness, not JSON effect or model authority.
 * Reuses the existing artifact index and completed-evidence job/body. Nothing
 * here generates media, starts/loads a brain, or claims neural consumption.
 */
import { createHash } from "node:crypto";
import { constants } from "node:fs";
import { lstat, open, realpath } from "node:fs/promises";
import { basename, dirname, isAbsolute, join } from "node:path";
import { ArtifactIndexStore } from "./artifactIndexStore";
import { CompletedActionEvidenceStore } from "./completedActionEvidence";
import { checkedNativeToolIntentBinding, checkedNativeToolIntentClaim, nativeToolExecutionIdentity,
  nativeToolInvocationSha256 } from "./toolIntentJournal";
import { checkedInheritedImaginationDelivery, sameNativeImaginationDelivery,
  type InheritedImaginationDelivery } from "./ultraInheritedImagination";
import { retireNativeImaginationPublicationReceives } from "./nativeImaginationReceive";

const KEY = {}, issued = new WeakSet<NativeImaginationPublication>();
const hash = (text: string | Buffer): string => createHash("sha256").update(text).digest("hex");
type Row = Record<string, unknown>;
const row = (value: unknown): Row => {
  if (!value || typeof value !== "object" || Array.isArray(value)) throw new Error("Native publication lost its plain persisted data.");
  return value as Row;
};
const identity = (info: { dev: bigint; ino: bigint; mode: bigint; size: bigint; mtimeNs: bigint; ctimeNs: bigint }): string =>
  [info.dev, info.ino, info.mode, info.size, info.mtimeNs, info.ctimeNs].join(":");

async function metadata(path: string, store: CompletedActionEvidenceStore): Promise<Buffer> {
  const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try {
    const before = await file.stat({ bigint: true }), named = await lstat(path, { bigint: true });
    if (!before.isFile() || named.isSymbolicLink() || identity(before) !== identity(named) || before.size < 1n || before.size > 1048576n)
      throw new Error("Native authorization metadata is not its original bounded regular file.");
    await store.admitNativePublicationRead(Number(before.size) * 12 + 65536);
    const raw = await file.readFile(), after = await file.stat({ bigint: true }), final = await lstat(path, { bigint: true });
    if (identity(before) !== identity(after) || final.isSymbolicLink() || identity(before) !== identity(final))
      throw new Error("Native authorization metadata changed during publication verification.");
    return raw;
  } finally { await file.close(); }
}

async function artifact(path: string, target: InheritedImaginationDelivery, store: CompletedActionEvidenceStore): Promise<void> {
  await store.admitNativePublicationRead(2 * 65536 + 65536);
  const file = await open(path, constants.O_RDONLY | (constants.O_NOFOLLOW ?? 0));
  try {
    const before = await file.stat({ bigint: true }), named = await lstat(path, { bigint: true });
    if (!before.isFile() || named.isSymbolicLink() || identity(before) !== identity(named) || before.size !== BigInt(target.artifactBytes))
      throw new Error("Native host artifact changed its original identity or byte extent.");
    const buffer = Buffer.alloc(65536), digest = createHash("sha256");
    let offset = 0;
    while (offset < target.artifactBytes) {
      const count = Math.min(buffer.length, target.artifactBytes - offset);
      const read = await file.read(buffer, 0, count, offset);
      if (read.bytesRead !== count) throw new Error("Native host artifact was truncated.");
      digest.update(buffer.subarray(0, count)); offset += count;
    }
    const after = await file.stat({ bigint: true }), final = await lstat(path, { bigint: true });
    if (identity(before) !== identity(after) || final.isSymbolicLink() || identity(before) !== identity(final) || digest.digest("hex") !== target.artifactSha256)
      throw new Error("Native host artifact lost its exact committed bytes.");
  } finally { await file.close(); }
}

async function verify(store: CompletedActionEvidenceStore, evidenceId: string,
  expected?: InheritedImaginationDelivery): Promise<{ delivery: InheritedImaginationDelivery; evidenceSha256: string; storagePath: string }> {
  if (Object.getPrototypeOf(store) !== CompletedActionEvidenceStore.prototype || !isAbsolute(store.enginePath))
    throw new Error("Native publication requires its actual Main completed-evidence store.");
  const { job, body: rawBody } = await store.nativePublicationSource(evidenceId), body = row(rawBody);
  const delivery = checkedInheritedImaginationDelivery(job.nativeImagination!.delivery);
  if (expected && !sameNativeImaginationDelivery(expected, delivery)) throw new Error("Native publication replaced its original delivery target.");
  const output = row(body.output), args = row(body.arguments);
  const observed = checkedInheritedImaginationDelivery(output.nativeDelivery);
  if (body.format !== "omni-completed-action-result-v1" || body.originBrainId !== delivery.brainId || body.evidenceId !== evidenceId ||
      body.executionId !== delivery.authorizationExecutionId || body.executionState !== "complete" || body.dispatchStarted !== true ||
      body.chatTurnId !== delivery.turnId || body.neuralActionId !== delivery.rootActionId || body.toolId !== "modality.imagine" ||
      body.action !== "generate" || body.outputPresent !== true || !sameNativeImaginationDelivery(observed, delivery) ||
      typeof output.nativeResultJson !== "string" || hash(output.nativeResultJson) !== delivery.resultSha256 ||
      output.artifactSha256 !== delivery.artifactSha256 ||
      evidenceId !== hash(`${delivery.brainId}\0${delivery.authorizationExecutionId}\0completed-action-result-v1`))
    throw new Error("Native publication is not the exact actual completed artifact outcome.");
  const enginePath = await realpath(store.enginePath), storagePath = dirname(enginePath);
  if (basename(enginePath) !== "engine" || basename(storagePath) !== delivery.brainId || (await lstat(store.enginePath)).isSymbolicLink())
    throw new Error("Native publication belongs to another physical brain directory.");
  const intentDirectory = join(enginePath, "operational-tool-intents");
  if (!(await lstat(intentDirectory)).isDirectory() || (await lstat(intentDirectory)).isSymbolicLink())
    throw new Error("Native publication authorization directory is unsafe.");
  const intentRaw = await metadata(join(intentDirectory, `${delivery.authorizationExecutionId}.json`), store);
  const intent = row(JSON.parse(intentRaw.toString("utf8"))), binding = checkedNativeToolIntentBinding(intent.nativeEffect);
  const invocation = { brainId: delivery.brainId, toolId: "modality.imagine", action: "generate",
    arguments: { ...args, neuralActionId: delivery.rootActionId, chatTurnId: delivery.turnId } };
  if (intent.format !== "omni-authorized-tool-intent" || intent.formatVersion !== 1 || intent.id !== delivery.authorizationExecutionId ||
      intent.brainId !== delivery.brainId || intent.state !== "authorized-before-side-effects" || intent.nativeClaim !== undefined ||
      intent.toolId !== invocation.toolId || intent.action !== invocation.action || binding.brainId !== delivery.brainId ||
      binding.chatTurnId !== delivery.turnId || binding.nativeActionId !== delivery.rootActionId ||
      binding.actionEventId !== body.actionEventId || binding.invocationSha256 !== nativeToolInvocationSha256(invocation))
    throw new Error("Native publication changed its original independently authorized execution.");
  const claimId = nativeToolExecutionIdentity({ brainId: delivery.brainId, chatTurnId: delivery.turnId, nativeActionId: delivery.rootActionId });
  const claim = row(JSON.parse((await metadata(join(intentDirectory, `${claimId}.json`), store)).toString("utf8")));
  const claimData = checkedNativeToolIntentClaim(claim.nativeClaim), claimBinding = checkedNativeToolIntentBinding(claim.nativeEffect);
  if (claim.id !== claimId || claim.brainId !== delivery.brainId || claimData.executionId !== delivery.authorizationExecutionId ||
      claimData.intentSha256 !== hash(intentRaw) || claimBinding.invocationSha256 !== binding.invocationSha256 ||
      claimBinding.actionEventId !== binding.actionEventId || claimBinding.brainId !== binding.brainId ||
      claimBinding.chatTurnId !== binding.chatTurnId || claimBinding.nativeActionId !== binding.nativeActionId)
    throw new Error("Native publication lost its exact original pre-effect claim.");
  await store.admitNativePublicationRead(1048576);
  const indexed = await ArtifactIndexStore.readCommitted(join(enginePath, "artifacts"), delivery.brainId,
    hash(`${delivery.brainId}:${delivery.jobId}`));
  if (!indexed || indexed.artifact.sha256 !== delivery.artifactSha256 || indexed.artifact.bytes !== delivery.artifactBytes ||
      indexed.artifact.relativePath !== delivery.artifactPath || indexed.artifact.mimeType !== output.mimeType || indexed.artifact.modality !== output.modality)
    throw new Error("Native publication has no exact durable host artifact-index row.");
  await artifact(join(enginePath, ...delivery.artifactPath.split("/")), delivery, store);
  // Learning may update this existing job, but it may not replace the immutable
  // body seal or this original target while the proof is being captured.
  const final = await store.read(evidenceId);
  if (!final?.nativeImagination || final.evidenceSha256 !== job.evidenceSha256 ||
      !sameNativeImaginationDelivery(final.nativeImagination.delivery, delivery))
    throw new Error("Native publication queue changed during verification.");
  return { delivery, evidenceSha256: job.evidenceSha256, storagePath };
}

export class NativeImaginationPublication {
  private constructor(key: object, private readonly store: CompletedActionEvidenceStore, readonly evidenceId: string,
    readonly delivery: InheritedImaginationDelivery, readonly evidenceSha256: string, readonly storagePath: string) {
    if (key !== KEY) throw new Error("Native publication witnesses have no serialized issuer.");
    issued.add(this);
    for (const field of ["store", "evidenceId", "delivery", "evidenceSha256", "storagePath"])
      Object.defineProperty(this, field, { writable: false, configurable: false });
  }
  static async capture(store: CompletedActionEvidenceStore, evidenceId: string): Promise<NativeImaginationPublication> {
    const proof = await verify(store, evidenceId);
    return new NativeImaginationPublication(KEY, store, evidenceId, proof.delivery, proof.evidenceSha256, proof.storagePath);
  }
  async parameters(): Promise<Record<string, unknown>> {
    if (Object.getPrototypeOf(this) !== NativeImaginationPublication.prototype || !issued.has(this))
      throw new Error("Native acknowledgement needs its actual Main publication witness.");
    const proof = await verify(this.store, this.evidenceId, this.delivery);
    if (proof.storagePath !== this.storagePath || proof.evidenceSha256 !== this.evidenceSha256)
      throw new Error("Native acknowledgement changed its original physical evidence source.");
    return { brainId: this.delivery.brainId, storagePath: this.storagePath, delivery: this.delivery,
      evidenceId: this.evidenceId, evidenceSha256: this.evidenceSha256 };
  }
  targetParameters(): Record<string, unknown> {
    if (Object.getPrototypeOf(this) !== NativeImaginationPublication.prototype || !issued.has(this))
      throw new Error("Native acknowledgement requires its original issued Main witness.");
    return { brainId: this.delivery.brainId, storagePath: this.storagePath, delivery: this.delivery,
      evidenceId: this.evidenceId, evidenceSha256: this.evidenceSha256 };
  }
  async acknowledged(value: unknown): Promise<void> {
    if (!issued.has(this)) throw new Error("Native acknowledgement has no actual Main witness.");
    const ack = row(value);
    if (Object.keys(ack).sort().join(",") !== "delivery,format,retired,version" ||
        ack.format !== "omni-ultra-inherited-imagination-delivery-ack" || ack.version !== 1 || ack.retired !== true ||
        !sameNativeImaginationDelivery(checkedInheritedImaginationDelivery(ack.delivery), this.delivery))
      throw new Error("Native acknowledgement returned another retained delivery owner.");
    let lostSaveAck: unknown;
    try { await this.store.noteNativePublicationAttempt(this.evidenceId, this.delivery, true); }
    catch (error) {
      const actual = await this.store.read(this.evidenceId);
      if (!actual?.nativeImagination || actual.nativeImagination.state !== "retired" || actual.evidenceSha256 !== this.evidenceSha256 ||
          !sameNativeImaginationDelivery(actual.nativeImagination.delivery, this.delivery)) throw error;
      // Real worker ACK plus the actual durable job proves a lost queue-save
      // acknowledgement, not permission to repeat the retirement/effect.
      lostSaveAck = error;
    }
    await retireNativeImaginationPublicationReceives(this.delivery);
    if (lostSaveAck !== undefined) throw lostSaveAck;
  }
}
