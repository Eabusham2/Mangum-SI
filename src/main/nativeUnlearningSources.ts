import { createHash } from "node:crypto";
import type { HostActionOriginAuthority } from "../shared/hostActionAuthority";
import type { NativeUnlearningJob } from "../shared/nativeUnlearning";
import { nativeCandidateArgumentsJson } from "../shared/nativeCandidateTool";
import { codePointOffsets, type NativeUnlearningSourceCutoffs, type NativeUnlearningSourceSelection, type UnlearningSourceFenceSnapshot } from "../shared/unlearningSources";
import { ConversationLedger, ConversationCleanupHeadConflict, type ConversationCleanupSource,
  type ConversationCleanupTokenCount, type PreparedConversationCleanup } from "./conversationLedger";
import { BrainActivityLedger } from "./brainActivityLedger";
import { classifyNativeUnlearningSources, selectNativeUnlearningSpans } from "./nativeUnlearningSelection";
import type { NativeUnlearningSourceLifecycle, NativeUnlearningSourceOperation, NativeUnlearningSourceTask } from "./nativeUnlearningService";
import type { UnlearningSourceAdmission } from "./unlearningSourceAdmission";
import type { UnlearningSourceFenceStore } from "./unlearningSourceFenceStore";

type SourceRecord = Pick<ConversationCleanupSource, "id" | "logicalId" | "sha256" | "text" | "mode" | "sequence"> & {
  store: NativeUnlearningSourceSelection["store"]; messageId?: string; turnId?: string;
};
interface NativeSourcePage {
  format: "omni-native-unlearning-sources"; version: 1; brainId: string; requestId: string;
  head: { sequence: number; sha256: string }; records: SourceRecord[]; nextBeforeSequence: number | null;
  nativeReplay?: NativeUnlearningSourceCutoffs["nativeReplay"];
  nativeReplaySources?: NativeUnlearningSourceCutoffs["nativeReplaySources"];
}
interface EvidenceSources {
  unlearningInventory(afterId?: string, limit?: number): Promise<{ records: Array<{ id: string; logicalId: string; sha256: string; text: string; turnId?: string; actionEventId?: string }>; nextAfterId?: string }>;
  applyUnlearning(selected: readonly { id: string; sha256: string }[], operationId: string, requireCurrent: () => Promise<void>): Promise<{
    removedEvidence: number; removedJobs: number; tombstonedEffects: number; committed: true;
  }>;
}
type FenceApi = Pick<UnlearningSourceFenceStore, "read" | "path" | "fileSha256" | "assertCurrent" | "markHostClean" | "markNativeClean" | "cancelSelection"> & {
  begin(brainId: string, operationId: string, initialCutoffs?: NativeUnlearningSourceCutoffs): Promise<UnlearningSourceFenceSnapshot>;
  commitSelection(expected: UnlearningSourceFenceSnapshot, selected: NativeUnlearningSourceSelection[], cutoffs: NativeUnlearningSourceCutoffs,
    options: { chatConsent: "accepted" | "declined"; unknownReplayState: UnlearningSourceFenceSnapshot["unknownReplayState"]; replanBeforeWrite?: true }): Promise<UnlearningSourceFenceSnapshot>;
};
export interface NativeUnlearningSourcesDependencies {
  brainDirectory(brainId: string): string;
  fences: FenceApi;
  pause(brainId: string): { drained: Promise<void>; release(): void };
  waitOriginOutput(brainId: string, turnId: string | undefined, signal: AbortSignal): Promise<void>;
  deferWrite<T>(brainId: string, work: () => Promise<T>, signal: AbortSignal): Promise<T>;
  checkResources(brainId: string, bytes: number, purpose: string): Promise<void>;
  native(method: "weight_unlearning_sources" | "weight_unlearning_count_tokens" | "weight_unlearning_prepare_sources" | "weight_unlearning_apply",
    params: Record<string, unknown>, task: NativeUnlearningSourceTask, admission?: UnlearningSourceAdmission): Promise<unknown>;
  beginNative(params: Record<string, unknown>, task: NativeUnlearningSourceTask): Promise<UnlearningSourceAdmission>;
  evidence(brainId: string): EvidenceSources;
  retireReferences(brainId: string, turns: ReadonlySet<string>): void;
}
interface SourceOperation {
  handle: NativeUnlearningSourceOperation;
  pause: ReturnType<NativeUnlearningSourcesDependencies["pause"]>;
  fence?: UnlearningSourceFenceSnapshot;
  previousFence?: UnlearningSourceFenceSnapshot;
  admission?: UnlearningSourceAdmission;
  authorities?: [HostActionOriginAuthority, HostActionOriginAuthority];
  frozen?: NativeSourcePage;
  selected?: NativeUnlearningSourceSelection[];
  affectedTurns: Set<string>;
  result?: { chatCleanup: NativeUnlearningJob["chatCleanup"]; sourceCleanup: NativeUnlearningJob["sourceCleanup"] };
  committedHostHead?: { headSequence: number; headSha256: string };
  selectionUncertain?: boolean;
}
const SHA = /^[a-f0-9]{64}$/;
const hash = (value: string): string => createHash("sha256").update(value).digest("hex");
const part = (operationId: string, value: string): string => hash(`${operationId}\0${value}`);
function checkedPage(value: unknown, brainId: string, requestId: string): NativeSourcePage {
  const page = value as NativeSourcePage;
  if (!page || page.format !== "omni-native-unlearning-sources" || page.version !== 1 || page.brainId !== brainId || page.requestId !== requestId ||
      !Number.isSafeInteger(page.head?.sequence) || page.head.sequence < 0 || !SHA.test(page.head.sha256) || !Array.isArray(page.records) ||
      page.nextBeforeSequence !== null && (!Number.isSafeInteger(page.nextBeforeSequence) || page.nextBeforeSequence < 1))
    throw new Error("Native source census lost its exact loaded owner, head or cursor.");
  const seen = new Set<string>();
  for (const row of page.records) {
    if (!row || !["native-message", "native-action", "native-trace"].includes(row.store) || typeof row.id !== "string" || !row.id ||
        typeof row.logicalId !== "string" || !row.logicalId || !SHA.test(row.sha256) || typeof row.text !== "string" || seen.has(row.id) ||
        !Number.isSafeInteger(row.sequence) || row.sequence < 1 || row.sequence > page.head.sequence ||
        !["spans", "whole-record"].includes(row.mode)) throw new Error("Native source inventory contains a forged or incompatible record.");
    seen.add(row.id);
  }
  return page;
}
function exactNativeSpans(text: string, spans: NonNullable<NativeUnlearningSourceSelection["spans"]>) {
  const offsets = codePointOffsets(text, spans);
  for (let index = 0; index < spans.length; index++) if (hash(text.slice(offsets[index]!.start, offsets[index]!.end)) !== spans[index]!.textSha256)
    throw new Error("The selected host bytes do not match their exact native message mirror.");
  const merged: Array<{ start: number; end: number; placeholder?: boolean }> = [];
  for (const span of spans) {
    const previous = merged.at(-1);
    if (previous && previous.end === span.start && (previous.placeholder !== false) === (span.placeholder !== false)) previous.end = span.end;
    else merged.push({ start: span.start, end: span.end, ...(span.placeholder === undefined ? {} : { placeholder: span.placeholder }) });
  }
  const positions = codePointOffsets(text, merged);
  return merged.map((span, index) => ({ ...span, textSha256: hash(text.slice(positions[index]!.start, positions[index]!.end)) }));
}

/** Consent-scoped cleanup of the selected brain's stored chat sources. This
 * class never opens original source files, vaults, other brains or backups. */
export class NativeUnlearningSources implements NativeUnlearningSourceLifecycle {
  private readonly operations = new Map<NativeUnlearningSourceOperation, SourceOperation>();
  constructor(private readonly dependencies: NativeUnlearningSourcesDependencies) {}
  begin(brainId: string, operationId: string): NativeUnlearningSourceOperation {
    const handle = Object.freeze({ brainId, operationId });
    this.operations.set(handle, { handle, pause: this.dependencies.pause(brainId), affectedTurns: new Set() }); return handle;
  }
  private operation(handle: NativeUnlearningSourceOperation): SourceOperation {
    const operation = this.operations.get(handle);
    if (!operation || operation.handle !== handle) throw new Error("Source cleanup has no exact live main-owned operation.");
    return operation;
  }
  admissionFor(authority?: HostActionOriginAuthority): UnlearningSourceAdmission | undefined {
    if (!authority) return undefined;
    for (const operation of this.operations.values()) if (operation.authorities?.includes(authority)) return operation.admission;
    return undefined;
  }
  private async fileHash(operation: SourceOperation): Promise<string> {
    return this.dependencies.fences.fileSha256(operation.fence!);
  }
  private async activate(operation: SourceOperation, task: NativeUnlearningSourceTask): Promise<void> {
    operation.admission?.close(); delete operation.admission;
    const requestId = part(operation.handle.operationId, `private-source-scope:${operation.fence!.revision}`);
    operation.admission = await this.dependencies.beginNative({ brainId: operation.handle.brainId, requestId,
      operationId: operation.handle.operationId, fenceSha256: await this.fileHash(operation) }, task);
    operation.authorities = [task.authority, task.cleanupAuthority];
  }
  async ready(handle: NativeUnlearningSourceOperation, task: NativeUnlearningSourceTask): Promise<void> {
    const operation = this.operation(handle);
    await this.dependencies.waitOriginOutput(handle.brainId, task.context?.chatTurnId, task.signal);
    await operation.pause.drained; await task.requireCurrent();
    await this.dependencies.deferWrite(handle.brainId, async () => {
      await task.requireCurrent();
      const requestId = part(handle.operationId, "freeze-native-replay"), page = checkedPage(await this.dependencies.native("weight_unlearning_sources",
        { brainId: handle.brainId, requestId, limit: 1 }, task), handle.brainId, requestId);
      if (!page.nativeReplay) throw new Error("The actual pre-forget replay frontier is unavailable; no cutoff is guessed.");
      operation.frozen = page;
      operation.previousFence = await this.dependencies.fences.read(handle.brainId);
      operation.fence = await this.dependencies.fences.begin(handle.brainId, handle.operationId, {
        nativeConversation: { headSequence: page.head.sequence, headSha256: page.head.sha256 }, nativeReplay: page.nativeReplay,
        ...(page.nativeReplaySources ? { nativeReplaySources: page.nativeReplaySources } : {}) });
      await this.activate(operation, task);
    }, task.signal);
  }
  private async classify(operation: SourceOperation, row: SourceRecord, target: string, task: NativeUnlearningSourceTask): Promise<NativeUnlearningSourceSelection | undefined> {
    const handle = operation.handle, requestId = part(handle.operationId, `${row.store}:${row.id}:${row.sha256}`), alias = part(requestId, "source");
    const input = { brainId: handle.brainId, requestId, target, records: [{ id: alias, sha256: row.sha256, text: row.text }], signal: task.signal,
      requireCurrent: task.requireCurrent, admit: async (bytes: number) => { await task.requireCurrent(); await this.dependencies.checkResources(handle.brainId, bytes, "Private chat-source relevance selection"); } };
    const session = { assertCurrent: task.requireCurrent, complete: (prompt: string) => task.sample(prompt, requestId), close: () => undefined };
    const result = row.mode === "spans" ? await selectNativeUnlearningSpans(input, session) : await classifyNativeUnlearningSources(input, session);
    const decision = result.decisions[0]!;
    if (decision.decision === "uncertain") {
      operation.selectionUncertain = true; if (row.turnId) operation.affectedTurns.add(row.turnId);
      return { store: row.store, id: row.id, logicalId: row.logicalId, sha256: row.sha256, suppress: true, eligibilityOnly: true,
        ...(row.turnId ? { turnId: row.turnId } : {}) };
    }
    if (decision.decision === "keep") return undefined;
    if (row.turnId) operation.affectedTurns.add(row.turnId);
    return { store: row.store, id: row.id, logicalId: row.logicalId, sha256: row.sha256, ...(row.turnId ? { turnId: row.turnId } : {}),
      ...("spans" in decision ? { spans: decision.spans.map(span => ({ ...span })) } : { suppress: true as const }) };
  }
  private async nativeInventory(operation: SourceOperation, task: NativeUnlearningSourceTask): Promise<{ records: SourceRecord[]; head: NativeSourcePage["head"] }> {
    const records: SourceRecord[] = []; let before: number | undefined, head: NativeSourcePage["head"] | undefined;
    for (;;) {
      const requestId = part(operation.handle.operationId, `native-census:${before ?? "head"}`), page = checkedPage(await this.dependencies.native("weight_unlearning_sources",
        { brainId: operation.handle.brainId, requestId, limit: 32, ...(before ? { beforeSequence: before } : {}) }, task, operation.admission), operation.handle.brainId, requestId);
      if (head && (head.sequence !== page.head.sequence || head.sha256 !== page.head.sha256)) throw new Error("Native history changed during exact source census.");
      head ??= page.head;
      await this.dependencies.checkResources(operation.handle.brainId, records.reduce((sum, row) => sum + Buffer.byteLength(row.text) * 4 + 1024, 0) +
        page.records.reduce((sum, row) => sum + Buffer.byteLength(row.text) * 4 + 1024, 0), "Retained native source census");
      records.push(...page.records);
      if (page.nextBeforeSequence === null) break;
      if (before !== undefined && page.nextBeforeSequence >= before) throw new Error("Native source census did not advance.");
      before = page.nextBeforeSequence;
    }
    return { records, head: head! };
  }
  async select(handle: NativeUnlearningSourceOperation, target: string, consent: boolean, task: NativeUnlearningSourceTask) {
    const operation = this.operation(handle); if (!operation.fence || !operation.frozen) throw new Error("Sources were not frozen before private selection.");
    await task.requireCurrent();
    const ledger = await ConversationLedger.open(this.dependencies.brainDirectory(handle.brainId), handle.brainId);
    const activity = await BrainActivityLedger.open(this.dependencies.brainDirectory(handle.brainId), handle.brainId);
    try {
      await task.requireCurrent(); await this.dependencies.checkResources(handle.brainId, ledger.cleanupMemoryBytes() + activity.unlearningMemoryBytes(), "Exact chat cleanup writer plan");
      const turnId = task.context?.chatTurnId;
      if (!turnId) throw new Error("The request has no main-owned original chat turn; no suffix is guessed.");
      const anchor = ledger.cleanupRequestAnchor(turnId); operation.affectedTurns.add(turnId);
      const selected: NativeUnlearningSourceSelection[] = []; let before: number | undefined;
      for (;;) {
        const page = ledger.cleanupInventory(before, 64);
        for (const row of page.records) if (!row.pendingDelivery && (!consent || row.sequence < anchor.sequence)) {
          const choice = await this.classify(operation, row, target, task); if (choice) selected.push(choice);
        }
        if (page.nextBeforeSequence === undefined) break; before = page.nextBeforeSequence;
      }
      before = undefined;
      for (;;) {
        const page = activity.unlearningInventory(before, 64);
        for (const row of page.records) {
          const choice = await this.classify(operation, { ...row, store: "activity-journal", mode: "whole-record" }, target, task);
          if (choice) selected.push(choice);
        }
        if (page.nextBeforeSequence === undefined) break; before = page.nextBeforeSequence;
      }
      const evidence = this.dependencies.evidence(handle.brainId); let afterId: string | undefined;
      const evidenceIdentities: Array<{ id: string; logicalId: string; sha256: string; turnId?: string }> = [];
      for (;;) {
        const page = await evidence.unlearningInventory(afterId, 32);
        for (const row of page.records) {
          evidenceIdentities.push({ id: row.id, logicalId: row.logicalId, sha256: row.sha256, ...(row.turnId ? { turnId: row.turnId } : {}) });
          if (consent && row.turnId === turnId) { selected.push({ store: "host-evidence", id: row.id, logicalId: row.logicalId, sha256: row.sha256,
            turnId: row.turnId, suppress: true }); continue; }
          const choice = await this.classify(operation, { ...row, store: "host-evidence", sequence: 0, mode: "whole-record" }, target, task);
          if (choice) selected.push(choice);
        }
        if (!page.nextAfterId) break;
        if (page.nextAfterId === afterId) throw new Error("Evidence source census did not advance."); afterId = page.nextAfterId;
      }
      const native = await this.nativeInventory(operation, task), nativeAnchor = native.records.find(row => row.store === "native-message" && row.messageId === anchor.messageId && row.turnId === turnId);
      if (consent && !nativeAnchor) throw new Error("The actual deletion request has no exact native mirror; cleanup remains pending.");
      const exactMirrors = new Set<string>(), hostMessages = new Map(selected.filter(row => row.store === "host-message" && !row.eligibilityOnly && row.spans)
        .map(row => [row.logicalId, row]));
      for (const row of native.records) if (!consent || row.sequence < nativeAnchor!.sequence) {
        const host = row.store === "native-message" ? hostMessages.get(row.logicalId) : undefined;
        if (host) {
          if (host.turnId !== row.turnId) throw new Error("The selected message mirror has another actual turn.");
          selected.push({ store: row.store, id: row.id, logicalId: row.logicalId, sha256: row.sha256,
            ...(row.turnId ? { turnId: row.turnId } : {}), spans: exactNativeSpans(row.text, host.spans!) });
          exactMirrors.add(row.id);
        } else { const choice = await this.classify(operation, row, target, task); if (choice) selected.push(choice); }
      }
      let replan = false, effectiveTask = task;
      for (;;) {
        await effectiveTask.requireCurrent();
        let prepared: PreparedConversationCleanup | undefined;
        if (consent) {
          const plan = ledger.planCleanup(handle.operationId, selected.filter(row => !row.eligibilityOnly), turnId, task.context?.actionEventId ? [`action:${task.context.actionEventId}`] : []);
          const tokenCount = await this.dependencies.native("weight_unlearning_count_tokens", { brainId: handle.brainId, requestId: plan.tokenRequestId, blocks: plan.blocks }, effectiveTask, operation.admission) as ConversationCleanupTokenCount;
          prepared = ledger.finalizeCleanup(plan, tokenCount);
        }
        const hostHead = ledger.summary(), cutoffs: NativeUnlearningSourceCutoffs = { ...operation.fence.cutoffs,
          hostConversation: prepared ? { ...prepared.head } : { headSequence: hostHead.headSequence, headSha256: hostHead.headSha256 },
          nativeConversation: { headSequence: native.head.sequence, headSha256: native.head.sha256,
            ...(consent ? { suffixStartSequence: nativeAnchor!.sequence } : {}) } };
        const additions = prepared ? [...selected.filter(row => row.eligibilityOnly || !row.store.startsWith("host-") || row.store === "host-evidence"), ...prepared.selected] : [...selected];
        if (consent) {
          const group = part(handle.operationId, "request-suffix");
          const suffixTurns = new Set(prepared!.selected.filter(row => row.collapseGroupId === group && row.turnId).map(row => row.turnId!));
          for (const turn of suffixTurns) operation.affectedTurns.add(turn);
          for (const row of evidenceIdentities) if (row.turnId && suffixTurns.has(row.turnId)) {
            // Inclusive suffix consent applies to its actual completed-result
            // sidecars as well, even when a classifier kept a generic result.
            for (let index = additions.length - 1; index >= 0; index--) if (additions[index]!.store === "host-evidence" && additions[index]!.id === row.id) additions.splice(index, 1);
            additions.push({ store: "host-evidence", ...row, suppress: true });
          }
          for (const row of native.records.filter(row => row.sequence >= nativeAnchor!.sequence)) {
            let length = 0; for (const _character of row.text) length++;
            additions.push({ store: row.store, id: row.id, logicalId: row.logicalId, sha256: row.sha256, collapseGroupId: group, ...(row.turnId ? { turnId: row.turnId } : {}),
              ...(row.store === "native-message" && length ? { spans: [{ start: 0, end: length, textSha256: hash(row.text), placeholder: row.id === nativeAnchor!.id }] } : { suppress: true }) });
            if (row.turnId) operation.affectedTurns.add(row.turnId);
          }
        }
        const nativeSelected = additions.filter(row => row.store.startsWith("native-"));
        const currentNativeIds = new Set<string>();
        for (const source of nativeSelected) {
          const key = `${source.id}\0${source.sha256}`;
          if (currentNativeIds.has(key)) throw new Error("The current native source has incompatible duplicate cleanup plans."); currentNativeIds.add(key);
          if (source.spans) {
            const row = native.records.find(row => row.id === source.id)!;
            const mirror = exactMirrors.has(source.id) ? prepared?.selected.find(row => row.store === "host-message" && row.logicalId === source.logicalId) : undefined;
            source.spans = exactNativeSpans(row.text, mirror?.spans ?? source.spans);
            if (mirror?.collapseGroupId) source.collapseGroupId = mirror.collapseGroupId;
          }
        }
        if (consent) {
          const requestId = part(handle.operationId, `native-plan:${operation.fence.revision}:${prepared!.head.headSha256}`);
          const params = { brainId: handle.brainId, requestId, operationId: handle.operationId, selected: nativeSelected, cutoffs };
          const result = await this.dependencies.native("weight_unlearning_prepare_sources", params, effectiveTask, operation.admission) as {
            format: string; version: number; brainId: string; requestId: string; operationId: string; inputSha256: string;
            planSha256: string; selected: NativeUnlearningSourceSelection[]; parameterChecksumBefore: string; parameterChecksumAfter: string;
          };
          if (result.format !== "omni-native-unlearning-source-plan" || result.version !== 1 || result.brainId !== handle.brainId || result.requestId !== requestId ||
              result.operationId !== handle.operationId || result.inputSha256 !== hash(nativeCandidateArgumentsJson(params)) ||
              result.planSha256 !== hash(nativeCandidateArgumentsJson({ brainId: handle.brainId, operationId: handle.operationId, selected: result.selected, cutoffs })) ||
              !SHA.test(result.parameterChecksumBefore) || result.parameterChecksumBefore !== result.parameterChecksumAfter ||
              !Array.isArray(result.selected) || result.selected.length !== nativeSelected.length || result.selected.some((row, index) => {
                const { replacementSha256, ...original } = row; return (row.eligibilityOnly ? replacementSha256 !== undefined : !SHA.test(replacementSha256 ?? "")) ||
                  nativeCandidateArgumentsJson(original) !== nativeCandidateArgumentsJson({ ...nativeSelected[index]! });
              })) throw new Error("Native cleanup preparation changed the exact selected sources or learned parameters.");
          additions.splice(0, additions.length, ...additions.filter(row => !row.store.startsWith("native-")), ...result.selected);
        } else {
          // A declined cleanup is a negative learning rule, never a deferred
          // deletion proposal that another later Yes could activate.
          additions.splice(0, additions.length, ...additions.map(row => ({ store: row.store, id: row.id, logicalId: row.logicalId,
            sha256: row.sha256, ...(row.turnId ? { turnId: row.turnId } : {}), suppress: true as const, eligibilityOnly: true as const })));
        }
        operation.fence = await this.dependencies.fences.commitSelection(operation.fence, additions, cutoffs, {
          chatConsent: consent ? "accepted" : "declined", unknownReplayState: operation.fence.unknownReplayState === "unresolved" ||
            operation.frozen.nativeReplay!.count || operation.frozen.nativeReplaySources?.some(row => row.count > 0) ? "unresolved" : "none",
          ...(replan ? { replanBeforeWrite: true } : {}) });
        // The policy is now committing. Stop may skip later weight work, but
        // cannot split this already-authorized host/native source transaction.
        // Permission/origin/unload revocation still ends the original scope.
        const committingTask: NativeUnlearningSourceTask = { ...task, signal: task.cleanupAuthority.signal,
          requireCurrent: task.requireCleanupCurrent };
        effectiveTask = committingTask;
        await committingTask.requireCurrent(); await this.activate(operation, committingTask);
        let receipt: NonNullable<NativeUnlearningJob["chatCleanup"]>["receipt"];
        if (consent) {
          try { receipt = ledger.commitCleanup(prepared!, operation.fence); }
          catch (error) {
            if (error instanceof ConversationCleanupHeadConflict) { replan = true; continue; }
            const committed = ledger.cleanupReceipt(handle.operationId);
            if (!committed || committed.sourceFenceRevision !== operation.fence.revision || committed.selectionSha256 !== operation.fence.selectionSha256) throw error;
            receipt = committed;
          }
          await evidence.applyUnlearning(additions.filter(row => row.store === "host-evidence" && !row.eligibilityOnly)
            .map(row => ({ id: row.id, sha256: row.sha256 })), handle.operationId, committingTask.requireCurrent);
          const journals = additions.filter(row => row.store === "activity-journal" && !row.eligibilityOnly);
          if (journals.length) await activity.applyUnlearning(journals.map(row => ({ id: row.id, sha256: row.sha256 })), handle.operationId, committingTask.requireCurrent);
        }
        operation.fence = await this.dependencies.fences.markHostClean(operation.fence);
        await this.activate(operation, committingTask);
        const requestId = part(handle.operationId, `native-apply:${operation.fence.revision}`);
        const applied = await this.dependencies.native("weight_unlearning_apply", { brainId: handle.brainId, requestId, fenceSha256: await this.fileHash(operation) }, committingTask, operation.admission) as {
          format: string; version: number; brainId: string; requestId: string; revision: number; selectionSha256: string;
          parameterChecksumBefore: string; parameterChecksumAfter: string; committed: boolean; unknownReplayState: "none" | "unresolved" | "resolved";
        };
        if (applied.format !== "omni-native-unlearning-source-cleanup" || applied.version !== 1 || applied.brainId !== handle.brainId || applied.requestId !== requestId ||
            applied.revision !== operation.fence.revision || applied.selectionSha256 !== operation.fence.selectionSha256 || applied.committed !== true ||
            !SHA.test(applied.parameterChecksumBefore) || applied.parameterChecksumAfter !== applied.parameterChecksumBefore ||
            applied.unknownReplayState !== operation.fence.unknownReplayState)
          throw new Error("Native source cleanup did not confirm the exact approved selection without weight changes.");
        operation.fence = await this.dependencies.fences.markNativeClean(operation.fence);
        operation.admission?.close(); delete operation.admission;
        this.dependencies.retireReferences(handle.brainId, operation.affectedTurns); operation.selected = additions;
        const after = ledger.summary(); operation.committedHostHead = { headSequence: after.headSequence, headSha256: after.headSha256 };
        operation.result = { chatCleanup: consent ? { state: "complete", receipt } : { state: "declined" },
          sourceCleanup: { state: applied.unknownReplayState === "unresolved" || operation.selectionUncertain ? "pending" : "complete", revision: operation.fence.revision,
            selectionSha256: operation.fence.selectionSha256, automaticRelearningBlocked: true, unknownReplayState: applied.unknownReplayState } };
        return operation.result;
      }
    } finally { ledger.close(); activity.close(); }
  }
  async finish(handle: NativeUnlearningSourceOperation, consent: boolean, task: NativeUnlearningSourceTask) {
    const operation = this.operation(handle); if (!operation.result || !operation.fence) throw new Error("Source cleanup has not committed.");
    return this.dependencies.deferWrite(handle.brainId, async () => {
      await task.requireCurrent(); await this.dependencies.fences.assertCurrent(operation.fence!);
      const ledger = await ConversationLedger.open(this.dependencies.brainDirectory(handle.brainId), handle.brainId);
      try {
        ledger.integrity();
        if (consent) {
          const latest = new Map((operation.selected ?? []).filter(row => row.store.startsWith("host-") && row.store !== "host-evidence" && !row.eligibilityOnly)
            .map(row => [row.logicalId, row]));
          let before: number | undefined;
          for (;;) {
            const page = ledger.cleanupInventory(before, 64);
            for (const row of page.records) {
              const source = latest.get(row.logicalId);
              if (source && row.sha256 !== source.replacementSha256) throw new Error("An old selected chat source reappeared after cleanup.");
            }
            if (page.nextBeforeSequence === undefined) break; before = page.nextBeforeSequence;
          }
          const native = await this.nativeInventory(operation, task), approved = new Map(operation.fence!.selected.filter(row => row.store.startsWith("native-") && !row.eligibilityOnly)
            .map(row => [row.logicalId, row]));
          for (const row of native.records) {
            const source = approved.get(row.logicalId);
            if (source && row.sha256 !== source.replacementSha256) throw new Error("An old selected native chat source reappeared after cleanup.");
          }
        }
      } finally { ledger.close(); }
      return operation.result!;
    }, task.signal);
  }
  async cancel(handle: NativeUnlearningSourceOperation, _task: NativeUnlearningSourceTask): Promise<boolean> {
    const operation = this.operation(handle), current = await this.dependencies.fences.read(handle.brainId);
    if (!current) return !operation.fence;
    if (current.operationId !== handle.operationId || current.state !== "selecting" || current.hostClean || current.nativeClean) return false;
    await this.dependencies.fences.cancelSelection(current, operation.previousFence);
    operation.admission?.close(); delete operation.admission; return true;
  }
  release(handle: NativeUnlearningSourceOperation): void {
    const operation = this.operations.get(handle); if (!operation) return;
    operation.admission?.close(); operation.pause.release(); this.operations.delete(handle);
  }
}
