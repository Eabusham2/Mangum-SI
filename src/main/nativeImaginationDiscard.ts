import { randomUUID } from "node:crypto";
import { realpath } from "node:fs/promises";
import { join } from "node:path";
import type { BrowserWindow } from "electron";
import type { NativeImaginationDiscardResult } from "../shared/nativeImaginationDiscard";
import type { ToolInvocation } from "../shared/types";
import type { BrainRepository } from "./brainRepository";
import type { EngineSupervisor, InheritedImaginationDiscardClaim } from "./engineSupervisor";
import { NativeImaginationDiscardApproval, requireNativeImaginationDiscardApproval } from "./nativeImaginationDiscardApproval";
import { persistAuthorizedToolIntent, originalAuthorizedToolIntentReceipt, finishOriginalAuthorizedPlainToolIntent } from "./toolIntentJournal";

interface PendingDiscard {
  claim?: InheritedImaginationDiscardClaim;
  approval?: NativeImaginationDiscardApproval;
  invocation?: ToolInvocation;
  executionId?: string;
  intentPath?: string;
  writeAttempted?: boolean;
  journalComplete?: boolean;
  result?: NativeImaginationDiscardResult;
  pending?: Promise<NativeImaginationDiscardResult>;
}

/** Main's actual operator workflow, independent from Stop and tool automation.
 * An uncertain write/dispatch keeps the SAME target, approval and intent.
 * Process restart does not reconstruct these live permissions from JSON.
 */
export class NativeImaginationDiscardService {
  private readonly operations = new Map<string, PendingDiscard>();
  constructor(private readonly engine: EngineSupervisor, private readonly repository: BrainRepository,
    private readonly requireLoaded: (brainId: string) => void) {}

  discard(brainId: string, streamId: string, neuralActionId: string, window?: BrowserWindow): Promise<NativeImaginationDiscardResult> {
    if (!/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(brainId) || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(streamId) ||
        !/^[a-f0-9]{32}$/.test(neuralActionId)) return Promise.reject(new Error("Select an exact retained media action to discard."));
    const key = JSON.stringify([brainId, streamId, neuralActionId]);
    let operation = this.operations.get(key);
    if (!operation) { operation = {}; this.operations.set(key, operation); }
    if (operation.result) return Promise.resolve(operation.result);
    if (operation.pending) return operation.pending;
    const current = operation;
    const pending = this.run(current, brainId, streamId, neuralActionId, window);
    current.pending = pending;
    void pending.finally(() => { if (current.pending === pending) current.pending = undefined; }).catch(() => undefined);
    return pending;
  }

  private async run(operation: PendingDiscard, brainId: string, streamId: string, neuralActionId: string,
    window?: BrowserWindow): Promise<NativeImaginationDiscardResult> {
    this.requireLoaded(brainId);
    const signal = new AbortController().signal;
    const directory = this.repository.brainDirectory(brainId);
    operation.claim ??= await this.engine.prepareInheritedImaginationDiscard({ brainId, storagePath: directory, streamId, neuralActionId }, signal);
    this.engine.requireInheritedImaginationDiscardClaim(operation.claim);
    const target = operation.claim.target;
    if (!operation.approval) {
      const brain = await this.repository.get(brainId);
      const approval = await NativeImaginationDiscardApproval.confirm(window, target, brain.name);
      if (!approval) {
        // Keep is a known pre-intent negative decision, not an uncertain
        // deletion. Do not pin a dead ChildProcess across a later reload.
        operation.claim = undefined;
        return { discarded: false };
      }
      operation.approval = approval;
    }
    this.requireLoaded(brainId); requireNativeImaginationDiscardApproval(operation.approval, target);
    if (!operation.invocation) {
      operation.invocation = { brainId, toolId: "modality.imagine", action: "discard-retained-data", arguments: { target } };
      operation.executionId = randomUUID();
    }
    const invocation = operation.invocation, executionId = operation.executionId!;
    await this.repository.admitMetadataTransfer(65536, "confirmed native media discard journal");
    this.engine.requireInheritedImaginationDiscardClaim(operation.claim);
    operation.intentPath ??= join(await realpath(directory), "engine", "operational-tool-intents", `${executionId}.json`);
    if (!operation.journalComplete) {
      if (!operation.writeAttempted) {
        operation.writeAttempted = true;
        operation.intentPath = await persistAuthorizedToolIntent(directory, invocation, { id: executionId,
          requestId: `media-discard-${target.discardNonce}`, startedAt: new Date().toISOString(), permission: "ask",
          permissionRevision: "explicit-local-media-discard-v1" });
        operation.journalComplete = true;
      } else {
        // Only a real original writer receipt can recover directory/return
        // ACK loss. No receipt means unresolved custody, NOT another write.
        const path = operation.intentPath;
        const original = originalAuthorizedToolIntentReceipt(invocation, executionId, path);
        operation.intentPath = original.path;
        await finishOriginalAuthorizedPlainToolIntent(directory, invocation, executionId, original.path,
          bytes => this.repository.admitMetadataTransfer(bytes, "original media discard journal completion"));
        operation.journalComplete = true;
      }
    }
    this.requireLoaded(brainId);
    const result = await this.engine.discardPreparedInheritedImagination(operation.claim, operation.approval,
      { invocation, executionId, intentPath: operation.intentPath! }, signal);
    operation.result = { discarded: true, operationId: target.operationId, retiredFiles: result.retiredFiles, retiredBytes: result.retiredBytes };
    // Known retirement no longer needs to pin the old ChildProcess or its
    // private approval. Unknown dispatches retain those exact owners above.
    operation.claim = undefined; operation.approval = undefined; operation.invocation = undefined;
    return operation.result;
  }
}
