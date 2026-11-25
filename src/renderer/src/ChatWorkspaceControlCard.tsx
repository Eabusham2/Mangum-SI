import React, { useEffect, useRef, useState } from "react";
import type { ActionEvent, OmniApi } from "../../shared/types";
import type { ChatMergeReceipt, ChatMergeReview, ChatResourceOperation } from "../../shared/chatWorkspaceControls";
import { FullMergePanel } from "./FullMergePanel";

type Receipt = ChatResourceOperation | ChatMergeReceipt;
export function chatWorkspaceReceipt(event: ActionEvent): Receipt | undefined {
  const value = event.execution?.output;
  if (!value || typeof value !== "object" || Array.isArray(value)) return undefined;
  const receipt = value as Receipt;
  if (receipt.brainId !== event.brainId || typeof receipt.id !== "string" || !/^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$/.test(receipt.id)) return undefined;
  if (event.action.toolId === "studio.resources" && receipt.format === "omni-chat-resource-operation" &&
    ["queued", "applying", "applied", "failed", "cancelled", "interrupted"].includes(receipt.state)) return receipt;
  if (event.action.toolId === "studio.configure" && event.execution?.state === "complete" && event.execution.toolId === event.action.toolId &&
      event.execution.action === event.action.action && receipt.format === "omni-chat-resource-operation" &&
      typeof receipt.settingOperation === "string" && receipt.settingOperation === event.action.arguments.operation &&
      ["queued", "applying", "applied", "failed", "cancelled", "interrupted"].includes(receipt.state)) return receipt;
  if (event.action.toolId === "studio.merge" && receipt.format === "omni-chat-merge-request" &&
    typeof receipt.operationId === "string" && Array.isArray(receipt.parentIds) &&
    ["awaiting-human-confirmation", "starting", "expired", "failed", "preparing", "copying", "assembling", "verifying", "paused", "complete", "cancelled"].includes(receipt.state)) return receipt;
  return undefined;
}
export function chatWorkspaceControlLabel(event: ActionEvent): string | undefined {
  const receipt = chatWorkspaceReceipt(event);
  if (!receipt) return undefined;
  return chatWorkspaceReceiptLabel(receipt);
}
export function chatWorkspaceReceiptLabel(receipt: Receipt): string {
  if (receipt.format === "omni-chat-resource-operation" && receipt.settingOperation) {
    if (receipt.state === "queued") return "Queued · not applied";
    if (receipt.state === "applying") return "Running settings request";
    if (receipt.state === "applied") return "Request completed";
  }
  if (receipt.state === "awaiting-human-confirmation") return "Awaiting your settings confirmation";
  if (receipt.state === "queued") return "Queued · not applied";
  if (receipt.state === "applying") return "Applying settings";
  if (receipt.state === "applied") return "Settings applied";
  if (receipt.state === "complete") return "Merge complete";
  return receipt.state.charAt(0).toUpperCase() + receipt.state.slice(1);
}

/** Existing controls, opened by the person; a stored proposal never starts work on mount. */
export function ChatWorkspaceControlCard({ event, api, onStatus }: { event: ActionEvent; api?: OmniApi; onStatus?: (receipt: Receipt) => void }) {
  const initial = chatWorkspaceReceipt(event);
  if (!initial) return null;
  return <OwnedControlCard key={`${initial.brainId}:${initial.id}`} initial={initial} api={api} onStatus={onStatus} />;
}
function OwnedControlCard({ initial, api, onStatus }: { initial: Receipt; api?: OmniApi; onStatus?: (receipt: Receipt) => void }) {
  const [receipt, setReceipt] = useState(initial), [review, setReview] = useState<ChatMergeReview>();
  const [open, setOpen] = useState(false), [busy, setBusy] = useState(false), [error, setError] = useState("");
  const [resultOpen, setResultOpen] = useState(false);
  const alive = useRef(true);
  useEffect(() => { alive.current = true; return () => { alive.current = false; }; }, []);
  const controls = api?.brain.workspaceControls;
  const refresh = async (): Promise<void> => {
    if (!controls || busy) return;
    setBusy(true); setError("");
    try {
      const latest = receipt.format === "omni-chat-resource-operation"
        ? await controls.resourceStatus(receipt.brainId, receipt.id) : await controls.mergeStatus(receipt.brainId, receipt.id);
      if (!alive.current) return;
      if (latest.id !== receipt.id || latest.brainId !== receipt.brainId) throw new Error("The returned operation belongs to another instance.");
      setReceipt(latest);
      onStatus?.(latest);
      if (latest.state === "applied") window.dispatchEvent(new CustomEvent("omni:workspace-invalidated", { detail: { brainId: receipt.brainId } }));
    } catch (reason) { if (alive.current) setError(reason instanceof Error ? reason.message : "The saved status is unavailable."); }
    finally { if (alive.current) setBusy(false); }
  };
  const showReview = async (): Promise<void> => {
    if (!controls || busy || receipt.format !== "omni-chat-merge-request") return;
    setBusy(true); setError("");
    try {
      const selected = await controls.mergeReview(receipt.brainId, receipt.id);
      if (!alive.current) return;
      if (selected.id !== receipt.id || selected.brainId !== receipt.brainId || selected.operationId !== receipt.operationId ||
        JSON.stringify(selected.parents.map(parent => parent.brainId)) !== JSON.stringify(receipt.parentIds)) throw new Error("The merge review no longer matches this proposal.");
      setReview(selected); setOpen(true);
    } catch (reason) { if (alive.current) setError(reason instanceof Error ? reason.message : "The merge review is unavailable."); }
    finally { if (alive.current) setBusy(false); }
  };
  const general = receipt.format === "omni-chat-resource-operation" && !!receipt.settingOperation;
  const label = receipt.state === "awaiting-human-confirmation" ? "Review settings before merging"
    : receipt.state === "queued" ? general ? "Settings request queued — not applied yet" : "RAM/context change queued — not applied yet"
      : receipt.state === "applied" ? general ? "Settings request completed" : "RAM/context settings applied"
        : `${receipt.format === "omni-chat-merge-request" ? "Merge" : general ? "Settings request" : "RAM/context change"}: ${receipt.state}`;
  return <section className="panel-section" aria-label={receipt.format === "omni-chat-merge-request" ? "Chat merge request" : "Chat resource change"}>
    <p role="status">{label}</p>
    {receipt.error || error ? <p className="full-merge-error" role="alert">{error || receipt.error}</p> : null}
    {receipt.format === "omni-chat-resource-operation" && receipt.result !== undefined ? <details open={resultOpen} onToggle={event => setResultOpen(event.currentTarget.open)}>
      <summary>Recorded result</summary>{resultOpen ? <pre style={{ maxHeight: 320, overflow: "auto", whiteSpace: "pre-wrap", overflowWrap: "anywhere" }}>{JSON.stringify(receipt.result, null, 2)}</pre> : null}
    </details> : null}
    <div className="full-merge-actions">
      {receipt.state === "awaiting-human-confirmation" ? <button type="button" className="button button--primary" disabled={!controls || busy} onClick={() => void showReview()}>Review merge settings</button> : null}
      <button type="button" className="button" disabled={!controls || busy} onClick={() => void refresh()}>{busy ? "Checking…" : "Refresh status"}</button>
    </div>
    {review ? <FullMergePanel key={review.id} summaries={review.summaries} selectedParentIds={review.parents.map(parent => parent.brainId)}
      open={open} onClose={() => setOpen(false)} api={api} chatReview={review}
      onChatReceipt={latest => { if (alive.current && latest.id === receipt.id && latest.brainId === receipt.brainId) { setReceipt(latest); onStatus?.(latest); } }} /> : null}
  </section>;
}
