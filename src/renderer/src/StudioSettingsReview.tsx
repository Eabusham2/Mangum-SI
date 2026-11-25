import { useState } from "react";
import type { ToolExecutionResult } from "../../shared/types";
import type { StudioSettingsReview } from "../../shared/studioSettings";
import { toolExecutionPluginApprovalReview } from "./PluginApprovalReview";

const record = (value: unknown): value is Record<string, unknown> => !!value && typeof value === "object" && !Array.isArray(value);

/** Only an exact Main-issued pending action supplies the review, never chat text. */
export function studioSettingsReview(execution: ToolExecutionResult | undefined,
  identity: { brainId: string; toolId?: string; action?: string }): StudioSettingsReview | undefined {
  if (!execution || execution.state !== "approval-required" || !execution.approvalToken || execution.toolId !== identity.toolId ||
      execution.action !== identity.action || !record(execution.output)) return undefined;
  const output = execution.output;
  if (identity.toolId !== "studio.configure" || identity.action !== "change") {
    const nested = toolExecutionPluginApprovalReview({ ...execution, output: output.pluginReview }, identity);
    if (nested?.resolved.toolId !== "studio.configure" || nested.resolved.action !== "change") return undefined;
  }
  if (output.kind !== "omni-settings-review" || output.brainId !== identity.brainId ||
      typeof output.operation !== "string" || typeof output.label !== "string" || !output.label.trim() ||
      !Number.isSafeInteger(output.registryRevision) || typeof output.requiresHumanReview !== "boolean" ||
      !record(output.requested) || !Object.hasOwn(output, "current")) return undefined;
  return output as unknown as StudioSettingsReview;
}

export function StudioSettingsReviewView({ execution, brainId, toolId, action }: {
  execution?: ToolExecutionResult; brainId: string; toolId?: string; action?: string;
}) {
  const review = studioSettingsReview(execution, { brainId, toolId, action });
  const [open, setOpen] = useState(false);
  if (!review) return null;
  return <section className="plugin-approval-review" aria-label="Review app settings change">
    <strong>{review.label}?</strong>
    <details open={open} onToggle={event => setOpen(event.currentTarget.open)}>
      <summary>Exact change &amp; current settings</summary>
      {open ? <pre tabIndex={0}>{JSON.stringify({ operation: review.operation, requested: review.requested, current: review.current }, null, 2)}</pre> : null}
    </details>
  </section>;
}
