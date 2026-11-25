import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { studioSettingsReview, StudioSettingsReviewView } from "../src/renderer/src/StudioSettingsReview";
import type { ToolExecutionResult, ActionEvent } from "../src/shared/types";
import { chatToolActivity, chatToolActivityIcon, chatToolActivityStateLabel } from "../src/renderer/src/chatToolActivity";
import { chatWorkspaceReceipt, chatWorkspaceReceiptLabel } from "../src/renderer/src/ChatWorkspaceControlCard";

const receipt: ToolExecutionResult = { id: "pending", toolId: "studio.configure", action: "change", state: "approval-required", approvalToken: "actual-main-token",
  startedAt: "2026-11-15T00:00:00Z", output: { kind: "omni-settings-review", brainId: "owner", operation: "plugins.edit", label: '<edit source>',
    registryRevision: 2, requiresHumanReview: true, requested: { code: "source visible only after expansion" }, current: { revision: 4 } } };
describe("existing settings approval and queued timeline UI", () => {
  it("shows a complete expandable review only for its exact pending action and owner", () => {
    const identity = { brainId: "owner", toolId: "studio.configure", action: "change" };
    expect(studioSettingsReview(receipt, identity)).toMatchObject({ operation: "plugins.edit", registryRevision: 2 });
    for (const wrong of [{ ...identity, brainId: "other" }, { ...identity, action: "inspect" }, { ...identity, toolId: "unrelated" }])
      expect(studioSettingsReview(receipt, wrong)).toBeUndefined();
    expect(studioSettingsReview({ ...receipt, state: "complete" }, identity)).toBeUndefined();
    const html = renderToStaticMarkup(<StudioSettingsReviewView execution={receipt} {...identity} />);
    expect(html).toContain("&lt;edit source&gt;"); expect(html).toContain("Exact change &amp; current settings");
    expect(html).not.toContain("<pre"); expect(html).not.toContain("source visible only after expansion");
  });
  it("uses smart setting-action text and recognizes only matching Main queued receipts", () => {
    const event: ActionEvent = { id: "settings-action", brainId: "owner", state: "complete", createdAt: receipt.startedAt, updatedAt: receipt.startedAt,
      action: { kind: "tool", source: "brain", toolId: "studio.configure", action: "change", arguments: { operation: "brain.configure", arguments: {} } },
      execution: { ...receipt, state: "complete", output: { format: "omni-chat-resource-operation", id: "operation", brainId: "owner", state: "queued",
        settingOperation: "brain.configure", modelLoadedByAction: false, expectedConfigSha256: "a".repeat(64), reviewedConfigSha256: "b".repeat(64), updatedAt: receipt.startedAt } } };
    expect(chatToolActivity(event)).toEqual({ title: "Update app settings", detail: "Brain settings" }); expect(chatToolActivityIcon(event)).toBe("settings");
    expect(chatWorkspaceReceiptLabel(chatWorkspaceReceipt(event)!)).toContain("not applied");
    expect(chatWorkspaceReceipt({ ...event, execution: { ...event.execution!, action: "inspect" } })).toBeUndefined();
    expect(chatWorkspaceReceipt({ ...event, action: { ...event.action, arguments: { operation: "unrelated" } } })).toBeUndefined();
    const refused = { ...event, execution: { ...event.execution!, output: { allowed: false, applied: false } } };
    expect(chatToolActivity(refused).title).toBe("Update app settings");
    expect(chatToolActivityStateLabel(refused)).toBe("Needs resources");
  });
});
