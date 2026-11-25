import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import { ModelToolApprovalReviewView, modelToolApprovalReview } from "../src/renderer/src/ModelToolApprovalReview";
import { modelToolJavascriptExample, type ModelToolReview } from "../src/shared/modelToolAuthoring";
import type { ToolExecutionResult } from "../src/shared/types";

function fixture(action: "create" | "activate" = "create") {
  const packageValue = modelToolJavascriptExample(); packageValue.manifest.id = "modeltool.fixture";
  const kind = action === "create" ? "model-tool-addition" : "model-tool-activation";
  const review: ModelToolReview = { kind, brainId: "brain-one", pluginId: packageValue.manifest.id, contentSha256: "a".repeat(64),
    name: packageValue.manifest.name, package: packageValue, tools: [{ id: "extension.fixture", label: "Text statistics", actions: ["measure"] }],
    capabilities: [{ toolId: "system.files", actions: ["read"], reason: "Read an explicitly selected file." }],
    runtimeModules: [{ id: "text-tools", label: "Text tools", dynamicTools: true }], activationStartsCode: true };
  const execution: ToolExecutionResult = { id: "execution", toolId: "studio.tools", action, state: "approval-required", startedAt: new Date(0).toISOString(),
    approvalToken: "inert-token", output: { kind, review } };
  return { review, execution, identity: { brainId: "brain-one", toolId: "studio.tools", action } };
}

describe("model tool creation in the existing approval UI", () => {
  it.each(["create", "activate"] as const)("renders complete %s source and access without executing it", action => {
    const f = fixture(action);
    expect(modelToolApprovalReview(f.execution, f.identity)).toEqual(f.review);
    const html = renderToStaticMarkup(<ModelToolApprovalReviewView execution={f.execution} {...f.identity} />);
    expect(html).toContain(action === "create" ? "Add Text statistics?" : "Activate Text statistics?");
    expect(html).toContain("Tools &amp; permissions at Ask");
    expect(html).toContain("Approval starts sandbox JavaScript");
    expect(html).toContain("Complete definition &amp; code");
    expect(html).toContain("runtime.registerTool"); expect(html).toContain("Source identity");
    expect(html).toContain("system.files"); expect(html).toContain("Read an explicitly selected file.");
  });

  it("displays arbitrary source only as escaped text, including app/native modules", () => {
    const f = fixture(); f.review.package.manifest.name = f.review.name = '<script>alert("source")</script>';
    f.review.package.manifest.applicationModules = [{ id: "full-app", title: "Full app", description: "Trusted Main extension", script: "arbitrary full app source" }] as never;
    const html = renderToStaticMarkup(<ModelToolApprovalReviewView execution={f.execution} {...f.identity} />);
    expect(html).toContain("&lt;script&gt;"); expect(html).not.toContain("<script>");
    expect(html).toContain("arbitrary full app source"); expect(html).toContain("stay off until you enable them in Add-ons");
  });

  it("does not project a different brain, invocation, missing approval, or completion as authority", () => {
    const f = fixture();
    expect(modelToolApprovalReview(f.execution, { ...f.identity, brainId: "other" })).toBeNull();
    expect(modelToolApprovalReview(f.execution, { ...f.identity, action: "activate" })).toBeNull();
    expect(modelToolApprovalReview({ ...f.execution, approvalToken: undefined }, f.identity)).toBeNull();
    expect(modelToolApprovalReview({ ...f.execution, state: "complete" }, f.identity)).toBeNull();
    expect(modelToolApprovalReview({ ...f.execution, toolId: "external.fake" }, { ...f.identity, toolId: "external.fake" })).toBeNull();
    f.review.package.manifest.id = "other-package";
    expect(modelToolApprovalReview(f.execution, f.identity)).toBeNull();
  });

  it("accepts a plugin-wrapped creator only with its exact resolved operation review", () => {
    const f = fixture();
    const toolId = "plugin.example.wrapper.creator", action = "request";
    f.execution.toolId = toolId; f.execution.action = action;
    const output = f.execution.output as Record<string, unknown>;
    output.pluginReview = { kind: "plugin-nested-operation", pluginId: "example.wrapper", pluginName: "Creator wrapper",
      contentSha256: "b".repeat(64), outer: { toolId, action }, resolved: { toolId: "studio.tools", action: "create", arguments: { package: f.review.package } },
      permissionSources: [{ toolId, level: "full", inherited: false }, { toolId: "studio.tools", level: "auto", inherited: true }] };
    expect(modelToolApprovalReview(f.execution, { ...f.identity, toolId, action })).toEqual(f.review);
    (output.pluginReview as { resolved: { toolId: string } }).resolved.toolId = "other.tool";
    expect(modelToolApprovalReview(f.execution, { ...f.identity, toolId, action })).toBeNull();
  });
});
