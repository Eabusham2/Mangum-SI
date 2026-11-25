import type { ModelToolReview } from "../../shared/modelToolAuthoring";
import type { ToolExecutionResult } from "../../shared/types";
import { toolExecutionPluginApprovalReview } from "./PluginApprovalReview";
import "./pluginManager.css";

function record(value: unknown): value is Record<string, unknown> {
  return value !== null && typeof value === "object" && !Array.isArray(value);
}
const strings = (value: unknown): value is string[] => Array.isArray(value) && value.every(item => typeof item === "string");

/** Presentation only. Approval still uses the exact Main-owned one-use token. */
export function modelToolApprovalReview(execution: ToolExecutionResult | undefined,
  identity: { brainId: string; toolId?: string; action?: string }): ModelToolReview | null {
  if (!execution || execution.state !== "approval-required" || !execution.approvalToken || execution.toolId !== identity.toolId
      || execution.action !== identity.action || !record(execution.output)) return null;
  const output = execution.output;
  let action = identity.action;
  if (identity.toolId !== "studio.tools") {
    const nested = toolExecutionPluginApprovalReview({ ...execution, output: output.pluginReview }, identity);
    if (nested?.resolved.toolId !== "studio.tools") return null;
    action = nested.resolved.action;
  }
  const kind = action === "create" ? "model-tool-addition" : action === "activate" ? "model-tool-activation" : undefined;
  if (!kind || output.kind !== kind || !record(output.review)) return null;
  const value = output.review;
  if (value.kind !== kind || value.brainId !== identity.brainId || typeof value.pluginId !== "string"
      || !/^[a-z0-9][a-z0-9.-]{0,127}$/.test(value.pluginId) || typeof value.contentSha256 !== "string"
      || !/^[a-f0-9]{64}$/.test(value.contentSha256) || typeof value.name !== "string" || !value.name.trim()
      || !record(value.package) || value.package.format !== "omni-plugin-package" || value.package.formatVersion !== 1
      || !record(value.package.manifest) || value.package.manifest.id !== value.pluginId || value.package.manifest.name !== value.name
      || typeof value.activationStartsCode !== "boolean" || !Array.isArray(value.tools)
      || !value.tools.every(item => record(item) && typeof item.id === "string" && typeof item.label === "string" && strings(item.actions))
      || !Array.isArray(value.capabilities) || !value.capabilities.every(item => record(item) && typeof item.toolId === "string"
        && strings(item.actions) && typeof item.reason === "string")
      || !Array.isArray(value.runtimeModules) || !value.runtimeModules.every(item => record(item) && typeof item.id === "string"
        && typeof item.label === "string" && typeof item.dynamicTools === "boolean")) return null;
  return value as unknown as ModelToolReview;
}

export function ModelToolApprovalReviewView({ execution, brainId, toolId, action }: {
  execution: ToolExecutionResult | undefined; brainId: string; toolId?: string; action?: string;
}) {
  const review = modelToolApprovalReview(execution, { brainId, toolId, action });
  if (!review) return null;
  const manifest = review.package.manifest;
  const privileged = Boolean(manifest.backendModules?.length || manifest.applicationModules?.length);
  return <section className="plugin-approval-review" aria-label={review.kind === "model-tool-addition" ? "Review tool addition" : "Review tool activation"}>
    <strong>{review.kind === "model-tool-addition" ? "Add" : "Activate"} {review.name}?</strong>
    <p>New tools appear in Tools &amp; permissions at Ask. Existing Off settings and underlying permissions stay in effect.</p>
    {review.activationStartsCode ? <p>Approval starts sandbox JavaScript to register its tools. Host operations still use their own permissions.</p> : null}
    {privileged ? <p>App and native backend modules are saved but stay off until you enable them in Add-ons.</p> : null}
    {review.tools.length ? <details><summary>Declared tools</summary><ul>{review.tools.map(tool => <li key={tool.id}>
      {tool.label} · <code>{tool.id}</code> · {tool.actions.join(", ")}
    </li>)}</ul></details> : null}
    {review.capabilities.length ? <details><summary>Required capabilities</summary><ul>{review.capabilities.map(capability => <li key={capability.toolId}>
      <code>{capability.toolId}</code> · {capability.actions.join(", ")} · {capability.reason}
    </li>)}</ul></details> : null}
    <details><summary>Complete definition &amp; code</summary><pre tabIndex={0}>{JSON.stringify(review.package, null, 2)}</pre></details>
    <details><summary>Source identity</summary><code>{review.contentSha256}</code></details>
  </section>;
}
