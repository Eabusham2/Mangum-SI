/** Renderer/helper contracts only: no brain construction, loading, worker or engine. */
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { describe, expect, it } from "vitest";
import type { LearningTask } from "../src/shared/learning";
import type { BuildResourceSelection } from "../src/shared/types";
import { MangumGuidanceChoice, MangumImportedGuidance } from "../src/renderer/src/MangumGuidanceChoice";
import {
  MANGUM_GUIDANCE_REQUEST_ID, MANGUM_GUIDANCE_TEXT, mangumGuidancePresentation,
  mergeMangumGuidanceTask, runMangumGuidanceLearning, stageMangumGuidance,
  type MangumGuidanceApi
} from "../src/renderer/src/mangumGuidance";

const selection: BuildResourceSelection = { id: "host-guidance", kind: "files", label: "Pasted text", itemCount: 1, fileCount: 1, bytes: 6400 };
const task = (patch: Partial<LearningTask> = {}): LearningTask => ({
  format: "omni-learning-task", version: 1, id: "saved-guidance-task", brainId: "imported-copy",
  requestId: MANGUM_GUIDANCE_REQUEST_ID, requestSha256: "inert-contract-only", kind: "specific-learn",
  state: "queued", createdAt: "2026-12-05T00:00:00.000Z", updatedAt: "2026-12-05T00:00:00.000Z", revision: 1,
  policy: { revision: 1, sha256: "inert-policy-only", constraints: {}, instructions: "", changedAt: "2026-12-05T00:00:00.000Z", changedBy: "user" },
  sources: [{ id: "source", kind: "selection", label: "Guidance", state: "pending" }],
  phase: "queued", label: "Selected sources queued for learning", epochs: 1, pendingQuestions: [], traversalComplete: false, ...patch
});
function boundary(saved: LearningTask[] = []) {
  const calls: Array<{ method: string; value?: unknown }> = [];
  const api: MangumGuidanceApi = {
    data: { stageBuildText: async text => { calls.push({ method: "stage", value: text }); return selection; } },
    learning: {
      list: async brainId => { calls.push({ method: "list", value: brainId }); return saved; },
      get: async () => saved[0] ?? task(),
      start: async request => { calls.push({ method: "start", value: request }); return task(); },
      resume: async (brainId, taskId) => { calls.push({ method: "resume", value: { brainId, taskId } }); return task(); },
      pause: async () => task({ state: "paused" }), stop: async () => task({ state: "stopped" }),
      onEvent: () => () => {}
    }
  };
  return { api, calls };
}

describe("optional Mangum learned guidance", () => {
  it("stages versioned lesson text without starting learning and preserves the host-owned identity", async () => {
    const host = boundary();
    const staged = await stageMangumGuidance(host.api.data);
    expect(staged).toMatchObject({ id: "host-guidance", kind: "files", itemCount: 1, fileCount: 1, bytes: 6400 });
    expect(staged.label).toContain("System prompt");
    expect(host.calls).toEqual([{ method: "stage", value: MANGUM_GUIDANCE_TEXT }]);
  });

  it("prepares the imported copy only on explicit submission and sends the staged identity to native learning", async () => {
    const host = boundary(), retained: BuildResourceSelection[] = [];
    const result = await runMangumGuidanceLearning({ brainId: "imported-copy", api: host.api,
      onPrepare: async () => { host.calls.push({ method: "prepare-imported-copy" }); }, onStaged: value => retained.push(value) });
    expect(host.calls.map(call => call.method)).toEqual(["prepare-imported-copy", "list", "stage", "start"]);
    expect(host.calls.at(-1)?.value).toEqual({ brainId: "imported-copy", requestId: MANGUM_GUIDANCE_REQUEST_ID,
      inputs: [{ kind: "selection", selectionId: "host-guidance" }] });
    expect(retained[0]?.id).toBe("host-guidance");
    expect(result.state).toBe("queued");
    expect(mangumGuidancePresentation(result).complete).toBe(false);
  });

  it("resumes the retained failed job instead of staging or training a duplicate", async () => {
    const host = boundary([task({ state: "failed", error: "Synthetic disk limit" })]);
    await runMangumGuidanceLearning({ brainId: "imported-copy", api: host.api });
    expect(host.calls).toEqual([{ method: "list", value: "imported-copy" },
      { method: "resume", value: { brainId: "imported-copy", taskId: "saved-guidance-task" } }]);
    expect(mangumGuidancePresentation(task({ state: "failed" }))).toMatchObject({ complete: false, retryable: true });
  });

  it("retains a staged source across a rejected acknowledgement and retries its exact request", async () => {
    const host = boundary(); let staged: BuildResourceSelection | undefined;
    host.api.learning.start = async () => { throw new Error("Synthetic lost acknowledgement"); };
    await expect(runMangumGuidanceLearning({ brainId: "imported-copy", api: host.api, onStaged: value => { staged = value; } }))
      .rejects.toThrow("Synthetic lost acknowledgement");
    host.api.learning.start = async request => { host.calls.push({ method: "retry-start", value: request }); return task(); };
    await runMangumGuidanceLearning({ brainId: "imported-copy", api: host.api, selection: staged });
    expect(host.calls.filter(call => call.method === "stage")).toHaveLength(1);
    expect(host.calls.at(-1)?.value).toEqual({ brainId: "imported-copy", requestId: MANGUM_GUIDANCE_REQUEST_ID,
      inputs: [{ kind: "selection", selectionId: "host-guidance" }] });
  });

  it("does not stage or train when loading fails, and does not mistake another brain's task for this copy", async () => {
    const host = boundary([task({ brainId: "original-owner", state: "complete", traversalComplete: true })]);
    await expect(runMangumGuidanceLearning({ brainId: "imported-copy", api: host.api,
      onPrepare: async () => { throw new Error("Synthetic load denied"); } })).rejects.toThrow("Synthetic load denied");
    expect(host.calls).toEqual([]);
    await runMangumGuidanceLearning({ brainId: "imported-copy", api: host.api });
    expect(host.calls.at(-1)?.method).toBe("start");
  });

  it("waits for actual completed source coverage and rejects stale or foreign status updates", () => {
    expect(mangumGuidancePresentation(task({ state: "complete" })).complete).toBe(false);
    expect(mangumGuidancePresentation(task({ state: "complete", traversalComplete: true })).complete).toBe(false);
    const complete = task({ state: "complete", traversalComplete: true, updatedAt: "2026-12-05T00:00:01.000Z",
      sources: [{ id: "source", kind: "selection", label: "Guidance", state: "complete", coverage: {
        schemaVersion: 1, manifestId: "manifest", discoveredFiles: 1, processedFiles: 1, rejectedFiles: 0,
        discoveredRecords: 1, processedRecords: 1, rejectedRecords: 0, discoveredBytes: 6400, processedBytes: 6400,
        shards: 1, modalityCounts: { text: 1 }, errors: [], complete: true, updatedAt: "2026-12-05T00:00:01.000Z"
      } }] });
    expect(mangumGuidancePresentation(complete).complete).toBe(true);
    expect(mergeMangumGuidanceTask(complete, task(), "imported-copy")).toBe(complete);
    expect(mergeMangumGuidanceTask(complete, task({ brainId: "other", revision: 8 }), "imported-copy")).toBe(complete);
    expect(mergeMangumGuidanceTask(undefined, task({ requestId: "unrelated-task" }), "imported-copy")).toBeUndefined();
  });

  it("keeps an immediate failure visible when an older queued acknowledgement has the same clock timestamp", () => {
    const failed = task({ state: "failed", error: "Synthetic preparation failure" });
    expect(mergeMangumGuidanceTask(failed, task(), "imported-copy")).toBe(failed);
  });

  it("renders the enabled choice, lets it be skipped, and explains persistence without safety guarantees", () => {
    const html = renderToStaticMarkup(<MangumGuidanceChoice value onChange={() => {}} />);
    expect(html).toContain("System prompt"); expect(html).toContain('checked=""');
    expect(html).toContain("Train helpful conduct guidance into your SI.");
    expect(html).toContain("<strong>This cannot be undone by turning the switch off.</strong>");
    expect(html).toContain("difficult to undo selectively"); expect(html).toContain("later learning");
    expect(html).toContain("does not guarantee");
    expect(renderToStaticMarkup(<MangumGuidanceChoice value={false} onChange={() => {}} />)).not.toContain('checked=""');
  });

  it("offers imports a separate explicit training action without starting any work during rendering", () => {
    const host = boundary();
    const html = renderToStaticMarkup(<MangumImportedGuidance brainId="imported-copy" api={host.api} onPrepare={async () => {}} onDismiss={() => {}} />);
    expect(html).toContain("Train guidance"); expect(html).toContain("Later");
    expect(html).toContain("loads the imported copy"); expect(html).toContain("original .omni");
    expect(html).not.toContain("Guidance learning completed");
    expect(host.calls).toEqual([]);
  });
});
