/** Inert source-selection contracts: no network, Electron, model, engine, or training. */
import React from "react";
import { renderToStaticMarkup } from "react-dom/server";
import { expect, it, vi } from "vitest";
import type { BuildResourceSelection } from "../src/shared/types";
import { STARTER_MATERIAL_CATALOG, type StarterMaterialProgress, type StarterMaterialsApi } from "../src/shared/starterMaterials";
import { InitialLearningMaterials, readyStarterSelections, starterMaterialPreparationLabel,
  starterMaterialSize, starterMaterialSizeDetail, toggleStarterMaterialChoice } from "../src/renderer/src/InitialLearningMaterials";
import { StarterMaterialAttachmentQueue, type StarterMaterialQueueState } from "../src/renderer/src/starterMaterialQueue";

const selection = (id: string, tier: "small" | "medium" | "large" = "small"): BuildResourceSelection => ({
  id: `selected-${id}-${tier}`, kind: "files", label: `Selected ${id}`, itemCount: 1, bytes: 50, fileCount: 1,
  starterMaterial: { id, tier }
});
function pending<T>() { let resolve!: (value: T) => void, reject!: (error: unknown) => void;
  const promise = new Promise<T>((yes, no) => { resolve = yes; reject = no; }); return { promise, resolve, reject }; }
async function tick() { await Promise.resolve(); await Promise.resolve(); }
function fixture(attach?: StarterMaterialsApi["attach"]) {
  let listener: ((event: StarterMaterialProgress) => void) | undefined;
  const unsubscribe = vi.fn(() => { listener = undefined; });
  const api: StarterMaterialsApi = {
    catalog: vi.fn(async () => structuredClone(STARTER_MATERIAL_CATALOG)),
    attach: vi.fn(attach ?? (async request => selection(request.materialId, request.tier))),
    cancel: vi.fn(async () => true),
    onProgress: vi.fn(callback => { listener = callback; return unsubscribe; })
  };
  const ready = vi.fn(), discard = vi.fn(async () => true), states: StarterMaterialQueueState[] = [];
  let next = 0;
  const queue = new StarterMaterialAttachmentQueue({ api, onReady: ready, discardResource: discard,
    onState: value => states.push(value), requestId: () => `request-${++next}` });
  return { api, queue, ready, discard, states, unsubscribe, progress: (event: StarterMaterialProgress) => listener?.(event) };
}

it("renders original-style optional material choices without invoking downloads or any host during render", () => {
  const api = new Proxy({}, { get() { throw new Error("Rendering must not access the host"); } }) as StarterMaterialsApi;
  const html = renderToStaticMarkup(<InitialLearningMaterials resources={[]} onAddResources={() => undefined}
    onRemoveResources={() => undefined} api={api} ramGb={8} />);
  expect(html).toContain("Starter learning materials");
  expect(html).toContain("Small"); expect(html).toContain("Medium"); expect(html).toContain("Large");
  expect(html).toContain("Start Small on this device");
  expect(html).toContain("not a guaranteed smarter brain");
  expect(html).toContain("source materials, not pretrained models");
  expect(html).toContain("Source &amp; license");
  expect(html).toContain("initial-learning-materials");
  expect(html).not.toContain("<iframe");
});

it("labels demo behavior and included app material without offering to download the included curriculum twice", () => {
  const html = renderToStaticMarkup(<InitialLearningMaterials resources={[]} onAddResources={() => undefined}
    onRemoveResources={() => undefined} demo />);
  expect(html).toContain("Demo · no downloads"); expect(html).toContain("Preview selection");
  expect(html).toContain("Included with initial learning");
  const included = STARTER_MATERIAL_CATALOG.filter(material => material.included);
  expect(included.length).toBeGreaterThan(0);
  expect(html.match(/type="checkbox"/g)?.length).toBe(STARTER_MATERIAL_CATALOG.length - included.length);
});

it("reuses the material choices after setup without claiming Build is needed or training during render", () => {
  const material = STARTER_MATERIAL_CATALOG.find(value => !value.included)!;
  const html = renderToStaticMarkup(<InitialLearningMaterials phase="learn" resources={[selection(material.id)]}
    onAddResources={() => { throw new Error("Render is not preparation or learning"); }}
    onRemoveResources={() => undefined} demo />);
  expect(html).toContain("same brain learns them after you choose Learn");
  expect(html).toContain("before you learn");
  expect(html).not.toContain("choose Build");
  expect(html).toContain(`Remove ${material.title.replaceAll("&", "&amp;")} from learning`);
});

it("restores ready materials from existing selection metadata and offers exact scoped removal", () => {
  const material = STARTER_MATERIAL_CATALOG.find(value => !value.included)!;
  const resource = selection(material.id);
  expect(readyStarterSelections([resource, selection("unrelated")], material.id)).toEqual([resource]);
  const html = renderToStaticMarkup(<InitialLearningMaterials resources={[resource]} onAddResources={() => undefined}
    onRemoveResources={() => undefined} demo />);
  expect(html).toContain("Ready · small");
  expect(html).toContain(`Remove ${material.title.replaceAll("&", "&amp;")} from initial learning`);
});

it.each([
  ["train-00", "hf-pile-00"], ["tinystories", "hf-tinystories"],
  ["ultrachat-200k", "hf-ultrachat-200k"], ["sample-10bt", "hf-fineweb-edu"]
])("replaces pending %s with %s while preserving other collections", (sample, original) => {
  const selected = new Set([sample, "reading", "images"]);
  const replaced = toggleStarterMaterialChoice(selected, original, true);
  expect(replaced).toEqual(new Set(["reading", "images", original]));
  expect(selected).toEqual(new Set([sample, "reading", "images"]));
  expect(toggleStarterMaterialChoice(replaced, sample, true)).toEqual(new Set(["reading", "images", sample]));
  expect(toggleStarterMaterialChoice(replaced, original, false)).toEqual(new Set(["reading", "images"]));
});

it("disables an attached sample's original counterpart without claiming that counterpart is ready", () => {
  const source = { ...selection("tinystories"), label: "TinyStories · Small sample" };
  const html = renderToStaticMarkup(<InitialLearningMaterials resources={[source, selection("reading")]}
    onAddResources={() => undefined} onRemoveResources={() => undefined} />);
  const cards = html.match(/<article\b[\s\S]*?<\/article>/g)!;
  const counterpart = cards.find(card => card.includes("TinyStories · original shards"))!;
  expect(counterpart).toContain('type="checkbox" disabled=""');
  expect(counterpart).not.toContain('checked=""');
  expect(counterpart).not.toContain("is-ready");
  expect(counterpart).not.toContain("Ready ·");
  expect(counterpart).toContain("Already added as TinyStories · Small sample");
  expect(counterpart).toContain("Remove that selection from Initial learning");
  expect(html).toContain("2 ready");
  const unrelated = cards.find(card => card.includes("Images &amp; textures"))!;
  expect(unrelated).not.toContain('disabled=""');
});

it("counts a dataset family once if older selections contain both source versions", () => {
  const html = renderToStaticMarkup(<InitialLearningMaterials resources={[selection("tinystories"), selection("hf-tinystories")]}
    onAddResources={() => undefined} onRemoveResources={() => undefined} />);
  expect(html).toContain("1 ready");
  expect(html).not.toContain("2 ready");
  expect(html).toContain("Ready · small");
});

it("formats actual download sizes without presenting zero as a completed download", () => {
  expect(starterMaterialSize(0)).toBe("No download");
  expect(starterMaterialSize(1024)).toBe("1 KiB");
  expect(starterMaterialSize(1024 ** 2 * 1.5)).toBe("1.5 MiB");
  expect(starterMaterialSize(Number.NaN)).toBe("Size unavailable");
});

it("distinguishes compressed transfer from unpacked storage for a highly compressed training collection", () => {
  const size = { id: "small" as const, label: "Small", detail: "Training collection", sourceIds: ["collection"],
    fileCount: 4, downloadBytes: 5 * 1024 ** 2, maxDownloadBytes: 5 * 1024 ** 2,
    archiveBytes: 5 * 1024 ** 2, expandedBytes: 2 * 1024 ** 3 };
  expect(starterMaterialSizeDetail(size)).toBe("5 MiB download · 2 GiB unpacked");
  expect(starterMaterialSizeDetail({ ...size, expandedBytes: undefined })).toBe("5 MiB download");
  expect(starterMaterialSizeDetail({ ...size, expandedBytes: Number.NaN })).not.toContain("unpacked");
  expect(starterMaterialSizeDetail({ ...size, downloadBytes: 0 }, true)).toBe("Included on this device · 2 GiB unpacked");
});

it("shows unpacking after download without treating a progress receipt as a completed attachment", async () => {
  const response = pending<BuildResourceSelection>(), f = fixture(() => response.promise);
  const run = f.queue.start([{ materialId: "collection", tier: "small" }]);
  const event: StarterMaterialProgress = { requestId: "request-1", materialId: "collection", tier: "small", phase: "downloading",
    receivedBytes: 5 * 1024 ** 2, totalBytes: 5 * 1024 ** 2, fileIndex: 1, fileCount: 4 };
  f.progress(event);
  expect(starterMaterialPreparationLabel(f.states.at(-1)?.progress)).toBe("Downloading…");
  f.progress({ ...event, phase: "unpacking", receivedBytes: 1024 ** 3, totalBytes: 2 * 1024 ** 3 });
  expect(starterMaterialPreparationLabel(f.states.at(-1)?.progress)).toBe("Unpacking…");
  expect(f.states.at(-1)?.progress?.totalBytes).toBe(2 * 1024 ** 3);
  expect(f.states.at(-1)).toMatchObject({ busy: true, completed: 0 });
  expect(f.ready).not.toHaveBeenCalled();
  f.progress({ ...event, phase: "ready" });
  expect(starterMaterialPreparationLabel(f.states.at(-1)?.progress)).toBe("Adding materials…");
  expect(f.ready).not.toHaveBeenCalled();
  response.resolve(selection("collection")); await run;
  expect(f.ready).toHaveBeenCalledExactlyOnceWith(selection("collection"));
  expect(f.states.at(-1)).toMatchObject({ busy: false, completed: 1 });
  f.queue.dispose();
});

it("retains successful materials and the actionable disk error when another collection cannot unpack", async () => {
  const response = pending<BuildResourceSelection>();
  const f = fixture(async request => request.materialId === "collection" ? response.promise : selection(request.materialId));
  const run = f.queue.start([{ materialId: "reading", tier: "small" }, { materialId: "collection", tier: "small" }]);
  await tick();
  f.progress({ requestId: "request-2", materialId: "collection", tier: "small", phase: "unpacking",
    receivedBytes: 10, totalBytes: 1024 ** 3, fileIndex: 1, fileCount: 4 });
  const message = "Not enough disk space to unpack this collection. Need 2 GiB; 1 GiB available above the reserve. Free 1 GiB and retry.";
  response.reject(new Error(message)); await run;
  expect(f.ready).toHaveBeenCalledExactlyOnceWith(selection("reading"));
  expect(f.states.at(-1)).toMatchObject({ busy: false, completed: 1, errors: { collection: message } });
  expect(f.states.at(-1)?.notice).toContain("1 material ready");
  expect(f.states.at(-1)?.notice).toContain("Training has not started");
  f.queue.dispose();
});

it("cancels unpacking without claiming a completed download or adding a late result", async () => {
  const response = pending<BuildResourceSelection>(), f = fixture(() => response.promise);
  const run = f.queue.start([{ materialId: "collection", tier: "small" }]);
  f.progress({ requestId: "request-1", materialId: "collection", tier: "small", phase: "unpacking",
    receivedBytes: 10, totalBytes: 100, fileIndex: 1, fileCount: 4 });
  await f.queue.cancel();
  expect(f.states.at(-1)?.notice).toBe("Cancelling material preparation…");
  response.resolve(selection("collection")); await run;
  expect(f.ready).not.toHaveBeenCalled();
  expect(f.discard).toHaveBeenCalledExactlyOnceWith("selected-collection-small");
  expect(f.states.at(-1)?.notice).toBe("Preparation cancelled. No materials were added.");
  f.queue.dispose();
});

it("attaches multiple sources only on explicit start, sequentially and without duplicate material IDs", async () => {
  const first = pending<BuildResourceSelection>(), f = fixture(vi.fn().mockImplementationOnce(() => first.promise)
    .mockImplementation(async request => selection(request.materialId, request.tier)));
  expect(f.api.attach).not.toHaveBeenCalled();
  const run = f.queue.start([{ materialId: "text", tier: "small" }, { materialId: "audio", tier: "small" }, { materialId: "text", tier: "small" }]);
  expect(f.api.attach).toHaveBeenCalledTimes(1);
  await f.queue.start([{ materialId: "ignored-busy", tier: "small" }]);
  expect(f.api.attach).toHaveBeenCalledTimes(1);
  first.resolve(selection("text")); await run;
  expect(f.api.attach).toHaveBeenCalledTimes(2);
  expect(f.api.attach).toHaveBeenNthCalledWith(1, { requestId: "request-1", materialId: "text", tier: "small" });
  expect(f.ready.mock.calls.map(call => call[0].starterMaterial.id)).toEqual(["text", "audio"]);
  expect(f.states.at(-1)).toMatchObject({ busy: false, completed: 2, total: 2 });
  expect(f.states.at(-1)?.notice).toContain("Training has not started");
  f.queue.dispose();
});

it("keeps successful sources when another source fails and reports that specific failure", async () => {
  const f = fixture(async request => { if (request.materialId === "text") throw new Error("Publisher unavailable"); return selection(request.materialId); });
  await f.queue.start([{ materialId: "text", tier: "small" }, { materialId: "audio", tier: "small" }]);
  expect(f.ready).toHaveBeenCalledExactlyOnceWith(selection("audio"));
  expect(f.states.at(-1)).toMatchObject({ completed: 1, errors: { text: "Publisher unavailable" } });
  f.queue.dispose();
});

it("accepts progress only for the owned request, material and size", async () => {
  const response = pending<BuildResourceSelection>(), f = fixture(() => response.promise);
  const run = f.queue.start([{ materialId: "audio", tier: "small" }]);
  const event: StarterMaterialProgress = { requestId: "request-1", materialId: "audio", tier: "small", phase: "downloading",
    receivedBytes: 20, totalBytes: 100, fileIndex: 0, fileCount: 1 };
  const count = f.states.length;
  f.progress({ ...event, requestId: "someone-else" }); f.progress({ ...event, materialId: "other" }); f.progress({ ...event, tier: "large" });
  expect(f.states).toHaveLength(count);
  f.progress(event); expect(f.states.at(-1)?.progress).toEqual(event);
  response.resolve(selection("audio")); await run; f.queue.dispose();
});

it("cancel never attaches a simultaneous successful reply and never starts the next queued source", async () => {
  const response = pending<BuildResourceSelection>(), f = fixture(() => response.promise);
  const run = f.queue.start([{ materialId: "text", tier: "small" }, { materialId: "video", tier: "small" }]);
  await f.queue.cancel();
  response.resolve(selection("text")); await run;
  expect(f.api.cancel).toHaveBeenCalledExactlyOnceWith("request-1");
  expect(f.api.attach).toHaveBeenCalledTimes(1); expect(f.ready).not.toHaveBeenCalled();
  expect(f.discard).toHaveBeenCalledExactlyOnceWith("selected-text-small");
  expect(f.states.at(-1)).toMatchObject({ busy: false, completed: 0 });
  expect(f.states.at(-1)?.notice).toContain("No materials were added");
  f.queue.dispose();
});

it("unmount cancels only its request, unsubscribes, and discards a late response without UI callbacks", async () => {
  const response = pending<BuildResourceSelection>(), f = fixture(() => response.promise);
  const run = f.queue.start([{ materialId: "image", tier: "small" }]);
  const count = f.states.length;
  f.queue.dispose(); f.queue.dispose();
  response.resolve(selection("image")); await run;
  expect(f.unsubscribe).toHaveBeenCalledOnce();
  expect(f.api.cancel).toHaveBeenCalledExactlyOnceWith("request-1");
  expect(f.discard).toHaveBeenCalledExactlyOnceWith("selected-image-small");
  expect(f.ready).not.toHaveBeenCalled(); expect(f.states).toHaveLength(count);
  await f.queue.start([{ materialId: "blocked", tier: "small" }]);
  expect(f.api.attach).toHaveBeenCalledTimes(1);
});

it("does not attach an unowned material response or leave its staged selection pending", async () => {
  const f = fixture(async () => selection("audio", "large"));
  await f.queue.start([{ materialId: "audio", tier: "small" }]);
  expect(f.ready).not.toHaveBeenCalled(); expect(f.discard).toHaveBeenCalledExactlyOnceWith("selected-audio-large");
  expect(f.states.at(-1)?.errors.audio).toContain("does not match"); f.queue.dispose();
});

it("a failed cancellation acknowledgement still suppresses a late attach and surfaces the failure", async () => {
  const response = pending<BuildResourceSelection>(), f = fixture(() => response.promise);
  vi.mocked(f.api.cancel).mockRejectedValueOnce(new Error("Cancel unavailable"));
  const run = f.queue.start([{ materialId: "text", tier: "small" }]);
  await f.queue.cancel(); expect(f.states.at(-1)?.errors.cancellation).toBe("Cancel unavailable");
  response.resolve(selection("text")); await run;
  expect(f.ready).not.toHaveBeenCalled(); expect(f.discard).toHaveBeenCalledOnce(); f.queue.dispose();
});

it("reports failed late-response cleanup instead of pretending that every staged source was detached", async () => {
  const response = pending<BuildResourceSelection>(), f = fixture(() => response.promise);
  f.discard.mockRejectedValueOnce(new Error("Detach unavailable"));
  const run = f.queue.start([{ materialId: "text", tier: "small" }]);
  await f.queue.cancel(); response.resolve(selection("text")); await run; await tick();
  expect(f.states.at(-1)?.errors.cleanup).toBe("Detach unavailable"); expect(f.ready).not.toHaveBeenCalled(); f.queue.dispose();
});
