import { EventEmitter } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium, expect as browserExpect } from "@playwright/test";
import { expect, it } from "vitest";
import { MobileGateway } from "../src/main/mobileGateway";
import { DEFAULT_CONFIG, type BrainDocument, type BrainSummary } from "../src/shared/types";

it.skipIf(!process.env.OMNI_BROWSER_TEST_CHROME)("shows actual router frames and stops the capture when closing the map", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-browser-router-"));
  const brain = { id: "router-fixture", name: "Router fixture", readiness: { state: "ready" }, config: DEFAULT_CONFIG,
    messages: [] } as unknown as BrainDocument;
  const gateway = new MobileGateway({ root,
    list: async () => [{ id: brain.id, name: brain.name, updatedAt: new Date(0).toISOString() } as BrainSummary],
    get: async () => brain }, { ingestPaths: async () => { throw new Error("no learning in a map test"); } },
    Object.assign(new EventEmitter(), { cancel: () => 0, sendMobileTurn: async () => { throw new Error("no brain fixture"); } }));
  const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME });
  try {
    const pairing = await gateway.startPairing({ allowLan: false }), page = await browser.newPage();
    page.setDefaultTimeout(3500);
    const captureId = "99aedc0b-5795-4452-bd34-cc5664f2398c", calls: string[] = [];
    let switched = false, repaint = false;
    let releaseLateStart!: () => void;
    const lateStart = new Promise<void>(resolve => { releaseLateStart = resolve; });
    await page.route("**/map/activity**", async (route) => {
      const addressedCapture = new URL(route.request().url()).pathname.endsWith(captureId);
      const method = route.request().method() === "POST" && addressedCapture ? "SWITCH" : route.request().method();
      calls.push(method);
      if (method === "POST") expect(route.request().postDataJSON()).toEqual({ start: 96, count: 12, transmissions: true, contactOffset: 2, contactPageSize: 128 });
      if (method === "SWITCH") { expect(route.request().postDataJSON()).toEqual({ direction: "next" }); switched = true; }
      if (method === "POST" && calls.filter(call => call === "POST").length === 2) await lateStart;
      if (method !== "POST") expect(addressedCapture).toBe(true);
      const base = { schemaVersion: 1, brainId: brain.id, captureId, active: method !== "DELETE" };
      await route.fulfill({ json: method === "DELETE" ? base : { ...base, available: true, channelStart: 96, channelCount: 3,
        frames: method === "GET" ? (repaint ?
          [{ sequence: 8, observedAtUnix: 1_790_000_001, spikes: [1, 1, 0] }] : calls.filter(call => call === "GET").length === 1 ?
          [{ sequence: 7, observedAtUnix: 1_790_000_000, spikes: [0, 1, 0] }] : []) : [], droppedFrames: 0, reason: null,
        transmissions: { available: true, droppedRecords: 0, window: { offset: switched ? 130 : 2, count: 128, total: 258,
          hasPrevious: true, hasNext: !switched }, events: method === "GET" ? [{ sequence: 1, observedAtUnix: 1_790_000_000,
          sourceChannel: switched ? 98 : 96, targetChannel: switched ? 97 : 98, classification: "excitatory", effectiveContribution: 6 }] : [] } } });
    });
    await page.goto(`http://127.0.0.1:${pairing.port}/companion/`);
    await page.getByLabel("One-time code").fill(pairing.code);
    await page.getByRole("button", { name: "Pair", exact: true }).click();
    await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
    const map = page.locator("summary").filter({ hasText: "Recovery points and Brain Map" });
    await map.click();
    await page.getByLabel("First router channel").fill("96");
    await page.getByLabel("Number of channels").fill("12");
    await page.getByLabel("Observe contact transmissions").check();
    await page.getByLabel("Contact offset").fill("2");
    await page.getByLabel("Number of contacts").fill("128");
    await page.getByRole("button", { name: "Watch live router activity" }).click();
    const activity = page.getByRole("region", { name: "Live router activity" });
    await activity.getByText("Fired channels: 97", { exact: true }).waitFor();
    await activity.getByText("96 → 98 · excitatory · Contribution: 6", { exact: true }).waitFor();
    await activity.getByText("Recorded contact contributions, not target firing.", { exact: true }).waitFor();
    const graph = activity.getByRole("group", { name: "Live router graph" });
    await graph.getByRole("button", { name: "Channel 98", exact: true }).click();
    await graph.getByRole("status").filter({ hasText: "Did not fire in the latest recorded frame" }).waitFor();
    await graph.getByRole("status").filter({ hasText: "Channel 96 → Channel 98" }).waitFor();
    const diagram = graph.locator("svg");
    const baseline = (await diagram.boundingBox())!.height;
    const zoom = graph.getByRole("slider", { name: "Graph zoom", exact: true });
    await zoom.fill("40");
    await browserExpect(zoom).toHaveAttribute("aria-valuetext", "40%", { timeout: 2000 });
    expect((await diagram.boundingBox())!.height).toBeLessThan(baseline * .45);
    await zoom.fill("150");
    const computed = await graph.evaluate(element => ({
      scale: getComputedStyle(element).getPropertyValue("--map-graph-scale"),
      rows: getComputedStyle(element.querySelector(".map-graph-canvas")!).gridAutoRows
    }));
    expect(computed).toEqual({ scale: "1.5", rows: "66px" });
    expect((await diagram.boundingBox())!.height).toBeGreaterThan(baseline * 1.4);
    await graph.getByRole("status").filter({ hasText: "Channel 96 → Channel 98" }).waitFor();

    await zoom.fill("800");
    await browserExpect(zoom).toHaveAttribute("aria-valuetext", "800%");
    await graph.getByRole("button", { name: "Expand graph", exact: true }).click();
    const expanded = page.getByRole("dialog", { name: "Live router graph" });
    await browserExpect(expanded).toBeVisible();
    expect((await expanded.boundingBox())!.width).toBeGreaterThan(page.viewportSize()!.width * .9);
    expect((await expanded.boundingBox())!.height).toBeGreaterThan(page.viewportSize()!.height * .9);
    const viewport = expanded.getByRole("region", { name: "Graph viewport" });
    const pan = () => viewport.evaluate(element => [element.scrollLeft, element.scrollTop]);
    await expanded.getByRole("button", { name: "Pan graph right" }).press("Enter");
    await expanded.getByRole("button", { name: "Pan graph down" }).click();
    const offset = await pan();
    expect(offset[0]).toBeGreaterThan(0);
    expect(offset[1]).toBeGreaterThan(0);
    repaint = true;
    await activity.getByText("Fired channels: 96, 97", { exact: true }).waitFor();
    await browserExpect(expanded).toBeVisible();
    await browserExpect(expanded.getByRole("slider", { name: "Graph zoom" })).toHaveValue("800");
    await browserExpect(expanded.getByRole("button", { name: "Channel 98", exact: true })).toHaveAttribute("aria-pressed", "true");
    expect(await pan()).toEqual(offset);
    await expanded.getByRole("button", { name: "Reset graph view" }).click();
    expect(await pan()).toEqual([0, 0]);
    await browserExpect(expanded.getByRole("slider", { name: "Graph zoom" })).toHaveValue("100");
    await page.keyboard.press("Escape");
    await browserExpect(expanded).toBeHidden();
    await browserExpect(graph.getByRole("button", { name: "Expand graph", exact: true })).toBeFocused();
    await zoom.fill("150");

    await activity.getByRole("button", { name: "Next contacts" }).click();
    await activity.getByText("Contacts 131–258 of 258", { exact: true }).waitFor();
    await activity.getByText("98 → 97 · excitatory · Contribution: 6", { exact: true }).waitFor();
    expect(await activity.getByText("96 → 98 · excitatory · Contribution: 6", { exact: true }).count()).toBe(0);
    await graph.getByRole("button", { name: "Channel 97", exact: true }).click();
    await graph.getByRole("status").filter({ hasText: "Fired in the latest recorded frame" }).waitFor();
    await graph.getByRole("status").filter({ hasText: "Channel 98 → Channel 97" }).waitFor();
    expect(await graph.getByRole("slider", { name: "Graph zoom", exact: true }).inputValue()).toBe("150");
    await activity.getByText("Fired channels: 97", { exact: true }).waitFor();
    expect(await page.getByLabel("First router channel").isDisabled()).toBe(true);
    await map.click();
    await expect.poll(() => calls.at(-1)).toBe("DELETE");
    expect(calls.filter(call => call === "POST")).toHaveLength(1);
    expect(await activity.isVisible()).toBe(false);
    await map.click();
    await page.getByRole("button", { name: "Watch live router activity" }).click();
    await expect.poll(() => calls.filter(call => call === "POST").length).toBe(2);
    await map.click();
    releaseLateStart();
    await expect.poll(() => calls.filter(call => call === "DELETE").length).toBe(2);
    expect(await activity.isVisible()).toBe(false);
  } finally {
    await browser.close();
    await gateway.stop();
    await rm(root, { recursive: true, force: true });
  }
}, 15000);
