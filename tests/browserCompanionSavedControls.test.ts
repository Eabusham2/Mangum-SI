import { readFile } from "node:fs/promises";
import { chromium, expect } from "@playwright/test";
import { it } from "vitest";

const chrome = process.env.OMNI_BROWSER_TEST_CHROME;
const assets = new URL("../src/main/browserCompanion/", import.meta.url);

it.skipIf(!chrome)("reads saved control modules and pages their rows in the selected region without drawing a connection graph", async () => {
  const browser = await chromium.launch({ executablePath: chrome });
  try {
    const page = await browser.newPage();
    const calls: Array<Record<string, string>> = [];
    const regionId = "region:router", moduleId = "router/control-scale";
    const stock = { kind: "module", id: "stock-weight", label: "Stock weight", detail: "2 stored rows · weight" };
    const controls = { kind: "control-module", id: moduleId, label: "Saved route scale", detail: "3 stored rows · control" };
    const owner = { kind: "owner", id: "router-owner", label: "Saved router owner", detail: "Router" };

    await page.route("https://companion.test/**", async route => {
      const { pathname, searchParams } = new URL(route.request().url());
      const staticAsset = /^\/companion\/(?:([A-Za-z]+\.(?:js|css)))?$/.exec(pathname);
      if (staticAsset) {
        const asset = staticAsset[1] ?? "index.html";
        const contentType = asset.endsWith(".js") ? "text/javascript" : asset.endsWith(".css") ? "text/css" : "text/html";
        return route.fulfill({ body: await readFile(new URL(asset, assets), "utf8"), contentType });
      }
      if (pathname === "/companion/api/v1/pair") return route.fulfill({ json: { token: "t".repeat(43) } });
      if (pathname === "/companion/api/v1/brains")
        return route.fulfill({ json: { brains: [{ id: "fixture", name: "Saved Ultra", readiness: "ready" }] } });
      if (pathname === "/companion/api/v1/brains/fixture/messages") return route.fulfill({ json: { messages: [], hasOlder: false } });
      if (pathname !== "/companion/api/v1/brains/fixture/map" || route.request().method() !== "GET") return route.abort();

      const query = Object.fromEntries(searchParams);
      calls.push(query);
      const view = query.view ?? "topology";
      const base = { schemaVersion: 1, available: true, reason: "", view, regionId: query.regionId ?? "root", nextCursor: null };
      if (view === "topology") return route.fulfill({ json: { ...base, records: [
        { kind: "region", id: regionId, label: "Router region", detail: "Saved region" }
      ] } });
      if (view === "owners") return route.fulfill({ json: { ...base, records: [owner] } });
      if (view === "owner") return route.fulfill({ json: { ...base, ownerId: owner.id, records: [
        { ...controls, id: "saved-binding", moduleId }
      ] } });
      if (view === "modules") return route.fulfill({ json: { ...base, records: [stock, controls] } });
      if (view === "connections") return route.fulfill({ json: { ...base, moduleId: stock.id, row: 0, moduleRows: 2,
        records: [{ kind: "connection", id: "link", label: "Column 0 → row 0", detail: "Stored dependency" }],
        graph: { kind: "cortex", nodes: [{ id: "in", label: "Column 0", action: "owner", targetId: owner.id }, { id: "out", label: "Row 0" }],
          edges: [{ source: "in", target: "out", recordId: "link", kind: "contact" }] }
      } });
      if (view !== "controls" || query.moduleId !== moduleId || query.regionId !== regionId) return route.abort();
      const row = Number(query.row), nextCursor = row === 0 && !query.cursor ? "page:2" : null;
      return route.fulfill({ json: { ...base, moduleId, row, moduleRows: 3, nextCursor, records: [
        { kind: "control", id: `control:${row}`, label: `Route scale ${row}${query.cursor ? " continued" : ""}`, detail: "Stored value 0.25" }
      ] } });
    });

    const button = (name: string) => page.getByRole("button", { name, exact: true });
    const record = (text: string) => page.locator("#map-records li").filter({ hasText: text });
    const modules = button("Inspect saved modules"), rowInput = page.getByLabel("Stored row");
    await page.goto("https://companion.test/companion/");
    await page.getByLabel("One-time code").fill("123456");
    await button("Pair").click();
    await expect(page.locator("#status")).toHaveText("Connected to Studio.");
    await page.getByText("Recovery points and Brain Map", { exact: true }).click();
    await button("Read saved Brain Map").click();
    await record("Router region").getByRole("button", { name: "Open" }).click();
    await expect(record("Saved router owner")).toBeVisible({ timeout: 2000 });
    await modules.click();
    await record("Stock weight").getByRole("button", { name: "Open" }).click();
    const graph = page.getByRole("group", { name: "Saved connection graph" });
    await expect(graph).toBeVisible();
    expect(calls.at(-1)).toEqual({ view: "connections", moduleId: stock.id, row: "0", regionId });
    await graph.getByRole("button", { name: "Column 0", exact: true }).click();
    await graph.getByRole("slider", { name: "Graph zoom" }).fill("800");
    await graph.getByRole("button", { name: "Expand graph", exact: true }).click({ timeout: 2000 });
    const expanded = page.getByRole("dialog", { name: "Saved connection graph" });
    await expect(expanded.getByRole("button", { name: "Column 0", exact: true })).toHaveAttribute("aria-pressed", "true");
    await expanded.getByRole("button", { name: "Open selected owner" }).click();
    await expect(expanded).toBeHidden();
    await expect(record("Saved route scale")).toBeVisible();
    await button("Read saved Brain Map").click();
    await record("Router region").getByRole("button", { name: "Open" }).click();
    await modules.click();
    await record("Stock weight").getByRole("button", { name: "Open" }).click();
    await expect(graph.getByRole("slider", { name: "Graph zoom" })).toHaveValue("100");

    await modules.click();
    await record("Saved route scale").getByRole("button", { name: "Open saved controls" }).click({ timeout: 2000 });
    await expect(record("Route scale 0 — Stored value 0.25")).toBeVisible();
    await expect(page.locator("#status")).toHaveText("Saved control row read on Studio.");
    await expect(page.locator("#map-graph")).toBeHidden();
    await expect(rowInput).toHaveAttribute("max", "2");
    await expect(rowInput).toHaveValue("0");
    await button("Next map page").click();
    await expect(record("Route scale 0 continued — Stored value 0.25")).toBeVisible();
    expect(calls.at(-1)).toEqual({ view: "controls", moduleId, row: "0", regionId, cursor: "page:2" });
    await rowInput.fill("2");
    await button("Go to row").click();
    await expect(record("Route scale 2 — Stored value 0.25")).toBeVisible();
    expect(calls.at(-1)).toEqual({ view: "controls", moduleId, row: "2", regionId });
    await button("Previous row").click();
    await expect(rowInput).toHaveValue("1");
    expect(calls.at(-1)).toEqual({ view: "controls", moduleId, row: "1", regionId });
    await button("Next row").click();
    await expect(rowInput).toHaveValue("2");

    await button("Inspect saved owners").click();
    await record("Saved router owner").getByRole("button", { name: "Open" }).click();
    await record("Saved route scale").getByRole("button", { name: "Open saved controls" }).click();
    await expect(record("Route scale 0 — Stored value 0.25")).toBeVisible();
    expect(calls.slice(-2)).toEqual([{ view: "owner", ownerId: owner.id, regionId }, { view: "controls", moduleId, row: "0", regionId }]);
  } finally { await browser.close(); }
}, 15_000);
