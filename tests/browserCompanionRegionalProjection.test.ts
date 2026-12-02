import { readFile } from "node:fs/promises";
import { chromium, expect, type Page, type Request } from "@playwright/test";
import { it } from "vitest";

const chrome = process.env.OMNI_BROWSER_TEST_CHROME;
const assets = new URL("../src/main/browserCompanion/", import.meta.url);
const token = "t".repeat(43);
const regionIds = ["mini-region-0", "mini-region-1"];

async function mockStudio(page: Page, acceleratorReview: (id: string, request: Request) => object) {
  await page.route("https://companion.test/**", async route => {
    const request = route.request(), { pathname } = new URL(request.url());
    const staticAsset = /^\/companion\/(?:([A-Za-z]+\.(?:js|css)))?$/.exec(pathname);
    if (staticAsset) {
      const asset = staticAsset[1] ?? "index.html";
      const contentType = asset.endsWith(".js") ? "text/javascript" : asset.endsWith(".css") ? "text/css" : "text/html";
      return route.fulfill({ body: await readFile(new URL(asset, assets), "utf8"), contentType });
    }
    if (pathname === "/companion/api/v1/pair") return route.fulfill({ json: { token } });
    if (pathname === "/companion/api/v1/brains") return route.fulfill({ json: { brains: [
      { id: "merged", name: "Merged Mini", readiness: "ready" }, { id: "legacy", name: "Legacy fixture", readiness: "ready" }
    ] } });
    const match = /^\/companion\/api\/v1\/brains\/(merged|legacy)\/(messages|accelerators)$/.exec(pathname);
    if (!match) return route.abort();
    if (match[2] === "messages") return route.fulfill({ json: { messages: [], hasOlder: false } });
    return route.fulfill({ json: { schemaVersion: 1, allowAutomaticIncrease: false, ...acceleratorReview(match[1]!, request) } });
  });
}

async function pairAndReview(page: Page) {
  await page.goto("https://companion.test/companion/");
  await page.getByLabel("One-time code").fill("123456");
  await page.getByRole("button", { name: "Pair", exact: true }).click();
  await expect(page.getByRole("status")).toHaveText("Connected to Studio.");
  await page.getByText("Accelerator allocation", { exact: true }).click();
  await page.getByRole("button", { name: "Review accelerator allocation" }).click();
}

it.skipIf(!chrome)("reviews and confirms only the paired brain's known regional projection routes", async () => {
  const browser = await chromium.launch({ executablePath: chrome });
  try {
    const page = await browser.newPage();
    const writes: unknown[] = [];
    const devices = [
      { id: "mps:0", label: "Fixture Metal", kind: "gpu", backend: "mps", allocation: {
        deviceId: "mps:0", enabled: true, mode: "manual", percent: 75, autoIncrease: false
      } },
      { id: "vulkan:unconfigured", label: "Not configured", kind: "gpu", backend: "vulkan", allocation: {
        deviceId: "vulkan:unconfigured", enabled: false, mode: "auto", percent: 90, autoIncrease: false
      } }
    ];
    let saved = { enabled: false, routes: [] as { regionId: string; deviceId: string }[] };
    await mockStudio(page, (id, request) => {
      if (request.method() === "POST") {
        const payload = request.postDataJSON();
        writes.push({ id, payload, authorization: request.headers().authorization });
        saved = payload.regionalProjection;
      }
      const configSha256 = ["a", "b", "c"][writes.length]?.repeat(64);
      return { configSha256, devices,
        ...(id === "merged" ? { regionalProjection: { regionIds, deviceIds: ["mps:0"], ...saved } } : {})
      };
    });

    const confirmations: string[] = [];
    let accept = false;
    page.on("dialog", async dialog => {
      confirmations.push(dialog.message());
      if (accept) await dialog.accept(); else await dialog.dismiss();
    });
    const review = page.getByRole("button", { name: "Review accelerator allocation" });
    const enable = page.getByRole("checkbox", { name: "Enable regional projections" });
    const apply = page.getByRole("button", { name: "Apply regional projections" });
    const first = page.getByRole("combobox", { name: "Projection device for mini-region-0" });
    const second = page.getByRole("combobox", { name: "Projection device for mini-region-1" });
    const brains = page.getByRole("navigation", { name: "Brain selection" }).getByRole("combobox");
    const status = page.getByRole("status");
    await pairAndReview(page);
    await expect(enable).toBeVisible({ timeout: 2000 });
    await expect(enable).not.toBeChecked();
    await expect(first).toBeDisabled();
    await enable.check();
    await expect(first.getByRole("option")).toHaveText(["CPU", "Fixture Metal"]);
    await first.selectOption("mps:0");
    await expect(second).toHaveValue("");
    await apply.click();
    expect(confirmations).toHaveLength(1);
    expect(confirmations[0]).toContain("mini-region-0: Fixture Metal");
    expect(confirmations[0]).toContain("mini-region-1: CPU");
    expect(writes).toEqual([]);

    accept = true;
    await apply.click();
    await expect(status).toHaveText("Mini regional projections updated on Studio.");
    expect(writes[0]).toEqual({ id: "merged", authorization: `Bearer ${token}`, payload: {
      configSha256: "a".repeat(64), confirmed: true,
      regionalProjection: { enabled: true, routes: [{ regionId: "mini-region-0", deviceId: "mps:0" }] }
    } });
    await expect(first).toHaveValue("mps:0");

    const staleForm = await apply.evaluateHandle(button => (button as HTMLButtonElement).form);
    await enable.uncheck();
    await expect(first).toBeDisabled();
    await apply.click();
    await expect.poll(() => writes[1]).toEqual({ id: "merged", authorization: `Bearer ${token}`, payload: {
      configSha256: "b".repeat(64), confirmed: true, regionalProjection: { enabled: false, routes: [] }
    } });
    await expect(first).toHaveValue("");

    await brains.selectOption("legacy");
    await expect(enable).toBeHidden();
    await review.click();
    await expect(page.getByRole("button", { name: "Apply Fixture Metal allocation" })).toBeVisible();
    await expect(enable).toBeHidden();

    await brains.selectOption("merged");
    await review.click();
    await expect(enable).toBeVisible();
    await staleForm.evaluate(form => form?.dispatchEvent(new Event("submit", { cancelable: true })));
    expect(confirmations).toHaveLength(3);
    expect(writes).toHaveLength(2);
  } finally { await browser.close(); }
}, 15_000);

it.skipIf(!chrome)("creates and removes fixed GPUs atomically with their Mini regional projection routes", async () => {
  const browser = await chromium.launch({ executablePath: chrome });
  try {
    const page = await browser.newPage();
    const gpuA = "cuda:GPU-aaaaaaaa-0000-0000-0000-aaaaaaaaaaaa", gpuB = "cuda:GPU-bbbbbbbb-0000-0000-0000-bbbbbbbbbbbb";
    const candidates = [gpuA, gpuB], writes: unknown[] = [], confirmations: string[] = [];
    let saved = { enabled: false, routes: [] as { regionId: string; deviceId: string }[], deviceIds: [] as string[] };
    let mismatchedReceipt = false;
    await mockStudio(page, (_id, request) => {
      if (request.method() === "POST") {
        const payload = request.postDataJSON();
        writes.push(payload);
        const next = payload.regionalProjection;
        saved = { ...next, deviceIds: mismatchedReceipt ? [gpuA] : [...next.deviceIds].reverse() };
      }
      const devices = [[gpuA, "Fixture GPU A"], [gpuB, "Fixture GPU B"], ["mps:0", "Unsupported device"]].map(([id, label]) => ({
        id: id!, label, kind: "gpu", backend: id === "mps:0" ? "mps" : "cuda",
        allocation: { deviceId: id, enabled: saved.deviceIds.includes(id!), mode: "auto", percent: 90, autoIncrease: false }
      }));
      return { configSha256: ["a", "b", "c", "d"][writes.length]?.repeat(64), devices,
        regionalProjection: { regionIds, candidateDeviceIds: candidates, ...saved }
      };
    });
    page.on("dialog", async dialog => { confirmations.push(dialog.message()); await dialog.accept(); });

    const enable = page.getByRole("checkbox", { name: "Enable regional projections" });
    const firstGPU = page.getByRole("checkbox", { name: "Select Fixture GPU A for the fixed accelerator set" });
    const secondGPU = page.getByRole("checkbox", { name: "Select Fixture GPU B for the fixed accelerator set" });
    const apply = page.getByRole("button", { name: "Apply regional projections" });
    const first = page.getByRole("combobox", { name: "Projection device for mini-region-0" });
    const second = page.getByRole("combobox", { name: "Projection device for mini-region-1" });
    const review = page.getByRole("button", { name: "Review accelerator allocation" });
    const status = page.getByRole("status");
    await pairAndReview(page);
    await expect(firstGPU).toBeVisible({ timeout: 2000 });
    await expect(firstGPU).not.toBeChecked();
    await expect(secondGPU).not.toBeChecked();
    await expect(page.getByRole("checkbox", { name: /Select Unsupported device/ })).toBeHidden();
    await enable.check();
    await expect(apply).toBeDisabled();
    await firstGPU.check();
    await expect(first.getByRole("option")).toHaveText(["CPU", "Fixture GPU A"]);
    await secondGPU.check();
    await first.selectOption(gpuA);
    await expect(apply).toBeDisabled();
    await second.selectOption(gpuB);
    await expect(apply).toBeEnabled();
    await enable.uncheck();
    await expect(apply).toBeDisabled();
    expect(writes).toEqual([]);
    await enable.check();
    await apply.click();
    await expect(status).toHaveText("Mini regional projections updated on Studio.");
    expect(confirmations[0]).toContain("Fixed accelerators: Fixture GPU A, Fixture GPU B");
    expect(confirmations[0]).toContain("mini-region-1: Fixture GPU B");
    expect(writes[0]).toEqual({ configSha256: "a".repeat(64), confirmed: true,
      regionalProjection: { enabled: true, deviceIds: [gpuA, gpuB], routes: [
        { regionId: "mini-region-0", deviceId: gpuA }, { regionId: "mini-region-1", deviceId: gpuB }
      ] } });

    await expect(firstGPU).toBeChecked();
    await expect(secondGPU).toBeChecked();
    await secondGPU.uncheck();
    await expect(second).toHaveValue("");
    await secondGPU.check();
    await expect(second).toHaveValue("");
    await expect(apply).toBeDisabled();
    await secondGPU.uncheck();
    await expect(second.getByRole("option")).toHaveText(["CPU", "Fixture GPU A"]);
    await expect(first).toHaveValue(gpuA);
    await apply.click();
    await expect.poll(() => writes[1]).toEqual({ configSha256: "b".repeat(64), confirmed: true,
      regionalProjection: { enabled: true, deviceIds: [gpuA], routes: [{ regionId: "mini-region-0", deviceId: gpuA }] }
    });
    await expect(review).toBeEnabled();

    await enable.uncheck();
    await firstGPU.uncheck();
    mismatchedReceipt = true;
    await apply.click();
    await expect(status).toContainText("Studio did not confirm these exact");
    expect(confirmations[2]).toContain("Fixed accelerators: none");
    expect(writes[2]).toEqual({ configSha256: "c".repeat(64), confirmed: true,
      regionalProjection: { enabled: false, deviceIds: [], routes: [] }
    });
  } finally { await browser.close(); }
}, 15_000);
