import { expect, test } from "@playwright/test";
import { createServer, type ViteDevServer } from "vite";
import react from "@vitejs/plugin-react";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
test.use({ channel: "chrome", viewport: { width: 1000, height: 900 }, actionTimeout: 10000 });
test.setTimeout(60000);
let server: ViteDevServer, base: string, cache: string;
test.beforeAll(async () => {
  cache = await mkdtemp(join(tmpdir(), "omni-adobe-ui-cache-")); server = await createServer({ configFile: false, root: resolve(import.meta.dirname, "../.."), cacheDir: cache, plugins: [react()],
    server: { host: "127.0.0.1", port: 0, hmr: false, watch: null }, optimizeDeps: { noDiscovery: true, include: ["react", "react-dom/client"] } });
  await server.listen(); const address = server.httpServer!.address(); if (!address || typeof address === "string") throw new Error("Inert Adobe fixture did not bind loopback."); base = `http://127.0.0.1:${address.port}`;
});
test.afterAll(async () => { await server?.close(); if (cache) await rm(cache, { recursive: true, force: true }); });
test.beforeEach(async ({ page }) => {
  await page.route("**/*", route => route.request().url().startsWith(`${base}/`) ? route.continue() : route.abort()); await page.goto(`${base}/tests/e2e/adobe-connections-fixture.html`);
  await page.getByText("Creative Cloud", { exact: true }).click(); await expect(page.getByText("Cloud owner a", { exact: true })).toBeVisible();
});
test("late availability cannot replace a new API owner", async ({ page }) => {
  await page.getByRole("button", { name: "Hold next account read", exact: true }).click(); await page.getByRole("button", { name: "Refresh accounts", exact: true }).click();
  await page.getByRole("button", { name: "Switch API owner", exact: true }).click(); await expect(page.getByText("Cloud owner b", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Release old replies", exact: true }).click(); await expect(page.getByText("Cloud owner a", { exact: true })).toHaveCount(0);
});
test("login is disabled without backend setup and developer/PDF controls never appear", async ({ page }) => {
  await page.getByRole("button", { name: "Toggle backend readiness", exact: true }).click(); await page.getByRole("button", { name: "Refresh accounts", exact: true }).click();
  await expect(page.getByText("Adobe connection is not configured.", { exact: true })).toBeVisible(); await expect(page.getByRole("button", { name: "Connect account", exact: true })).toBeDisabled();
  await expect(page.locator("input,select,textarea")).toHaveCount(0); await expect(page.getByText("Adobe PDF Services", { exact: true })).toHaveCount(0);
  await expect(page.getByRole("button", { name: /Client settings|Save client|Add Creative Cloud|Remove connection/ })).toHaveCount(0);
  await page.getByRole("button", { name: "Toggle backend readiness", exact: true }).click(); await page.getByRole("button", { name: "Refresh accounts", exact: true }).click();
  await expect(page.getByRole("button", { name: "Connect account", exact: true })).toBeEnabled(); await expect(page.getByRole("button", { name: "Cancel sign-in", exact: true })).toHaveCount(0);
});
test("late account-link replies cannot revive a changed API or a remounted panel", async ({ page }) => {
  await page.getByRole("button", { name: "Connect account", exact: true }).click(); await expect(page.getByRole("button", { name: "Cancel sign-in", exact: true })).toBeEnabled();
  await page.getByRole("button", { name: "Switch API owner", exact: true }).click(); await expect(page.getByText("Cloud owner b", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Release old replies", exact: true }).click(); await expect(page.getByText(/Late linked a/)).toHaveCount(0); await expect(page.getByText("Adobe account connected.", { exact: true })).toHaveCount(0);
  await page.getByRole("button", { name: "Connect account", exact: true }).click(); await page.getByRole("button", { name: "Toggle panels", exact: true }).click(); await page.getByRole("button", { name: "Toggle panels", exact: true }).click();
  await page.getByText("Creative Cloud", { exact: true }).click(); await expect(page.getByText("Cloud owner b", { exact: true })).toBeVisible();
  await page.getByRole("button", { name: "Release old replies", exact: true }).click(); await expect(page.getByText(/Late linked b/)).toHaveCount(0); await expect(page.getByRole("button", { name: "Connect account", exact: true })).toBeEnabled();
});
test("cancellation refresh failure is visible and caught, and a late link still cannot revive it", async ({ page }) => {
  const errors: string[] = []; page.on("pageerror", error => errors.push(error.message));
  await page.getByRole("button", { name: "Connect account", exact: true }).click(); await page.getByRole("button", { name: "Fail cancellation refresh", exact: true }).click();
  await page.getByRole("button", { name: "Cancel sign-in", exact: true }).click(); await expect(page.getByRole("alert")).toContainText("Synthetic account refresh failed after cancellation");
  await expect(page.getByRole("button", { name: "Refresh accounts", exact: true })).toBeEnabled(); await page.getByRole("button", { name: "Refresh accounts", exact: true }).click();
  await page.getByRole("button", { name: "Release old replies", exact: true }).click(); await expect(page.getByRole("button", { name: "Connect account", exact: true })).toBeEnabled();
  await expect(page.getByText(/Late linked a/)).toHaveCount(0); expect(errors).toEqual([]);
});
