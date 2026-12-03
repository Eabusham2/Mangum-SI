import { expect, test } from "@playwright/test";
import { createServer, type ViteDevServer } from "vite";
import react from "@vitejs/plugin-react";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { resolve, join } from "node:path";

test.use({ channel: "chrome", viewport: { width: 1050, height: 950 }, actionTimeout: 10_000 });
test.setTimeout(60_000);
let server: ViteDevServer, base: string, cache: string;
test.beforeAll(async () => {
  cache = await mkdtemp(join(tmpdir(), "omni-model-catalog-ui-cache-"));
  server = await createServer({ configFile: false, root: resolve(import.meta.dirname, "../.."), cacheDir: cache, plugins: [react()],
    server: { host: "127.0.0.1", port: 0, hmr: false, watch: null }, optimizeDeps: { noDiscovery: true, include: ["react", "react-dom/client"] } });
  await server.listen(); const address = server.httpServer!.address(); if (!address || typeof address === "string") throw new Error("Fixture server did not bind a private loopback port");
  base = `http://127.0.0.1:${address.port}`;
});
test.afterAll(async () => { await server?.close(); if (cache) await rm(cache, { recursive: true, force: true }); });
test.beforeEach(async ({ page }) => {
  await page.route("**/*", route => route.request().url().startsWith(`${base}/`) ? route.continue() : route.abort());
  await page.goto(`${base}/tests/e2e/model-catalog-fixture.html`);
  await page.getByText(/^Saved model catalog/).click();
  await expect(page.getByRole("combobox", { name: "Saved models", exact: true })).toBeVisible();
});

test("actual picker maintains, chooses and transfers saved IDs without provider/model effects", async ({ page }, info) => {
  await expect(page.getByTestId("changes")).toHaveText("0");
  await page.getByRole("combobox", { name: "Saved models", exact: true }).selectOption("synthetic-owner-a-8080");
  await expect(page.getByTestId("model")).toHaveText("synthetic-owner-a-8080");
  await page.getByText("Maintain saved IDs", { exact: true }).click();
  await page.getByLabel("Add model ID", { exact: true }).fill("my-inert-model"); await page.getByLabel("Label (optional)").fill("Custom local choice");
  await page.getByRole("button", { name: "Save ID", exact: true }).click();
  await expect(page.getByRole("combobox", { name: "Saved models", exact: true }).locator("option[value='my-inert-model']")).toHaveCount(1);
  await expect(page.getByTestId("changes")).toHaveText("1");
  await page.getByRole("button", { name: "Edit my-inert-model", exact: true }).click();
  await page.getByLabel("Edit model ID", { exact: true }).fill("renamed-inert-model"); await page.getByRole("button", { name: "Save changes", exact: true }).click();
  await expect(page.getByRole("combobox", { name: "Saved models", exact: true }).locator("option[value='renamed-inert-model']")).toHaveCount(1);
  await expect(page.getByRole("combobox", { name: "Saved models", exact: true }).locator("option[value='my-inert-model']")).toHaveCount(0);
  await page.getByRole("button", { name: "Remove renamed-inert-model", exact: true }).click(); await page.getByRole("button", { name: "Confirm remove", exact: true }).click();
  await expect(page.getByRole("combobox", { name: "Saved models", exact: true }).locator("option[value='renamed-inert-model']")).toHaveCount(0);
  await page.getByText("Import / export saved catalog", { exact: true }).click(); await page.getByRole("button", { name: "Export catalog", exact: true }).click();
  const exported = await page.getByRole("textbox", { name: "Catalog JSON", exact: true }).inputValue(); expect(JSON.parse(exported).entries[0].id).toBe("synthetic-owner-a-8080");
  const imported = { ...JSON.parse(exported), entries: [{ id: "imported-inert-model", observations: [], observationsTruncated: false }] };
  await page.locator('input[type="file"]').setInputFiles({ name: "inert-catalog.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(imported)) });
  await expect(page.getByRole("status").last()).toContainText("Review it");
  await page.getByRole("button", { name: "Import and merge saved catalog", exact: true }).click();
  await expect(page.getByRole("combobox", { name: "Saved models", exact: true }).locator("option[value='imported-inert-model']")).toHaveCount(1);
  await expect(page.getByTestId("changes")).toHaveText("1");
  await page.screenshot({ path: info.outputPath("maintained-catalog-desktop.png"), fullPage: true });
  await page.getByRole("button", { name: "Toggle compact dark", exact: true }).click();
  await page.screenshot({ path: info.outputPath("maintained-catalog-compact-dark.png"), fullPage: true });
});

test("saved catalog JSON and file transfer remains explicit and does not select a model", async ({ page }, info) => {
  await page.getByText("Import / export saved catalog", { exact: true }).click();
  await page.getByRole("button", { name: "Export catalog", exact: true }).click();
  const exported = await page.getByRole("textbox", { name: "Catalog JSON", exact: true }).inputValue();
  expect(JSON.parse(exported).entries[0].id).toBe("synthetic-owner-a-8080");
  const imported = { ...JSON.parse(exported), entries: [{ id: "imported-inert-model", observations: [], observationsTruncated: false }] };
  await page.locator('input[type="file"]').setInputFiles({ name: "inert-catalog.json", mimeType: "application/json", buffer: Buffer.from(JSON.stringify(imported)) });
  await expect(page.getByRole("status").last()).toContainText("Review it");
  await expect(page.getByRole("combobox", { name: "Saved models", exact: true }).locator("option[value='imported-inert-model']")).toHaveCount(0);
  await page.getByRole("button", { name: "Import and merge saved catalog", exact: true }).click();
  await expect(page.getByRole("combobox", { name: "Saved models", exact: true }).locator("option[value='imported-inert-model']")).toHaveCount(1);
  await expect(page.getByTestId("changes")).toHaveText("0");
  await page.screenshot({ path: info.outputPath("catalog-transfer-desktop.png"), fullPage: true });
  await page.getByRole("button", { name: "Toggle compact dark", exact: true }).click();
  await page.screenshot({ path: info.outputPath("catalog-transfer-compact-dark.png"), fullPage: true });
});

test("late reads cannot replace another owner or endpoint; failed live discovery keeps saved choices", async ({ page }) => {
  await page.getByRole("button", { name: "Hold next catalog read", exact: true }).click();
  await page.getByRole("button", { name: "Reload saved catalog", exact: true }).click();
  await page.getByRole("button", { name: "Switch owner", exact: true }).click();
  await page.getByText(/^Saved model catalog/).click();
  await expect(page.getByRole("combobox", { name: "Saved models", exact: true }).locator("option[value='synthetic-owner-b-8080']")).toHaveCount(1);
  await page.getByRole("button", { name: "Release old catalog read", exact: true }).click();
  await expect(page.getByRole("combobox", { name: "Saved models", exact: true }).locator("option[value='synthetic-owner-a-8080']")).toHaveCount(0);
  await page.getByRole("button", { name: "Switch endpoint", exact: true }).click();
  await page.getByText(/^Saved model catalog/).click();
  await expect(page.getByRole("combobox", { name: "Saved models", exact: true }).locator("option[value='synthetic-owner-b-8081']")).toHaveCount(1);
  await page.getByRole("button", { name: "Switch provider", exact: true }).click();
  await page.getByText(/^Saved model catalog/).click();
  await page.getByRole("button", { name: "Refresh advice model list", exact: true }).click();
  await expect(page.getByRole("alert")).toContainText("Synthetic provider discovery unavailable");
  await expect(page.getByRole("combobox", { name: "Saved models", exact: true }).locator("option[value='synthetic-owner-b-openrouter']")).toHaveCount(1);
  await page.getByRole("combobox", { name: "Saved models", exact: true }).selectOption("synthetic-owner-b-openrouter");
  await expect(page.getByTestId("changes")).toHaveText("1");
});
