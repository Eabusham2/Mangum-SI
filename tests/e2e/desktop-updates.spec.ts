import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { expect, test, type Page } from "@playwright/test";
import react from "@vitejs/plugin-react";
import { createServer, type ViteDevServer } from "vite";
import type { DesktopUpdateState } from "../../src/shared/desktopUpdates";

test.use({ channel: "chrome", trace: "off" });
test.setTimeout(30_000);
const fixture = "/tests/e2e/whole-app-state-composition-fixture.html";
let server: ViteDevServer, origin: string, cacheDir: string;
test.beforeAll(async () => {
  const root = process.cwd();
  cacheDir = mkdtempSync(join(tmpdir(), "omni-updates-ui-"));
  server = await createServer({
    configFile: false, root, cacheDir, plugins: [react()], logLevel: "warn",
    resolve: { alias: { "@shared": resolve(root, "src/shared") } },
    optimizeDeps: { entries: [resolve(root, fixture.slice(1))] },
    server: { host: "127.0.0.1", port: 0, hmr: false, watch: null }
  });
  await server.listen();
  const address = server.httpServer?.address();
  if (!address || typeof address === "string") throw new Error("The update UI fixture did not bind loopback.");
  origin = `http://127.0.0.1:${address.port}`;
});
test.afterAll(async () => {
  await server?.close();
  if (cacheDir) rmSync(cacheDir, { recursive: true, force: true });
});

interface UpdateFixture {
  publish(patch: Partial<DesktopUpdateState>): void;
  releaseInitialRead(): void;
  completeDownload(): void;
  installCalls(): number;
  savePackageCalls(): number;
}
declare global { interface Window { __omniUpdateFixture: UpdateFixture } }
function callFixture(page: Page, command: "completeDownload" | "installCalls" | "savePackageCalls") {
  return page.evaluate(command => {
    const fixture = window.__omniUpdateFixture;
    return fixture[command]();
  }, command);
}
async function open(page: Page, mode: "normal" | "absent" | "delayed-get" | "install-rejected") {
  await page.addInitScript(mode => {
    localStorage.setItem("omni:onboarding:v1", JSON.stringify({ version: 1, outcome: "skipped" }));
    if (mode === "absent") return;
    const listeners = new Set<(value: DesktopUpdateState) => void>();
    let state: DesktopUpdateState = { currentVersion: "2.0.0", automatic: true, phase: "idle" };
    let releaseInitialRead = () => {}, completeDownload = () => {}, installs = 0, saves = 0, checks = 0;
    const publish = (patch: Partial<DesktopUpdateState>) => {
      state = { ...state, ...patch };
      for (const listen of listeners) listen(state);
    };
    Object.assign(window, {
      __omniUpdateFixture: { publish, releaseInitialRead: () => releaseInitialRead(), completeDownload: () => completeDownload(),
        installCalls: () => installs, savePackageCalls: () => saves },
      __omniUpdateFixtureApi: {
        async get() {
          const snapshot = state;
          if (mode === "delayed-get") await new Promise<void>(resolve => { releaseInitialRead = resolve; });
          return snapshot;
        },
        async check() {
          publish({ phase: "checking" });
          if (++checks === 1) throw new Error("Synthetic update transport failure");
          publish({ phase: "available", availableVersion: "2.1.0", message: "Your system package installer handles this update." });
          return state;
        },
        async download() {
          publish({ phase: "downloading", message: undefined });
          await new Promise<void>(resolve => { completeDownload = resolve; });
          publish({ phase: "ready", progress: 100 });
          return state;
        },
        async install() {
          ++installs;
          if (mode === "install-rejected") throw new Error("Synthetic install IPC rejection");
          publish({ phase: "installing" }); return state;
        },
        async savePackage() { ++saves; publish({ message: "Verified package saved." }); return state; },
        async setAutomatic(automatic: boolean) { publish({ automatic }); return state; },
        onChanged(listener: (value: DesktopUpdateState) => void) { listeners.add(listener); return () => { listeners.delete(listener); }; }
      }
    });
  }, mode);
  await page.route("**/*", route => route.request().url().startsWith(origin + "/") ? route.continue() : route.abort());
  await page.goto(origin + fixture);
  await expect(page.getByRole("heading", { name: "UI Fixture — no model", exact: true })).toBeVisible({ timeout: 10_000 });
}

test("checks manually, retains live update progress across brain navigation, and installs only on request", async ({ page }) => {
  await open(page, "normal");
  const trigger = page.getByRole("button", { name: "Desktop updates", exact: true, includeHidden: true });
  await trigger.click({ timeout: 3_000 });
  const dialog = page.getByRole("dialog", { name: "Desktop updates", exact: true });
  await expect(dialog.getByText(/Installed version.*2\.0\.0/)).toBeVisible();
  const automatic = dialog.getByRole("switch", { name: "Check for updates automatically" });
  await expect(automatic).toBeChecked();
  await automatic.click();
  await expect(automatic).not.toBeChecked();

  const check = dialog.getByRole("button", { name: "Check for updates" });
  await check.click();
  await expect(dialog.getByRole("alert")).toContainText(/could not check/i);
  await check.click();
  await expect(dialog.getByRole("status")).toContainText(/system package installer/i);
  await expect(dialog.getByText(/Update version.*2\.1\.0/)).toBeVisible({ timeout: 3_000 });
  await expect(trigger).toHaveAttribute("title", /update available/i);
  await dialog.getByRole("button", { name: "Download update" }).click();
  await expect(dialog.getByRole("progressbar")).toBeVisible();
  await page.keyboard.press("Escape");
  await expect(trigger).toBeFocused();
  await page.getByRole("heading", { name: "UI Fixture — no model", exact: true }).click();
  await expect(page.getByLabel("Message UI Fixture — no model", { exact: true })).toBeVisible();
  await page.evaluate(() => window.__omniUpdateFixture.publish({ progress: 41 }));
  await trigger.click();
  await expect(dialog.getByRole("progressbar")).toHaveJSProperty("value", 41);
  await expect(dialog.getByRole("button", { name: "Install update" })).toHaveCount(0);
  await callFixture(page, "completeDownload");
  const install = dialog.getByRole("button", { name: "Install update" });
  await expect(install).toBeEnabled();
  expect(await callFixture(page, "installCalls")).toEqual(0);
  await install.click();
  await expect(dialog.getByRole("status")).toContainText(/starting the updater/i);
  expect(await callFixture(page, "installCalls")).toEqual(1);
});

test("does not let an older initial snapshot overwrite a newer update event", async ({ page }) => {
  await open(page, "delayed-get");
  const trigger = page.getByRole("button", { name: "Desktop updates", exact: true });
  await trigger.click({ timeout: 3_000 });
  const dialog = page.getByRole("dialog", { name: "Desktop updates", exact: true });
  const download = dialog.getByRole("button", { name: "Download update" });
  await page.evaluate(() => window.__omniUpdateFixture.publish({ phase: "available", availableVersion: "2.1.0" }));
  await expect(download).toBeEnabled();
  await page.evaluate(async () => {
    window.__omniUpdateFixture.releaseInitialRead();
    await new Promise(resolve => requestAnimationFrame(() => requestAnimationFrame(resolve)));
  });
  await download.click({ timeout: 3_000 });
  await expect(dialog.getByRole("progressbar")).toBeVisible();
});

test("has no update controls when the desktop bridge omits them", async ({ page }) => {
  await open(page, "absent");
  await expect(page.getByRole("button", { name: "Desktop updates", exact: true })).toHaveCount(0);
});

test("shows a package export instead of Install for a sealed portable workspace", async ({ page }) => {
  await open(page, "normal");
  await page.evaluate(() => window.__omniUpdateFixture.publish({ phase: "ready", portablePackage: true, availableVersion: "2.1.0" }));
  await page.getByRole("button", { name: "Desktop updates", exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Desktop updates", exact: true });
  await expect(dialog.getByRole("button", { name: "Install update", exact: true })).toHaveCount(0);
  await expect(dialog.getByText(/create a new portable workspace/i)).toBeVisible();
  await dialog.getByRole("button", { name: /save verified package/i }).click();
  await expect(dialog.getByRole("status")).toContainText(/verified package saved/i);
  expect(await callFixture(page, "savePackageCalls")).toBe(1);
  expect(await callFixture(page, "installCalls")).toBe(0);
});

test("keeps verified save available alongside in-place installation", async ({ page }) => {
  await open(page, "normal");
  await page.evaluate(() => window.__omniUpdateFixture.publish({ phase: "ready", portablePackage: true,
    portableInPlace: true, availableVersion: "2.1.0" }));
  await page.getByRole("button", { name: "Desktop updates", exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Desktop updates", exact: true });
  const save = dialog.getByRole("button", { name: /save verified package/i });
  await expect(save).toBeEnabled({ timeout: 3000 });
  await save.click();
  await expect(dialog.getByRole("status")).toContainText("Verified package saved.");
  expect(await callFixture(page, "installCalls")).toBe(0);
  await dialog.getByRole("button", { name: "Install in place", exact: true }).click();
  expect(await callFixture(page, "installCalls")).toBe(1);
  expect(await callFixture(page, "savePackageCalls")).toBe(1);
});

test("keeps the verified save fallback after an install request is rejected", async ({ page }) => {
  await open(page, "install-rejected");
  await page.evaluate(() => window.__omniUpdateFixture.publish({ phase: "ready", portablePackage: true,
    portableInPlace: true, availableVersion: "2.1.0" }));
  await page.getByRole("button", { name: "Desktop updates", exact: true }).click();
  const dialog = page.getByRole("dialog", { name: "Desktop updates", exact: true });
  await dialog.getByRole("button", { name: "Install in place", exact: true }).click();
  await expect(dialog.getByRole("alert")).toContainText(/could not start the updater/i);
  const save = dialog.getByRole("button", { name: /save verified package/i });
  await expect(save).toBeEnabled({ timeout: 3000 });
  await save.click();
  await expect(dialog.getByRole("status")).toContainText("Verified package saved.");
  expect(await callFixture(page, "savePackageCalls")).toBe(1);
});

test("keeps the update badge and appearance controls outside the compact Windows caption area", async ({ page }) => {
  await page.setViewportSize({ width: 360, height: 640 });
  await open(page, "normal");
  await page.evaluate(() => {
    document.documentElement.dataset.platform = "windows";
    window.__omniUpdateFixture.publish({ phase: "available", availableVersion: "2.1.0" });
  });
  const trigger = page.getByRole("button", { name: "Desktop updates", exact: true });
  await expect(trigger).toHaveAttribute("title", /update available/i);
  // Button widths transition when the platform changes; check the settled caption clearance.
  await expect.poll(() => page.locator(".titlebar__drag").evaluate(host => {
    const captionBoundary = host.getBoundingClientRect().right - Number.parseFloat(getComputedStyle(host).paddingRight);
    const controlRight = Math.max(...[...host.querySelectorAll(".titlebar__global-action, .appearance-trigger")]
      .map(control => control.getBoundingClientRect().right));
    return controlRight - captionBoundary;
  }), { timeout: 3_000 }).toBeLessThanOrEqual(1);
  await trigger.click();
  await expect(page.getByRole("button", { name: "Download update" })).toBeVisible();
});
