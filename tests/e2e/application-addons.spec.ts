/** Synthetic no-engine UI + real Electron Main extension. No brain/provider. */
import { _electron as electron, expect, test } from "@playwright/test";
import { build } from "esbuild";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { canonicalPluginPackage } from "../../src/main/pluginCatalog";
import { newPluginAuthoringPackage } from "../../src/renderer/src/pluginModuleDraft";

test("global Add-ons and trusted app modules operate in an isolated no-engine Electron window", async ({}, info) => {
  const root = await mkdtemp(join(tmpdir(), "omni-addons-electron-"));
  const environment = Object.fromEntries(Object.entries(process.env).filter((entry): entry is [string, string] =>
    typeof entry[1] === "string" && entry[0] !== "ELECTRON_RUN_AS_NODE"));
  const application = await electron.launch({ args: [resolve("tests/e2e/application-addons-main.cjs")], env: {
    ...environment, NODE_ENV: "test", OMNI_ADDONS_TEST_USER_DATA: join(root, "profile"), OMNI_ADDONS_TEST_ROOT: process.cwd() } });
  try {
    const page = await application.firstWindow(); await page.waitForLoadState("domcontentloaded");
    const skip = page.getByRole("button", { name: "Skip tutorial", exact: true });
    await expect(skip).toBeVisible({ timeout: 10_000 }); await skip.click();
    const cards = await page.locator("article.brain-card").count();
    for (const width of [1280, 768, 360]) {
      await page.setViewportSize({ width, height: 860 });
      for (const action of await page.locator(".titlebar__global-action, .appearance-trigger").all()) {
        const bounds = await action.boundingBox(); expect(bounds).not.toBeNull();
        expect(bounds!.x).toBeGreaterThanOrEqual(0); expect(bounds!.x + bounds!.width).toBeLessThanOrEqual(width + 1);
      }
      const open = page.getByRole("button", { name: "Add-ons", exact: true }); await expect(open).toBeVisible();
      const trigger = await open.boundingBox(); expect(trigger).not.toBeNull();
      expect(trigger!.x).toBeGreaterThanOrEqual(0); expect(trigger!.x + trigger!.width).toBeLessThanOrEqual(width + 1);
      await open.click(); const panel = page.locator("#application-addons-panel"); await expect(panel).toBeVisible();
      await expect(panel.getByRole("button", { name: "Close add-ons", exact: true })).toBeVisible();
      const box = await panel.locator(".onboarding-tour").boundingBox(); expect(box).not.toBeNull();
      expect(box!.x).toBeGreaterThanOrEqual(0); expect(box!.x + box!.width).toBeLessThanOrEqual(width + 1);
      await page.screenshot({ path: info.outputPath(`addons-${width}.png`) });
      await panel.getByRole("button", { name: "Close add-ons", exact: true }).click(); await expect(panel).toHaveCount(0);
    }
    await expect(page.locator("article.brain-card")).toHaveCount(cards);
    const bundled = await build({ entryPoints: [resolve("src/main/pluginApplicationService.ts")], bundle: true, write: false,
      platform: "node", format: "cjs", target: "node22", logLevel: "silent" });
    const value = newPluginAuthoringPackage();
    value.manifest.applicationModules = [{ id: "window-power", title: "Window power", description: "Synthetic full-app API check.", language: "javascript",
      source: `module.exports.activate = ctx => {
        ctx.onWindow(window => {
          const install = () => window.webContents.executeJavaScript("(()=>{let b=document.getElementById('addon-power-proof');if(!b){b=document.createElement('button');b.id='addon-power-proof';b.textContent='App module active';document.body.append(b)}})()");
          ctx.on(window.webContents, 'did-finish-load', install);
          ctx.onCleanup(() => window.isDestroyed() ? undefined : window.webContents.executeJavaScript("document.getElementById('addon-power-proof')?.remove()"));
          if (!window.webContents.isLoadingMainFrame()) return install();
        });
      };
      module.exports.invoke = (ctx, action) => ({ action, platform: ctx.require('node:os').platform(), service: ctx.services.marker });` }];
    const canonical = canonicalPluginPackage(value);
    const result = await application.evaluate(async ({ app, BrowserWindow }, input) => {
      const requireModule = (globalThis as any).__omniAddonsTestRequire;
      const exported = { exports: {} as any };
      new Function("require", "module", "exports", input.code)(requireModule, exported, exported.exports);
      const { PluginApplicationService } = exported.exports;
      const entry = { pluginId: input.value.manifest.id, activeContentSha256: input.hash, enabled: true,
        versions: [{ contentSha256: input.hash }] };
      const service = new PluginApplicationService({ statePath: input.path, require: requireModule, app,
        plugins: { list: async () => [entry], package: async () => input.value, onEvent: () => () => {} }, services: { marker: "real Main context" },
        windows: { all: () => BrowserWindow.getAllWindows(), subscribe: (listener: any) => {
          const created = (_event: any, window: any) => listener(window); app.on("browser-window-created", created);
          return () => app.removeListener("browser-window-created", created);
        } } });
      (globalThis as any).__omniAddonsTestHost = service;
      await service.initialize();
      await service.configure({ pluginId: entry.pluginId, contentSha256: input.hash, expectedRevision: 0,
        selections: [{ moduleId: "window-power", enabled: true, values: {} }] });
      return service.invoke({ pluginId: entry.pluginId, contentSha256: input.hash, moduleId: "window-power", action: "proof" });
    }, { code: bundled.outputFiles![0]!.text, value: canonical.package, hash: canonical.sha256, path: join(root, "app-addons", "settings.json") });
    expect(result).toMatchObject({ action: "proof", service: "real Main context" });
    await expect(page.locator("#addon-power-proof")).toHaveText("App module active");
    await application.evaluate(async (_electron, identity) => {
      const service = (globalThis as any).__omniAddonsTestHost;
      await service.revoke(identity.pluginId, identity.hash, 1);
    }, { pluginId: canonical.package.manifest.id, hash: canonical.sha256 });
    await expect(page.locator("#addon-power-proof")).toHaveCount(0);
  } finally {
    await application.evaluate(async () => { await (globalThis as any).__omniAddonsTestHost?.close(); }).catch(() => {});
    await application.close(); await rm(root, { recursive: true, force: true });
  }
});
