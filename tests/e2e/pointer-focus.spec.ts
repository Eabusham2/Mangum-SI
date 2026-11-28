import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { expect, test } from "@playwright/test";
import react from "@vitejs/plugin-react";
import { createServer } from "vite";

test.use({ channel: "chrome", trace: "off" });

test("pointer focus leaves buttons and chat surfaces plain without hiding keyboard focus or selection", async ({ page }) => {
  test.setTimeout(30_000);
  const root = process.cwd();
  const fixture = "tests/e2e/whole-app-state-composition-fixture.html";
  const cacheDir = mkdtempSync(join(tmpdir(), "omni-pointer-focus-"));
  const server = await createServer({
    configFile: false, root, cacheDir, plugins: [react()], logLevel: "warn",
    resolve: { alias: { "@shared": resolve(root, "src/shared") } },
    optimizeDeps: { entries: [resolve(root, fixture)] },
    server: { host: "127.0.0.1", port: 0, hmr: false, watch: null }
  });
  try {
    await server.listen();
    const address = server.httpServer?.address();
    if (!address || typeof address === "string") throw new Error("The focus preview did not bind loopback.");
    const origin = `http://127.0.0.1:${address.port}`;
    await page.addInitScript(() => localStorage.setItem("omni:onboarding:v1", JSON.stringify({ version: 1, outcome: "skipped" })));
    await page.route("**/*", route => route.request().url().startsWith(origin + "/") ? route.continue() : route.abort());
    await page.goto(`${origin}/${fixture}`);

    await page.getByRole("button", { name: "Select", exact: true }).click();
    const selection = page.getByRole("checkbox", { name: /Select .*UI Fixture — no model/ });
    await selection.click();
    await expect(selection).toHaveAttribute("aria-checked", "true");
    await expect(selection).toHaveClass(/brain-card--selected/);
    await page.getByRole("button", { name: "Done", exact: true }).click();

    const view = page.getByRole("button", { name: /^View/ });
    await page.keyboard.press("Tab");
    await view.focus();
    await expect(view).toHaveCSS("outline-style", "solid");
    await view.click();
    await expect.soft(view).toHaveCSS("outline-style", "none", { timeout: 750 });
    await view.click();

    await page.getByRole("heading", { name: "UI Fixture — no model", exact: true }).click();
    const composer = page.locator(".conversation .composer:visible");
    const input = page.getByRole("textbox", { name: "Message UI Fixture — no model", exact: true });
    const restingBorder = await composer.evaluate(element => getComputedStyle(element).borderTopColor);
    await input.click();
    await expect(input).toBeFocused();
    await expect.soft(input).toHaveCSS("outline-style", "none", { timeout: 750 });
    await expect.soft(composer).toHaveCSS("border-top-color", restingBorder, { timeout: 750 });
    await input.pressSequentially("Test draft");
    await expect(input).toHaveValue("Test draft");
    await expect.soft(input).toHaveCSS("outline-style", "none", { timeout: 750 });

    const log = page.getByRole("log", { name: "UI Fixture — no model conversation", exact: true });
    await page.keyboard.press("Tab");
    await log.focus();
    await expect(log).toHaveCSS("outline-style", "solid");
    await log.click({ position: { x: 8, y: 8 } });
    await expect(log).toBeFocused();
    await expect.soft(log).toHaveCSS("outline-style", "none", { timeout: 750 });

    const pane = page.locator(".workspace-pane-chrome.is-focused");
    const neutralBorder = await pane.evaluate(element => {
      const probe = document.createElement("span");
      probe.style.color = "var(--border)";
      element.append(probe);
      const color = getComputedStyle(probe).color;
      probe.remove();
      return color;
    });
    await expect.soft(pane).toHaveCSS("border-top-color", neutralBorder, { timeout: 750 });
    await expect(pane.getByRole("tab", { name: /UI Fixture — no model/ })).toHaveAttribute("aria-selected", "true");

    await page.keyboard.press("Tab");
    await input.focus();
    await expect(input).toHaveCSS("outline-style", "solid");
  } finally {
    await server.close();
    rmSync(cacheDir, { recursive: true, force: true });
  }
});
