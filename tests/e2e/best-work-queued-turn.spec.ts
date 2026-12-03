import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { chromium, expect, test } from "@playwright/test";
import react from "@vitejs/plugin-react";
import { createServer } from "vite";
import type { CognitionProgress } from "../../src/shared/cognition";
import type {} from "./whole-app-fixture-contract";

/** Production App with an inert chat bridge, no worker or model. */
test("automatically sends a Best Work follow-up only after the full reply is saved", async () => {
  const root = process.cwd(), cacheDir = mkdtempSync(join(tmpdir(), "omni-best-work-queue-ui-"));
  const fixture = "/tests/e2e/whole-app-state-composition-fixture.html";
  const server = await createServer({ configFile: false, root, cacheDir, plugins: [react({ include: /\.[jt]sx$/ })],
    resolve: { alias: { "@shared": resolve(root, "src/shared"), "@renderer": resolve(root, "src/renderer/src") } },
    optimizeDeps: { entries: [resolve(root, fixture.slice(1))] },
    server: { host: "127.0.0.1", port: 0 }, logLevel: "warn" });
  let browser: Awaited<ReturnType<typeof chromium.launch>> | undefined;
  try {
    await server.listen();
    const address = server.httpServer?.address();
    if (!address || typeof address === "string") throw new Error("No fixture listener.");
    const origin = `http://127.0.0.1:${address.port}`;
    const bundled = chromium.executablePath();
    const executablePath = existsSync(bundled) ? bundled : "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
    browser = await chromium.launch({ headless: true, executablePath });
    const page = await browser.newPage({ viewport: { width: 1280, height: 800 } });
    await page.addInitScript(() => {
      localStorage.setItem("omni:onboarding:v1", JSON.stringify({ version: 1, outcome: "skipped" }));
    });
    await page.route("**/*", route => route.request().url().startsWith(origin + "/") ? route.continue() : route.abort());
    await page.goto(origin + fixture);
    await page.getByRole("heading", { name: "UI Fixture — no model", exact: true }).click();
    const composer = page.getByLabel("Message UI Fixture — no model");
    const send = page.getByRole("button", { name: "Send message", exact: true });
    const firstInput = "Start a synthetic Best Work reply.";
    const followUp = "Send this only after the whole reply.";
    const deliveryInputs = () => page.evaluate(() => window.omniWholeAppComposition!.status().receipts
      .filter(receipt => receipt.operation === "synthetic-send-registered").map(receipt => receipt.detail));

    await composer.fill(firstInput);
    await send.click();
    await expect.poll(deliveryInputs).toEqual([firstInput]);
    const firstTurnId = await page.evaluate(() => {
      const control = window.omniWholeAppComposition!;
      control.start();
      return control.status().pendingTurns[0]!;
    });
    const progress = (episodeId: string, active: boolean) => {
      const frame: CognitionProgress = { phase: "best-work", episodeId, active,
        completedBranches: active ? 0 : 1, admittedBranches: 1,
        branches: [{ index: 0, state: active ? "running" : "selected" }],
        ...(active ? {} : { stopReason: "selected", selectedBranch: 0 }) };
      return page.evaluate(frame => window.omniWholeAppComposition!.cognition(frame), frame);
    };
    await progress("initial-search", true);
    await composer.fill(followUp);
    await composer.press(process.platform === "darwin" ? "Meta+Enter" : "Control+Enter");
    const queued = page.getByRole("region", { name: "Queued messages", exact: true })
      .getByRole("button", { name: "Edit queued message 1", exact: true });
    await expect(queued).toHaveText(followUp);

    await progress("initial-search", false);
    await expect(page.getByText("Best Work 1/1", { exact: true })).toBeVisible();
    await expect(queued).toHaveText(followUp);
    await progress("refinement-search", true);
    await expect(page.getByText("Best Work 0/1", { exact: true })).toBeVisible();
    await progress("refinement-search", false);
    await expect(page.getByText("Best Work 1/1", { exact: true })).toHaveCount(2);
    expect(await deliveryInputs()).toEqual([firstInput]);

    await page.evaluate(() => window.omniWholeAppComposition!.completeGeneration());
    await expect(page.getByRole("status", { name: /Reply generation is complete/ })).toBeVisible();
    await composer.fill("A separate manually editable draft.");
    expect(await deliveryInputs()).toEqual([firstInput]);
    await expect(queued).toHaveText(followUp, { timeout: 3_000 });
    await expect(send).toBeEnabled({ timeout: 3_000 });

    await page.evaluate(turnId => window.omniWholeAppComposition!.finish(turnId), firstTurnId);
    await expect.poll(deliveryInputs).toEqual([firstInput, followUp]);
    await expect(queued).toHaveCount(0);
    await expect(composer).toHaveValue("A separate manually editable draft.");
  } finally {
    await browser?.close();
    await server.close();
    rmSync(cacheDir, { recursive: true, force: true });
  }
});
