import { createHash } from "node:crypto";
import { existsSync, mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { chromium, expect, test } from "@playwright/test";
import react from "@vitejs/plugin-react";
import { createServer } from "vite";
import type { IdleSpeechStreamEvent } from "../../src/shared/idleSpeechStream";
import type { WholeAppCompositionControl } from "./whole-app-fixture-contract";

declare global {
  interface Window {
    omniIdleUIProbe?: { emit(value: IdleSpeechStreamEvent): void; status(): { subscribers: number; requests: string[] } };
  }
}
const repository = resolve(process.cwd());
const brainId = "whole-app-ui-metadata-only", jobId = "a".repeat(32), traceId = "b".repeat(32);
const requestId = "original-idle-ui-fixture";
type IdleEventBody<T> = T extends unknown ? Omit<T, "id" | "brainId" | "turnId" | "jobId" | "traceId" | "requestId" | "createdAt" | "promptFree"> : never;
const digest = (value: string): string => createHash("sha256").update(value, "utf8").digest("hex");
const sources = ["src/renderer/src/App.tsx", "src/renderer/src/idleSpeechPresentation.ts",
  "src/renderer/src/styles.css", "tests/e2e/whole-app-state-composition-fixture.tsx"];
const hashes = () => Object.fromEntries(sources.map(name => [name, createHash("sha256").update(readFileSync(resolve(repository, name))).digest("hex")]));

/**
 * Actual production App in a hidden headless browser, through the repository's
 * explicit inert bridge. This is renderer interaction evidence only: no IPC,
 * worker, brain, Load, training, device, provider or external effect exists.
 */
test("existing conversation renders retained idle output, reconstruction and draft interaction without a fake human turn", async ({}, testInfo) => {
  test.setTimeout(90_000);
  const before = hashes(), cache = mkdtempSync(join(tmpdir(), "omni-idle-ui-cache-"));
  const server = await createServer({ configFile: false, root: repository, plugins: [react({ include: /\.[jt]sx$/ })],
    resolve: { alias: { "@shared": resolve(repository, "src/shared"), "@renderer": resolve(repository, "src/renderer/src") } },
    optimizeDeps: { entries: [resolve(repository, "tests/e2e/whole-app-state-composition-fixture.html")] },
    cacheDir: cache, server: { host: "127.0.0.1", port: 0, strictPort: false }, logLevel: "warn" });
  const defaultExecutable = chromium.executablePath();
  const executablePath = existsSync(defaultExecutable) ? defaultExecutable : "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  expect(existsSync(executablePath), "An existing browser is required; this check never downloads one.").toBe(true);
  let browser: Awaited<ReturnType<typeof chromium.launch>> | undefined;
  try {
    await server.listen();
    const address = server.httpServer!.address();
    if (!address || typeof address === "string") throw new Error("Hidden UI fixture has no actual loopback listener.");
    const origin = `http://127.0.0.1:${address.port}`;
    browser = await chromium.launch({ headless: true, executablePath });
    const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, reducedMotion: "reduce" });
    await context.addInitScript(() => {
      try { localStorage.setItem("omni:onboarding:v1", JSON.stringify({ version: 1, outcome: "skipped" })); } catch { /* origin-less initial page */ }
      const define = Object.defineProperty;
      Object.defineProperty = function <T>(object: T, key: PropertyKey, descriptor: PropertyDescriptor): T {
        if (object === window && key === "omni" && descriptor.value?.chat) {
          const bridge = descriptor.value;
          const listeners = new Set<(value: IdleSpeechStreamEvent) => void>(), requests: string[] = [];
          const subscribe = bridge.chat.onStream;
          bridge.chat.onStream = (listener: (value: IdleSpeechStreamEvent) => void) => {
            listeners.add(listener);
            const unsubscribe = subscribe(listener);
            return () => { listeners.delete(listener); unsubscribe(); };
          };
          bridge.chat.attachIdleSpeech = async (id: string) => { requests.push(id); return { requested: false }; };
          define(window, "omniIdleUIProbe", { value: { emit(value: IdleSpeechStreamEvent) {
            for (const listener of listeners) listener(structuredClone(value));
          }, status: () => ({ subscribers: listeners.size, requests: [...requests] }) } });
          Object.defineProperty = define;
        }
        return define(object, key, descriptor);
      };
    });
    const page = await context.newPage(), errors: string[] = [], external: string[] = [];
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route => {
      const url = route.request().url();
      if (url.startsWith(origin + "/") || url.startsWith("data:")) return route.continue();
      external.push(url); return route.abort();
    });
    const publicText = " \nExact retained idle prefix €\t";
    let eventIndex = 0;
    const emit = async (event: IdleEventBody<IdleSpeechStreamEvent>,
      sourceRequest = requestId) => page.evaluate(value => {
      if (!window.omniIdleUIProbe) throw new Error("Explicit inert UI event seam is missing.");
      window.omniIdleUIProbe.emit(value);
    }, { ...event, id: `idle-ui-${++eventIndex}`, brainId, turnId: jobId, jobId, traceId,
      requestId: sourceRequest, createdAt: "2026-10-29T00:00:00.000Z", promptFree: true } as IdleSpeechStreamEvent);
    for (const [name, width, height] of [["desktop", 1280, 800], ["compact", 390, 844]] as const) {
      await page.setViewportSize({ width, height });
      await page.goto(origin + "/tests/e2e/whole-app-state-composition-fixture.html");
      await page.getByRole("heading", { name: "UI Fixture — no model", exact: true }).click();
      const composer = page.getByLabel("Message UI Fixture — no model");
      await expect(composer).toBeVisible();
      await expect.poll(() => page.evaluate(() => window.omniIdleUIProbe?.status().subscribers ?? 0)).toBeGreaterThan(0);
      const presentation = { sequence: 7, utf8Bytes: Buffer.byteLength(publicText, "utf8"), outputTokens: 29, sha256: digest(publicText) };
      await emit({ type: "idle-speech-start", sequence: 7, presentation });
      await emit({ type: "idle-speech-state", sequence: 7, state: "paused", durable: true });
      const message = page.locator(`[data-idle-job-id="${jobId}"]`);
      await expect(message).toHaveCount(1);
      await expect(message).toContainText("Published output is retained; its display is paused.");
      await expect(message).not.toContainText("No text published yet");
      await expect(page.locator(".chat-empty")).toHaveCount(0);
      expect(await message.locator(".message__streaming-text").evaluate(element => getComputedStyle(element, "::after").display)).toBe("none");
      await page.screenshot({ path: testInfo.outputPath(`idle-published-paused-${name}.png`) });
      await emit({ type: "idle-speech-start", sequence: 7, presentation }, "reattached-idle-ui-fixture");
      await emit({ type: "idle-speech-prefix", sequence: 7, utf8Offset: 0, delta: publicText,
        publishedUtf8Bytes: presentation.utf8Bytes, prefixSha256: presentation.sha256, complete: false }, "reattached-idle-ui-fixture");
      await expect(message).not.toContainText("Exact retained idle prefix");
      await emit({ type: "idle-speech-prefix", sequence: 7, utf8Offset: presentation.utf8Bytes, delta: "",
        publishedUtf8Bytes: presentation.utf8Bytes, prefixSha256: presentation.sha256, complete: true }, "reattached-idle-ui-fixture");
      await expect(message).toContainText("Exact retained idle prefix €");
      await emit({ type: "idle-speech-token", sequence: 8, utf8Offset: presentation.utf8Bytes, delta: "!", outputTokens: 30 }, "reattached-idle-ui-fixture");
      await composer.fill("A draft stays editable while idle output is visible");
      await expect(composer).toHaveValue("A draft stays editable while idle output is visible");
      await expect(message).toHaveCount(1);
      await expect(message).toContainText("!");
      expect(await message.locator(".message__streaming-text").evaluate(element => getComputedStyle(element, "::after").display)).toBe("inline-block");
      const geometry = await message.locator(".message__streaming-text").evaluate(element => {
        const viewport = element.closest(".message-stream")!.getBoundingClientRect(), text = element.getBoundingClientRect();
        return { top: text.top, bottom: text.bottom, visibleTop: viewport.top, visibleBottom: viewport.bottom };
      });
      expect(geometry.top).toBeGreaterThanOrEqual(geometry.visibleTop);
      expect(geometry.bottom).toBeLessThanOrEqual(geometry.visibleBottom);
      const composerGeometry = await composer.evaluate(element => {
        const box = element.getBoundingClientRect(); return { top: box.top, bottom: box.bottom, height: innerHeight };
      });
      expect(composerGeometry.top).toBeGreaterThanOrEqual(0);
      expect(composerGeometry.bottom).toBeLessThanOrEqual(composerGeometry.height);
      await expect(page.locator(".message--human")).toHaveCount(0);
      await page.screenshot({ path: testInfo.outputPath(`idle-reconstructed-${name}.png`) });
      const status = await page.evaluate(() => (window.omniWholeAppComposition as WholeAppCompositionControl).status());
      expect(status.models).toBe(0); expect(status.hostEffects).toBe(0); expect(status.pendingTurns).toEqual([]);
      expect(status.denied.filter(value => /brain\.(create|load)|train|tool\.execute/.test(value))).toEqual([]);
    }
    expect(errors).toEqual([]);
    expect(external).toEqual([]);
    expect(hashes()).toEqual(before);
    await testInfo.attach("idle-ui-proof-boundary", { contentType: "application/json", body: Buffer.from(JSON.stringify({
      format: "omni-idle-ui-renderer-only", sourceSha256: before, views: ["desktop", "compact"],
      models: 0, hostEffects: 0, visibleNewWindows: 0, externalRequests: external.length, runtimeBrainEvidence: false
    }, null, 2)) });
  } finally {
    await browser?.close();
    await server.close();
    rmSync(cache, { recursive: true, force: true });
  }
});
