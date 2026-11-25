import { existsSync, mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { chromium, expect, test } from "@playwright/test";
import react from "@vitejs/plugin-react";
import { createServer } from "vite";
import type { BestWorkSteeringRequest } from "../../src/shared/bestWorkSteering";
import { DEFAULT_DEVICE_RESOURCE_SETTINGS } from "../../src/shared/deviceResources";
import type { BrainConfig, BrainResourceUpdateScope, ChatStreamEvent, OmniApi, WorkingMemoryPlanRequest } from "../../src/shared/types";
import { deviceTopologyFixture } from "../fixtures/deviceResourceTopology";

declare global {
  interface Window {
    bestWorkRamFixture: {
      emit(event: ChatStreamEvent): void;
      requests: WorkingMemoryPlanRequest[];
      saves: Array<[string, BrainConfig, BrainResourceUpdateScope | undefined]>;
      steers: BestWorkSteeringRequest[];
      saved(): BrainConfig | undefined;
      allowPlan(allowed: boolean): void;
    };
  }
}

/** Real renderer, inert in-browser bridge only. No app preload, Main, Worker,
 * actual brain/load/training, saved data, hardware or host effects. */
test("live Best Work keeps drafts private, scopes steering and unlocks RAM only for an exact hold", async () => {
  test.setTimeout(90_000);
  const root = process.cwd(), cacheDir = mkdtempSync(join(tmpdir(), "omni-best-work-ram-ui-"));
  const fixture = "/tests/e2e/whole-app-state-composition-fixture.html";
  const server = await createServer({ configFile: false, root, cacheDir, plugins: [react({ include: /\.[jt]sx$/ })],
    resolve: { alias: { "@shared": resolve(root, "src/shared"), "@renderer": resolve(root, "src/renderer/src") } },
    optimizeDeps: { entries: [resolve(root, fixture.slice(1))] },
    server: { host: "127.0.0.1", port: 0 }, logLevel: "warn" });
  const bundled = chromium.executablePath();
  const executablePath = existsSync(bundled) ? bundled : "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome";
  let browser: Awaited<ReturnType<typeof chromium.launch>> | undefined;
  try {
    await server.listen();
    const address = server.httpServer?.address();
    if (!address || typeof address === "string") throw new Error("No fixture listener.");
    const origin = `http://127.0.0.1:${address.port}`;
    browser = await chromium.launch({ headless: true, executablePath });
    const context = await browser.newContext({ viewport: { width: 1280, height: 800 }, reducedMotion: "reduce" });
    const deviceResources = { ...DEFAULT_DEVICE_RESOURCE_SETTINGS, storageDirectories: ["/fixture/primary"],
      allocations: [
        { deviceId: "ram:system", enabled: true, mode: "manual" as const, percent: 60, autoIncrease: false },
        { deviceId: "gpu:cuda:0", enabled: true, mode: "manual" as const, percent: 63, autoIncrease: false }
      ] };
    await context.addInitScript(({ topology, deviceResources }) => {
      try { localStorage.setItem("omni:onboarding:v1", JSON.stringify({ version: 1, outcome: "skipped" })); }
      catch { /* The browser's initial blank document has no origin. */ }
      const define = Object.defineProperty;
      Object.defineProperty = function <T>(object: T, key: PropertyKey, descriptor: PropertyDescriptor): T {
        if (object === window && key === "omni") {
          const api = descriptor.value as OmniApi;
          const listeners = new Set<(event: ChatStreamEvent) => void>();
          const requests: Window["bestWorkRamFixture"]["requests"] = [];
          const saves: Window["bestWorkRamFixture"]["saves"] = [];
          const steers: BestWorkSteeringRequest[] = [];
          let saved: BrainConfig | undefined, allowed = true;
          const get = api.brain.get, onStream = api.chat.onStream, GB = 1_000_000_000;
          api.brain.get = async id => {
            const brain = await get(id);
            saved ??= { ...brain.config, systemRamMode: "manual", systemRamSharePercent: 60,
              workingMemoryMode: "manual", contextWindowTokens: 4096, storagePoolMode: "manual",
              storagePoolBytes: 12 * GB, deviceResources };
            return { ...brain, config: structuredClone(saved) };
          };
          api.brain.update = async (id, config, scope) => {
            saves.push(structuredClone([id, config, scope]));
            saved = structuredClone(config);
            return api.brain.get(id);
          };
          api.chat.onStream = (listener, options) => {
            listeners.add(listener);
            const unsubscribe = onStream(listener, options);
            return () => { listeners.delete(listener); unsubscribe(); };
          };
          api.chat.steerBestWork = async request => { steers.push(structuredClone(request)); return true; };
          api.catalog.hardwareProfile = async () => ({ platform: "fixture", architecture: "fixture",
            recommendedTier: "micro", gpu: { available: false } }) as unknown as Awaited<ReturnType<OmniApi["catalog"]["hardwareProfile"]>>;
          api.catalog.deviceTopology = async () => topology;
          api.catalog.resourcePlan = async request => {
            requests.push(structuredClone(request));
            const percent = request.systemRamSharePercent ?? 70;
            return { allowed, mode: request.mode, warnings: [], blockers: allowed ? [] : ["Fixture allocation does not fit."],
              context: { selectedTokens: Number(request.requestedContextTokens ?? 8192), floorTokens: 2048, autoTokens: 8192,
                maximumTokens: 16384, suitableMinimumTokens: 2048, suitableMaximumTokens: 8192 },
              resources: { systemRamSharePercent: percent, systemRamBudgetBytes: 10 * GB * percent / 100,
                availableMemoryBytes: 12 * GB, totalMemoryBytes: 16 * GB, ramReserveBytes: 2 * GB, safeRamPoolBytes: 10 * GB,
                autoSystemRamSharePercent: 70, maximumStoragePoolBytes: 20 * GB, currentOmniAvailableBytes: 10 * GB,
                currentOmniShortfallBytes: 0, requiredStoragePoolBytes: 4 * GB, sharedStoragePoolBytes: 15 * GB,
                storagePoolMode: "manual", configuredMemorySpillBytes: 5000 },
              training: { storageClass: "fixture-storage", physicalBatchSize: 1, gradientAccumulation: 1, windowTokens: 8 },
              offload: { residentMemoryItems: 7, estimatedSlowdownPercent: 15, benchmark: { memoryBytesPerSecond: GB,
                storageBytesPerSecond: GB, sampleBytes: GB, measuredAt: "2026-11-25T00:00:00Z" } }
            } as unknown as Awaited<ReturnType<OmniApi["catalog"]["resourcePlan"]>>;
          };
          const noMobileEffect = async (): Promise<never> => { throw new Error("No phone operation exists in this renderer fixture."); };
          api.mobile = { status: async () => ({ schemaVersion: 1, protocolVersion: 2, state: "stopped",
            transportSecurity: "stopped", allowLan: false, baseUrls: [], devices: [] }),
            startPairing: noMobileEffect, stop: noMobileEffect, revoke: noMobileEffect };
          define(window, "bestWorkRamFixture", { value: { emit(event: ChatStreamEvent) {
            for (const listener of listeners) listener(structuredClone(event));
          }, requests, saves, steers, saved: () => saved, allowPlan: (next: boolean) => { allowed = next; } } });
          Object.defineProperty = define;
        }
        return define(object, key, descriptor);
      };
    }, { topology: deviceTopologyFixture(), deviceResources });
    const page = await context.newPage(), errors: string[] = [], external: string[] = [];
    page.setDefaultTimeout(10_000);
    page.on("pageerror", error => errors.push(error.message));
    await page.route("**/*", route => {
      const url = route.request().url();
      if (url.startsWith(origin + "/") || url.startsWith("data:")) return route.continue();
      external.push(url); return route.abort();
    });
    await page.goto(origin + fixture);
    await page.getByRole("heading", { name: "UI Fixture — no model", exact: true }).click();
    const nav = page.getByRole("navigation", { name: "Workspace", exact: true });
    const settings = () => nav.getByRole("button", { name: "Settings", exact: true }).click();
    const conversation = () => nav.getByRole("button", { name: "Conversation", exact: true }).click();
    const contextTokens = page.getByLabel("Working-memory tokens", { exact: true });
    const storage = page.getByLabel("Shared pool capacity", { exact: true });
    const cap = page.getByLabel("Omni share of safe pool", { exact: false });
    const update = page.getByRole("button", { name: "Save RAM allocation", exact: true });
    const fullSave = page.getByRole("button", { name: "Save memory & storage", exact: true });
    await settings();
    const saved = await page.evaluate(() => window.bestWorkRamFixture.saved()) as BrainConfig;
    await contextTokens.fill("6000");
    await storage.fill("14");
    await page.getByText("GPU/TPU/LPU/NPU memory & drives", { exact: true }).click();
    const gpu = page.getByLabel("Enable Discrete GPU", { exact: true });
    await gpu.uncheck();
    await conversation();
    const composer = page.getByLabel("Message UI Fixture — no model");
    await composer.fill("Synthetic retained invocation");
    await page.getByRole("button", { name: "Send message", exact: true }).click();
    const status = await page.evaluate(() => window.omniWholeAppComposition!.status());
    const [turnId] = status.pendingTurns;
    expect(turnId).toBeTruthy();
    await page.evaluate(() => window.omniWholeAppComposition!.start());
    await test.step("expand one candidate and steer the live episode through both UI paths", async () => {
      const episodeId = "live-best-work-episode";
      const draft = "Private draft from the second branch.", other = "Other private candidate draft.";
      const event: ChatStreamEvent = { type: "chat-cognition", id: "best-work-start", brainId: status.id,
        turnId: turnId!, sequence: 10, createdAt: "2026-11-25T00:00:00.000Z",
        progress: { phase: "best-work", active: true, episodeId, completedBranches: 1, admittedBranches: 3,
          branches: [{ index: 0, state: "ready", text: other, tokens: 22 },
            { index: 1, state: "running", text: draft, tokens: 12 }, { index: 2, state: "queued" }] } };
      await page.evaluate(event => window.bestWorkRamFixture.emit(event), event);
      const marker = page.getByText("Best Work 1/3", { exact: true });
      const draftText = page.getByText(draft, { exact: true });
      await expect(marker).toBeVisible();
      await expect(draftText).toBeHidden();
      await marker.click();
      await expect(draftText).toBeHidden();
      const branch = page.locator("details.best-work-branch").filter({ hasText: draft });
      await branch.locator(":scope > summary").click();
      await expect(branch.locator(".best-work-branch__text")).toHaveText(draft);
      await expect(page.getByText(other, { exact: true })).toBeHidden();
      await expect(page.locator(".message__text-segment, article.message--brain")).toHaveCount(0);

      const oneBranchText = "Explore one approach.", allBranchesText = "Check all approaches.";
      await branch.getByLabel("Direction for Branch 2", { exact: true }).fill(oneBranchText);
      await branch.getByRole("button", { name: "Steer branch", exact: true }).click();
      await expect(branch.getByText("Direction sent to this branch.", { exact: true })).toBeVisible();
      await composer.fill(allBranchesText);
      await page.getByRole("button", { name: "Steer current turn", exact: true }).click();
      await expect(composer).toHaveValue("");
      await expect.poll(() => page.evaluate(() => window.bestWorkRamFixture.steers)).toEqual([
        { brainId: status.id, turnId, episodeId, text: oneBranchText, branchIndex: 1 },
        { brainId: status.id, turnId, episodeId, text: allBranchesText }
      ]);
      await expect(page.locator(".message__text-segment, article.message--brain")).toHaveCount(0);
      await branch.locator(":scope > summary").click();
      await expect(draftText).toBeHidden();
    });
    await settings();
    await cap.fill("78");
    await expect(fullSave).toBeDisabled();
    type RecoveryEvent = Extract<ChatStreamEvent, { type: "chat-output-recovery" }>;
    const push = (sequence: number, overrides: Partial<RecoveryEvent> = {}) => {
      const event: RecoveryEvent = { type: "chat-output-recovery", state: "held",
        recoveryKind: "best-work-agent-ram", notice: "Fixture output is held", id: `held-${sequence}`, brainId: status.id,
        turnId: turnId!, sequence, createdAt: "2026-11-25T00:00:00.000Z", ...overrides };
      return page.evaluate(event => window.bestWorkRamFixture.emit(event), event);
    };
    await push(20, { brainId: "foreign-brain" });
    await push(21, { turnId: "foreign-turn" });
    await push(23, { recoveryKind: undefined });
    await push(22); // Older than the exact turn's ordinary output-recovery notice.
    await expect(update).toHaveCount(0);
    await expect(fullSave).toBeDisabled();
    await expect.poll(() => page.evaluate(() => window.bestWorkRamFixture.saves.length)).toBe(0);

    await page.evaluate(() => window.bestWorkRamFixture.allowPlan(false));
    await push(24);
    await expect(update).toBeVisible({ timeout: 6_000 });
    await expect(contextTokens).toBeDisabled();
    await expect(storage).toBeDisabled();
    await expect(gpu).toBeDisabled();
    await page.getByText("Phone companion", { exact: true }).click();
    await expect(page.getByRole("button", { name: "Pair a phone", exact: true })).toBeDisabled();
    await expect(cap).toBeEnabled();
    await expect(page.getByText("Fixture allocation does not fit.")).toBeVisible();
    await expect(update).toBeDisabled();

    await page.evaluate(() => window.bestWorkRamFixture.allowPlan(true));
    await cap.fill("87");
    await expect(update).toBeEnabled();
    const expectedDevices = { ...deviceResources, allocations: deviceResources.allocations.map(entry => entry.deviceId === "ram:system"
      ? { ...entry, percent: 87 } : entry) };
    expect(await page.evaluate(() => window.bestWorkRamFixture.requests.at(-1))).toEqual({
      brainId: status.id, mode: "manual", requestedItems: String(saved.workingMemorySlots), requestedContextTokens: "4096",
      systemRamMode: "manual", systemRamSharePercent: 87, storagePoolMode: "manual", storagePoolBytes: "12000000000",
      deviceResources: expectedDevices, acceleratorAvailable: false
    });
    await update.click();
    await expect.poll(() => page.evaluate(() => window.bestWorkRamFixture.saves)).toEqual([
      [status.id, { ...saved, deviceResources: expectedDevices, systemRamSharePercent: 87 }, { bestWorkRamTurnId: turnId }]
    ]);
    await expect(update).toBeDisabled();

    await push(25, { state: "resuming" });
    await push(24); // A late held notification must not undo resuming.
    await expect(update).toHaveCount(0);
    await expect(fullSave).toBeDisabled();
    await conversation();
    await expect(page.locator(".message__text-segment, article.message--brain")).toHaveCount(0);
    const final = await page.evaluate(() => window.omniWholeAppComposition!.status());
    expect(final.pendingTurns).toEqual([turnId]);
    expect(final.receipts.filter(value => value.operation === "synthetic-send-registered")).toHaveLength(1);
    expect(final.models).toBe(0);
    expect(final.hostEffects).toBe(0);
    expect(final.denied.filter(value => /brain\.(create|load)|train|tool\.execute/.test(value))).toEqual([]);
    expect(errors).toEqual([]);
    expect(external).toEqual([]);
  } finally {
    await browser?.close();
    await server.close();
    rmSync(cacheDir, { recursive: true, force: true });
  }
});
