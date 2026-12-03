import { expect, test, type Page } from "@playwright/test";
import { createServer, type ViteDevServer } from "vite";
import react from "@vitejs/plugin-react";
import { mkdtemp, rm, statfs } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
test.use({ channel: "chrome", viewport: { width: 1440, height: 1000 }, actionTimeout: 10000, trace: "off", screenshot: "off", video: "off",
  launchOptions: { args: ["--disk-cache-size=1", "--media-cache-size=1", "--disable-gpu-shader-disk-cache"] } });
test.setTimeout(90000);
let server: ViteDevServer, base: string, cache: string;
test.beforeAll(async () => {
  const space = await statfs(resolve(import.meta.dirname, "../.."), { bigint: true });
  // User-authorized temporary no-engine fixture floor; product policy is unchanged.
  if (space.bavail * space.bsize < 19n * 1024n ** 3n + 32n * 1024n ** 2n) throw new Error("Owned fixture not started: 19 GiB temporary fixture reserve plus bounded-cache headroom is unavailable.");
  cache = await mkdtemp(join(tmpdir(), "omni-retained-tabs-cache-"));
  server = await createServer({ configFile: false, root: resolve(import.meta.dirname, "../.."), cacheDir: cache, plugins: [react()],
    resolve: { alias: { "@shared": resolve(import.meta.dirname, "../../src/shared") } },
    server: { host: "127.0.0.1", port: 0, hmr: false, watch: null }, optimizeDeps: { noDiscovery: true, include: ["react", "react-dom/client"] } });
  await server.listen(); const address = server.httpServer!.address(); if (!address || typeof address === "string") throw new Error("Owned fixture did not bind loopback."); base = `http://127.0.0.1:${address.port}`;
});
test.afterAll(async () => { await server?.close(); if (cache) await rm(cache, { recursive: true, force: true }); });
test.beforeEach(async () => {
  const space = await statfs(resolve(import.meta.dirname, "../.."), { bigint: true });
  if (space.bavail * space.bsize < 19n * 1024n ** 3n) throw new Error("Owned fixture stopped: the 19 GiB temporary fixture reserve is unavailable.");
});
async function open(page: Page, app = false) {
  await page.route("**/*", route => route.request().url().startsWith(`${base}/`) ? route.continue() : route.abort());
  await page.goto(`${base}/tests/e2e/workspace-tabs-fixture.html${app ? "?app=1" : ""}`);
}
test("drafts, queues, hidden output and exact mounts survive moving, closing and reopening tabs", async ({ page }) => {
  const errors: string[] = []; page.on("pageerror", error => errors.push(error.message));
  await open(page); await page.getByRole("button", { name: "Open A", exact: true }).click();
  await page.getByLabel("Draft A", { exact: true }).fill("A retained draft"); await page.getByRole("button", { name: "Queue A", exact: true }).click();
  await page.getByRole("button", { name: "New tab", exact: true }).click(); await page.getByRole("button", { name: "Open B", exact: true }).click();
  await page.getByLabel("Draft B", { exact: true }).fill("B separate draft"); await page.getByRole("button", { name: "Queue B", exact: true }).click();
  await page.evaluate(() => (window as unknown as { __tabsFixture: { emit(id: string, delta: string): void } }).__tabsFixture.emit("a", "A output while hidden"));
  await page.getByRole("button", { name: "Open A", exact: true }).click();
  await expect(page.getByLabel("Draft A", { exact: true })).toHaveValue("A retained draft");
  await expect(page.locator('[data-probe-output="brain:a"]')).toHaveText("A output while hidden");
  await page.getByRole("tab", { name: "◉ A", exact: true }).click({ button: "right" }); await page.getByRole("menuitem", { name: "Move to split right", exact: true }).click();
  await expect(page.getByLabel("Draft A", { exact: true })).toBeVisible(); await expect(page.getByLabel("Draft B", { exact: true })).toBeVisible();
  await expect(page.locator('[data-probe-queue="brain:a"]')).toHaveText("A retained draft");
  await expect(page.locator('[data-probe-queue="brain:b"]')).toHaveText("B separate draft");
  await page.getByRole("button", { name: "Close A tab", exact: true }).click();
  await page.evaluate(() => (window as unknown as { __tabsFixture: { emit(id: string, delta: string): void } }).__tabsFixture.emit("a", " and after close"));
  await page.getByRole("button", { name: "Open A", exact: true }).click();
  await expect(page.getByLabel("Draft A", { exact: true })).toHaveValue("A retained draft");
  await expect(page.locator('[data-probe-output="brain:a"]')).toHaveText("A output while hidden and after close");
  const custody = await page.evaluate(() => { const { mounts, unmounts } = (window as unknown as { __tabsFixture: { mounts: Record<string, number>; unmounts: Record<string, number> } }).__tabsFixture; return { mounts, unmounts }; });
  expect(custody.mounts["brain:a"]).toBe(1); expect(custody.mounts["brain:b"]).toBe(1);
  expect(custody.unmounts["brain:a"] ?? 0).toBe(0); expect(custody.unmounts["brain:b"] ?? 0).toBe(0); expect(errors).toEqual([]);
});
test("View/native commands and the drag-drop handlers preserve unique owners and current focus", async ({ page }) => {
  await open(page); await page.getByRole("button", { name: "Open A", exact: true }).click();
  await page.getByRole("button", { name: "View ▾", exact: true }).click(); await page.getByRole("menuitem", { name: "Split below", exact: true }).click();
  await expect(page.locator(".workspace-pane-chrome")).toHaveCount(2); await page.getByRole("button", { name: "Open B", exact: true }).click();
  await page.evaluate(() => {
    const transfer = new DataTransfer(); const tab = [...document.querySelectorAll<HTMLElement>(".workspace-tab")].find(node => node.textContent?.includes("B"))!;
    tab.dispatchEvent(new DragEvent("dragstart", { bubbles: true, dataTransfer: transfer }));
    Object.assign(window, { __tabDrag: transfer });
  });
  await expect(page.locator(".workspace-pane-drop-right").first()).toBeVisible();
  await page.locator(".workspace-pane-drop-right").first().evaluate(node => {
    const dataTransfer = (window as unknown as { __tabDrag: DataTransfer }).__tabDrag;
    node.dispatchEvent(new DragEvent("drop", { bubbles: true, dataTransfer }));
  });
  await expect(page.locator(".workspace-pane-chrome")).toHaveCount(3); await expect(page.getByRole("tab", { name: "◉ B", exact: true })).toHaveCount(1);
  await page.evaluate(() => (window as unknown as { __tabsFixture: { command(command: string): void } }).__tabsFixture.command("close-pane"));
  await expect(page.locator(".workspace-pane-chrome")).toHaveCount(2);
  await page.evaluate(() => (window as unknown as { __tabsFixture: { command(command: string): void } }).__tabsFixture.command("new-tab"));
  await expect(page.locator('.workspace-pane-chrome.is-focused [role="tab"][aria-selected="true"]')).toHaveText("⌂ Home");
  expect(await page.locator('[data-workspace-session="brain:a"]').count()).toBe(1); expect(await page.locator('[data-workspace-session="brain:b"]').count()).toBe(1);
});
test("Setup reports refused device detection and can retry without creating a brain", async ({ page }) => {
  const errors: string[] = []; page.on("pageerror", error => errors.push(error.message));
  await page.route("**/*", route => route.request().url().startsWith(`${base}/`) ? route.continue() : route.abort());
  await page.goto(`${base}/tests/e2e/whole-app-state-composition-fixture.html`);
  await page.getByRole("button", { name: "Skip tutorial", exact: true }).click();
  await page.getByRole("button", { name: "Build a new brain", exact: true }).click();
  await page.getByRole("button", { name: "Continue", exact: true }).click();
  await page.getByRole("button", { name: "Continue", exact: true }).click();
  await expect(page.getByRole("heading", { name: "Memory & storage", exact: true })).toBeVisible();
  await expect(page.getByRole("alert")).toBeVisible();
  const retry = page.getByRole("button", { name: "Retry device detection", exact: true });
  const attempts = () => page.evaluate(() =>
    (window as unknown as { omniWholeAppComposition: { status(): { denied: string[] } } })
      .omniWholeAppComposition.status().denied.filter(operation => operation === "catalog.hardwareProfile").length);
  await expect(retry).toBeEnabled(); const before = await attempts(); await retry.click();
  await expect.poll(attempts).toBeGreaterThan(before);
  await expect(retry).toBeEnabled(); await expect(page.getByRole("alert")).toBeVisible();
  expect(errors).toEqual([]);
});

test("the actual disconnected App keeps narrow split screens fitted in a wide window and IDs scoped", async ({ page }) => {
  const errors: string[] = []; page.on("pageerror", error => errors.push(error.message));
  await open(page, true);
  await page.getByRole("button", { name: "Skip tutorial", exact: true }).click();
  await page.locator(".brain-card").filter({ has: page.getByRole("heading", { name: "Aster", exact: true }) }).getByText("Open mind", { exact: true }).click();
  await page.getByLabel("Message Aster", { exact: true }).fill("Kept while closed");
  await page.getByRole("button", { name: "View ▾", exact: true }).click(); await page.getByRole("menuitem", { name: "Split right", exact: true }).click();
  await page.locator(".brain-card").filter({ has: page.getByRole("heading", { name: "Morrow", exact: true }) }).getByText("Open mind", { exact: true }).click();
  await page.getByRole("button", { name: "View ▾", exact: true }).click(); await page.getByRole("menuitem", { name: "Split right", exact: true }).click();
  const morrow = page.locator('[data-workspace-session="brain:morrow"]');
  for (const layout of ["classic", "expressive", "glass"]) {
    await page.evaluate(layout => { document.documentElement.dataset.layout = layout; document.documentElement.dataset.workspaceArrangement = "mixed"; }, layout);
    const geometry = await morrow.evaluate(host => {
      const pane = host.getBoundingClientRect(); const chat = host.querySelector<HTMLElement>(".chat-layout")!, conversation = host.querySelector<HTMLElement>(".conversation")!, input = host.querySelector<HTMLElement>(".composer")!;
      return { width: pane.width, chatOverflow: chat.scrollWidth - chat.clientWidth, conversationLeft: conversation.getBoundingClientRect().left - pane.left, right: input.getBoundingClientRect().right - pane.right, bottom: input.getBoundingClientRect().bottom - pane.bottom, grid: getComputedStyle(chat).gridTemplateColumns };
    });
    expect(geometry.width).toBeLessThan(400); expect(geometry.chatOverflow).toBeLessThanOrEqual(2); expect(geometry.conversationLeft).toBeGreaterThanOrEqual(-1); expect(geometry.right).toBeLessThanOrEqual(2); expect(geometry.bottom, JSON.stringify({ layout, ...geometry })).toBeLessThanOrEqual(2);
  }
  await morrow.getByRole("button", { name: "Tools & permissions", exact: true }).click();
  const aster = page.locator('[data-workspace-session="brain:aster"]'); await aster.getByRole("button", { name: "Tools & permissions", exact: true }).click();
  for (const pane of [aster, morrow]) {
    const permissions = pane.getByRole("group", { name: "Calculator permission", exact: true });
    await expect(permissions).toBeVisible();
    await expect(permissions.getByRole("button")).toHaveCount(4);
  }
  const duplicates = await page.evaluate(() => { const ids = [...document.querySelectorAll<HTMLElement>("[id]")].map(node => node.id); return ids.filter((id, index) => ids.indexOf(id) !== index); }); expect(duplicates).toEqual([]);
  await page.getByRole("button", { name: "Close Aster tab", exact: true }).click();
  await page.locator('.workspace-session-host[data-focused="true"] .brain-card').filter({ has: page.getByRole("heading", { name: "Aster", exact: true }) }).getByText("Open mind", { exact: true }).click();
  await expect(aster.getByRole("heading", { name: "Tools & permissions", exact: true })).toBeVisible();
  await aster.getByRole("button", { name: "Conversation", exact: true }).click(); await expect(page.getByLabel("Message Aster", { exact: true })).toHaveValue("Kept while closed");
  expect(errors).toEqual([]); expect(await page.evaluate(() => (window as Window & { omni?: unknown }).omni)).toBeUndefined();
});
