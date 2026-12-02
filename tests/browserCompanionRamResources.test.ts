import { readFile } from "node:fs/promises";
import { chromium, expect } from "@playwright/test";
import { it } from "vitest";

const chrome = process.env.OMNI_BROWSER_TEST_CHROME;
const assets = new URL("../src/main/browserCompanion/", import.meta.url);

it.skipIf(!chrome)("confirms RAM preferences and storage budgets separately, including older hosts", async () => {
  const browser = await chromium.launch({ executablePath: chrome });
  try {
    const page = await browser.newPage();
    page.setDefaultTimeout(3500);
    const writes: Array<{ id: string; payload: unknown }> = [];
    type Storage = { mode: "auto" | "manual"; bytes: number; automaticIncrease?: boolean; spillEnabled?: boolean };
    type Allocation = { configSha256: string; mode: string; percent: number; contextTokens: number; ramAutoIncrease?: boolean; storage?: Storage };
    const resources: Record<string, Allocation> = {
      capable: { configSha256: "a".repeat(64), mode: "auto", percent: 0, contextTokens: 2048, ramAutoIncrease: false,
        storage: { mode: "auto", bytes: 4_000_000_000, automaticIncrease: false, spillEnabled: true } },
      fixed: { configSha256: "c".repeat(64), mode: "auto", percent: 0, contextTokens: 2048,
        storage: { mode: "manual", bytes: 2_000_000_000 } },
      legacy: { configSha256: "b".repeat(64), mode: "auto", percent: 0, contextTokens: 2048 }
    };
    let mismatchSpill = false, declineDrives = false;
    await page.route("https://companion.test/**", async route => {
      const { pathname } = new URL(route.request().url());
      const staticAsset = /^\/companion\/(?:([A-Za-z]+\.(?:js|css)))?$/.exec(pathname);
      if (staticAsset) {
        const asset = staticAsset[1] ?? "index.html";
        const contentType = asset.endsWith(".js") ? "text/javascript" : asset.endsWith(".css") ? "text/css" : "text/html";
        return route.fulfill({ body: await readFile(new URL(asset, assets), "utf8"), contentType });
      }
      if (pathname === "/companion/api/v1/pair") return route.fulfill({ json: { token: "t".repeat(43) } });
      if (pathname === "/companion/api/v1/brains") return route.fulfill({ json: { brains: [
        { id: "capable", name: "Capable fixture", readiness: "ready" }, { id: "fixed", name: "Fixed storage fixture", readiness: "ready" },
        { id: "legacy", name: "Legacy fixture", readiness: "ready" }
      ] } });
      const match = /^\/companion\/api\/v1\/brains\/(capable|fixed|legacy)\/(messages|resources)$/.exec(pathname);
      if (!match) return route.abort();
      if (match[2] === "messages") return route.fulfill({ json: { messages: [], hasOlder: false } });
      const id = match[1]!;
      const saved = resources[id]!;
      if (route.request().method() === "POST") {
        const payload = route.request().postDataJSON();
        writes.push({ id, payload });
        if (payload.requestSpillDrives && declineDrives)
          return route.fulfill({ status: 409, json: { error: "Studio declined the spill-drive request." } });
        saved.configSha256 = String(writes.length).repeat(64);
        if (payload.requestSpillDrives && saved.storage) {
          saved.storage = { ...saved.storage, bytes: 8_000_000_003 };
        } else if (payload.storage) {
          const storage: Storage = payload.storage;
          saved.storage = { ...storage, bytes: id === "fixed" ? storage.bytes + 1 : storage.mode === "auto" ? 7_000_000_009 : storage.bytes,
            ...(mismatchSpill && id === "capable" ? { spillEnabled: !storage.spillEnabled } : {}) };
        } else {
          const { mode, percent, contextTokens, ramAutoIncrease } = payload;
          Object.assign(saved, { mode, percent, contextTokens });
          if (typeof ramAutoIncrease === "boolean") saved.ramAutoIncrease = ramAutoIncrease;
        }
      }
      return route.fulfill({ json: { schemaVersion: 1, minimumContextTokens: 512, ...saved,
        ...(id === "capable" ? { canRequestSpillDrives: true } : {}) } });
    });

    const confirmations: string[] = [];
    let accept = false;
    page.on("dialog", async dialog => {
      confirmations.push(dialog.message());
      if (accept) await dialog.accept(); else await dialog.dismiss();
    });
    const review = page.getByRole("button", { name: "Review RAM and context" });
    const apply = page.getByRole("button", { name: "Apply allocation" });
    const increase = page.getByRole("checkbox", { name: "Auto-increase RAM" });
    const context = page.getByRole("spinbutton", { name: "Context tokens" });
    const storageMode = page.getByLabel("Storage mode");
    const budget = page.getByLabel("Storage budget (GB)");
    const increaseStorage = page.getByRole("checkbox", { name: "Auto-increase storage" });
    const spill = page.getByRole("checkbox", { name: "Use existing spill storage" });
    const applyStorage = page.getByRole("button", { name: "Apply storage budget" });
    const requestDrives = page.getByRole("button", { name: "Request spill drives on Studio" });
    const brains = page.getByRole("navigation", { name: "Brain selection" }).getByRole("combobox");
    await page.goto("https://companion.test/companion/");
    await page.getByLabel("One-time code").fill("123456");
    await page.getByRole("button", { name: "Pair", exact: true }).click();
    await expect(page.locator("#status")).toHaveText("Connected to Studio.");
    await page.getByText("RAM and context", { exact: true }).click();
    await expect(requestDrives).toBeHidden();
    await review.click();
    await expect(increase).toBeVisible();
    await expect(increase).not.toBeChecked();

    await increase.check();
    await page.getByLabel("RAM mode").selectOption("manual");
    await page.getByLabel("RAM share (%)").fill("70");
    await context.fill("4096");
    await apply.click();
    await expect(apply).toBeEnabled();
    expect(confirmations).toHaveLength(1);
    expect(confirmations[0]).toMatch(/Auto-increase RAM: Off.*On/);
    expect(confirmations[0]).toContain("70%");
    expect(confirmations[0]).toContain("4096");
    expect(writes).toEqual([]);

    accept = true;
    await apply.click();
    await expect(apply).toBeEnabled();
    expect(writes[0]).toEqual({ id: "capable", payload: {
      configSha256: "a".repeat(64), contextTokens: 4096, mode: "manual", percent: 70, ramAutoIncrease: true, confirmed: true
    } });
    await expect(increase).toBeChecked();

    await context.fill("8192");
    await apply.click();
    await expect(apply).toBeEnabled();
    expect(confirmations).toHaveLength(2);
    expect(writes[1]).toEqual({ id: "capable", payload: {
      configSha256: "1".repeat(64), contextTokens: 8192, mode: "manual", percent: 70
    } });

    await increase.uncheck();
    await apply.click();
    await expect(apply).toBeEnabled();
    expect(confirmations[2]).toMatch(/Auto-increase RAM: On.*Off/);
    expect(writes[2]).toEqual({ id: "capable", payload: {
      configSha256: "2".repeat(64), contextTokens: 8192, mode: "manual", percent: 70, ramAutoIncrease: false, confirmed: true
    } });

    await expect(applyStorage).toBeVisible({ timeout: 2000 });
    await expect(spill).toBeChecked({ timeout: 2000 });
    await expect(budget).toBeHidden();
    await storageMode.selectOption("manual");
    await expect(budget).toHaveValue("4");
    await budget.fill("0.0000000001");
    await applyStorage.click();
    await expect(applyStorage).toBeEnabled();
    expect(confirmations).toHaveLength(3);
    expect(writes).toHaveLength(3);

    await budget.fill("5.125000001");
    await increaseStorage.check();
    accept = false;
    await applyStorage.click();
    await expect(applyStorage).toBeEnabled();
    expect(confirmations[3]).toContain("5.125000001 GB");
    expect(confirmations[3]).toMatch(/Auto-increase storage: Off.*On/);
    expect(writes).toHaveLength(3);
    accept = true;
    await applyStorage.click();
    await expect(page.locator("#status")).toHaveText("Storage budget updated on Studio.");
    expect(writes[3]).toEqual({ id: "capable", payload: { configSha256: "3".repeat(64), confirmed: true,
      storage: { mode: "manual", bytes: 5_125_000_001, automaticIncrease: true, spillEnabled: true }
    } });
    await expect(context).toHaveValue("8192");

    await budget.fill("9");
    await storageMode.selectOption("auto");
    await expect(budget).toBeHidden();
    await spill.uncheck();
    await expect(increaseStorage).not.toBeChecked();
    await expect(increaseStorage).toBeDisabled();
    await applyStorage.click();
    await expect(applyStorage).toBeEnabled();
    expect(confirmations[5]).toMatch(/Use existing spill storage: (?:On.*)?Off/);
    expect(confirmations[5]).toMatch(/authorized drive.*unchanged/i);
    expect(writes[4]).toEqual({ id: "capable", payload: { configSha256: "4".repeat(64), confirmed: true,
      storage: { mode: "auto", bytes: 5_125_000_001, automaticIncrease: false, spillEnabled: false }
    } });
    await storageMode.selectOption("manual");
    await expect(budget).toHaveValue("7.000000009");
    await expect(spill).not.toBeChecked();
    await spill.check();
    await expect(increaseStorage).toBeEnabled();
    await expect(increaseStorage).not.toBeChecked();
    mismatchSpill = true;
    await applyStorage.click();
    await expect(page.locator("#status")).toContainText("Studio did not confirm");
    expect(writes[5]).toEqual({ id: "capable", payload: { configSha256: "5".repeat(64), confirmed: true,
      storage: { mode: "manual", bytes: 7_000_000_009, automaticIncrease: false, spillEnabled: true }
    } });

    await brains.selectOption("fixed");
    await expect(applyStorage).toBeHidden();
    await review.click();
    await expect(budget).toHaveValue("2");
    await expect(increaseStorage).toBeHidden();
    await expect(spill).toBeHidden();
    await expect(requestDrives).toBeHidden();
    await budget.fill("2.000000001");
    await applyStorage.click();
    await expect(page.locator("#status")).toContainText("Studio did not confirm");
    expect(writes[6]).toEqual({ id: "fixed", payload: { configSha256: "c".repeat(64), confirmed: true,
      storage: { mode: "manual", bytes: 2_000_000_001 }
    } });

    await brains.selectOption("legacy");
    await expect(apply).toBeHidden();
    await review.click();
    await expect(context).toHaveValue("2048");
    await expect(increase).toBeHidden();
    await expect(applyStorage).toBeHidden();
    await context.fill("4096");
    await apply.click();
    await expect(apply).toBeEnabled();
    expect(confirmations).toHaveLength(8);
    expect(writes).toHaveLength(8);
    expect(writes[7]).toEqual({ id: "legacy", payload: {
      configSha256: "b".repeat(64), contextTokens: 4096, mode: "auto", percent: 0
    } });
    await expect(requestDrives).toBeHidden();

    await brains.selectOption("capable");
    await review.click();
    await expect(requestDrives).toBeVisible({ timeout: 2000 });
    accept = false;
    await requestDrives.click();
    await expect(requestDrives).toBeEnabled();
    expect(confirmations[8]).toMatch(/approve.*select folders on Studio/i);
    expect(confirmations[8]).toMatch(/no folder paths are sent/i);
    expect(writes).toHaveLength(8);
    accept = true;
    await requestDrives.click();
    await expect(page.locator("#status")).toHaveText("Spill drives added on Studio.");
    expect(writes[8]).toEqual({ id: "capable", payload: {
      configSha256: "6".repeat(64), confirmed: true, requestSpillDrives: true
    } });
    await expect(context).toHaveValue("8192");
    await expect(budget).toHaveValue("8.000000003");
    declineDrives = true;
    await requestDrives.click();
    await expect(page.locator("#status")).toHaveText("Studio declined the spill-drive request.");
    expect(writes[9]).toEqual({ id: "capable", payload: {
      configSha256: "9".repeat(64), confirmed: true, requestSpillDrives: true
    } });
    await expect(budget).toHaveValue("8.000000003");
  } finally { await browser.close(); }
}, 15_000);
