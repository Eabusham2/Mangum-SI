/** Bounded, owned no-engine UI check. Never starts Electron or reads app data. */
import { createHash } from "node:crypto";
import { appendFileSync, existsSync, mkdirSync, mkdtempSync, readFileSync, readdirSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { dirname, join, relative, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { assertAuditResources } from "../tests/e2e/whole-app-audit-resources.mjs";
import { chromium, expect } from "@playwright/test";

const repository = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const stage = mkdtempSync(join(repository, ".runtime/plan-gap-ui-")), site = join(stage, "site"); mkdirSync(site);
const sourceEntry = "tests/e2e/plan-gap-ui-fixture.html";
const connectionDelta = process.argv.includes("--connection-delta");
const adobeDelta = process.argv.includes("--adobe-delta");
const result = { format: "omni-plan-gap-ui-check", version: 1, stage, state: "running", startedAt: new Date().toISOString(),
  boundary: { synthetic: true, ipc: false, models: 0, workers: 0, realAccounts: 0, hostActions: 0, externalEffects: 0,
    productPackageEvidence: false, learnedCapabilityEvidence: false, full384Matrix: false },
  scope: adobeDelta ? "backend-ready-adobe-login-and-compact-card-delta" : connectionDelta ? "compact-connected-card-and-owner-change-delta" : "bounded-changed-component-cells",
  cases: [], images: [], unexpectedRequests: [], consoleErrors: [], pageErrors: [], checks: [] };
const hash = bytes => createHash("sha256").update(bytes).digest("hex");
const inventory = roots => {
  const files = [];
  const visit = path => {
    for (const entry of readdirSync(path, { withFileTypes: true }).sort((a, b) => a.name.localeCompare(b.name))) {
      const next = join(path, entry.name);
      if (entry.isDirectory()) visit(next); else if (entry.isFile()) { const bytes = readFileSync(next); files.push({ path: relative(repository, next), bytes: bytes.length, sha256: hash(bytes) }); }
      else throw Error(`Unsupported fixture/source entry: ${next}`);
    }
  };
  roots.forEach(visit); return files;
};
const sourceState = () => [...inventory([join(repository, "src/renderer"), join(repository, "src/shared")]),
  ...[sourceEntry, "tests/e2e/plan-gap-ui-fixture.tsx", "tests/e2e/plan-gap-ui-fixture.css", relative(repository, fileURLToPath(import.meta.url))].map(path => {
    const bytes = readFileSync(join(repository, path)); return { path, bytes: bytes.length, sha256: hash(bytes) }; })];
const save = () => writeFileSync(join(stage, "result.json"), JSON.stringify(result, null, 2) + "\n");
let server, browser;
const check = (condition, label) => { if (!condition) throw Error(label); result.checks.push(label); };
async function capture(page, locator, name, cell) {
  assertAuditResources(repository, stage, `capture:${name}`);
  await locator.scrollIntoViewIfNeeded();
  const path = join(stage, `${String(result.images.length + 1).padStart(2, "0")}-${cell}-${name}.png`);
  await locator.screenshot({ path, animations: "disabled" });
  const bytes = readFileSync(path); result.images.push({ path, cell, name, bytes: bytes.length, sha256: hash(bytes) }); save();
}
try {
  assertAuditResources(repository, stage, "before-owned-static-build");
  const before = sourceState(); result.sourceFiles = before; result.sourceFingerprint = hash(JSON.stringify(before)); save();
  if (connectionDelta || adobeDelta) {
    const baselineArgument = process.argv.find(value => value.startsWith("--baseline="))?.slice("--baseline=".length);
    if (!baselineArgument) throw Error("Delta checks require --baseline=PATH to a retained passing result.json from a full run of this script.");
    const baselinePath = resolve(repository, baselineArgument), baseline = JSON.parse(readFileSync(baselinePath, "utf8"));
    check(baseline.state === "passed" && baseline.images.length === 52 && baseline.cases.length === 4, "retains completed 4-cell/52-image baseline without replaying its controls");
    result.retainedBaseline = { path: baselinePath, sourceFingerprint: baseline.sourceFingerprint, images: baseline.images.length,
      sourceChanges: before.filter(file => baseline.sourceFiles.find(old => old.path === file.path)?.sha256 !== file.sha256).map(file => file.path) };
  }
  const [{ build }, { default: react }] = await Promise.all([import("vite"), import("@vitejs/plugin-react")]);
  await build({ configFile: false, root: repository, base: "./", publicDir: false, plugins: [react()], clearScreen: false,
    resolve: { alias: { "@shared": join(repository, "src/shared"), "@renderer": join(repository, "src/renderer/src") } },
    build: { outDir: site, emptyOutDir: false, sourcemap: false, minify: "esbuild", target: "es2022", rollupOptions: { input: join(repository, sourceEntry) } } });
  check(hash(JSON.stringify(sourceState())) === result.sourceFingerprint, "source unchanged across isolated compilation");
  const files = inventory([site]); result.compiledFiles = files; const allowed = new Map(files.map(file => ["/" + relative(site, join(repository, file.path)), file]));
  server = createServer((request, response) => {
    const path = new URL(request.url, "http://127.0.0.1").pathname, file = allowed.get(decodeURIComponent(path));
    if (!file || request.method !== "GET") { response.writeHead(404); response.end(); return; }
    const bytes = readFileSync(join(repository, file.path)); if (hash(bytes) !== file.sha256) { response.writeHead(409); response.end(); return; }
    const mime = path.endsWith(".html") ? "text/html" : path.endsWith(".js") ? "text/javascript" : path.endsWith(".css") ? "text/css" : "application/octet-stream";
    response.writeHead(200, { "content-type": mime, "cache-control": "no-store", "x-content-type-options": "nosniff",
      "content-security-policy": "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; font-src 'self' data:; connect-src 'none'; frame-src 'none'; object-src 'none'; base-uri 'none'; form-action 'none'" }); response.end(bytes);
    appendFileSync(join(stage, "requests.jsonl"), JSON.stringify({ path, bytes: bytes.length, sha256: file.sha256 }) + "\n");
  });
  await new Promise(resolveListen => server.listen(0, "127.0.0.1", resolveListen));
  const origin = `http://127.0.0.1:${server.address().port}`; result.origin = origin;
  const executablePath = [chromium.executablePath(), "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"].find(existsSync);
  check(Boolean(executablePath), "uses already installed browser; no runtime download");
  result.browserExecutable = executablePath;
  assertAuditResources(repository, stage, "before-owned-browser");
  browser = await chromium.launch({ executablePath, headless: true, args: ["--disk-cache-size=0", "--media-cache-size=0", "--disable-gpu-shader-disk-cache"] });
  result.browser = await browser.version();
  const cells = adobeDelta ? [{ width: 1280, theme: "light" }, { width: 360, theme: "dark" }]
    : (connectionDelta ? [360] : [1280, 360]).flatMap(width => ["dark", "light"].map(theme => ({ width, theme })));
  for (const { width, theme } of cells) {
    const cell = `${width}-${theme}`; assertAuditResources(repository, stage, cell);
    const context = await browser.newContext({ viewport: { width, height: 900 }, colorScheme: theme });
    await context.route("**/*", route => {
      if (route.request().url().startsWith(origin + "/")) return route.continue();
      result.unexpectedRequests.push({ cell, url: route.request().url() }); return route.abort();
    });
    const page = await context.newPage(); page.setDefaultTimeout(12000);
    page.on("console", message => { if (message.type() === "error") result.consoleErrors.push({ cell, message: message.text() }); });
    page.on("pageerror", error => result.pageErrors.push({ cell, message: error.message }));
    try {
      await page.goto(origin + "/" + sourceEntry); await expect(page.getByRole("button", { name: "Add connected app", exact: true })).toBeVisible();
      await page.getByLabel("Fixture appearance", { exact: true }).selectOption(theme);
      if (adobeDelta) {
        await page.goto(origin + "/" + sourceEntry + "?adobeReady=0");
        await page.getByLabel("Fixture appearance", { exact: true }).selectOption(theme);
        await page.getByRole("button", { name: "Add connected app", exact: true }).click();
        const adder = page.locator("#connected-app-adder");
        await adder.getByLabel("Find an app", { exact: true }).fill("creative cloud");
        await expect(adder.getByRole("button", { name: /Adobe Creative Cloud/ })).toHaveCount(0);
        await expect(page.locator("#creative-cloud-connections")).toHaveCount(0);
        await expect(page.locator(".permission-row").filter({ has: page.getByText("adobe.creative-cloud", { exact: true }) })).toHaveCount(0);
        await expect(page.locator(".permission-row").filter({ has: page.getByText("adobe.document", { exact: true }) })).toHaveCount(0);
        const unconfigured = await page.evaluate(() => ({ receipts: window.__planGapUI.receipts, publicMethods: Object.keys(window.omni.adobeDocuments.creativeCloud).sort() }));
        check(unconfigured.publicMethods.join(",") === "availability,cancelLink,disconnect,link", `${cell}: user frontend exposes no Adobe developer/PDF configuration methods`);
        await capture(page, adder, "adobe-unconfigured-picker", cell);
        await page.goto(origin + "/" + sourceEntry + "?adobeReady=1");
        await page.getByLabel("Fixture appearance", { exact: true }).selectOption(theme);
        await expect(page.getByText("adobe.creative-cloud", { exact: true })).toBeVisible();
        await expect(page.getByText("adobe.document", { exact: true })).toBeVisible();
        const permissionsBefore = await page.evaluate(() => window.__planGapUI.permissions());
        await page.getByRole("button", { name: "Add connected app", exact: true }).click();
        await adder.getByLabel("Find an app", { exact: true }).fill("creative cloud");
        await adder.getByRole("button", { name: /Adobe Creative Cloud/ }).click();
        const cc = page.locator("#creative-cloud-connections");
        await expect(cc).toHaveJSProperty("open", true);
        await expect(cc.getByRole("button", { name: "Connect account", exact: true })).toBeEnabled();
        await expect(cc.locator("input,select,textarea,fieldset")).toHaveCount(0);
        await expect(page.getByRole("button", { name: "Connect Adobe PDF Services", exact: true })).toHaveCount(0);
        check(await page.evaluate(() => window.__planGapUI.receipts.filter(row => row.kind === "cc-link").length) === 0,
          `${cell}: backend availability and picker selection never auto-link`);
        await cc.getByRole("button", { name: "Connect account", exact: true }).click();
        await expect(cc.getByText("Connected · Synthetic account", { exact: true })).toBeVisible();
        if (width === 1280) await capture(page, cc, "adobe-user-account-linked-fixture", cell);
        await cc.getByRole("button", { name: "Disconnect", exact: true }).click();
        await expect(cc.getByText("Not connected", { exact: true })).toBeVisible();
        if (width === 360) await capture(page, cc, "adobe-user-account-disconnected", cell);
        await page.getByRole("button", { name: "Add connected app", exact: true }).click();
        await expect(adder.getByRole("button", { name: /Adobe Creative Cloud/ })).toBeVisible();
        check(JSON.stringify(await page.evaluate(() => window.__planGapUI.permissions())) === JSON.stringify(permissionsBefore), `${cell}: ready/link/disconnect never raises saved permissions`);
        const service = page.locator(".mcp-server-list > div").filter({ has: page.getByText("Synthetic service", { exact: true }) });
        await service.locator("summary").filter({ hasText: /^Available features/ }).click();
        await page.getByRole("button", { name: "Publish synthetic capability update", exact: true }).click();
        await expect(service.getByText("New synthetic feature", { exact: true })).toBeVisible();
        const geometry = await service.evaluate(element => {
          const heading = element.querySelector(":scope > span").getBoundingClientRect(), actions = element.querySelector(".mcp-server-list__actions").getBoundingClientRect();
          return { height: element.getBoundingClientRect().height, headingToActionsGap: actions.top - heading.bottom,
            horizontalOverflow: element.scrollWidth > element.clientWidth + 1,
            closedSummaryHeights: [...element.querySelectorAll(":scope > details.mcp-authentication:not([open])")].map(node => node.getBoundingClientRect().height) };
        });
        check(geometry.height < 600 && geometry.headingToActionsGap < 24 && !geometry.horizontalOverflow && geometry.closedSummaryHeights.every(height => height < 50),
          `${cell}: existing connected card is compact including closed credential summaries`);
        await capture(page, service, "compact-connected-card", cell);
        const evidence = await page.evaluate(() => ({ boundaries: window.__planGapUI.boundaries, receipts: window.__planGapUI.receipts }));
        result.cases.push({ cell, state: "passed", geometry, unconfigured, ...evidence }); save(); continue;
      }
      if (connectionDelta) {
        const service = page.locator(".mcp-server-list > div").filter({ has: page.getByText("Synthetic service", { exact: true }) });
        await service.locator("summary").filter({ hasText: /^Available features/ }).click();
        await page.getByRole("button", { name: "Publish synthetic capability update", exact: true }).click();
        await expect(service.getByText("New synthetic feature", { exact: true })).toBeVisible();
        const geometry = await service.evaluate(element => {
          const heading = element.querySelector(":scope > span"), actions = element.querySelector(".mcp-server-list__actions"), features = element.querySelector(".connected-app-capabilities");
          const box = element.getBoundingClientRect(), head = heading.getBoundingClientRect(), action = actions.getBoundingClientRect(), feature = features.getBoundingClientRect();
          return { height: box.height, headingToActionsGap: action.top - head.bottom, actionsToFeaturesGap: feature.top - action.bottom,
            horizontalOverflow: element.scrollWidth > element.clientWidth + 1 };
        });
        check(geometry.height < 800 && geometry.headingToActionsGap >= 0 && geometry.headingToActionsGap < 24 && geometry.actionsToFeaturesGap < 40 && !geometry.horizontalOverflow,
          `${cell}: connected-server content is compact and fits without horizontal overflow`);
        await capture(page, service, "compact-observed-features", cell);
        if (theme === "dark") {
          await page.evaluate(() => { window.__planGapUI.holdRegistryForOwner("synthetic-switched-owner"); window.__planGapUI.switchOwner("synthetic-switched-owner"); });
          await expect(page.locator(".mcp-server-list > div")).toHaveCount(0);
          await expect(page.getByText("Reading app connection status…", { exact: true })).toBeVisible();
          await expect(page.getByRole("checkbox", { name: "MCP-based apps enabled on this device", exact: true })).toBeDisabled();
          const card = page.locator(".integration-card").filter({ has: page.getByText("Connected apps", { exact: true }) });
          await capture(page, card, "owner-switch-awaiting-current-status", cell);
          await page.evaluate(() => window.__planGapUI.releaseRegistry());
          await expect(page.getByText("Replacement synthetic service", { exact: true })).toBeVisible();
          await expect(page.getByRole("checkbox", { name: "MCP-based apps enabled on this device", exact: true })).toBeEnabled();
          await capture(page, card, "owner-switch-current-status", cell);
          check(await page.getByText("Synthetic service", { exact: true }).count() === 0, `${cell}: no prior owner's connection survives the owner switch`);
        }
        result.cases.push({ cell, state: "passed", geometry }); save(); continue;
      }
      const permissionBefore = await page.evaluate(() => window.__planGapUI.permissions());
      await page.getByRole("button", { name: "Add connected app", exact: true }).click();
      const adder = page.locator("#connected-app-adder"); await expect(adder).toHaveJSProperty("open", true);
      await adder.getByLabel("Find an app", { exact: true }).fill("github read-only");
      await adder.getByRole("button", { name: /GitHub · read-only server/ }).click();
      await adder.getByRole("button", { name: "Set up GitHub · read-only server", exact: true }).click();
      const setup = page.locator(".connected-app-setup"); await expect(setup).toHaveJSProperty("open", true);
      await expect(setup.getByLabel("Service address", { exact: true })).toHaveValue("https://api.githubcopilot.com/mcp/x/all/readonly");
      await expect(setup.locator("details").filter({ has: page.locator("summary", { hasText: "Advanced connection details" }) }).first()).not.toHaveAttribute("open");
      await capture(page, setup, "preset-draft", cell);
      check(await page.evaluate(() => window.__planGapUI.receipts.filter(row => row.kind === "mcp-add").length) === 0, `${cell}: preset selection has no connection effect`);
      await setup.getByRole("button", { name: "Add connection", exact: true }).click();
      await expect(setup).not.toHaveAttribute("open");
      await adder.getByRole("button", { name: "Custom connection", exact: true }).click();
      await setup.getByLabel("Connection name", { exact: true }).fill("Synthetic local bridge");
      await setup.locator("summary").filter({ hasText: /^Advanced connection details$/ }).click();
      await setup.getByRole("combobox", { name: /^Connection/ }).selectOption("stdio");
      await setup.getByLabel("Installed bridge executable", { exact: true }).fill("/synthetic/installed/mcp-bridge");
      await setup.getByLabel("Arguments · one per line", { exact: true }).fill("--fixture\n--readonly");
      await setup.locator("summary").filter({ hasText: /^Credential environment/ }).click();
      await setup.getByLabel("Variables · JSON name/value object", { exact: true }).fill('{"FIXTURE_KEY":"synthetic-not-a-real-secret"}');
      await setup.locator("summary").filter({ hasText: /^Exclude specific instances$/ }).click();
      await setup.getByRole("checkbox", { name: "Exclude Other synthetic instance", exact: true }).check();
      await capture(page, setup, "custom-local-exclusion", cell);
      await setup.getByRole("button", { name: "Add connection", exact: true }).click(); await expect(setup).not.toHaveAttribute("open");
      const added = await page.evaluate(() => window.__planGapUI.receipts.filter(row => row.kind === "mcp-add"));
      check(added.length === 2 && added[1].transport === "stdio" && added[1].argumentCount === 2 && added[1].disabledBrainIds.includes("synthetic-other-owner"), `${cell}: actual custom-add handler submits local args and exclusions`);
      const service = page.locator(".mcp-server-list > div").filter({ has: page.getByText("Synthetic service", { exact: true }) });
      await service.locator("summary").filter({ hasText: /^Available features/ }).click();
      await page.getByRole("button", { name: "Publish synthetic capability update", exact: true }).click();
      await expect(service.getByText("New synthetic feature", { exact: true })).toBeVisible();
      await capture(page, service, "observed-features", cell);
      await page.getByRole("checkbox", { name: "MCP-based apps enabled on this device", exact: true }).uncheck();
      await expect(service.locator(".connected-app-state")).toHaveText("Off");
      await capture(page, service, "master-off", cell);
      await page.getByRole("checkbox", { name: "MCP-based apps enabled on this device", exact: true }).check();
      await page.getByRole("button", { name: "Add connected app", exact: true }).click();
      await adder.getByLabel("Find an app", { exact: true }).fill("creative cloud");
      await adder.getByRole("button", { name: /Adobe Creative Cloud/ }).click();
      const cc = page.locator("#creative-cloud-connections"); await expect(cc).toHaveJSProperty("open", true);
      await expect(cc.locator("input,select,textarea,fieldset")).toHaveCount(0);
      await capture(page, cc, "creative-cloud-user-sign-in", cell);
      check(await page.evaluate(() => window.__planGapUI.receipts.filter(row => row.kind === "cc-link").length) === 0, `${cell}: backend readiness and selection never auto-link`);
      await cc.getByRole("button", { name: "Connect account", exact: true }).click();
      await expect(cc.getByText("Connected · Synthetic account", { exact: true })).toBeVisible();
      await capture(page, cc, "creative-cloud-linked-fixture", cell);
      check(JSON.stringify(await page.evaluate(() => window.__planGapUI.permissions())) === JSON.stringify(permissionBefore), `${cell}: account callback leaves tool permissions unchanged`);
      await cc.getByRole("button", { name: "Disconnect", exact: true }).click(); await expect(cc.getByText("Not connected", { exact: true })).toBeVisible();
      await expect(page.getByRole("button", { name: "Connect Adobe PDF Services", exact: true })).toHaveCount(0);
      await capture(page, cc, "creative-cloud-disconnected", cell);
      await page.getByRole("navigation", { name: "Fixture sections" }).getByRole("button", { name: "learning", exact: true }).click();
      const learning = page.locator(".fixture-learning"); await expect(learning.getByText("72.35%", { exact: true })).toBeVisible();
      await learning.getByRole("button", { name: "Next synthetic progress sample", exact: true }).click(); await expect(learning.getByText("72.46%", { exact: true })).toBeVisible();
      await learning.locator(".training-event-log > summary").click(); await expect(learning.getByText("Synthetic saved event 85", { exact: true })).toBeVisible();
      await learning.getByRole("button", { name: "Older events", exact: true }).click(); await expect(learning.getByText("Synthetic saved event 1", { exact: true })).toBeVisible();
      await learning.getByRole("button", { name: "Newer events", exact: true }).click(); await expect(learning.getByText("Synthetic saved event 85", { exact: true })).toBeVisible();
      await capture(page, learning, "fractional-progress-log", cell);
      await page.getByRole("navigation", { name: "Fixture sections" }).getByRole("button", { name: "map", exact: true }).click();
      const map = page.locator(".fixture-map"), graph = map.locator("svg");
      const ids = await map.locator("[data-node-id]").evaluateAll(nodes => nodes.map(node => node.getAttribute("data-node-id")).sort());
      await map.getByRole("button", { name: "Zoom brain map in", exact: true }).click(); await expect(map.locator("[data-zoom]")).toHaveAttribute("data-zoom", "1.25");
      await map.getByRole("button", { name: "Reset brain map view", exact: true }).click(); await graph.focus(); await graph.press("ArrowRight");
      await capture(page, map, "map-2d-pan", cell);
      await map.getByRole("button", { name: "3D", exact: true }).click(); await graph.focus(); await graph.press("ArrowRight"); await graph.press("Shift+ArrowRight"); await graph.press("+");
      await expect(map.locator(".brain-map-graph")).toHaveAttribute("data-dimension", "3d");
      check(JSON.stringify(await map.locator("[data-node-id]").evaluateAll(nodes => nodes.map(node => node.getAttribute("data-node-id")).sort())) === JSON.stringify(ids), `${cell}: map camera keeps exact fixture identities`);
      await expect(map.locator('[data-firing="observed"]')).toHaveCount(0); await capture(page, map, "map-3d-camera", cell);
      await page.getByRole("navigation", { name: "Fixture sections" }).getByRole("button", { name: "maker", exact: true }).click();
      const maker = page.locator(".fixture-maker"); await maker.getByRole("button", { name: "+ Interactive feature", exact: true }).click();
      await capture(page, maker.locator(".plugin-module-authoring__module"), "maker-feature-starter", cell);
      await maker.locator("summary").filter({ hasText: /^Interactive feature editor$/ }).click();
      await maker.getByLabel("Interactive feature html", { exact: true }).fill('<section><h2>Synthetic editable feature</h2><button id="demo">Ready</button></section>');
      await maker.getByLabel("Interactive feature css", { exact: true }).fill("section { padding: 12px; } button { border-radius: 8px; }");
      await maker.getByLabel("Interactive feature script", { exact: true }).fill("globalThis.__fixtureDraftExecuted = true; // Must remain inert draft text");
      await capture(page, maker.getByLabel("Interactive feature html", { exact: true }).locator(".."), "maker-html-edit", cell);
      await capture(page, maker.getByLabel("Interactive feature script", { exact: true }).locator(".."), "maker-script-edit", cell);
      check(await page.evaluate(() => window.__fixtureDraftExecuted === undefined && window.__planGapUI.draft().includes("Synthetic editable feature")), `${cell}: actual HTML/CSS/script edits remain inert`);
      const evidence = await page.evaluate(() => ({ boundaries: window.__planGapUI.boundaries, receipts: window.__planGapUI.receipts }));
      check(Object.values(evidence.boundaries).every(value => value === true || value === false || value === 0), `${cell}: no live engine/account/host effects`);
      const overflow = await page.evaluate(() => document.documentElement.scrollWidth > innerWidth + 1 || document.querySelector(".plan-gap-fixture").scrollWidth > innerWidth + 1);
      check(!overflow, `${cell}: no horizontal page overflow in final changed-component state`);
      result.cases.push({ cell, state: "passed", ...evidence }); save();
    } catch (error) {
      const paused = error?.name === "AuditResourcePauseError";
      result.cases.push({ cell, state: paused ? "paused-resources" : "failed", error: error instanceof Error ? error.message : String(error) });
      if (!paused) {
        try { await capture(page, page.locator(".plan-gap-fixture"), "failed-state", cell); }
        catch (captureError) { result.failureCaptureError = captureError instanceof Error ? captureError.message : String(captureError); }
      }
      throw error;
    } finally { await context.close(); }
  }
  check(!result.unexpectedRequests.length, "no external requests"); check(!result.consoleErrors.length && !result.pageErrors.length, "no browser console/page errors");
  check(hash(JSON.stringify(sourceState())) === result.sourceFingerprint, "source unchanged through captured run");
  result.state = "passed";
} catch (error) { result.state = error?.name === "AuditResourcePauseError" ? "paused-resources" : "failed";
  result.error = error instanceof Error ? error.stack : String(error); process.exitCode = 1; }
finally { if (browser) await browser.close(); if (server) await new Promise(resolveClose => server.close(resolveClose)); result.finishedAt = new Date().toISOString(); save(); console.log(JSON.stringify({ state: result.state, result: join(stage, "result.json"), images: result.images.length, cases: result.cases.length, error: result.error })); }

