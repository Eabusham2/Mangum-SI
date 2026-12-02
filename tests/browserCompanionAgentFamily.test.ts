import { readFile } from "node:fs/promises";
import { chromium, expect as browserExpect, type Page } from "@playwright/test";
import { expect, it } from "vitest";

const chrome = process.env.OMNI_BROWSER_TEST_CHROME;
const fixture = `<!doctype html><button id="review-companion-access">Review access</button>
<fieldset id="companion-access" hidden></fieldset><p role="status"></p>
<script type="module">
import { createCompanionAccess } from "/access.js";
const status = message => document.querySelector('[role="status"]').textContent = message;
const call = (path, method, body) => fetch(path, { method, body: JSON.stringify(body) }).then(response => response.json());
const controls = createCompanionAccess({ get: path => call(path, "GET"), post: (path, body) => call(path, "POST", body),
  context: () => ({ brainId: "main-brain", revision: 1 }), status, operation: async work => {
    controls.refresh(true);
    try { await work(); } catch (error) { status(error.message); }
    finally { controls.refresh(false); }
  } });
</script>`;
const initialPolicy = { policyRevision: "a".repeat(64), configSha256: "b".repeat(64), enabled: true, maximum: 4, branchOverrideEnabled: true };
type Policy = typeof initialPolicy & { canConfigure?: boolean };

async function openAccess(page: Page, agentFamily?: Policy) {
  const script = await readFile(new URL("../src/main/browserCompanion/access.js", import.meta.url), "utf8");
  const owner = { schemaVersion: 1, brainId: "main-brain" };
  const calls: Array<{ method: string; command: unknown }> = [];
  let policy = agentFamily;
  let declineDisable = true;
  await page.route("https://companion.test/**", async route => {
    const { pathname } = new URL(route.request().url());
    if (pathname === "/") return route.fulfill({ body: fixture, contentType: "text/html" });
    if (pathname === "/access.js") return route.fulfill({ body: script, contentType: "text/javascript" });
    if (pathname !== "/v1/brains/main-brain/access") return route.abort();
    const method = route.request().method(), command = route.request().postDataJSON();
    calls.push({ method, command });
    if (method === "GET") return route.fulfill({ json: { ...owner, policyRevision: 1, permissions: [], plugins: [], agentFamily: policy } });
    if (!policy) throw new Error("Unexpected POST without reviewed family policy");
    if (command.action === "disable" && declineDisable) {
      declineDisable = false;
      return route.fulfill({ json: { ...owner, state: "declined" } });
    }
    policy = command.action === "disable" ? { ...policy, enabled: false } : { ...policy, maximum: command.maximum,
      ...(command.action === "configure" ? { enabled: command.enabled, branchOverrideEnabled: command.branchOverrideEnabled } : {}),
      policyRevision: "c".repeat(64), configSha256: "d".repeat(64) };
    await route.fulfill({ json: { ...owner, state: "applied" } });
  });
  await page.goto("https://companion.test/");
  await page.getByRole("button", { name: "Review access" }).click();
  return calls;
}

it.skipIf(!chrome)("reviews only restrictive family changes and reloads the exact Studio policy after each decision", async () => {
  const browser = await chromium.launch({ executablePath: chrome });
  try {
    const page = await browser.newPage();
    const calls = await openAccess(page, initialPolicy);
    await browserExpect(page.getByText("Maximum simultaneous subagents: 4")).toBeVisible({ timeout: 2_000 });
    await browserExpect(page.getByText("Best Work branch override: On")).toBeVisible();
    await browserExpect(page.getByRole("button", { name: "Edit agent family policy" })).toHaveCount(0);
    const input = page.getByLabel("New maximum simultaneous subagents"), lower = page.getByRole("button", { name: "Review lower agent limit" });
    for (const invalid of ["", "0", "2.5", "4", "5"]) {
      await input.fill(invalid);
      await browserExpect(lower).toBeDisabled();
    }
    await input.fill("2");
    let preview = "";
    page.once("dialog", async dialog => { preview = dialog.message(); await dialog.dismiss(); });
    await lower.click();
    expect(preview).toMatch(/4 to 2[\s\S]*suspend excess child agents[\s\S]*Studio must approve/);
    expect(calls.map(call => call.method)).toEqual(["GET"]);
    page.once("dialog", dialog => void dialog.accept());
    await lower.click();
    await browserExpect(page.getByText("Maximum simultaneous subagents: 2")).toBeVisible();
    expect(calls[1]).toEqual({ method: "POST", command: { kind: "agent-family-policy", action: "lower-limit", confirmed: true,
      policyRevision: "a".repeat(64), configSha256: "b".repeat(64), maximum: 2 } });

    const disable = page.getByRole("button", { name: "Review disabling agent forking" });
    for (const state of ["declined", "applied"]) {
      page.once("dialog", async dialog => { preview = dialog.message(); await dialog.accept(); });
      await disable.click();
      await browserExpect(page.getByRole("status")).toContainText(state);
      expect(preview).toMatch(/prevents new subagents[\s\S]*child agents may be suspended[\s\S]*Studio must approve/);
    }
    await browserExpect(page.getByText("Agent forking: Off")).toBeVisible();
    await browserExpect(lower).toHaveCount(0);
    await browserExpect(disable).toHaveCount(0);
    expect(calls.map(call => call.method)).toEqual(["GET", "POST", "GET", "POST", "GET", "POST", "GET"]);
    expect(calls[3]?.command).toEqual({ kind: "agent-family-policy", action: "disable", confirmed: true,
      policyRevision: "c".repeat(64), configSha256: "d".repeat(64) });
  } finally { await browser.close(); }
}, 15_000);

it.skipIf(!chrome)("previews the complete family policy before sending an exact Studio review request", async () => {
  const browser = await chromium.launch({ executablePath: chrome });
  try {
    const page = await browser.newPage();
    const calls = await openAccess(page, { ...initialPolicy, enabled: false, branchOverrideEnabled: false, canConfigure: true });
    const edit = page.getByRole("button", { name: "Edit agent family policy" });
    await browserExpect(edit).toBeVisible({ timeout: 2_000 });
    await edit.click();
    const enabled = page.getByLabel("Enable agent forking"), maximum = page.getByLabel("Maximum simultaneous subagents"),
      override = page.getByLabel("Allow Best Work branch override"), save = page.getByRole("button", { name: "Request save in Studio" });
    await browserExpect(enabled).not.toBeChecked();
    await browserExpect(maximum).toHaveValue("4");
    await browserExpect(override).not.toBeChecked();
    await browserExpect(save).toBeDisabled();
    await enabled.check();
    await override.check();
    for (const invalid of ["", "0", "2.5", "1e2", "9007199254740990.5", "9007199254740992"]) {
      await maximum.fill(invalid);
      await browserExpect(save).toBeDisabled();
    }
    await maximum.fill("9007199254740991");
    await browserExpect(save).toBeEnabled();
    await maximum.fill("7");
    let preview = "";
    page.once("dialog", async dialog => { preview = dialog.message(); await dialog.dismiss(); });
    await save.click();
    expect(preview).toContain("Agent forking: Off → On");
    expect(preview).toContain("Maximum simultaneous subagents: 4 → 7");
    expect(preview).toContain("Best Work branch override: Off → On");
    expect(preview).toContain("This does not submit a new task or bypass resource checks.");
    expect(preview).toContain("Studio must approve this exact change.");
    expect(calls.map(call => call.method)).toEqual(["GET"]);

    page.once("dialog", dialog => void dialog.accept());
    await save.click();
    await browserExpect(page.getByText("Maximum simultaneous subagents: 7")).toBeVisible();
    expect(calls[1]).toEqual({ method: "POST", command: { kind: "agent-family-policy", action: "configure", confirmed: true,
      policyRevision: "a".repeat(64), configSha256: "b".repeat(64), enabled: true, maximum: 7, branchOverrideEnabled: true } });

    await edit.click();
    await enabled.uncheck();
    await maximum.fill("2");
    await override.uncheck();
    page.once("dialog", async dialog => { preview = dialog.message(); await dialog.accept(); });
    await save.click();
    await browserExpect(page.getByText("Maximum simultaneous subagents: 2")).toBeVisible();
    await browserExpect(page.getByText("Agent forking: Off")).toBeVisible();
    await browserExpect(page.getByText("Best Work branch override: Off")).toBeVisible();
    expect(preview).toContain("Studio may suspend child agents.");
    expect(calls[3]).toEqual({ method: "POST", command: { kind: "agent-family-policy", action: "configure", confirmed: true,
      policyRevision: "c".repeat(64), configSha256: "d".repeat(64), enabled: false, maximum: 2, branchOverrideEnabled: false } });
    expect(calls.map(call => call.method)).toEqual(["GET", "POST", "GET", "POST", "GET"]);
  } finally { await browser.close(); }
}, 15_000);

it.skipIf(!chrome)("keeps access controls usable without a family policy in the selected brain's snapshot", async () => {
  const browser = await chromium.launch({ executablePath: chrome });
  try {
    const page = await browser.newPage();
    await openAccess(page);
    await browserExpect(page.getByText("No installed plugins on this Studio host.")).toBeVisible();
    await browserExpect(page.getByRole("heading", { name: "Agent family limits" })).toHaveCount(0);
  } finally { await browser.close(); }
});
