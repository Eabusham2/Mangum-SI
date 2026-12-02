import { EventEmitter } from "node:events";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium, expect as browserExpect } from "@playwright/test";
import { expect, it } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { McpClientService } from "../src/main/mcpClient";
import { McpRegistryStore } from "../src/main/mcpRegistry";
import { MobileGateway } from "../src/main/mobileGateway";
import { PluginCatalog } from "../src/main/pluginCatalog";
import { PluginService } from "../src/main/pluginService";
import { SecureSecretStore } from "../src/main/secureSecretStore";
import { DEFAULT_CONFIG } from "../src/shared/types";

it("never replaces encrypted Studio credentials when their review expires before the atomic write", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-companion-secret-gate-"));
  const lifetime = new AbortController();
  const vault = new SecureSecretStore(join(root, "secrets.json"), { available: () => true,
    encrypt: value => { if (value === "replacement") lifetime.abort(new Error("Exact pairing ended")); return Buffer.from(value); },
    decrypt: value => value.toString() });
  try {
    await vault.set("mcp:oauth:google:workspace", "original");
    await expect(vault.set("mcp:oauth:google:workspace", "replacement", () => lifetime.signal.throwIfAborted()))
      .rejects.toThrow("Exact pairing ended");
    expect(await vault.get("mcp:oauth:google:workspace")).toBe("original");
  } finally { await rm(root, { recursive: true, force: true }); }
});

it("opens only the reviewed Google Workspace sign-in on Studio, and retires it with the exact pairing", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-companion-google-sign-in-"));
  const repository = new BrainRepository(join(root, "brains"));
  const brain = new BrainService(repository, {} as EngineSupervisor);
  const unavailable = async () => { throw new Error("The fixture cannot run a brain or contact the provider."); };
  const gateway = new MobileGateway(repository, brain, Object.assign(new EventEmitter(), { cancel: () => 0, sendMobileTurn: unavailable }));
  const plugins = new PluginService(new PluginCatalog(join(root, "plugins")), brain);
  const registry = join(root, "mcp.json");
  const secrets = new SecureSecretStore(join(root, "secrets.json"), { available: () => false, encrypt: Buffer.from, decrypt: value => value.toString() });
  const opened: URL[] = [], reviews: string[] = [];
  const mcp = new McpClientService(registry, secrets, brain, unavailable, {
    googleWorkspace: { clientId: "fixture.apps.googleusercontent.com", clientSecret: "private-test-secret" },
    validateNetwork: async () => undefined, openBrowser: async url => { opened.push(new URL(url)); }
  });
  try {
    await repository.initialize();
    await plugins.initialize();
    const selected = await repository.create({ ...DEFAULT_CONFIG, name: "Reviewed Brain" });
    const other = await repository.create({ ...DEFAULT_CONFIG, name: "Other Brain" });
    const gmail = "google-workspace-gmail";
    await new McpRegistryStore(registry).save({ format: "omni-mcp-registry", version: 2, enabled: true,
      servers: [{ id: gmail, label: "Gmail", transport: "http", url: "https://gmailmcp.googleapis.com/mcp/v1", tools: [],
        enabled: true, defaultEnabled: true, credentialId: "mcp:registry:google-workspace-gmail", namespaceByBrain: {}, googleWorkspace: true }],
      instances: [selected, other].map(({ id }) => ({ brainId: id, enabled: true, overrides: {}, learnedSchemas: {} })) });
    await mcp.initialize();
    let decision: "decline" | "stale" | "approve" = "decline";
    gateway.attachCompanionAccess({ brain, plugins, googleWorkspace: mcp, approve: async review => {
      reviews.push(review.detail);
      if (decision === "stale") await mcp.configure({ brainId: selected.id, enabled: false });
      return decision !== "decline";
    } });
    const pairing = await gateway.startPairing({ allowLan: false });
    const base = `http://127.0.0.1:${pairing.port}`;
    async function pair(code: string) {
      const result = await fetch(base + "/v1/pair", { method: "POST", headers: { "content-type": "application/json" },
        body: JSON.stringify({ code, deviceName: "Fixture phone" }) });
      expect(result.status).toBe(201);
      return await result.json() as { token: string; device: { id: string } };
    }
    const first = await pair(pairing.code!), second = await pair((await gateway.startPairing({ allowLan: false })).code!);
    const firstToken = first.token, secondToken = second.token;
    const access = (token: string, body?: unknown, brainId = selected.id) => fetch(`${base}/v1/brains/${brainId}/access`, {
      method: body === undefined ? "GET" : "POST", headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body) });
    const inspect = async () => (await (await access(secondToken)).json()).googleWorkspaceSignIn;
    const initial = await inspect();
    expect(initial).toEqual({ revision: expect.stringMatching(/^[a-f0-9]{64}$/) });
    const command = { kind: "google-workspace-sign-in", revision: initial.revision, confirmed: true };
    expect((await access(firstToken, { ...command, url: "https://not-allowed.test", clientSecret: "added" })).status).toBe(400);
    expect((await access(firstToken, { ...command, confirmed: false })).status).toBe(400);
    expect((await access(firstToken, command, other.id)).status).toBe(409);
    expect(reviews).toEqual([]);
    expect(await (await access(firstToken, command)).json()).toEqual({ schemaVersion: 1, brainId: selected.id, state: "declined" });
    decision = "stale";
    expect((await access(secondToken, command)).status).toBe(409);
    expect(await inspect()).toBeUndefined();
    expect(opened).toEqual([]);
    await mcp.configure({ brainId: selected.id, enabled: true });
    const current = await inspect();
    expect(current.revision).not.toBe(initial.revision);
    const registryBefore = await readFile(registry, "utf8");
    decision = "approve";
    const reply = await access(secondToken, { ...command, revision: current.revision });
    expect(await reply.json()).toEqual({ schemaVersion: 1, brainId: selected.id, state: "applied" });
    expect(reviews.at(-1)).toContain("Scope: entire Studio installation");
    expect(reviews.at(-1)).toContain("Reviewed Brain");
    expect(reviews.at(-1)).not.toMatch(/private-test-secret|accounts\.google|fixture\.apps/);
    expect(opened).toHaveLength(1);
    expect(opened[0]?.origin).toBe("https://accounts.google.com");
    expect(await inspect()).toBeUndefined();
    expect(await readFile(registry, "utf8")).toBe(registryBefore);
    expect((await mcp.authStatus(selected.id, gmail)).state).toBe("authorizing");
    await gateway.revoke(first.device.id);
    expect((await mcp.authStatus(selected.id, gmail)).state).toBe("authorizing");
    await gateway.revoke(second.device.id);
    expect((await mcp.authStatus(selected.id, gmail)).state).toBe("required");
    expect(await secrets.get("mcp:oauth:google:workspace")).toBeUndefined();
  } finally {
    await gateway.stop();
    mcp.dispose();
    await rm(root, { recursive: true, force: true });
  }
});

const chrome = process.env.OMNI_BROWSER_TEST_CHROME;
it.skipIf(!chrome)("asks for an exact browser handoff and does not claim Google sign-in succeeded", async () => {
  const browser = await chromium.launch({ executablePath: chrome });
  try {
    const page = await browser.newPage();
    const source = await readFile(new URL("../src/main/browserCompanion/access.js", import.meta.url), "utf8");
    const html = `<button id="review-companion-access">Review access</button><fieldset id="companion-access" hidden></fieldset><p role="status"></p>
      <script type="module">import { createCompanionAccess } from "/access.js";
      const path = (url, body) => fetch(url, body ? { method: "POST", body: JSON.stringify(body) } : {}).then(value => value.json());
      createCompanionAccess({ get: path, post: path, context: () => ({ brainId: "owner", revision: 1 }),
        operation: work => work(), status: message => document.querySelector('[role="status"]').textContent = message });</script>`;
    const owner = { schemaVersion: 1, brainId: "owner" }, revision = "a".repeat(64), posts: unknown[] = [];
    await page.route("https://companion.test/**", async route => {
      const url = new URL(route.request().url());
      if (url.pathname === "/") return route.fulfill({ body: html, contentType: "text/html" });
      if (url.pathname === "/access.js") return route.fulfill({ body: source, contentType: "text/javascript" });
      if (url.pathname !== "/v1/brains/owner/access") return route.abort();
      if (route.request().method() === "GET") return route.fulfill({ json: { ...owner, permissions: [], plugins: [], policyRevision: 1,
        ...(posts.length === 0 ? { googleWorkspaceSignIn: { revision } } : {}) } });
      posts.push(route.request().postDataJSON());
      return route.fulfill({ json: { ...owner, state: "applied" } });
    });
    await page.goto("https://companion.test/");
    await page.getByRole("button", { name: "Review access" }).click();
    const request = page.getByRole("button", { name: "Request Google Workspace sign-in in Studio" });
    await browserExpect(request).toBeVisible({ timeout: 2_000 });
    page.once("dialog", dialog => void dialog.dismiss());
    await request.click();
    expect(posts).toEqual([]);
    page.once("dialog", dialog => void dialog.accept());
    await request.click();
    await browserExpect(page.getByRole("status")).toContainText("Finish signing in in Studio’s browser");
    expect(posts).toEqual([{ kind: "google-workspace-sign-in", revision, confirmed: true }]);
    await browserExpect(request).toHaveCount(0);
  } finally { await browser.close(); }
}, 10_000);
