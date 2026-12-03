import { EventEmitter } from "node:events";
import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { chromium } from "@playwright/test";
import { expect, it, vi } from "vitest";
import { AppSettingsStore } from "../src/main/appSettingsStore";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import { CompanionAccess } from "../src/main/companionAccess";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { MobileGateway } from "../src/main/mobileGateway";
import { PluginCatalog } from "../src/main/pluginCatalog";
import { PluginService } from "../src/main/pluginService";
import { ExternalAdviceService } from "../src/main/externalAdviceService";
import { SecureSecretStore } from "../src/main/secureSecretStore";
import type { OmniPluginPackage } from "../src/shared/plugins";
import { DEFAULT_CONFIG } from "../src/shared/types";
import type { CompanionReviewPage } from "../src/main/companionExactReview";

async function accessReview(response: Response): Promise<CompanionReviewPage> {
  expect(response.status).toBe(200);
  const result = await response.json();
  expect(result.state).toBe("review-required");
  return result.review;
}

async function answerAccessReview(send: (body: Record<string, unknown>) => Promise<Response>, first: CompanionReviewPage,
  confirmed = true, beforeConfirm: (page: CompanionReviewPage) => Promise<void> = async () => {}) {
  let page = first;
  for (;;) {
    await beforeConfirm(page);
    const response = await send({ kind: "confirm-review", reviewId: page.id, pageSha256: page.pageSha256, confirmed });
    if (response.status !== 200) return response;
    const result = await response.clone().json();
    if (result.state !== "review-required") return response;
    expect(result.review.page).toBe(page.page + 1);
    page = result.review;
  }
}

async function reviewAccessChange(send: (body: Record<string, unknown>) => Promise<Response>, body: Record<string, unknown>,
  confirmed = true, beforeConfirm?: (page: CompanionReviewPage) => Promise<void>) {
  return answerAccessReview(send, await accessReview(await send(body)), confirmed, beforeConfirm);
}

it("reviews editable local server and CLI settings without provider requests or unreviewed changes", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-companion-local-model-"));
  const noNetwork = async (): Promise<never> => { throw new Error("Settings must not call a provider or launch a CLI."); };
  const advice = new ExternalAdviceService({ stream: noNetwork }, new SecureSecretStore(join(root, "keys.json"), {
    available: () => true, encrypt: value => Buffer.from(value), decrypt: value => value.toString("utf8")
  }), { deviceDirectory: root, brainRoot: () => root, authority: noNetwork, selectContext: noNetwork,
    admitDeviceWrite: async () => undefined });
  const reviews: string[] = [];
  let approve = false;
  const desktopApproval = vi.fn(async () => { throw new Error("Paired changes must use exact pages, not a desktop dialog."); });
  const access = new CompanionAccess({
    brain: { toolPermissionPresentation: async () => ({ revision: 1, records: [] }), setToolPermission: noNetwork },
    plugins: { list: async () => [], package: noNetwork, instance: noNetwork, activate: noNetwork,
      setEnabled: noNetwork, setInstanceAccess: noNetwork, installReviewedDraft: noNetwork },
    modelConnections: advice, approve: desktopApproval
  });
  const brain = { id: "inert-owner", name: "Inert owner" };
  const lifetime = new AbortController(), pairing = { signal: lifetime.signal, assertCurrent: () => undefined };
  const change = async (payload: Record<string, unknown>, id = "paired") => {
    const invoke = (body: Record<string, unknown>) => access.change(brain, { id, name: "Fixture phone" }, body,
      pairing.assertCurrent, new AbortController().signal, true, pairing);
    let result = await invoke(payload);
    while (result.state === "review-required") {
      reviews.push(result.review.detail);
      result = await invoke({ kind: "confirm-review", reviewId: result.review.id,
        pageSha256: result.review.pageSha256, confirmed: approve });
    }
    return result;
  };
  try {
    const initial = await advice.globalSettings();
    const local = { ...initial.assistant, provider: "lm-studio" as const, endpoint: "http://127.0.0.1:17654/v1",
      model: "owner/original", localResidentBytes: 512 * 1024 ** 2, enabled: true };
    const selected = await advice.configureGlobal({ channel: "assistant", expectedRevision: initial.revision, configuration: local });
    const cli = { ...selected.reviewer, provider: "codex-cli" as const, model: "fixture-model",
      cliExecutable: "/private/fixture/bin/codex", localResidentBytes: 1024 ** 3, enabled: false };
    const settings = await advice.configureGlobal({ channel: "reviewer", expectedRevision: selected.revision, configuration: cli });
    const snapshot = await access.inspect(brain.id);
    expect(snapshot.modelConnections?.channels).toEqual(expect.arrayContaining([
      expect.objectContaining({ channel: "assistant", provider: "lm-studio", endpoint: local.endpoint,
        model: "owner/original", localResidentBytes: local.localResidentBytes }),
      expect.objectContaining({ channel: "reviewer", provider: "codex-cli", endpoint: null,
        model: "fixture-model", cliExecutable: cli.cliExecutable, localResidentBytes: cli.localResidentBytes })
    ]));
    const edit = { kind: "model-connection", channel: "assistant", provider: "lm-studio", endpoint: local.endpoint,
      model: "owner/new", enabled: true, maxOutputTokens: 800, revision: settings.revision };
    await expect(change({ ...edit, endpoint: "https://remote.invalid/v1" })).rejects.toMatchObject({ status: 400 });
    await expect(change({ ...edit, model: "invalid\nmodel" })).rejects.toMatchObject({ status: 400 });
    await expect(change({ ...edit, provider: "ollama" })).rejects.toMatchObject({ status: 400 });
    expect(reviews).toHaveLength(0);
    await expect(change(edit)).resolves.toMatchObject({ state: "declined" });
    expect((await advice.globalSettings()).assistant.model).toBe("owner/original");
    approve = true;
    await expect(change(edit, "paired-2")).resolves.toMatchObject({ state: "applied" });
    const saved = await advice.globalSettings();
    expect(saved.assistant).toEqual({ ...local, model: "owner/new", maxOutputTokens: 800 });
    expect(reviews.at(-1)).toContain(local.endpoint);
    await expect(change({ ...edit, endpoint: null, revision: saved.revision, channel: "reviewer", provider: "codex-cli",
      model: "next-model", enabled: false }, "paired-2")).resolves.toMatchObject({ state: "applied" });
    const updated = await advice.globalSettings();
    expect(updated.reviewer).toEqual({ ...cli, model: "next-model", maxOutputTokens: 800 });
    await expect(change({ ...edit, endpoint: "http://127.0.0.1:11434/v1", provider: "ollama", model: "fixture", enabled: false,
      revision: updated.revision }, "paired-2"))
      .resolves.toMatchObject({ state: "applied" });
    const staged = await advice.globalSettings();
    expect(staged.assistant).toMatchObject({ provider: "ollama", enabled: false, endpoint: "http://127.0.0.1:11434/v1" });
    expect(staged.assistant.localResidentBytes).toBeUndefined();
    await expect(change({ ...edit, endpoint: "http://127.0.0.1:11434/v1", provider: "ollama", model: "fixture",
      revision: staged.revision }, "paired-2"))
      .rejects.toMatchObject({ status: 409 });
    expect(desktopApproval).not.toHaveBeenCalled();
  } finally { lifetime.abort(); await rm(root, { recursive: true, force: true }); }
});

it("changes the real Studio acceleration switch only after exact companion approval", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-companion-acceleration-"));
  const repository = new BrainRepository(join(root, "brains"));
  const service = new BrainService(repository, {} as EngineSupervisor);
  const plugins = new PluginService(new PluginCatalog(join(root, "plugins")), service);
  const settings = new AppSettingsStore(join(root, "interface-settings.json"));
  const gateway = new MobileGateway(repository, service, Object.assign(new EventEmitter(), { cancel: () => 0,
    sendMobileTurn: async () => { throw new Error("Acceleration review must not run a brain."); } }));
  try {
    await repository.initialize(); await plugins.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Acceleration fixture" });
    const initial = await settings.get();
    await settings.initializeLegacy({ appearance: initial.appearance, workspace: initial.workspace });
    const pairing = await gateway.startPairing({ allowLan: false });
    const base = "http://127.0.0.1:" + pairing.port;
    const token = (await (await fetch(base + "/v1/pair", { method: "POST", headers: { "content-type": "application/json" },
      body: JSON.stringify({ code: pairing.code, deviceName: "Acceleration fixture" }) })).json()).token;
    const access = (body?: unknown) => fetch(base + "/v1/brains/" + brain.id + "/access", {
      method: body === undefined ? "GET" : "POST", headers: { authorization: "Bearer " + token, "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body) });
    const payload = (revision: number, enabled: boolean) => ({ kind: "acceleration", revision, enabled });
    let reviewed = "", concurrentEdit = false, approve = true;
    const desktopApproval = vi.fn(async () => { throw new Error("Paired acceleration uses exact review pages."); });
    gateway.attachCompanionAccess({ brain: service, plugins, interfaceSettings: settings, approve: desktopApproval });
    const request = (body: Record<string, unknown>) => reviewAccessChange(access, body, approve, async page => {
      reviewed = page.detail;
      expect(await settings.accelerationEnabled()).toBe(body.enabled !== true);
      if (concurrentEdit && page.page === page.pageCount) {
        const current = await settings.get();
        await settings.update({ expectedRevision: current.revision, requestId: "local-settings", patch: {
          workspace: { notificationsEnabled: !current.workspace.notificationsEnabled }
        } });
      }
    });
    expect((await (await access()).json()).acceleration).toEqual({ revision: 1, enabled: true });
    expect((await access({ ...payload(1, false), appearance: {} })).status).toBe(400);
    expect(reviewed).toBe("");
    concurrentEdit = true;
    expect((await request(payload(1, false))).status).toBe(409);
    expect(reviewed).toContain("Scope: entire Studio installation");
    expect(reviewed).toContain("Acceleration: On → Off");
    expect(await settings.accelerationEnabled()).toBe(true);
    concurrentEdit = false;
    expect(await (await request(payload(2, false))).json()).toMatchObject({ state: "applied" });
    expect(await settings.accelerationEnabled()).toBe(false);
    expect((await (await access()).json()).acceleration).toEqual({ revision: 3, enabled: false });
    approve = false;
    expect(await (await request(payload(3, true))).json()).toMatchObject({ state: "declined" });
    expect(await settings.accelerationEnabled()).toBe(false);
    expect(desktopApproval).not.toHaveBeenCalled();

    if (process.env.OMNI_BROWSER_TEST_CHROME) {
      approve = true;
      const fresh = await gateway.startPairing({ allowLan: false });
      const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME });
      try {
        const page = await browser.newPage();
        page.setDefaultTimeout(4000);
        await page.goto(base + "/companion/");
        await page.getByLabel("One-time code").fill(fresh.code);
        await page.getByRole("button", { name: "Pair", exact: true }).click();
        await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
        await page.locator("summary").filter({ hasText: /^Plugins and tool permissions$/ }).click();
        await page.getByRole("button", { name: "Review plugins and tool permissions" }).click();
        await page.getByRole("button", { name: "Turn acceleration on in Studio" }).click();
        await page.getByRole("button", { name: "Turn acceleration off in Studio" }).waitFor();
        expect(await settings.accelerationEnabled()).toBe(true);
        expect(reviewed).toContain("Acceleration: Off → On");
      } finally { await browser.close(); }
    }
  } finally {
    await gateway.stop();
    await rm(root, { recursive: true, force: true });
  }
}, process.env.OMNI_BROWSER_TEST_CHROME ? 15_000 : 5_000);

it("saves and removes a reviewed provider key without exposing secrets or overwriting newer Studio settings", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-companion-credential-"));
  const repository = new BrainRepository(join(root, "brains"));
  const service = new BrainService(repository, {} as EngineSupervisor);
  const plugins = new PluginService(new PluginCatalog(join(root, "plugins")), service);
  const noNetwork = async (): Promise<never> => { throw new Error("Credential enrollment must not call providers."); };
  const secretsPath = join(root, "encrypted.json");
  const secrets = new SecureSecretStore(secretsPath, {
    available: () => true, encrypt: value => Buffer.from(value, "utf8"), decrypt: value => value.toString("utf8")
  });
  const advice = new ExternalAdviceService({ stream: noNetwork }, secrets, { deviceDirectory: root,
    brainRoot: id => repository.brainDirectory(id), authority: noNetwork, selectContext: noNetwork, admitDeviceWrite: async () => undefined });
  const gateway = new MobileGateway(repository, service, Object.assign(new EventEmitter(), { sendMobileTurn: noNetwork, cancel: () => 0 }));
  const first = "throwaway-fixture-companion-key", newer = "throwaway-fixture-local-key";
  try {
    await repository.initialize();
    await plugins.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Credential fixture" });
    const pairing = await gateway.startPairing({ allowLan: false });
    const base = `http://127.0.0.1:${pairing.port}`, route = `/v1/brains/${brain.id}/access`;
    const pair = async () => (await (await fetch(base + "/v1/pair", { method: "POST",
      headers: { "content-type": "application/json" }, body: JSON.stringify({ code: pairing.code, deviceName: "Fixture device" }) })).json()).token;
    const token = await pair();
    const access = (body?: unknown) => fetch(base + route, { method: body === undefined ? "GET" : "POST",
      headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
      body: body === undefined ? undefined : JSON.stringify(body) });
    let reviews = 0, afterReview: (() => Promise<void>) | undefined, approve = true;
    const desktopApproval = vi.fn(async () => { throw new Error("Paired credentials use exact review pages."); });
    gateway.attachCompanionAccess({ brain: service, plugins, modelCredentials: advice, modelConnections: advice,
      approve: desktopApproval });
    const request = (body: Record<string, unknown>) => reviewAccessChange(access, body, approve, async page => {
      expect(page.detail).toMatch(/OpenAI|Ollama/);
      expect(page.detail).not.toContain("throwaway-fixture");
      if (page.page === page.pageCount) { reviews++; await afterReview?.(); }
    });
    expect((await (await access()).json()).modelCredentials).toContainEqual({
      provider: "openai", label: "OpenAI", configured: false, revision: 0, canRemove: false
    });
    for (const invalidCredential of [
      { provider: "openai-compatible-remote" },
      { provider: "openai-compatible-remote", endpoint: "http://example.test/v1" },
      { provider: "openai-compatible-remote", endpoint: "https://user:password@example.test/v1" },
      { provider: "openai-compatible-remote", endpoint: "https://example.test/v1?token=private" },
      { provider: "openai", endpoint: "https://elsewhere.test" }
    ]) {
      expect((await access({ kind: "model-credential", revision: 0, credential: first, ...invalidCredential })).status).toBe(400);
    }
    expect(reviews).toBe(0);
    const prepared = await accessReview(await access({ kind: "model-credential", provider: "openai", revision: 0, credential: first }));
    expect(prepared.detail).not.toContain(first);
    expect((await advice.credentialStatus()).find(row => row.provider === "openai")?.configured).toBe(false);
    const saved = await answerAccessReview(access, prepared);
    expect(saved.status).toBe(200);
    expect(await saved.json()).toMatchObject({ state: "applied" });
    const status = await (await access()).text();
    expect(status).not.toContain(first);
    expect(JSON.parse(status).modelCredentials).toContainEqual({ provider: "openai", label: "OpenAI", configured: true, revision: 1, canRemove: true });
    afterReview = async () => { await advice.saveCredential({ provider: "openai", credential: newer }); };
    expect((await request({ kind: "model-credential", provider: "openai", revision: 1, credential: first })).status).toBe(409);
    const stored = await readFile(secretsPath, "utf8");
    expect(stored).toContain(Buffer.from(newer).toString("base64"));
    expect(stored).not.toContain(Buffer.from(first).toString("base64"));
    expect(reviews).toBe(1);
    afterReview = undefined;
    const settings = (await (await access()).json()).modelConnections;
    expect(settings).toMatchObject({ revision: 1, channels: expect.arrayContaining([
      expect.objectContaining({ channel: "assistant", provider: "openai", enabled: false })
    ]) });
    const model = { kind: "model-connection", channel: "assistant", revision: settings.revision,
      provider: "openai", endpoint: null, model: "fixture-model", enabled: true, maxOutputTokens: 256 };
    expect((await access({ ...model, provider: "openai-compatible-remote", endpoint: "https://example.test/v1" })).status).toBe(400);
    expect((await access({ ...model, endpoint: "https://example.test/v1" })).status).toBe(400);
    const modelSaved = await request(model);
    expect(modelSaved.status).toBe(200);
    expect(await advice.globalSettings()).toMatchObject({ revision: 2, assistant: { enabled: true, model: "fixture-model",
      provider: "openai", maxOutputTokens: 256, context: { includeTask: true, includeActivity: false, maxCharacters: 32_000 } } });
    expect((await access({ ...model, model: "stale-model" })).status).toBe(409);
    afterReview = async () => {
      const local = await advice.globalSettings();
      await advice.configureGlobal({ channel: "assistant", expectedRevision: local.revision,
        configuration: { ...local.assistant, model: "studio-newer-model" } });
    };
    expect((await request({ ...model, revision: 2, model: "outdated-companion-model" })).status).toBe(409);
    expect((await advice.globalSettings()).assistant.model).toBe("studio-newer-model");
    if (process.env.OMNI_BROWSER_TEST_CHROME) {
      afterReview = undefined;
      const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME });
      try {
        const fresh = await gateway.startPairing({ allowLan: false });
        const page = await browser.newPage();
        page.setDefaultTimeout(4000);
        await page.goto(base + "/companion/");
        await page.getByLabel("One-time code").fill(fresh.code);
        await page.getByRole("button", { name: "Pair", exact: true }).click();
        await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
        await page.locator("summary").filter({ hasText: /^Plugins and tool permissions$/ }).click();
        await page.getByRole("button", { name: "Review plugins and tool permissions" }).click();
        await page.getByRole("button", { name: "OpenAI · Replace key", exact: true }).click();
        const keyField = page.getByLabel("API key", { exact: true });
        expect(await keyField.getAttribute("type")).toBe("password");
        expect(await keyField.inputValue()).toBe("");
        await keyField.fill("throwaway-fixture-browser-key");
        await page.getByRole("button", { name: "Request save in Studio", exact: true }).click();
        await page.getByRole("status").filter({ hasText: "Studio saved the provider key." }).waitFor();
        expect((await advice.credentialStatus()).find(row => row.provider === "openai")?.revision).toBe(3);
        await keyField.waitFor({ state: "detached" });
        await page.getByRole("button", { name: "OpenAI · Replace key", exact: true }).click();
        await page.getByRole("button", { name: "Request key removal in Studio", exact: true }).click();
        await page.getByRole("status").filter({ hasText: "Studio removed the provider key." }).waitFor();
        await page.getByRole("button", { name: "OpenAI · Save key", exact: true }).waitFor();
        await page.getByRole("button", { name: "Assistant · OpenAI", exact: true }).click();
        const modelField = page.getByLabel("Model ID", { exact: true });
        expect(await modelField.inputValue()).toBe("studio-newer-model");
        await page.getByLabel("Provider", { exact: true }).selectOption("openai-compatible-remote");
        expect(await page.getByLabel("Enabled", { exact: true }).isDisabled()).toBe(true);
        await page.getByLabel("API base URL", { exact: true }).fill("https://unused.example.test/v1");
        await modelField.fill("browser-fixture-model");
        await page.getByRole("button", { name: "Request save in Studio", exact: true }).click();
        await page.getByRole("status").filter({ hasText: "Studio saved the model connection." }).waitFor();
        expect(await advice.globalSettings()).toMatchObject({ revision: 4, assistant: { enabled: false,
          provider: "openai-compatible-remote", endpoint: "https://unused.example.test/v1", model: "browser-fixture-model" } });
        await page.getByRole("button", { name: "Assistant · Custom HTTPS compatible API", exact: true }).click();
        await page.getByLabel("Provider", { exact: true }).selectOption("ollama");
        expect(await page.getByLabel("Enabled", { exact: true }).isDisabled()).toBe(true);
        expect(await page.getByLabel("API base URL", { exact: true }).isVisible()).toBe(false);
        await page.getByLabel("Model ID", { exact: true }).fill("browser-local-model");
        await page.getByRole("button", { name: "Request save in Studio", exact: true }).click();
        await page.getByRole("status").filter({ hasText: "Studio saved the model connection." }).waitFor();
        expect(await advice.globalSettings()).toMatchObject({ revision: 5, assistant: { enabled: false,
          provider: "ollama", endpoint: "http://127.0.0.1:11434/v1", model: "browser-local-model" } });
      } finally { await browser.close(); }
    }
    await advice.saveCredential({ provider: "openai", credential: first });
    const keyStatus = async () => (await advice.credentialStatus(true)).find(row => row.provider === "openai")!;
    const before = await keyStatus();
    const removal = { kind: "model-credential-remove", provider: "openai", revision: before.revision };
    expect((await access({ ...removal, credential: first })).status).toBe(400);
    expect((await access({ ...removal, provider: "openai-compatible-remote" })).status).toBe(400);
    afterReview = async () => { await advice.saveCredential({ provider: "openai", credential: newer }); };
    expect((await request(removal)).status).toBe(409);
    expect(await keyStatus()).toMatchObject({ configured: true, revision: before.revision + 1 });
    expect(await readFile(secretsPath, "utf8")).toContain(Buffer.from(newer).toString("base64"));
    afterReview = undefined;
    const accepted = { ...removal, revision: before.revision + 1 };
    expect(await (await request(accepted)).json()).toMatchObject({ state: "applied" });
    expect(await keyStatus()).toMatchObject({ configured: false, revision: before.revision + 2 });
    expect(await readFile(secretsPath, "utf8")).not.toContain(Buffer.from(newer).toString("base64"));
    expect((await access(accepted)).status).toBe(409);
    await advice.saveCredential({ provider: "openai", credential: first });
    const latest = await keyStatus();
    approve = false;
    expect(await (await request({ ...removal, revision: latest.revision })).json()).toMatchObject({ state: "declined" });
    expect(await keyStatus()).toEqual(latest);
    const customEndpoint = "https://fixture.example.test/v1";
    const custom = await accessReview(await access({ kind: "model-credential", provider: "openai-compatible-remote",
      endpoint: customEndpoint, credential: first, revision: 0 }));
    expect(custom.detail).toContain(customEndpoint);
    expect(custom.detail).not.toContain(first);
    expect((await advice.credentialStatus()).some(row => row.endpoint === customEndpoint)).toBe(false);
    expect(await (await answerAccessReview(access, custom)).json()).toMatchObject({ state: "applied" });
    expect((await advice.credentialStatus()).find(row => row.endpoint === customEndpoint)).toMatchObject({
      provider: "openai-compatible-remote", configured: true
    });
    expect(await (await access()).text()).not.toContain(first);
    expect(desktopApproval).not.toHaveBeenCalled();
  } finally {
    await gateway.stop();
    await rm(root, { recursive: true, force: true });
  }
}, process.env.OMNI_BROWSER_TEST_CHROME ? 13_000 : 5_000);

it("uses real host policy and plugin custody only after an exact paired decision", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-companion-access-"));
  const repository = new BrainRepository(join(root, "brains"));
  const service = new BrainService(repository, {} as EngineSupervisor);
  const plugins = new PluginService(new PluginCatalog(join(root, "plugins")), service);
  const actions = Object.assign(new EventEmitter(), { sendMobileTurn: async () => { throw new Error("No engine in settings test."); }, cancel: () => 0 });
  const gateway = new MobileGateway(repository, service, actions);
  try {
    await repository.initialize();
    await plugins.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Companion policy fixture" });
    const packageValue: OmniPluginPackage = { format: "omni-plugin-package", formatVersion: 1,
      manifest: { id: "fixture.example", version: "1.0.0", name: "Fixture", author: "Fixture", license: "MIT",
        description: "Catalog fixture", documentation: "PRIVATE COMPLETE SOURCE",
        capabilities: [{ toolId: "system.files", actions: ["read"], reason: "Inert fixture" }],
        tools: [{ id: "read", title: "Read example", description: "Read an inert fixture", actions: [{ id: "read",
          inputSchema: { type: "object", properties: { path: { type: "string" } } },
          delegate: { toolId: "system.files", action: "read", arguments: { forward: ["path"] } } }] }],
        panels: [], themes: [], trainingFormats: [] } };
    const installed = await plugins.installPackage(packageValue, "PRIVATE INSTALLATION PATH");
    const nextVersion = await plugins.installPackage({ ...packageValue, manifest: { ...packageValue.manifest, version: "1.1.0" } });
    const pairing = await gateway.startPairing({ allowLan: false });
    const base = `http://127.0.0.1:${pairing.port}`;
    const route = `/v1/brains/${brain.id}/access`;
    const send = (path: string, token?: string, body?: unknown, browser = false) => fetch(`${base}${browser ? "/companion/api" : ""}${path}`, {
      method: body === undefined ? "GET" : "POST", body: body === undefined ? undefined : JSON.stringify(body),
      headers: { connection: "close", ...(token ? { authorization: `Bearer ${token}` } : {}),
        ...(body === undefined ? {} : { "content-type": "application/json" }),
        ...(browser ? { "x-omni-browser": "1", "sec-fetch-site": "same-origin", origin: base } : {}) }
    });
    const token = (await (await send("/v1/pair", undefined, { code: pairing.code, deviceName: "Fixture device" })).json()).token;
    expect((await send(route)).status).toBe(401);
    // Deliberately exercise the HTTP route: without access controls this is 404.
    const desktopApproval = vi.fn(async () => { throw new Error("Paired policy changes require exact page confirmation."); });
    gateway.attachCompanionAccess({ brain: service, plugins, approve: desktopApproval });
    const change = (token: string, body: Record<string, unknown>, browser = false, confirmed = true) =>
      reviewAccessChange(body => send(route, token, body, browser), body, confirmed);
    const response = await send(route, token);
    expect(response.status).toBe(200);
    const saved = await response.json();
    expect(JSON.stringify(saved)).not.toContain("PRIVATE INSTALLATION PATH");
    const action = { kind: "permission", toolId: "system.files", level: "full", policyRevision: saved.policyRevision };
    expect((await send(route, token, { ...action, approved: true })).status).toBe(400);
    await expect((await change(token, action, false, false)).json()).resolves.toMatchObject({ brainId: brain.id, state: "declined" });
    expect((await service.listToolPermissions(brain.id)).find(row => row.toolId === "system.files")?.level).not.toBe("full");
    const itemResponse = await send(`${route}/plugins/fixture.example`, token);
    const itemText = await itemResponse.text();
    expect(itemResponse.status).toBe(200);
    expect(itemText).not.toContain("PRIVATE COMPLETE SOURCE");
    expect(JSON.parse(itemText)).toMatchObject({ brainId: brain.id, instanceEnabled: false, plugin: { contentSha256: installed.contentSha256 } });
    const browserPairing = await gateway.startPairing({ allowLan: false });
    const browserToken = (await (await send("/v1/pair", undefined, { code: browserPairing.code, deviceName: "Fixture device" }, true)).json()).token;
    expect((await send(route, token, undefined, true)).status).toBe(401);
    expect((await send(route, browserToken, undefined, true)).status).toBe(200);
    await expect((await change(browserToken, action, true)).json()).resolves.toMatchObject({ state: "applied" });
    expect((await service.listToolPermissions(brain.id)).find(row => row.toolId === "system.files")?.level).toBe("full");
    expect((await send(route, token, { ...action, level: "off" })).status).toBe(409);

    const details = async () => (await send(`${route}/plugins/fixture.example`, browserToken, undefined, true)).json();
    const plugin = (await details()).plugin;
    const global = { kind: "plugin-enabled", pluginId: plugin.pluginId, contentSha256: plugin.contentSha256,
      catalogRevision: plugin.revision, enabled: true };
    await expect((await change(browserToken, global, true)).json()).resolves.toMatchObject({ state: "applied" });
    expect((await plugins.list()).find(row => row.pluginId === plugin.pluginId)?.enabled).toBe(true);
    const loaded = await details();
    const instance = { kind: "plugin-instance", pluginId: plugin.pluginId, contentSha256: loaded.plugin.contentSha256,
      catalogRevision: loaded.plugin.revision, instanceRevision: loaded.instanceRevision, policyRevision: loaded.policyRevision, enabled: true,
      capabilities: [{ toolId: "system.files", enabled: true }], tools: [{ toolId: "plugin.fixture.example.read", level: "ask" }] };
    expect((await send(route, browserToken, { ...instance, capabilities: [{ toolId: "system.shell", enabled: true }] }, true)).status).toBe(400);
    await expect((await change(browserToken, instance, true)).json()).resolves.toMatchObject({ state: "applied" });
    expect(await plugins.instance(brain.id, plugin.pluginId)).toMatchObject({ enabled: true,
      capabilities: [{ toolId: "system.files", actions: ["read"], enabled: true }],
      toolPermissions: [{ toolId: "plugin.fixture.example.read", level: "ask" }] });
    expect((await send(route, browserToken, { ...instance, enabled: false }, true)).status).toBe(409);
    await expect((await change(browserToken, { kind: "plugin-version", pluginId: plugin.pluginId,
      contentSha256: nextVersion.contentSha256, catalogRevision: loaded.plugin.revision }, true)).json()).resolves.toMatchObject({ state: "applied" });
    expect((await details()).plugin).toMatchObject({ version: "1.1.0", enabled: false });

    const latest = await (await send(route, browserToken, undefined, true)).json();
    const revokeCode = (await gateway.startPairing({ allowLan: false })).code;
    const native = await (await send("/v1/pair", undefined, { code: revokeCode, deviceName: "Fixture device" })).json();
    let entered!: () => void;
    const waiting = new Promise<void>(resolve => { entered = resolve; });
    let allow!: () => void;
    const released = new Promise<void>(resolve => { allow = resolve; });
    const setPermission = service.setToolPermission.bind(service);
    const commit = vi.spyOn(service, "setToolPermission").mockImplementation(async (...args) => {
      entered(); await released; return setPermission(...args);
    });
    const page = await accessReview(await send(route, native.token, { ...action, level: "off", policyRevision: latest.policyRevision }));
    const confirmation = { kind: "confirm-review", reviewId: page.id, pageSha256: page.pageSha256, confirmed: true };
    expect((await send(route, browserToken, confirmation, true)).status).toBe(409);
    const review = send(route, native.token, confirmation);
    await Promise.race([waiting, review.then(response => { throw new Error(`Confirmation did not enter the commit gate: ${response.status}`); })]);
    // The confirmation is one-use even while its original commit is awaiting.
    expect((await send(route, native.token, confirmation)).status).toBe(409);
    try { await gateway.revoke(native.device.id); } finally { allow(); }
    expect((await review).status).toBe(409);
    expect(commit).toHaveBeenCalledTimes(1);
    commit.mockRestore();
    expect((await service.listToolPermissions(brain.id)).find(row => row.toolId === "system.files")?.level).toBe("full");
    expect(desktopApproval).not.toHaveBeenCalled();
  } finally {
    await gateway.stop();
    await rm(root, { recursive: true, force: true });
  }
}, 30_000);

it("saves companion-authored code inactive only after its paired device reviews every exact source page", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-companion-plugin-draft-"));
  const repository = new BrainRepository(join(root, "brains"));
  const service = new BrainService(repository, {} as EngineSupervisor);
  const plugins = new PluginService(new PluginCatalog(join(root, "plugins")), service);
  const actions = Object.assign(new EventEmitter(), { sendMobileTurn: async () => { throw new Error("No engine in settings test."); }, cancel: () => 0 });
  const gateway = new MobileGateway(repository, service, actions);
  try {
    await repository.initialize();
    await plugins.initialize();
    const brain = await repository.create({ ...DEFAULT_CONFIG, name: "Companion authoring fixture" });
    const pairing = await gateway.startPairing({ allowLan: false });
    const base = `http://127.0.0.1:${pairing.port}`;
    const route = `/v1/brains/${brain.id}/access`;
    const send = (path: string, token?: string, body?: unknown, browser = false) => fetch(`${base}${browser ? "/companion/api" : ""}${path}`, {
      method: body === undefined ? "GET" : "POST", body: body === undefined ? undefined : JSON.stringify(body),
      headers: { connection: "close", ...(token ? { authorization: `Bearer ${token}` } : {}),
        ...(body === undefined ? {} : { "content-type": "application/json" }),
        ...(browser ? { "x-omni-browser": "1", "sec-fetch-site": "same-origin", origin: base } : {}) }
    });
    const paired = await (await send("/v1/pair", undefined, { code: pairing.code, deviceName: "Native author" })).json();
    const browserCode = (await gateway.startPairing({ allowLan: false })).code;
    const browser = await (await send("/v1/pair", undefined, { code: browserCode, deviceName: "Browser author" }, true)).json();
    const reviews: string[] = [];
    const desktopApproval = vi.fn(async () => { throw new Error("Paired plugin drafts require exact source pages."); });
    gateway.attachCompanionAccess({ brain: service, plugins, approve: desktopApproval });
    const change = (token: string, body: Record<string, unknown>, browser = false, confirmed = true,
      beforeConfirm?: () => Promise<void>) => reviewAccessChange(body => send(route, token, body, browser), body, confirmed, async page => {
      reviews.push(page.detail);
      if (page.page === page.pageCount) await beforeConfirm?.();
    });
    const packageValue: OmniPluginPackage = { format: "omni-plugin-package", formatVersion: 1,
      manifest: { id: "author.fixture", version: "1.0.0", name: "Author fixture", description: "Dormant panel and runtime",
        author: "Fixture", license: "MIT", documentation: "Private authoring text", capabilities: [], tools: [], panels: [], themes: [], trainingFormats: [],
        runtimeModules: [{ id: "fixture", title: "Runtime", description: "Remain dormant", script: "// exact source marker",
          events: [], ui: { kinds: [], slots: [] }, dynamicTools: false }] } };
    const draft = { kind: "plugin-draft", source: JSON.stringify(packageValue), target: null };
    expect((await send(route, undefined, draft)).status).toBe(401);
    const declined = await change(paired.token, draft, false, false);
    expect({ status: declined.status, body: await declined.json() }).toMatchObject({ status: 200, body: { state: "declined" } });
    expect(await plugins.list()).toEqual([]);
    expect(reviews[0]).toContain("// exact source marker");
    expect(reviews[0]).toContain("Private authoring text");

    const badSource = { ...draft, source: "NOT JSON PRIVATE ERROR" };
    const rejected = await send(route, browser.token, badSource, true);
    expect(rejected.status).toBe(400);
    expect(await rejected.text()).not.toContain("PRIVATE ERROR");
    expect((await send(route, browser.token, { ...draft, approved: true }, true)).status).toBe(400);
    const large = { ...draft, source: JSON.stringify({ ...packageValue, manifest: { ...packageValue.manifest, documentation: "x".repeat(12_000) } }) };
    const firstPage = await accessReview(await send(route, browser.token, large, true));
    expect(firstPage.pageCount).toBeGreaterThan(1);
    expect(await plugins.list()).toEqual([]);
    const confirmFirst = { kind: "confirm-review", reviewId: firstPage.id, pageSha256: firstPage.pageSha256, confirmed: true };
    const secondPage = await accessReview(await send(route, browser.token, confirmFirst, true));
    expect(secondPage.page).toBe(2);
    expect(await plugins.list()).toEqual([]);
    expect((await send(route, browser.token, confirmFirst, true)).status).toBe(409);
    expect(await (await answerAccessReview(body => send(route, browser.token, body, true), secondPage, false)).json())
      .toMatchObject({ state: "declined" });
    const native = { ...draft, source: JSON.stringify({ ...packageValue, manifest: { ...packageValue.manifest, applicationModules: [{ source: "private" }] } }) };
    expect((await send(route, browser.token, native, true)).status).toBe(400);
    expect(reviews).toHaveLength(1);

    const saved = await change(browser.token, draft, true);
    expect(saved.status).toBe(200);
    expect(await saved.json()).toEqual({ schemaVersion: 1, brainId: brain.id, state: "applied" });
    const [entry] = await plugins.list();
    if (!entry) throw new Error("Studio did not register the approved draft.");
    expect(entry).toMatchObject({ pluginId: "author.fixture", enabled: false, activeVersion: "1.0.0" });
    expect(reviews.at(-1)).toContain(entry.activeContentSha256);
    expect(await plugins.instance(brain.id, entry.pluginId)).toBeNull();
    const snapshot = await (await send(route, browser.token, undefined, true)).text();
    expect(snapshot).not.toContain("Private authoring text");
    expect(JSON.parse(snapshot).pluginDraftTemplate).toContain("omni-plugin-package");
    expect((await send(route, browser.token, draft, true)).status).toBe(409);

    const target = { pluginId: entry.pluginId, contentSha256: entry.activeContentSha256, catalogRevision: entry.revision };
    const version = (version: string): OmniPluginPackage => ({ ...packageValue, manifest: { ...packageValue.manifest, version } });
    const update = { ...draft, target, source: JSON.stringify(version("2.0.0")) };
    expect((await send(route, browser.token, { ...update, target: { ...target, catalogRevision: entry.revision + 1 } }, true)).status).toBe(409);
    // A catalog change after source disclosure must invalidate the confirmed edit.
    expect((await change(browser.token, update, true, true, async () => {
      await plugins.setEnabled(entry.pluginId, true, entry.activeContentSha256, entry.revision);
    })).status).toBe(409);
    const [current] = await plugins.list();
    if (!current) throw new Error("The installed package disappeared during review.");
    expect(current).toMatchObject({ enabled: true, activeVersion: "1.0.0", versions: [{ version: "1.0.0" }] });
    const currentTarget = { ...target, catalogRevision: current.revision };
    const edited = await change(browser.token, { ...update, target: currentTarget }, true);
    expect(edited.status).toBe(200);
    const [editedEntry] = await plugins.list();
    expect(editedEntry).toMatchObject({ enabled: true, activeVersion: "1.0.0", versions: [
      { version: "1.0.0" }, { version: "2.0.0", parentSha256: entry.activeContentSha256 }
    ] });
    expect(await plugins.instance(brain.id, entry.pluginId)).toBeNull();

    const revokedCode = (await gateway.startPairing({ allowLan: false })).code;
    const revoked = await (await send("/v1/pair", undefined, { code: revokedCode, deviceName: "Revoked author" })).json();
    const latestTarget = { ...currentTarget, catalogRevision: editedEntry!.revision };
    const revokedReview = await accessReview(await send(route, revoked.token,
      { ...update, target: latestTarget, source: JSON.stringify(version("3.0.0")) }));
    await gateway.revoke(revoked.device.id);
    expect((await answerAccessReview(body => send(route, revoked.token, body), revokedReview)).status).toBe(401);
    expect((await plugins.list())[0]?.versions.map(row => row.version)).toEqual(["1.0.0", "2.0.0"]);
    expect(desktopApproval).not.toHaveBeenCalled();
  } finally {
    await gateway.stop();
    await rm(root, { recursive: true, force: true });
  }
}, 15_000);

it.skipIf(!process.env.OMNI_BROWSER_TEST_CHROME)("authors a plugin in the paired browser and saves only after the local Studio decision", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-browser-plugin-draft-"));
  const repository = new BrainRepository(join(root, "brains"));
  const service = new BrainService(repository, {} as EngineSupervisor);
  const plugins = new PluginService(new PluginCatalog(join(root, "plugins")), service);
  const actions = Object.assign(new EventEmitter(), { sendMobileTurn: async () => { throw new Error("No engine in settings test."); }, cancel: () => 0 });
  const gateway = new MobileGateway(repository, service, actions);
  let approve!: (allowed: boolean) => void;
  const decision = new Promise<boolean>(resolve => { approve = resolve; });
  let reviewDetail = "";
  gateway.attachCompanionAccess({ brain: service, plugins, approve: async review => { reviewDetail = review.detail; return decision; } });
  const browser = await chromium.launch({ executablePath: process.env.OMNI_BROWSER_TEST_CHROME, timeout: 8000 });
  try {
    await repository.initialize();
    await plugins.initialize();
    await repository.create({ ...DEFAULT_CONFIG, name: "Authoring browser fixture" });
    const pairing = await gateway.startPairing({ allowLan: false }), page = await browser.newPage();
    page.setDefaultTimeout(2000);
    await page.goto(`http://127.0.0.1:${pairing.port}/companion/`);
    await page.getByLabel("One-time code").fill(pairing.code);
    await page.getByRole("button", { name: "Pair", exact: true }).click();
    await page.getByRole("status").filter({ hasText: "Connected to Studio." }).waitFor();
    await page.locator("summary").filter({ hasText: /^Plugins and tool permissions$/ }).click();
    await page.getByRole("button", { name: "Review plugins and tool permissions" }).click();
    await page.getByRole("button", { name: "Draft a plugin" }).click();
    const editor = page.getByRole("textbox", { name: "Plugin package JSON" });
    const starter = JSON.parse(await editor.inputValue());
    expect(starter.manifest.id).toBe("my.plugin");
    await editor.fill(JSON.stringify({ ...starter, manifest: { ...starter.manifest, id: "browser.fixture", name: "Browser fixture",
      documentation: "Inert browser-authored test" } }));
    expect(await plugins.list()).toEqual([]);
    await page.getByRole("button", { name: "Request save in Studio" }).click();
    await expect.poll(() => reviewDetail).toContain("Inert browser-authored test");
    expect(await plugins.list()).toEqual([]);
    approve(true);
    await page.getByRole("button", { name: "Browser fixture · 1.0.0 · Disabled" }).click();
    expect((await plugins.list())[0]).toMatchObject({ pluginId: "browser.fixture", enabled: false });
    await page.getByRole("button", { name: "Draft a new version" }).click();
    const editTemplate = JSON.parse(await editor.inputValue());
    expect(editTemplate.manifest).toMatchObject({ id: "browser.fixture", version: "" });
    expect(await editor.inputValue()).not.toContain("Inert browser-authored test");
    await editor.fill(JSON.stringify({ ...editTemplate, manifest: { ...editTemplate.manifest, version: "2.0.0" } }));
    await page.getByRole("button", { name: "Request save in Studio" }).click();
    await page.getByLabel("Installed version").waitFor();
    expect((await plugins.list())[0]).toMatchObject({ activeVersion: "1.0.0", enabled: false,
      versions: [{ version: "1.0.0" }, { version: "2.0.0" }] });
  } finally {
    approve(false);
    await browser.close();
    await gateway.stop();
    await rm(root, { recursive: true, force: true });
  }
}, 15_000);
