import { EventEmitter } from "node:events";
import { mkdtemp, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it } from "vitest";
import { BrainRepository } from "../src/main/brainRepository";
import { BrainService } from "../src/main/brainService";
import type { EngineSupervisor } from "../src/main/engineSupervisor";
import { MobileGateway } from "../src/main/mobileGateway";
import { PluginCatalog } from "../src/main/pluginCatalog";
import { PluginService } from "../src/main/pluginService";
import type { OmniPluginPackage } from "../src/shared/plugins";
import { DEFAULT_CONFIG } from "../src/shared/types";

it("uses real host policy and plugin custody only after an exact Studio decision", async () => {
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
    let decide: (approved: boolean) => Promise<boolean> = async () => false;
    gateway.attachCompanionAccess({
      brain: service, plugins,
      approve: async review => {
        expect(review.device.name).toBe("Fixture device");
        return decide(review.detail.includes("system.files") || review.detail.includes("fixture.example"));
      }
    });
    const response = await send(route, token);
    expect(response.status).toBe(200);
    const saved = await response.json();
    expect(JSON.stringify(saved)).not.toContain("PRIVATE INSTALLATION PATH");
    const action = { kind: "permission", toolId: "system.files", level: "full", policyRevision: saved.policyRevision };
    expect((await send(route, token, { ...action, approved: true })).status).toBe(400);
    await expect((await send(route, token, action)).json()).resolves.toMatchObject({ brainId: brain.id, state: "declined" });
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
    decide = async exact => exact;
    await expect((await send(route, browserToken, action, true)).json()).resolves.toMatchObject({ state: "applied" });
    expect((await service.listToolPermissions(brain.id)).find(row => row.toolId === "system.files")?.level).toBe("full");
    expect((await send(route, token, { ...action, level: "off" })).status).toBe(409);

    const details = async () => (await send(`${route}/plugins/fixture.example`, browserToken, undefined, true)).json();
    const plugin = (await details()).plugin;
    const global = { kind: "plugin-enabled", pluginId: plugin.pluginId, contentSha256: plugin.contentSha256,
      catalogRevision: plugin.revision, enabled: true };
    await expect((await send(route, browserToken, global, true)).json()).resolves.toMatchObject({ state: "applied" });
    expect((await plugins.list()).find(row => row.pluginId === plugin.pluginId)?.enabled).toBe(true);
    const loaded = await details();
    const instance = { kind: "plugin-instance", pluginId: plugin.pluginId, contentSha256: loaded.plugin.contentSha256,
      catalogRevision: loaded.plugin.revision, instanceRevision: loaded.instanceRevision, policyRevision: loaded.policyRevision, enabled: true,
      capabilities: [{ toolId: "system.files", enabled: true }], tools: [{ toolId: "plugin.fixture.example.read", level: "ask" }] };
    expect((await send(route, browserToken, { ...instance, capabilities: [{ toolId: "system.shell", enabled: true }] }, true)).status).toBe(400);
    await expect((await send(route, browserToken, instance, true)).json()).resolves.toMatchObject({ state: "applied" });
    expect(await plugins.instance(brain.id, plugin.pluginId)).toMatchObject({ enabled: true,
      capabilities: [{ toolId: "system.files", actions: ["read"], enabled: true }],
      toolPermissions: [{ toolId: "plugin.fixture.example.read", level: "ask" }] });
    expect((await send(route, browserToken, { ...instance, enabled: false }, true)).status).toBe(409);
    await expect((await send(route, browserToken, { kind: "plugin-version", pluginId: plugin.pluginId,
      contentSha256: nextVersion.contentSha256, catalogRevision: loaded.plugin.revision }, true)).json()).resolves.toMatchObject({ state: "applied" });
    expect((await details()).plugin).toMatchObject({ version: "1.1.0", enabled: false });

    const latest = await (await send(route, browserToken, undefined, true)).json();
    const revokeCode = (await gateway.startPairing({ allowLan: false })).code;
    const native = await (await send("/v1/pair", undefined, { code: revokeCode, deviceName: "Fixture device" })).json();
    let entered!: () => void;
    const waiting = new Promise<void>(resolve => { entered = resolve; });
    let allow!: (approved: boolean) => void;
    decide = async () => { entered(); return new Promise(resolve => { allow = resolve; }); };
    const review = send(route, native.token, { ...action, level: "off", policyRevision: latest.policyRevision });
    await Promise.race([waiting, review.then(response => { throw new Error(`Review did not wait for Studio: ${response.status}`); })]);
    expect((await send(route, browserToken, { ...action, level: "off", policyRevision: latest.policyRevision }, true)).status).toBe(409);
    try { await gateway.revoke(native.device.id); } finally { allow(true); }
    expect((await review).status).toBe(409);
    expect((await service.listToolPermissions(brain.id)).find(row => row.toolId === "system.files")?.level).toBe("full");
  } finally {
    await gateway.stop();
    await rm(root, { recursive: true, force: true });
  }
}, 30_000);
