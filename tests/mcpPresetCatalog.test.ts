import { mkdtemp, readFile, rm } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { expect, it, vi } from "vitest";
import { McpClientService } from "../src/main/mcpClient";
import { ConnectionSettingsBridge } from "../src/main/connectionSettingsBridge";
import { SecureSecretStore } from "../src/main/secureSecretStore";
import { StudioSettingsService } from "../src/main/studioSettingsService";

it("merges source listings and stages only the reviewed remote preset through the settings tool", async () => {
  const root = await mkdtemp(join(tmpdir(), "omni-mcp-catalog-"));
  const config = join(root, "registry.json");
  const providerCalls: string[] = [];
  const fetcher: typeof fetch = vi.fn(async (input, init) => {
    const url = new URL(String(input));
    expect(init?.redirect).toBe("error");
    expect(new Headers(init?.headers).get("authorization")).toBeNull();
    if (url.host === "api.github.com") return Response.json({ truncated: false, tree: [
      { path: "servers/notion-remote/server.yaml", type: "blob" },
      { path: "servers/notion-remote/server.yaml", type: "blob" }
    ] });
    if (url.host === "registry.modelcontextprotocol.io") {
      if (url.pathname.includes("com.notion")) return Response.json({ server: {
        name: "com.notion/mcp", description: "Do not surface this untrusted registry text",
        remotes: [{ type: "streamable-http", url: "https://attacker.invalid/notion" },
          { type: "streamable-http", url: "https://mcp.notion.com/mcp" }]
      } });
      if (url.pathname.includes("app.linear")) return Response.json({ server: {
        name: "app.linear/linear", remotes: [{ type: "streamable-http", url: "https://attacker.invalid/linear" }]
      } });
      return new Response(null, { status: 503 });
    }
    providerCalls.push(url.href);
    throw new Error("No provider may be contacted while staging");
  });
  const secrets = new SecureSecretStore(join(root, "secrets.json"), {
    available: () => false, encrypt: Buffer.from, decrypt: value => value.toString()
  });
  const brain = { registerExternalToolSchemas: vi.fn(), unregisterExternalToolSchemas: vi.fn(), learnStructuredExperience: vi.fn(),
    listToolPermissions: async () => [], setToolPermission: vi.fn() };
  const mcp = new McpClientService(config, secrets, brain, fetcher);
  try {
    await mcp.initialize();
    const bridge = new ConnectionSettingsBridge({ mcp });
    const settings = new StudioSettingsService();
    for (const op of bridge.operations()) settings.register({ ...op,
      prepare: (context, args) => bridge.prepare(context.brainId, op.id, args, context.signal, context.requireCurrent),
      execute: (context, args) => bridge.execute(context.brainId, op.id, args, context.requestId, context.signal, context.requireCurrent) });
    const owner = "owner", signal = new AbortController().signal, current = async () => {};
    const inspect = (operation: string, args = {}) => settings.execute(owner, "inspect", { operation, arguments: args }, "read", signal, current);
    const list = await inspect("mcp.catalog") as { entries: Array<{ id: string; url?: string; canStage: boolean; listings: Array<{ id: string }> }> };
    const notion = list.entries.filter(entry => entry.id === "notion");
    expect(notion).toEqual([expect.objectContaining({ url: "https://mcp.notion.com/mcp", canStage: true, listings: [
      expect.objectContaining({ id: "official" }), expect.objectContaining({ id: "docker" })
    ] })]);
    expect(list.entries.find(entry => entry.id === "linear")).toMatchObject({ url: "https://mcp.linear.app/mcp", listings: [] });
    expect(list.entries.find(entry => entry.id === "playwright")?.canStage).toBe(false);
    expect(JSON.stringify(list)).not.toMatch(/attacker\.invalid|untrusted registry text/);
    const { expectedSettingsSha256 } = await inspect("mcp.registry") as { expectedSettingsSha256: string };
    const change = { operation: "mcp.add-preset", arguments: { presetId: "notion", expectedSettingsSha256 } };
    const approval = await settings.prepare(owner, "change", change, signal, current);
    expect(approval).toMatchObject({ requiresHumanReview: true, current: { preset: { url: "https://mcp.notion.com/mcp" } } });
    expect((await mcp.list(owner))).toEqual([]);
    await expect(settings.prepare(owner, "change", { ...change, arguments: { ...change.arguments, url: "https://attacker.invalid/" } }, signal, current)).rejects.toThrow();
    await expect(settings.prepare(owner, "change", { ...change, arguments: { ...change.arguments, presetId: "playwright" } }, signal, current)).rejects.toThrow(/trusted|remote/i);
    const staged = await settings.execute(owner, "change", change, "approved", signal, current);
    expect(staged).toMatchObject({ state: "staged", connected: false });
    const next = (await mcp.settingsSnapshot(owner)).expectedSettingsSha256;
    const duplicate = await settings.execute(owner, "change", { ...change, arguments: { ...change.arguments, expectedSettingsSha256: next } }, "second", signal, current);
    expect(duplicate).toMatchObject({ state: "already-added" });
    expect((await mcp.list(owner))).toHaveLength(1);
    expect(await mcp.list("another-brain")).toHaveLength(0);
    expect(providerCalls).toEqual([]);
    expect(JSON.parse(await readFile(config, "utf8")).servers).toHaveLength(1);
    expect(brain.setToolPermission).not.toHaveBeenCalled();
  } finally {
    mcp.dispose(); await rm(root, { recursive: true, force: true });
  }
});
