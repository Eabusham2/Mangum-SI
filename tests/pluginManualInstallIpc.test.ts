/** Execute the production import/maker/edit handlers with inert dependencies, not an Electron or AI worker. */
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
import { createContext, runInContext } from "node:vm";
import ts from "typescript";
import { describe, expect, it, vi } from "vitest";
import { IPC } from "../src/shared/ipc";

const code = readFileSync("src/main/ipc.ts", "utf8");
const source = ts.createSourceFile("ipc.ts", code, ts.ScriptTarget.Latest, true, ts.ScriptKind.TS);
const localDeclarations = new Map<string, string>();
const registrations: string[] = [];
const manualChannels = ["IPC.plugins.installFile", "IPC.plugins.installPackage", "IPC.plugins.edit"];
function collect(node: ts.Node): void {
  if (ts.isVariableDeclaration(node) && ["handle", "recordManualInstall"].includes(node.name.getText(source)))
    localDeclarations.set(node.name.getText(source), `const ${node.getText(source)};`);
  if (ts.isCallExpression(node) && node.expression.getText(source) === "handle" &&
      node.arguments[0] && manualChannels.includes(node.arguments[0].getText(source))) registrations.push(node.getText(source));
  ts.forEachChild(node, collect);
}
collect(source);

function fixture() {
  type Handler = (event: unknown, ...args: unknown[]) => unknown;
  const handlers = new Map<string, Handler>();
  const installed = { entry: { pluginId: "manual.addon", activeContentSha256: "a".repeat(64) },
    contentSha256: "b".repeat(64), installed: true, package: { manifest: { id: "manual.addon" } } };
  const plugins = { installFile: vi.fn(async () => installed), installPackage: vi.fn(async () => installed), edit: vi.fn(async () => installed) };
  const requireTrustedSender = vi.fn(), recordManualPluginPackage = vi.fn(async (_id: string, _hash: string) => undefined);
  const dialog = { showOpenDialog: vi.fn(async () => ({ canceled: false, filePaths: ["/tmp/own-addon.omni-plugin"] })) };
  const event = {}, scope = createContext({ IPC, plugins, dialog, dependencies: { requireTrustedSender, recordManualPluginPackage },
    channels: [], ipcMain: { removeHandler: (channel: string) => handlers.delete(channel), handle: (channel: string, listener: Handler) => handlers.set(channel, listener) },
    senderWindow: vi.fn(() => "studio-window"), resolve,
    requireId: (value: unknown) => { if (typeof value !== "string" || !value.length) throw new Error("id required"); return value; } });
  const program = [...localDeclarations.values(), ...registrations.map(value => `${value};`)].join("\n");
  runInContext(ts.transpileModule(program, { compilerOptions: { target: ts.ScriptTarget.ES2022, module: ts.ModuleKind.None } }).outputText, scope);
  return { handlers, plugins, installed, dialog, requireTrustedSender, recordManualPluginPackage, event, scope };
}

describe("manual native add-on provenance at trusted import/maker boundaries", () => {
  it("wires all three existing human entrypoints and the actual main-owned backend service", () => {
    expect(localDeclarations.size).toBe(2); expect(registrations).toHaveLength(3);
    expect(readFileSync("src/main/index.ts", "utf8")).toContain(
      "recordManualPluginPackage: (pluginId, contentSha256) => pluginBackends.recordManualPackage(pluginId, contentSha256)");
    const f = fixture(); expect([...f.handlers.keys()].sort()).toEqual([IPC.plugins.installFile, IPC.plugins.installPackage, IPC.plugins.edit].sort());
  });
  it("records the exact manually selected file only after its import finishes, without executing/enabling it", async () => {
    const f = fixture();
    let complete!: (value: typeof f.installed) => void;
    const installation = new Promise<typeof f.installed>(done => { complete = done; });
    f.plugins.installFile.mockImplementation(() => installation);
    const pending = f.handlers.get(IPC.plugins.installFile)!(f.event);
    expect(f.recordManualPluginPackage).not.toHaveBeenCalled(); complete(f.installed);
    expect(await pending).toBe(f.installed);
    expect(f.dialog.showOpenDialog).toHaveBeenCalledWith("studio-window", expect.any(Object));
    expect(f.plugins.installFile).toHaveBeenCalledExactlyOnceWith(resolve("/tmp/own-addon.omni-plugin"));
    // A newly imported version need not be the active version. Trust the returned content, never the active hash.
    expect(f.recordManualPluginPackage).toHaveBeenCalledExactlyOnceWith("manual.addon", "b".repeat(64));
    expect(f.requireTrustedSender).toHaveBeenCalledExactlyOnceWith(f.event);
  });
  it("treats in-app maker and edited versions as manual, including explicit reimport of an existing package", async () => {
    const f = fixture(), draft = { sourceLabel: "not-authority", manifest: { backendModules: [] } };
    f.installed.installed = false;
    expect(await f.handlers.get(IPC.plugins.installPackage)!(f.event, draft, "My draft")).toBe(f.installed);
    expect(f.plugins.installPackage).toHaveBeenCalledWith(draft, "My draft");
    expect(await f.handlers.get(IPC.plugins.edit)!(f.event, "manual.addon", "c".repeat(64), draft)).toBe(f.installed);
    expect(f.plugins.edit).toHaveBeenCalledWith("manual.addon", "c".repeat(64), draft);
    expect(f.recordManualPluginPackage).toHaveBeenCalledTimes(2);
    expect(f.recordManualPluginPackage).toHaveBeenNthCalledWith(2, "manual.addon", "b".repeat(64));
  });
  it("never records cancelled or failed imports, failed edits, or untrusted callers", async () => {
    const f = fixture(); f.dialog.showOpenDialog.mockResolvedValueOnce({ canceled: true, filePaths: [] });
    expect(await f.handlers.get(IPC.plugins.installFile)!(f.event)).toBeNull();
    expect(f.plugins.installFile).not.toHaveBeenCalled();
    for (const [channel, install] of [[IPC.plugins.installFile, f.plugins.installFile], [IPC.plugins.installPackage, f.plugins.installPackage],
      [IPC.plugins.edit, f.plugins.edit]] as const) {
      install.mockRejectedValueOnce(new Error("installation failed"));
      await expect(f.handlers.get(channel)!(f.event, "manual.addon", "c".repeat(64), {})).rejects.toThrow("installation failed");
    }
    expect(f.recordManualPluginPackage).not.toHaveBeenCalled();
    f.requireTrustedSender.mockImplementation(() => { throw new Error("foreign frame"); });
    for (const channel of f.handlers.keys()) expect(() => f.handlers.get(channel)!(f.event)).toThrow("foreign frame");
    expect(f.recordManualPluginPackage).not.toHaveBeenCalled();
  });
  it("surfaces exact-source validation failure instead of claiming the import succeeded", async () => {
    const f = fixture(); f.recordManualPluginPackage.mockRejectedValueOnce(new Error("installed source checksum mismatch"));
    await expect(f.handlers.get(IPC.plugins.installPackage)!(f.event, {})).rejects.toThrow("installed source checksum mismatch");
    expect(f.plugins.installPackage).toHaveBeenCalledOnce();
  });
});
