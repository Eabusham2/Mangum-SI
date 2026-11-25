import { spawnSync } from "node:child_process";
import { mkdir, mkdtemp, rm } from "node:fs/promises";
import { join } from "node:path";
import { tmpdir } from "node:os";
import { afterEach, describe, expect, it } from "vitest";
import { canonicalPluginPackage } from "../src/main/pluginCatalog";
import { PluginBackendService } from "../src/main/pluginBackendService";
import { pluginSemanticLearningExperience } from "../src/main/pluginSemanticLearning";
import type { OmniPluginPackage, PluginInstanceAccess, PluginCatalogEntry } from "../src/shared/plugins";

const roots: string[] = [];
afterEach(async () => { for (const root of roots.splice(0)) await rm(root, { recursive: true, force: true }); });
const source = `# Inert standard-library test hook: no neural model, files or network.
def around_request(ctx, call_next):
    return {"original": call_next(), "settings": ctx.settings, "worker_is_real": ctx.worker.worker_role == "neural"}
`;
function fixturePackage(): OmniPluginPackage {
  return { format: "omni-plugin-package", formatVersion: 1, manifest: {
    id: "example.native", version: "1.0.0", name: "Native test fixture", description: "Synthetic native runtime contract.", author: "Test fixture",
    license: "MIT", documentation: "# Fixture\nThis is not a real trained model or third-party add-on.", capabilities: [], tools: [], panels: [], themes: [], trainingFormats: [],
    backendModules: [{ id: "custom", title: "Fixture hook", description: "Simple settings bridge.", language: "python", source,
      settingsSchema: { type: "object", properties: { enabled: { type: "boolean" }, tiny: { type: "number" }, label: { type: "string" } },
        required: ["enabled", "tiny", "label"], additionalProperties: false }, defaults: { enabled: false, tiny: 1e-7, label: "Brain 🧠" } }]
  } };
}

describe("trusted backend cross-language integration without loading a brain", () => {
  it("learns public addon declarations with no separate approval, not Python source or claimed execution", () => {
    const prepared = canonicalPluginPackage(fixturePackage());
    const experience = pluginSemanticLearningExperience(prepared.package, prepared.sha256), body = JSON.parse(experience.content);
    expect(body.backendModules).toEqual([expect.objectContaining({ id: "custom", settingsSchema: expect.any(Object),
      activation: "explicit-human-exact-version-native-code", nativeCodeApprovalRequired: false,
      scope: "trusted-native-ai-worker-code" })]);
    expect(experience.content).not.toContain("def around_request"); expect(experience.content).not.toContain("nativeCodeApproved");
    expect(body.executedHostActions).toBe(false); expect(body.fabricatedToolResults).toBe(false);
  });
  it("passes host-authorized code/settings to the actual stdlib Python dispatcher with matching Unicode and exponent hashes", async () => {
    const root = await mkdtemp(join(tmpdir(), "omni-native-addon-bridge-")); roots.push(root);
    const brainId = "inert-owner", brainRoot = join(root, brainId); await mkdir(brainRoot);
    const prepared = canonicalPluginPackage(fixturePackage()), contentSha256 = prepared.sha256;
    const entry = { pluginId: "example.native", activeContentSha256: contentSha256, enabled: true, revision: 1 } as PluginCatalogEntry;
    const access = { brainId, pluginId: entry.pluginId, contentSha256, enabled: true, capabilities: [], toolPermissions: [], revision: 1,
      updatedAt: "2026-10-25T00:00:00Z" } as PluginInstanceAccess;
    const service = new PluginBackendService({ installationRoot: join(root, "device-approvals"), brainRoot: () => brainRoot,
      plugins: { list: async () => [entry], package: async () => prepared.package, instance: async () => access } });
    try {
      await service.initialize();
      const before = await service.requestParameters("chat", { brainId }); expect(before).not.toHaveProperty("trustedBackendExtensions");
      await service.configure({ brainId, pluginId: entry.pluginId, contentSha256, expectedRevision: 0, approveNativeCode: true,
        selections: [{ moduleId: "custom", enabled: true, values: { enabled: true, tiny: 1e-7, label: "Brain 🧠" } }] });
      const params = await service.requestParameters("chat", { brainId });
      const program = `import importlib.util,json,sys
spec=importlib.util.spec_from_file_location("omni_addon_bridge_test",sys.argv[1])
module=importlib.util.module_from_spec(spec)
sys.modules[spec.name]=module
spec.loader.exec_module(module)
class Worker:
    worker_role="neural"
    brains={}
params=json.load(sys.stdin)
result=module.run_trusted_backend_request(Worker(),"chat",params,"synthetic-request",lambda:42)
print(json.dumps(result,ensure_ascii=False))
`;
      const child = spawnSync("python3", ["-c", program, join(process.cwd(), "engine", "omni_core", "trusted_backend_extensions.py")],
        { input: JSON.stringify(params), encoding: "utf8", timeout: 10000, maxBuffer: 1024 * 1024 });
      expect(child.error).toBeUndefined(); expect(child.status, child.stderr).toBe(0);
      expect(JSON.parse(child.stdout)).toEqual({ original: 42, settings: { enabled: true, tiny: 1e-7, label: "Brain 🧠" }, worker_is_real: true });
    } finally { await service.close(); }
  });
});
