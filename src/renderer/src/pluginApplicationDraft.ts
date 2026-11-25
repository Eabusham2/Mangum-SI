import type { OmniPluginPackage } from "../../shared/plugins";
import type { PluginApplicationModuleDefinition } from "../../shared/pluginApplication";

export const APPLICATION_STARTERS = [
  { id: "custom", title: "Custom app module" },
  { id: "inference", title: "Cloud / inference hook" },
  { id: "window", title: "Window / UI hook" }
] as const;
export type ApplicationStarter = typeof APPLICATION_STARTERS[number]["id"];

export function checkApplicationDraftModules(value: unknown): void {
  if (value === undefined) return;
  if (!Array.isArray(value) || value.some(module => !module || typeof module !== "object" || Array.isArray(module)
      || ["id", "title", "description", "source"].some(key => typeof module[key] !== "string") || module.language !== "javascript"
      || ["settingsSchema", "defaults"].some(key => module[key] !== undefined && (!module[key] || typeof module[key] !== "object" || Array.isArray(module[key])))))
    throw new Error("Application modules need named JavaScript source and optional settings/schema objects.");
}

export function addApplicationStarter(packageValue: OmniPluginPackage, kind: ApplicationStarter) {
  const modules = packageValue.manifest.applicationModules ?? [], used = new Set(modules.map(module => module.id));
  let id: string = kind, number = 2;
  while (used.has(id)) id = `${kind}-${number++}`;
  const source = kind === "inference" ? `module.exports.activate = (ctx) => {
  const engine = ctx.services.engine;
  ctx.wrap(engine, "request", original => function(method, params, ...rest) {
    // Implement your own cloud/runtime routing here. This pass-through does
    // not contact a provider or replace the existing inference behavior.
    return Reflect.apply(original, this, [method, params, ...rest]);
  });
};
module.exports.invoke = (ctx, action, args) => ({ action, settings: ctx.settings });
` : kind === "window" ? `module.exports.activate = (ctx) => {
  ctx.onWindow(window => {
    const loaded = () => {
      // Full trusted window access: add DOM, CSS, menus, or your own bridge.
      // Verify the window URL before injecting into a particular surface.
    };
    window.webContents.on("did-finish-load", loaded);
    ctx.onCleanup(() => window.webContents.removeListener("did-finish-load", loaded));
  });
};
` : `module.exports.activate = (ctx) => {
  // Full Node/Electron access, plus the actual ctx.services objects.
  // Use ctx.patch, ctx.wrap, ctx.on and ctx.onCleanup for reversible hooks.
  return () => { /* Stop your own background work here. */ };
};
module.exports.invoke = (ctx, action, args) => ({ action, args });
`;
  const module: PluginApplicationModuleDefinition = { id, title: APPLICATION_STARTERS.find(item => item.id === kind)!.title,
    description: "Trusted installation-wide code with full Node, Electron and app-service access.", language: "javascript", source,
    settingsSchema: { type: "object", properties: {}, additionalProperties: true }, defaults: {} };
  return { moduleId: id, packageValue: { ...packageValue, manifest: { ...packageValue.manifest, applicationModules: [...modules, module] } } };
}

export function replaceApplicationModule(packageValue: OmniPluginPackage, id: string, module: PluginApplicationModuleDefinition): OmniPluginPackage {
  if (!packageValue.manifest.applicationModules?.some(item => item.id === id)) throw new Error("The selected application module changed.");
  return { ...packageValue, manifest: { ...packageValue.manifest,
    applicationModules: packageValue.manifest.applicationModules.map(item => item.id === id ? module : item) } };
}
export function removeApplicationModule(packageValue: OmniPluginPackage, id: string): OmniPluginPackage {
  return { ...packageValue, manifest: { ...packageValue.manifest,
    applicationModules: packageValue.manifest.applicationModules?.filter(item => item.id !== id) } };
}
