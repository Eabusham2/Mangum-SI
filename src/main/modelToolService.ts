import { createHash } from "node:crypto";
import { stat } from "node:fs/promises";
import { join } from "node:path";
import type { PluginService } from "./pluginService";
import { canonicalPluginPackage } from "./pluginCatalog";
import type { PluginRuntimeService } from "./pluginRuntimeService";
import { runtimeHash, runtimeJson } from "./pluginRuntimeValidation";
import { pluginToolId, type OmniPluginPackage, type PluginCatalogEntry, type PluginInstanceAccess,
  type PluginInstanceAccessRequest } from "../shared/plugins";
import type { PluginRuntimeSession } from "../shared/pluginRuntime";
import type { ModelToolReview } from "../shared/modelToolAuthoring";
import type { ToolPermissionRecord } from "../shared/types";

export interface ModelToolServiceOptions {
  plugins: PluginService;
  runtime: Pick<PluginRuntimeService, "activate" | "list" | "stop" | "hasTool" | "describeTool">;
  brainRoot(brainId: string): string | Promise<string>;
  checkResources(brainId: string, bytes: number, purpose: string): Promise<void>;
  reserveWrite(directory: string, bytes: number): Promise<void>;
  permissions(brainId: string): Promise<ToolPermissionRecord[]>;
  ensurePermission(brainId: string, toolId: string, level: "ask", requestId: string, label: string): Promise<unknown>;
}

/** An installed/started prefix is an actual outcome, not a cancelled no-op. */
export class ModelToolPublicationError extends Error {
  constructor(message: string, readonly output: unknown) { super(message); this.name = "ModelToolPublicationError"; }
}

type Review = ModelToolReview & { catalogRevision?: number; instanceRevision?: number };
const hash = (value: string): string => createHash("sha256").update(value).digest("hex");
function ownerId(value: string): string {
  if (!/^[a-zA-Z0-9][a-zA-Z0-9._-]{0,127}$/.test(value)) throw new Error("Invalid model-tool brain identity.");
  return value;
}
function argsObject(value: unknown, keys: string[]): Record<string, unknown> {
  if (!value || typeof value !== "object" || Array.isArray(value) || Object.keys(value).some(key => !keys.includes(key)))
    throw new Error("Model tool arguments contain unsupported fields.");
  return value as Record<string, unknown>;
}

/** Exact-source model additions reuse the ordinary package/runtime system.
 * Main's ToolExecutor owns human approval. No approval token or new underlying
 * host grant is accepted from package JSON or synthesized here.
 */
export class ModelToolService {
  private readonly queues = new Map<string, Promise<void>>();
  constructor(private readonly options: ModelToolServiceOptions) {}

  private canonical(brainId: string, args: Record<string, unknown>) {
    argsObject(args, ["package"]);
    const requested = canonicalPluginPackage(args.package);
    const seed = { ...requested.package, manifest: { ...requested.package.manifest, id: "", version: "1.0.0" } };
    delete seed.parentSha256;
    const pluginId = `model-${hash(`${ownerId(brainId)}\0${runtimeJson(seed)}`).slice(0, 20)}`;
    const value = { ...requested.package, manifest: { ...requested.package.manifest, id: pluginId, version: "1.0.0" } };
    delete value.parentSha256;
    return canonicalPluginPackage(value);
  }

  private review(brainId: string, value: OmniPluginPackage, contentSha256: string, action: "create" | "activate"): Review {
    const manifest = value.manifest;
    return { kind: action === "create" ? "model-tool-addition" : "model-tool-activation", brainId,
      pluginId: manifest.id, contentSha256, name: manifest.name, package: structuredClone(value),
      tools: manifest.tools.map(tool => ({ id: pluginToolId(manifest.id, tool.id), label: tool.title,
        actions: tool.actions.map(action => action.id) })), capabilities: structuredClone(manifest.capabilities),
      runtimeModules: (manifest.runtimeModules ?? []).map(module => ({ id: module.id, label: module.title, dynamicTools: module.dynamicTools })),
      privilegedModules: [...(manifest.backendModules ?? []).map(module => ({ kind: "backend" as const, id: module.id, label: module.title })),
        ...(manifest.applicationModules ?? []).map(module => ({ kind: "application" as const, id: module.id, label: module.title }))],
      activationStartsCode: !!manifest.runtimeModules?.length };
  }

  /** create review depends ONLY on immutable operands, never its own writes. */
  async prepare(brainId: string, args: Record<string, unknown>, action: "create" | "activate" = "create"): Promise<Review> {
    ownerId(brainId);
    if (action === "create") {
      const input = JSON.stringify(argsObject(args, ["package"]).package);
      if (input === undefined) throw new Error("A complete plugin package is required.");
      const rawBytes = Buffer.byteLength(input);
      await this.options.checkResources(brainId, rawBytes * 8 + 65536, "review model-authored package input");
      const prepared = this.canonical(brainId, args);
      await this.options.checkResources(brainId, Buffer.byteLength(prepared.json) * 8 + 65536, "review exact model-authored package");
      return this.review(brainId, prepared.package, prepared.sha256, action);
    }
    const selected = await this.selected(brainId, args, true);
    return { ...this.review(brainId, selected.package, selected.hash, action),
      catalogRevision: selected.entry.revision, instanceRevision: selected.access!.revision };
  }

  private async selected(brainId: string, args: Record<string, unknown>, requireEnabled: boolean, allowInactive = false,
    check: () => Promise<void> = async () => undefined) {
    argsObject(args, ["pluginId", "contentSha256"]);
    const pluginId = args.pluginId, contentSha256 = args.contentSha256;
    if (typeof pluginId !== "string" || typeof contentSha256 !== "string" || !/^[a-f0-9]{64}$/.test(contentSha256))
      throw new Error("Select the exact model-authored plugin ID and immutable content hash.");
    const catalog = this.options.plugins.catalog;
    if (!await catalog.ownsModelTool(brainId, pluginId, contentSha256)) throw new Error("This brain does not own that exact model-authored package.");
    await check();
    const entry = (await this.options.plugins.list()).find(value => value.pluginId === pluginId);
    await check();
    if (!entry || !allowInactive && entry.activeContentSha256 !== contentSha256) throw new Error("The model-authored package has a different active user edit; no version was replaced.");
    const access = await catalog.instance(brainId, pluginId);
    await check();
    if (requireEnabled && (!entry.enabled || !access?.enabled || access.contentSha256 !== contentSha256))
      throw new Error("The reviewed package and instance access must already be enabled; model activation does not change user selections.");
    const info = await stat(join(catalog.root, "blobs", `${contentSha256}.json`)); await check();
    await this.options.checkResources(brainId, info.size * 8 + 65536, "read exact model-authored immutable package"); await check();
    const value = await this.options.plugins.package(pluginId, contentSha256);
    await check();
    const prepared = canonicalPluginPackage(value);
    if (prepared.sha256 !== contentSha256 || value.manifest.version !== "1.0.0") throw new Error("Model-authored immutable package identity changed.");
    return { entry, access, package: value, hash: contentSha256 };
  }

  private async current(signal: AbortSignal, requireCurrent: () => Promise<void>): Promise<void> {
    signal.throwIfAborted(); await requireCurrent(); signal.throwIfAborted();
  }

  async execute(brainId: string, action: string, args: Record<string, unknown>, requestId: string,
    signal: AbortSignal, requireCurrent: () => Promise<void>): Promise<unknown> {
    ownerId(brainId);
    if (!["create", "activate", "list"].includes(action)) throw new Error("Unknown model tool operation.");
    await this.current(signal, requireCurrent);
    const prior = this.queues.get(brainId) ?? Promise.resolve();
    const operation = prior.catch(() => undefined).then(async () => {
      await this.current(signal, requireCurrent);
      await this.options.brainRoot(brainId); await this.current(signal, requireCurrent);
      if (action === "list") {
        argsObject(args, []);
        return this.list(brainId, signal, requireCurrent);
      }
      return this.publish(brainId, action, args, requestId, signal, requireCurrent);
    });
    const tail = operation.then(() => undefined, () => undefined);
    this.queues.set(brainId, tail);
    try { return await operation; } finally { if (this.queues.get(brainId) === tail) this.queues.delete(brainId); }
  }

  private async publish(brainId: string, action: string, args: Record<string, unknown>, requestId: string,
    signal: AbortSignal, requireCurrent: () => Promise<void>): Promise<unknown> {
    const plugins = this.options.plugins, catalog = plugins.catalog;
    let review = await this.prepare(brainId, args, action as "create" | "activate");
    await this.current(signal, requireCurrent);
    let entry: PluginCatalogEntry | undefined, access: PluginInstanceAccess | null = null;
    let installed = false, enabledHere = false, createdAccess = false;
    let installAttempted = false;
    const started: PluginRuntimeSession[] = [];
    try {
      const bytes = Buffer.byteLength(JSON.stringify(review.package));
      await this.options.checkResources(brainId, bytes * 8 + 65536, "publish exact model-authored package");
      await this.current(signal, requireCurrent);
      if (action === "create") {
        await this.options.reserveWrite(catalog.root, bytes + 65536); await this.current(signal, requireCurrent);
        installAttempted = true;
        const result = await plugins.installModelTool(brainId, review.package, "Human-approved model addition");
        entry = result.entry; installed = result.installed;
        await this.current(signal, requireCurrent);
        if (result.contentSha256 !== review.contentSha256 || entry.activeContentSha256 !== review.contentSha256)
          throw new Error("Model addition was superseded before publication.");
        access = await catalog.instance(brainId, review.pluginId); await this.current(signal, requireCurrent);
        if (access) return this.summary(brainId, review, installed, signal, requireCurrent); // Never re-enable/reset a prior user choice.
        if (!entry.enabled) {
          entry = await plugins.setEnabled(review.pluginId, true, review.contentSha256, entry.revision);
          enabledHere = true; await this.current(signal, requireCurrent);
        }
        for (const tool of review.tools) {
          await this.options.ensurePermission(brainId, tool.id, "ask", `model-tool-${hash(`${requestId}\0${tool.id}`).slice(0, 48)}`, tool.label);
          await this.current(signal, requireCurrent);
        }
        const levels = new Map((await this.options.permissions(brainId)).map(row => [row.toolId, row.level]));
        await this.current(signal, requireCurrent);
        const request: PluginInstanceAccessRequest = { brainId, pluginId: review.pluginId, contentSha256: review.contentSha256,
          enabled: true, capabilities: review.capabilities.map(capability => ({ toolId: capability.toolId, actions: capability.actions, enabled: true })),
          toolPermissions: review.tools.map(tool => ({ toolId: tool.id, level: levels.get(tool.id) ?? "off" })), requestId };
        access = await plugins.setModelToolInstanceAccess(request, { catalogRevision: entry.revision, instanceRevision: null });
        createdAccess = true; await this.current(signal, requireCurrent);
      } else {
        const selected = await this.selected(brainId, args, true, false, () => this.current(signal, requireCurrent));
        entry = selected.entry; access = selected.access;
        if (entry.revision !== review.catalogRevision || access!.revision !== review.instanceRevision)
          throw new Error("Model tool activation lost its reviewed catalog or instance revision.");
        await this.current(signal, requireCurrent);
      }
      const before = await this.sessions(brainId, signal, requireCurrent); await this.current(signal, requireCurrent);
      const priorSessions = new Set(before.map(session => session.sessionId));
      for (const module of review.runtimeModules) {
        const selected = await this.selected(brainId, { pluginId: review.pluginId, contentSha256: review.contentSha256 }, true,
          false, () => this.current(signal, requireCurrent));
        if (selected.entry.revision !== entry!.revision || selected.access!.revision !== access!.revision)
          throw new Error("Model tool activation was superseded by a newer user selection.");
        await this.current(signal, requireCurrent);
        const session = await this.options.runtime.activate({ brainId, pluginId: review.pluginId, contentSha256: review.contentSha256,
          moduleId: module.id, expectedCatalogRevision: entry!.revision, expectedInstanceRevision: access!.revision,
          requestId: `model-tool-${hash(`${requestId}\0${module.id}`).slice(0, 48)}` });
        if (!priorSessions.has(session.sessionId)) started.push(session);
        await this.current(signal, requireCurrent);
      }
      return await this.summary(brainId, review, installed, signal, requireCurrent);
    } catch (error) {
      // Catalog publication can complete before service schema notification
      // fails. Reconcile the private ownership marker, never a source label or
      // guessed namespace, before reporting a cancelled/no-effect outcome.
      if (!entry && installAttempted) {
        try {
          if (await catalog.ownsModelTool(brainId, review.pluginId, review.contentSha256)) {
            entry = (await plugins.list()).find(value => value.pluginId === review.pluginId);
            installed = true;
          }
        } catch { /* Publication receipt below reports the acknowledged prefix only. */ }
      }
      for (const session of started.reverse()) {
        try { await this.options.runtime.stop(brainId, session.sessionId); } catch { /* exact closing custody remains visible in runtime metadata */ }
      }
      let cleanup = "No newer user selection was overwritten.";
      if (createdAccess && entry && access) {
        try {
          await plugins.setModelToolInstanceAccess({ ...access, enabled: false, requestId: `rollback-${hash(requestId).slice(0, 48)}` },
            { catalogRevision: entry.revision, instanceRevision: access.revision });
          cleanup = "The exact newly published instance access was disabled.";
        } catch { cleanup = "A newer selection or pending cleanup was preserved; review current plugin access."; }
      } else if (enabledHere && entry) {
        // A global Off could stomp an explicit selection made in another
        // instance meanwhile. Close only THIS absent instance slot by CAS;
        // the installed immutable package may remain catalog-visible.
        try {
          await plugins.setModelToolInstanceAccess({ brainId, pluginId: review.pluginId, contentSha256: review.contentSha256,
            enabled: false, capabilities: review.capabilities.map(capability => ({ toolId: capability.toolId,
              actions: capability.actions, enabled: false })), toolPermissions: [], requestId: `rollback-${hash(requestId).slice(0, 48)}` },
            { catalogRevision: entry.revision, instanceRevision: null });
          cleanup = "The exact absent instance slot was closed; catalog content remains installed without new instance authority.";
        } catch { cleanup = "A newer package or instance selection or pending cleanup was preserved."; }
      }
      if (!entry && !installed) throw error;
      throw new ModelToolPublicationError(error instanceof Error ? error.message : "Model tool publication stopped.", {
        format: "omni-model-tool-result", version: 1, brainId, action, pluginId: review.pluginId,
        contentSha256: review.contentSha256, installed, complete: false, cleanup,
        privilegedModulesStarted: false, error: error instanceof Error ? error.message : "Publication stopped."
      });
    }
  }

  private async sessions(brainId: string, signal: AbortSignal, requireCurrent: () => Promise<void>): Promise<PluginRuntimeSession[]> {
    const sessions: PluginRuntimeSession[] = []; let afterRowid: number | undefined;
    const cursors = new Set<number>(); let bytes = 0;
    do {
      await this.current(signal, requireCurrent);
      const page = await this.options.runtime.list(brainId, { ...(afterRowid === undefined ? {} : { afterRowid }) });
      await this.current(signal, requireCurrent);
      bytes += Buffer.byteLength(JSON.stringify(page));
      await this.options.checkResources(brainId, bytes * 8 + 65536, "read model tool runtime metadata pages");
      await this.current(signal, requireCurrent);
      if (page.nextRowid !== undefined && cursors.has(page.nextRowid)) throw new Error("Runtime metadata repeated a pagination cursor.");
      if (page.nextRowid !== undefined) cursors.add(page.nextRowid);
      sessions.push(...page.sessions); afterRowid = page.nextRowid;
    } while (afterRowid !== undefined);
    return sessions;
  }

  private async summary(brainId: string, review: Review, installed: boolean, signal: AbortSignal, requireCurrent: () => Promise<void>) {
    const selected = await this.selected(brainId, { pluginId: review.pluginId, contentSha256: review.contentSha256 }, false,
      true, () => this.current(signal, requireCurrent));
    await this.current(signal, requireCurrent);
    const permissions = await this.options.permissions(brainId); await this.current(signal, requireCurrent);
    const sessions = (await this.sessions(brainId, signal, requireCurrent)).filter(session => session.pluginId === review.pluginId && session.contentSha256 === review.contentSha256);
    await this.current(signal, requireCurrent);
    const dynamicByModule = new Map<string, string[]>();
    const dynamic = permissions.filter(row => row.toolId.startsWith("extension.") && this.options.runtime.hasTool(row.toolId)).flatMap(row => {
      const tool = this.options.runtime.describeTool(row.toolId);
      const module = tool && review.runtimeModules.find(module => row.toolId === `extension.${runtimeHash(runtimeJson({
        brainId, pluginId: review.pluginId, moduleId: module.id, contentSha256: review.contentSha256, definition: tool.definition
      }))}`);
      if (!module) return [];
      dynamicByModule.set(module.id, [...(dynamicByModule.get(module.id) ?? []), row.toolId]);
      return [row.toolId];
    });
    const activeSource = selected.entry.activeContentSha256 === review.contentSha256;
    const staticIds = activeSource && selected.entry.enabled && selected.access?.enabled && selected.access.contentSha256 === review.contentSha256
      ? review.tools.map(tool => tool.id) : [];
    const registeredToolIds = [...staticIds, ...dynamic];
    return { format: "omni-model-tool-result", version: 1, brainId, pluginId: review.pluginId, contentSha256: review.contentSha256,
      installed, complete: true, enabled: selected.entry.enabled, instanceEnabled: selected.access?.enabled ?? false,
      activeSource, activeContentSha256: selected.entry.activeContentSha256,
      state: !activeSource ? "superseded-by-user-edit" : !selected.entry.enabled || !selected.access?.enabled ? "disabled"
        : registeredToolIds.length ? "registered" : "installed-without-registered-tools",
      catalogRevision: selected.entry.revision, instanceRevision: selected.access?.revision ?? null,
      registeredToolIds, toolPermissions: permissions.filter(row => registeredToolIds.includes(row.toolId)),
      capabilities: selected.access?.capabilities ?? [],
      runtimeModules: review.runtimeModules.map(module => ({ ...module,
        sessions: sessions.filter(session => session.moduleId === module.id).map(session => ({ sessionId: session.sessionId, state: session.state })),
        registeredToolIds: dynamicByModule.get(module.id) ?? [],
        registration: !module.dynamicTools ? "not-declared" : dynamicByModule.get(module.id)?.length ? "observed" : "pending-or-no-tools-published" })),
      installedFeatures: {
        panels: review.package.manifest.panels.map(panel => ({ id: panel.id, label: panel.title })),
        interactivePanels: (review.package.manifest.interactivePanels ?? []).map(panel => ({ id: panel.id, label: panel.title })),
        themes: review.package.manifest.themes.map(theme => ({ id: theme.id, label: theme.title })),
        trainingFormats: review.package.manifest.trainingFormats.map(format => ({ id: format.id, label: format.title,
          parser: typeof format.parser === "string" ? format.parser : format.parser.kind })),
        trainingModules: (review.package.manifest.trainingModules ?? []).map(module => ({ id: module.id, kind: module.kind })),
        selections: "Existing explicit UI, parser, Main and native-module selections were not changed."
      },
      privilegedModules: (review.privilegedModules ?? []).map(module => ({ ...module, activation: "not-selected-by-this-operation" })),
      privilegedModulesStarted: false, nativeLearningWaited: false };
  }

  private async list(brainId: string, signal: AbortSignal, requireCurrent: () => Promise<void>) {
    const records = await this.options.plugins.catalog.modelTools(brainId); await this.current(signal, requireCurrent);
    const packages = [];
    for (const record of records) {
      const selected = await this.selected(brainId, record, false, true, () => this.current(signal, requireCurrent)); await this.current(signal, requireCurrent);
      const review = this.review(brainId, selected.package, record.contentSha256, "create");
      packages.push(await this.summary(brainId, review, false, signal, requireCurrent));
    }
    return { format: "omni-model-tool-list", version: 1, brainId, packages, metadataOnly: true };
  }
}
