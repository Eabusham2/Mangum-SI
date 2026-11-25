import type { StudioSettingsService, StudioSettingsOperation, StudioSettingsContext } from "./studioSettingsService";
import type { AppSettingsStore } from "./appSettingsStore";
import type { BrainRepository } from "./brainRepository";
import type { BrainService } from "./brainService";
import type { ToolExecutor } from "./toolExecutor";
import type { UserQuestionService } from "./userQuestions";
import type { InstanceVoiceService } from "./voiceService";
import type { UserProfileService } from "./userProfileService";
import type { LinkedObsidianVaultService } from "./linkedObsidianVault";
import type { ProcessMemoryService } from "./processMemoryService";
import type { ImaginationCaptureService } from "./imaginationCapture";
import type { BackgroundRuntimeController } from "./backgroundRuntimeController";
import type { ExternalAdviceConfigureInput, ExternalAdviceSettings } from "../shared/externalAdvice";
import { checkedAppSettingsPatch, type AppSettingsPatch } from "../shared/appSettings";
import { dictationPreferencesSchema } from "../shared/dictation";
import { MODEL_PROVIDERS } from "../shared/modelProviders";
import type { UserProfileSaveRequest } from "../shared/userProfile";
import type { InstanceVoiceSettings } from "../shared/voiceRouting";
import { isDeepStrictEqual } from "node:util";
import { validateExternalAdviceConfiguration } from "./externalAdviceService";
import type { PluginService } from "./pluginService";

export interface CommonSettingsServices {
  interface: Pick<AppSettingsStore, "get" | "update">;
  repository: Pick<BrainRepository, "toolPermissionSnapshot">;
  service: Pick<BrainService, "listToolPermissions" | "setToolPermission" | "describeTools">;
  tools: Pick<ToolExecutor, "preferences" | "setPreferences">;
  questions: Pick<UserQuestionService, "preferences" | "setPreferences">;
  voice: Pick<InstanceVoiceService, "preferences" | "update">;
  profile?: Pick<UserProfileService, "get" | "save" | "clear">;
  vault?: Pick<LinkedObsidianVaultService, "status" | "setEnabled" | "setAutoSync" | "unlink">;
  processMemory?: Pick<ProcessMemoryService, "preferences" | "update">;
  capture?: Pick<ImaginationCaptureService, "settingsSnapshot" | "settings">;
  advice?: { settings(brainId: string): Promise<ExternalAdviceSettings>;
    configure(brainId: string, input: ExternalAdviceConfigureInput, guard: () => Promise<void>): Promise<ExternalAdviceSettings> };
  background?(): BackgroundRuntimeController | undefined;
  plugins?: Pick<PluginService, "list" | "package">;
}
const bool = { type: "boolean" }, integer = { type: "integer", minimum: 0 }, text = { type: "string", minLength: 1 };
const object = (properties: Record<string, unknown> = {}, required: string[] = Object.keys(properties)): Record<string, unknown> =>
  ({ type: "object", properties, required, additionalProperties: false });
const profileFields = object(Object.fromEntries(["fullName", "preferredHandle", "preferredName", "birthday", "gender", "notes"].map(key => [key, { type: "string" }])), []);
const questionPreferences = object({ timeoutEnabled: bool, timeoutSeconds: integer });
const voicePreferences = object({ schemaVersion: { const: 1 }, input: { enum: ["auto", "platform", "native"] },
  output: { enum: ["auto", "platform", "native"] }, deliveryMode: { enum: ["live", "buffered"] }, pace: { enum: ["slow", "normal", "fast"] } });
const interfacePatch = object({ appearance: object({ schemaVersion: { const: 1 }, mode: { enum: ["system", "light", "dark"] },
  palette: { enum: ["violet", "graphite", "spectrum", "aqua"] }, layout: { enum: ["standard", "classic", "expressive", "glass"] } }, []),
  workspace: object({ arrangement: { enum: ["split", "focus", "stacked", "mixed"] }, notificationsEnabled: bool,
    profiles: { type: "array", items: { type: "object" } } }, []),
  pluginTheme: { anyOf: [{ type: "null" }, object({ schemaVersion: { const: 1 }, pluginId: text,
    contentSha256: { type: "string", pattern: "^[a-f0-9]{64}$" }, themeId: text })] },
  dictation: dictationPreferencesSchema() }, []);
function expected(current: unknown, wanted: unknown, label: string): void {
  if (!isDeepStrictEqual(current, wanted)) throw new Error(`${label} changed; inspect the current setting before applying it.`);
}

/** These are the same saved services used by the existing interface. No raw
 * credential reader, arbitrary IPC or filesystem mutation is exposed. */
export function registerCommonSettingsOperations(registry: StudioSettingsService, services: CommonSettingsServices): void {
  const add = (operation: StudioSettingsOperation) => registry.register(operation);
  const read = (id: string, label: string, execute: StudioSettingsOperation["execute"], scope: StudioSettingsOperation["scope"] = "brain") =>
    add({ id, label, scope, mutates: false, inputSchema: object(), execute });
  const write = (id: string, label: string, inputSchema: Record<string, unknown>, prepare: NonNullable<StudioSettingsOperation["prepare"]>,
    execute: StudioSettingsOperation["execute"], requiresHumanReview = false, scope: StudioSettingsOperation["scope"] = "brain") =>
    add({ id, label, inputSchema, prepare, execute, requiresHumanReview, scope, mutates: true });

  read("interface.get", "Read interface settings", () => services.interface.get(), "installation");
  write("interface.update", "Update interface settings", object({ expectedRevision: integer, patch: interfacePatch }),
    async (_context, args) => {
      const choice = checkedAppSettingsPatch(args.patch).pluginTheme;
      if (choice) {
        const entry = (await services.plugins?.list())?.find(value => value.pluginId === choice.pluginId && value.enabled && value.activeContentSha256 === choice.contentSha256);
        if (!entry || !(await services.plugins!.package(choice.pluginId, choice.contentSha256)).manifest.themes.some(theme => theme.id === choice.themeId))
          throw new Error("Choose an actual theme from an enabled installed package; no package was enabled or started.");
      }
      const current = await services.interface.get();
      if (!current.initialized) throw new Error("Open the interface once to migrate its existing preferences before model changes. No saved choices were replaced.");
      expected(current.revision, args.expectedRevision, "Interface settings"); return current;
    },
    (context, args) => services.interface.update({ expectedRevision: args.expectedRevision as number, patch: args.patch as AppSettingsPatch,
      requestId: context.requestId }, context.requireCurrent), false, "installation");

  read("tool-policy.list", "Read tool permissions", async context => ({ revision: (await services.repository.toolPermissionSnapshot(context.brainId)).revision,
    permissions: await services.service.listToolPermissions(context.brainId) }));
  write("tool-policy.set", "Change tool permission", object({ toolId: text, level: { enum: ["off", "ask", "auto", "full"] }, expectedRevision: integer }),
    async (context, args) => {
      const snapshot = await services.repository.toolPermissionSnapshot(context.brainId);
      expected(snapshot.revision, args.expectedRevision, "Tool permissions");
      const tool = (await services.service.describeTools(context.brainId)).tools.find(value => value.id === args.toolId && value.source !== "unregistered");
      if (!tool) throw new Error("Only a currently registered tool may be configured; this cannot pre-grant a future capability.");
      return { revision: snapshot.revision, tool: snapshot.records.find(value => value.toolId === args.toolId) ?? { toolId: args.toolId, level: "off" },
        requestedLevel: args.level, persistentAccessChange: true };
    }, async (context, args) => ({ permissions: await services.service.setToolPermission(context.brainId, String(args.toolId),
      args.level as "off" | "ask" | "auto" | "full", context.requestId, args.expectedRevision as number), grantsChanged: true }), true);

  read("tool-preferences.get", "Read approval settings", async () => services.tools.preferences(), "installation");
  write("tool-preferences.update", "Change approval timeout", object({ expectedApprovalTimeoutSeconds: integer, approvalTimeoutSeconds: integer }),
    async (_context, args) => { const current = services.tools.preferences(); expected(current.approvalTimeoutSeconds, args.expectedApprovalTimeoutSeconds, "Approval timeout"); return current; },
    (context, args) => services.tools.setPreferences({ approvalTimeoutSeconds: args.approvalTimeoutSeconds as number },
      { expectedApprovalTimeoutSeconds: args.expectedApprovalTimeoutSeconds as number, assertCurrent: context.requireCurrent }), true, "installation");

  read("questions.get", "Read question timeout", context => services.questions.preferences(context.brainId));
  write("questions.update", "Update question timeout", object({ expected: questionPreferences, value: questionPreferences }),
    async (context, args) => { const current = await services.questions.preferences(context.brainId); expected(current, args.expected, "Question timeout"); return current; },
    (context, args) => services.questions.setPreferences({ brainId: context.brainId, ...(args.value as { timeoutEnabled: boolean; timeoutSeconds: number }) },
      { expected: args.expected as { timeoutEnabled: boolean; timeoutSeconds: number }, assertCurrent: context.requireCurrent }));

  read("voice.get", "Read voice settings", context => services.voice.preferences(context.brainId));
  write("voice.update", "Update voice settings", object({ expectedRevision: integer, preferences: voicePreferences }),
    async (context, args) => { const current = await services.voice.preferences(context.brainId); expected(current.revision, args.expectedRevision, "Voice settings"); return { revision: current.revision, preferences: current.preferences }; },
    (context, args) => services.voice.update({ brainId: context.brainId, expectedRevision: args.expectedRevision as number,
      preferences: args.preferences as InstanceVoiceSettings }));

  if (services.profile) {
    const profile = services.profile;
    read("profile.get", "Read saved personalization", () => profile.get(), "installation");
    write("profile.save", "Save personalization details", object({ expectedRevision: integer, fields: profileFields,
      attachmentIds: { type: "array", items: text } }, ["expectedRevision", "fields"]),
      async (_context, args) => { const current = await profile.get(); expected(current.revision, args.expectedRevision, "Personalization"); return current; },
      (_context, args) => profile.save(args as unknown as UserProfileSaveRequest), true, "installation");
    write("profile.clear", "Clear saved personalization", object({ expectedRevision: integer }),
      async (_context, args) => { const current = await profile.get(); expected(current.revision, args.expectedRevision, "Personalization"); return current; },
      (_context, args) => profile.clear({ expectedRevision: args.expectedRevision as number }), true, "installation");
  }
  if (services.vault) {
    const vault = services.vault;
    read("vault.get", "Read linked-vault settings", context => vault.status(context.brainId));
    write("vault.access", "Change this brain's live vault access", object({ enabled: bool, expectedRevision: integer }),
      async (context, args) => { const current = await vault.status(context.brainId); expected(current.revision, args.expectedRevision, "Vault settings"); return current; },
      (context, args) => vault.setEnabled(context.brainId, args.enabled as boolean,
        { expectedRevision: args.expectedRevision as number, assertCurrent: context.requireCurrent }), true);
    write("vault.auto-sync", "Change vault auto-sync", object({ enabled: bool, expectedRevision: integer }),
      async (_context, args) => { const current = await vault.status(); expected(current.revision, args.expectedRevision, "Vault settings"); return current; },
      (context, args) => vault.setAutoSync(args.enabled as boolean,
        { expectedRevision: args.expectedRevision as number, assertCurrent: context.requireCurrent }), true, "installation");
    write("vault.unlink", "Unlink Obsidian vault", object({ expectedRevision: integer }),
      async (_context, args) => { const current = await vault.status(); expected(current.revision, args.expectedRevision, "Vault settings"); return current; },
      (context, args) => vault.unlink({ expectedRevision: args.expectedRevision as number, assertCurrent: context.requireCurrent }), true, "installation");
  }
  if (services.processMemory) {
    const memory = services.processMemory;
    read("process-memory.get", "Read DMA settings", context => memory.preferences(context.brainId));
    write("process-memory.update", "Change DMA access setting", object({ enabled: bool, expectedRevision: integer }),
      async (context, args) => { const current = await memory.preferences(context.brainId); expected(current.revision, args.expectedRevision, "DMA settings"); return current; },
      (context, args) => memory.update({ brainId: context.brainId, enabled: args.enabled as boolean, expectedRevision: args.expectedRevision as number }), true);
  }
  if (services.capture) {
    const capture = services.capture;
    read("capture.get", "Read imagination recording settings", context => capture.settingsSnapshot(context.brainId));
    write("capture.update", "Change imagination recording settings", object({ expectedRevision: integer, bufferSeconds: { type: "number", minimum: 0 }, alwaysSave: bool }),
      async (context, args) => { const current = await capture.settingsSnapshot(context.brainId); expected(current.revision, args.expectedRevision, "Recording settings"); return current; },
      async (context, args) => (await capture.settings({ brainId: context.brainId, expectedRevision: args.expectedRevision as number,
        bufferSeconds: args.bufferSeconds as number, alwaysSave: args.alwaysSave as boolean })).settings, true);
  }
  if (services.advice) {
    const advice = services.advice;
    read("advice.get", "Read app-wide model connections", context => advice.settings(context.brainId), "installation");
    const configuration = object({ enabled: bool, provider: { enum: MODEL_PROVIDERS.map(provider => provider.id) },
      model: { type: "string" }, endpoint: { type: "string" }, maxOutputTokens: { type: "integer", minimum: 1, maximum: 65536 },
      cliExecutable: { type: "string" }, localResidentBytes: { type: "integer", minimum: 0 },
      context: object({ includeTask: bool, includeActivity: bool, maxCharacters: integer }) }, ["enabled", "provider", "model", "maxOutputTokens", "context"]);
    write("advice.update", "Change app-wide model connections", object({ expectedRevision: integer, channel: { enum: ["assistant", "reviewer"] }, configuration }),
      async (context, args) => { validateExternalAdviceConfiguration(args.configuration as unknown as ExternalAdviceConfigureInput["configuration"]);
        const current = await advice.settings(context.brainId); expected(current.revision, args.expectedRevision, "Helper settings"); return current; },
      (context, args) => advice.configure(context.brainId, args as unknown as ExternalAdviceConfigureInput, context.requireCurrent), true, "installation");
  }
  if (services.background) {
    const controller = () => { const current = services.background!(); if (!current) throw new Error("Background settings are not ready."); return current; };
    read("background.get", "Read background activity preference", async () => ({ keepActiveAfterWindowClose: controller().snapshot().keepActiveAfterWindowClose }), "installation");
    write("background.update", "Change background activity preference", object({ enabled: bool, expectedEnabled: bool }),
      async (_context, args) => { const current = { keepActiveAfterWindowClose: controller().snapshot().keepActiveAfterWindowClose };
        expected(current.keepActiveAfterWindowClose, args.expectedEnabled, "Background activity"); return current; },
      async (context, args) => { const current = controller(); await current.setKeepActive(args.enabled as boolean,
        { expectedEnabled: args.expectedEnabled as boolean, assertCurrent: context.requireCurrent });
        return { keepActiveAfterWindowClose: current.snapshot().keepActiveAfterWindowClose }; }, true, "installation");
  }
}
