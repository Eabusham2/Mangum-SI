const levels = ["off", "ask", "auto", "full"];
const make = (tag, label) => Object.assign(document.createElement(tag), label ? { textContent: label } : {});
const button = (label, action) => Object.assign(make("button", label), { type: "button", onclick: () => void action() });
const revision = (value) => Number.isSafeInteger(value) && value >= 1;
const id = (value) => typeof value === "string" && /^[A-Za-z0-9][A-Za-z0-9._:-]{0,255}$/.test(value);
const hash = (value) => typeof value === "string" && /^[a-f0-9]{64}$/.test(value);
const incompatible = () => new Error("Studio returned incompatible access settings.");
const validPermission = (row) => row && id(row.toolId) && typeof row.label === "string" && levels.includes(row.level);
const validPlugin = (row) => row && id(row.pluginId) && typeof row.label === "string" && typeof row.version === "string" &&
  hash(row.contentSha256) && typeof row.enabled === "boolean" && revision(row.revision);
const validCredential = (row) => row && id(row.provider) && typeof row.label === "string" &&
  typeof row.configured === "boolean" && Number.isSafeInteger(row.revision) && row.revision >= 0 &&
  (row.canRemove === undefined || typeof row.canRemove === "boolean");
const validAgentFamily = (row) => row && hash(row.policyRevision) && hash(row.configSha256) &&
  typeof row.enabled === "boolean" && revision(row.maximum) && typeof row.branchOverrideEnabled === "boolean" &&
  (row.canConfigure === undefined || typeof row.canConfigure === "boolean");
const rows = (value, check) => Array.isArray(value) && value.every(check);
const validMcpName = (value) => typeof value === "string" && value.length >= 1 && value.length <= 120 &&
  value === value.trim() && !/[\\/\p{C}\p{Zl}\p{Zp}]/u.test(value);
const validMcpNames = (value) => value && Number.isSafeInteger(value.revision) && value.revision >= 0 &&
  rows(value.servers, row => row && typeof row.id === "string" && /^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$/.test(row.id) &&
    validMcpName(row.label) && ["all", "instance"].includes(row.scope) &&
    (row.connected === undefined || typeof row.connected === "boolean") &&
    (row.canRequestReconnect === undefined || typeof row.canRequestReconnect === "boolean")) &&
  new Set(value.servers.map(row => row.id)).size === value.servers.length;
const mcpScope = (scope) => scope === "all" ? "All brains on this Studio installation" : "This brain";
const interfaceChoices = {
  mode: ["Color mode", ["system", "light", "dark"]],
  palette: ["Palette", ["violet", "graphite", "spectrum", "aqua"]],
  layout: ["Visual style", ["standard", "classic", "expressive", "glass"]],
  arrangement: ["Workspace layout", ["split", "focus", "stacked", "mixed"]],
  busyComposerAction: ["Composer button during replies", ["steer", "queue"]]
};
const validStudioInterface = (row) => row && revision(row.revision) && typeof row.notificationsEnabled === "boolean" &&
  Object.entries(interfaceChoices).every(([key, [, choices]]) => choices.includes(row[key]));
const validWait = (value) => Number.isSafeInteger(value) && value >= 1 && value <= 8_640_000_000_000;
const validQuestionTimeout = (row) => row && id(row.revision) && typeof row.timeoutEnabled === "boolean" && validWait(row.timeoutSeconds);
const draftAvailable = (value) => typeof value === "string" && value.length > 0 && value.length <= 4096;
const validConnections = (value) => value && revision(value.revision) &&
  rows(value.providers, row => row && id(row.provider) && typeof row.label === "string" && ["fixed", "public-https"].includes(row.endpointMode)) &&
  rows(value.channels, row => row && ["assistant", "reviewer"].includes(row.channel) && value.providers.some(provider => provider.provider === row.provider) &&
    typeof row.label === "string" && (row.endpoint === null || typeof row.endpoint === "string") && typeof row.model === "string" &&
    typeof row.enabled === "boolean" && Number.isInteger(row.maxOutputTokens));
const channelLabel = (channel) => channel === "assistant" ? "Assistant" : "Reviewer";
const onOff = (value) => value ? "On" : "Off";

function levelPicker(permission) {
  const select = make("select"), label = make("label", permission.label + " (" + permission.toolId + ") ");
  select.replaceChildren(...levels.map(level => new Option(level[0].toUpperCase() + level.slice(1), level)));
  select.value = permission.level;
  label.append(select);
  return { label, select };
}

export function createCompanionAccess({ get, post, context, operation, status }) {
  const open = document.getElementById("review-companion-access"), area = document.getElementById("companion-access");
  const current = (owner) => { const active = context(); return active && owner.revision === active.revision && owner.brainId === active.brainId; };
  const path = (owner) => "/v1/brains/" + encodeURIComponent(owner.brainId) + "/access";
  const identity = (row) => ({ pluginId: row.pluginId, contentSha256: row.contentSha256, catalogRevision: row.revision });
  const validOwner = (reply, owner) => reply && reply.schemaVersion === 1 && reply.brainId === owner.brainId;
  const reset = () => { area.replaceChildren(); area.hidden = true; };

  async function change(owner, change, pluginId) {
    if (!current(owner)) return;
    status("Review this exact change in the Studio window within 45 seconds.");
    const result = await post(path(owner), change);
    if (!current(owner)) return;
    if (!validOwner(result, owner) || !["applied", "declined"].includes(result.state)) throw incompatible();
    const drafting = change.kind === "plugin-draft";
    status(result.state === "declined" ? "Studio declined the change or the review expired." :
      drafting ? "Studio saved the draft. No code was activated." : change.kind === "model-credential"
        ? "Studio saved the provider key. No model was enabled." : change.kind === "model-credential-remove"
          ? "Studio removed the provider key." : change.kind === "model-connection"
          ? "Studio saved the model connection." : change.kind === "google-workspace-sign-in"
            ? "Finish signing in in Studio’s browser. No sign-in details are sent here." : change.kind === "acceleration"
            ? "Studio saved the Acceleration setting." : change.kind === "mcp-connection-reconnect"
              ? "Studio reconnected the selected MCP app." : "Studio applied the approved access change.");
    if (drafting && result.state === "declined") return; // Keep the draft in the editor.
    if (pluginId) await showPlugin(owner, pluginId);
    else await showAccess(owner);
  }

  function requestGoogleWorkspace(owner, { revision }) {
    if (!current(owner) || !window.confirm("Ask Studio to open Google Workspace sign-in in its own browser? " +
      "Signing in can replace the shared Google account on this Studio installation. Studio must approve the request first.")) return;
    return operation(() => change(owner, { kind: "google-workspace-sign-in", revision, confirmed: true }));
  }

  function showMcpRename(owner, settings, row) {
    if (!current(owner)) return;
    const name = Object.assign(make("input"), { value: row.label, maxLength: 120, autocomplete: "off" });
    const field = make("label", "New display name ");
    field.append(name);
    const request = button("Request rename in Studio", () => {
      const label = name.value.trim();
      if (!validMcpName(label) || label === row.label) return;
      return operation(() => change(owner, { kind: "mcp-connection-rename", serverId: row.id, revision: settings.revision, label }));
    });
    request.disabled = true;
    name.oninput = () => { request.disabled = name.value.trim() === row.label || !validMcpName(name.value.trim()); };
    const reconnect = row.canRequestReconnect === true && button("Request reconnect in Studio", () =>
      operation(() => change(owner, { kind: "mcp-connection-reconnect", serverId: row.id, revision: settings.revision })));
    area.replaceChildren(make("legend", "MCP connection: " + row.label),
      make("p", mcpScope(row.scope) + " · " + row.id),
      ...(row.connected === undefined ? [] : [make("p", row.connected ? "Connected for this brain." : "No live connection for this brain.")]),
      ...(reconnect ? [make("p", "Studio can review the exact configured endpoint before reconnecting. This does not sign in or run tools."), reconnect] : []),
      make("p", "Studio reviews the old and new names. This only changes the display name; use plain text without paths, URLs, or credentials."),
      field, request, button("Back to access controls", () => operation(() => showAccess(owner))));
    name.focus();
  }

  function showStudioInterface(owner, settings) {
    if (!current(owner)) return;
    const fields = Object.entries(interfaceChoices).map(([key, [title, choices]]) => {
      const select = make("select"), label = make("label", title + " ");
      select.replaceChildren(...choices.map(choice => new Option(choice[0].toUpperCase() + choice.slice(1), choice)));
      select.value = settings[key];
      label.append(select);
      return { key, select, label };
    });
    const notifications = Object.assign(make("input"), { type: "checkbox", checked: settings.notificationsEnabled });
    const label = make("label", "In-app notifications ");
    label.append(notifications);
    const selection = () => ({ ...Object.fromEntries(fields.map(({ key, select }) => [key, select.value])),
      notificationsEnabled: notifications.checked });
    const request = button("Request save in Studio", () => operation(() =>
      change(owner, { kind: "studio-interface", revision: settings.revision, ...selection() })));
    const update = () => { request.disabled = !Object.entries(selection()).some(([key, value]) => settings[key] !== value); };
    for (const field of fields) field.select.onchange = update;
    notifications.onchange = update;
    update();
    area.replaceChildren(make("legend", "Studio appearance and workspace"),
      make("p", "These preferences apply to Studio, not this companion. The selected plugin theme is unchanged."),
      ...fields.map(field => field.label), label, request,
      button("Back to access controls", () => operation(() => showAccess(owner))));
  }

  function showQuestionTimeout(owner, settings) {
    if (!current(owner)) return;
    const enabled = Object.assign(make("input"), { type: "checkbox", checked: settings.timeoutEnabled });
    const duration = Object.assign(make("input"), { type: "number", min: "1", max: "8640000000000", step: "1",
      inputMode: "numeric", value: String(settings.timeoutSeconds) });
    const switchLabel = make("label", "Use ordinary question timeouts "), timeLabel = make("label", "Wait in seconds ");
    switchLabel.append(enabled); timeLabel.append(duration);
    const changed = () => validWait(duration.valueAsNumber) &&
      (duration.valueAsNumber !== settings.timeoutSeconds || enabled.checked !== settings.timeoutEnabled);
    const request = button("Request save in Studio", () => {
      if (!changed()) return;
      return operation(() => change(owner, { kind: "question-timeout", revision: settings.revision,
        timeoutEnabled: enabled.checked, timeoutSeconds: duration.valueAsNumber }));
    });
    const update = () => { request.disabled = !changed(); };
    enabled.onchange = duration.oninput = update;
    update();
    area.replaceChildren(make("legend", "Ordinary question timeout"),
      make("p", "This can change how eligible pending questions are handled for this brain. Explicit confirmations still require a response in Studio."),
      switchLabel, timeLabel, request, button("Back to access controls", () => operation(() => showAccess(owner))));
  }

  function showDraft(owner, template, plugin) {
    if (!current(owner)) return;
    const editor = make("textarea"), label = make("label", "Plugin package JSON");
    Object.assign(editor, { value: template, rows: 14, spellcheck: false, autocapitalize: "off", autocomplete: "off" });
    editor.className = "companion-plugin-source";
    label.append(editor);
    const request = button("Request save in Studio", () => operation(() => change(owner,
      { kind: "plugin-draft", source: editor.value, target: plugin ? identity(plugin) : null }, plugin?.pluginId)));
    editor.oninput = () => { request.disabled = !editor.value.trim(); };
    area.replaceChildren(make("legend", plugin ? "Draft a new version of " + plugin.label : "Draft a plugin"),
      button("Back to access controls", () => operation(() => plugin ? showPlugin(owner, plugin.pluginId) : showAccess(owner))),
      make("p", (plugin ? "Enter a new version number and supply the complete source; the installed source is not downloaded. " : "Edit the starter or paste a complete package. ") +
        "Use small text packages without credentials. Larger packages, binary parsers, and trusted modules use Studio’s plugin maker. Studio reviews the full source before saving. Nothing is enabled."),
      label, request);
    editor.focus();
  }

  function showCredential(owner, provider) {
    if (!current(owner)) return;
    const input = make("input"), label = make("label", "API key");
    Object.assign(input, { type: "password", maxLength: 8192, autocomplete: "off", spellcheck: false, autocapitalize: "off" });
    label.append(input);
    const submit = button("Request save in Studio", () => operation(async () => {
      if (!current(owner) || !input.value.trim()) return;
      const credential = input.value;
      input.value = "";
      submit.disabled = true;
      await change(owner, { kind: "model-credential", provider: provider.provider, revision: provider.revision, credential });
    }));
    submit.disabled = true;
    input.oninput = () => { submit.disabled = !input.value.trim(); };
    area.replaceChildren(make("legend", provider.configured ? "Replace " + provider.label + " key" : "Save " + provider.label + " key"),
      make("p", "Studio must approve this change. The existing key is never sent here, and saving does not enable a model."),
      label, submit, ...(provider.configured && provider.canRemove ? [button("Request key removal in Studio", () => {
        input.value = "";
        return operation(() => change(owner, { kind: "model-credential-remove", provider: provider.provider, revision: provider.revision }));
      })] : []), button("Back to access controls", () => {
        input.value = ""; return operation(() => showAccess(owner));
      }));
    input.focus();
  }

  function showModelConnection(owner, settings, row) {
    if (!current(owner)) return;
    const field = (label, input) => { const wrapper = make("label", label); wrapper.append(input); return wrapper; };
    const provider = make("select");
    provider.setAttribute("aria-label", "Provider");
    provider.replaceChildren(...settings.providers.map(item => new Option(item.label, item.provider)));
    provider.value = row.provider;
    const model = Object.assign(make("input"), { value: row.model, maxLength: 200, spellcheck: false });
    const endpoint = Object.assign(make("input"), { type: "url", value: row.endpoint ?? "", maxLength: 2048 });
    const endpointField = field("API base URL", endpoint);
    const output = Object.assign(make("input"), { type: "number", min: "1", max: "65536", step: "1", value: String(row.maxOutputTokens) });
    const enabled = Object.assign(make("input"), { type: "checkbox", checked: row.enabled });
    const custom = () => settings.providers.find(item => item.provider === provider.value)?.endpointMode === "public-https";
    const submit = button("Request save in Studio", () => operation(() => change(owner, {
      kind: "model-connection", channel: row.channel, provider: provider.value, revision: settings.revision,
      endpoint: custom() ? endpoint.value.trim() : null, model: model.value.trim(),
      enabled: enabled.checked, maxOutputTokens: output.valueAsNumber
    })));
    const refresh = () => {
      const changed = provider.value !== row.provider || custom() && endpoint.value.trim() !== row.endpoint;
      endpointField.hidden = !custom();
      enabled.disabled = changed;
      if (changed) enabled.checked = false;
      submit.disabled = !output.value || !output.validity.valid || custom() && (!endpoint.value || !endpoint.validity.valid) ||
        enabled.checked && !model.value.trim();
    };
    for (const input of [provider, endpoint, model, enabled, output]) input.oninput = refresh;
    refresh();
    area.replaceChildren(make("legend", channelLabel(row.channel) + " model connection"),
      make("p", "A new provider or URL starts disabled. Set local server addresses, sign-in, and RAM reservations in Studio."),
      field("Provider", provider), endpointField, field("Model ID", model), field("Maximum output tokens", output),
      field("Enabled", enabled), submit,
      button("Back to access controls", () => operation(() => showAccess(owner))));
  }

  function reviewAgentFamily(owner, family, action, preview, choices = {}) {
    if (!current(owner) || !window.confirm(preview + "\n\nStudio must approve this exact change.")) return;
    return operation(() => change(owner, { kind: "agent-family-policy", action, confirmed: true,
      policyRevision: family.policyRevision, configSha256: family.configSha256, ...choices }));
  }

  function showAgentFamily(owner, family) {
    if (!current(owner)) return;
    const check = (caption, checked) => {
      const input = Object.assign(make("input"), { type: "checkbox", checked });
      const label = Object.assign(make("label", caption), { className: "check" });
      label.prepend(input);
      return { input, label };
    };
    const enabled = check("Enable agent forking", family.enabled);
    const override = check("Allow Best Work branch override", family.branchOverrideEnabled);
    const maximum = Object.assign(make("input"), { type: "number", inputMode: "numeric", min: "1",
      max: String(Number.MAX_SAFE_INTEGER), step: "1", value: String(family.maximum) });
    const maximumLabel = make("label", "Maximum simultaneous subagents");
    maximumLabel.append(maximum);
    const limitError = make("p", "Enter a whole number from 1 to 9,007,199,254,740,991.");
    limitError.setAttribute("role", "alert");
    const validMaximum = () => /^\d+$/.test(maximum.value) && revision(maximum.valueAsNumber);
    const pending = () => {
      if (!validMaximum()) return;
      const next = { enabled: enabled.input.checked, maximum: maximum.valueAsNumber, branchOverrideEnabled: override.input.checked };
      if (next.enabled !== family.enabled || next.maximum !== family.maximum ||
          next.branchOverrideEnabled !== family.branchOverrideEnabled) return next;
    };
    const submit = button("Request save in Studio", () => {
      const next = pending();
      if (!next) return;
      const restrictive = family.enabled && (!next.enabled || next.maximum < family.maximum);
      const preview = `Update this main brain’s entire agent family?\n\n` +
        `Agent forking: ${onOff(family.enabled)} → ${onOff(next.enabled)}\n` +
        `Maximum simultaneous subagents: ${family.maximum} → ${next.maximum}\n` +
        `Best Work branch override: ${onOff(family.branchOverrideEnabled)} → ${onOff(next.branchOverrideEnabled)}\n\n` +
        (restrictive ? "Studio may suspend child agents. " : "") +
        "This does not submit a new task or bypass resource checks.";
      return reviewAgentFamily(owner, family, "configure", preview, next);
    });
    const refresh = () => {
      limitError.hidden = validMaximum();
      maximum.setAttribute("aria-invalid", String(!limitError.hidden));
      submit.disabled = !pending();
    };
    for (const input of [enabled.input, maximum, override.input]) input.oninput = refresh;
    refresh();
    area.replaceChildren(make("legend", "Edit agent family policy"),
      button("Back to access controls", () => operation(() => showAccess(owner))),
      make("p", "This limit applies to the entire agent family. The main brain is not counted."),
      enabled.label, maximumLabel, limitError, override.label,
      make("p", "When override is off, agents inherit the main brain’s Best Work setting. When allowed, the main brain may choose it per agent."),
      submit);
    enabled.input.focus();
  }

  function agentFamilyControls(owner, family) {
    const panel = make("div");
    panel.append(make("h3", "Agent family limits"), make("p", `Agent forking: ${onOff(family.enabled)}`),
      make("p", `Maximum simultaneous subagents: ${family.maximum}`),
      make("p", `Best Work branch override: ${onOff(family.branchOverrideEnabled)}`));
    if (family.canConfigure === true) {
      panel.append(button("Edit agent family policy", () => showAgentFamily(owner, family)));
      return panel;
    }
    if (!family.enabled) return panel;

    if (family.maximum > 1) {
      const label = make("label", "New maximum simultaneous subagents");
      const input = Object.assign(make("input"), { type: "number", inputMode: "numeric", min: "1", max: String(family.maximum - 1), step: "1" });
      label.append(input);
      const canLower = () => revision(input.valueAsNumber) && input.valueAsNumber < family.maximum;
      const lower = button("Review lower agent limit", () => {
        if (!canLower()) return;
        const maximum = input.valueAsNumber;
        return reviewAgentFamily(owner, family, "lower-limit", `Lower the maximum simultaneous subagents for this main brain’s entire agent family from ${family.maximum} to ${maximum}? ` +
          "The main brain is not counted. Studio may suspend excess child agents.", { maximum });
      });
      lower.disabled = true;
      input.oninput = () => { lower.disabled = !canLower(); };
      panel.append(label, lower);
    }
    panel.append(button("Review disabling agent forking", () => reviewAgentFamily(owner, family, "disable",
      "Disable agent forking for this main brain’s entire agent family? This prevents new subagents. Existing child agents may be suspended.")));
    return panel;
  }

  async function showAccess(owner) {
    const reply = await get(path(owner));
    if (!current(owner)) return;
    if (!validOwner(reply, owner) || !revision(reply.policyRevision) || !rows(reply.permissions, validPermission) ||
        !rows(reply.plugins, validPlugin) || reply.modelCredentials !== undefined && !rows(reply.modelCredentials, validCredential) ||
        reply.modelConnections !== undefined && !validConnections(reply.modelConnections) ||
        reply.googleWorkspaceSignIn !== undefined && !hash(reply.googleWorkspaceSignIn?.revision) ||
        reply.mcpConnectionNames !== undefined && !validMcpNames(reply.mcpConnectionNames) ||
        reply.studioInterface !== undefined && !validStudioInterface(reply.studioInterface) ||
        reply.questionTimeout !== undefined && !validQuestionTimeout(reply.questionTimeout) ||
        reply.agentFamily !== undefined && !validAgentFamily(reply.agentFamily) ||
        reply.acceleration !== undefined && (!revision(reply.acceleration?.revision) || typeof reply.acceleration.enabled !== "boolean")) throw incompatible();
    const list = make("div"), plugins = make("div");
    const credentials = reply.modelCredentials ?? [];
    for (const row of reply.permissions) {
      const field = make("div"), { label, select } = levelPicker(row);
      const request = button("Request change in Studio", () => operation(() => change(owner,
        { kind: "permission", toolId: row.toolId, level: select.value, policyRevision: reply.policyRevision })));
      request.disabled = true;
      select.onchange = () => { request.disabled = select.value === row.level; };
      field.append(label, request); list.append(field);
    }
    for (const row of reply.plugins) plugins.append(button([row.label, row.version, row.enabled ? "Enabled" : "Disabled"].join(" · "),
      () => operation(() => showPlugin(owner, row.pluginId))));
    if (!reply.plugins.length) plugins.append(make("p", "No installed plugins on this Studio host."));
    area.replaceChildren(make("legend", "Plugins and tool permissions"),
      make("p", "Approve changes in Studio. Trusted native modules are managed in Studio."),
      ...(reply.acceleration ? [make("h3", "Acceleration · " + (reply.acceleration.enabled ? "On" : "Off")),
        button("Turn acceleration " + (reply.acceleration.enabled ? "off" : "on") + " in Studio", () =>
          operation(() => change(owner, { kind: "acceleration", revision: reply.acceleration.revision, enabled: !reply.acceleration.enabled })))] : []),
      ...(reply.agentFamily ? [agentFamilyControls(owner, reply.agentFamily)] : []),
      ...(reply.studioInterface ? [button("Edit Studio appearance and workspace", () => showStudioInterface(owner, reply.studioInterface))] : []),
      ...(reply.questionTimeout ? [button("Edit ordinary question timeout", () => showQuestionTimeout(owner, reply.questionTimeout))] : []),
      ...(draftAvailable(reply.pluginDraftTemplate) ? [button("Draft a plugin", () => showDraft(owner, reply.pluginDraftTemplate))] : []),
      ...(reply.modelConnections?.channels.length ? [make("h3", "Model connections"), ...reply.modelConnections.channels.map(row =>
        button(channelLabel(row.channel) + " · " + row.label, () => showModelConnection(owner, reply.modelConnections, row)))] : []),
      ...(reply.googleWorkspaceSignIn ? [make("h3", "Connected apps"),
        button("Request Google Workspace sign-in in Studio", () => requestGoogleWorkspace(owner, reply.googleWorkspaceSignIn))] : []),
      ...(reply.mcpConnectionNames?.servers.length ? [make("h3", "MCP connection names"), ...reply.mcpConnectionNames.servers.map(row =>
        button("Manage " + row.label + " · " + mcpScope(row.scope), () => showMcpRename(owner, reply.mcpConnectionNames, row)))] : []),
      ...(credentials.length ? [make("h3", "Model provider keys"), ...credentials.map(row =>
        button(row.label + (row.configured ? " · Replace key" : " · Save key"), () => showCredential(owner, row)))] : []),
      make("h3", "Installed plugins"), plugins, make("h3", "This brain’s tool permissions"), list);
    area.hidden = false;
  }

  async function showPlugin(owner, pluginId) {
    if (!current(owner)) return;
    const reply = await get(path(owner) + "/plugins/" + encodeURIComponent(pluginId));
    if (!current(owner)) return;
    if (!validOwner(reply, owner) || !validPlugin(reply.plugin) || reply.plugin.pluginId !== pluginId || !revision(reply.policyRevision) ||
        !(reply.instanceRevision === null || revision(reply.instanceRevision)) || typeof reply.instanceEnabled !== "boolean" ||
        typeof reply.canEnableGlobally !== "boolean" || !rows(reply.versions, row => row && typeof row.version === "string" && hash(row.contentSha256)) ||
        !rows(reply.capabilities, row => row && id(row.toolId) && typeof row.enabled === "boolean" &&
          rows(row.actions, action => typeof action === "string")) || !rows(reply.tools, validPermission)) throw incompatible();
    const row = reply.plugin, submit = (body) => operation(() => change(owner, body, pluginId)), global = make("div");
    if (row.enabled || reply.canEnableGlobally) global.append(button(row.enabled ? "Request disable for all brains" : "Request enable on Studio",
      () => submit({ kind: "plugin-enabled", ...identity(row), enabled: !row.enabled })));
    else global.append(make("p", "Enable this plugin using Studio’s local native-module controls."));
    const otherVersions = reply.versions.filter(version => version.contentSha256 !== row.contentSha256);
    if (otherVersions.length) {
      const select = make("select"), label = make("label", "Installed version ");
      select.replaceChildren(...otherVersions.map(version => new Option(version.version, version.contentSha256)));
      label.append(select);
      global.append(label, button("Request version switch (starts disabled)",
        () => submit({ kind: "plugin-version", ...identity(row), contentSha256: select.value })));
    }
    const choices = make("div"), enabled = make("input");
    enabled.type = "checkbox"; enabled.checked = reply.instanceEnabled;
    const instanceLabel = make("label", " Enabled for this brain"); instanceLabel.prepend(enabled); choices.append(instanceLabel);
    const capabilities = reply.capabilities.map(capability => {
      const label = make("label", " " + capability.toolId + ": " + capability.actions.join(", ")), input = make("input");
      input.type = "checkbox"; input.checked = capability.enabled; label.prepend(input); choices.append(label);
      return { input, toolId: capability.toolId };
    });
    const tools = reply.tools.map(tool => {
      const { label, select } = levelPicker(tool); choices.append(label); return { select, toolId: tool.toolId };
    });
    const requestInstance = (enable) => submit({ kind: "plugin-instance", ...identity(row),
      enabled: enable, instanceRevision: reply.instanceRevision, policyRevision: reply.policyRevision,
      capabilities: capabilities.map(({ input, toolId }) => ({ toolId, enabled: input.checked })),
      tools: tools.map(({ select, toolId }) => ({ toolId, level: select.value })) });
    choices.append(button("Request per-brain access change", () => requestInstance(enabled.checked)));
    const unavailable = make("div");
    unavailable.append(make("p", reply.canEnableGlobally ? "Enable the installed version before granting access." : "Grant access using Studio’s local native-module controls."));
    if (reply.instanceEnabled) unavailable.append(button("Request disable for this brain", () => requestInstance(false)));
    area.replaceChildren(make("legend", row.label + " · " + row.version), button("Back to access controls", () => operation(() => showAccess(owner))),
      make("p", row.pluginId + " · " + row.contentSha256),
      ...(draftAvailable(reply.pluginDraftTemplate) ? [button("Draft a new version", () => showDraft(owner, reply.pluginDraftTemplate, row))] : []),
      make("h3", "Installation"), global, make("h3", "This brain"),
      row.enabled && reply.canEnableGlobally ? choices : unavailable);
  }

  open.addEventListener("click", () => {
    const owner = context();
    if (owner) void operation(() => showAccess(owner));
  });
  return { reset, refresh(locked) { open.disabled = area.disabled = locked || !context(); } };
}
