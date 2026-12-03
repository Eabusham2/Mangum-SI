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
  rows(value.providers, row => row && id(row.provider) && typeof row.label === "string" && typeof row.endpointMode === "string") &&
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
  let cancelPendingReview;
  const reset = () => { cancelPendingReview?.(); area.replaceChildren(); area.hidden = true; };

  function reviewPage(owner, review) {
    if (!review || !id(review.id) || !hash(review.pageSha256) || !Number.isInteger(review.page) ||
        !Number.isInteger(review.pageCount) || review.page < 1 || review.page > review.pageCount ||
        typeof review.detail !== "string" || !["brain", "installation"].includes(review.scope)) throw incompatible();
    return new Promise(resolve => {
      const dialog = make("dialog"), detail = make("pre", review.detail);
      detail.style.whiteSpace = "pre-wrap";
      detail.style.overflowWrap = "anywhere";
      let settled = false;
      const finish = confirmed => {
        if (settled) return;
        settled = true; cancelPendingReview = undefined;
        dialog.close(); dialog.remove(); resolve(confirmed && current(owner));
      };
      cancelPendingReview = () => finish(false);
      dialog.append(make("h2", "Review page " + review.page + " of " + review.pageCount),
        make("p", review.scope === "installation" ? "Applies to this Studio installation" : "Applies to this brain"), detail,
        button("Decline change", () => finish(false)), button("Approve this exact page", () => finish(true)));
      dialog.addEventListener("cancel", event => { event.preventDefault(); finish(false); });
      document.body.append(dialog); dialog.showModal();
    });
  }

  async function reviewedRequest(owner, body) {
    let result = await post(path(owner), body);
    while (current(owner) && validOwner(result, owner) && result.state === "review-required") {
      const review = result.review, confirmed = await reviewPage(owner, review);
      if (!current(owner)) return;
      result = await post(path(owner), { kind: "confirm-review", reviewId: review.id,
        pageSha256: review.pageSha256, confirmed });
    }
    if (!current(owner)) return;
    if (!validOwner(result, owner) || !["applied", "declined", "inspected"].includes(result.state)) throw incompatible();
    return result;
  }

  async function change(owner, change, pluginId) {
    if (!current(owner)) return;
    status("Preparing the exact change for review here.");
    const result = await reviewedRequest(owner, change);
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

  async function showAdvancedSettings(owner) {
    const reply = await get(path(owner) + "/settings");
    if (!current(owner)) return;
    const catalog = reply?.catalog;
    if (!validOwner(reply, owner) || !catalog || !rows(catalog.operations, row => row && id(row.id) &&
        typeof row.label === "string" && typeof row.scope === "string" && typeof row.mutates === "boolean" &&
        row.inputSchema && typeof row.inputSchema === "object")) throw incompatible();
    const panel = make("details"), choice = make("select"), schema = make("pre"), result = make("pre"), editor = make("textarea");
    panel.open = true;
    choice.setAttribute("aria-label", "Registered settings operation");
    choice.replaceChildren(...catalog.operations.map(row => new Option(row.label + " · " + row.id, row.id)));
    Object.assign(editor, { value: "{}", rows: 12, spellcheck: false });
    editor.setAttribute("aria-label", "Operation arguments JSON object");
    for (const view of [schema, result]) { view.style.whiteSpace = "pre-wrap"; view.style.overflowWrap = "anywhere"; }
    const selected = () => catalog.operations.find(row => row.id === choice.value);
    const execute = button("Inspect", () => operation(async () => {
      const operationRow = selected();
      if (!operationRow || !current(owner)) return;
      const args = JSON.parse(editor.value);
      if (!args || typeof args !== "object" || Array.isArray(args)) throw new Error("Enter a JSON object for the operation arguments.");
      const response = await reviewedRequest(owner, { kind: "studio-setting", operation: operationRow.id,
        action: operationRow.mutates ? "change" : "inspect", arguments: args });
      if (!current(owner)) return;
      result.textContent = JSON.stringify(response, null, 2);
      status(response.state === "declined" ? "Change declined." : response.state === "inspected" ? "Inspection returned." : "Reviewed setting applied.");
    }));
    const update = () => {
      const row = selected();
      schema.textContent = row ? "Scope: " + row.scope + "\n" + JSON.stringify(row.inputSchema, null, 2) : "No registered operations.";
      execute.textContent = row?.mutates ? "Review exact setting change" : "Inspect";
      execute.disabled = !row;
    };
    choice.onchange = update; update();
    const output = make("details"); output.open = true; output.append(make("summary", "Actual server result (select text to copy)"), result);
    panel.append(make("summary", "Advanced settings"), make("p", "Only registered typed settings operations are available. Native module configure/revoke uses the same source-bound review."),
      choice, schema, editor, execute, output);
    area.replaceChildren(make("legend", "Advanced settings"), panel,
      button("Back to access controls", () => operation(() => showAccess(owner))));
  }

  function requestGoogleWorkspace(owner, { revision }) {
    return operation(() => startAuthentication(owner, "google-workspace", { revision }));
  }

  const authentication = (reply) => reply?.authentication ?? reply?.result?.authentication ?? reply?.result;
  async function startAuthentication(owner, provider, options = {}) {
    const response = await reviewedRequest(owner, { kind: "auth-start", provider, ...options });
    if (!current(owner) || response.state === "declined") return;
    showAuthentication(owner, authentication(response));
  }
  function showAuthentication(owner, auth) {
    if (!auth || !id(auth.id) || !["codex-cli", "claude-cli", "google-workspace", "mcp-oauth"].includes(auth.provider) ||
        !["starting", "waiting", "complete", "cancelled", "error"].includes(auth.state)) throw incompatible();
    const pending = ["starting", "waiting"].includes(auth.state), details = make("pre", JSON.stringify(auth, null, 2));
    details.style.whiteSpace = "pre-wrap"; details.style.overflowWrap = "anywhere";
    const links = [auth.authUrl, auth.verificationUrl].filter(Boolean).map(address => {
      const url = new URL(address), hosts = auth.provider === "google-workspace" ? ["accounts.google.com"] : auth.provider === "codex-cli"
        ? ["chatgpt.com", "auth.openai.com", "auth0.openai.com"] : ["claude.ai", "console.anthropic.com", "platform.claude.com", "auth.anthropic.com"];
      if (url.protocol !== "https:" || url.username || url.password || auth.provider !== "mcp-oauth" && !hosts.includes(url.hostname)) throw incompatible();
      return Object.assign(make("a", "Open official provider sign-in"), { href: url.href, target: "_blank", rel: "noopener noreferrer" });
    });
    const callback = Object.assign(make("textarea"), { rows: 4, autocomplete: "off", spellcheck: false,
      placeholder: auth.provider === "claude-cli" ? "Paste Claude’s single authorization code" : "Paste the complete final localhost callback address" });
    const submit = button("Complete this sign-in", () => operation(async () => {
      const value = callback.value.trim(); callback.value = "";
      const result = await post(path(owner), { kind: "auth-callback", authenticationId: auth.id, callbackUrl: value });
      if (current(owner)) showAuthentication(owner, authentication(result));
    }));
    area.replaceChildren(make("legend", "Provider-owned sign-in · " + auth.provider),
      make("p", "Credentials stay in the installed provider. Sign-in does not enable a model or grant tools."), details,
      ...(auth.userCode ? [make("p", "Device code: " + auth.userCode)] : []), ...links,
      ...(pending && auth.callbackRequired ? [callback, submit] : []),
      button("Refresh sign-in status", () => operation(async () => {
        const reply = await get(path(owner) + "/auth/" + encodeURIComponent(auth.id));
        if (!validOwner(reply, owner)) throw incompatible();
        if (current(owner)) showAuthentication(owner, authentication(reply));
      })),
      ...(pending ? [button("Cancel this sign-in", () => operation(async () => {
        const result = await post(path(owner), { kind: "auth-cancel", authenticationId: auth.id });
        if (current(owner)) showAuthentication(owner, authentication(result));
      }))] : []), button(pending ? "Back and cancel this sign-in" : "Back to access controls", () => operation(async () => {
        if (pending) await post(path(owner), { kind: "auth-cancel", authenticationId: auth.id });
        if (current(owner)) await showAccess(owner);
      })));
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
      ...(row.canRequestSignIn === true && hash(row.oauthRevision) ? [button("Sign in with configured MCP provider", () => operation(() =>
        startAuthentication(owner, "mcp-oauth", { serverId: row.id, revision: row.oauthRevision })))] : []),
      make("p", "Review the old and new names here. This only changes the display name; use plain text without paths, URLs, or credentials."),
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
    const request = button("Review and save", () => operation(() =>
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
    const request = button("Review and save", () => {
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
    const request = button("Review and save", () => operation(() => change(owner,
      { kind: "plugin-draft", source: editor.value, target: plugin ? identity(plugin) : null }, plugin?.pluginId)));
    editor.oninput = () => { request.disabled = !editor.value.trim(); };
    area.replaceChildren(make("legend", plugin ? "Draft a new version of " + plugin.label : "Draft a plugin"),
      button("Back to access controls", () => operation(() => plugin ? showPlugin(owner, plugin.pluginId) : showAccess(owner))),
      make("p", (plugin ? "Enter a new version number and supply the complete source. " : "Edit the starter or paste a complete package. ") +
        "Import text, native backend/application/training modules as package JSON with complete source. Review every server page here. Saving does not enable code; activation uses the same safety gate."),
      label, request);
    editor.focus();
  }

  function showCredential(owner, provider) {
    if (!current(owner)) return;
    const input = make("input"), label = make("label", "API key");
    const endpoint = Object.assign(make("input"), { value: provider.endpoint ?? "", placeholder: "Optional custom/local API base URL", type: "url" });
    Object.assign(input, { type: "password", maxLength: 8192, autocomplete: "off", spellcheck: false, autocapitalize: "off" });
    label.append(input);
    const submit = button("Review and save", () => operation(async () => {
      if (!current(owner) || !input.value.trim()) return;
      const credential = input.value;
      input.value = "";
      submit.disabled = true;
      await change(owner, { kind: "model-credential", provider: provider.provider, revision: provider.revision, credential,
        ...(endpoint.value.trim() ? { endpoint: endpoint.value.trim() } : {}) });
    }));
    submit.disabled = true;
    input.oninput = () => { submit.disabled = !input.value.trim(); };
    area.replaceChildren(make("legend", provider.configured ? "Replace " + provider.label + " key" : "Save " + provider.label + " key"),
      make("p", "Review the exact change here. The existing key is never sent here, and saving does not enable a model."),
      endpoint, label, submit, ...(provider.configured && provider.canRemove ? [button("Request key removal in Studio", () => {
        input.value = "";
        return operation(() => change(owner, { kind: "model-credential-remove", provider: provider.provider, revision: provider.revision,
          ...(endpoint.value.trim() ? { endpoint: endpoint.value.trim() } : {}) }));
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
    const model = Object.assign(make("input"), { value: row.model, spellcheck: false });
    const endpoint = Object.assign(make("input"), { type: "url", value: row.endpoint ?? "", maxLength: 2048 });
    const endpointField = field("API base URL", endpoint);
    const output = Object.assign(make("input"), { type: "number", min: "1", max: "65536", step: "1", value: String(row.maxOutputTokens) });
    const enabled = Object.assign(make("input"), { type: "checkbox", checked: row.enabled });
    const custom = () => ["loopback", "public-https"].includes(settings.providers.find(item => item.provider === provider.value)?.endpointMode);
    const cli = Object.assign(make("input"), { value: row.cliExecutable ?? "", spellcheck: false });
    const resident = Object.assign(make("input"), { type: "number", min: "0", step: "1", value: row.localResidentBytes == null ? "" : String(row.localResidentBytes) });
    const context = Object.assign(make("input"), { value: row.context == null ? "" : JSON.stringify(row.context), spellcheck: false });
    const submit = button("Review and save", () => operation(() => change(owner, {
      kind: "model-connection", channel: row.channel, provider: provider.value, revision: settings.revision,
      endpoint: custom() ? endpoint.value.trim() : null, model: model.value.trim(),
      enabled: enabled.checked, maxOutputTokens: output.valueAsNumber,
      ...(cli.value.trim() ? { cliExecutable: cli.value.trim() } : {}),
      ...(resident.value ? { localResidentBytes: resident.valueAsNumber } : {}),
      ...(context.value.trim() ? { context: JSON.parse(context.value) } : {})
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
      make("p", "Optional helper model, not Omni’s brain. A new provider or URL starts disabled. Local/private URLs, model paths, CLI executables and memory reservations are reviewed here."),
      field("Provider", provider), endpointField, field("Model ID", model), field("Maximum output tokens", output),
      field("CLI executable (optional)", cli), field("Local resident bytes (optional)", resident),
      field("Context JSON (includeTask, includeActivity, maxCharacters; optional)", context),
      field("Enabled", enabled), submit,
      ...(["codex-cli", "claude-cli"].includes(provider.value) ? [button("Sign in with installed CLI", () => operation(() =>
        startAuthentication(owner, provider.value, { method: provider.value === "codex-cli" ? "device" : "browser",
          ...(cli.value.trim() ? { executable: cli.value.trim() } : {}),
          ...(resident.value ? { localResidentBytes: resident.valueAsNumber } : {}) })))] : []),
      button("Back to access controls", () => operation(() => showAccess(owner))));
  }

  function reviewAgentFamily(owner, family, action, preview, choices = {}) {
    if (!current(owner) || !window.confirm(preview + "\n\nReview the full server detail here before approving.")) return;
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
    const submit = button("Review and save", () => {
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
      const request = button("Review change here", () => operation(() => change(owner,
        { kind: "permission", toolId: row.toolId, level: select.value, policyRevision: reply.policyRevision })));
      request.disabled = true;
      select.onchange = () => { request.disabled = select.value === row.level; };
      field.append(label, request); list.append(field);
    }
    for (const row of reply.plugins) plugins.append(button([row.label, row.version, row.enabled ? "Enabled" : "Disabled"].join(" · "),
      () => operation(() => showPlugin(owner, row.pluginId))));
    if (!reply.plugins.length) plugins.append(make("p", "No installed plugins on this Studio host."));
    area.replaceChildren(make("legend", "Plugins and tool permissions"),
      make("p", "Review every exact server page here. Native modules use the same activation safety gate."),
      button("Advanced settings", () => operation(() => showAdvancedSettings(owner))),
      ...["codex-cli", "claude-cli"].map(provider => button("Sign in with " + provider, () => operation(() => startAuthentication(owner, provider)))),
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
    global.append(button("Load / export complete installed source", () => operation(async () => {
      const exported = await get(path(owner) + "/plugins/" + encodeURIComponent(pluginId) + "/source?contentSha256=" + row.contentSha256);
      if (!current(owner)) return;
      if (!validOwner(exported, owner) || exported.contentSha256 !== row.contentSha256 || typeof exported.source !== "string") throw incompatible();
      const source = Object.assign(make("textarea"), { value: exported.source, rows: 18, readOnly: true });
      const download = button("Download package JSON", () => {
        const url = URL.createObjectURL(new Blob([exported.source], { type: "application/json" }));
        const link = Object.assign(make("a"), { href: url, download: pluginId + ".json" });
        link.click(); setTimeout(() => URL.revokeObjectURL(url), 1000);
      });
      area.replaceChildren(make("legend", "Complete installed package"), source, download,
        button("Edit as a new version", () => showDraft(owner, exported.source, row)),
        button("Back to plugin", () => operation(() => showPlugin(owner, pluginId))));
    })));
    if (row.enabled || reply.canEnableGlobally) global.append(button(row.enabled ? "Request disable for all brains" : "Request enable on Studio",
      () => submit({ kind: "plugin-enabled", ...identity(row), enabled: !row.enabled })));
    else global.append(make("p", "This package cannot pass the current activation safety gate."));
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
    unavailable.append(make("p", reply.canEnableGlobally ? "Enable the installed version before granting access." : "This package cannot pass the current activation safety gate."));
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
