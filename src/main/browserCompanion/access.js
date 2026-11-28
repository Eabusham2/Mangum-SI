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
const rows = (value, check) => Array.isArray(value) && value.every(check);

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
    status(result.state === "applied" ? "Studio applied the approved access change." : "Studio declined the change or the review expired.");
    if (pluginId) await showPlugin(owner, pluginId);
    else await showAccess(owner);
  }

  async function showAccess(owner) {
    const reply = await get(path(owner));
    if (!current(owner)) return;
    if (!validOwner(reply, owner) || !revision(reply.policyRevision) || !rows(reply.permissions, validPermission) ||
        !rows(reply.plugins, validPlugin)) throw incompatible();
    const list = make("div"), plugins = make("div");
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
      make("p", "Approve access changes in Studio. Installation, authoring and trusted native modules are managed in Studio."),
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
      make("p", row.pluginId + " · " + row.contentSha256), make("h3", "Installation"), global, make("h3", "This brain"),
      row.enabled && reply.canEnableGlobally ? choices : unavailable);
  }

  open.addEventListener("click", () => {
    const owner = context();
    if (owner) void operation(() => showAccess(owner));
  });
  return { reset, refresh(locked) { open.disabled = area.disabled = locked || !context(); } };
}
