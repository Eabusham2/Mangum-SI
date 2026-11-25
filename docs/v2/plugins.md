# Plugins and custom tools

Plugins extend Omni AGI Studio with themes, buttons, menus, interactive panels,
tools, learning formats and custom AI behavior. You can import a package from an
author or make one in the app. A package can contain several features, each with
its own controls.

[Full application modules](full-app-plugins.md) add trusted Node/Electron code
for custom cloud infrastructure, inference routing and changes across the entire
app. They share the same maker/import/export workflow and start Off.

Choose **Add-ons** in the title bar to manage packages without loading a brain.
For per-brain capabilities, open **Tools & permissions → Plugins** in that brain.

## Ask a brain to make a tool

Ask for the capability you need in chat. The brain can author a new JavaScript
tool, wrap an existing capability, or build any feature supported by the full
plugin SDK: UI, training formats, native AI behavior and trusted application
code are available too. It is not limited to a fixed list of tool ideas.

The model uses `studio.tools` with these actions:

| Action | Input | Result |
| --- | --- | --- |
| `create` | `{ "package": <complete Omni plugin package> }` | Review the exact source before anything is installed or run. |
| `list` | `{}` | Inspect this brain's model-authored packages, actual identities and current access. |
| `activate` | `{ "pluginId": "…", "contentSha256": "…" }` | Request review of one exact installed package using its listed checksum. |

Create and activate require your explicit approval even if Tool maker is set
to Auto or Full. The review shows the source and requested capabilities; you
can approve or decline it in the existing action review. Approved tools appear
in **Tools & permissions**. They keep their own permissions, and any underlying
host capability keeps its current permission too. Off is never silently raised.
Use the actual returned tool IDs, especially generated `extension.*` IDs, rather
than guessing them from a package-local name.

Model additions receive a brain-owned package ID and immutable version. Code
should read the assigned identity from its SDK context (`runtime.context` for
sandbox modules, `ctx.pluginId` for application modules), not hardcode the
draft package ID. Manual packages retain their authored identities.

Approval can start the disclosed sandbox code, which can request its declared
host operations under their current permissions. The host does not automatically
invoke the new tool's handlers. Trusted Main/application and native AI-backend modules
are installed dormant: their existing explicit module selections still control
when privileged code starts. See [full application modules](full-app-plugins.md)
and [native backend modules](trusted-backend-addons.md) for those SDKs.

Manual **New plugin**, **Paste JSON**, and **Import package** stay direct; they
do not acquire this model-request approval step. Installing a package is not
proof that its code ran or that a brain learned how to use it.

### A complete JavaScript tool request

This is illustrative source for `studio.tools` action `create`, not an executed
request. Its JavaScript handler counts supplied code points without host access.
The same package structure accepts the full SDK's other feature fields.

```json
{
  "package": {
    "format": "omni-plugin-package",
    "formatVersion": 1,
    "manifest": {
      "id": "model-text-stats",
      "version": "1.0.0",
      "name": "Text statistics",
      "description": "Count code points in supplied text.",
      "author": "Brain-authored example",
      "license": "MIT",
      "documentation": "Register a typed local text tool after human approval. Run its handler only when called.",
      "capabilities": [],
      "tools": [],
      "panels": [],
      "themes": [],
      "trainingFormats": [],
      "runtimeModules": [{
        "id": "text-tools",
        "title": "Text tools",
        "description": "Register the text statistics tool.",
        "events": [],
        "ui": { "kinds": [], "slots": [] },
        "dynamicTools": true,
        "script": "const runtime = globalThis.omniRuntime; runtime.onActivate(() => runtime.registerTool({ id: 'text-stats', title: 'Text statistics', description: 'Count supplied text code points.', actions: [{ id: 'measure', description: 'Count text without host access.', inputSchema: { type: 'object', properties: { text: { type: 'string' } }, required: ['text'], additionalProperties: false } }] }, { measure: ({ text }) => ({ characters: Array.from(text).length }) }));"
      }]
    }
  }
}
```

## Add and use a plugin

1. Choose **Import package** and select an Omni plugin JSON file, or use
   **New plugin** to create one or paste its complete JSON in the maker.
2. Select the package in the installed list. Read its description and check the
   version you want under **Versions**.
3. Turn on **Enable globally**.
4. Under **Access for this instance**, turn on **Enable this exact version**,
   select the capabilities it needs, choose its tool permissions, and press
   **Save instance access**.
5. Start the part you want to use: **Activate** a feature runtime, **Apply** a
   Studio theme, open an interactive panel, or enable a native backend module
   and save its settings.

Importing or saving a package does not start its code. Global access makes the
package available on this installation; instance access chooses which brain may
use it. Both must be on for a brain to use tools or per-brain executable modules.
Theme application has its own device-wide selection and does not grant tool access.
Full application modules instead use global package access and explicit
installation-wide module selections, not one brain's access tick.

| Package feature | How to use it |
| --- | --- |
| Custom tools | Enable the tool and its required capabilities, then ask the brain to use it. |
| Feature runtime | Choose **Activate** to start its buttons, menus, panels or runtime tools; choose **Stop** to end that session. |
| Studio themes | Choose **Apply** under **Studio themes**. **Clear plugin theme** restores the app's appearance settings. |
| Interactive panels | Open the package's interactive panel or the feature it adds to the app. |
| Training formats | Enable the declared parser capability, then select matching material through Learn or Training & Evolution. |
| Native AI backend modules | Select modules and settings under **Native AI backend modules**, then choose **Save backend settings**. See the [backend guide](trusted-backend-addons.md). |
| Full application modules | Select trusted Main JavaScript modules under **Full application modules** and choose **Save application settings**. See the [whole-app SDK](full-app-plugins.md). |

JavaScript features and panels use declared tools for operations such as file or
network access. Native backend modules run trusted Python inside the real AI worker
with the app's operating-system access. They can change inference, learning and
stored brain data; use native modules only when you trust their code.

## Permissions

Plugin tools use the same **Off**, **Ask**, **Auto** and **Full** levels as other
tools. A plugin also declares the underlying capabilities it needs. For example,
a custom file reader needs both its own permission and the built-in file tool's
permission.

The stricter permission applies. A plugin set to Full cannot override an underlying
tool set to Off or Ask. Operations requiring review show their exact action and
arguments in Studio. Changing the package version, access or arguments invalidates
an outstanding approval.

To turn off a package everywhere, clear **Enable globally**. To turn it off for
one brain, clear **Enable this exact version** and save instance access. **Stop**
ends a JavaScript feature's active session. Disabling native access prevents future
native requests. Neither action undoes effects that have already completed.

## Author an executable module in the app

Open **Plugin maker** below the installed packages. Fill in the package name,
description, author, license and documentation, then add the features you need:

- **Feature & menu** adds JavaScript callbacks and app buttons, menus or panels.
- **App styling** provides an editable CSS field and its JavaScript module.
- **Interactive feature** provides HTML, CSS and JavaScript for a mini-app, plus
  a module that places it in Studio.
- **Custom tool** starts with a typed JavaScript tool you can customize.
- **Training format** starts with a streaming text-to-JSONL parser and its file
  format declaration.
- **Native AI backend modules** provides editable Python and custom settings for
  the actual AI worker. The expandable **Native backend SDK & examples** explains
  its hooks.

You can add several modules and switch between them in the editor. Expand
**Events, placements & tools** to configure a JavaScript feature, or **Complete
package JSON** to edit all declarations. For native modules, edit **Settings
controls & defaults** and choose **Apply schema & defaults to draft**.

Choose **Add package** to save a new package. For an installed package, use
**Edit as new version**, give it a new semantic version, and choose **Save new
version**. Open **Versions** to activate that version, then review its access and
enable it. Editing a draft does not change the running version.

Plugins do not need a separate installation or native-code approval. This also
applies to packages retained in a brain copy, import or merge. Importing or making
a package does not run its code: choose the features you want and enable them.
Normal tool permissions still apply to declared host operations.

## Share packages and keep settings

**Export** saves the selected package as JSON. It includes its code, declarations
and documentation, so another user can import and configure it. Account secrets
belong in the connected service's credential controls, not in package source or
fixed arguments.

A brain backup retains its applicable package definitions, plugin selections,
runtime state, history and completed results. These records may contain private
task data. Live processes, credentials and pending approvals are not portable.
Imported and merged packages remain dormant until configured on the destination.

If merged runtime state has conflicting values, stop the module, choose an
**Inherited source**, select **Inspect exact source**, then **Use reviewed source**.
Activate the module when the selected state and permissions are ready.

## Troubleshooting

| What you see | What to check |
| --- | --- |
| A plugin is installed but does nothing | Enable it globally and for this brain, save access, then activate the required feature. |
| A tool is unavailable or asks again | Check both the plugin tool and its underlying capability. An edited package needs access for its exact version. |
| A new version is off | Selecting a different version requires a fresh access review; it does not inherit the previous version's global enablement. |
| Capability learning is pending | The brain must already be loaded and reach a free learning boundary. Expand **Learning needs attention** for an error. |
| A custom file is not recognized | Check the extension, enabled parser capability and package version. Multiple matching parsers must be resolved explicitly. |
| A module stopped under resource pressure | Review the brain's RAM/storage allocation and the module's resource use before activating it again. |
| Backend settings cannot be saved | Finish or stop the active operation and any saved chat continuation, then reload the current settings. |

## Package reference

An Omni plugin package is UTF-8 JSON. A minimal package is:

```json
{
  "format": "omni-plugin-package",
  "formatVersion": 1,
  "manifest": {
    "id": "my.plugin",
    "version": "1.0.0",
    "name": "My plugin",
    "description": "A collection of local utilities.",
    "author": "Local author",
    "license": "All rights reserved",
    "documentation": "# My plugin\n\nDescribe its features and required permissions.",
    "capabilities": [],
    "tools": [],
    "panels": [],
    "themes": [],
    "trainingFormats": []
  }
}
```

Optional manifest fields are `homepage`, `interactivePanels`, `runtimeModules`,
`backendModules` and `trainingModules`. Package IDs are lowercase; versions use
semantic versioning. A homepage may be an HTTP(S) URL without embedded credentials.

Canonical package content has a SHA-256 identity. Reusing an ID/version with
different content is rejected. Edits create a new version with the root-level
`parentSha256` identifying its base. Installation, activation and access are
separate operations. Activating a new hash switches global enablement off.
Catalog revisions and exact hashes prevent a stale settings form from granting
access to a different version.

The catalog is installation-owned, outside brain workspaces. Import validates and
stores the package; it does not run setup scripts, package managers or its modules.
Credential-like immutable argument keys are rejected. Keep credentials in their
service's separate credential store.

### Delegated custom tools

Each `tools` entry declares an ID, title, description and actions. A delegated
action names one built-in or MCP tool/action and an argument binding:

```ts
delegate: {
  toolId: string;
  action: string;
  arguments: {
    forward: "all" | string[];
    constants?: Record<string, unknown>;
  };
}
```

`forward` passes all input fields or the listed top-level fields. Package constants
override forwarded values. Recursive `plugin.*` delegation is rejected. The host
checks the active package, brain access, capability selection, outer tool level
and underlying tool level before dispatch. Relevant access changes cancel pending
work. An action that already began retains its actual or partial result.

### Static and interactive panels

Static `panels` contain `id`, `title`, `html` and optional `css`. They have no
script, host bridge, network or device access. Their HTML cannot load resources,
submit forms, navigate or embed documents. Styles cannot import or load URLs.

Use `interactivePanels` for scripted controls or canvas content:

```json
{
  "id": "viewer",
  "title": "Local viewer",
  "html": "<button id=\"read\">Read</button><pre id=\"output\"></pre>",
  "css": "pre { white-space: pre-wrap; }",
  "script": "document.querySelector('#read').addEventListener('click', async () => { const value = await omniPlugin.call('reader', 'read', { path: 'note.txt' }); document.querySelector('#output').textContent = JSON.stringify(value, null, 2); });",
  "tools": [{ "toolId": "reader", "actions": ["read"] }]
}
```

This example requires a `reader` custom tool with a `read` action in the same
package. The panel's allowlist uses package-local IDs. Its frozen
`window.omniPlugin.call(localToolId, action, arguments)` API returns the real tool
result or rejects on denial/failure. It waits while Studio displays any Ask review.
Approval controls stay outside the panel.

Interactive panels run in an opaque `sandbox="allow-scripts"` iframe served from
`omni-plugin-app://`. They receive no Node, preload, Studio DOM, direct filesystem,
credentials or network access. The host authorizes the exact script with a CSP
hash and binds every request to the current brain, package and view. Closing the
view or changing access invalidates it and its pending approvals.

## Feature-runtime modules

Each `runtimeModules` entry runs JavaScript in its own sandboxed Electron
renderer. A module can compute locally, register typed tools, receive events,
save state and publish UI contributions. Effects outside that renderer go through
declared host capabilities and current tool permissions.

For example, add this entry to `manifest.runtimeModules`:

```json
{
  "id": "text-helper",
  "title": "Text helper",
  "description": "A local text utility.",
  "script": "globalThis.omniRuntime.onActivate(() => globalThis.omniRuntime.ui.put({id:'status',kind:'panel',slot:'chat.after',title:'Text helper',html:'<p>Text helper is active.</p>'}));",
  "events": ["brain.lifecycle"],
  "ui": { "kinds": ["panel"], "slots": ["chat.after"] },
  "dynamicTools": false
}
```

The module definition has `id`, `title`, `description`, `script`, `events`, `ui`
and `dynamicTools`. Supported UI kinds are `style`, `menu`, `button`, `panel` and
`interactive-panel`. Declare every kind, slot and host topic the module uses.

The frozen `globalThis.omniRuntime` API provides:

| API | Purpose |
| --- | --- |
| `context` | Read-only brain, package, content-hash and module identity; no credential or approval token. |
| `onActivate(fn)` / `onDeactivate(fn)` | Register lifecycle callbacks. |
| `on(topic, fn)` | Subscribe to a declared host topic or the module's `ui:<event>` callback. |
| `call(toolId, action, args, requestId?)` | Request a declared host capability through normal tool permissions. |
| `registerTool(definition, handlers)` | Register local typed handlers when `dynamicTools` is true. |
| `ui.put(contribution)` / `ui.remove(id)` | Add or remove declared UI contributions. |
| `state.get(key)` / `state.read(key, offset, length)` | Read state, including large values in bounded UTF-8 pages. |
| `state.put(key, value, expectedRevision)` | Save JSON state using compare-and-set revision checking. |
| `receipts.read(id, offset, length)` | Read completed responses too large for one transfer. |

Register callbacks at top level and put effects in `onActivate`. Startup host calls
are rejected. Activation waits for the runtime bootstrap to finish successfully.
Save needed state while active: deactivation callbacks are best-effort cleanup.

Host topics are `brain.lifecycle` and `chat.action`. They carry lifecycle/action
metadata, not conversation text or private thoughts. A contribution's `event`
reaches its module as `ui:<event>`.

Current mounted slots are `chat.toolbar`, `chat.before`, `chat.after`, `tools`,
`training.before`, `training.after`, `map.before`, `map.after`, `settings.before`
and `settings.after`. Unknown or undeclared slots are rejected.

To place a scripted feature, define its panel in `interactivePanels`, then publish
its ID from the same package:

```js
const runtime = globalThis.omniRuntime;
runtime.onActivate(() => runtime.ui.put({
  id: "my-feature", kind: "interactive-panel", slot: "chat.after",
  title: "My interactive feature", panelId: "my-panel"
}));
```

Declare `interactive-panel` and `chat.after` in the module's `ui` scope. The user
opens the contributed feature through the panel host; the contribution cannot
substitute a remote URL or another package's panel.

### Dynamic typed tools

Set `dynamicTools: true` to register a tool such as:

```js
const runtime = globalThis.omniRuntime;
runtime.onActivate(() => runtime.registerTool({
  id: "text-stats",
  title: "Text statistics",
  description: "Count the code points in supplied text.",
  actions: [{
    id: "measure",
    description: "Measure text without host access.",
    inputSchema: {
      type: "object",
      properties: { text: { type: "string" } },
      required: ["text"],
      additionalProperties: false
    }
  }]
}, {
  measure: ({ text }) => ({ characters: Array.from(text).length })
}));
```

The host assigns an `extension.<sha256>` identity. A new tool begins at Ask;
registration does not raise an existing Off setting. Inputs are validated before
dispatch using supported local JSON Schema dialects, without remote references,
automatic defaults, asynchronous validation or type coercion.

A handler can call a declared built-in or MCP capability with `runtime.call`.
Nested Off blocks the call; nested Ask and risky Auto require review.
Outer Full is not a bypass. Runtime calls cannot recursively invoke `plugin.*`
or `extension.*` tools.

Use stable request identities when retrying an uncertain call. The same identity
and operands retrieve its retained result; changed operands are rejected. An
uncertain dispatched effect is not repeated automatically. An event callback is
not a transaction: coordinate state with revisions and inspect the actual result.
Large results return `{receipt, state}`; read their complete bytes with
`receipts.read`.

### Runtime lifecycle and saved state

**Stop**, access changes, Unload and recovery retire the session, its tools and
contributions. Activating again creates a fresh JavaScript session. Saved state
and receipts remain available, but a JavaScript stack or unfinished host effect
is not resumed or replayed.

Runtime processes and retained data count toward resource limits. Large state,
history and results use paged reads. Resource pressure may prevent activation
or stop the runtime. State, history and receipts can be included in brain copies
and exports; sessions restart dormant.

## Training-format extensions

Each `trainingFormats` declaration has an `id`, `title`, `description`,
`extensions`, `mediaTypes` and `parser`. Choose the parser type for the data:

| Parser | Behavior |
| --- | --- |
| `"declaration-only"` | Describes a format without parsing it. |
| `{ "kind": "builtin-stream", "format": ... }` | Maps the custom format to an existing Studio parser. |
| `{ "kind": "wasm-stream", "moduleId": ..., "output": "jsonl" }` | Runs an import-free WASM module from `trainingModules`. |
| `{ "kind": "runtime-stream", "moduleId": ..., "output": "jsonl" }` | Runs a dedicated JavaScript parser session from `runtimeModules`. |

Built-in streams cover text, JSON/JSONL, CSV/TSV, Parquet/Arrow, SQLite,
archives/manifests, PDF, images, audio and video. Executable parsers require the
package's `data.training-parser` capability for that format.

Training & Evolution detects built-in formats automatically. An unknown extension
may use one uniquely matched enabled plugin format. A MIME-only declaration or an
override of a known built-in format requires an explicit typed selection:

```ts
{ pluginId, contentSha256, formatId }
```

The extension or observed MIME type must still match. Ambiguous matches, missing
access and changed package/source bytes are rejected. Selecting a parser does not
start learning by itself.

JavaScript parser modules register `globalThis.omniRuntime.registerParser({ push,
drain })`. The host streams ordered input pages and validates complete output.
Parser sessions cannot mount UI, publish dynamic tools, use general module state
or receive raw source paths. Declared host calls still use current tool permissions,
including Ask review. A parser never receives the approval token and cannot approve
itself. WASM parsers have no host-tool, network or filesystem bridge.

For media output, replace `"jsonl"` with a declared media envelope:

```json
{ "kind": "media-assets", "mediaTypes": ["image/png", "audio/wav", "video/mp4"] }
```

The parser sends ordered asset start/chunk/end records. Studio verifies kind,
MIME, size, signature and checksum before native ingestion. Image, audio and video
remain media; an empty asset result schedules no modality update. Source and parser
identities accompany the saved learning receipt, so identical bytes parsed by a
different implementation are not treated as the same learning job.

See [Executable training-format parsers](executable-training-parsers.md) for the
WASM interface and [Runtime training parsers](runtime-training-parsers.md) for the
JavaScript stream interface.

## Documentation learning

Enabling a package for a brain queues its public documentation, declared tool
schemas, capabilities and format information for ordinary learning. This runs
when that brain is already loaded and can accept the work. The Plugins screen
shows pending, running, complete or an error requiring attention.

Executable script, HTML and CSS bytes are not added as tool results or hidden
instructions. A completed receipt means the documentation was processed; useful
tool selection still depends on the brain's learning. Write clear package
documentation with intended uses, inputs, outputs and required permissions.

## Studio integration API

The trusted renderer's `window.omni.plugins` API provides:

| Operation | Purpose |
| --- | --- |
| `list()` / `package(pluginId, hash?)` | List catalog summaries or read the verified package. |
| `installFile()` / `installPackage(value, sourceLabel?)` | Import a package or save a maker draft. |
| `edit(pluginId, baseHash, value)` | Save a new version linked to its installed parent. |
| `activate(pluginId, hash)` | Select a version and turn off its global toggle pending review. |
| `setEnabled(pluginId, enabled, expectedContentSha256, expectedRevision)` | Update the exact version's global toggle. |
| `exportFile(pluginId, hash?)` | Export the canonical package. |
| `instance(brainId, pluginId)` / `setInstanceAccess(request)` | Read or save exact-version access, capability choices and tool levels. |
| `portable(brainId)` | Inspect active and dormant package selections. |
| `openPanel(...)` / `closePanel(...)` | Open or revoke a brain/version-bound interactive view. |
| `panelRequest(request)` / `reviewPanelRequest(request)` | Relay a declared tool call or the user's decision for its pending approval. |
| `panelHistory(...)` / `panelHistoryBytes(...)` / `panelHistorySources(...)` | Read saved panel history, full byte pages and inherited sources. |
| `onEvent(listener)` | Subscribe to catalog, instance-access and capability-learning status. |

The trusted renderer's `window.omni.pluginRuntime` API provides:

| Operation | Purpose |
| --- | --- |
| `activate(request)` / `stop(brainId, sessionId)` | Start or end an exact module session. |
| `list(brainId, page?)` / `history(brainId, page?)` | Read sessions and paged history. |
| `readHistoryEvent(...)` | Read the complete bytes of a saved history event. |
| `stateSources(...)` / `stateConflicts(...)` | Inspect inherited state and conflicting keys. |
| `readSourceState(...)` / `readSourceStateBytes(...)` | Read a value or its complete paged bytes from a selected source. |
| `selectSourceState(request)` | Apply the user's reviewed source choice at the expected revision. |
| `contributions(brainId)` / `invokeContribution(...)` | List UI contributions or deliver a user event to its owning module. |
| `approvals(brainId)` / `review(request)` | Read pending host approvals or submit the user's decision. |
| `onEvent(listener)` | Observe module lifecycle, state and contribution events. |

These trusted renderer APIs are not exposed to plugin code. JavaScript modules
receive `globalThis.omniRuntime`; panels receive `window.omniPlugin`; Python
backend modules receive the context described in the [backend SDK](trusted-backend-addons.md).

Private/current `.omni` exports carry supported package and runtime records.
External imports and full merges retain dormant records without transferring
credentials, pending approvals or live sessions. Local Duplicate/Fork can retain
the selected package, module settings and tool levels without another native-code
approval. Origin exports retain the original state and
omit later plugin selections.

Isolated JavaScript `runtimeModules` do not receive direct Node, Electron Main or
native-code access. Trusted [application modules](full-app-plugins.md) are the
separate full-application JavaScript tier. Use the trusted Python backend tier for engine customization; it requires
compatible installed Python dependencies and does not provide an automatic package
installer. For saved HTML/SVG/canvas output in a conversation, use
[chat artifacts](html-artifacts.md).

## Tool and action icons

Static plugin tools, runtime `registerTool` definitions and their individual
actions accept an optional `icon`. Model-authored tools use the same format.
An action's declared icon takes precedence over its tool's icon; omitting icons
keeps the normal application fallback. Icons are presentation data, not access
grants or executable handlers.

Choose an existing glyph:

```json
{ "kind": "builtin", "name": "code" }
```

Or supply a custom monochrome vector drawn for a fixed 24×24 view box:

```json
{ "kind": "svg", "paths": ["M4 18V6M9 18V10M14 18V3M19 18V8"] }
```

Only SVG path data is accepted—not SVG/HTML markup, attributes, scripts or
image URLs. There may be 1–16 paths, at most 4096 characters per path and 16 KiB
total. Commands, argument counts, arc flags/radii and finite bounded coordinates
are checked. Authored icons remain part of the immutable package/registration
identity; their display metadata is not added to ordinary neural tool schemas.

The shared [`TOOL_ICON_NAMES`](../../src/shared/toolIcons.ts) list is:
`activity`, `agents`, `archive`, `arrow`, `brain`, `chat`, `check`, `chevron`,
`close`, `clock`, `code`, `copy`, `database`, `download`, `expand`, `eye`, `file`,
`fork`, `image`, `info`, `library`, `maximize`, `memory`, `microphone`, `minimize`,
`more`, `pause`, `pencil`, `play`, `plus`, `pulse`, `search`, `send`, `settings`,
`sparkles`, `terminal`, `trace`, `upload`, `video`, `volume`, `warning`, `wave`.
