# Full application plugins

Plugins can extend the entire application: custom cloud infrastructure,
inference routing, tools, menus, windows and UI. One package can combine:

| Module | Runs in | Use it for |
| --- | --- | --- |
| Feature JavaScript | Isolated feature runtime | Buttons, panels, tools and parsers using declared permissions. |
| Native AI backend Python | The actual neural worker | Inference, training, weights, memory and model-internal algorithms. |
| Application JavaScript | Electron Main with full Node access | App services, cloud hosts, backend routing, filesystem/process integrations, windows and unrestricted app extensions. |

**Application modules are not a sandbox.** They have the app's OS authority and
can bypass ordinary tool restrictions, access personal data, change files, make
network requests, launch processes or break the app. Enable only code you trust.
This authority is intentional, not a fixed list of features. Installed libraries,
operating-system permissions and hardware still determine what code can do.

## Make, paste, import and export

1. Choose **Add-ons** in the title bar, even on Home, then **Plugin maker →
   Full application modules**. The existing Plugins page remains available
   inside a brain's Tools & permissions.
2. Add **Custom app module**, **Cloud / inference hook**, or **Window / UI hook**.
   Edit the JavaScript and optional settings schema/defaults. The starters are
   editable pass-through examples, not a list of allowed implementations.
3. Save the package, paste Complete package JSON, or import an author's package.
   Export preserves application, Python and feature modules together.
4. Enable the exact installed package globally. Under **Full application
   modules**, tick the modules you want and choose **Save application settings**.

Importing, pasting, editing and saving source never run it. Module selections
start **Off**, bind the exact package content hash, and remain dormant while
that package/version is globally disabled. There is **no extra approval gate**.
A different version needs its own selections.

Application selections are installation-wide, not limited to the open brain.
Per-brain Python and feature selections remain separate. Finish active work
before changing code that modifies inference or other in-flight services.

## Declaration and settings

Use the optional `manifest.applicationModules` array:

```json
{
  "id": "my-app-extension",
  "title": "My application extension",
  "description": "Explain what the module actually changes.",
  "language": "javascript",
  "source": "module.exports.activate = (ctx) => { return () => {}; };",
  "settingsSchema": {
    "type": "object",
    "properties": { "myMode": { "type": "boolean", "title": "My mode" } },
    "additionalProperties": true
  },
  "defaults": { "myMode": false }
}
```

Settings support ticks, numbers, strings, enums and nested JSON. Schemas/defaults
are validated without running source. Settings are installation-local, not
copied into exported packages. For secrets, use Electron's `safeStorage` and
private local files rather than hardcoding credentials in portable source.

## Lifecycle and real application context

```js
module.exports.activate = async (ctx) => {
  return {
    async invoke(action, args) { return { action, args }; },
    async dispose() { /* Stop your own background work and remove UI here. */ }
  };
};
// Or export module.exports.invoke = async (ctx, action, args) => ...
// activate may instead return a cleanup function or return nothing.
```

| Context member | Meaning |
| --- | --- |
| `ctx.pluginId`, `ctx.contentSha256`, `ctx.moduleId` | Exact admitted package/module identity. |
| `ctx.settings` | Local copy of validated settings; mutations do not save preferences. |
| `ctx.signal` | Aborted on revoke/stop; cooperate with it in long work. |
| `ctx.require(name)` | Full Node/Electron loading, not an import allowlist. |
| `ctx.app` | Real Electron app event emitter. |
| `ctx.services` | Live, real app services, not mocks or a separate model. |
| `ctx.windows.all()` | Current app windows. |
| `ctx.onWindow(fn)` | Existing/future app windows once per module/window. |
| `ctx.on(event, fn)` | Managed app listener. |
| `ctx.on(emitter, event, fn)` | Managed listener on another real emitter. |
| `ctx.patch(target, key, value)` | Replace a reference and register restoration. |
| `ctx.wrap(target, key, factory)` | Wrap a callable using a delegate to current active lower wrappers. |
| `ctx.onCleanup(fn)` | Register reverse-order cleanup. |

Available services include `engine`, `brains`, `repository`, `tools`, `plugins`,
`pluginRuntime`, `pluginBackends`, `remoteHosting`, `resources`, `deviceResources`,
`registry`, `jobs`, `userProfile`, `calendars`, `mcp`, `questions`, `ipc`, `menus`,
`dialogs`, `protocols`, `windows` and `openStudio`. These are internal live
objects: inspect and test the installed version's APIs rather than assuming
every private method is a stable third-party interface.

## Custom cloud and inference

Load your cloud vendor's installed SDK with `ctx.require`, manage its clients,
and expose explicit actions. To connect an existing compatible Omni host:

```js
module.exports.activate = () => {};
module.exports.invoke = async (ctx, action, args) => {
  if (action !== "connectExistingHost") throw new Error("Unknown action");
  return ctx.services.remoteHosting.save({
    name: args.name, endpoint: args.endpoint, token: args.token
  });
};
```

This uses existing authenticated per-brain hosting, not automatic rental.
Your module may implement provisioning or another transport; make paid
operations explicit and manage their shutdown and credentials.

The inference starter wraps the real engine without changing its default work:

```js
module.exports.activate = (ctx) => {
  ctx.wrap(ctx.services.engine, "request", original => function(method, params, ...rest) {
    // Handle selected operations using your own routing/implementation here.
    // Preserve the request, streaming/result and cancellation contracts.
    return Reflect.apply(original, this, [method, params, ...rest]);
  });
};
```

Combine it with [native Python modules](trusted-backend-addons.md) to change
the actual brain's methods, parameters and learning inside its worker. There
is no requirement to substitute another model. Add tools through the existing
feature-runtime SDK or extend the actual tool/schema services from Main code.
The built-in cooperative optimizer only samples its sealed pure operator; it
does not silently replace or repeatedly execute a plugin's custom operator.

## UI, windows and actions

Window hooks run on creation, before their DOM is necessarily loaded:

```js
module.exports.activate = (ctx) => {
  ctx.onWindow(window => {
    const install = () => {
      if (window.isDestroyed() || window.webContents.isDestroyed()) return;
      // Verify the intended app URL, then use executeJavaScript to add DOM,
      // styles or features. Register cleanup for those mutations yourself.
    };
    ctx.on(window.webContents, "did-finish-load", install);
    if (!window.webContents.isLoadingMainFrame()) install();
  });
};
```

Trusted UI code can call the exact module's exported handler:

```js
await window.omni.pluginApplication.invoke({
  pluginId: "your.package", contentSha256: "the exact installed SHA-256",
  moduleId: "my-app-extension", action: "yourAction", args: { value: "input" }
});
```

The bridge accepts trusted Studio calls, including authenticated remote Studio.
It does not give an untrusted website or ordinary isolated feature panel Main
authority.

## Disable and recover

Uncheck modules and save, use **Disable application modules**, or turn the
package off globally. Version changes, removal and shutdown also retire managed
listeners and patches. Nested managed wrappers skip a disabled lower wrapper.

Cleanup restores references, not arbitrary effects. Trained weights, file
writes, cloud resources, raw DOM mutations and unmanaged background work can
persist. Register cleanup and respect `ctx.signal`. Blocking Main code cannot
be forcibly interrupted safely by the host.

If a module prevents normal startup, launch the existing executable with
**`OMNI_DISABLE_APPLICATION_ADDONS=1`** in its environment. Preferences remain
intact and application code stays Off while you inspect/disable selections.
Remove the variable for a later normal launch.

Damaged private preferences fail closed without blocking Studio. Controls show
**Back up damaged settings & reset application modules** only for an exact
recoverable file. The action keeps the original in a private recovery backup
and resets all application module selections to Off; it does not reset brains.

## Register settings for model access

The application service bundle includes `settings` (the Main-owned settings
operation registry) and `interfaceSettings` (the revisioned interface store).
Use `settings.register` with a package-specific operation ID, label, exact
object-root `inputSchema`, `mutates`, `requiresHumanReview`, and `execute`.
Mutations can provide `prepare` with stable current revisions/source data for
the exact approval review. Handlers receive the actual caller `brainId`,
`requestId`, `signal`, and `requireCurrent`; check authority again at a delayed
commit boundary. Do not accept caller-selected owners or expose credentials.

Registered operations are discovered through [settings in chat](app-settings.md)
and use the brain's **Omni interface settings** permission. Registration itself
does not approve a request or run a handler. Source/code activation and access
changes should declare `requiresHumanReview: true`; the existing trusted
application-module source and activation gates remain in place.

Return to [Plugins and custom tools](plugins.md).
