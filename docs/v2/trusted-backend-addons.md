# Native AI backend add-ons

Native backend modules customize how a brain works in Omni AGI Studio. They can
change inference, branch search, parameter updates, recall and training. Authors
write Python and can add their own settings, ticks and modes. A package can
combine these modules with JavaScript features, styles, menus, tools and parsers.

This Python runs inside the actual AI worker with the app's operating-system
access. It can read and write files, launch processes, import engine modules and
make lasting changes to brain data. Enable code you trust and keep a brain backup
before experimenting with learning or memory behavior. JavaScript feature modules
use the separate isolated API in the [plugin guide](plugins.md).

For cloud hosting, app services, windows, menus or other Main-process changes,
combine Python with [full application JavaScript modules](full-app-plugins.md).
They provide full Node/Electron access in the same package, without replacing
the Python worker extension path.

## Create and enable a module

1. Open **Tools & permissions → Plugins → Plugin maker** and expand **Native AI
   backend modules**. You can also use **Import package** to add an author's package.
2. For a new module, add a custom module or an editable starter. Set its name, ID,
   description and Python source.
3. Edit **Settings controls & defaults** if the module needs user controls. Choose
   **Apply schema & defaults to draft** after changing the schema or defaults.
4. Save the package. If editing an installed package, save a new version and select
   it under **Versions**.
5. Enable the exact package globally and for the intended brain, then save instance
   access.
6. Open the package's **Native AI backend modules** controls. Select the modules,
   adjust their settings, and choose **Save backend settings**.

There is no separate native-code approval step, whether you create, paste, import
or retain a package through a brain copy or merge. New modules start off;
importing, editing and saving package code do not enable execution. Select the
modules you want and save their settings. Module selections remain dormant while
global or instance package access is off. Source inspection is optional, not a
second permission gate.

When upgrading an older installation, native modules previously held off by the
old approval system stay off. Enable them and save their normal module settings
if you want to use them; no approval dialog or checkbox is required.

Finish or stop the active operation and any saved chat continuation before changing
backend settings. If another window changes them, use **Reload backend settings**
before saving your next edit.

## Disable or change a module

**Disable all native modules** stops future native admission for that version. A module
can be enabled again by an explicit **Save backend settings**, without an extra review.
Unchecking an enabled module and saving disables that module. These actions do not
reverse earlier learning, tensor writes, files, deletion or other effects.

## Package declaration and settings controls

Native modules live in the optional `manifest.backendModules` list. This example
declares a pass-through module with a checkbox, a number and a choice:

```json
{
  "id": "my-cognition-mode",
  "title": "My cognition mode",
  "description": "Describe the real worker behavior changed by this module.",
  "language": "python",
  "source": "def around_request(ctx, call_next):\n    return call_next()\n",
  "settingsSchema": {
    "type": "object",
    "properties": {
      "customMode": { "type": "boolean", "title": "My custom mode" },
      "depth": { "type": "integer", "minimum": 1, "title": "My depth" },
      "strategy": { "type": "string", "enum": ["ordinary", "my-search"] }
    },
    "required": ["customMode", "depth", "strategy"],
    "additionalProperties": false
  },
  "defaults": { "customMode": false, "depth": 2, "strategy": "ordinary" }
}
```

Boolean properties become ticks. Number/integer, string and enum properties become
fields. **Advanced settings JSON** supports the module's complete declared values,
including nested objects and arrays. Edit the schema to add your own controls or
structures, or permit additional properties for open module-owned configuration.
Local schema references and supported local JSON Schema dialects are allowed.
The host validates defaults and every saved selection without coercing values,
dropping fields or running a module.

Python can inspect and replace real methods, access tensors and optimizers, and
define algorithms beyond the starter examples. The operating system and installed
libraries determine which dependencies and system operations are available.

## Python lifecycle

Each admitted neural request receives a fresh module namespace and settings. Top
level Python runs only at this trusted request boundary. A module must define at
least one of these synchronous hooks:

```python
def activate(ctx):
    # Optional setup before the current request.
    # Return None or a cleanup callable.
    pass

def on_brain(ctx, brain):
    # The actual owner brain, not a proxy or a separate model.
    # Called for an already loaded brain and distinct replacements acquired
    # during this request. Return None or a cleanup callable.
    pass

def around_request(ctx, call_next):
    # Execute the next add-on or engine operation, or supply your own result.
    return call_next()
```

`call_next()` may be called at most once per module/request. A custom multi-branch
algorithm can call the appropriate actual engine methods itself; it must manage
its own branch state, resource use, cancellation and returned result. Calling the
whole host operation repeatedly is not a shortcut for isolated branch execution.

Hooks nest in the host envelope's module order. Teardown runs registered cleanup
callbacks and helper restorations in reverse order, including when activation or
the request raises an error. Asynchronous hooks and unfinished background work are
not automatically awaited or managed.

### Context available to Python

| Member | Meaning |
| --- | --- |
| `ctx.method` | Current worker method, such as `chat`, `train` or `ingest`. |
| `ctx.params` | Mutable parameters for this real request. |
| `ctx.request_id` | Current worker request ID. |
| `ctx.settings` | This module's validated JSON settings. |
| `ctx.worker` | The actual neural worker object. |
| `ctx.worker_globals` | The actual worker module globals dictionary. |
| `ctx.brain` | Current owner brain or `None`; lookup never creates or loads one. |
| `ctx.plugin_id`, `ctx.module_id` | Exact package and module IDs. |
| `ctx.content_sha256`, `ctx.source_sha256` | Immutable package and Python source hashes. |
| `ctx.fingerprint` | Current native-extension identity used by execution compatibility. |

`brain.model`, `brain.memory`, configuration and engine methods are real backend
objects. This is an internal engine surface: authors must follow the installed
source rather than assume every engine attribute is a stable third-party API.

### Optional lossless local adapters

An enabled trusted module can opt in to the installation's Acceleration
setting when it calls its own local adapter. Use the unchanged ordinary
callback as the first argument and supply an accelerated callback only after
its current runtime/device is qualified to produce the same output and effects.

```python
result = ctx.run_lossless_adapter(
    run_ordinary,
    run_qualified_fast if supported else None,
    acknowledge_exact_output=True,
)
```

The exact neural request's host-owned setting selects one callback. Off or an
absent qualified callback uses the ordinary path; a nested request cannot turn
an enclosing Off back On. Errors (including Stop) are not replayed. Old modules
that do not call this method are unchanged. The explicit acknowledgment is the
adapter author's contract, not proof of parity or speed. Omni does not launch a
new provider, grant process/network access, or add a request flag to externally
owned services through this API. The normal trusted module enablement,
resource, cancellation, and cleanup requirements still apply.

### Scoped patches and wrappers

`ctx.patch(target, name, value)` replaces an attribute or dictionary key and
registers restoration of its previous reference. A previously absent entry is
removed at teardown. `ctx.wrap(target, name, factory)` requires an existing callable
and uses `factory(original)` to produce its temporary replacement.

```python
def on_brain(ctx, brain):
    def decorate(original):
        def my_learning(*args, **kwargs):
            # Your filtering, update rule or tracing can go here.
            return original(*args, **kwargs)
        return my_learning

    ctx.wrap(brain, "learn_experience", decorate)
```

These helpers restore references, not arbitrary mutations. Modifying a tensor in
place, calling a learner, saving configuration while a patch is installed, writing
a file or spawning a process can have lasting effects. Replacing a configuration
attribute temporarily also does not prevent engine code from persisting its value
if that code saves during the request. Authors control those effects and their
cleanup; disabling an add-on is not an undo system.

## Editable starter examples

**Branch settings example** temporarily changes `brain.config.best_work_enabled`
and `best_work_exploration_branches`. It exposes a tick and branch-count field for
the brain's scheduler. To implement a different search algorithm, replace or wrap
the relevant engine methods in your own module.

**Learning pause example** wraps the named `learn_experience`,
`_learn_experience_impl`, `consolidate_pending_chat_learning` and `train` entrypoints.
When its pause tick is on, a call to one of those entrypoints fails explicitly.
Other online, structural, modality and direct tensor updates remain possible.
To build a complete learning freeze or a different update rule, cover every path
your module is intended to control.

**Recall experiment** wraps `brain.memory.recall_vector` to return the supplied cue
and no recalled assemblies while its tick is on. It suppresses that path without
deleting stored knowledge. Other recall paths and learned model knowledge remain
available. Its module and setting both start off.

All examples are editable. None permanently deletes data by default.

## Host bridge and execution boundary

The trusted app renderer uses `window.omni.pluginBackend`:

```ts
inspect(brainId, pluginId, contentSha256)
configure({ brainId, pluginId, contentSha256, expectedRevision,
            selections: [{ moduleId, enabled, values }] })
revoke(brainId, pluginId, contentSha256, expectedRevision)
```

The inspection snapshot retains `nativeCodeApprovalRequired: false` for older
clients. The legacy `approveNativeCode` input is not needed and grants no additional
access. `revoke` disables the module selections; it does not manage an approval.
Explicit module enable/save and the ordinary package/instance toggles still apply.
Python receives `ctx`, not this renderer bridge or `globalThis.omniRuntime`.

At an admitted neural request, the host resolves the current package bytes,
instance selections and enabled native modules. It binds source hashes, settings,
catalog/instance/configuration revisions and the brain owner into a checksummed
native envelope. The worker validates that exact envelope before compiling any
Python. Ordinary requests without enabled native access use the
existing path. Metadata, inspection and control RPCs do not execute native modules.

The envelope fingerprint participates in cache/continuation compatibility. A saved
continuation cannot silently resume under changed native source or settings.
Modules run in the Python worker, not Electron's main process; they do not receive
the JavaScript runtime SDK. Their unrestricted Python access makes the module
author responsible for its behavior, resource use and persistent effects.

## Troubleshooting

| Message or behavior | What to do |
| --- | --- |
| All native modules are off | Select the modules you want, then save backend settings. |
| Selections saved but execution is not effective | Enable the exact package globally and for this brain, then enable the desired modules and save their settings. |
| Settings changed | Reload backend settings and review the current values before saving. |
| Inherited settings conflict | Choose and save the settings for this brain. Parent records remain available; no parent is selected automatically. |
| An active operation blocks saving | Finish or stop that operation and any saved continuation, then try again. |
| A Python import fails | Ensure the dependency is available to Omni's actual Python worker. Package import does not install dependencies. |
| Disabling did not restore earlier behavior or data | Scoped reference changes are restored after requests, but learning, file writes and other lasting effects require their own recovery or a backup. |

See [Plugins and custom tools](plugins.md) for package authoring, UI features,
permissions, parser interfaces and sharing.
