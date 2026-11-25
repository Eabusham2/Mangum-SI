# Saved HTML artifacts

Omni AGI Studio can save a visualization, canvas, local
mini-app, simulation, or other bounded HTML presentation as the completed
result of `studio.artifact.create`. The result stays in the conversation at its
original action position and can be reopened after restart.

This is a local presentation and declared-tool boundary. It is not a general
browser, a Node/Electron extension, a native-code loader, or authority to run
arbitrary setup scripts.

## Use an artifact in chat

Ask for an interactive chart, sketch, simulation, or small app. When the brain creates one, its card appears in the conversation. Open it to use its controls, and return to the same result later from history.

If a control needs a tool action, Studio shows any required approval outside the artifact. Imported or merged artifacts may need review before their tool controls can run.

The brain can also build buttons, choices, and text inputs that propose what
you’ll say next. A response fills an empty chat composer as plain text. If
you’re already typing, the card offers to append it without replacing your
draft. You can edit the text or discard it; only **Send** submits it to the
brain. Ordinary code blocks stay inert.

## Creating an artifact

The `create` action accepts:

| Field | Meaning |
| --- | --- |
| `title` | Visible title, at most 256 characters |
| `html` | Local body markup for controls, SVG, canvas, tables, and text |
| `css` | Optional local styles with no imported or addressed resources |
| `script` | Optional isolated browser script |
| `chatDraft` | Optional opt-in to propose plain chat drafts from a click or key action |
| `tools` | Exact `{toolId, actions}` declarations the script may request |
| `height` | Saved inline height from 160 through 1,200 pixels |

The action is a normal typed Studio tool. It writes one content-addressed
artifact and returns a renderer-safe identity; it does not return the raw HTML
or script to the Studio renderer. Reusing the same source-action identity with
the same canonical content is idempotent. Reusing it with different content is
rejected rather than silently replacing the saved artifact.

Markup may contain local controls, SVG, and canvas elements. It may not contain
script/style document elements, event-handler attributes, forms, frames,
navigation, or addressed resources. CSS may not import or address resources.
The optional script is saved separately and inserted only by the main-owned
artifact host under its exact SHA-256 Content Security Policy.

## Interaction and tool review

Every open gets a fresh random view handle and nonce bound to the current
brain, artifact content hash, and saved revision. The artifact is served from
the dedicated `omni-html-artifact:` scheme in an opaque sandboxed iframe. It
has no preload, Node, filesystem object, credentials, Studio DOM access,
same-origin privilege, device grant, network access, dynamic evaluation,
child frames, workers, or navigation.

A script can call only a tool/action pair listed in the saved declaration.
With `chatDraft: true`, `omniArtifact.proposeChatDraft(text)` proposes up to
16 KiB of plain text from a user interaction. It does not expose chat history,
send a message, or acquire any tool permission.
Main validates the message source, nonce, schema, size, unique request ID,
current artifact revision, and allowlist. It then sends the operation through
the ordinary `ToolExecutor`, so current Off, Ask, Auto, Full, risky-operation,
and cancellation rules still apply. A child never receives an approval token.
When Ask is required, trusted Studio shows the resolved tool, action, and exact
arguments outside the frame. Concurrent requests retain separate review cards.

Closing a view, changing its revision, disposing the host, or replacing the
component aborts pending work and invalidates pending approvals. Completed
external effects keep their truthful receipt; closing a view does not pretend
an already-started external operation never happened.

## Copies, import, recovery, and merge

Artifact registries and canonical content blobs participate in the ordinary
learning-workspace snapshot used by supported copy and `.omni` paths:

- same-owner recovery retains the saved operational state, but no live browser
  handle, nonce, pending request, or approval token is serialized;
- a new owner receives exact presentation bytes and provenance with the
  operational bridge dormant;
- full merge keeps each distinct parent artifact and lineage, also dormant;
- imported or merged interaction can be enabled only through an explicit
  current-owner review of its exact saved revision;
- request idempotency receipts that could carry old authority are not adopted
  as grants for a new owner.

The registry rejects unsupported files, filesystem links, noncanonical
content, missing or unreferenced blobs, changed hashes, wrong owners, and
colliding provenance.

## Renderer API

`window.omni.artifacts` exposes five narrow operations:

| Operation | Purpose |
| --- | --- |
| `open(request)` | Validate a saved identity and return a fresh opaque launch |
| `activate(request)` | Explicitly enable one dormant exact revision |
| `request(request)` | Relay one declared structured tool request |
| `review(request)` | Trusted Studio approves or denies one exact Ask receipt |
| `close(brainId, viewId, nonce)` | Revoke the view and cancel pending work |

The renderer component is `HtmlArtifactView`. It accepts an actual completed
`studio.artifact.create` action event, never arbitrary output that merely looks
similar. Raw saved markup does not cross this API.

## Supported content

Artifacts support local HTML, CSS, SVG, canvas, and isolated scripts. External resources and unrestricted browser or computer access are unavailable inside the frame. Tool interactions use the saved allowlist and your current permissions.

For installable app panels and backend features, see [add-ons](plugins.md).
