# MCP App display modes

Source added October 18, 2026, using the stable
[Apps 2026-01-26 display contract](https://github.com/modelcontextprotocol/ext-apps/blob/main/specification/2026-01-26/apps.mdx#display-modes).
This extends the existing Electron `McpAppView`; it does not create another app
or browser window.

## Negotiation and actual presentation

The installed presentation relay advertises `inline` and `fullscreen` in
`hostContext.availableDisplayModes`. Without a relay, the host advertises only
inline. The View's declared `appCapabilities.availableDisplayModes` is validated
at initialization. An unavailable mode, including PIP, returns the current
mode; missing declarations do not silently acquire fullscreen support.

`ui/request-display-mode` retains the existing ready-view, exact owner, private
view token, connection policy, cancellation and request-ID deduplication checks.
Main sends a scoped presentation command with a unique operation identity.
The trusted Studio renderer acknowledges the mode actually displayed before
the original request resolves. A refused dialog operation returns inline.
The host sends `ui/notifications/host-context-changed` with the resulting mode.
One live App presentation can occupy fullscreen at a time.

The App surface is a native HTML dialog in the same renderer document. Entering
the top layer and returning inline preserve the existing iframe DOM node,
resource URL, token, App state and connection. The host header remains visible
with Return to chat and Close. Escape returns an App that supports inline to
the chat; a view without an inline return path can be closed. Host Expand is
offered only after a successful handshake declaring both modes. Main remains
responsible for requests made directly by the App.

No native OS fullscreen, PIP window, raw camera/microphone/location/clipboard
grant, App-exposed execution tool or alternate Tasks protocol is added. Existing
tool, resource, data, network and link permissions remain their own boundaries.
No presentation request runs a model, learns content or replays a completed
server operation.

## Ownership and interruption

Commands and context events carry exact brain/view/token identity and a
monotonic host sequence. Old or foreign events cannot alter a replacement view.
Acknowledgements require the current ready view and its pending operation.
Close, connection/account invalidation and host disposal retire presentation
leases, leave fullscreen and discard old acknowledgements. These transient
leases are not saved or exported.

Stopping a pending presentation request restores its previous mode. A missing
renderer acknowledgement returns the previous mode after five seconds and
sends a sequenced restoration event; a later acknowledgement is refused.
This is a presentation deadline, not a tool timeout, automatic approval or
remote cancellation. The renderer's sequence check prevents a failed old
acknowledgement from reversing a newer restoration.

## Development checks

The reusable `tests/e2e/mcp-app-host-main.ts` fixture exercises inline/fullscreen
requests, held or refused acknowledgements, access retirement and restoration.
Its instance marker distinguishes a preserved iframe from a reload. Synthetic
receipts do not represent a neural operation or a real provider response.

Run the fixture only with a dedicated test profile and its configured local
origin. The default fixture origin uses port 5192; `OMNI_MCP_APP_UI_ORIGIN`
selects an existing fixture server, and `OMNI_MCP_APP_UI_DATA` selects its
isolated profile. Never use a production instance directory.

Host/preload contracts and inert dialog tests do not qualify actual Electron
focus, screen-reader behavior, themes or packaged operating-system behavior.
