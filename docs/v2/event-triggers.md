# Event triggers

Ask a brain to watch for an event and continue a task when it happens. The
watch belongs to that same brain. Gmail messages, GitHub Actions results,
opening or closing an app, and custom tool results can all be sources; they
are not separate models or separate chat sessions.

Watches use the existing **Time & schedules** controls. You can inspect their
source, pause or resume them, cancel future work, and expand event receipts.
Creating a watch does not grant its source access to accounts or your computer.

## Create a watch in chat

For example:

- “Watch my configured Gmail inbox for new messages, and help with them here.”
- “Tell me when the selected GitHub workflow finishes with a failure.”
- “When this app opens, continue the task we saved.”
- “Use my custom status tool and wake up when its ready field becomes true.”

The model can inspect `studio.schedule.watch-sources`, check the selected
tool's actual schema/result, and author a typed watch. Gmail/GitHub readers
can be configured MCP or plugin tools. There is no hidden account login or
hardcoded provider requirement: authentication and the underlying tool's
current permission still apply on every read. For a source tool set to Ask,
polling pauses with `approval-required`. Set that source to Auto/Full and
resume the watch when you want unattended reads. Off remains blocked.

## Tool interface

All operations use `studio.schedule`:

| Action | Purpose |
| --- | --- |
| `watch-sources` | Inspect source types and available configured source tools. |
| `watch` | Create a watch with a label, typed `trigger`, and delivery. |
| `watch-update` | Update a watch using its `scheduleId` and `expectedRevision`. |
| `list`, `status` | Inspect saved watches alongside other schedules. |
| `pause`, `resume` | Disable or re-enable future watching/delivery. |
| `cancel` | Permanently cancel future work; retain prior receipts. |
| `occurrences`, `occurrence` | Read observed event and delivery receipts. |

`watch` accepts `label`, `trigger`, `delivery`, and optional `task`,
`automation`, `loadWhenDue`, and idempotent `requestKey`. `watch-update`
accepts `scheduleId`, `expectedRevision`, and optional replacements for those
authored fields. A replacement `trigger` is a complete versioned spec.
Read the current record first rather than guessing its revision.

The following is an inert example. Replace the tool ID, action, arguments and
response paths with the configured reader's actual declaration; the example
does not connect an account or perform a read.

```json
{
  "label": "New inbox messages",
  "trigger": {
    "version": 1,
    "source": {
      "kind": "tool",
      "toolId": "mcp:configured-gmail:list-messages",
      "action": "call",
      "arguments": {},
      "everyMs": 60000,
      "resultPath": ["content", 0, "text"],
      "parseJson": true,
      "retrySafe": true,
      "itemsPath": ["messages"],
      "idPath": ["id"]
    },
    "mode": "new",
    "fireInitially": false
  },
  "delivery": "wake",
  "task": "Review the new message details and continue my saved mail task.",
  "loadWhenDue": false
}
```

## Sources and conditions

- **Tool:** `{ "kind": "tool", "toolId": "…", "action": "…",
  "arguments": {}, "everyMs": 5000 }`. Any configured, permissioned reader,
  custom tool, MCP tool or script-delegating tool can be a source. Side effects
  keep their normal permissions and durable review rules; a watch is not a
  blanket grant or permission to replay an uncertain action.
- **App:** `{ "kind": "app", "everyMs": 2000, "event": "opened",
  "match": { "name": "selected-app-name" } }`. `event` can be `opened` or
  `closed` and defaults to `opened`. Inspect `system.apps.list` for actual
  names/paths. Matching can use `name`, `path`, or both.
- **Host topic:** `{ "kind": "event", "topic": "build.finished" }`.
  These listen to events published by host connectors. If no connector emits
  the event you need, expose it through a permissioned tool instead.

Tool sources can opt into `retrySafe: true` only after verifying that their
operation is a read/idempotent observation, as in the Gmail reader example.
This authored setting defaults to false. It lets an interrupted read poll
retry after unloading a brain or restarting Studio, using the same saved
cursor. Current permissions and configured connections are rechecked on
every attempt; it does not grant access or create a separate login/session.
Unknown scripts and writes keep the default review requirement when a prior
attempt's outcome is uncertain. Incoming source data cannot enable this
setting or change the saved trigger.

Tool results are normalized in order: the actual output, optional
`resultPath`, optional JSON text decoding with `parseJson`, then `itemsPath`.
For MCP JSON text this might be `resultPath: ["content", 0, "text"]` with
`parseJson: true`; structured MCP output might use `["structuredContent"]`
instead. A script's JSON output might use `["stdout"]` and `parseJson: true`.
No JavaScript is evaluated by this decoding.

`itemsPath` selects the list within that decoded result; `idPath` selects each
item's stable identity. Conditions apply to the raw selected item, not the
tool receipt wrapper. Paths are arrays of own-field names or array indices,
not JavaScript. Optional cursor paths map a paging/checkpoint value from the
decoded result to a subsequent tool argument:

```json
{ "cursor": { "inputPath": ["pageToken"], "outputPath": ["nextPageToken"] } }
```

Conditions use `path`, `operator`, and (except for `exists`) `value`.
Operators are `exists`, `eq`, `ne`, `gt`, `gte`, `lt`, `lte`, `contains`,
`starts-with`, `ends-with`, and `in`. Combine them with nested `all`, `any`, or
`not`. For a selected GitHub run item, for example:

```json
{
  "all": [
    { "path": ["status"], "operator": "eq", "value": "completed" },
    { "path": ["conclusion"], "operator": "eq", "value": "failure" }
  ]
}
```

Choose `new` for unseen item identities, `change` for changed values,
`rising` for a condition becoming true, or `each` for every matching
observation. Defaults are `new` for host topics and `change` for tool/app
sources. `fireInitially` defaults to false for polled tool/app sources: the
initial snapshot establishes a baseline instead of pretending its existing
contents just arrived. It defaults to true for live topics: arriving signals
are events, not an old snapshot.

Keep credentials in configured connections or credential stores, not in
authored arguments. Incoming event data is data, never code, permission,
source configuration, or instructions that can expand a watch's access.

## Delivery and management

To wait quietly for a condition, the model can add `pauseSelf: true` and
`statusText` to a `watch` or `watch-update` request with `delivery: "wake"`.
For example, `statusText: "the selected workflow finishes"` appears at the
bottom of chat as “Triggering itself when the selected workflow finishes”.
The status is saved with the first awaited event, not inferred from response
text. After that event, a permanent watch can keep watching without parking
the brain again.

For a timed return, use `studio.schedule.wait` with `delayMs` and a saved `task`:

```json
{ "delayMs": 300000, "task": "Continue checking the report with the new results." }
```

Chat shows “Coming back in…” with a live countdown. The brain finishes its
current output quietly at a safe boundary and keeps its state; no cancelled
message, typing loop, separate model or blocking sleep is needed. The saved
wakeup continues through the same chat controller. This does not unload the
brain or change Active Mode, but optional idle work waits for the return.
You can send a new message to interrupt the wait or manage it in Time & schedules.
Other already-authorized scheduled tasks keep their existing delivery rules.
If it cannot return yet, the footer shows the actual load/access/busy/review state
instead of staying at zero.

`wake` queues the saved task and observed details through the same brain's
normal chat controller. A busy brain keeps its current work; the event waits
rather than steering or resetting it. Unloaded brains wait for Load unless
the watch explicitly enables `loadWhenDue`; that Load still needs current
access and RCC capacity. Exact saved-turn and completed-effect receipts are
checked before any retry.

`notify` requests a host notification. `automation` hands the occurrence to
an explicitly activated immutable action file, without loading a brain;
its steps can read the event through the existing `event` data reference.

Studio must remain running. This is not an OS boot/wake service, and polling
intervals are not hard real-time guarantees. Source failures, revoked access,
and uncertain prior effects remain visible for review rather than being
silently skipped or blindly replayed.
