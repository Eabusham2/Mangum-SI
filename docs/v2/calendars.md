# Calendars

Connect Google Calendar, Outlook / Microsoft 365, or Apple / iCloud so you can ask Omni to check your schedule and manage personal events.

Open a brain, go to **Tools & permissions**, and expand **Calendars**. Each connection starts **Enabled** and **Read only**.

## Connect a calendar

Choose **Add calendar**, select a provider, and give the connection a name you will recognize in chat.

| Provider | What to enter | Finish connecting |
| --- | --- | --- |
| Google Calendar | Your registered Desktop app OAuth client ID, plus its desktop client secret if supplied | **Save calendar**, then **Connect** and sign in through your browser |
| Outlook / Microsoft 365 | Your registered mobile/desktop public-client ID, with a loopback redirect enabled | **Save calendar**, then **Connect** and sign in through your browser |
| Apple / iCloud | `https://caldav.icloud.com`, your Apple account name, and an app-specific password | **Save calendar**, then **Verify connection** |
| Other CalDAV services | The service's HTTPS address, account name, and supported password | **Save calendar**, then **Verify connection** |

Google and Outlook connections require a client registration supplied by you or your administrator. Enter the client ID in **Registered client ID**. Outlook uses a public client and does not need a client secret. For iCloud, use an app-specific password rather than your main Apple password.

Saving a connection stores its settings. **Connect** or **Verify connection** completes account authorization. You can use **Cancel sign-in** to stop a pending browser sign-in.

## Use calendars in chat

Examples you can ask for:

- “Show my appointments tomorrow in Chicago time.”
- “Add a personal appointment next Tuesday from 10 to 10:30.”
- “Move that appointment to 11.”
- “Delete the personal event we just created.”

The calendar tool can list connections and calendars, read events within a date range, fetch an individual event, and create, update or delete simple events.

To allow changes, choose **Edit**, turn off **Read only**, save, and connect or verify again. Also give the brain the appropriate **Calendars** tool permission. Account access and the brain's tool permission are both required; **Off** blocks the tool, while **Ask** presents the proposed action for approval.

Use explicit dates and time zones when timing could be ambiguous. An all-day event's end date is exclusive: a one-day event on May 4 ends on May 5. Outlook all-day events also require an explicit supported IANA time zone, such as `America/Chicago`.

Omni checks the current event version before editing or deleting it. If someone has changed it since it was read, read it again before retrying. Meetings, recurring events, and provider-specific event types need their provider's calendar app; Omni's simple-event editor will not flatten them into ordinary events.

## Manage a connection

- **Enabled** makes the saved connection available for permitted use.
- **Read only** prevents event changes.
- **Refresh** updates the local connection list.
- **Disconnect** removes Omni's local account authorization.
- **Remove** deletes the connection from Omni after confirmation. It does not delete provider events.

After disconnecting a CalDAV account, use **Edit** to enter its app-specific password again before **Verify connection**. You can manage provider-side authorizations in the provider's account settings.

Passwords and tokens stay in the native credential store when encryption is available; otherwise they last for the current app session. The connection list identifies that session-only mode. Leave an existing secret field blank to keep its saved value.

Information the brain reads from a calendar can remain in its conversation and learning history. Disconnecting the account does not erase that history. Private brain exports can include saved calendar results, but do not carry working account credentials or permission to reconnect.

## Tool reference

The tool ID is `integration.calendar`.

| Action | Purpose |
| --- | --- |
| `connections` | List configured connections and their current revisions |
| `calendars` | List calendars for a connection |
| `events` | Read events between explicit `timeMin` and `timeMax` values |
| `event` | Read one event and its current version |
| `create` | Create a simple event |
| `update`, `delete` | Change the exact event using its current `etag` |
| `operation` | Inspect a saved write outcome using its `requestId` |

Provider operations name `connectionId` and `expectedRevision`; event operations also name the calendar and, where applicable, event ID. Timed event values include `Z` or a UTC offset. A simple create request looks like:

```json
{
  "connectionId": "my-calendar",
  "expectedRevision": 2,
  "calendarId": "primary",
  "event": {
    "title": "Personal appointment",
    "start": "2030-05-04T10:00:00-05:00",
    "end": "2030-05-04T10:30:00-05:00"
  }
}
```

Use actual IDs and revisions returned by the connection tools. If a write reports an uncertain outcome, inspect the saved operation and provider calendar before repeating it; the original request may have reached the provider.
