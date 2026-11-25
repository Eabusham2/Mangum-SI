# Administrator access

Some computer tasks need administrator privileges. Omni AGI Studio provides an **Administrator access** setting alongside **System shell** in **Tools & permissions**.

## Choose a policy

| Policy | Behavior |
| --- | --- |
| **Off** | Blocks requests through Omni's administrator adapter. |
| **Ask** | Shows the exact command for your approval. |
| **Always** | Allows the adapter to proceed under the brain's other tool policies. |

New brains start with Administrator access Off. Shell permissions and any action reviewer still apply. The operating system can ask for authorization even when Omni's policy is Always.

Use Ask when you want to inspect each elevated command. Ordinary shell access already allows the programs and rights available to your user account.

## Platform requirements

- **Windows:** system PowerShell and UAC handle authorization.
- **macOS:** the system administrator dialog handles authorization through AppleScript.
- **Linux:** an installed `/usr/bin/pkexec`, a graphical polkit agent, and suitable OS policy are required.

Omni does not store your administrator password. If the launcher is missing or authorization is denied, the action reports the failure.

## Stop and uncertain results

Stopping an ordinary launcher cannot guarantee that an already authorized elevated process stopped. Effects that have already happened remain.

If the result is marked **uncertain**, inspect the computer's state before retrying. Omni keeps the operation receipt and does not automatically repeat that request after interruption. Imported brains and copied add-ons need their own local permissions.

## Tool reference

Use `system.shell.capabilities` with empty arguments to inspect the detected launcher and its limitations.

An elevated shell request uses `system.shell.run`:

```json
{
  "command": "the exact command to review",
  "cwd": "/explicit/working/directory",
  "timeoutMs": 60000,
  "elevated": true
}
```

On Windows, supply an absolute Windows directory and PowerShell syntax. Omit `elevated` for ordinary current-user execution.

`system.elevation` is the permission record, not a callable tool. An uncertain effect includes `actionMayHaveOccurred` and `retrySafe: false`. Revoking access invalidates pending approvals.

[Tools and permissions](INTEGRATIONS.md) · [Sandboxes and virtual machines](managed-environments.md)
