# Optional Ponder publication and native-controls UI evidence

Studio can display text that a brain publishes during a voluntary Ponder
action. This note describes that display and the synthetic Electron checks
from October 15, 2026. The preview did not run a brain.

## Genuine publication path

The existing learned argument head may emit `{emit,text?}` only after actual
voluntary recurrent Ponder. No new model, canned explanation, behavioral prompt
or hidden chain-of-thought is introduced. The complete neural report is decoded
before action-first bounded UTF-8 publication begins. Native/main validate
identity, ordering, byte coverage and final checksum. Accepted partial text
survives Stop/failure/detachment without an invented final hash or remainder.

`PonderPresentationLedger` consumes only typed publication frames for a known
same-turn Ponder action. The worker's 32-character hexadecimal action ID
matches `ActionEvent.neuralActionId`, not the host event UUID. A
`publishing` announcement without text is valid and adds no visible prose.

`reconcilePonderPresentation` restores partial custody from saved action
arguments and complete message reports. Longer accepted compatible prefixes
are not silently truncated. Conflicting/invalid saved publications are surfaced.
Settled live copies retire only after exact saved message/action custody exists;
this frees derived renderer memory without dropping uncommitted prefixes or
deleting any history. Completed action publication alone does not fast-forward
the active readable display; terminal/hidden/committed reply boundaries do.
The main action fingerprint excludes report text; no duplicate action is made.
Report JSON is omitted from the ordinary action-arguments snippet and shown as
readable text inside the Ponder action. When its action is outside the current
history window, message-bound text retains a compact Ponder disclosure.

`PonderSelfReportView` has a default-off Readable speed button. It limits only
visible Unicode code points, not inference, reception or other reply tokens.
Terminal/hidden views show every accepted byte immediately; unmount removes
animation frames and does not claim neural cancellation. Silent Ponder remains
silent. Model-emitted prose is a self-report, not verified private thought.

## Focused source evidence

- Five native protocol cases and three main-process cases exercised the
  publication and validation path without invoking a model.
- Eight renderer cases covered the host/native ID distinction, empty
  announcements, preserving accepted partial text, interruption and pacing.
- The operation Auto host and component checks covered the stage map, cached
  layout-range validation, and whether a late Prepare result could override
  an acknowledged Stop. They did not run a device or measure cached decoding.

## Bounded native UI steps

An isolated Electron preview hosted the production controls with synthetic
callbacks. It did not invoke a model or provider, calibrate hardware, train a
brain, or execute a host action.

1. Review → Arm → waiting → Stop: healthy synthetic state transitions; enabling
   happens only on explicit click, not panel opening.
2. Held Prepare → Stop → late result: the control displayed the acknowledged
   Stop while the earlier request settled. Its late result did not re-enable it.
3. Route pagination: Next disappeared on the final page. These were
   synthetic records, not measured qualified hardware routes.
4. Ponder prefix → readable display → second frame → Stop: UI showed a partial
   visible display while the complete synthetic delivery receipt already
   existed; Stop exposed all accepted text. Keyboard Return toggled the focused
   control. This does not prove model emission, live IPC or neural performance.
5. Wide light and 360-pixel dark layouts: the bottom text and receipts
   remained reachable, with no observed overlap or clipped text in those
   states. This was not a full theme, OS or accessibility audit.

The historical preview recorded these captures:

- `test-results/native-operation-ui-2026-10-15/01-wide-light.png`
- `test-results/native-operation-ui-2026-10-15/02-compact-dark-controls.png`
- `test-results/native-operation-ui-2026-10-15/03-compact-dark-ponder.png`
- `test-results/native-operation-ui-2026-10-15/04-compact-dark-bottom.png`

The screenshots show component layout. They do not establish delivery from a
running brain, use in a full conversation, or behavior in a packaged app.
