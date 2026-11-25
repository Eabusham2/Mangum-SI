# Disposable side chat

## What opens

`/ask` and `/side` open the same kind of panel. Trailing text can be its first
question. The main brain can also open a panel for the user through a dedicated
local action. Opening is not a grant of further tool or fork authority. A side
chat cannot open another side chat.

Start a real, private fork of the parent brain from a safe snapshot. Share its
learned state through the existing native fork mechanism. Start with clean
conversation attention and no inherited messages in the panel. A side chat is
not a listed brain, a delegated agent, or a separate provider model.

## While it runs

- Permit multiple turns, with a bounded side-chat context. Retire the oldest
  complete turns as needed to fit, keeping exact turn identities and a separate
  local conversation record for the user's close or merge decision.
- Do not update learned weights or long-term memory, schedule deferred
  learning, enable Best Work, or spawn agents. Enforce these restrictions in
  the native/host turn path, not just in the renderer or a prompt.
- Expose only host-verified read-only operations, subject to the parent's
  existing permissions. A tool name or remote read-only annotation alone is
  not proof. No implicit writes, terminal execution, outgoing messages, or
  mutable tool grants.
- Use existing RCC admission at fork creation and at each send, plus at merge.
  Block dispatch when the current allocation cannot support the operation.
  Never truncate the new message, shrink the main brain, or raise its RCC
  allocation automatically.

## Panel and composer

The panel can float inside the workspace, be resized, or move to a separate
window without opening another fork. Drag it to the left, right, or bottom for
a docking preview that pushes the main workspace out of the way. Releasing
snaps it into that region; releasing elsewhere leaves it floating. Closing a
docked panel animates the main workspace back to its full size. Use the
existing motion preferences and expose equivalent keyboard-accessible controls.

Reuse the main chat composer styling. In both layouts, the text field and its
controls sit inside the same full-width bottom box, in their existing order.
Do not expose unavailable learning or agent actions in the side-chat composer.

## Close and merge

**X** asks whether to **Close** or **Merge to main**. If work is active, first
settle it at an owned boundary; a window must not delete the source being used
by a pending turn or merge.

- **Close**: Save the complete timestamped transcript locally under the
  parent's `sidechat/` folder (including text retired from context), and retire
  the temporary fork. Do not add anything to the parent brain's context,
  learning history, or conversation.
- **Merge to main**: Adopt the complete still-retained side-chat context into
  the **existing parent** through the reviewed native fork-overlay merge. Add
  only the older side-chat messages not covered by that context as separate
  native merge evidence. Use exact source ownership and message/turn coverage
  to distinguish these sets, not a text-match heuristic. Preserve the parent's
  own current context and learned state. The parent's active prompt is not
  replaced, and a transcript is not submitted as a new chat message.

Today's self-fork overlay merge imports learned overlays and replay evidence
but does not merge the source's retained conversation context. Extend the
native reviewed merge with a side-chat-specific retained-context participant
and exact retired-message evidence. Transfer the retained context in native
storage, as a parent-owned segment with original provenance. Reuse only caches
whose ownership and positions are valid; an incompatible derived cache is not
a reason to drop context or copy a divergent cursor over the parent's.

Ordinary **agent self-fork merges** must also transfer their retained context
through the same reviewed native merge. Keep their existing learned-overlay
behavior and skip original spans already present in the parent.

Bind preview and commit to the same side session, parent revision, context
state, and coverage manifest. Recheck the current parent and resource state
under the normal writer. A changed parent, resource refusal, or interrupted
merge keeps the source available for review or a safe retry. Delete the
temporary fork only after the archive or the confirmed merge is durable.

## Alternatives and acceptance

Using a second chat on the parent would not isolate the native state. Sending
the transcript to the parent would not be a brain merge. Creating a new
full-merged brain would not update the selected parent. Use the same-parent
native fork merge and extend it only for the additional context and evidence.

Verify both slash aliases and model-initiated opening; multi-turn rollover
without hidden learning; fail-closed read-only tool access and RCC; all dock
positions and pop-out without duplicating the session; archive-only close; and
exact one-time merge coverage across both retained and evicted turns. Verify the
parent and side chat can both advance before merge without the parent losing
its existing context, and that retries neither duplicate evidence nor dispose
of unmerged work.
