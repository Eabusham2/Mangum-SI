# Learning tasks and fact checking

Use **Training & Evolution** in Omni AGI Studio to teach from material and keep
track of longer learning tasks. Each task retains its sources, instructions,
progress, questions and results so you can return to it later.

For supported formats, starter materials, teachers and standalone training, see
[Training and continual learning](../TRAINING.md).

## Start a learning task

1. Open **Training & Evolution**.
2. Paste material into **Text to learn**, add **Web sources** one URL per line,
   or choose **Add source → Files & media** or **Folder**.
3. Optionally write **Instructions or improvement goal**.
4. For websites, open **Web scope and dates** and review the permitted sites,
   dates and link-following choices.
5. Choose **Learn**.

For example, select a folder of reference documents and enter a goal such as
“Learn the terminology and procedures in these documents. Ask me about
contradictions.” The task may ask questions as it proceeds.

File and folder preparation shows discovered files and hashed bytes. You can
remove a prepared selection before starting, or use **Stop preparation** while
an inventory is being prepared. Selecting a file through Studio supplies the
source access; a path mentioned in a message alone does not.

You can also request learning in Conversation. The brain uses its available
learning tools and permissions. **Learn** is deliberate source learning;
**Attach** supplies material for the current task without starting a training
job merely by selecting it. For a single short fact, use [**Teach** or
`/teach`](USER_GUIDE.md#teach-a-short-fact) to put it into current context and
run ordinary weight learning without asking for a reply.

## Follow a saved task

Choose a task under **Tasks**. The task panel shows its current state and phase.
Expand **Source coverage and saved scope** to inspect each source, processed and
rejected records, processed bytes and the scope used by the task.

| State or control | Meaning |
| --- | --- |
| Queued | The task is saved and waiting for a turn to run. |
| Running | Source or learning work is active; the phase names the operation. |
| Waiting | Read the task's question, approval or other dependency. |
| Paused | Work has stopped at a supported boundary and can be resumed. |
| Stopped | You confirmed **Stop task**. Its committed learning and saved position remain; choose **Resume** to continue. |
| Failed | Read the source or task error before resuming. |
| Complete | The selected work has settled; inspect coverage for rejections. |
| **Pause** | Request a pause while preserving completed learning. |
| **Resume** | Continue using the saved source position and current access. |
| **Stop** | Stop the task without erasing its committed learning or cursor. |

A completed source is a record of processing, not proof of understanding or
reliable future recall. If you want to assess what it learned, ask a concrete
question about the material.

**Training log** holds dated progress and stage events. Browse **Older events**
and **Newer events** for earlier activity. Percentages use available progress
samples; remaining time can stay at “estimating” during a phase with too little
timing information.

## Change instructions while it works

Use **Steer this task**, then **Send steering**. If you also need to change the
website rules, enable **Change this task’s web scope** and edit the displayed
replacement JSON. The form starts with the current rules.

A scope change applies to subsequent admitted work. It does not undo learning
already completed. If another window changed the same task, reload its latest
state before resubmitting an edit.

Questions associated with learning appear in the task workspace. Answer them
there; the task can continue independent work while a dependent question waits.
An answer is task information, not approval for a separate tool action.

## Limit web learning

**Web scope and dates** accepts allowed sites, excluded sites, date bounds and
per-site overrides. Each URL, followed link and redirect must meet the applicable
rules. Unknown publication dates stay unknown.

For example, these per-site rules limit one site to a publication range while
leaving another site's dates unrestricted:

```json
[
  {
    "domain": "docs.example.com",
    "dates": { "from": "2025-01-01", "through": "2025-12-31" }
  },
  { "domain": "reference.example.com", "dates": null }
]
```

Use **Only these sites** as well if those should be the only permitted domains.
Keep **Respect robots.txt** enabled unless you have a reason and permission to
use another access policy.

A crawl saves visited pages and the links still to visit. **Resume** continues
from that list. A web URL submitted with **Learn** is a learning source. If you
want to collect pages without teaching from them, ask in Conversation, for
example: “Collect these URLs in quarantine without learning from them.” Check
**Source coverage and saved scope** for **quarantined, no new learning**.
Quarantine does not undo earlier learning.

## Check selected facts

Ask in Conversation to check specific claims. Supply useful sources and any
domain or date constraints. For example: “Check the dates in this document
against the project's official documentation, and ask me about unresolved
conflicts.”

The task retains collected evidence and findings. Open it under **Training &
Evolution → Tasks** to review them. A finding can be **supported**,
**contradicted**, **mixed** or **undetermined**. Expand **model proposal** to
read the assessment and inspect its cited evidence. To record a different
assessment, open **Add your review**, choose a conclusion, select the evidence
and enter an explanation. **Undetermined** is available even when no evidence
settles the claim.

**Save review** records your assessment alongside the model's; it doesn't teach
a correction. To teach one, enter it in **Correction to learn** when saving
your review, or use a correction in an existing finding. Expand the finding
and choose **Learn correction**. **Correction queued** means a separate
learning task was created; open it under **Tasks** to follow its progress.

Fact-checking and learning use their own tool permissions. Giving a source or
answering a question does not override those permissions.

## Continue after unloading or moving a brain

Unload can wait for a source record or native operation to reach a supported
save point. Use explicit **Load** before continuing the saved task.

Copies, exports and merges can retain task history, selected source bytes,
questions and saved positions. They do not carry live provider logins, tool
approvals or external processes. Review access on the destination. If required
source bytes are missing, Studio asks for the matching source rather than
skipping the unfinished work.

Restoring an earlier recovery point may leave newer source work requiring
review, because that checkpoint predates the learning. Read the displayed
status before resuming.

## Troubleshooting

- **Learn is unavailable:** check the brain's learning permission and loaded
  state, and wait for source preparation to finish.
- **A source failed:** inspect its error and coverage. Check its bytes, decoder
  support and available storage.
- **A task is waiting:** inspect open questions and action approvals.
- **Resume needs files:** provide the exact source identified by the saved task.
- **A correction did not change the brain:** confirm that you chose **Learn
  correction** and that its learning task completed.

Return to the [user guide](USER_GUIDE.md).
