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
job merely by selecting it.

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

A crawl saves visited pages and the remaining link frontier. It resumes that
work instead of starting at the first page. A source marked **quarantined, no
new learning** was collected for review without source learning from that task.
Quarantine can be requested through Conversation.

## Check selected facts

Ask in Conversation to check specific claims. Supply useful sources and any
domain or date constraints. For example: “Check the dates in this document
against the project's official documentation, and ask me about unresolved
conflicts.”

The task retains collected evidence and findings. Open it under **Training &
Evolution → Tasks** to review them. A finding can be **supported**,
**contradicted**, **mixed** or **undetermined**. These are the brain's assessments
of the cited evidence. Inspect the sources before relying on a conclusion.

Conflicting evidence remains available. A proposed correction is separate from
a learned correction: choose **Learn correction** after reviewing it to create
an ordinary learning task. An unresolved claim remains unresolved.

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
