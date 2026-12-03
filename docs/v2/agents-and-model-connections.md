# Agents and model connections

Open **Agents** in Conversation for **Helper models**, **Self-forks**, and their
shared settings. Enable agents and choose a simultaneous-agent limit. Tool
permissions still apply to each action, including user approval where required.

## Two kinds of agent

An **Omni self-fork** is a saved copy of the brain. It can work on a task while
the parent continues, using the same family allocation. Send follow-up messages
from Self-forks; they queue until the child reaches a safe idle boundary. Its
saved replies appear with the task. **Request merge** asks the parent to absorb
the fork's learned state and retained native conversation context through the
existing compatible-architecture merge. The merge keeps the parent's context
and doesn't duplicate inherited turns already present there. If both contexts
won't fit, increase the parent's context allocation and review the merge again;
no context is dropped to force the merge through.
The merge waits until both brains are ready. Finishing a task alone does not
merge it, and the saved source is retained. An interrupted merge is shown as
unconfirmed, not silently repeated.

A **helper-model agent** uses a configured local server, API model, or installed
CLI connection. It has its own conversation and can discover and request Omni
tools through the parent's permissions. Send, Steer, Continue and Cancel remain
available in its task panel. It exchanges messages and results only: its model
weights are never merged into Omni. Cancelling a task does not undo effects
that already completed.

Both kinds of agent use the normal tool permissions, including enabled plugins,
model-created tools and model-visible MCP tools. External agents discover tools
on demand through the same live registry. Self-forks inherit the parent's tool
access and recreate active plugin modules within their own family RCC; account
tokens, running processes and approval tokens are not copied. Off stays Off,
Ask still asks, and a child's stricter setting is retained. Revoking inherited
access also invalidates descendant calls and approvals. Tools created during a
task become discoverable without replacing the running agent.

The brain uses the same agent tool for both choices. Asynchronous `agent.fork`
`spawn` returns a handle; `backend: "helper"` selects the configured helper.
Without that selection it creates an Omni self-fork. The brain can read results,
send messages, and request a self-fork merge when ready. Human approval tokens
are not exposed as model context, and agents cannot approve themselves.

Native forks copy the source's saved context. Agents can message siblings or
send a message to their parent. An active Best Work search receives the message
on every branch; otherwise the message arrives through normal chat when the
parent can run. An agent can ask its parent to spawn from the parent's context
or, for a native agent, that agent's own saved context. The parent uses its
normal permissions and RCC limits to act on the request.

## Reuse a helper connection

Open **Models** in the main app's top bar—even with no brain open—to link a
provider, local server, or CLI account. These model connections and saved model
IDs are app-wide. The same connection can
be used for ordinary assistance or **Run as agent**. Save settings before
starting; changing or revoking a connection invalidates its active agent use.
Inside a brain, enable the assistant or reviewer for that brain. Its conversation,
tool permissions and resource allocation remain separate. Linking an account
does not load a brain or send a request. Previously saved brain connections stay
preserved; **Previously saved connections** can restore one into the shared form
for an explicit save. Imported brains cannot replace an existing app-wide link.

Connections include OpenRouter, OpenUncensored, Z.ai GLM, Ollama, MLX LM, LM Studio, oMLX,
TensorFold, PrismML/Bonsai-compatible and BitNet-compatible servers, llama.cpp,
vLLM, LocalAI, SGLang, and custom compatible endpoints. Qwen is a model choice;
MLX LM or another server supplies its local API. Presets do not install a model
or start a server. Choose an installed model and the actual API base address.
Tool support depends on that model/server implementing the advertised protocol;
unsupported or incomplete responses do not become invented tool results.

OpenUncensored uses its [published API](https://openuncensored.com/docs) at
`https://api.openuncensored.com/v1`, with a provider key entered in **Models**.
Its model list and agent tools use the same permission and
resource boundaries as other API connections.

Named local servers use explicit loopback addresses. Custom hosted APIs require
public HTTPS. Optional keys for configurable endpoints are scoped to the exact
address; they are not silently forwarded to another server. Z.ai and CLI
connections accept manual saved model IDs rather than assuming a model-list API.

## Share context with an external helper

When starting a helper, use **Parent context for this agent**. This choice
applies to that helper, not to every agent using the same model connection.

| Choice | What the helper receives |
| --- | --- |
| **Do not share** (default) | The task you delegate, with no excerpt from the parent conversation. |
| **Rolling** | The permitted excerpt. If it doesn't fit, keep the newest text—for example, the latest revision of an outline. |
| **Truncate middle** | The permitted excerpt. If it doesn't fit, keep its beginning and end—for example, the original goal and latest conclusion. |

The connection’s **Shared context** settings limit what can be included: the
recent user task, recorded replies and action status, and a character budget.
Studio uses recent entries available when the helper starts, not later parent
messages, hidden thoughts, or model weights. Trimming affects the copy sent to
the helper, not the saved chat. A helper delegating to another helper can share
its own recent exchange, not the native parent's chat.

A brain can make the same choice when calling `agent.fork` with
`backend: "helper"`: omit `contextPolicy` or use `"none"` for no parent
context, or choose `"rolling"` or `"truncate-middle"`. Native forks inherit
their source's saved context without this option.

## Claude, Codex and OpenCode CLI sign-in

Install the official CLI, select its connection and use its sign-in controls.
Authentication stays owned by the CLI; Omni does not extract or replay its OAuth
tokens as API keys. CLI native tools are disabled in helper mode. Structured
proposals instead use Omni's permissioned tool dispatcher. An older CLI that
cannot enforce these boundaries must be updated before connecting.

The OpenCode adapter supports stable **2.2.6 and newer 2.x** releases. Sign in
through OpenCode in your terminal with `opencode auth login`, then select
**Check CLI sign-in** in Omni. Enter the exact `provider/model` ID and declare
the RAM reservation: use 0 for remote models or reserve enough for the CLI and
any local models. Omni still charges the CLI process minimum.

OpenCode runs with an isolated text-only agent and private server. Its project
instructions, third-party plugins and MCP configuration are not imported; Omni
supplies the permissioned tools. Managed or foreign settings that prevent this
profile from being verified stop the connection before model execution. This
requires a trusted official CLI, not an operating-system sandbox for arbitrary
executables. See [OpenCode's CLI commands](https://opencode.ai/docs/cli/commands/)
and [permissions](https://opencode.ai/docs/permissions/).

See the official [Codex app-server documentation](https://developers.openai.com/codex/app-server/)
and [Claude CLI reference](https://code.claude.com/docs/en/cli-reference).

## Resource allocation

Omni forks and helpers share the simultaneous-agent cap and selected RCC. Local
server connections need a model-memory reservation; a shared server model is
charged once while each agent's context and tool buffers are separate. This is
admission accounting, not an operating-system memory cap on independently run
servers. Configure those servers' own limits too. CLI processes also need local
memory, even when their model runs online. API agents reserve host buffers, not
the remote model's weights. Provider billing and account limits still apply.

Work pauses near the allocation threshold rather than increasing RCC silently.
Reduce agents or increase allocation, then continue. Incomplete tool proposals
never execute, and interrupted effects are not replayed automatically. Closing
the panel does not cancel background agents; use Cancel or Stop for that task.
