# How an Omni brain uses its abilities

OmniCortex is a persistent learning system inside Omni AGI Studio. Its language,
sensory, imagination, memory and action regions belong to the same saved brain.
They exchange neural representations so that a perceived image, a remembered
relationship, an internal idea and a spoken or written response can influence
one another.

The useful body analogy is a connected set of senses and ways of acting.
Connections provide a route; learning develops the ability to use it. Having an
image region does not by itself teach the appearance of a hand. Having a tool
route does not by itself teach the right tool or arguments. Initial learning
introduces these relationships and Studio's operation, and later experience can
strengthen or revise them.

## One brain with connected regions

Language, perception and media generation use specialized components within
OmniCortex. They are not separate pretrained assistants assigned to different
modalities. Image, audio and video learning contribute to the saved brain's own
regions and their shared idea space. Several learned regions can be active
together; a region that is quiet for one input can become active for another.

How connections are stored depends on the architecture. Mini represents its
projection weights with packed LittleBit factors and scales. Basic stores
ternary values (−1, 0 or +1) with a shared scale per group. Neither format
stores a separate strength or resistance for each contact. Standard and Ultra
weighted connections do record those fields: strength affects the contribution
of a connection, while resistance influences how readily learning changes it.

Parameters, neurons, assemblies and connections are different things. A single
parameter is not one word, one complete idea or necessarily one visible
brain-map point. The Brain map shows the structure or activity recorded by the
selected view.

Human senses, memory and movement are useful analogies for these relationships.
Omni's components are software and learned numerical structures; the analogy
does not establish biological identity or subjective experience.

External teachers, an Assistant side panel and an optional action reviewer are
separately configured services. Their responses and advice are external inputs.
They are not the brain's native imagination or internal thought.

## The brain's ways of acting

OmniCortex has learned routes for the following action kinds:

| Route | What it connects to |
| --- | --- |
| `talk` | Produce language for a conversation or other current task. |
| `ponder` | Continue internal recurrent activity before or during a response. |
| `imagine` | Use the brain's own image, audio or video generation regions. |
| `learn` | Work with selected learning material and the ordinary learning pipeline. |
| `tool` | Request a specific available operation from Studio or a connected service. |
| `agent` | Delegate work to a saved fork of this brain or a configured helper-model agent. |
| `evolve` | Request supported improvement work, subject to its access and promotion controls. |
| `stop` | End the current activity through its supported stopping path. |

The route and any tool arguments are learned selections. This table describes
the available connections; it does not require a fixed sequence of thinking,
tool calls and speech for every message.

Ponder can be silent. It refines current neural activity without requiring a
written reasoning transcript. Any explanation it shares is a report it
produced, not a complete recording of the internal computation. Ponder and
learning are distinct: an inference pass can change the current activity
without itself updating learned connections.

Best Work optionally spends more computation on alternative continuations of
the same brain. It uses additional activity and memory, not a replacement
assistant. An agreement score or selected candidate is not proof that its
answer is correct.

## Sensing, imagining and speaking

Perception turns accepted images, audio or video into neural representations
that can participate in the current activity and ordinary experience learning.
Camera, microphone, screen and file input still need an available source and
the applicable access. A source that is disconnected, unavailable or not yet
read has not been observed.

Imagination works in the other direction: current ideas and learned media
regions produce image, audio or video output. Studio's `modality.imagine`
interface dispatches that native ability and presents its result; that interface
does not make imagination a separate image-generation model. Output detail,
duration and speed depend on learned capability and admitted resources.

A preview is an intermediate output. A completed, retained artifact can be
shared or reopened through its actual saved reference. Spontaneous imagination
can be temporary; recording and retention settings determine what remains
available. A plausible description of an image is different from an image
artifact that has actually been generated.

Voice calls offer native and platform routes. Native input brings raw audio
into this brain's sensory and language activity. Platform input supplies a
speech-recognition transcript. Native output produces a waveform through this
brain; platform output reads its text using text-to-speech. The selected route
and its current availability determine what is being used. At the start of a
desktop call, Automatic input uses raw audio only if the brain supports it,
has more than 200 billion measured parameters and averaged at least 200
generated tokens per second in the last 30 minutes. Otherwise it selects
platform recognition. Automatic output selects the brain's voice above 200
billion measured parameters and platform speech at or below that size. Size
alone does not establish understandable speech.

## Current context and lasting learning

Working context holds current tokens and sensory activity. The neural substrate
and learned parameters retain longer-lived associations. Transient neural
afterimages can become more or less active, settle and become relevant again.
This is continuous activity and adaptation, not a permanent sequence of named
storage stages that every memory must pass through once.

Experience can affect associations while later replay and learning continue to
adapt the brain. The amount of active context is therefore different from the
amount of learned state or saved conversation history. Learning is not a promise
to preserve every source sentence verbatim. An exact quotation or earlier action
result can be checked against retained conversation, task history or a saved
source through the corresponding reader.

**Attach** provides a saved copy for a task. Choosing an attachment alone does
not start a training job; actually reading it can participate in ordinary
experience learning. **Learn** and **Training & Evolution** explicitly process
selected sources. Their saved tasks show progress, source coverage, questions
and rejected material. A completed processing receipt describes work performed,
not guaranteed understanding or reliable future recall.

Skill material can be a `SKILL.md` file, a complete skill folder, a ZIP or a
ZIP-based `.skill` package, including readable references, scripts, templates and
supported media. Instructions and scripts enter as learning material. Importing
them does not run the scripts, install their dependencies or grant the tools
mentioned in their text. Executable plugins and native backend add-ons are a
separate app feature with explicit enablement.

## Using tools and connected services

The current tool catalog describes the operations, arguments and access that
are available to this instance. Stored descriptions help learning; current
discovery and returned status establish what can be used now. A configured
connection, an enabled capability and permission for a particular action are
different things. `studio.settings` can inspect access or open permissions for
review; opening that page does not grant access.

Tools cover files, the web, browser and desktop operation, terminals, generated
files, interactive content, connected apps and learning work. MCP connections
can add service tools, resources and interactive apps. Plugins can add features
and tools; trusted backend modules can also change the actual neural runtime.
Availability depends on the installed, enabled version and the current host.

Common utilities include:

| Need | Available interface |
| --- | --- |
| Current date, local time, UTC or a named time zone | `system.time` |
| Saved user profile fields | `user.info` |
| Current host resources and available sensor readings | `system.stats` |
| One location reading with its timestamp and accuracy | `system.location` |
| Configured place search, reverse lookup and map display | `maps.search`, `maps.display` |
| Arithmetic, units, time-zone and duration conversion | `utility.calculate`, `utility.convert` |
| Reminders, timers, scheduled work and recurring schedules | `studio.schedule` |
| Elapsed time, laps and recorded output performance | `studio.stopwatch` |
| Connected Google, Outlook or Apple/iCloud calendars | `integration.calendar` |

A schedule is saved future work, not a completed reminder. Omni must be running
to deliver it, and a brain wakeup needs the required load option and resources.
The calendar service is separate from local schedules. Calendar writes need a
configured account, current event information and the applicable action access.

A submitted action or job can still be waiting, running, blocked, interrupted
or uncertain. Its returned status and saved result distinguish those states
from completion. A network interruption can happen after a service performed
an action; reviewing the existing receipt before another submission avoids
mistaking missing acknowledgement for proof that nothing happened.

## Resources, hosting and continuity

A brain runs within its selected RAM, accelerator, context and storage budgets.
Growing learned state, longer context, media output and concurrent work all use
resources. Storage spill provides backing for supported data when enabled; it
is not extra physical RAM or a guarantee of the same speed. The runtime's fit
and pressure readings apply to the current host and current work.

Opening a workspace is different from loading the brain. Load admits its
runtime; Unload saves supported activity and releases resources. Resume
continues saved work at a supported boundary. Live device sessions and external
connections may need to be reopened. Stop requests an end to current work; it
does not erase committed learning, delete conversation history or undo an
already completed external action. Queue holds a later message, while Steer
changes the direction of current work.

Self-forking must be enabled for this brain. The main brain and all descendants
share the family's maximum simultaneous agents and resource allocation. Each
child starts from a saved fork, has its own continuing state and returns its
results. Completed children are not automatically merged into the main brain.
Best Work is inherited unless the enabled override permits a per-task choice.
A helper-model agent instead sends its delegated conversation to the selected
local model, CLI or API. It can return messages and request permissioned tools;
its weights are not merged into the parent. Both kinds of agent count toward
the simultaneous-agent limit. An allocation hold can pause work until settings
or resources allow it to continue.

A server-hosted brain uses that server's memory, storage, files, tools and
device permissions. The desktop is its client; local and server RAM are not
pooled. Host time and location describe that host unless another source is
explicitly provided. Closing a client window or losing its connection does not
necessarily stop remote work.

## Examples of connected use

These are illustrative situations, not records of completed actions:

- A person supplies a photograph and asks about it. Perception can contribute
  a sensory representation to the same brain that forms the language reply.
  If it later imagines a variation, that generation uses its own learned media
  regions rather than treating the original photograph as proof of a new output.
- A person provides a skill folder to Learn. The instructions, examples and
  supported references become source material. A later request to execute one
  of its scripts is a separate action through the available tools and access.
- A person asks for a reminder in ten minutes. A saved schedule receipt records
  the timer; its later occurrence records whether delivery or work happened.
- A person asks an uncertain question. The brain may continue internally,
  obtain evidence through an available tool, ask a question or speak when ready.
  The presence of those routes does not prescribe one compulsory sequence.

For everyday controls and setup, see the [user guide](USER_GUIDE.md),
[learning](learning.md), [skills](skill-learning.md), [tools and MCP](mcp.md),
[agents](agent-forks.md) and [remote hosting](remote-hosting.md).
