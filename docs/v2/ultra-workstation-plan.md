# Ultra Workstation architecture proposal

Status: approved architecture direction, including the 2026-10-28 tier-reform
amendment described below; not a declaration of verified trained capabilities.
This document records the accepted direction and its subsequent design
refinements. It does not change a saved brain or enable a new runtime tier.

Latest merge decision — 2026-11-02 (exact user text):

> only basic can merge with basic, ultra with ultra, standard with standard, an dmark basic or ultra or standard in the model card on homepage

Only same-architecture parents may merge, and the destination keeps that
architecture. This supersedes the suggested mixed-architecture/richer-target
or lossy-conversion alternatives; those are not unfinished requirements.
Keep the existing Home card and styles, showing its actual Basic, Standard or
Ultra architecture. Other reviewed merge settings remain editable.

The user also approved “Preserve and interconnect regions (recommended)” for
Basic→Basic merging: preserve the learned regions in one neural graph with
one sampler/workspace, not separate chat/imagination models. A new save layout
may represent NEW merged Basic brains and their original regional learning-RNG
states. Existing solo Basic, Standard and Ultra brains remain unchanged.

## Scope and invariants

- Add an **Ultra Workstation** tier for the richer architecture described below.
  Size active state and concurrent work from the brain's RCC allocation,
  including supported server/GPU-rental hosting.
- Preserve the existing decoder, associative memory, spiking, liquid and native
  modality components as one interconnected brain with overlapping regions.
- Preserve useful learned state and authenticated saved geometry, working-memory
  records, exact context, paging, source-based training, Best Work and tool
  permissions. The new architecture choices do not silently convert old brains.
- Compact dendritic-style computation is assigned to **Best Pick** (the current
  Best Work branch-selection system) if implemented, under that system's
  enablement and resource budget.
- Combine the existing architecture with a recurrent I–VI-inspired scaffold;
  each role needs actual state, connections and learning behavior.
- The earlier Ultra-only/unchanged-four-tiers scope is superseded by the
  2026-10-28 reform: Basic, Standard and Ultra are architecture choices, with
  Auto/manual hardware configuration kept separate. Standard receives the
  shared refinements: two-way overlapping regional processing, adaptive context
  attention, learned neuron responses/input branches, local/delayed/replay
  learning, same-brain crossmodal feedback, and completion-driven effort.
  Ultra combines them with all 23 mechanisms below. These replace
  the corresponding preset-driven approaches, not the existing Auto planner.
  Basic uses plain BitNet/PrismML-style ternary learned weights, as explicitly
  reaffirmed by the user on 2026-11-01. Per-connection strength/plasticity remain
  in Standard and Ultra, not Basic. Do not reinterpret saved other-tier state.
- Ultra is an explicit new-brain choice; assume no existing brains need
  conversion. Best Pick / Best Work starts enabled in Ultra. Dynamics learn
  internally rather than exposing manual neuron-role or timing controls.
- Source/component verification and full-runtime acceptance are distinct.
  The completed repository checklist was removed at the user's request after
  the source/component review; full-brain/device integration remains unverified.
  The latest user decision enables all three architectures normally without
  an experimental opt-in; it supersedes the earlier verification-based
  availability gate. Unrun full-brain integration remains unverified, and
  actual ownership, resource and unsupported-device checks still apply.
- Use computational abstractions. Literal chemical reactions, hormones,
  tissue maintenance and physical anatomical reconstruction are outside scope.
- A biological resemblance is not evidence of improved capability. Keep
  proposed architectural mechanisms distinct from existing implementations and
  from evidence of trained behavior.

## Basic plain-ternary storage contract — 2026-11-01

The first implementation slice uses a new, independently validated
`omni-basic-radix3-g128-f16` format, version 1. It is not a reinterpretation of
the existing native16/native26 formats or an external pretrained model. Basic
has no learned per-connection strength, resistance, plasticity or parallel
contact arrays. Standard and Ultra retain their richer connection state.

Each group contains at most 128 C-order values from `{-1, 0, +1}` and one
positive finite little-endian FP16 shared scale. A complete group's ternary
rank uses 203 bits; group codes concatenate without per-group byte padding.
For a final partial group of `k` values, use `bit_length(3**k - 1)` bits.
Reject out-of-range ranks, nonzero final padding, invalid scales and unknown
format fields. Matrix and optional bias have separate streams.

For `N` values, exact code bytes are
`ceil((203 * floor(N / 128) + bit_length(3**(N % 128) - 1)) / 8)` and scale
bytes are `2 * ceil(N / 128)`. Thus 1,024 values use 219 bytes, or
1.7109375 bits/value, before headers, indexes and runtime scratch. The ternary
alphabet's information cost is about 1.585 bits; the entire brain is not
claimed to occupy exactly 1.58 bits/parameter. Temporary decoding must be
bounded and admitted; there is no full floating learned-weight master.

Codec/layout controls alone do not establish a working full Basic brain.
Real operators, learned-owner coverage, private learning RNG/atomic updates,
factory, continuation and save/load source joins have source/component evidence,
which must not be substituted for a full-brain execution result. Full-brain
application verification remains unrun, not inferred from those components.
The later explicit availability decision enables Basic normally without an
experimental opt-in; it does not fabricate a successful integration result.

## Proposed mechanisms

1. **Compact dendritic-style computation.** Selected neurons process input
   through a bounded number of independently evolving branches before combining
   their results. If implemented, this belongs to **Best Pick / Best Work** as
   an enhancement to that system, rather than mandatory ordinary processing.

2. **Activity-dependent responsiveness and temporal patterns.** Use recent
   activity to support useful adaptation, pattern detection and selective event
   gating. Reset/recovery state is permitted where the computation needs it;
   do not impose a universal biological refractory interval, human firing-rate
   ceiling, artificial tiredness or declining ability from continued use.

3. **Heterogeneous neuron dynamics.** Different populations can use different
   integration speeds, thresholds, adaptation and recovery behavior without
   assigning fixed semantic concepts to individual neurons.

4. **Time-shaped connection responses.** Incoming activity can rise, persist
   and decay instead of contributing only an immediate weighted value. These
   are computational filters, not required simulations of biological recovery.

5. **Efficient transmission delays.** Relevant pathways can have distinct
   delays represented through bounded event queues or equivalent calculations.
   Do not allocate expensive timing state for every inactive connection or copy
   physical axon lengths/nerve speeds as mandatory wall-clock waiting periods.

6. **History-dependent short-term modulation.** Support temporary gain,
   suppression and recovery where useful for sequence processing, filtering or
   prediction, separately from lasting strength. Do not require artificial
   transmitter-supply depletion, exhaustion or forced connection fatigue.

7. **Computational stability and local competition.** Regulate unstable
   feedback, numerical saturation and unhelpful monopolization through suitable
   activation ranges and inhibitory competition. Preserve existing learned
   connection signs. Do not impose biological health setpoints, equal activity
   across all neurons, calorie conservation or suppression of useful signals
   merely to imitate tissue protection. Silence can be appropriate.

8. **Richer local plasticity.** Extend existing timing-based learning with
   additional recent-activity, receiving-state and branch-local information.

9. **Better delayed credit assignment.** Tag earlier activity so outcomes can
    later strengthen or weaken the relevant contributions. Preserve existing
    gradient learning while evaluating complementary local rules. Decay of a
    temporary eligibility tag means changing temporal relevance, not automatic
    erasure of the learned knowledge.

10. **Knowledge-preserving connectivity refinement.** Refine growth and
    regional connectivity from actual use and interference. Pruning must have a
    computational justification such as redundancy, interference or allocation
    pressure, with retention checks and recoverable state. Age or infrequent
    use alone does not justify deleting useful learned knowledge. Do not
    simulate obligatory cell death, aging or biological turnover.

11. **Stronger fast episodic indexing.** Improve separation of similar
    experiences, contextual binding and completion from partial cues, building
    on existing associative memory and competition.

12. **Richer neural consolidation.** Improve transfer from recent activity into
    durable learned representations alongside existing replay and source-based
    training, according to useful work and available resources rather than
    mandatory sleep or biological exhaustion.

13. **Structured sequence replay.** Support useful temporal replay, including
    compressed or reverse traversal where appropriate, while retaining the
    original recorded order of actual events. No required human-speed replay,
    sleep schedule or circadian impairment.

14. **More persistent recurrent working state.** Improve activity-based
    maintenance, interference handling and regional integration while retaining
    exact context, stored working-memory items and paging.

15. **Multilevel sensory and imagination feedback.** Let processing levels
    refine one another through shared concepts, predictions and error signals.
    Preserve native modality regions and useful compressed interfaces.

16. **Learned spatial representations.** Improve internal representations of
    position, relationships, movement and navigation in images, applications
    and virtual environments. Maps and location tools can supply information.

17. **Resource-aware regional coordination.** Exchange evolving state through
    timestamped events, concurrent work and selective synchronization within
    the configured resource allocation. Regions need not all compute
    continuously merely to resemble living tissue; use appropriate event-driven
    updates, batching and analytic state advancement.

18. **Separate real-world and internal computation time (Ultra only).** Use actual elapsed
    intervals where real sensory input, tools or physical-time dynamics require
    them, including the live sensory path that currently uses an abstract
    `elapsed=1.0`. Keep internal simulation time distinct so computation can
    advance faster than real time, pause, batch or replay without fabricated
    external timestamps or artificial biological-speed waits.

19. **Actual motion sequences in live-video windows (Ultra only).** Use suitable recent
    frames instead of repeating one frame across the affected live-video
    encoder window. Preserve existing uploaded-video processing.

20. **Predictions of action consequences.** Predict how an action changes the
    digital environment, compare predictions with results and use the
    difference for correction and learning. A digital environment/self-model is
    sufficient; hunger, pain, mortality and a physical body are not prerequisites.

21. **Adaptive attention and action gating.** Improve selection, suppression
    and coordination of competing information and actions, building on existing
    gates and action heads without bypassing host permissions.

22. **26 distinguishable strength levels per connection.** Expand the current
    16-level strength representation in Ultra Workstation while preserving sign
    and resistance as separate properties. Existing strength values must remain
    exactly representable; define an explicit codebook rather than blindly
    rescaling learned connections. Preserve independently learned parallel
    contacts. A strength code needs at least five bits rather than the current
    four. Version the encoding, kernels, checkpoints, exports and accounting
    together. This does not define a fourth sign state.

23. **Hybrid I–VI-inspired cortical circuits.** Integrate the existing decoder,
    memory, spiking, liquid and native modality components through a richer
    recurrent scaffold in cortex-like processing regions. Decoder block count
    and these six circuit roles are distinct architectural settings.

    | Role | Proposed computational function |
    | --- | --- |
    | I — Context and feedback integration | Combine regional feedback and context through branch-like processing. |
    | II — Local association | Local recurrent processing, competition and association. |
    | III — Regional exchange | Exchange learned representations between overlapping regions. |
    | IV — Input integration | Receive and refine sensory and other incoming representations. |
    | V — Output formation | Connect internal processing to language, media and action-output pathways. |
    | VI — Feedback and gating | Regulate input flow and feed back to earlier processing stages. |

    Each role has its own state, connections and learning behavior. Existing
    computational modules participate in this scaffold. Do not replace useful
    capabilities solely to match an anatomical label or duplicate independent
    outside AIs to fill the roles.

## Biological constraints removed from the proposal

The previous standalone item 2, mandatory refractory/recovery behavior, is
removed. Useful reset, recovery and event-gating semantics are folded into the
current items 2 and 7 only where their computation calls for them. The remaining
items are renumbered consecutively; strength levels and cortical circuits are
now items 22 and 23.

The following interpretations are also excluded:

- Universal human firing-rate limits and real-time waits imposed solely to
  reproduce nerve conduction or recovery speed.
- Artificial exhaustion, mandatory sleep, circadian loss of ability,
  tissue-protection behavior and biological supply depletion.
- Equal firing-rate targets for every neuron or weakening useful computation
  simply to keep a biological-style activity setpoint.
- Age-based loss of knowledge, forced neural turnover or deletion of useful
  information merely because it is rarely used.
- Obligatory physical anatomy, hunger, pain, aging, mortality or bodily health
  simulation as prerequisites for digital cognition.

This does not remove computational stability, temporal memory, useful
suppression of repetitive activity, causal timing or resource safeguards.
Those can protect useful computation itself. Neither a benefit nor a regression
should be claimed solely from resemblance to biology.

## Compact dendritic computation explained

Feature placement: **Best Pick / Best Work**, if implemented.

A simple point unit combines its incoming weighted values into one total.
A compact dendritic-style unit first processes several input groups in separate
branches. Each branch can retain a little state and respond nonlinearly to its
own combination of inputs; the unit then combines the branch results.

For example, one branch can learn that two inputs must arrive together while
another supplies context that strengthens or suppresses their effect. Two
input arrangements with the same overall sum can therefore produce different
outputs. These roles are learned rather than assigning hard-coded words or
objects to branches. Compact means a few abstract computations, not a detailed
simulation of a cell's physical shape.

## Scientific basis and existing implementation

- [Reduced dendritic computations with Dendrify](https://www.nature.com/articles/s41467-022-35747-8)
  demonstrate computational approximations with a small number of compartments;
  they do not establish an improvement for this architecture.
- [Synaptic precision study](https://elifesciences.org/articles/10778): the
  26-level target is a design choice inspired by a rat hippocampal study, not a
  universal measured strength count for human synapses.
- [Homeostatic mechanisms and computational circuit stability](https://pmc.ncbi.nlm.nih.gov/articles/PMC7533694/)
  study stabilization using experimental data and computational models. Keeping
  useful stabilization while excluding artificial biological health limits is
  this proposal's engineering choice.
- [Existing connection state](../../engine/omni_core/packed_connections.py)
  stores a packed sign, strength 1–16 and resistance 0–15, with parallel contacts.
- [Existing spiking computation](../../engine/omni_core/spiking.py) already has
  membrane activity, spikes and timing-dependent plasticity.
- [Existing decoder](../../engine/omni_core/model.py) remains part of the hybrid
  architecture rather than being discarded.
