# OmniCortex model card template

Every distributed `.omni` checkpoint must include a completed copy of this card in its manifest.

## Identity

- Model/checkpoint name:
- Omni architecture schema:
- Architecture choice and exact saved runtime profile:
- Parameter count:
- Effective weight format:
- Packed sign, shared-scale, connection-state and metadata byte counts:
- Modalities:
- Native ground-up origin receipt:
- Training run checksum:

## Training

- Random initialization seed and native parent lineage:
- Datasets and versions:
- Dataset licenses:
- Tokens/samples/hours:
- Hardware and duration:
- Self-supervised objectives:
- Continual-learning settings:
- Raw archive included:

## Post-training disclosure

- RLHF: **none for official Omni training**
- Preference/reward model: **none for official Omni training**
- Supervised behavioral tuning:
- Synthetic data producers:
- Imported upstream/foundation model: **none (required for whole-brain import)**

Whole-brain packages with an upstream/foundation model, retired Starter/Blank
origin, legacy hybrid, or unknown origin provenance are rejected rather than
described into compatibility. Generated datasets and modality-only packs must
still disclose unknown or preference-trained producers. “No app-level RLHF”
must never be used to hide training-data provenance.

## Evaluation

- Held-out prediction loss:
- Continual-learning retention:
- Idea recall:
- STDP/plasticity checks:
- Text samples:
- Vision/image metrics:
- Audio metrics:
- Video metrics:
- Tool-protocol accuracy:
- Evaluation scope, checkpoint/source identity, operating system and execution device:
- Unrun integration, device and packaging checks:

Mini, Basic, Standard and Ultra are architecture choices, not fixed intelligence ratings.
Standard retains the existing native16 architecture (16 strength levels) with
the six shared regional, attention, dynamics, learning, sensory and completion
refinements.
Ultra combines its 26-level connections and six processing roles with the
23-mechanism architecture. Describe the actual checkpoint's training and
measured behavior separately from these design features.

## Weight representation and storage

Report the checkpoint's actual encoding, not just the number of possible sign
values. A ternary alphabet carries about 1.585 bits of information per value;
that does not include encoding padding, scales, learned connection state,
container headers or runtime memory.

| Architecture | Canonical learned connection representation |
| --- | --- |
| Mini | Packed LittleBit sign factors with separate FP16 scales and, where applicable, a residual factor path. Report the actual packed weight bits per original weight separately from training state, container metadata and runtime memory. |
| Basic | Bit-contiguous 203-bit ranks for each full group of 128 ternary values, with one shared positive FP16 scale per group. No per-connection strength or resistance stream. |
| Standard | Two-bit ternary signs plus four-bit strength (16 levels, native16) and four-bit resistance per contact, with additional row/control and topology state. |
| Ultra | Two-bit ternary signs plus five-bit strength (26 valid levels) and four-bit resistance per contact, with additional row/control and topology state. |

For Basic, eight full groups store 1,024 values in 219 bytes including scales:
1.7109375 bits per value before headers and other state. A single isolated
128-value stream needs 28 bytes because its final code byte is padded. Partial
groups and bias streams have their own size accounting. Standard and Ultra
also pad their separate sign/strength/resistance streams at row boundaries;
parallel contacts require their own state and endpoint metadata. Do not label
any of these complete brains or their process memory as "1.58-bit".

These format descriptions do not establish trained quality or deployment
validation. Basic's codec, CPU matrix operators and component save/restore have
bounded checks; full application and connected-brain lifecycle acceptance
remain unverified. Mini, Basic, Standard and Ultra are architecture choices;
availability does not mean that unrun integration checks passed. Actual
resource, descriptor, permission, ownership and supported-device checks still
apply independently of that availability policy.
Record the actual saved profile and evidence for the checkpoint being shared.
Changing RAM, context or spill settings does not convert that profile or resize
its learned geometry; supported learning-driven growth is a separate operation.
Same-architecture merges preserve retained regions
and parent state; a shared architecture label alone is not a complete merge
eligibility check.

## Known limits

A newly initialized or lightly trained native OmniCortex is not expected to
converse fluently. Ternary effective weights do not make the entire runtime
1.58-bit. Parametric and semantic memories are lossy. Observable personality or
self-report is not evidence of consciousness. Tool execution can affect the
host according to its configured grant.

The native Standard path keeps learned linear, convolutional, embedding, spiking,
normalization-gain, residual-gain, and grown expert-route weights as packed
ternary codes and mutates those codes directly during learning. It does not
retain a full FP32 master copy or Adam moments for those synapses. It decodes
bounded rows/positions for arithmetic; it is not a claim of using BitNet's
training recipe or kernels. Basic has a separate direct radix-3 CPU operator,
and Ultra has its own native weighted-connection operators.
Working activations, fixed normalization and gain bases, liquid activity,
eligibility, and bounded update scratch still use higher precision; they are
not additional learned weight copies. Higher-precision activity does not add
per-contact strength or resistance to Basic. In strengthened v3 substrate
formats, adaptive neuron/assembly vectors also use one shared packed ternary row, with transient
normalized floating reads for VSA math. The v3 persistence and inspector
readers are source-wired, but native learning/recall quality and disk-paged
scaling remain unverified. A floating trainable `nn.Parameter` in the native
module roots fails the packed-runtime audit; v3 VSA rows have their own
canonical packed validation.
Sparse idea links are exact ternary weights and their persisted v3 shards are
packed; live graph records also contain non-weight metadata. The paged v3
writer bounds row buffers and verifies immutable shards, but it still scans
all neuron/assembly metadata on each checkpoint. This is not yet evidence of
low-wear or fast whole-corpus training.

The ternary sign alphabet alone does not describe learned-state storage or the
process's memory footprint. The control schema is incompatible with older
floating-control checkpoints; strict loading rejects them. Packed projections
have source-level checkpointed uint8 output-row resistance, not a resident
FP32/Fisher/anchor model or proof of non-forgetting. The native packed
distributed path currently supports a single rank; synchronized multi-rank
mutation remains an implementation gap.

Code, UI, package and worker-health checks do not establish trained-native
retention or quality. Full native training quality, cold-load speed, GPU/MPS
performance and useful conversation/recall require separate qualification.
Unsupported device or recovery combinations still refuse before proceeding;
normal availability is not blanket GPU, cross-platform or package acceptance.
See the [architecture reference](ARCHITECTURE.md) for current source contracts.
