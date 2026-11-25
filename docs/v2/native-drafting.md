# Native auxiliary drafting evaluation

## Decision

**Experimental and disabled.** There is no app switch or runtime default for
this auxiliary drafting path. The serial prefix verifier still needs one
target-model call per output token. A valid general block verifier, exact
state custody and representative whole-operation benefit are required before
production integration. This is an independent adaptation of published
methods; it does not import a foreign model or floating learned master.

## Primary sources and deliberate adaptation

[DFlash2's official Speculators documentation](https://docs.vllm.ai/projects/speculators/en/latest/user_guide/algorithms/dflash2/)
describes local causal mixing and a predecessor-conditioned low-rank selector.
It explicitly distinguishes its experimental training objective from what
the public inference/checkpoint source establishes. The
[authors' technical description](https://inco.ai/blog/dflash2/) and
[pinned Z Lab inference source](https://github.com/z-lab/dflash/blob/07ebd93db9f472af339b644bb70221ad8428328a/dflash/model.py)
were inspected; their published speed results are not Omni measurements.

[Leviathan et al.](https://arxiv.org/abs/2211.17192), Algorithm 1 and Appendix
A.1, supply the lossless speculative-sampling rule. Given the actual proposal
law `q` and target law `p` at the same prefix, acceptance is `min(1, p/q)`;
rejection samples the normalized positive part of `p-q`. Substituting an
unmodified `p` after rejection biases the result. Top-K/temperature changes
must already be included in each actual law. Matching distributions does not
mean matching ordinary generation's individual seeded output: the algorithms
consume random draws differently.

Omni's independently written `native_draft_evaluation.py` is a **small research
adapter**, not a reproduction of DFlash2's diffusion/attention backbone. It
reads the same brain's packed token embedding and language readout, without
registering or copying another decoder. Its own context projection, position
rows, local two-tap mixing, feed-forward path and selector projections use
native signs, integer strengths/plasticity and ordinary packed learning.
Current target activity conditions its parallel candidate features; a small
selector walks candidate choices. Training uses own-target unary/path
imitation, with training-only teacher-candidate inclusion. Actual proposals
never insert the verifier's answer into their candidate set.

The upstream repository is MIT-licensed. Its notice is preserved in
`licenses/DFlash-MIT.txt`; no upstream code module or weights are imported,
bundled or executed. Research mapping is also recorded in `RESEARCH.md`.

## Actual target-verification boundary

Do not treat one long `target.forward(prefix + guesses)` as a general
verifier. The compatibility expert router can pool an entire window, so
later guesses can affect earlier routes. Current native Standard and Ultra
paths have their own causal expert adapters, but that does not prove that
arbitrary earlier rows have the correct arithmetic, state or effect
boundaries. The constructor-free routing contract checks actual active
expert residuals: the whole-window and shorter-prefix results differ, while
the first causal route and result match the shorter-prefix calculation.
Newly grown zero-output experts cannot demonstrate that negative control.

The evaluated correct path uses the existing incremental `_generation_step`
for each real prefix. It retains no live production cache. Its own cache is
closed at the atomic research-round boundary. This includes re-prefill,
proposal, selection, rejection and cleanup overhead, and prevents the current
test from pretending a transactional block-cache/crop API exists.

A future faster path could compute each verified position's actual running
prefix routing rather than changing the learned brain to force fixed routing.
It would also need exact paged cache frontiers, discard/crop behavior, resource
admission, observations, action receipts and a versioned resumable draft/
verifier cursor. The existing token-boundary cursor must not silently discard
or resample its random draws. None of that runtime integration is claimed here.

### Current-context lookup

The separate Standard staged research runner can propose one chain from
an original, admitted current CPU token window. The helper combines full
copies, longest suffix matches and four-token votes; it keeps no lookup
index, saved text, or cross-request Recall. The bounds limit work done by the
proposer, not the target's context or output. The runner checks each real
target prefix and the caller commits and samples it in the usual order.
If the real pick differs, the caller drops the remaining draft. Shifted,
exact-memory, resumed and Best Pick windows do not enter this lookup runner.
The tree verifier runs a real target request per prefix. Its Standard fixture
with two active experts matches serial readouts, KV state, and regional history;
wrong branches and a Stop before delivery cannot commit a successor.
The standalone lookup improved, but the joined staged component was slower
than serial execution. The [staged benchmark](../../tests/engine/benchmark_staged_readout.py)
includes actual lookup, target projections, commit-before-sampling, and cleanup.
In the small M1 CPU fixture it matched the raw readouts, sampled tokens, and RNG
state but reached only 0.21× serial speed. Live chat does not call that prototype.

The separate owned Standard verifier can now run sibling QKV batching on the
original CPU, Metal, or CUDA/ROCm execution device, without changing its sampler.
CPU-home staging can also borrow a current, already-timed graph NPU projection
receipt. It does not compile an accelerator plan inside a private draft. The
normal decoder stays in use unless the exact-output timing gate passes.

On the M1, [the portable packed component benchmark](../../tests/engine/benchmark_mps_portable_lookahead.py)
matched the serial output, KV state and seeded RNG, but ran at 0.54–0.61× stock
throughput. A separate tiny Standard Metal tree with active regional state also
matched serial exactly and lost the full timing comparison. These are component
results, not Ultra cortex or whole-app timings. Neither result enables lookahead
for those workloads; physical CUDA/ROCm and NPU timings are not implied.

#### Plan status

- [x] Implement the original Standard CPU weight-free lookahead plan.
- [x] Extend exact lookahead to eligible Basic, Ultra, and accelerator paths.
- [x] Measure exact-output lookahead on M1; retain stock on the tested losses.
- [ ] Verify throughput on physical CUDA/ROCm and graph-NPU hardware separately.

## Isolation and bounded scope

Each research round uses separate draft/verifier generators, read-only learned
target/auxiliary state, private cache ownership and restored generation
metadata. It publishes no token callback, action, observation or Ponder text.
An exception, admission failure or interrupted private round restores both
random frontiers and closes the private cache. Shared target embedding/readout
training modes are rejected before auxiliary imitation can mutate them.

The current evaluation supports only static, unmasked, no-logit-noise sampling.
Production UTF-8 publication, live actions/perception, voluntary Ponder,
Best Work and cold resume continue through the existing ordinary path. This
research module is not called by that path. There is no decorative Draft
indicator or unsupported drafting checkbox.

## Component comparison

The opt-in comparison is in
[`tests/engine/benchmark_native_drafting.py`](../../tests/engine/benchmark_native_drafting.py).
It records target and auxiliary state, paired decoder outputs, target-call
counts, resources and timing. Component results cannot establish trained-model
quality or whole-application throughput.

## Focused tests and remaining enablement gate

Thirteen distinct cases in `test_native_draft_evaluation.py` passed across the
focused runs: the initial eleven in 0.514 seconds, mixed shared-head protection
in 0.077 seconds, and the added positive-residual case plus strengthened
post-sampling interruption in 0.069 seconds. These cover actual packed learning,
safe reload, proposal support, acceptance/residual algebra and runtime choice,
neural/global-RNG/metadata isolation, real paged cache cleanup, admission,
private rollback and the expert-routing counterexample.

No default change is authorized. Before any optional production integration,
require a valid general block verifier/cache/cursor contract, sampling and
Stop/Steer/observation equivalence for every supported route, and matching
representative end-to-end speed/retention/resource evidence. The component harness does not authorize weakening those requirements or
replacing the native brain with a foreign model.
