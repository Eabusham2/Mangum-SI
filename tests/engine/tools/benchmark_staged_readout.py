"""Real-clock staged-target COMPONENT cost with actual RCC, never a brain.

Uses a constructor-free fixed-operator facade, actual ByteTokenizer vocabulary,
one actual attention block/workspace/expert and the real Standard regional
owner. The original target sampler verifies context lookup, private Jacobi
proposals, or a chain or tree with a wrong branch. This reports complete
operation cost, not app tokens/second.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import gc
import importlib
import json
from pathlib import Path
import statistics
import tempfile
import threading
import time
from types import SimpleNamespace

import torch
from tests.engine import test_standard_regional as F


P = F.PACKAGE
N = F.N
G = importlib.import_module(P + ".standard_regional_generation")
I = importlib.import_module(P + ".generation_invocation")
FORWARD = importlib.import_module(P + ".generation_forward")
ROUND = importlib.import_module(P + ".staged_readout_round")
H = importlib.import_module(P + ".generation_history")
O = importlib.import_module(P + ".offload")
D = importlib.import_module(P + ".device_resources")
T = importlib.import_module(P + ".tokenizer")
U = importlib.import_module(P + ".utf8_text_boundary")
SAMPLING = importlib.import_module(P + ".native_token_sampling")


class _AllByteUnavailable(RuntimeError):
    """No all-byte result was measured on this component setup."""


def _literal_children(boundary, tokenizer, token_budget):
    return tuple(token for token in boundary.allowed_token_ids(token_budget)
                 if tokenizer.byte_offset <= token < tokenizer.byte_offset + 256)


@torch.no_grad()
def benchmark(width=64, rounds=3, *, operation_factory=None, lookup=False, jacobi=False, verification=None,
              all_byte_one_step=False):
    if width not in (32, 64, 128): raise ValueError("component width must use a small existing geometry")
    if all_byte_one_step and (lookup or jacobi or verification is not None or operation_factory is not None):
        raise ValueError("all-byte lookahead is a separate, fixed component scenario")
    if jacobi and (lookup or operation_factory is not None):
        raise ValueError("compare the real lookup and Jacobi proposers separately")
    if verification is not None and (verification not in ("chain", "tree") or lookup or jacobi or operation_factory is not None):
        raise ValueError("compare one native verification shape with an explicit wrong branch")
    if all_byte_one_step:
        candidate_unavailable = importlib.import_module(P + ".measured_cooperative_search").CandidateUnavailable
        unsupported_batch = {"no eligible Standard QKV sibling group",
            "staged sibling is not eligible for packed QKV batching", "staged sibling did not consume its exact QKV batch"}

        def unavailable_report(reason):
            return {"mode": "all-byte-one-step", "available": False, "reason": str(reason),
                    "productionEnabled": False}

    with ExitStack() as held:
        directory = Path(held.enter_context(tempfile.TemporaryDirectory(prefix="omni-staged-target-cost-")))
        policy = O.ResourcePolicy(directory, execution_device="cpu", disk_reserve_bytes=0,
            shared_resource_owner_id="staged-native-component-cost", shared_storage_pool_bytes=32 * O.MIB)
        policy.device_resources = D.DeviceResourceManager({"version": 1, "allocations": [],
            "allowStorageSpill": True, "autoIncreaseStorage": False, "storageDirectories": []}, policy=policy)
        status = policy.status(fresh_memory_sample=True)
        if not status["ramAdmissionVerified"] or status["memoryPressure"]:
            if all_byte_one_step:
                return unavailable_report("actual RAM admission cannot qualify this component timing")
            raise RuntimeError("actual RAM admission cannot qualify this component timing")
        try:
            envelope = policy.reserve_ram(8 * O.MIB, "isolated native component/ordinary-output envelope")
        except (O.NeuralStateResourcePause, O.SharedQuotaPause) as error:
            if not all_byte_one_step: raise
            return unavailable_report(error)
        held.callback(envelope.release)
        # Allocate only this fixed-operator facade. Replacing the unused full
        # constructor would itself invalidate the original-module code proof.
        # The source contract separately guards this constructor-free setup.
        decoder = object.__new__(N.OmniDecoder); torch.nn.Module.__init__(decoder)
        decoder.config = SimpleNamespace(d_model=width, d_ff=width * 2, n_heads=4,
            max_seq_len=32, dropout=0., gradient_checkpointing=False)
        decoder.native_core_pager = None
        tokenizer = T.ByteTokenizer()
        with N.native_packed_initialization(torch.Generator().manual_seed(11)):
            decoder.embedding = N.PackedAdaptiveTernaryEmbedding(tokenizer.vocab_size, width, padding_idx=0)
            decoder.global_workspace = N.GlobalWorkspace(width, 8, iterations=1)
            decoder.workspace_strength = N.PackedAdaptiveTernaryScalar(.12)
            decoder.memory_projection = N.PackedAdaptiveBitLinear(width, width)
            decoder.memory_strength = N.PackedAdaptiveTernaryScalar(.15)
            decoder.blocks = torch.nn.ModuleList([N.DecoderBlock(decoder.config)])
            decoder.experts = torch.nn.ModuleList([N.TernaryExpert(width, width * 2)])
            decoder.expert_prototypes = torch.nn.ModuleList([N.PackedAdaptiveBitLinear(width, 1)])
            decoder.final_norm = N.RMSNorm(width)
            decoder.language_head = N.PackedAdaptiveBitLinear(width, tokenizer.vocab_size, bias=True)
            decoder.action_policy = N.ActionPolicyHead(width)
        decoder.standard_regional = F.R.StandardRegionalRevisiting(width, reserve=policy.reserve_ram,
            generator=torch.Generator().manual_seed(19))
        # Known synthetic head gives the context-copy proposer a favorable
        # acceptance case; no fitting/training/model/provider is performed.
        decoder.language_head.fill_ternary_(0)
        bias = torch.zeros((1, tokenizer.vocab_size), dtype=torch.int8)
        bias[0, tokenizer.byte_offset + ord("A")] = 1
        decoder.language_head._packed_forward_bias.copy_(N.pack_ternary_weight(bias))
        decoder.eval()
        envelope.mark_allocated(sum(value.numel() * value.element_size() for value in decoder.buffers()))
        owners = tuple((name, node) for name, node in decoder.named_modules() if isinstance(node, I.GenerationMetadataOwner))
        prefix = tokenizer.encode("AAAA" if lookup or jacobi else "AAA", add_bos=True)
        prepared_byte_count = None

        def operation(staged, *, previous_guesses=None):
            nonlocal prepared_byte_count
            # One proposal-only Jacobi sweep. All revised positions read the
            # *previous* guesses, not the newly proposed earlier positions.
            # Omni has no block verifier yet, so each proposal row costs a
            # private native forward. The original staged verifier must
            # still recompute the actually accepted path with its own RNG.
            jacobi_proposal = (operation(False, previous_guesses=(prefix[-1],) * 2)
                               if staged and jacobi else None)
            frame = I.GenerationInvocation(owners, restored={name: {} for name, _node in owners})
            cache = state = logits = request = round = None
            trials = children = ()
            tokens, samples, readouts, proposed = list(prefix), [], [], []
            generator, boundary = torch.Generator().manual_seed(17), U.Utf8TextBoundary()
            try:
                with frame.activate():
                    if staged:
                        window = torch.tensor([tokens], dtype=torch.long)
                        G.invocation_activity(decoder).prepare(window, generated_length=len(tokens))
                        request = FORWARD.NativeForwardRequest(decoder, window, None, None, use_cache=True)
                        if all_byte_one_step:
                            children = _literal_children(boundary, tokenizer, 2)
                            if not 2 <= len(children) <= 256:
                                raise _AllByteUnavailable("the initial frontier has no eligible byte batch")
                            try:
                                round = ROUND.StandardReadoutRound.from_tree(request, children, (-1,) * len(children),
                                    stop_event=threading.Event(), batched_qkv=True, _benchmark_all_bytes=True)
                            except (candidate_unavailable, O.NeuralStateResourcePause, O.SharedQuotaPause, ValueError) as error:
                                if isinstance(error, ValueError) and str(error) not in unsupported_batch:
                                    raise
                                if any(getattr(error, attr, None) is not None for attr in (
                                        "retirement_owner", "staged_retirement_owner", "cache_fork_retirement_owner",
                                        "readout_retirement_owner", "cleanup_retirement_owner", "cleanup_error")):
                                    raise
                                raise _AllByteUnavailable(error) from error
                            if (round is None or round.batched_qkv_rows != len(children)
                                    or len(round.stages) != 1 + len(children)
                                    or any(stage.logits is None for stage in round.stages)):
                                raise _AllByteUnavailable("the full child set was not batched and ready before the root draw")
                            prepared_byte_count = len(children)
                        elif lookup:
                            round = ROUND.StandardReadoutRound.from_lookup(request, depth=2, stop_event=threading.Event())
                            if round is None or len(round.proposal) != 2:
                                raise AssertionError("real lookup did not produce the intended bounded copy")
                        elif verification is not None:
                            selected, wrong = tokens[-1], tokenizer.byte_offset + ord("B")
                            if verification == "tree":
                                round = ROUND.StandardReadoutRound.from_tree(request,
                                    (wrong, selected, wrong), (-1, -1, 1), stop_event=threading.Event())
                            else:
                                round = ROUND.StandardReadoutRound(request, (selected, wrong), lambda: False)
                            trials = tuple(stage.row.trial for stage in round.stages)
                        else:
                            # The historical fixture uses a favorable prescribed
                            # chain; the Jacobi comparison supplies live guesses.
                            proposal = (jacobi_proposal if jacobi else
                                        tuple(int(window[0, -1]) for _ in range(2)))
                            round = ROUND.StandardReadoutRound(request, proposal, lambda: False)
                    steps = 2 if all_byte_one_step else (3 if previous_guesses is None else len(previous_guesses))
                    for index in range(steps):
                        window = torch.tensor([tokens], dtype=torch.long)
                        target_pick = tokens[-1] if verification == "tree" and index else None
                        if round is not None and verification is not None and index == 2:
                            try: round.deliver(window, target_pick=target_pick)
                            except ValueError as error:
                                refusal = "no tree child" if verification == "tree" else "no longer matches"
                                if refusal not in str(error): raise
                            else: raise AssertionError("wrong proposal unexpectedly took ownership")
                            round.close(); round = None
                            accepted = (True, False, True, False) if verification == "tree" else (True, True, False)
                            if tuple(trial.committed for trial in trials) != accepted or not all(trial.closed for trial in trials):
                                raise AssertionError("wrong branches escaped retirement before serial fallback")
                        if round is not None and all_byte_one_step:
                            prior = cache
                            delivery = round.deliver_to_generation(window, cue=None, retained_cache=prior)
                            if delivery is None:
                                raise AssertionError("a prepared all-byte child did not verify on the live target")
                            logits, cache, state = delivery
                            if prior is not None: round.retire_replaced_cache(prior)
                        elif round is not None: logits, cache, state = round.deliver(window, target_pick=target_pick)
                        else:
                            G.invocation_activity(decoder).prepare(window, generated_length=len(tokens))
                            request = FORWARD.NativeForwardRequest(decoder, window, None, cache, use_cache=True)
                            request.run(lambda: False)
                            logits, cache, state = request.take()
                            request.close()
                        G.commit_generation_result(state)
                        # Exact target projections and committed readout
                        # state, not just the winning token of this fixture.
                        if previous_guesses is None:
                            readouts.append(tuple(value.detach().contiguous().numpy().tobytes() for value in (logits, state)))
                        sampled = SAMPLING.sample_native_token(logits, generator, temperature=.9,
                            top_k=1, noise=.01, text_boundaries=[boundary],
                            remaining_tokens=steps - index if all_byte_one_step else 4)
                        token = int(sampled[0].item())
                        if all_byte_one_step and index == 0:
                            if not tokenizer.byte_offset <= token < tokenizer.byte_offset + 256:
                                raise _AllByteUnavailable("the original first draw was terminal, so no second draw applies")
                            if round is not None and (token not in children or not round.generation_accepts_next(token)):
                                raise AssertionError("the ordinary sampler's literal byte did not select its prepared child")
                        elif previous_guesses is not None:
                            proposed.append(token)
                            token = previous_guesses[index]
                        elif staged and (lookup or jacobi) and index < len(round.proposal) and token != round.proposal[index]:
                            raise AssertionError("fixture did not accept the proposal from the real target")
                        boundary.accept(token)
                        tokens.append(token); samples.append(sampled[1:])
                    if previous_guesses is not None:
                        return tuple(proposed)
                    result = (tuple(tokens), tuple(samples), tuple(readouts), generator.get_state().numpy().tobytes(),
                        boundary.remaining, boundary.minimum, boundary.maximum, boundary.ended)
                return result
            finally:
                if round is not None: round.close()
                if cache is not None: cache.close()
                if request is not None: request.close()
                frame.close_ultra_activity()
                cache = state = logits = request = round = None
                H.retry_generation_history_cleanup()

        if operation_factory is not None:
            operation = operation_factory(decoder, policy, tokenizer, owners, held)

        try:
            expected = operation(False)
            # The optional exhaustive case compares its first wide result in
            # the measured bracket; do not repeat all its children as warmup.
            if not all_byte_one_step and operation(True) != expected:
                raise AssertionError("staged target readout, state or sampling differs from serial")
            timings = []
            for _ in range(rounds):
                sample = []
                for staged in (False, True, False):
                    start = time.perf_counter_ns()
                    value = operation(staged)
                    elapsed = time.perf_counter_ns() - start
                    if value != expected: raise AssertionError("timed staged target changed original seeded result")
                    sample.append(elapsed / 1e6)
                timings.append(sample)
            ratios = [min(a, c) / b for a, b, c in timings]
            report = {"evidence": "constructor-free genuine components with actual RCC; not app throughput",
                "width": width, "vocab": tokenizer.vocab_size, "prefixTokens": len(prefix),
                "targetPrefixes": getattr(operation, "target_prefixes", 2 if all_byte_one_step else 3),
                "proposalSource": ("every legal literal next byte" if all_byte_one_step else "one private Jacobi sweep" if jacobi else
                                   "actual current-token lookup" if lookup else "prescribed fixture"),
                "contextCopyProposalTokens": 0 if all_byte_one_step or jacobi or verification is not None else 2,
                "ordinaryStagedOrdinaryMs": timings,
                "minimumPairedSpeedup": min(ratios), "medianPairedSpeedup": statistics.median(ratios),
                "sameSeedAndUtf8": True, "originalCommitBeforeSampling": True,
                "exactTargetReadoutsAndState": operation_factory is None,
                "includesBodySourceProofCowHeadSamplingAndCleanup": True,
                "productionEnabled": False}
            if all_byte_one_step:
                visible = tokenizer.decode(expected[0][len(prefix):])
                report.update(mode="all-byte-one-step", available=True, preparedChildPrefixes=prepared_byte_count,
                    batchedQkvRows=prepared_byte_count,
                    totalStagedTargetPrefixes=1 + prepared_byte_count, sameVisibleText=True,
                    visibleText=visible, visibleUtf8Bytes=len(visible.encode("utf-8")),
                    rootRemainingTokenBudget=2,
                    batchScope="first decoder block's packed QKV across all children; original per-branch state updates",
                    allChildrenReadyBeforeRootDraw=True, measuredWin=rounds >= 2 and min(ratios) > 1.05)
            if jacobi:
                report["jacobiProposalTokens"] = 2
                report["proposalExtraTargetPrefixes"] = 2
                report["totalStagedTargetPrefixes"] = report["targetPrefixes"] + 2
            if verification is not None:
                report.update(verification=verification, correctiveTargetPrefixes=1,
                    totalStagedTargetPrefixes=5 if verification == "tree" else 4,
                    wrongBranchesRetired=2 if verification == "tree" else 1)
            details = getattr(operation, "report", None)
            if details is not None: report["phaseDetails"] = details
            return report
        except _AllByteUnavailable as error:
            if not all_byte_one_step: raise
            return unavailable_report(error)
        finally:
            gc.collect(); H.retry_generation_history_cleanup()
            decoder.standard_regional.retry_cleanup(); decoder.standard_regional.close()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--all-byte-one-step", action="store_true",
        help="benchmark all legal next-byte children one step ahead; never enable in production")
    args = parser.parse_args(argv)
    print(json.dumps(benchmark(lookup=not args.all_byte_one_step, all_byte_one_step=args.all_byte_one_step), sort_keys=True))


if __name__ == "__main__": main()
