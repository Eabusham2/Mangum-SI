"""Tiny actual Metal sibling verifier, not a trained model or speed claim."""
import importlib
import threading
import unittest
from unittest.mock import patch

import torch

from . import test_standard_regional_mps as M


N, G, I = M.N, M.G, M.I
R = importlib.import_module(M.P + ".generation_forward")
W = importlib.import_module(M.P + ".staged_readout_round")
P = importlib.import_module(M.P + ".staged_readout_projection")
S = importlib.import_module(M.P + ".native_token_sampling")


def _contents(value):
    if type(value) is torch.Tensor:
        return (tuple(value.shape), value.dtype, value.cpu().contiguous().view(torch.uint8).numpy().tobytes())
    if type(value) is M.W.PagedTensorSequence:
        return _contents(value.read(0, value.length, torch.device("cpu")))
    if type(value) is M.W.SavedActivityTensor:
        return _contents(value.restore(torch.device("cpu")))
    if type(value) is dict:
        return {key: _contents(item) for key, item in value.items()}
    if type(value) in (tuple, list):
        return tuple(_contents(item) for item in value)
    return value


def _target(logits, cache, state):
    return _contents((logits, state, cache.length, cache.hidden_sum, cache.memory_hidden,
        cache.neural_state, [(chunk.queries, chunk.mass, chunk.weighted_values) for chunk in cache.workspace],
        [(layer.key, layer.value) for layer in cache.attention]))


@unittest.skipUnless(torch.backends.mps.is_available() and hasattr(torch.mps, "compile_shader"),
    "requires a physical Metal GPU and its native packed shader")
class MpsStagedReadoutCases(unittest.TestCase):
    retire = staticmethod(M.StandardRegionalMpsCases.retire)
    decoder = M.StandardRegionalMpsCases.decoder

    def setUp(self):
        self.addCleanup(torch.set_num_threads, torch.get_num_threads())
        M.StandardRegionalMpsCases.setUp(self)

    @torch.no_grad()
    def test_same_home_sibling_qkv_keeps_actual_metal_target_and_rng(self):
        # Release still-borrowed device views before closing the learned owner.
        self.scope.callback(self.retire)
        decoder = self.decoder()
        decoder.config.d_ff, decoder.config.n_heads, decoder.config.dropout = 4, 1, 0.
        with N.native_packed_initialization(torch.Generator().manual_seed(71)):
            decoder.blocks = torch.nn.ModuleList([N.DecoderBlock(decoder.config)])
            decoder.language_head = N.PackedAdaptiveBitLinear(2, 8, bias=True)
        decoder.language_head.fill_ternary_(0)
        bias = torch.zeros((1, 8), dtype=torch.int8); bias[0, 7] = 1
        decoder.language_head._packed_forward_bias.copy_(N.pack_ternary_weight(bias))
        decoder.to("mps").eval()
        decoder.working_attention_pager = self.pager
        stop = threading.Event()

        def frame():
            value = I.GenerationInvocation(((name, module) for name, module in decoder.named_modules()
                if isinstance(module, I.GenerationMetadataOwner)))
            self.scope.callback(value.close_ultra_activity)
            return value

        def request(tokens, cache):
            window = torch.tensor([tokens], dtype=torch.long, device="mps")
            activity = G.invocation_activity(decoder)
            activity.prepare(window, generated_length=len(tokens))
            return R.NativeForwardRequest(decoder, window, None, cache, use_cache=True)

        def draw(logits, generator):
            sampled = S.sample_native_token(logits, generator, temperature=.9, top_k=1, noise=.01,
                text_boundaries=None, remaining_tokens=4)
            return (int(sampled[0].item()), _contents(sampled), _contents(generator.get_state()))

        def serial(child):
            result, cache = [], None
            generator = torch.Generator(device="mps").manual_seed(17)
            with frame().activate():
                for tokens in ((1, 3), (1, 3, child)):
                    owned = request(tokens, cache)
                    try:
                        owned.run(stop.is_set)
                        logits, cache, state = owned.take()
                        self.scope.callback(cache.close)
                    finally:
                        owned.close()
                    G.commit_generation_result(state)
                    history = G.invocation_activity(decoder).history
                    result.append((_target(logits, cache, state), draw(logits, generator), _contents(history.record())))
            return result

        cpu_rng, device_rng = torch.get_rng_state(), torch.mps.get_rng_state()
        with M.StandardRegionalMpsCases.forbid_cpu_arithmetic():
            losing, expected = serial(6), serial(7)
            tile_devices = []
            original_prepare = P.PreparedStandardReadouts.__init__

            def prepare_batch(prepared, rows, *, _qkv=False):
                original_prepare(prepared, rows, _qkv=_qkv)
                if _qkv:
                    self.assertIs(prepared.owner, decoder.blocks[0].attention.qkv)
                    tile_devices.extend((tile.device.type, tile.shape[0]) for tile in prepared.tiles)

            with frame().activate(), patch.object(P.PreparedStandardReadouts, "__init__", prepare_batch):
                root = request((1, 3), None)
                self.scope.callback(root.close)
                round_ = W.StandardReadoutRound.from_tree(root, (6, 7), (-1, -1),
                    stop_event=stop, batched_qkv=True)
                self.scope.callback(round_.close)
                self.assertEqual(round_.batched_qkv_rows, 2)
                self.assertEqual(tile_devices, [("mps", 2)])
                discarded = round_.stages[1]
                self.assertEqual(_target(discarded.logits, discarded.cache, discarded.state), losing[1][0])
                generator = torch.Generator(device="mps").manual_seed(17)
                cache = None
                for index, tokens in enumerate(((1, 3), (1, 3, 7))):
                    window = torch.tensor([tokens], dtype=torch.long, device="mps")
                    previous = cache
                    delivered = round_.deliver_to_generation(window, cue=None, retained_cache=previous)
                    self.assertIsNotNone(delivered)
                    logits, cache, state = delivered
                    self.scope.callback(cache.close)
                    self.assertFalse(state._standard_regional_trial.committed)
                    G.commit_generation_result(state)
                    round_.retire_replaced_cache(previous)
                    draw_receipt = draw(logits, generator)
                    history = G.invocation_activity(decoder).history
                    self.assertEqual((_target(logits, cache, state), draw_receipt, _contents(history.record())), expected[index])
                    if index == 0:
                        chosen = draw_receipt[0]
                        self.assertEqual(chosen, 7)
                        self.assertTrue(round_.generation_accepts_next(chosen))
                self.assertFalse(discarded.row.trial.committed)
                round_.close()
                self.assertTrue(discarded.row.trial.closed)
        self.assertTrue(torch.equal(cpu_rng, torch.get_rng_state()))
        self.assertTrue(torch.equal(device_rng, torch.mps.get_rng_state()))
