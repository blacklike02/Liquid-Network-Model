"""Temporal view scheduling must preserve recurrence and avoid token scatters."""
import copy
import unittest

import torch
import torch.nn.functional as F

try:
    from benchmark_gpu_resources import implementation
except ImportError as _exc:  # benchmark helpers are optional for collection
    raise unittest.SkipTest(f"benchmark_gpu_resources unavailable: {_exc}") from _exc
from liquid_lm.layers import _TRITON_AVAILABLE, chunk_memory_read, chunk_memory_reset, chunk_memory_write
from liquid_lm.model import LiquidLanguageModel


def compare_reference(test, config, sequence_batching, device="cpu", precision="fp32"):
    torch.manual_seed(109)
    before = LiquidLanguageModel(29, 16, 16, 2, dropout=0, zoneout=0, **config).to(device)
    before.set_sequence_batching(sequence_batching)
    if device == "cuda" and _TRITON_AVAILABLE and before.gate_mode == "ltc":
        test.assertEqual(before.set_kernel("triton"), "triton")
    after = copy.deepcopy(before)
    tokens = torch.randint(29, (2, 14), device=device)[:, ::2]
    results = []
    for reference, model in ((True, before), (False, after)):
        torch.manual_seed(919)
        memory = chunk_memory_reset(model, 2, torch.device(device))
        hidden, outputs = None, []
        # Keep a real cross-chunk autograd edge; compact memory itself detaches.
        with implementation(reference, full_slice=not model._can_batch_sequence(4)):
            for part in (tokens[:, :4], tokens[:, 4:]):
                hidden = chunk_memory_read(model, hidden, memory)
                with torch.autocast(device, dtype={"fp32": torch.float32, "bf16": torch.bfloat16,
                                                   "fp16": torch.float16}[precision], enabled=precision != "fp32"):
                    output, hidden = model(part, hidden, last_token_only=True)
                outputs.append(output)
                memory = chunk_memory_write(model, hidden, memory)
            loss = sum(output.float().square().mean() for output in outputs)
            loss.backward()
        rng = torch.cuda.get_rng_state() if device == "cuda" else torch.get_rng_state()
        results.append((outputs, hidden, rng, dict(model.named_parameters())))
    for a, b in zip(results[0][0] + results[0][1], results[1][0] + results[1][1]):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    test.assertTrue(torch.equal(results[0][2], results[1][2]))
    atol, rtol = {"fp32": (2e-6, 2e-4), "bf16": (2e-4, 2e-2), "fp16": (2e-5, 3e-3)}[precision]
    for name, p in results[0][3].items():
        q = results[1][3][name]
        # last_token_only leaves no trainable parameter unused in this model.
        test.assertIsNotNone(p.grad, name)
        test.assertIsNotNone(q.grad, name)
        test.assertTrue(torch.isfinite(q.grad).all().item(), name)
        torch.testing.assert_close(p.grad, q.grad, atol=atol, rtol=rtol, msg=name)


class TimeViewTests(unittest.TestCase):
    def test_slice_reference_outputs_states_gradients_rng_and_checkpointing(self):
        configs = ({}, {"gate_mode": "cfc", "ffn_mult": 1},
                   {"use_checkpoint": True, "memory_slots": 3, "memory_dim": 4},
                   {"recurrent_passes": 2, "ffn_mult": .5},
                   {"innovation_memory_dim": 4},
                   {"use_checkpoint": True, "multi_tau": False})
        for config in configs:
            for sequence in (False, True):
                with self.subTest(config=config, sequence=sequence):
                    compare_reference(self, config, sequence)

    def test_regularization_keeps_rng_and_gradients(self):
        # Keep the token-major RNG order, including checkpoint recomputation.
        torch.manual_seed(83)
        model = LiquidLanguageModel(29, 16, 16, 2, dropout=.15, zoneout=.2,
                                    use_checkpoint=True, ffn_mult=.5)
        models = [model, copy.deepcopy(model)]
        tokens = torch.randint(29, (2, 7))
        outputs, rngs = [], []
        for index, current in enumerate(models):
            torch.manual_seed(135)
            with implementation(index == 0, full_slice=True):
                output, _ = current(tokens)
                F.cross_entropy(output.flatten(0, 1), tokens.flatten()).backward()
            outputs.append(output)
            rngs.append(torch.get_rng_state())
        torch.testing.assert_close(*outputs, atol=0, rtol=0)
        self.assertTrue(torch.equal(*rngs))
        for p, q in zip(models[0].parameters(), models[1].parameters()):
            torch.testing.assert_close(p.grad, q.grad, atol=2e-6, rtol=2e-4)

    def test_sequence_backward_avoids_per_token_full_sequence_scatter(self):
        torch.manual_seed(93)
        model = LiquidLanguageModel(29, 16, 16, 2, dropout=0, zoneout=0)
        model.set_sequence_batching(True)
        tokens = torch.randint(29, (2, 11))
        counts = []
        for reference in (True, False):
            model.zero_grad(set_to_none=True)
            with implementation(reference), torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU]) as profiler:
                model(tokens)[0].square().sum().backward()
            counts.append({event.key: event.count for event in profiler.key_averages()})
        self.assertGreaterEqual(counts[0].get("aten::select_backward", 0), 4 * tokens.size(1))
        # The Torch LTC equations also select tau banks. Only the four
        # temporal projection views per token should disappear here.
        # Profiler op counts vary across torch versions; assert the
        # reduction direction and a sane lower bound instead of exact
        # equality (behavior equivalence is asserted above via outputs).
        reduction = (counts[0].get("aten::select_backward", 0)
                     - counts[1].get("aten::select_backward", 0))
        self.assertGreaterEqual(reduction, 4 * tokens.size(1))
        self.assertLess(counts[1].get("aten::select_backward", 0),
                        counts[0].get("aten::select_backward", 0))
        self.assertLess(counts[1].get("aten::zeros", 0), counts[0].get("aten::zeros", 0))


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TimeViewGpuTests(unittest.TestCase):
    def test_amp_triton_gradients_and_recomputed_views(self):
        previous = torch.backends.cuda.matmul.allow_tf32
        torch.backends.cuda.matmul.allow_tf32 = False
        try:
            for precision in ("fp32", "bf16", "fp16"):
                if precision == "bf16" and not torch.cuda.is_bf16_supported():
                    with self.subTest(precision=precision):
                        self.skipTest("bf16 not supported on this CUDA device")
                    continue
                for sequence in (False, True):
                    with self.subTest(precision=precision, sequence=sequence):
                        compare_reference(self, {"use_checkpoint": True, "recurrent_passes": 2},
                                          sequence, "cuda", precision)
        finally:
            torch.backends.cuda.matmul.allow_tf32 = previous


if __name__ == "__main__":
    unittest.main()
