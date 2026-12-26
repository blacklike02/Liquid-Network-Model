"""Focused references for the opt-in Triton affine chunk scan."""

import copy
import unittest
from unittest.mock import patch

import torch

import liquid_lm.layers as layers


def _sequential_scan(a, b, h0):
    """Independent explicit recurrence used as a CPU reference."""
    states = []
    state = h0
    for t in range(a.size(1)):
        state = a[:, t] * state + b[:, t]
        states.append(state)
    return torch.stack(states, dim=1)


def _grad_inputs(values):
    return [value.detach().clone().requires_grad_() for value in values]


class AffineScanTorchTests(unittest.TestCase):
    def test_torch_scan_matches_sequence_and_all_gradients(self):
        torch.manual_seed(11)
        values = [
            torch.randn(2, 5, 3, dtype=torch.float64) * 0.4,
            torch.randn(2, 5, 3, dtype=torch.float64) * 0.3,
            torch.randn(2, 3, dtype=torch.float64) + 0.5,
        ]
        reference_inputs = _grad_inputs(values)
        actual_inputs = _grad_inputs(values)
        expected = _sequential_scan(*reference_inputs)
        actual = layers._affine_scan(*actual_inputs)
        probe = torch.randn_like(expected)
        expected_grads = torch.autograd.grad(expected, reference_inputs, probe)
        actual_grads = torch.autograd.grad(actual, actual_inputs, probe)
        for got, want in zip((actual, *actual_grads), (expected, *expected_grads)):
            torch.testing.assert_close(got, want, atol=1e-12, rtol=1e-12)

    def test_opt_in_cpu_scan_uses_torch_fallback(self):
        torch.manual_seed(12)
        values = [
            torch.randn(2, 5, 3) * 0.4,
            torch.randn(2, 5, 3) * 0.3,
            torch.randn(2, 3) + 0.5,
        ]
        reference_inputs = _grad_inputs(values)
        actual_inputs = _grad_inputs(values)
        expected = layers._affine_scan(*reference_inputs)
        actual = layers._affine_scan(*actual_inputs, use_triton=True)
        probe = torch.randn_like(expected)
        expected_grads = torch.autograd.grad(expected, reference_inputs, probe)
        actual_grads = torch.autograd.grad(actual, actual_inputs, probe)
        for got, want in zip((actual, *actual_grads), (expected, *expected_grads)):
            torch.testing.assert_close(got, want, atol=0, rtol=0)

    def test_chunk_scan_one_is_unchanged_on_cpu(self):
        torch.manual_seed(13)
        cell = layers.LiquidCell(4, 4, chunk_scan=1, multi_tau=False)
        h = torch.randn(2, 4) + 0.5
        xp = torch.randn(2, 4, 4)
        tx = torch.randn(2, 4, 4)
        probe = torch.randn(2, 4, 4)

        def run(kernel):
            cell.kernel = kernel
            inputs = _grad_inputs((h, xp, tx))
            output = cell.forward_sequence_chunked(*inputs)
            grads = torch.autograd.grad(output, inputs, probe)
            return output, grads

        expected, expected_grads = run("torch")
        actual, actual_grads = run("triton")
        for got, want in zip((actual, *actual_grads), (expected, *expected_grads)):
            torch.testing.assert_close(got, want, atol=0, rtol=0)


@unittest.skipUnless(
    torch.cuda.is_available() and layers._TRITON_AVAILABLE,
    "requires CUDA and Triton",
)
class AffineScanTritonTests(unittest.TestCase):
    @staticmethod
    def _tolerances(dtype):
        return {
            torch.float32: (5e-5, 5e-5),
            torch.float16: (3e-3, 3e-3),
            torch.bfloat16: (3e-2, 3e-2),
        }[dtype]

    def _check_scan(self, values, probe, dtype):
        reference_inputs = _grad_inputs(values)
        actual_inputs = _grad_inputs(values)
        self.assertTrue(layers._affine_scan_triton_supported(*actual_inputs))
        expected = layers._affine_scan(*reference_inputs)
        actual = layers._affine_scan(*actual_inputs, use_triton=True)
        expected_grads = torch.autograd.grad(expected, reference_inputs, probe)
        actual_grads = torch.autograd.grad(actual, actual_inputs, probe)
        atol, rtol = self._tolerances(dtype)
        for got, want in zip((actual, *actual_grads), (expected, *expected_grads)):
            self.assertEqual(got.dtype, want.dtype)
            self.assertTrue(torch.isfinite(got).all().item())
            torch.testing.assert_close(got, want, atol=atol, rtol=rtol)

    def test_forward_and_all_input_gradients(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            if dtype == torch.bfloat16 and not torch.cuda.is_bf16_supported():
                continue
            with self.subTest(dtype=dtype):
                torch.manual_seed(21)
                # T=5 is deliberately not a power of two; h0 is nonzero.
                a = (0.1 + 0.8 * torch.rand(2, 5, 7, device="cuda")).to(dtype)
                b = (0.2 * torch.randn(2, 5, 7, device="cuda")).to(dtype)
                h0 = (0.4 + 0.3 * torch.randn(2, 7, device="cuda")).to(dtype)
                probe = torch.randn(2, 5, 7, device="cuda", dtype=dtype)
                self._check_scan((a, b, h0), probe, dtype)

    def test_noncontiguous_inputs_and_upstream_gradient(self):
        torch.manual_seed(22)
        # Transposed views exercise explicit input strides and contiguous
        # upstream-gradient handling in the custom backward.
        a = (0.1 + 0.8 * torch.rand(2, 7, 5, device="cuda")).transpose(1, 2)
        b = (0.2 * torch.randn(2, 7, 5, device="cuda")).transpose(1, 2)
        h0 = (0.4 + 0.3 * torch.randn(7, 2, device="cuda")).T
        probe = torch.randn(2, 7, 5, device="cuda").transpose(1, 2)
        self.assertFalse(a.is_contiguous())
        self.assertFalse(b.is_contiguous())
        self.assertFalse(h0.is_contiguous())
        self._check_scan((a, b, h0), probe, torch.float32)

    def test_partial_chunks_and_cross_chunk_gradients(self):
        torch.manual_seed(23)
        reference_cell = layers.LiquidCell(4, 4, chunk_scan=3, multi_tau=False).cuda()
        actual_cell = copy.deepcopy(reference_cell)
        actual_cell.kernel = "triton"
        h = torch.randn(2, 4, device="cuda") + 0.5
        xp = torch.randn(2, 7, 4, device="cuda")
        tx = torch.randn(2, 7, 4, device="cuda")
        probe = torch.randn(2, 7, 4, device="cuda")

        def run(cell):
            inputs = _grad_inputs((h, xp, tx))
            output = cell.forward_sequence_chunked(inputs[0], inputs[1], inputs[2], sub_dt=0.7)
            grads = torch.autograd.grad(output, inputs, probe)
            return output, grads

        expected, expected_grads = run(reference_cell)
        with patch.object(
            layers, "_affine_scan_triton_autograd",
            wraps=layers._affine_scan_triton_autograd,
        ) as scan:
            actual, actual_grads = run(actual_cell)
        # 7 = 3 + 3 + 1: the final partial chunk must use the scan too.
        self.assertEqual(scan.call_count, 3)
        for got, want in zip((actual, *actual_grads), (expected, *expected_grads)):
            torch.testing.assert_close(got, want, atol=5e-4, rtol=5e-4)


if __name__ == "__main__":
    unittest.main()
