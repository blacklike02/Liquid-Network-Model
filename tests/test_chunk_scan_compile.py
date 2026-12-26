"""Opt-in compilation of the Torch chunk-frozen sequence scan."""
import contextlib
import copy
import io
import unittest
from unittest.mock import Mock, patch

import torch

from liquid_lm.cli import build_parser, main
from liquid_lm.model import ARCH_KEYS, LiquidLanguageModel
from liquid_lm.training_graphs import TrainingCudaGraphs


def config(**changes):
    values = dict(
        vocab_size=17, embedding_dim=8, hidden_size=8, num_layers=2,
        dropout=0.0, zoneout=0.0, chunk_scan=4, ffn_mult=0.5,
    )
    values.update(changes)
    return values


def make_pair(**changes):
    torch.manual_seed(123)
    eager = LiquidLanguageModel(**config(**changes))
    return eager, copy.deepcopy(eager)


def compile_chunk(model, seq_len=7):
    ok, mode = model.enable_compiled_step(
        backend="eager", batch_size=2, seq_len=seq_len,
    )
    if not ok:
        raise AssertionError("bounded chunk compilation failed")
    return mode


@unittest.skipUnless(hasattr(torch, "compile"), "torch.compile required")
class ChunkScanCompileTests(unittest.TestCase):
    def tearDown(self):
        # Real backend='eager' compilation still populates Dynamo's global
        # cache. Keep these focused tests from changing later fullgraph tests.
        torch._dynamo.reset()

    def test_same_chunk_scan_outputs_states_and_gradients_match(self):
        eager, compiled = make_pair()
        compile_chunk(compiled, seq_len=7)  # 7 = one full chunk plus a tail.
        self.assertTrue(compiled._has_compiled_chunk_scan())
        self.assertEqual(list(eager.state_dict()), list(compiled.state_dict()))
        self.assertNotIn("compile", ARCH_KEYS)

        tokens = torch.randint(0, 17, (2, 7))
        expected, expected_state = eager(tokens)
        actual, actual_state = compiled(tokens)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        self.assertEqual(len(actual_state), len(expected_state))
        for actual_item, expected_item in zip(actual_state, expected_state):
            torch.testing.assert_close(actual_item, expected_item, rtol=2e-5, atol=2e-6)

        expected.square().mean().backward()
        actual.square().mean().backward()
        eager_params = dict(eager.named_parameters())
        compiled_params = dict(compiled.named_parameters())
        self.assertEqual(list(eager_params), list(compiled_params))
        for name, parameter in eager_params.items():
            other = compiled_params[name]
            self.assertIsNotNone(parameter.grad, name)
            self.assertIsNotNone(other.grad, name)
            torch.testing.assert_close(
                other.grad, parameter.grad, rtol=2e-5, atol=2e-6, msg=name,
            )
        # A separate explicit-state pass checks gradients at the recurrence
        # boundary without making the learned initial states unused.
        eager.zero_grad(set_to_none=True)
        compiled.zero_grad(set_to_none=True)
        eager_hidden = [
            state.detach().clone().requires_grad_()
            for state in eager.initial_hidden(2, torch.device("cpu"))
        ]
        compiled_hidden = [
            state.detach().clone().requires_grad_()
            for state in compiled.initial_hidden(2, torch.device("cpu"))
        ]
        expected_hidden = eager(tokens, hidden=eager_hidden)[0]
        actual_hidden = compiled(tokens, hidden=compiled_hidden)[0]
        expected_hidden.square().mean().backward()
        actual_hidden.square().mean().backward()
        for actual_item, expected_item in zip(compiled_hidden, eager_hidden):
            self.assertIsNotNone(actual_item.grad)
            self.assertIsNotNone(expected_item.grad)
            torch.testing.assert_close(
                actual_item.grad, expected_item.grad, rtol=2e-5, atol=2e-6,
            )

        # Compiled callables are runtime resources, not portable model state.
        copied = copy.deepcopy(compiled)
        self.assertFalse(copied._has_compiled_chunk_scan())

    def test_tail_and_runtime_failure_use_eager_safely(self):
        eager, compiled = make_pair(ffn_mult=0.0)
        compile_chunk(compiled, seq_len=8)
        wrapped = [Mock(wraps=fn) for fn in compiled._chunk_scan_fns]
        compiled._chunk_scan_fns = wrapped

        tail_tokens = torch.randint(0, 17, (2, 7))
        expected_tail = eager(tail_tokens)[0]
        actual_tail = compiled(tail_tokens)[0]
        torch.testing.assert_close(actual_tail, expected_tail, rtol=2e-5, atol=2e-6)
        self.assertEqual([fn.call_count for fn in wrapped], [0, 0])
        self.assertTrue(compiled._has_compiled_chunk_scan())

        production_tokens = torch.randint(0, 17, (2, 8))
        compiled(production_tokens)
        self.assertEqual([fn.call_count for fn in wrapped], [1, 1])

        wrapped[0].side_effect = RuntimeError("injected compiler failure")
        with self.assertWarnsRegex(RuntimeWarning, "using eager"):
            actual = compiled(production_tokens)[0]
        expected = eager(production_tokens)[0]
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        self.assertFalse(compiled._has_compiled_chunk_scan())

    def test_static_layout_guards_cover_carried_states(self):
        eager, compiled = make_pair(num_layers=1, ffn_mult=0.0, local_conv=False)
        compile_chunk(compiled, seq_len=8)
        wrapped = [Mock(wraps=fn) for fn in compiled._chunk_scan_fns]
        compiled._chunk_scan_fns = wrapped
        tokens = torch.randint(0, 17, (2, 8))

        expected, expected_state = eager(tokens)
        actual, actual_state = compiled(tokens)
        torch.testing.assert_close(actual, expected, rtol=2e-5, atol=2e-6)
        self.assertEqual([fn.call_count for fn in wrapped], [1])

        # Production carry is a detached, non-contiguous raw[:, -1] view.
        expected_carry, _ = eager(tokens, hidden=[s.detach() for s in expected_state])
        actual_carry, _ = compiled(tokens, hidden=[s.detach() for s in actual_state])
        torch.testing.assert_close(actual_carry, expected_carry, rtol=2e-5, atol=2e-6)
        self.assertEqual([fn.call_count for fn in wrapped], [2])

        # The same shape with an un-warmed contiguous/detached layout must
        # remain on the eager path rather than silently specializing a graph.
        expected_contiguous, _ = eager(
            tokens, hidden=[s.detach().contiguous() for s in expected_state]
        )
        actual_contiguous, _ = compiled(
            tokens, hidden=[s.detach().contiguous() for s in actual_state]
        )
        torch.testing.assert_close(actual_contiguous, expected_contiguous, rtol=2e-5, atol=2e-6)
        self.assertEqual([fn.call_count for fn in wrapped], [2])
        self.assertTrue(compiled._has_compiled_chunk_scan())

        # Architecture/parameter identity is part of the runtime signature.
        compiled.cells[0].min_tau += 0.01
        compiled(tokens)
        self.assertFalse(compiled._has_compiled_chunk_scan())

    def test_compile_failure_returns_to_eager(self):
        eager, compiled = make_pair(num_layers=1, ffn_mult=0.0)
        with patch("liquid_lm.model._compile_with_mode", side_effect=RuntimeError("no compiler")):
            ok, mode = compiled.enable_compiled_step(
                backend="eager", batch_size=2, seq_len=4,
            )
        self.assertFalse(ok)
        self.assertIsNone(mode)
        self.assertFalse(compiled._has_compiled_chunk_scan())
        tokens = torch.randint(0, 17, (2, 4))
        torch.testing.assert_close(compiled(tokens)[0], eager(tokens)[0])

    def test_sequential_and_generation_keep_step_compilation(self):
        sequential = make_pair(num_layers=1, ffn_mult=0.0, local_conv=False,
                               chunk_scan=1)[1]
        ok, _ = sequential.enable_compiled_step(backend="eager", batch_size=1)
        self.assertTrue(ok)
        self.assertIsNotNone(sequential._step_fn)
        self.assertFalse(sequential._has_compiled_chunk_scan())
        sequential_step = Mock(wraps=sequential._step_fn)
        sequential._step_fn = sequential_step
        sequential(torch.randint(0, 17, (1, 3)))
        self.assertEqual(sequential_step.call_count, 3)

        generation = make_pair(num_layers=1, ffn_mult=0.0, local_conv=False)[1]
        ok, _ = generation.enable_compiled_step(
            backend="eager", batch_size=1, inference=True,
        )
        self.assertTrue(ok)
        self.assertIsNotNone(generation._step_fn)
        self.assertFalse(generation._has_compiled_chunk_scan())
        generation.eval()
        generation_step = Mock(wraps=generation._step_fn)
        generation._step_fn = generation_step
        with torch.inference_mode():
            generation(torch.randint(0, 17, (1, 3)), last_token_only=True)
        self.assertEqual(generation_step.call_count, 3)


class ChunkScanCompileGuardTests(unittest.TestCase):
    def test_compile_is_opt_in_and_training_graphs_reject_it(self):
        args = build_parser().parse_args([])
        self.assertFalse(args.compile)
        self.assertNotIn("compile", ARCH_KEYS)
        model = LiquidLanguageModel(**config(num_layers=1, ffn_mult=0.0))
        model._chunk_scan_fns = [lambda *args: None for _ in model.cells]

        # The compiled-callable guard runs before CUDA device validation, so
        # this tests rejection without attempting a GPU capture.
        with self.assertRaisesRegex(ValueError, "compiled chunk scan"):
            TrainingCudaGraphs(model)

        with patch("sys.argv", [
            "echo", "--train-cuda-graphs", "--compile", "--chunk-scan", "4",
            "--device", "cpu",
        ]), contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as raised:
                main()
        self.assertEqual(raised.exception.code, 2)

    def test_checkpoint_and_triton_do_not_select_chunk_compilation(self):
        checkpointed = LiquidLanguageModel(**config(use_checkpoint=True))
        with patch.object(checkpointed, "_enable_compiled_chunk_scan") as chunk_compile, \
                patch.object(checkpointed, "_enable_compiled_step_legacy", return_value=(False, None)) as step_compile:
            checkpointed.enable_compiled_step(backend="eager")
            chunk_compile.assert_not_called()
            step_compile.assert_called_once()

        triton = LiquidLanguageModel(**config())
        triton._kernel = "triton"
        for cell in triton.cells:
            cell.kernel = "triton"
        with patch("liquid_lm.model._compile_with_mode") as compile_call:
            ok, _ = triton.enable_compiled_step(backend="eager")
        self.assertFalse(ok)
        compile_call.assert_not_called()

    def test_backend_and_dtype_changes_invalidate_runtime_callables(self):
        model = LiquidLanguageModel(**config())
        keys = list(model.state_dict())
        model._chunk_scan_fns = [object() for _ in model.cells]
        model.set_kernel("torch")
        self.assertFalse(model._has_compiled_chunk_scan())
        self.assertEqual(keys, list(model.state_dict()))

        model._chunk_scan_fns = [object() for _ in model.cells]
        model.double()
        self.assertFalse(model._has_compiled_chunk_scan())


if __name__ == "__main__":
    unittest.main()
