"""Training graph parity, AMP/RNG semantics, bounded caching and failure safety."""
import contextlib
import copy
import gc
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
import weakref

import torch
import torch.nn.functional as F

from liquid_lm.cli import build_parser, main
from liquid_lm.layers import _TRITON_AVAILABLE, chunk_memory_read, chunk_memory_reset, chunk_memory_write
from liquid_lm.model import ARCH_KEYS, LiquidLanguageModel, detach_hidden
from liquid_lm.training import (EMA, grad_scaler_step_succeeded, make_grad_scaler,
                                masked_cross_entropy, normalize_gradients_by_valid_tokens)
from liquid_lm.training_graphs import TrainingCudaGraphs, _TrainingChunk


def make(**changes):
    config = dict(vocab_size=29, embedding_dim=16, hidden_size=16, num_layers=2,
                  dropout=.05, zoneout=.1, memory_slots=3, memory_dim=4,
                  ffn_mult=.5, recurrent_passes=2)
    config.update(changes)
    return LiquidLanguageModel(**config)


class TrainingGraphCpuTests(unittest.TestCase):
    def test_opt_in_runtime_flag_and_unsupported_combinations(self):
        self.assertFalse(build_parser().parse_args([]).train_cuda_graphs)
        self.assertTrue(build_parser().parse_args(["--train-cuda-graphs"]).train_cuda_graphs)
        self.assertNotIn("train_cuda_graphs", ARCH_KEYS)
        for flags in (("--compile",), ("--grad-checkpoint",), ("--generate-only",),
                      ("--chat",), ("--chat-repl",), ("--device", "cpu")):
            with self.subTest(flags=flags), patch("sys.argv", ["echo", "--train-cuda-graphs", *flags]), \
                    contextlib.redirect_stderr(io.StringIO()), contextlib.redirect_stdout(io.StringIO()):
                with self.assertRaises(SystemExit) as error:
                    main()
                self.assertEqual(error.exception.code, 2)

    def test_cpu_model_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "CUDA model"):
            TrainingCudaGraphs(make())


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class TrainingGraphGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous_threads = torch.get_num_threads()
        cls.previous_tf32 = torch.backends.cuda.matmul.allow_tf32
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False

    @classmethod
    def tearDownClass(cls):
        torch.backends.cuda.matmul.allow_tf32 = cls.previous_tf32
        torch.set_num_threads(cls.previous_threads)

    def test_carried_memory_amp_masks_rng_gradients_updates_and_ema(self):
        for dtype in (None, torch.bfloat16, torch.float16):
            for gate in ("ltc", "cfc"):
                with self.subTest(dtype=dtype, gate=gate):
                    torch.manual_seed(471)
                    native = make(gate_mode=gate).cuda()
                    if gate == "ltc" and _TRITON_AVAILABLE:
                        self.assertEqual(native.set_kernel("triton"), "triton")
                    graphed = copy.deepcopy(native)
                    runner = TrainingCudaGraphs(graphed, dtype)
                    tokens = torch.randint(29, (2, 24), device="cuda")
                    targets = tokens.roll(-1, 1)
                    targets[:, ::3] = -100
                    targets[:, 8:16] = -100  # One entire chunk contributes zero loss.
                    snapshots = []
                    for model, use_graph in ((native, False), (graphed, True)):
                        optimizer = torch.optim.AdamW(model.parameters(), lr=.001, fused=True)
                        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda i: 1 / (i + 1))
                        scaler = make_grad_scaler(dtype == torch.float16, torch.device("cuda"))
                        if scaler is not None:
                            scaler = torch.amp.GradScaler("cuda", init_scale=1024)
                        ema = EMA(model)
                        outputs, gradients, states = [], [], []
                        torch.manual_seed(917)
                        for update in range(2):
                            optimizer.zero_grad(set_to_none=True)
                            for span in range(2):
                                hidden = None
                                memory = chunk_memory_reset(model, 2, torch.device("cuda"))
                                for k in range(3):
                                    hidden = chunk_memory_read(model, hidden, memory)
                                    x = tokens[:, k * 8:k * 8 + 8]
                                    if use_graph:
                                        logits, hidden = runner(x, hidden)
                                    else:
                                        with torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None):
                                            logits, hidden = model(x, hidden)
                                    with torch.autocast("cuda", dtype=dtype or torch.float16, enabled=dtype is not None):
                                        _, summed, _ = masked_cross_entropy(logits.flatten(0, 1), targets[:, k * 8:k * 8 + 8].flatten())
                                        loss = summed / (tokens.numel() * 2)
                                    if scaler is None:
                                        loss.backward()
                                    else:
                                        scaler.scale(loss).backward()
                                    outputs.append(logits.detach().clone())
                                    memory = chunk_memory_write(model, hidden, memory)
                                    hidden = detach_hidden(hidden)
                                    states.extend(h.clone() for h in hidden)
                                    del logits, loss, summed
                            if scaler is not None:
                                scaler.unscale_(optimizer)
                            normalize_gradients_by_valid_tokens(model, tokens.numel() * 2,
                                                                int((targets != -100).sum().item()) * 2)
                            gradients.extend(p.grad.clone() for p in model.parameters())
                            torch.nn.utils.clip_grad_norm_(model.parameters(), 1)
                            if scaler is None:
                                optimizer.step()
                            else:
                                self.assertTrue(grad_scaler_step_succeeded(optimizer, scaler))
                            scheduler.step()
                            ema.update(model)
                        steps = [int(s["step"].item()) for s in optimizer.state.values()]
                        self.assertEqual(set(steps), {2})
                        snapshots.append((outputs + states + gradients + [p.detach().clone() for p in model.parameters()]
                                          + list(ema.shadow.values()), torch.cuda.get_rng_state(), scheduler.last_epoch,
                                          None if scaler is None else scaler.get_scale()))
                    self.assertTrue(torch.equal(snapshots[0][1], snapshots[1][1]))
                    self.assertEqual(snapshots[0][2:], snapshots[1][2:])
                    for a, b in zip(snapshots[0][0], snapshots[1][0]):
                        torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-4)
                    self.assertEqual(runner.captures, 2)
                    self.assertEqual(runner.stats()["cached_pairs"], 2)
                    self.assertIsNone(runner.disabled_reason)
                    runner.close()

    def test_fp16_overflow_skip_and_finite_recovery_use_native_scaler(self):
        torch.manual_seed(881)
        native = make(memory_slots=0, recurrent_passes=1).cuda()
        graphed = copy.deepcopy(native)
        runner = TrainingCudaGraphs(graphed, torch.float16)
        tokens = torch.randint(29, (2, 4), device="cuda")
        results = []
        for model, use_graph in ((native, False), (graphed, True)):
            optimizer = torch.optim.AdamW(model.parameters(), lr=.001, fused=True)
            scaler = torch.amp.GradScaler("cuda", init_scale=1024)
            torch.manual_seed(918)
            successes = []
            initial = [p.detach().clone() for p in model.parameters()]
            for overflow in (True, False, False):
                optimizer.zero_grad(set_to_none=True)
                if use_graph:
                    logits, _ = runner(tokens)
                else:
                    with torch.autocast("cuda", dtype=torch.float16):
                        logits, _ = model(tokens)
                loss = F.cross_entropy(logits.float().flatten(0, 1), tokens.flatten())
                if overflow:
                    loss = loss * float("inf")
                scaler.scale(loss).backward()
                successes.append(grad_scaler_step_succeeded(optimizer, scaler))
                if overflow:
                    for a, b in zip(initial, model.parameters()):
                        torch.testing.assert_close(a, b, atol=0, rtol=0)
                del logits, loss
            self.assertEqual(successes, [False, True, True])
            results.append(([p.detach().clone() for p in model.parameters()], scaler.get_scale(), torch.cuda.get_rng_state()))
        for a, b in zip(results[0][0], results[1][0]):
            torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-4)
        self.assertEqual(results[0][1], results[1][1])
        self.assertTrue(torch.equal(results[0][2], results[1][2]))
        runner.close()

    def test_failed_real_capture_restores_rng_stream_grads_and_falls_back(self):
        torch.manual_seed(332)
        model = make(memory_slots=0, recurrent_passes=1).cuda()
        reference = copy.deepcopy(model)
        runner = TrainingCudaGraphs(model)
        tokens = torch.randint(29, (2, 4), device="cuda")
        # A later variant may fail after another graph has already registered
        # the live generator. Recovery must also discard that existing cache.
        warm_logits, _ = runner(tokens[:, :3])
        warm_logits.square().mean().backward()
        del warm_logits
        stream = torch.cuda.current_stream()
        original = _TrainingChunk.forward

        def fail_capture(module, *args):
            result = original(module, *args)
            if torch.cuda.is_current_stream_capturing():
                torch.cuda.synchronize()  # An actual prohibited CUDA capture operation.
            return result

        outputs = []
        for current, use_graph in ((reference, False), (model, True)):
            torch.manual_seed(991)
            # Existing accumulated gradients must survive speculative warmup.
            for p in current.parameters():
                p.grad = torch.ones_like(p)
            if use_graph:
                with patch.object(_TrainingChunk, "forward", fail_capture), self.assertWarnsRegex(RuntimeWarning, "capture failed"):
                    logits, _ = runner(tokens)
            else:
                logits, _ = current(tokens)
            logits.square().mean().backward()
            outputs.append((logits.detach().clone(), [p.grad.clone() for p in current.parameters()], torch.cuda.get_rng_state()))
        self.assertEqual(torch.cuda.current_stream(), stream)
        self.assertIsNotNone(runner.disabled_reason)
        self.assertEqual(runner.stats()["cached_pairs"], 0)
        for a, b in zip([outputs[0][0]] + outputs[0][1], [outputs[1][0]] + outputs[1][1]):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        self.assertTrue(torch.equal(outputs[0][2], outputs[1][2]))
        runner.close()

    def test_cache_bounds_invalidation_replay_failure_and_release(self):
        model = make(dropout=0, zoneout=0, memory_slots=0, recurrent_passes=1).cuda()
        runner = TrainingCudaGraphs(model, max_entries=2)
        for length in (3, 4, 5):
            logits, _ = runner(torch.zeros(2, length, dtype=torch.long, device="cuda"))
            logits.sum().backward()
            del logits
        self.assertEqual(runner.captures, 3)
        self.assertEqual(runner.stats()["cached_pairs"], 2)
        model.set_sequence_batching(True)
        tokens = torch.zeros(2, 5, dtype=torch.long, device="cuda")
        logits, _ = runner(tokens)
        logits.sum().backward()
        del logits
        self.assertEqual(runner.stats()["cached_pairs"], 1)
        key = next(iter(runner._entries))
        runner._entries[key] = unittest.mock.Mock(side_effect=RuntimeError("replay failed"))
        with self.assertRaisesRegex(RuntimeError, "replay failed"):
            runner(tokens)
        self.assertIsNone(runner.disabled_reason)
        runner.close()
        reference = weakref.ref(model)
        del model
        gc.collect()
        self.assertIsNone(reference())

    def test_checkpoint_compiled_eval_and_outer_autocast_are_rejected(self):
        model = make().cuda()
        model.use_checkpoint = True
        with self.assertRaisesRegex(ValueError, "checkpointing"):
            TrainingCudaGraphs(model)
        model.use_checkpoint = False
        runner = TrainingCudaGraphs(model)
        tokens = torch.zeros(2, 4, dtype=torch.long, device="cuda")
        model.eval()
        with self.assertRaisesRegex(ValueError, "train mode"):
            runner(tokens)
        model.train()
        with torch.autocast("cuda", dtype=torch.float16), self.assertRaisesRegex(ValueError, "outside an autocast"):
            runner(tokens)
        handle = next(model.parameters()).register_hook(lambda grad: grad)
        try:
            with self.assertRaisesRegex(ValueError, "without gradient hooks"):
                runner(tokens)
        finally:
            handle.remove()
        runner.close()

    def test_native_cli_managed_stop_resume_and_graph_inference(self):
        root = Path(__file__).resolve().parents[1]
        parent = root / "runs/agent_checks/training_graphs"
        parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cli_", dir=parent) as temporary:
            directory = Path(temporary)
            data = directory / "data"
            data.mkdir()
            (data / "sample.txt").write_text("abcd efgh ijkl mnop\n" * 200, encoding="utf-8")
            (directory / "stop.json").write_text('{"reason":"test_stop"}', encoding="utf-8")
            environment = dict(os.environ, ECHO_JOB_CONTROL_DIR=str(directory), PYTHONUTF8="1",
                               PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1")
            kernel = "triton" if _TRITON_AVAILABLE else "torch"
            base = [sys.executable, str(root / "liquid_text_model.py")]
            flags = ["--data", "data", "--tokenizer", "char", "--device", "cuda", "--kernel", kernel,
                     "--train-cuda-graphs", "--embedding-dim", "16", "--hidden-size", "16",
                     "--num-layers", "2", "--recurrent-passes", "2", "--ffn-mult", ".5",
                     "--seq-len", "8", "--batch-size", "2", "--state-carry", "3",
                     "--grad-accumulation", "2", "--steps-per-epoch", "3", "--eval-batches", "1",
                     "--warmup-steps", "0", "--amp", "bf16", "--ema-decay", ".9",
                     "--memory-slots", "3", "--memory-dim", "4", "--generate", "0", "--prompt", "abcd"]
            for epoch in (1, 2):
                command = base + flags + ["--epochs", str(epoch)] + (["--resume"] if epoch == 2 else [])
                result = subprocess.run(command, cwd=directory, env=environment, capture_output=True,
                                        text=True, encoding="utf-8", timeout=90)
                self.assertEqual(result.returncode, 0, result.stdout[-4000:] + result.stderr[-4000:])
                progress = json.loads((directory / "training_progress.json").read_text(encoding="utf-8"))
                self.assertEqual(progress["status"], "stopped")
                self.assertEqual(progress["global_step"], epoch * 2)
                stats = progress["training_cuda_graphs"]
                self.assertEqual(stats["replays"], 9)
                self.assertEqual(stats["captures"], 2)
                self.assertIsNone(stats["disabled_reason"])
            checkpoint = directory / "liquid_text_last.pt"
            self.assertTrue(checkpoint.is_file())
            result = subprocess.run(base + ["--generate-only", "--device", "cuda", "--kernel", kernel,
                                           "--cuda-graphs", "--checkpoint", str(checkpoint), "--prompt", "abcd",
                                           "--generate", "3", "--amp", "bf16"],
                                    cwd=directory, env=environment, capture_output=True,
                                    text=True, encoding="utf-8", timeout=90)
            self.assertEqual(result.returncode, 0, result.stdout[-3000:] + result.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()
