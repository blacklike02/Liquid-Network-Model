"""Numerical, checkpoint and inference regressions found in the October audit."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from liquid_lm.cli import build_parser, main
from liquid_lm.layers import ChunkMemory
from liquid_lm.model import LiquidLanguageModel, load_checkpoint_raw, save_checkpoint
from liquid_lm.optim import is_muon_out_proj, make_optimizer
from liquid_lm.tokenizer import CharTokenizer
from liquid_lm.training import kd_loss_full, kd_loss_topk, run_training


class DistillationNumericsTests(unittest.TestCase):
    def test_saturated_student_matches_double_precision_kl_and_gradient(self):
        # The top-k split must stay an exact KL even when every logit saturates,
        # so the reference is the full-vocabulary KL in double precision.
        for student_values, teacher_values in (
            ([30., 0., 0.], [1., 0., 0.]),
            ([0., 30., 0.], [1., 0., 0.]),
            ([0., 0., 0.], [30., 0., 0.]),
            ([0., 0., 0.], [0., 0., 0.]),
        ):
            with self.subTest(student=student_values, teacher=teacher_values):
                student = torch.tensor([student_values], requires_grad=True)
                teacher = torch.tensor([teacher_values])
                reference_student = student.detach().double().requires_grad_()
                expected = kd_loss_full(reference_student, teacher.double(), 1.)
                actual = kd_loss_topk(student, teacher, 1., 1)
                actual.sum().backward()
                expected.sum().backward()
                self.assertTrue(torch.isfinite(actual).all().item())
                self.assertTrue(torch.isfinite(student.grad).all().item())
                torch.testing.assert_close(
                    actual.double(), expected.double(), atol=2e-6, rtol=2e-6,
                )
                torch.testing.assert_close(
                    student.grad.double(), reference_student.grad, atol=2e-6, rtol=2e-6,
                )

    def test_topk_modes_match_full_kl_across_vocabularies(self):
        # Regression for the chain-rule decomposition: every (V, k, T) combination
        # must reproduce the full-vocabulary KL, and no mode may be negative.
        torch.manual_seed(0)
        for vocab, k, temperature in (
            (8, 3, 2.0), (64, 5, 3.0), (256, 16, 1.0), (2048, 32, 0.5), (2048, 1, 2.0),
        ):
            with self.subTest(vocab=vocab, k=k, temperature=temperature):
                teacher = torch.randn(16, vocab)
                student = (teacher * 0.8 + torch.randn(16, vocab) * 0.5).requires_grad_()
                expected = kd_loss_full(student, teacher, temperature)
                actual = kd_loss_topk(student, teacher, temperature, k)
                torch.testing.assert_close(actual, expected, atol=5e-5, rtol=5e-5)
                self.assertGreaterEqual(actual.min().item(), -1e-6)
                grad = torch.autograd.grad(actual.mean(), student)[0]
                self.assertTrue(torch.isfinite(grad).all().item())

    def test_legacy_mode_is_preserved_and_unknown_mode_rejected(self):
        torch.manual_seed(3)
        teacher = torch.randn(8, 64)
        else_teacher = teacher.clone()
        else_teacher[:, :3] += 4.0
        student = else_teacher * 0.75 + torch.randn(8, 64) * 0.4
        legacy = kd_loss_topk(student, else_teacher, 1., 32, mode="legacy")
        exact = kd_loss_topk(student, else_teacher, 1., 32, mode="topk")
        # The legacy tail term is a bare mass ratio, so it systematically
        # understates the KL; the corrected default must not inherit that.
        self.assertLess(legacy.mean().item(), exact.mean().item())
        with self.assertRaises(ValueError):
            kd_loss_topk(student, teacher, 1., 32, mode="nope")

    def test_gradients_match_full_kl_for_partial_support(self):
        """The value test above can pass while the gradient is wrong.

        Training only sees the gradient, so the exact chain-rule split must
        produce the same gradient as the full-vocabulary KL — including when the
        top-k set covers a small fraction of the vocabulary and when k = 1.
        """
        torch.manual_seed(21)
        for vocab, k, temperature in ((64, 5, 1.0), (256, 16, 0.5), (2048, 1, 2.0), (2048, 32, 2.0)):
            with self.subTest(vocab=vocab, k=k, temperature=temperature):
                teacher = torch.randn(8, vocab)
                base = teacher * 0.8 + torch.randn(8, vocab) * 0.5
                student = base.clone().requires_grad_(True)
                control = base.clone().requires_grad_(True)
                split = kd_loss_topk(student, teacher, temperature, k).mean()
                full = kd_loss_full(control, teacher, temperature).mean()
                grad_split, = torch.autograd.grad(split, student)
                grad_full, = torch.autograd.grad(full, control)
                cosine = torch.nn.functional.cosine_similarity(
                    grad_split.flatten(), grad_full.flatten(), dim=0
                ).item()
                relative = (grad_split - grad_full).norm().item() / grad_full.norm().item()
                self.assertGreater(cosine, 0.9999, msg=f"gradient direction differs (cos={cosine:.6f})")
                self.assertLess(relative, 1e-4, msg=f"gradient magnitude differs by {relative:.2e}")

    def test_full_support_matches_full_kl_and_gradients(self):
        torch.manual_seed(12)
        teacher = torch.randn(4, 11) * 8
        student = (torch.randn(4, 11) * 8).requires_grad_()
        for k in (11, 20):
            actual = kd_loss_topk(student, teacher, 2., k)
            expected = kd_loss_full(student, teacher, 2.)
            torch.testing.assert_close(actual, expected, atol=2e-6, rtol=2e-6)
            torch.testing.assert_close(
                torch.autograd.grad(actual.sum(), student)[0],
                torch.autograd.grad(expected.sum(), student)[0],
            )


class ChunkMemoryDtypeTests(unittest.TestCase):
    def test_carried_amp_state_can_be_read_outside_autocast(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                memory = ChunkMemory(8, 2)
                state = torch.randn(2, 8, dtype=dtype, requires_grad=True)
                slots = memory.init_memory(2, torch.device("cpu"))
                output = memory.read(state, slots)
                reference = memory.read(state.float(), slots)
                torch.testing.assert_close(output, reference)
                self.assertEqual(output.dtype, torch.float32)
                output.square().mean().backward()
                self.assertIsNotNone(state.grad)
                self.assertTrue(torch.isfinite(state.grad).all().item())


class CheckpointWriteTests(unittest.TestCase):
    @staticmethod
    def save(path):
        model = torch.nn.Linear(2, 2)
        optimizer = torch.optim.AdamW(model.parameters())
        scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda _: 1.)
        save_checkpoint(
            path, model, optimizer, scheduler, None, 1, 2, 3., 4., 4.,
            CharTokenizer.train("ab "), SimpleNamespace(embedding_dim=2),
        )

    def test_nested_destination_roundtrips_with_safe_loader(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "new" / "nested" / "model.pt"
            self.save(path)
            payload = load_checkpoint_raw(path, torch.device("cpu"))
            self.assertEqual(payload["epoch"], 1)
            self.assertEqual(payload["global_step"], 2)
            self.assertEqual(set(payload["model_state"]), {"weight", "bias"})
            self.assertEqual(list(path.parent.iterdir()), [path])

    def test_failed_write_preserves_previous_checkpoint_and_removes_temporary_file(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            self.save(path)
            previous = path.read_bytes()

            def interrupted_save(payload, destination):
                if hasattr(destination, "write"):
                    destination.write(b"interrupted")
                else:
                    Path(destination).write_bytes(b"interrupted")
                raise OSError("simulated full disk")

            with patch("liquid_lm.model.torch.save", side_effect=interrupted_save):
                with self.assertRaisesRegex(OSError, "full disk"):
                    self.save(path)
            self.assertEqual(path.read_bytes(), previous)
            self.assertEqual(list(path.parent.iterdir()), [path])


class GenerationPrefillTests(unittest.TestCase):
    def test_last_token_projection_matches_full_output_and_hidden(self):
        torch.manual_seed(23)
        for gate, wiring, norm, mlp in (
            ("ltc", "dense", "rms", False),
            ("ltc", "dense", "rms", True),
            ("cfc", "dense", "rms", True),
            ("cfc", "dense", "rms", False),
        ):
            with self.subTest(gate=gate, wiring=wiring, norm=norm, mlp=mlp):
                model = LiquidLanguageModel(
                    17, embedding_dim=8, hidden_size=8, num_layers=2,
                    dropout=0., zoneout=0., gate_mode=gate, wiring=wiring,
                    norm_type=norm, mlp_head=mlp, ffn_mult=1.,
                ).eval()
                tokens = torch.randint(0, 17, (2, 9))
                with torch.inference_mode():
                    full, full_hidden = model(tokens)
                    last, last_hidden = model(tokens, last_token_only=True)
                self.assertEqual(last.shape, (2, 1, 17))
                torch.testing.assert_close(last, full[:, -1:, :])
                for a, b in zip(last_hidden, full_hidden):
                    torch.testing.assert_close(a, b)

    def test_generation_projects_only_last_position_with_and_without_memory(self):
        tokenizer = CharTokenizer.train(" abcd")
        for memory_slots in (0, 2):
            with self.subTest(memory_slots=memory_slots):
                model = LiquidLanguageModel(
                    tokenizer.vocab_size, embedding_dim=8, hidden_size=8,
                    num_layers=1, dropout=0., zoneout=0., memory_slots=memory_slots,
                )
                with patch.object(model.readout, "forward", wraps=model.readout.forward) as head:
                    result = model.generate(
                        "abcdabcd", tokenizer, max_new_tokens=3, top_k=1,
                        memory_chunk_size=3, only_new=True,
                    )
                self.assertEqual(len(result), 3)
                self.assertTrue(head.call_args_list)
                self.assertTrue(all(call.args[0].size(1) == 1 for call in head.call_args_list))


class TrainingFailureTests(unittest.TestCase):
    def test_invalid_preview_settings_fail_before_training(self):
        with patch("sys.argv", ["liquid_text_model.py", "--device", "cpu", "--temperature", "nan"]), \
             patch("liquid_lm.cli.run_training") as train:
            with self.assertRaises(SystemExit) as caught:
                main()
            self.assertEqual(caught.exception.code, 2)
            train.assert_not_called()

    def test_kd_topk_covering_vocabulary_is_rejected(self):
        # kd_loss_topk falls back to the full KL when k >= vocab, which would
        # silently ignore --kd-mode. Training must refuse the recipe instead.
        with tempfile.TemporaryDirectory() as folder:
            # " abcd" has vocabulary 6, so 6 and above cover it entirely.
            for kd_topk in (6, 32):
                with self.subTest(kd_topk=kd_topk):
                    args = build_parser().parse_args([
                        "--device", "cpu", "--tokenizer", "char", "--epochs", "1",
                        "--steps-per-epoch", "1", "--eval-batches", "1", "--batch-size", "1",
                        "--seq-len", "8", "--state-carry", "1", "--grad-accumulation", "1",
                        "--embedding-dim", "8", "--hidden-size", "8", "--num-layers", "1",
                        "--dropout", "0", "--zoneout", "0", "--ema-decay", "0",
                        "--generate", "0", "--kd-topk", str(kd_topk),
                        "--teacher-checkpoint", str(Path(folder) / "teacher.pt"),
                        "--data", folder, "--checkpoint", str(Path(folder) / "best.pt"),
                        "--last-checkpoint", str(Path(folder) / "last.pt"),
                    ])
                    with patch("liquid_lm.training.load_texts", return_value=" abcd" * 400):
                        with self.assertRaisesRegex(ValueError, "kd-topk"):
                            run_training(args, torch.device("cpu"))

    def test_nonfinite_gradient_never_reaches_optimizer(self):
        for grad_clip in (0., 1.):
            with self.subTest(grad_clip=grad_clip), tempfile.TemporaryDirectory() as folder:
                args = build_parser().parse_args([
                    "--device", "cpu", "--tokenizer", "char", "--epochs", "1",
                    "--steps-per-epoch", "1", "--eval-batches", "1", "--batch-size", "1",
                    "--seq-len", "8", "--state-carry", "1", "--grad-accumulation", "1",
                    "--embedding-dim", "8", "--hidden-size", "8", "--num-layers", "1",
                    "--dropout", "0", "--zoneout", "0", "--ema-decay", "0",
                    "--grad-clip", str(grad_clip), "--generate", "0",
                    "--data", folder, "--checkpoint", str(Path(folder) / "best.pt"),
                    "--last-checkpoint", str(Path(folder) / "last.pt"),
                ])

                def make_bad_model(**kwargs):
                    model = LiquidLanguageModel(**kwargs)
                    model.embedding.weight.register_hook(lambda grad: grad * float("nan"))
                    return model

                with patch("liquid_lm.training.load_texts", return_value=" abcd" * 400), \
                     patch("liquid_lm.training.LiquidLanguageModel", side_effect=make_bad_model), \
                     patch("torch.optim.AdamW.step", side_effect=AssertionError("optimizer received nonfinite gradients")) as update:
                    with self.assertRaisesRegex(RuntimeError, "non-finite"):
                        run_training(args, torch.device("cpu"))
                    update.assert_not_called()
                self.assertFalse((Path(folder) / "best.pt").exists())


class ScheduleFingerprintTests(unittest.TestCase):
    """Resume must reject a changed objective, not silently retrain it."""

    @staticmethod
    def _args(**overrides):
        base = dict(
            steps_per_epoch=100, grad_accumulation=1, warmup_steps=100,
            min_lr_ratio=0.1, stage_lr_ratio=None, lr=2e-3, muon_lr=0.02,
            optimizer="adamw", weight_decay=1e-4, muon_scale="legacy",
            muon_scope="all", tbptt_warmup=0,
        )
        base.update(overrides)
        return SimpleNamespace(**base)

    def test_tbptt_warmup_is_part_of_the_fingerprint(self):
        from liquid_lm.training import schedule_fingerprint, validate_schedule_fingerprint

        saved = schedule_fingerprint(self._args(tbptt_warmup=8))
        self.assertEqual(saved["tbptt_warmup"], 8)
        with self.assertRaises(ValueError):
            validate_schedule_fingerprint(self._args(tbptt_warmup=0), {"schedule_fingerprint": saved})

    def test_absent_tbptt_warmup_keeps_old_checkpoints_resumable(self):
        from liquid_lm.training import schedule_fingerprint, validate_schedule_fingerprint

        saved = schedule_fingerprint(self._args(tbptt_warmup=8))
        saved.pop("tbptt_warmup")
        validate_schedule_fingerprint(self._args(tbptt_warmup=0), {"schedule_fingerprint": saved})


class MuonScopeTests(unittest.TestCase):
    """--muon-scope must re-partition parameters without losing or duplicating any."""

    @staticmethod
    def _args(scope):
        return SimpleNamespace(
            optimizer="muon", muon_scope=scope, muon_scale="legacy",
            muon_lr=0.02, muon_momentum=0.95, muon_ns_steps=5,
            lr=1e-3, weight_decay=1e-2,
        )

    @staticmethod
    def _model():
        return LiquidLanguageModel(
            vocab_size=64, embedding_dim=16, hidden_size=16, num_layers=2, ffn_mult=1.0,
        )

    def test_name_predicate(self):
        for name in (
            "cells.0.out_proj.weight",
            "cells.1.out_proj.weight",
            "ffns.0.w_out.weight",
            "ffns.1.w_out.weight",
            "out_proj.weight",
        ):
            with self.subTest(expected=True, name=name):
                self.assertTrue(is_muon_out_proj(name))
        for name in (
            "cells.0.in_proj.weight",
            "cells.0.x_proj.weight",
            "cells.0.h_proj.weight",
            "cells.0.tau_net.0.weight",
            "ffns.0.w_in.weight",
            "embedding.weight",
            "readout.weight",
        ):
            with self.subTest(expected=False, name=name):
                self.assertFalse(is_muon_out_proj(name))

    def test_scopes_partition_parameters_without_loss(self):
        model = self._model()
        all_ids = {id(p) for p in model.parameters() if p.requires_grad}
        counts = {}
        for scope in ("all", "out_proj"):
            with self.subTest(scope=scope):
                optimizer = make_optimizer(model, self._args(scope), torch.device("cpu"))
                muon_ids = [id(p) for g in optimizer.muon.param_groups for p in g["params"]]
                adamw_ids = [id(p) for g in optimizer.adamw.param_groups for p in g["params"]]
                combined = muon_ids + adamw_ids
                self.assertEqual(len(combined), len(set(combined)), "parameter in both optimizers")
                self.assertEqual(set(combined), all_ids, "parameter lost by the partition")
                counts[scope] = sum(
                    p.numel() for g in optimizer.muon.param_groups for p in g["params"]
                )
        # Narrowing the scope must move matrices out of Muon, never in.
        self.assertLess(counts["out_proj"], counts["all"])
        self.assertGreater(counts["out_proj"], 0)

    def test_out_proj_scope_contains_only_output_projections(self):
        model = self._model()
        optimizer = make_optimizer(model, self._args("out_proj"), torch.device("cpu"))
        muon_ids = {id(p) for g in optimizer.muon.param_groups for p in g["params"]}
        for name, param in model.named_parameters():
            with self.subTest(name=name):
                self.assertEqual(
                    id(param) in muon_ids,
                    is_muon_out_proj(name),
                    msg=f"{name} grouping disagrees with the scope predicate",
                )

    def test_embedding_and_readout_stay_in_adamw(self):
        model = self._model()
        for scope in ("all", "out_proj"):
            with self.subTest(scope=scope):
                optimizer = make_optimizer(model, self._args(scope), torch.device("cpu"))
                muon_ids = {id(p) for g in optimizer.muon.param_groups for p in g["params"]}
                self.assertNotIn(id(model.embedding.weight), muon_ids)
                self.assertNotIn(id(model.readout.weight), muon_ids)

    def test_invalid_scope_raises(self):
        with self.assertRaises(ValueError):
            make_optimizer(self._model(), self._args("everything"), torch.device("cpu"))

    def test_cli_exposes_the_flag_with_the_historical_default(self):
        parser = build_parser()
        default = parser.parse_args([])
        self.assertEqual(default.muon_scope, "all")
        explicit = parser.parse_args(["--muon-scope", "out_proj"])
        self.assertEqual(explicit.muon_scope, "out_proj")


if __name__ == "__main__":
    unittest.main()
