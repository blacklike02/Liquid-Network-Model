"""Regression tests for the 2026-12-12 audit fixes.

Each test pins behavior that was broken before the corresponding fix:
greedy (temperature=0) decoding, CLI range validation, TrainLogger
fallback, single-shot BPE encoding, robust cp1251 decoding, tau_mix
checkpoint compatibility, CompactChunkMemory FP64 reads, seq_len=0
rejection, and job-controller recipe/summary validation.
"""
import io
import tempfile
import unittest
from contextlib import ExitStack, redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

import echo_jobs as jobs
import liquid_lm.tokenizer as tokenizer_module
from liquid_lm.cli import main
from liquid_lm.data import load_texts, read_text_robust
from liquid_lm.layers import CompactChunkMemory
from liquid_lm.model import (
    LiquidLanguageModel,
    load_model_state_compat,
    validate_generation_options,
)
from liquid_lm.tokenizer import BPETokenizer, CharTokenizer, _HAS_TOKENIZERS
from liquid_lm.utils import TrainLogger, _TENSORBOARD_AVAILABLE


def _tiny_model(vocab_size=5, **overrides):
    kwargs = dict(
        embedding_dim=8, hidden_size=8, num_layers=1,
        dropout=0.0, zoneout=0.0, local_conv=False,
    )
    kwargs.update(overrides)
    return LiquidLanguageModel(vocab_size, **kwargs).eval()


class GreedyGenerationTests(unittest.TestCase):
    def test_temperature_zero_is_deterministic_and_matches_argmax_chain(self):
        tokenizer = CharTokenizer.train(" abcd")
        model = _tiny_model(tokenizer.vocab_size)
        options = dict(
            max_new_tokens=5, temperature=0.0, top_k=0, top_p=1.0,
            repetition_penalty=1.0, repetition_window=0, device="cpu",
        )
        with torch.inference_mode():
            torch.manual_seed(123)
            first = model.generate("ab", tokenizer, **options)
            # A different RNG state must not change greedy decoding.
            torch.manual_seed(999)
            second = model.generate("ab", tokenizer, **options)

            prompt_ids = tokenizer.encode("ab")
            logits, hidden = model(
                torch.tensor([prompt_ids]), last_token_only=True
            )
            chain = []
            for _ in range(5):
                next_id = int(torch.argmax(logits[0, -1]).item())
                chain.append(next_id)
                logits, hidden = model(torch.tensor([[next_id]]), hidden=hidden)
            expected = tokenizer.decode(prompt_ids + chain)

        self.assertEqual(first, second)
        self.assertEqual(first, expected)

    def test_validate_generation_options_rejects_invalid_and_accepts_zero_temperature(self):
        # temperature == 0 is valid greedy decoding.
        validate_generation_options(5, 0.0, 0, 1.0, 1.0, 0)
        invalid = [
            (5, 0.8, 0, 0.0, 1.0, 0),    # top_p == 0 leaves an empty candidate set
            (5, 0.8, 0, 1.0, 0.5, 0),    # repetition_penalty < 1 boosts repeats
            (5, -0.1, 0, 1.0, 1.0, 0),   # negative temperature
        ]
        for options in invalid:
            with self.subTest(options=options):
                with self.assertRaises(ValueError):
                    validate_generation_options(*options)


class CliValidationTests(unittest.TestCase):
    def _assert_rejected_before_training(self, extra_argv):
        argv = ["liquid_text_model.py", "--device", "cpu", *extra_argv]
        with patch("sys.argv", argv), \
             patch("liquid_lm.cli.run_training") as train, \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as caught:
                main()
        self.assertEqual(caught.exception.code, 2)
        train.assert_not_called()

    def test_chat_history_chars_zero_is_rejected(self):
        self._assert_rejected_before_training(["--chat-history-chars", "0"])

    def test_negative_seed_is_rejected(self):
        self._assert_rejected_before_training(["--seed", "-1"])

    def test_top_p_zero_is_rejected(self):
        self._assert_rejected_before_training(["--top-p", "0"])


class TrainLoggerFallbackTests(unittest.TestCase):
    def test_unwritable_logdir_falls_back_to_none_without_raising(self):
        with tempfile.TemporaryDirectory() as folder:
            blocker = Path(folder) / "blocker"
            blocker.write_text("not a directory", encoding="utf-8")
            logger = TrainLogger(
                "tensorboard", "run", logdir=str(blocker / "runs")
            )
            self.assertEqual(logger.backend, "none")
            logger.log({"loss": 1.0}, step=0)
            logger.close()

    @unittest.skipUnless(_TENSORBOARD_AVAILABLE, "tensorboard is not installed")
    def test_writer_start_failure_falls_back_to_none(self):
        with patch(
            "liquid_lm.utils._TBWriter",
            side_effect=OSError("simulated disk failure"),
        ):
            logger = TrainLogger("tensorboard", "run", logdir="runs")
        self.assertEqual(logger.backend, "none")
        logger.log({"loss": 1.0}, step=0)
        logger.close()


@unittest.skipUnless(_HAS_TOKENIZERS, "the 'tokenizers' library is not installed")
class BpeLongTextTests(unittest.TestCase):
    def test_encode_ids_np_matches_encode_on_long_text(self):
        corpus = "The quick brown fox jumps over the lazy dog. " * 200
        tokenizer = BPETokenizer.train(corpus, vocab_size=300, special_tokens=[])
        # One long paragraph with no blank lines, well past any chunk size
        # that used to split encoding at fixed character offsets.
        text = (
            "The quick brown fox jumps over the lazy dog "
            "and runs through the green forest. "
        ) * 700
        self.assertGreater(len(text), 50_000)
        with ExitStack() as stack:
            # If the old chunk constant still exists, shrink it so a chunked
            # implementation would cut merges/special tokens at boundaries.
            if hasattr(tokenizer_module, "_BPE_ENCODE_CHUNK"):
                stack.enter_context(
                    patch.object(tokenizer_module, "_BPE_ENCODE_CHUNK", 64)
                )
            ids_np = tokenizer.encode_ids_np(text)
        self.assertTrue(
            np.array_equal(ids_np, np.asarray(tokenizer.encode(text), dtype=np.int64))
        )


class Cp1251DecodingTests(unittest.TestCase):
    # Russian text written with escapes so this file stays pure ASCII.
    SHORT_RU = (
        "\u041f\u0440\u0438\u0432\u0435\u0442, \u043c\u0438\u0440! "
        "\u042d\u0442\u043e \u043a\u043e\u0440\u043e\u0442\u043a\u0438\u0439 "
        "\u0440\u0443\u0441\u0441\u043a\u0438\u0439 \u0442\u0435\u043a\u0441\u0442 "
        "\u0434\u043b\u044f \u043f\u0440\u043e\u0432\u0435\u0440\u043a\u0438 "
        "\u043a\u043e\u0434\u0438\u0440\u043e\u0432\u043a\u0438 cp1251."
    )
    BAD_JSONL_TEXT = (
        "\u041f\u043b\u043e\u0445\u043e\u0439 \u0444\u0430\u0439\u043b "
        "\u0432 \u043a\u043e\u0434\u0438\u0440\u043e\u0432\u043a\u0435 cp1251 "
        "\u0441 \u0440\u0443\u0441\u0441\u043a\u0438\u043c \u0442\u0435\u043a\u0441\u0442\u043e\u043c"
    )

    def test_short_cp1251_file_decodes_correctly(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "short.txt"
            path.write_bytes(self.SHORT_RU.encode("cp1251"))
            decoded, _encoding = read_text_robust(path)
        self.assertEqual(decoded, self.SHORT_RU)

    def test_cp1251_jsonl_in_mixed_corpus_does_not_abort_load(self):
        with tempfile.TemporaryDirectory() as folder:
            data_dir = Path(folder)
            (data_dir / "good.txt").write_text(
                "Good English content here. " * 20, encoding="utf-8"
            )
            bad_line = '{"text": "' + self.BAD_JSONL_TEXT + '"}'
            (data_dir / "bad.jsonl").write_bytes(bad_line.encode("cp1251"))
            corpus = load_texts(data_dir, min_chars=10)
        self.assertIn("Good English content here.", corpus)
        self.assertIn(self.BAD_JSONL_TEXT.split()[0], corpus)


class TauMixCompatTests(unittest.TestCase):
    def test_missing_tau_mix_loads_into_multi_tau_model(self):
        torch.manual_seed(0)
        kwargs = dict(
            embedding_dim=8, hidden_size=8, num_layers=2,
            dropout=0.0, zoneout=0.0, multi_tau=True, local_conv=False,
        )
        source = LiquidLanguageModel(17, **kwargs)
        state = {
            key: value
            for key, value in source.state_dict().items()
            if not key.endswith("tau_mix")
        }
        self.assertFalse(any(key.endswith("tau_mix") for key in state))

        target = LiquidLanguageModel(17, **kwargs)
        load_model_state_compat(target, state)
        for cell in target.cells:
            self.assertTrue(hasattr(cell, "tau_mix"))


class CompactChunkMemoryDtypeTests(unittest.TestCase):
    def test_read_with_float64_inputs_returns_float64(self):
        memory = CompactChunkMemory(
            hidden_size=8, memory_slots=2, memory_dim=4
        ).double()
        h0 = torch.randn(2, 8, dtype=torch.float64)
        slots = memory.init_memory(2, torch.device("cpu"))
        self.assertEqual(slots.dtype, torch.float64)

        # An empty buffer is an exact identity, in float64 too.
        empty_out = memory.read(h0, slots)
        self.assertEqual(empty_out.dtype, torch.float64)
        torch.testing.assert_close(empty_out, h0)

        slots = memory.write(h0, slots)
        out = memory.read(h0, slots)
        self.assertEqual(out.dtype, torch.float64)
        self.assertTrue(torch.isfinite(out).all().item())


class SeqLenZeroTests(unittest.TestCase):
    def test_forward_with_seq_len_zero_raises_value_error(self):
        model = _tiny_model()
        with self.assertRaisesRegex(ValueError, "seq_len must be >= 1"):
            model(torch.empty(1, 0, dtype=torch.long))


def _recipe(stages):
    return dict(
        version=1, budget_seconds=3600, finalization_seconds=120,
        stop_grace_seconds=60, stages=stages,
    )


def _stage(name):
    return dict(name=name, phase="train", command=["python", "-c", "pass"])


class JobControllerValidationTests(unittest.TestCase):
    def test_validate_recipe_rejects_bool_and_float_version(self):
        good = _recipe([_stage("train")])
        self.assertEqual(jobs.validate_recipe(good)["version"], 1)
        for version in (True, 1.0):
            with self.subTest(version=version):
                with self.assertRaises(ValueError):
                    jobs.validate_recipe(dict(good, version=version))

    def test_collect_summary_sanitizes_nonfinite_values_to_none(self):
        with tempfile.TemporaryDirectory() as folder:
            stage_dir = Path(folder)
            (stage_dir / "metrics.json").write_text(
                '{"loss": NaN, "acc": Infinity, "epoch": 3}', encoding="utf-8"
            )
            summary = jobs.collect_summary(stage_dir, "metrics.json")
        self.assertEqual(summary, {"loss": None, "acc": None, "epoch": 3})

    def test_validate_recipe_rejects_reserved_stage_name_cache(self):
        for name in ("cache", "Cache"):
            with self.subTest(name=name):
                with self.assertRaises(ValueError):
                    jobs.validate_recipe(_recipe([_stage(name)]))


if __name__ == "__main__":
    unittest.main()
