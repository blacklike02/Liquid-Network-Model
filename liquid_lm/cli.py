"""Command line: argument parser, Triton self-test and entry point."""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch

from .inference import run_generate_only
from .layers import LiquidCell, _TRITON_AVAILABLE
from .model import (
    load_checkpoint_raw,
    print_checkpoint_info,
    set_trust_checkpoints,
    set_trusted_checkpoint_paths,
)
from .tokenizer import _HAS_TOKENIZERS
from .training import run_training
from .utils import choose_device, configure_tensor_cores, print_device_info, set_seed


# ---------------------------------------------------------------------------
# Argument parser
# ---------------------------------------------------------------------------


def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Liquid RNN language model: LTC/CfC, native RMSNorm and compact chunk memory"
        )
    )

    parser.add_argument("--generate-only", action="store_true")
    parser.add_argument("--info", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--chat", action="store_true",
                        help="A single response in dialogue format (implies --generate-only).")
    parser.add_argument("--chat-repl", action="store_true",
                        help="Interactive chat (implies --generate-only).")
    parser.add_argument("--chat-history-chars", type=int, default=4000,
                        help="Maximum characters of chat history kept in the REPL (must be >= 1).")

    parser.add_argument("--data", type=str, default="data")
    parser.add_argument("--min-chars", type=int, default=1000)
    parser.add_argument("--max-file-mb", type=float, default=0.0)
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--test-split", type=float, default=0.0,
                        help="Held-out test fraction (0 = off). Requires --eval-test-split "
                             "to evaluate after training; never used for checkpoint selection.")
    parser.add_argument("--tokenizer", type=str, choices=["bpe", "char"], default="bpe")
    parser.add_argument("--vocab-size", type=int, default=8000)
    parser.add_argument("--loss-mask", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--dialogue-anchor-ratio", type=float, default=0.7)
    parser.add_argument("--shuffle-files", action=argparse.BooleanOptionalAction, default=True,
                        help="Deterministically shuffle corpus file order (by path hash), "
                             "so the validation tail is not the \"last files alphabetically.\" "
                             "With --resume, use the checkpoint value (legacy: off).")
    parser.add_argument("--file-headers", action=argparse.BooleanOptionalAction, default=False,
                        help="Insert '===== filename =====' lines between files "
                             "(legacy behavior). Off by default. With --resume, use the "
                             "checkpoint value (legacy: on).")
    parser.add_argument("--trust-checkpoint", action="store_true",
                        help="Allow unsafe checkpoint loading (weights_only=False), "
                             "if safe loading fails. Only for your own files. "
                             "Scoped to the checkpoint paths named on this command line "
                             "when any are given; otherwise applies to all loads.")
    parser.add_argument("--trust-checkpoint-path", action="append", default=[], metavar="PATH",
                        help="Trust one specific checkpoint file for unsafe loading "
                             "(repeatable). Takes precedence over the global flag scope.")
    parser.add_argument("--resume-allow-corpus-change", action="store_true",
                        help="With --resume: allow resuming when the corpus content differs "
                             "from the checkpoint's recorded corpus hash. Off by default; "
                             "resuming on changed data silently continues a different run.")
    parser.add_argument("--eval-test-split", action="store_true",
                        help="After training, also evaluate on the held-out test split and "
                             "report it. The test split is never used for checkpoint "
                             "selection, early stopping, or any training decision.")

    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--steps-per-epoch", type=int, default=250)
    parser.add_argument("--eval-batches", type=int, default=30)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=128)
    parser.add_argument("--state-carry", type=int, default=4)
    parser.add_argument("--long-epochs", type=int, default=0,
                        help="Extra epochs of a final long-context stage after --epochs "
                             "(0 = off). The same weights are trained with --long-state-carry "
                             "subchunks per span (longer carried context) and an accelerated LR "
                             "decay (see --stage-lr-ratio). Validation inside this stage uses the "
                             "longer carry, so best_val is reset when the stage starts; early "
                             "stopping in the main stage jumps to this stage instead of ending.")
    parser.add_argument("--long-state-carry", type=int, default=8,
                        help="--state-carry used during the long-context stage.")
    parser.add_argument("--stage-lr-ratio", type=float, default=0.3,
                        help="With --long-epochs: the LR (as a fraction of the peak) at which the "
                             "long stage starts; the main stage cosine-decays to it, then the LR "
                             "falls linearly to --min-lr-ratio over the long stage.")
    parser.add_argument("--grad-accumulation", type=int, default=4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--tbptt-warmup", type=int, default=0,
                        help="Interior-loss TBPTT: within each --state-carry subchunk, the first N "
                             "positions only warm up the carried state (forward only, no loss, no "
                             "backward graph); loss/KD cover positions >= N. 0 (default) = loss on "
                             "every position (current behavior). Must be < --seq-len. Token-weighted "
                             "normalization stays exact over valid (non-warmup) tokens; validation "
                             "loss is unchanged. Incompatible with --train-cuda-graphs.")

    parser.add_argument("--embedding-dim", type=int, default=384)
    parser.add_argument("--hidden-size", type=int, default=384)
    parser.add_argument("--num-layers", type=int, default=2)
    parser.add_argument("--recurrent-passes", type=int, default=1,
                        help="Shared liquid-mixer depth passes per token (default 1). "
                             "Each pass has an independent temporal state; FFNs run on the final pass. "
                             "Values above 1 require equal embedding and hidden widths. Saved in checkpoints.")
    parser.add_argument("--chunk-scan", type=int, default=16,
                        help="Chunk-frozen LTC scan width for the training sequence forward "
                             "(default 16; 1 = exact sequential LTC). Values > 1 freeze recurrent "
                             "feedback at each chunk start (a different model: coefficients lag "
                             "by up to N-1 tokens) and evaluate the affine tail with an "
                             "associative scan; LTC-only. Streaming/generation stays sequential. "
                             "Saved in checkpoints; old checkpoints load as 1. Matched-token A/B "
                             "(TinyStories, 2 seeds): chunk16 ~4.7x faster wall-clock with val "
                             "loss better by 0.12-0.19; chunk64 ~9.3x but larger train/generate "
                             "mismatch — 16 is the conservative default.")
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--zoneout", type=float, default=0.1)
    parser.add_argument("--tie-weights", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mlp-head", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--residual", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--multi-tau", action=argparse.BooleanOptionalAction, default=True,
                        help="Multi-timescale tau (fast/medium/slow), mixing — "
                             "three SHARED (not per-channel) softmax weights; an enhancement, "
                             "not a change to the CfLTC concept.")
    parser.add_argument("--local-conv", action=argparse.BooleanOptionalAction, default=True,
                        help="Causal depthwise 1D conv (k=5) before the liquid core "
                             "(left-only padding — does not peek into the future).")
    parser.add_argument("--gate-mode", type=str, choices=["ltc", "cfc"], default="ltc",
                        help="ltc (by default) — exponential decay exp(-dt/tau) to "
                             "one candidate, optionally with multi-tau mixing. cfc — "
                             "closed-form formula from Hasani et al. 2022 (Nature MI): two "
                             "candidates ff1/ff2 and trainable sigmoid interpolation over "
                             "time instead of explicit ODE integration. With cfc, the "
                             "--multi-tau is ignored (this gate has no tau).")
    parser.add_argument("--memory-slots", type=int, default=3,
                        help="FIFO history slots (default: 3; 0 disables chunk memory). "
                             "Training uses --state-carry chunks; only written slots are read.")
    parser.add_argument("--memory-dim", type=int, default=64,
                        help="Compact memory projection width (default: 64, capped at hidden size). "
                             "0 restores the legacy full-width memory for old checkpoints.")
    parser.add_argument("--innovation-memory-dim", type=int, default=0,
                        help="Experimental associative side memory: 0 disables it; e.g. 32 uses "
                             "a 32x32 FP32 recurrent matrix. Reads old associations and writes "
                             "prediction-error corrections with learned continuous decay. "
                             "Adds per-token work; no attention softmax or token cache. "
                             "Stored in checkpoints; old models load with it disabled.")
    parser.add_argument("--ffn-mult", type=float, default=0.0,
                        help="0 (default) = off. >0 adds a pre-norm SwiGLU channel-mixing block "
                             "(with its own residual) after every liquid layer, with inner width "
                             "~ffn_mult*hidden_size (typical: 2.0). The block runs inside the "
                             "per-token recurrent step, so it adds parameters and per-step cost "
                             "(measure the speed on your GPU before long runs). "
                             "Stored in the checkpoint; old checkpoints are loaded with it off.")
    # Fixed architecture metadata, persisted in checkpoints; no CLI selector.
    parser.set_defaults(norm_type="rms")
    parser.add_argument("--kernel", type=str, choices=["torch", "triton"], default="torch",
                        help="Backend for LTC substep activations and tail. torch (default) uses standard "
                             "PyTorch operations; triton uses fused CUDA forward/backward "
                             "kernels (first-order gradients). Requires CUDA + Triton and "
                             "supports only --gate-mode ltc. Uses eager "
                             "recurrent steps instead of torch.compile. Run --selftest-triton "
                             "and benchmark full-model training before long runs.")
    parser.add_argument("--selftest-triton", action="store_true",
                        help="Compare the triton kernel with the torch path, benchmark it, then exit.")
    parser.add_argument("--sequence-batching", action=argparse.BooleanOptionalAction, default=False,
                        help="Batch independent sequence projections/FFNs between recurrent layers. "
                             "Opt-in execution mode; recurrence stays sequential. Stochastic training "
                             "and compiled steps retain the original schedule. AMP gradient rounding "
                             "can differ from per-token projections. Benchmark on your configuration.")
    parser.add_argument("--grad-checkpoint", action=argparse.BooleanOptionalAction, default=False,
                        help="Gradient checkpointing on every LiquidCell call. "
                             "WARNING: granularity 'one cell call per "
                             "token' is very fine-grained — checkpoint overhead "
                             "may outweigh the memory savings. Actual TBPTT memory "
                             "uses O(T) activations across the whole window. Measure on "
                             "your --batch-size/--seq-len, before relying on this "
                             "as an OOM solution.")

    parser.add_argument("--teacher-checkpoint", type=str, default=None,
                        help="Path to the teacher checkpoint for distillation (KD). "
                             "WARNING: teacher() is called without carrying hidden "
                             "between state-carry chunks (always from zero) — its "
                             "soft-labels for k>0 chunks are less informative.")
    parser.add_argument("--kd-alpha", type=float, default=0.3,
                        help="KD-loss weight: loss = (1-α)*CE + α*KL.")
    parser.add_argument("--kd-temperature", type=float, default=2.0)
    parser.add_argument("--kd-topk", type=int, default=32,
                        help="Distillation on the teacher's top-k tokens. 0 = full-vocabulary "
                             "KL. The teacher gets the carried hidden state/memory across "
                             "--state-carry subchunks (same context as the student).")
    parser.add_argument("--kd-mode", type=str, choices=["topk", "dtk", "legacy"],
                        default="topk",
                        help="Top-k distillation formula. `topk` (default) is the exact "
                             "chain-rule split of KL(teacher||student) over the teacher's top-k "
                             "set and its complement. `dtk` keeps the Bernoulli mass term at "
                             "T=1 and softens only the in-set conditional KL (LFM2-style; "
                             "no extra T^2 is applied). `legacy` reproduces the previous "
                             "formula, whose tail term is a bare mass ratio instead of a KL "
                             "and can be negative; use it only to resume old runs.")

    parser.add_argument("--optimizer", type=str, choices=["adamw", "muon"], default="adamw")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-ns-steps", type=int, default=5)
    parser.add_argument("--muon-scope", type=str, choices=["all", "out_proj"], default="all",
                        help="Which 2-D parameters Muon owns (only with --optimizer muon). "
                             "all: every hidden matrix except embedding/readout (historical "
                             "default). out_proj: only output projections, following "
                             "'Muon Meets Mamba'; input/state matrices stay in AdamW. "
                             "Changing the scope between runs is rejected on resume, "
                             "because the optimizer state is grouped by parameter.")
    parser.add_argument("--muon-scale", type=str, choices=["legacy", "rms"], default="legacy",
                        help="Muon per-matrix update scaling (only with --optimizer muon). "
                             "legacy: max(1, rows/cols)^0.5 (original heuristic, default). "
                             "rms: Moonlight RMS-matched 0.2*sqrt(max(rows, cols)) so the "
                             "orthogonalized update RMS ~= 0.2 like AdamW (arXiv:2502.16982).")
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--lr-schedule", type=str, choices=["cosine", "wsd"], default="cosine",
                        help="Learning-rate shape. `cosine` (default) is the existing "
                             "warmup + cosine decay. `wsd` (experimental, opt-in) is "
                             "warmup -> constant peak -> 1-sqrt cooldown over the last "
                             "--wsd-cooldown-ratio of the run; it exists to branch runs "
                             "from one stable checkpoint and is not validated on this model. "
                             "Incompatible with a long-context stage split.")
    parser.add_argument("--wsd-cooldown-ratio", type=float, default=0.2,
                        help="Fraction of the run spent decaying under --lr-schedule wsd "
                             "(must be in (0, 1]; ignored by the cosine default).")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--ema-decay", type=float, default=0.999)

    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--amp", type=str, choices=["auto", "fp16", "bf16", "off"], default="auto")
    parser.add_argument(
        "--compile", action="store_true",
        help="Opt in to torch.compile for recurrent steps and eligible Torch LTC "
             "chunk-frozen scans. Unseen shapes/layouts use eager fallback; "
             "Triton keeps its eager path.",
    )
    parser.add_argument("--cuda-graphs", action=argparse.BooleanOptionalAction, default=False,
                        help="Cache complete one-token CUDA inference graphs, including chunk memory. "
                             "For generation/chat only; sampling stays eager. Incompatible with --compile "
                             "and with --kernel triton. Requires a CUDA device. "
                             "Unsupported captures fall back to eager decode.")
    parser.add_argument("--train-cuda-graphs", action=argparse.BooleanOptionalAction, default=False,
                        help="Experimental CUDA graphs for training model forward/backward. "
                             "Loss, scaler, optimizer and carried-state boundaries stay eager. "
                             "Requires CUDA; incompatible with --compile and --grad-checkpoint. "
                             "Capture costs and static buffers can increase startup time/VRAM.")
    parser.add_argument(
        "--compile-mode", type=str,
        choices=["default", "reduce-overhead", "max-autotune"],
        default="default",
        help="reduce-overhead requests compiler CUDA Graph optimizations; measure actual speed. "
             "max-autotune is NOT recommended for this model — tries "
             "dozens of gemm-kernel variants for a gain that these "
             "small matrices do not provide, and may take minutes on "
             "the first call; on failure, automatically falls back to default.",
    )

    parser.add_argument("--checkpoint", type=str, default="liquid_text_best.pt")
    parser.add_argument("--last-checkpoint", type=str, default="liquid_text_last.pt")
    parser.add_argument("--save-every", type=int, default=1)
    parser.add_argument("--patience", type=int, default=15)

    parser.add_argument("--log-backend", type=str, choices=["none", "tensorboard", "wandb"], default="none",
                        help="Log training metrics in addition to stdout. none (by default) — "
                             "writes nothing. tensorboard — via torch.utils.tensorboard "
                             "(pip install tensorboard, then `tensorboard --logdir <--log-dir>`). "
                             "wandb — via Weights & Biases (pip install wandb, requires "
                             "`wandb login` in advance). If the package is not installed, training does not "
                             "fail — a warning is printed and logging is disabled.")
    parser.add_argument("--log-dir", type=str, default="runs",
                        help="Directory for TensorBoard logs (--log-backend tensorboard).")
    parser.add_argument("--wandb-project", type=str, default="liquid-lm",
                        help="W&B project name (--log-backend wandb).")
    parser.add_argument("--run-name", type=str, default=None,
                        help="Run name for logging; by default, taken from the "
                             "--checkpoint.")

    parser.add_argument("--prompt", type=str, default="Neural network")
    parser.add_argument("--generate", type=int, default=800)
    parser.add_argument("--temperature", type=float, default=0.85)
    parser.add_argument("--top-k", type=int, default=40)
    parser.add_argument("--top-p", type=float, default=0.95)
    parser.add_argument("--repetition-penalty", type=float, default=1.05)
    parser.add_argument("--repetition-window", type=int, default=128)

    parser.add_argument("--seed", type=int, default=1,
                        help="Random seed in [0, 2**32-1].")
    return parser


def _fail(parser, message: str) -> None:
    if parser is not None:
        parser.error(message)
    raise ValueError(message)


def _finite_float(args, name: str, parser=None) -> float:
    value = getattr(args, name, None)
    try:
        value = float(value)
    except (TypeError, ValueError):
        _fail(parser, f"--{name.replace('_', '-')} must be a finite number")
    if not math.isfinite(value):
        _fail(parser, f"--{name.replace('_', '-')} must be finite")
    return value


def validate_training_ranges(args, parser=None) -> None:
    """Validate option ranges that otherwise cause silent or unstable behavior.

    With a parser, invalid user input exits via parser.error (code 2);
    without one (direct/programmatic calls) it raises ValueError.
    """
    if getattr(args, "recurrent_passes", 1) < 1:
        _fail(parser, "--recurrent-passes must be >= 1")
    if getattr(args, "chunk_scan", 1) < 1:
        _fail(parser, "--chunk-scan must be >= 1")
    if getattr(args, "tbptt_warmup", 0) < 0:
        _fail(parser, "--tbptt-warmup must be >= 0")
    if getattr(args, "tbptt_warmup", 0) >= getattr(args, "seq_len", 128):
        _fail(parser, "--tbptt-warmup must be < --seq-len (every subchunk needs supervised positions)")
    if getattr(args, "tbptt_warmup", 0) > 0 and getattr(args, "train_cuda_graphs", False):
        _fail(parser, "--tbptt-warmup is incompatible with --train-cuda-graphs")
    if not math.isfinite(args.kd_alpha) or not 0.0 <= args.kd_alpha <= 1.0:
        _fail(parser, "--kd-alpha must be between 0 and 1")
    if not math.isfinite(args.kd_temperature) or args.kd_temperature <= 0.0:
        _fail(parser, "--kd-temperature must be finite and > 0")
    if not math.isfinite(args.dialogue_anchor_ratio) or not 0.0 <= args.dialogue_anchor_ratio <= 1.0:
        _fail(parser, "--dialogue-anchor-ratio must be between 0 and 1")
    if not math.isfinite(args.min_lr_ratio) or not 0.0 <= args.min_lr_ratio <= 1.0:
        _fail(parser, "--min-lr-ratio must be between 0 and 1")
    if not math.isfinite(getattr(args, "wsd_cooldown_ratio", 0.2)) or not 0.0 < getattr(
        args, "wsd_cooldown_ratio", 0.2
    ) <= 1.0:
        _fail(parser, "--wsd-cooldown-ratio must be in (0, 1]")
    if getattr(args, "lr_schedule", "cosine") == "wsd" and getattr(args, "stage_lr_ratio", None) is not None:
        _fail(parser, "--lr-schedule wsd is incompatible with --stage-lr-ratio "
                      "(the cooldown window and the long-context stage would both control the LR)")
    if getattr(args, "memory_dim", 0) < 0:
        _fail(parser, "--memory-dim must be >= 0")
    if args.memory_slots < 0:
        _fail(parser, "--memory-slots must be >= 0")
    if getattr(args, "innovation_memory_dim", 0) < 0:
        _fail(parser, "--innovation-memory-dim must be >= 0")
    if args.grad_clip < 0.0:
        _fail(parser, "--grad-clip must be >= 0")
    if args.optimizer == "muon" and args.muon_ns_steps < 1:
        _fail(parser, "--muon-ns-steps must be >= 1 when --optimizer muon")
    if hasattr(args, "lr"):
        lr = _finite_float(args, "lr", parser)
        if lr <= 0.0:
            _fail(parser, "--lr must be finite and > 0")
    if hasattr(args, "weight_decay"):
        weight_decay = _finite_float(args, "weight_decay", parser)
        if weight_decay < 0.0:
            _fail(parser, "--weight-decay must be finite and >= 0")
    if getattr(args, "save_every", 1) < 1:
        _fail(parser, "--save-every must be >= 1")
    if getattr(args, "patience", 0) < 0:
        _fail(parser, "--patience must be >= 0 (0 disables early stopping)")
    if hasattr(args, "val_split"):
        val_split = _finite_float(args, "val_split", parser)
        if not 0.01 <= val_split <= 0.5:
            _fail(parser, "--val-split must be between 0.01 and 0.5")
    if hasattr(args, "test_split"):
        test_split = _finite_float(args, "test_split", parser)
        if not 0.0 <= test_split < 1.0:
            _fail(parser, "--test-split must satisfy 0 <= test-split < 1")
        if hasattr(args, "val_split"):
            val_split = _finite_float(args, "val_split", parser)
            if val_split + test_split >= 1.0:
                _fail(parser, "--val-split + --test-split must be < 1")


def validate_generation_ranges(args, parser=None) -> None:
    """CLI sampling validation, aligned with model.validate_generation_options.

    temperature == 0 is greedy decoding; top_p must be in (0, 1];
    repetition_penalty must be >= 1 (1.0 disables it).
    """
    if getattr(args, "generate", 0) < 0:
        _fail(parser, "--generate must be >= 0")
    temperature = _finite_float(args, "temperature", parser)
    if temperature < 0.0:
        _fail(parser, "--temperature must be finite and >= 0 (0 = greedy decoding)")
    if getattr(args, "top_k", 0) < 0:
        _fail(parser, "--top-k must be >= 0")
    top_p = _finite_float(args, "top_p", parser)
    if not 0.0 < top_p <= 1.0:
        _fail(parser, "--top-p must be finite and in (0, 1]")
    repetition_penalty = _finite_float(args, "repetition_penalty", parser)
    if repetition_penalty < 1.0:
        _fail(parser, "--repetition-penalty must be finite and >= 1 (1.0 disables it)")
    if getattr(args, "repetition_window", 0) < 0:
        _fail(parser, "--repetition-window must be >= 0")


# ---------------------------------------------------------------------------
# Triton self-test
# ---------------------------------------------------------------------------


def selftest_triton_tail(device) -> int:
    """Compares the triton tail of the ltc substep with the regular torch path on
    random data (single-tau and multi-tau, including uneven bank weights and
    "hard" inputs for softplus) and measures timing. Run manually:
        python liquid_text_model.py --selftest-triton
    Requires CUDA and the triton package; otherwise honestly reports that
    there is nothing to check. Returns 0 only when the Triton path was
    actually activated and matched the torch path."""
    if not _TRITON_AVAILABLE:
        print("[SELFTEST] the triton package is not installed — nothing to check.")
        return 1
    if device.type != "cuda":
        print("[SELFTEST] A CUDA GPU is required — nothing to check.")
        return 1
    torch.manual_seed(0)
    B, H, IN = 32, 384, 384
    all_ok = True
    for multi_tau in (False, True):
        cell = LiquidCell(IN, H, ode_unfolds=1, multi_tau=multi_tau).to(device).eval()
        if multi_tau:
            cell.tau_mix.data = torch.randn(3, device=device)
        x = torch.randn(B, IN, device=device) * 3.0
        h = torch.randn(B, H, device=device)
        with torch.no_grad():
            xp, tx = cell.precompute_x(x)
            fw, fb = cell.fused_h_weights()
            cell.kernel = "torch"
            ref, _, _ = cell._ltc_step(h, xp, tx, 1.0, fw, fb)
            cell.kernel = "triton"
            if not cell._use_triton_tail(h):
                print("[SELFTEST] The triton path was not activated — check the conditions.")
                return 1
            got, _, _ = cell._ltc_step(h, xp, tx, 1.0, fw, fb)
            diff = (ref - got).abs().max().item()
            ok = diff < 1e-4
            all_ok &= ok

            def bench(kernel_name: str, iters: int = 300) -> float:
                cell.kernel = kernel_name
                for _ in range(20):
                    cell._ltc_step(h, xp, tx, 1.0, fw, fb)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(iters):
                    cell._ltc_step(h, xp, tx, 1.0, fw, fb)
                torch.cuda.synchronize()
                return (time.perf_counter() - t0) / iters * 1e3

            t_torch = bench("torch")
            t_triton = bench("triton")
        print(
            f"[SELFTEST] multi_tau={multi_tau}: max|diff|={diff:.2e} "
            f"{'OK' if ok else 'FAIL'} | torch={t_torch:.3f} ms/step, "
            f"triton={t_triton:.3f} ms/step"
        )
    print("[SELFTEST] RESULT:", "all checks passed" if all_ok else "DIFFERENCES FOUND — do not use --kernel triton")
    return 0 if all_ok else 2


def validate_eval_batches(eval_batches: int, parser=None) -> None:
    if eval_batches < 1:
        _fail(parser, "--eval-batches must be >= 1")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def _configure_console_encoding() -> None:
    for stream in (sys.stdout, sys.stdin):
        try:
            stream.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass


def main():
    _configure_console_encoding()
    parser = build_parser()
    args = parser.parse_args()
    if args.chat_history_chars < 1:
        parser.error("--chat-history-chars must be >= 1")
    if not 0 <= args.seed <= 0xFFFFFFFF:
        parser.error("--seed must be in [0, 4294967295] (2**32 - 1)")
    if args.cuda_graphs and args.compile:
        parser.error("--cuda-graphs and --compile are separate inference backends; choose one")
    if args.cuda_graphs and not (args.generate_only or args.chat or args.chat_repl):
        parser.error("--cuda-graphs is for --generate-only, --chat or --chat-repl")
    if args.train_cuda_graphs and (args.generate_only or args.chat or args.chat_repl or args.cuda_graphs):
        parser.error("--train-cuda-graphs is a training backend; use --cuda-graphs for inference")
    if args.train_cuda_graphs and (args.compile or args.grad_checkpoint):
        parser.error("--train-cuda-graphs cannot combine with --compile or --grad-checkpoint")
    set_trust_checkpoints(args.trust_checkpoint)
    _trusted_paths = list(getattr(args, "trust_checkpoint_path", []) or [])
    if args.trust_checkpoint:
        for _candidate in (getattr(args, "checkpoint", None),
                           getattr(args, "last_checkpoint", None),
                           getattr(args, "teacher_checkpoint", None)):
            if _candidate:
                _trusted_paths.append(_candidate)
    if _trusted_paths:
        set_trusted_checkpoint_paths(_trusted_paths)

    set_seed(args.seed)
    try:
        device = choose_device(args.device)
    except ValueError as exc:
        parser.error(str(exc))
    if args.cuda_graphs and device.type != "cuda":
        parser.error("--cuda-graphs requires a CUDA device (got --device cpu)")
    if args.train_cuda_graphs and device.type != "cuda":
        parser.error("--train-cuda-graphs requires CUDA")
    configure_tensor_cores(device)
    print_device_info(device)

    if args.selftest_triton:
        raise SystemExit(selftest_triton_tail(device))

    if args.info:
        checkpoint = load_checkpoint_raw(Path(args.checkpoint), torch.device("cpu"))
        print_checkpoint_info(checkpoint)
        config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
        norm_type = config.get("norm_type") if isinstance(config, dict) else None
        if norm_type != "rms":
            print(
                "[CHECKPOINT] WARNING: this checkpoint does not record RMSNorm "
                f"(norm_type={norm_type!r}); it is a retired LayerNorm-era artifact "
                "and cannot be resumed or used for generation with the current code."
            )
        return

    # Training also generates previews: reject bad sampling options before
    # spending an epoch training or loading an inference checkpoint.
    validate_generation_ranges(args, parser)

    if args.generate_only or args.chat or args.chat_repl:
        run_generate_only(args, device)
        return

    if args.grad_accumulation < 1:
        parser.error("--grad-accumulation must be >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if args.seq_len < 8:
        parser.error("--seq-len must be >= 8")
    if args.state_carry < 1:
        parser.error("--state-carry must be >= 1")
    if args.long_epochs < 0:
        parser.error("--long-epochs must be >= 0")
    if args.long_epochs > 0 and args.long_state_carry < 1:
        parser.error("--long-state-carry must be >= 1")
    if not math.isfinite(args.stage_lr_ratio) or not 0.0 < args.stage_lr_ratio <= 1.0:
        parser.error("--stage-lr-ratio must be finite and in (0, 1]")
    if not math.isfinite(args.ffn_mult) or args.ffn_mult < 0:
        parser.error("--ffn-mult must be finite and >= 0")
    if args.kd_topk < 0:
        parser.error("--kd-topk must be >= 0")
    validate_training_ranges(args, parser)
    if args.epochs < 1:
        parser.error("--epochs must be >= 1")
    if args.steps_per_epoch < 1:
        parser.error("--steps-per-epoch must be >= 1")
    validate_eval_batches(args.eval_batches, parser)
    if not math.isfinite(args.dropout) or not 0.0 <= args.dropout < 1.0:
        parser.error("--dropout must be finite and in [0, 1)")
    if not math.isfinite(args.zoneout) or not 0.0 <= args.zoneout < 1.0:
        parser.error("--zoneout must be finite and in [0, 1)")
    if not args.resume and args.tie_weights and args.embedding_dim != args.hidden_size:
        parser.error("--tie-weights requires --embedding-dim == --hidden-size")
    if args.ema_decay != 0 and not 0.8 <= args.ema_decay < 1.0:
        parser.error("--ema-decay must be 0 or in [0.8, 1)")
    if args.tokenizer == "bpe" and _HAS_TOKENIZERS and args.vocab_size < 300:
        parser.error("--vocab-size is too small for byte-level BPE (minimum 300)")

    run_training(args, device)
