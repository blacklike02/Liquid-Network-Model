"""Matched Echo vs Transformer benchmark (public, offline by default).

Trains the Echo liquid model (``liquid_lm.model.LiquidLanguageModel``) and a
minimal GPT-style Transformer control (defined in this file) under a matched
protocol: approximately equal parameter counts (``--params-target``) and an
identical total training-token budget (``--tokens``) for both arms, over one
or more seeds. Checkpoints are selected on validation loss; the held-out
test split is evaluated exactly once per arm/seed, after selection.

Data comes from a local directory of text files (``--data``, default, no
network) or, optionally, from a Hugging Face dataset download
(``--download tinystories|wikitext-2``, requires the ``datasets`` package).
Splits are file-boundary aware via
``liquid_lm.data.load_texts_with_boundaries`` +
``liquid_lm.tokenizer.encode_corpus_split`` (``characters_v1`` policy), so no
file straddles train/val/test. Both arms share the same token ids and split
(char tokenizer by default; ``--tokenizer bpe`` applies to the Echo arm only
and is disclosed in the JSON output).

Examples:
    python benchmark_matched_lm.py --data path/to/texts --output result.json
    python benchmark_matched_lm.py --download tinystories --params-target 30M \
        --tokens 20000000 --seeds 42 7 --output result.json
    python benchmark_matched_lm.py --data path/to/texts --device cpu \
        --tokens 20000 --seeds 42 --seq-len 32 --state-carry 2 --batch-size 4 \
        --echo-hidden-size 64 --echo-num-layers 2 \
        --transformer-hidden-size 64 --transformer-num-layers 2 \
        --eval-batches 4 --output smoke.json
"""

from __future__ import annotations

import argparse
import json
import math
import platform
import random
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from liquid_lm.data import clean_text, load_texts_with_boundaries, read_text_robust
from liquid_lm.layers import (
    RMSNorm,
    chunk_memory_read,
    chunk_memory_reset,
    chunk_memory_write,
)
from liquid_lm.model import (
    LiquidLanguageModel,
    clone_float_state,
    detach_hidden,
    restore_float_state,
)
from liquid_lm.optim import make_optimizer, make_scheduler
from liquid_lm.tokenizer import build_tokenizer, encode_corpus_split
from liquid_lm.training import (
    autocast_context,
    get_batch,
    grad_scaler_step_succeeded,
    make_grad_scaler,
    masked_cross_entropy,
    resolve_amp_dtype,
)

try:
    from liquid_lm.optim import _adamw_param_groups
except ImportError:  # pragma: no cover - private helper renamed upstream
    _adamw_param_groups = None


# ---------------------------------------------------------------------------
# Small utilities
# ---------------------------------------------------------------------------


def parse_param_target(text: str) -> int:
    """Parse '30M', '1.5M', '500K', '2B' or a plain integer into a count."""
    match = re.fullmatch(r"\s*([0-9]*\.?[0-9]+)\s*([KMB])?\s*", str(text), re.IGNORECASE)
    if not match:
        raise argparse.ArgumentTypeError(f"invalid --params-target value: {text!r}")
    value = float(match.group(1))
    suffix = (match.group(2) or "").upper()
    multiplier = {"": 1, "K": 10**3, "M": 10**6, "B": 10**9}[suffix]
    result = int(round(value * multiplier))
    if result < 1:
        raise argparse.ArgumentTypeError(f"--params-target must be positive, got {text!r}")
    return result


def seed_everything(seed: int) -> None:
    seed = int(seed) % (2**32)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parent,
            capture_output=True, text=True, timeout=10,
        )
    except Exception:
        return None
    if out.returncode == 0:
        return out.stdout.strip() or None
    return None


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(requested)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise SystemExit(f"--device {requested} requested but CUDA is unavailable")
    return device


# ---------------------------------------------------------------------------
# Analytic parameter counts (verified against the constructed models)
# ---------------------------------------------------------------------------


def _echo_cell_params(hidden: int, gate_mode: str) -> int:
    h = hidden
    if gate_mode == "cfc":
        # ff1_x, ff2_x (H*H+H each), ff1_h, ff2_h (H*H each),
        # time_net ((2H)*(2H)+2H), norm (H)
        return 8 * h * h + 5 * h
    # LTC multi_tau: x_proj (H*H+H), h_proj (H*H), tau_net[0] ((2H)*H+H),
    # tau_net[2] (H*3H+3H), tau_mix (3), norm (H)
    return 7 * h * h + 6 * h + 3


def echo_param_count(vocab: int, hidden: int, layers: int, ffn_mult: float,
                     memory_slots: int, memory_dim: int, gate_mode: str) -> int:
    h = hidden
    total = vocab * h          # embedding (tied readout shares this weight)
    total += 6 * h             # causal depthwise conv (kernel 5) + bias
    total += layers * _echo_cell_params(h, gate_mode)
    if ffn_mult > 0:
        inner = max(8, int(round(h * ffn_mult / 8.0)) * 8)
        total += layers * (3 * h * inner + h)  # SwiGLU w_in/w_out + norm
    total += layers * h        # learned h0 per layer
    total += h                 # final RMSNorm
    total += vocab             # readout bias (weight is tied)
    if memory_slots > 0:
        d = min(memory_dim, h) if memory_dim > 0 else h
        if memory_dim > 0:
            # CompactChunkMemory: summarize, query, key, read_gate, value
            total += 4 * h * d + 2 * d * d + 2 * d
        else:
            # Legacy full-width ChunkMemory
            total += 4 * h * h + 2 * h
    return total


def transformer_param_count(vocab: int, hidden: int, layers: int, seq_len: int,
                            tie_weights: bool, mlp_mult: int = 4) -> int:
    h = hidden
    total = vocab * h + seq_len * h  # token + learned positional embeddings
    # Per block: qkv (3H*H), attn out (H*H), MLP fc (H*4H) + proj (4H*H),
    # two RMSNorms (2H); all linears bias-free.
    total += layers * ((4 + 2 * mlp_mult) * h * h + 2 * h)
    total += h  # final RMSNorm
    if not tie_weights:
        total += vocab * h
    return total


def _best_hidden(count_fn, target: int, lo: int = 8, hi: int = 16384, step: int = 8) -> int:
    """Smallest multiple-of-step hidden size whose count reaches the target,
    refined to the neighbouring size with the closest count."""
    lo_u, hi_u = lo // step, hi // step
    while lo_u < hi_u:
        mid = (lo_u + hi_u) // 2
        if count_fn(mid * step) < target:
            lo_u = mid + 1
        else:
            hi_u = mid
    candidates = {max(1, lo_u - 1) * step, lo_u * step, (lo_u + 1) * step}
    return min(candidates, key=lambda h: abs(count_fn(h) - target))


def _pick_size(count_for, target: int, layer_candidates: list[int], preferred: int):
    """Pick (hidden, layers) minimizing relative count error; ties go to the
    layer count closest to the preferred default."""
    best = None
    for layers in layer_candidates:
        hidden = _best_hidden(lambda h, l=layers: count_for(h, l), target)
        count = count_for(hidden, layers)
        rel_err = abs(count - target) / max(target, 1)
        key = (round(rel_err, 12), abs(layers - preferred))
        if best is None or key < best[0]:
            best = (key, hidden, layers, count)
    _, hidden, layers, count = best
    return hidden, layers, count


def size_echo(target: int, vocab: int, args) -> dict:
    if args.echo_hidden_size is not None and args.echo_num_layers is not None:
        hidden, layers = args.echo_hidden_size, args.echo_num_layers
        count = echo_param_count(vocab, hidden, layers, args.ffn_mult,
                                 args.memory_slots, args.memory_dim, args.gate_mode)
        return {"hidden_size": hidden, "num_layers": layers,
                "analytic_params": count, "sizing": "explicit override"}
    candidates = [args.echo_num_layers] if args.echo_num_layers else [2, 3, 4, 6, 8]
    hidden, layers, count = _pick_size(
        lambda h, l: echo_param_count(vocab, h, l, args.ffn_mult,
                                      args.memory_slots, args.memory_dim, args.gate_mode),
        target, candidates, preferred=4,
    )
    if args.echo_hidden_size is not None:
        hidden = args.echo_hidden_size
        count = echo_param_count(vocab, hidden, layers, args.ffn_mult,
                                 args.memory_slots, args.memory_dim, args.gate_mode)
    return {"hidden_size": hidden, "num_layers": layers,
            "analytic_params": count, "sizing": "auto (closest to target)"}


def _n_heads_for(hidden: int) -> int:
    heads = max(1, hidden // 64)
    while heads > 1 and hidden % heads != 0:
        heads -= 1
    return heads


def size_transformer(target: int, vocab: int, args, tf_seq_len: int) -> dict:
    if args.transformer_hidden_size is not None and args.transformer_num_layers is not None:
        hidden, layers = args.transformer_hidden_size, args.transformer_num_layers
        count = transformer_param_count(vocab, hidden, layers, tf_seq_len, args.tie_weights)
        return {"hidden_size": hidden, "num_layers": layers, "n_heads": _n_heads_for(hidden),
                "analytic_params": count, "sizing": "explicit override"}
    candidates = [args.transformer_num_layers] if args.transformer_num_layers else [4, 6, 8, 12]
    hidden, layers, count = _pick_size(
        lambda h, l: transformer_param_count(vocab, h, l, tf_seq_len, args.tie_weights),
        target, candidates, preferred=6,
    )
    if args.transformer_hidden_size is not None:
        hidden = args.transformer_hidden_size
        count = transformer_param_count(vocab, hidden, layers, tf_seq_len, args.tie_weights)
    return {"hidden_size": hidden, "num_layers": layers, "n_heads": _n_heads_for(hidden),
            "analytic_params": count, "sizing": "auto (closest to target)"}


# ---------------------------------------------------------------------------
# Transformer control arm (defined here; Echo uses liquid_lm.model)
# ---------------------------------------------------------------------------


class TransformerBlock(nn.Module):
    """Pre-norm block: RMSNorm -> causal SDPA attention -> residual,
    RMSNorm -> GELU MLP -> residual. All projections are bias-free."""

    def __init__(self, dim: int, n_heads: int, dropout: float, mlp_mult: int = 4):
        super().__init__()
        if dim % n_heads != 0:
            raise ValueError(f"hidden size {dim} must be divisible by n_heads {n_heads}")
        self.n_heads = n_heads
        self.head_dim = dim // n_heads
        self.norm1 = RMSNorm(dim)
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.attn_out = nn.Linear(dim, dim, bias=False)
        self.norm2 = RMSNorm(dim)
        self.fc = nn.Linear(dim, mlp_mult * dim, bias=False)
        self.proj = nn.Linear(mlp_mult * dim, dim, bias=False)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch, seq, dim = x.shape
        h = self.norm1(x)
        q, k, v = self.qkv(h).view(batch, seq, 3, self.n_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.drop(self.attn_out(attn.transpose(1, 2).reshape(batch, seq, dim)))
        x = x + self.drop(self.proj(F.gelu(self.fc(self.norm2(x)))))
        return x


class GPTControl(nn.Module):
    """Minimal GPT: token + learned positional embeddings, pre-norm blocks,
    final RMSNorm, optional tied LM head. ``forward`` returns logits only."""

    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int,
                 n_heads: int, max_seq_len: int, dropout: float = 0.0,
                 tie_weights: bool = True):
        super().__init__()
        self.vocab_size = vocab_size
        self.hidden_size = hidden_size
        self.num_layers = num_layers
        self.n_heads = n_heads
        self.max_seq_len = max_seq_len
        self.tie_weights = tie_weights
        self.tok_emb = nn.Embedding(vocab_size, hidden_size)
        self.pos_emb = nn.Embedding(max_seq_len, hidden_size)
        self.emb_drop = nn.Dropout(dropout)
        self.blocks = nn.ModuleList(
            TransformerBlock(hidden_size, n_heads, dropout) for _ in range(num_layers)
        )
        self.final_norm = RMSNorm(hidden_size)
        self.lm_head = nn.Linear(hidden_size, vocab_size, bias=False)
        if tie_weights:
            self.lm_head.weight = self.tok_emb.weight
        self._reset_parameters()

    def _reset_parameters(self):
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        seq = tokens.size(1)
        if seq > self.max_seq_len:
            raise ValueError(f"sequence length {seq} exceeds max_seq_len {self.max_seq_len}")
        positions = torch.arange(seq, device=tokens.device)
        x = self.emb_drop(self.tok_emb(tokens) + self.pos_emb(positions).unsqueeze(0))
        for block in self.blocks:
            x = block(x)
        return self.lm_head(self.final_norm(x))


# ---------------------------------------------------------------------------
# Corpus loading
# ---------------------------------------------------------------------------


def load_downloaded(name: str, max_examples: int, min_chars: int) -> tuple[str, list[int]]:
    """Download a public corpus with `datasets` and join examples with
    file-style boundaries (one boundary per example)."""
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise SystemExit(
            f"--download {name} requires the 'datasets' package (pip install datasets); "
            "install it or use --data with a local text directory."
        ) from exc
    try:
        if name == "tinystories":
            dataset = load_dataset("roneneldan/TinyStories", split="train")
        else:
            dataset = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="train")
    except Exception as exc:
        raise SystemExit(f"failed to download {name} via datasets: {exc}") from exc

    parts: list[str] = []
    boundaries: list[int] = []
    offset = 0
    for index, example in enumerate(dataset):
        if max_examples > 0 and index >= max_examples:
            break
        text = clean_text(str(example.get("text", "") or ""))
        if not text:
            continue
        if parts:
            offset += 2  # the "\n\n" separator inserted by the join below
        boundaries.append(offset)
        parts.append(text)
        offset += len(text)
    corpus = "\n\n".join(parts)
    if len(corpus) < min_chars:
        raise SystemExit(
            f"downloaded corpus too small: {len(corpus)} chars < --min-chars {min_chars}; "
            "raise --download-max-examples"
        )
    print(f"[DATA] downloaded {name}: {len(parts)} examples, {len(corpus):,} chars")
    return corpus, boundaries


def load_corpus(args) -> tuple[str, list[int], str]:
    if args.download:
        corpus, boundaries = load_downloaded(args.download, args.download_max_examples, args.min_chars)
        return corpus, boundaries, f"download:{args.download}"
    data_path = Path(args.data)
    if data_path.is_file():
        corpus, _ = read_text_robust(data_path)
        corpus = clean_text(corpus)
        if len(corpus) < args.min_chars:
            raise SystemExit(f"corpus too small: {len(corpus)} chars < --min-chars {args.min_chars}")
        return corpus, [0], f"file:{data_path}"
    if not data_path.is_dir():
        raise SystemExit(f"--data path does not exist or is not a file/directory: {data_path}")
    corpus, boundaries = load_texts_with_boundaries(
        data_path, min_chars=args.min_chars, max_file_mb=args.max_file_mb,
        shuffle_files=args.shuffle_files, file_headers=args.file_headers,
    )
    return corpus, boundaries, f"dir:{data_path}"


def encode_split(tokenizer, corpus: str, boundaries, args) -> dict:
    """Encode train/val/test with the project's split policy; returns the
    concatenated ids plus split lengths (val is the middle slice)."""
    if args.test_split > 0:
        encoded, train_len, test_len = encode_corpus_split(
            tokenizer, corpus, args.val_split, "characters_v1",
            test_split=args.test_split, boundaries=boundaries,
        )
    else:
        encoded, train_len = encode_corpus_split(
            tokenizer, corpus, args.val_split, "characters_v1",
            boundaries=boundaries,
        )
        test_len = 0
    total = len(encoded)
    return {
        "encoded": encoded,
        "train_len": int(train_len),
        "val_len": int(total - train_len - test_len),
        "test_len": int(test_len),
        "vocab_size": int(tokenizer.vocab_size),
    }


# ---------------------------------------------------------------------------
# Evaluation (shared interface; Echo carries recurrent state + chunk memory)
# ---------------------------------------------------------------------------


@torch.inference_mode()
def evaluate_arm(model, arm: str, data: torch.Tensor, batch_size: int, seq_len: int,
                 state_carry: int, device: torch.device, start: int, end: int,
                 batches: int, amp_dtype, seed: int) -> float:
    model.eval()
    gen = torch.Generator(device=data.device)
    gen.manual_seed(int(seed))
    loss_sum = torch.zeros((), device=data.device)
    token_sum = torch.zeros((), device=data.device)
    vocab = model.vocab_size
    if arm == "echo":
        span = seq_len * state_carry
        for _ in range(batches):
            x_span, y_span = get_batch(data, batch_size, span, start, end, gen=gen)
            hidden = None
            memory = chunk_memory_reset(model, x_span.shape[0], device)
            for k in range(state_carry):
                xk = x_span[:, k * seq_len:(k + 1) * seq_len]
                yk = y_span[:, k * seq_len:(k + 1) * seq_len]
                hidden = chunk_memory_read(model, hidden, memory)
                with autocast_context(device, amp_dtype):
                    logits, hidden = model(xk, hidden=hidden)
                    _, sum_loss, valid = masked_cross_entropy(
                        logits.reshape(-1, vocab), yk.reshape(-1))
                loss_sum += sum_loss.detach().float()
                token_sum += valid.float()
                if k < state_carry - 1:
                    memory = chunk_memory_write(model, hidden, memory)
                    if memory is not None:
                        memory = memory.detach()
                hidden = detach_hidden(hidden)
    else:
        for _ in range(batches):
            x, y = get_batch(data, batch_size, seq_len, start, end, gen=gen)
            with autocast_context(device, amp_dtype):
                logits = model(x)
                _, sum_loss, valid = masked_cross_entropy(
                    logits.reshape(-1, vocab), y.reshape(-1))
            loss_sum += sum_loss.detach().float()
            token_sum += valid.float()
    if token_sum.item() == 0:
        raise ValueError("evaluation produced zero target tokens; split too small for seq_len")
    return (loss_sum / token_sum.clamp(min=1.0)).item()


# ---------------------------------------------------------------------------
# Model / optimizer construction
# ---------------------------------------------------------------------------


def build_echo(vocab: int, sizing: dict, args, device: torch.device):
    model = LiquidLanguageModel(
        vocab_size=vocab,
        embedding_dim=sizing["hidden_size"],
        hidden_size=sizing["hidden_size"],
        num_layers=sizing["num_layers"],
        dropout=args.dropout,
        zoneout=args.zoneout,
        tie_weights=args.tie_weights,
        ffn_mult=args.ffn_mult,
        gate_mode=args.gate_mode,
        memory_slots=args.memory_slots,
        memory_dim=args.memory_dim,
        norm_type="rms",
    )
    model.to(device)
    kernel_actual = model.set_kernel(args.kernel)
    return model, kernel_actual


def build_transformer(vocab: int, sizing: dict, tf_seq_len: int, args, device: torch.device):
    model = GPTControl(
        vocab_size=vocab,
        hidden_size=sizing["hidden_size"],
        num_layers=sizing["num_layers"],
        n_heads=sizing["n_heads"],
        max_seq_len=tf_seq_len,
        dropout=args.dropout,
        tie_weights=args.tie_weights,
    )
    model.to(device)
    return model


def make_transformer_optimizer(model, args, device):
    """Plain AdamW with the same hyper-parameters (and no-decay grouping when
    available) as the Echo AdamW path. Muon is Echo-only; see disclosures."""
    kwargs = dict(lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    if _adamw_param_groups is not None:
        groups = _adamw_param_groups(model.named_parameters(), args.weight_decay)
        return torch.optim.AdamW(groups, **kwargs)
    return torch.optim.AdamW(model.parameters(), **kwargs)


def echo_optimizer_args(args) -> SimpleNamespace:
    return SimpleNamespace(
        optimizer=args.optimizer, lr=args.lr, muon_lr=args.muon_lr,
        muon_momentum=args.muon_momentum, muon_ns_steps=args.muon_ns_steps,
        muon_scale=args.muon_scale, weight_decay=args.weight_decay,
    )


# ---------------------------------------------------------------------------
# Training one arm/seed
# ---------------------------------------------------------------------------


def train_one(arm: str, seed: int, split: dict, sizing: dict, args,
              device: torch.device, tf_seq_len: int) -> dict:
    seed_everything(seed)
    data = torch.from_numpy(np.asarray(split["encoded"]).astype(np.int32)).to(device)
    train_len = split["train_len"]
    val_start, val_end = train_len, len(split["encoded"]) - split["test_len"]
    test_start, test_end = val_end, len(split["encoded"])
    vocab = split["vocab_size"]
    amp_dtype = resolve_amp_dtype(device, args.amp)

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    arm_start = time.perf_counter()

    kernel_actual = None
    if arm == "echo":
        model, kernel_actual = build_echo(vocab, sizing, args, device)
        optimizer = make_optimizer(model, echo_optimizer_args(args), device)
        optimizer_name = args.optimizer
        tokens_per_step = args.batch_size * args.seq_len * args.state_carry
        eval_seq_len = args.seq_len
    else:
        model = build_transformer(vocab, sizing, tf_seq_len, args, device)
        optimizer = make_transformer_optimizer(model, args, device)
        optimizer_name = "adamw"
        tokens_per_step = args.batch_size * tf_seq_len
        eval_seq_len = tf_seq_len

    total_steps = max(1, args.tokens // tokens_per_step)
    eval_every = args.eval_every_steps if args.eval_every_steps > 0 else max(1, total_steps // 10)
    scheduler = make_scheduler(optimizer, total_steps, args.warmup_steps, args.min_lr_ratio)
    scaler = make_grad_scaler(amp_dtype is not None, device)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed % (2**32))

    params_actual = count_parameters(model)
    best_val = math.inf
    best_step = 0
    best_state = None
    tokens_seen = 0
    train_start = time.perf_counter()
    model.train()
    optimizer.zero_grad(set_to_none=True)

    for step in range(1, total_steps + 1):
        if arm == "echo":
            span = args.seq_len * args.state_carry
            x_span, y_span = get_batch(data, args.batch_size, span, 0, train_len, gen=gen)
            hidden = None
            memory = chunk_memory_reset(model, x_span.shape[0], device)
            finite_ok = True
            for k in range(args.state_carry):
                xk = x_span[:, k * args.seq_len:(k + 1) * args.seq_len]
                yk = y_span[:, k * args.seq_len:(k + 1) * args.seq_len]
                hidden = chunk_memory_read(model, hidden, memory)
                with autocast_context(device, amp_dtype):
                    logits, hidden = model(xk, hidden=hidden)
                    raw_loss, sum_loss, _ = masked_cross_entropy(
                        logits.reshape(-1, vocab), yk.reshape(-1))
                    loss = sum_loss / max(1, args.batch_size * span)
                finite_ok = finite_ok and bool(torch.isfinite(raw_loss.detach()).item())
                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()
                if k < args.state_carry - 1:
                    memory = chunk_memory_write(model, hidden, memory)
                    if memory is not None:
                        memory = memory.detach()
                hidden = detach_hidden(hidden)
                del logits, raw_loss, sum_loss, loss
            if scaler is None and not finite_ok:
                raise FloatingPointError(f"non-finite loss at step {step} (arm={arm}, seed={seed})")
        else:
            x, y = get_batch(data, args.batch_size, tf_seq_len, 0, train_len, gen=gen)
            with autocast_context(device, amp_dtype):
                logits = model(x)
                raw_loss, _, _ = masked_cross_entropy(logits.reshape(-1, vocab), y.reshape(-1))
            if scaler is None and not bool(torch.isfinite(raw_loss.detach()).item()):
                raise FloatingPointError(f"non-finite loss at step {step} (arm={arm}, seed={seed})")
            if scaler is not None:
                scaler.scale(raw_loss).backward()
            else:
                raw_loss.backward()
            del logits, raw_loss

        if scaler is not None:
            scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(
            model.parameters(), args.grad_clip if args.grad_clip > 0 else math.inf,
            error_if_nonfinite=scaler is None,
        )
        if scaler is not None:
            updated = grad_scaler_step_succeeded(optimizer, scaler)
        else:
            optimizer.step()
            updated = True
        optimizer.zero_grad(set_to_none=True)
        if updated:
            scheduler.step()
        tokens_seen += tokens_per_step

        if step % eval_every == 0 or step == total_steps:
            val_loss = evaluate_arm(
                model, arm, data, args.batch_size, eval_seq_len, args.state_carry,
                device, val_start, val_end, args.eval_batches, amp_dtype, seed=1234,
            )
            if val_loss < best_val:
                best_val = val_loss
                best_step = step
                best_state = clone_float_state(model)
            model.train()
            print(f"[{arm} seed={seed}] step {step}/{total_steps} "
                  f"tokens={tokens_seen:,} val={val_loss:.4f} best={best_val:.4f}")

    if device.type == "cuda":
        torch.cuda.synchronize(device)  # wall time must include queued GPU work
    train_wall = time.perf_counter() - train_start

    # Final train/val losses describe the end-of-training weights; the test
    # split is touched only once, after restoring the best-val weights.
    train_loss_final = evaluate_arm(
        model, arm, data, args.batch_size, eval_seq_len, args.state_carry,
        device, 0, train_len, args.eval_batches, amp_dtype, seed=555,
    )
    val_loss_final = evaluate_arm(
        model, arm, data, args.batch_size, eval_seq_len, args.state_carry,
        device, val_start, val_end, args.eval_batches, amp_dtype, seed=1234,
    )

    test_loss = None
    if split["test_len"] > eval_seq_len * (args.state_carry if arm == "echo" else 1) + 1:
        if best_state is not None:
            restore_float_state(model, best_state)
        test_loss = evaluate_arm(
            model, arm, data, args.batch_size, eval_seq_len, args.state_carry,
            device, test_start, test_end, args.eval_batches, amp_dtype, seed=987654,
        )

    if device.type == "cuda":
        torch.cuda.synchronize(device)  # wall time must include queued GPU work
    total_wall = time.perf_counter() - arm_start
    peak_vram = None
    if device.type == "cuda":
        peak_vram = int(torch.cuda.max_memory_allocated(device))

    result = {
        "seed": int(seed),
        "params_actual": int(params_actual),
        "params_analytic_estimate": int(sizing["analytic_params"]),
        "params_rel_error_vs_target": abs(params_actual - args.params_target) / max(args.params_target, 1),
        "optimizer_effective": optimizer_name,
        "kernel_actual": kernel_actual,
        "steps": int(total_steps),
        "tokens_budget": int(args.tokens),
        "tokens_seen": int(tokens_seen),
        "train_loss_final": float(train_loss_final),
        "val_loss_final": float(val_loss_final),
        "val_loss_best": float(best_val) if math.isfinite(best_val) else None,
        "best_step": int(best_step),
        "test_loss": float(test_loss) if test_loss is not None else None,
        "train_wall_time_s": float(train_wall),
        "total_wall_time_s": float(total_wall),
        "tokens_per_sec": float(tokens_seen / max(train_wall, 1e-9)),
        "peak_vram_bytes": peak_vram,
    }
    del model, data, optimizer, best_state
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Matched Echo (liquid) vs Transformer benchmark at approximately "
                    "equal parameter counts and identical training-token budgets.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data", type=Path, default=None,
                        help="local text file or directory of text files (offline default source)")
    parser.add_argument("--download", choices=["tinystories", "wikitext-2"], default=None,
                        help="download a public corpus via datasets instead of --data")
    parser.add_argument("--download-max-examples", type=int, default=20000,
                        help="cap on downloaded examples (0 = all)")
    parser.add_argument("--output", type=Path, default=Path("benchmark_matched.json"),
                        help="JSON results path")
    parser.add_argument("--arms", nargs="+", choices=["echo", "transformer"],
                        default=["echo", "transformer"], help="arms to run")
    parser.add_argument("--params-target", type=parse_param_target, default="30M",
                        help="target parameter count per arm, e.g. 30M, 500K, 12000000")
    parser.add_argument("--tokens", type=int, default=20_000_000,
                        help="total training-token budget, identical for both arms")
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 7],
                        help="seeds (each arm is trained once per seed)")
    parser.add_argument("--seq-len", type=int, default=128, help="Echo subchunk length")
    parser.add_argument("--state-carry", type=int, default=4,
                        help="Echo carried subchunks per span (effective context seq-len*state-carry)")
    parser.add_argument("--transformer-seq-len", type=int, default=None,
                        help="Transformer attention window (default: --seq-len)")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--device", type=str, default="auto", help="auto, cpu, cuda, cuda:N")
    parser.add_argument("--kernel", choices=["torch", "triton"], default="torch",
                        help="Echo liquid-cell backend (Echo arm only)")
    parser.add_argument("--gate-mode", choices=["ltc", "cfc"], default="ltc", help="Echo gate mode")
    parser.add_argument("--optimizer", choices=["adamw", "muon"], default="adamw",
                        help="Echo optimizer; the Transformer arm always uses AdamW")
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--muon-lr", type=float, default=0.02)
    parser.add_argument("--muon-momentum", type=float, default=0.95)
    parser.add_argument("--muon-ns-steps", type=int, default=5)
    parser.add_argument("--muon-scale", choices=["legacy", "rms"], default="legacy")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--grad-clip", type=float, default=1.0)
    parser.add_argument("--warmup-steps", type=int, default=100)
    parser.add_argument("--min-lr-ratio", type=float, default=0.1)
    parser.add_argument("--dropout", type=float, default=0.05, help="dropout for both arms")
    parser.add_argument("--zoneout", type=float, default=0.1, help="Echo zoneout")
    parser.add_argument("--ffn-mult", type=float, default=0.0,
                        help="Echo FFN multiplier (0 disables, the project CLI default)")
    parser.add_argument("--memory-slots", type=int, default=3, help="Echo chunk-memory slots")
    parser.add_argument("--memory-dim", type=int, default=64, help="Echo compact memory width")
    parser.add_argument("--tie-weights", action=argparse.BooleanOptionalAction, default=True,
                        help="tie LM head to the token embedding (both arms)")
    parser.add_argument("--tokenizer", choices=["char", "bpe"], default="char",
                        help="char: shared by both arms; bpe: Echo arm only (disclosed)")
    parser.add_argument("--vocab-size", type=int, default=8000, help="BPE vocabulary size")
    parser.add_argument("--val-split", type=float, default=0.1)
    parser.add_argument("--test-split", type=float, default=0.1,
                        help="held-out test fraction, evaluated once after val selection")
    parser.add_argument("--eval-batches", type=int, default=30)
    parser.add_argument("--eval-every-steps", type=int, default=0,
                        help="validation cadence in steps (0 = about 10 evals per run)")
    parser.add_argument("--amp", choices=["auto", "fp16", "bf16", "off"], default="auto")
    parser.add_argument("--min-chars", type=int, default=1000)
    parser.add_argument("--max-file-mb", type=float, default=0.0)
    parser.add_argument("--shuffle-files", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--file-headers", action=argparse.BooleanOptionalAction, default=False)
    parser.add_argument("--echo-hidden-size", type=int, default=None,
                        help="explicit Echo hidden size (skips auto-sizing for that arm)")
    parser.add_argument("--echo-num-layers", type=int, default=None,
                        help="explicit Echo layer count (skips auto-sizing for that arm)")
    parser.add_argument("--transformer-hidden-size", type=int, default=None,
                        help="explicit Transformer hidden size (skips auto-sizing for that arm)")
    parser.add_argument("--transformer-num-layers", type=int, default=None,
                        help="explicit Transformer layer count (skips auto-sizing for that arm)")
    parser.add_argument("--deterministic", action=argparse.BooleanOptionalAction, default=True,
                        help="seed all RNGs and enable deterministic algorithms (warn-only)")
    parser.add_argument("--threads", type=int, default=None,
                        help="torch CPU threads (default: PyTorch default)")
    return parser


def validate_args(args, parser) -> None:
    if bool(args.data) == bool(args.download):
        parser.error("exactly one of --data or --download is required")
    if args.tokens < 1:
        parser.error("--tokens must be positive")
    if args.seq_len < 2:
        parser.error("--seq-len must be >= 2")
    if args.state_carry < 1:
        parser.error("--state-carry must be >= 1")
    if args.batch_size < 1:
        parser.error("--batch-size must be >= 1")
    if not (0.0 <= args.val_split < 1.0) or not (0.0 <= args.test_split < 1.0) \
            or args.val_split + args.test_split >= 1.0:
        parser.error("--val-split/--test-split must be in [0,1) and sum to < 1")
    for seed in args.seeds:
        if not 0 <= seed <= 2**32 - 1:
            parser.error(f"--seeds values must be in [0, 2**32-1], got {seed}")
    if args.ffn_mult < 0 or args.memory_slots < 0 or args.memory_dim < 0:
        parser.error("--ffn-mult/--memory-slots/--memory-dim must be >= 0")
    for name in ("echo_hidden_size", "transformer_hidden_size"):
        value = getattr(args, name)
        if value is not None and value < 8:
            parser.error(f"--{name.replace('_', '-')} must be >= 8")
    for name in ("echo_num_layers", "transformer_num_layers"):
        value = getattr(args, name)
        if value is not None and value < 1:
            parser.error(f"--{name.replace('_', '-')} must be >= 1")


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    validate_args(args, parser)

    if args.threads is not None:
        torch.set_num_threads(max(1, args.threads))
    device = resolve_device(args.device)
    tf_seq_len = args.transformer_seq_len or args.seq_len

    deterministic_enabled = False
    if args.deterministic:
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
            deterministic_enabled = True
        except Exception:
            deterministic_enabled = False

    corpus, boundaries, source = load_corpus(args)
    print(f"[DATA] source={source} chars={len(corpus):,} boundaries={len(boundaries)}")

    # Tokenizers/splits: char is shared; BPE (Echo only) gets its own split.
    tok_corpus_char = corpus
    char_tokenizer = build_tokenizer(tok_corpus_char, "char", args.vocab_size)
    char_split = encode_split(char_tokenizer, corpus, boundaries, args)
    splits = {"char": char_split}
    disclosures = [
        "Transformer context window is --transformer-seq-len (default --seq-len); "
        "Echo effective context is --seq-len * --state-carry via carried recurrent "
        "state and chunk memory. Token budgets are matched, contexts are architectural.",
        "Checkpoints are selected by periodic validation loss; the test split is "
        "evaluated once per arm/seed after restoring the best-validation weights.",
        "train_loss_final/val_loss_final are measured on the end-of-training weights "
        "with --eval-batches fixed-seed windows; val_loss_best is the selection metric.",
    ]
    if args.tokenizer == "bpe":
        train_fraction = 1.0 - args.val_split - args.test_split
        bpe_tokenizer = build_tokenizer(
            corpus[:int(len(corpus) * train_fraction)], "bpe", args.vocab_size)
        splits["bpe"] = encode_split(bpe_tokenizer, corpus, boundaries, args)
        disclosures.append(
            "BPE tokenizer used for the Echo arm only; the Transformer arm uses the "
            "char tokenizer. Token budgets are therefore tokenizer-specific and the "
            "arms are not token-for-token comparable in this configuration."
        )
    if args.optimizer == "muon":
        disclosures.append(
            "Muon optimizer applies to the Echo arm only (liquid_lm.optim hybrid); "
            "the Transformer arm uses AdamW with the same lr/weight-decay."
        )

    echo_split = splits[args.tokenizer]
    echo_sizing = size_echo(args.params_target, echo_split["vocab_size"], args) \
        if "echo" in args.arms else None
    tf_sizing = size_transformer(args.params_target, char_split["vocab_size"], args, tf_seq_len) \
        if "transformer" in args.arms else None

    arms_out: dict = {}
    for arm in args.arms:
        if arm == "echo":
            sizing, split = echo_sizing, echo_split
        else:
            sizing, split = tf_sizing, char_split
        print(f"[{arm}] sizing={sizing} vocab={split['vocab_size']} "
              f"train={split['train_len']:,} val={split['val_len']:,} test={split['test_len']:,}")
        seed_results = []
        for seed in args.seeds:
            seed_results.append(train_one(arm, seed, split, sizing, args, device, tf_seq_len))
        summary = {"sizing": sizing, "tokenizer": args.tokenizer if arm == "echo" else "char",
                   "seeds": seed_results}
        for key in ("val_loss_best", "test_loss", "train_loss_final", "tokens_per_sec"):
            values = [r[key] for r in seed_results if r[key] is not None]
            summary[f"mean_{key}"] = float(statistics.mean(values)) if values else None
        arms_out[arm] = summary

    config = {}
    for key, value in vars(args).items():
        config[key] = str(value) if isinstance(value, Path) else value
    config["params_target"] = int(args.params_target)
    config["transformer_seq_len_effective"] = int(tf_seq_len)

    output = {
        "config": config,
        "environment": {
            "python_version": platform.python_version(),
            "platform": platform.platform(),
            "torch_version": torch.__version__,
            "torch_cuda_version": torch.version.cuda,
            "cuda_available": bool(torch.cuda.is_available()),
            "device": str(device),
            "git_commit": git_commit(),
            "deterministic_algorithms_enabled": deterministic_enabled,
        },
        "data": {
            "source": source,
            "corpus_chars": len(corpus),
            "num_boundaries": len(boundaries),
            "splits": {
                kind: {k: v for k, v in split.items() if k != "encoded"}
                for kind, split in splits.items()
            },
        },
        "arms": arms_out,
        "disclosures": disclosures,
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with open(args.output, "w", encoding="utf-8") as stream:
        json.dump(output, stream, indent=2, ensure_ascii=False)
    print(f"[DONE] wrote {args.output}")
    for arm, summary in arms_out.items():
        print(f"[{arm}] mean val_best={summary['mean_val_loss_best']} "
              f"mean test={summary['mean_test_loss']} "
              f"params={[r['params_actual'] for r in summary['seeds']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
