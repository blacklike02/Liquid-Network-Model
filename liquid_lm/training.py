"""Training: batching, loss, AMP, EMA, evaluation and the main training loop."""

from __future__ import annotations

import hashlib
import json
import math
import os
import tempfile
import time
import gc
from contextlib import ExitStack
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .data import (
    BOT_TAG,
    EXAMPLE_END_TAG,
    SYSTEM_TAG,
    USER_TAG,
    load_texts,
    load_texts_with_boundaries,
)
from .layers import chunk_memory_read, chunk_memory_reset, chunk_memory_write
from .inference import _memory_chunk_size
from .job_control import TrainingControl
from .model import (
    ARCH_KEYS,
    LiquidLanguageModel,
    _arch_value,
    clone_float_state,
    create_model_from_config,
    validate_retired_config,
    detach_hidden,
    get_base_model,
    load_checkpoint_raw,
    load_inference_checkpoint,
    load_model_state_compat,
    print_checkpoint_info,
    restore_float_state,
    save_checkpoint,
)
from .optim import make_optimizer, make_scheduler
from .training_graphs import TrainingCudaGraphs
from .tokenizer import (
    _HAS_TOKENIZERS,
    build_tokenizer,
    default_stop_ids,
    encode_corpus_split,
    tokenizer_from_checkpoint,
)
from .utils import TrainLogger, cuda_memory_report


# ---------------------------------------------------------------------------
# Batching, dialogue anchors and loss mask
# ---------------------------------------------------------------------------


@lru_cache(maxsize=8)
def _batch_offsets(device, seq_len):
    """Bound device-buffer retention when a process uses many span lengths."""
    return torch.arange(seq_len + 1, device=device)


IGNORE_INDEX = -100


def restore_resume_data_settings(args, saved_cfg: dict) -> None:
    """Restore settings that define corpus order and the train/validation split."""
    args.shuffle_files = bool(saved_cfg.get("shuffle_files", False))
    args.file_headers = bool(saved_cfg.get("file_headers", True))
    if saved_cfg.get("fim_rate", 0.0):
        raise ValueError("Cannot resume a retired FIM corpus recipe; use the earlier revision.")
    args.data_split_policy = saved_cfg.get("data_split_policy", "legacy_tokens")

    if "val_split" in saved_cfg:
        saved_val_split = float(saved_cfg["val_split"])
        if float(args.val_split) != saved_val_split:
            print(
                f"[RESUME] val_split: {args.val_split} -> {saved_val_split} "
                "(from checkpoint)"
            )
        args.val_split = saved_val_split
    if "test_split" in saved_cfg:
        saved_test_split = float(saved_cfg["test_split"])
        if float(getattr(args, "test_split", 0.0)) != saved_test_split:
            print(
                f"[RESUME] test_split: {getattr(args, 'test_split', 0.0)} -> {saved_test_split} "
                "(from checkpoint)"
            )
        args.test_split = saved_test_split
    else:
        # Old checkpoints predate the test split: resume with it off.
        args.test_split = 0.0


# ---------------------------------------------------------------------------
# Checkpoint schedule fingerprint, RNG state and payload patching
# ---------------------------------------------------------------------------

# Args that define the LR schedule / step accounting. Persisted in every
# checkpoint written by training; on resume a mismatch is rejected (mirrors
# the ARCH_KEYS restore pattern) because silently continuing would run a
# different schedule than the one the optimizer/scheduler state encodes.
SCHEDULE_KEYS = (
    "steps_per_epoch", "grad_accumulation",
    "warmup_steps", "min_lr_ratio", "stage_lr_ratio", "lr", "muon_lr",
    "optimizer", "weight_decay", "muon_scale",
    # Muon state is grouped by which parameters each optimizer owns, so a scope
    # change cannot be migrated. validate_schedule_fingerprint skips keys that
    # are absent from the saved dict, which keeps pre-existing checkpoints
    # resumable while making a changed scope an explicit error for new ones.
    "muon_scope",
    # Shifts the gradient horizon (the first N positions of every subchunk are
    # unsupervised), so a resume with a different value trains a different
    # objective under the same step counter. Absent in older checkpoints, which
    # the skip-absent rule above keeps resumable.
    "tbptt_warmup",
)


def schedule_fingerprint(args) -> dict:
    """Schedule-defining args as stored in checkpoints (JSON-friendly)."""
    fp = {}
    for name in SCHEDULE_KEYS:
        value = getattr(args, name, None)
        fp[name] = None if value is None else (float(value) if isinstance(value, float) else value)
    return fp


def validate_schedule_fingerprint(args, saved_cfg: dict) -> None:
    """Reject resume when schedule-defining args differ from the checkpoint.

    Old checkpoints without a stored fingerprint are accepted (the scheduler
    state itself still has to load, see the atomic resume below); new
    checkpoints always carry one. Total epochs are deliberately excluded:
    extending training on resume is legitimate, and the loaded scheduler
    state (step count + base LRs) keeps the remaining decay consistent.
    """
    saved = saved_cfg.get("schedule_fingerprint")
    if not isinstance(saved, dict):
        return
    current = schedule_fingerprint(args)
    mismatches = []
    for name in SCHEDULE_KEYS:
        if name not in saved:
            continue
        if current.get(name) != saved.get(name):
            mismatches.append(f"{name}: checkpoint={saved.get(name)!r} requested={current.get(name)!r}")
    if mismatches:
        raise ValueError(
            "Resume rejected: schedule-defining arguments differ from the checkpoint "
            f"({'; '.join(mismatches)}). Re-run with the original schedule or start fresh."
        )


def capture_rng_state() -> dict:
    """Snapshot CPU (and CUDA, when present) RNG states for exact resume."""
    state = {"cpu": torch.get_rng_state()}
    if torch.cuda.is_available():
        try:
            state["cuda"] = torch.cuda.get_rng_state_all()
        except Exception:
            pass
    return state


def restore_rng_state(state) -> None:
    """Restore RNG states saved by :func:`capture_rng_state`.

    Old checkpoints without RNG state are accepted silently (skip restore).
    """
    if not isinstance(state, dict):
        return
    cpu = state.get("cpu")
    if cpu is not None:
        torch.set_rng_state(cpu)
    cuda_states = state.get("cuda")
    if cuda_states is not None and torch.cuda.is_available():
        try:
            torch.cuda.set_rng_state_all(cuda_states)
        except Exception:
            pass


def _patch_checkpoint_payload(path, updates: dict) -> None:
    """Atomically merge ``updates`` into an existing checkpoint file.

    ``save_checkpoint`` (model.py) owns the base payload; training-only
    fields (schedule fingerprint, RNG, bad_epochs, processed_tokens,
    val-loss breakdown, inference-only marker) are merged here with the
    same write-temp-then-replace discipline so a failed patch never
    corrupts the checkpoint ``save_checkpoint`` just wrote.
    """
    path = Path(path)
    payload = load_checkpoint_raw(path, torch.device("cpu"))
    payload.update(updates)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary_path = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="wb", prefix=f".{path.name}.", suffix=".tmp",
            dir=path.parent, delete=False,
        ) as stream:
            temporary_path = Path(stream.name)
            torch.save(payload, stream)
        os.replace(temporary_path, path)
    finally:
        if temporary_path is not None:
            temporary_path.unlink(missing_ok=True)


def _save_training_checkpoint(
    path, model, optimizer, scheduler, scaler, epoch, global_step,
    train_loss, val_loss, best_val, tokenizer, args,
    ema_state=None, corpus_sha256=None, bad_epochs=0, processed_tokens=0,
    val_loss_raw=None, val_loss_ema=None, inference_only=False,
):
    """``save_checkpoint`` plus training-owned payload fields.

    ``val_loss`` always means the *candidate* loss used for checkpoint
    selection (min of raw/EMA when EMA is on); ``val_loss_raw`` and
    ``val_loss_ema`` record the individual values so the meaning is
    unambiguous in both best and last files. ``inference_only`` marks
    EMA-best artifacts whose optimizer/scheduler/scaler states were
    stripped (they cannot be resumed; use the last checkpoint for that).
    """
    save_checkpoint(
        path, model, optimizer, scheduler, scaler, epoch, global_step,
        train_loss, val_loss, best_val, tokenizer, args,
        ema_state=ema_state, corpus_sha256=corpus_sha256,
    )
    updates = {
        "schedule_fingerprint": schedule_fingerprint(args),
        "rng_state": capture_rng_state(),
        "bad_epochs": int(bad_epochs),
        "processed_tokens": int(processed_tokens),
        "val_loss_raw": val_loss_raw,
        "val_loss_ema": val_loss_ema,
        "inference_only": bool(inference_only),
    }
    if inference_only:
        updates["optimizer_state"] = None
        updates["scheduler_state"] = None
        updates["scaler_state"] = None
    _patch_checkpoint_payload(path, updates)


def _last_lrs(optimizer, scheduler) -> list:
    """All param-group LRs, preferring the scheduler's view when available."""
    get_last = getattr(scheduler, "get_last_lr", None)
    if callable(get_last):
        try:
            lrs = [float(v) for v in get_last()]
            if lrs:
                return lrs
        except Exception:
            pass
    return [float(g["lr"]) for g in optimizer.param_groups]


def _lr_metrics(optimizer, scheduler) -> dict:
    """``train/lr`` (first group, backward compatible) plus per-group LRs."""
    lrs = _last_lrs(optimizer, scheduler)
    metrics = {"train/lr": lrs[0] if lrs else 0.0}
    for i, lr in enumerate(lrs):
        metrics[f"train/lr_group{i}"] = lr
    return metrics


def validate_training_targets(train_mask, split: int) -> None:
    """Reject loss masks that leave the entire training split without targets."""
    mask = np.asarray(train_mask, dtype=bool)
    if split <= 1 or not mask[1:split].any():
        raise ValueError(
            "Loss masking excluded every target token from the training split. "
            "Check the dialogue tags, --loss-mask, and --val-split."
        )


def get_batch(
    data: torch.Tensor,
    batch_size: int,
    seq_len: int,
    split_start: int,
    split_end: int,
    gen: torch.Generator | None = None,
    anchors: torch.Tensor | None = None,
    anchor_ratio: float = 0.0,
    train_mask: torch.Tensor | None = None,
):
    max_start = split_end - seq_len - 1
    if max_start < split_start:
        raise ValueError("Not enough text for the selected seq_len and train/val split.")
    ar = _batch_offsets(data.device, seq_len)
    randint_kwargs = {"generator": gen} if gen is not None else {}
    if anchors is not None and len(anchors) > 0 and anchor_ratio > 0.0:
        n_anchor = int(round(batch_size * min(1.0, anchor_ratio)))
        n_random = batch_size - n_anchor
        anchor_pick = torch.randint(0, len(anchors), (n_anchor,), device=data.device, **randint_kwargs)
        starts_anchor = anchors[anchor_pick]
        if n_random > 0:
            starts_random = torch.randint(
                split_start, max_start + 1, (n_random,),
                device=data.device, **randint_kwargs,
            )
            starts = torch.cat([starts_anchor, starts_random])
        else:
            starts = starts_anchor
    else:
        starts = torch.randint(
            split_start, max_start + 1, (batch_size,),
            device=data.device, **randint_kwargs,
        )
    idx = starts[:, None] + ar
    windows = data[idx]
    x = windows[:, :-1]
    if x.dtype != torch.long:
        x = x.long()
    x = x.contiguous()
    y = windows[:, 1:]
    if y.dtype != torch.long:
        y = y.long()
    if train_mask is not None:
        mask_windows = train_mask[idx][:, 1:]
        y = y.masked_fill(~mask_windows, IGNORE_INDEX)
    return x, y.contiguous()


def build_dialogue_anchors(encoded, tokenizer, seq_len, split_start, split_end) -> np.ndarray:
    user_id = tokenizer.token_to_id(USER_TAG)
    if user_id is None:
        return np.empty(0, dtype=np.int64)
    positions = np.where(encoded == user_id)[0]
    max_start = split_end - seq_len - 1
    valid = positions[(positions >= split_start) & (positions <= max_start)]
    return valid.astype(np.int64)


def build_train_mask(encoded, tokenizer) -> np.ndarray:
    n = len(encoded)
    user_id = tokenizer.token_to_id(USER_TAG)
    system_id = tokenizer.token_to_id(SYSTEM_TAG)
    bot_id = tokenizer.token_to_id(BOT_TAG)
    end_id = tokenizer.token_to_id(EXAMPLE_END_TAG)
    if user_id is None or bot_id is None:
        return np.ones(n, dtype=bool)
    breakpoints: list[tuple[int, bool]] = [(0, True)]
    for tid in (user_id, system_id, bot_id):
        if tid is None:
            continue
        for p in np.where(encoded == tid)[0]:
            breakpoints.append((int(p), False))
    for p in np.where(encoded == bot_id)[0]:
        if p + 1 < n:
            breakpoints.append((int(p) + 1, True))
    if end_id is not None:
        for p in np.where(encoded == end_id)[0]:
            breakpoints.append((int(p), True))
    breakpoints.sort(key=lambda pair: (pair[0], not pair[1]))
    mask = np.empty(n, dtype=bool)
    for i, (start, state) in enumerate(breakpoints):
        end = breakpoints[i + 1][0] if i + 1 < len(breakpoints) else n
        if end > start:
            mask[start:end] = state
    return mask


# ---------------------------------------------------------------------------
# Loss
# ---------------------------------------------------------------------------


def masked_cross_entropy(logits, targets):
    valid_count = (targets != IGNORE_INDEX).sum()
    sum_loss = F.cross_entropy(logits, targets, ignore_index=IGNORE_INDEX, reduction="sum")
    loss = sum_loss / valid_count.clamp(min=1)
    return loss, sum_loss, valid_count


def count_valid_targets(y_span, seq_len, warmup=0):
    """Count supervised targets in a span, excluding TBPTT warmup prefixes.

    With ``warmup > 0`` the first ``warmup`` positions of every subchunk
    (``seq_len`` wide) carry no loss, so they are excluded here; this keeps
    the token-weighted gradient renormalization exact over valid tokens.
    """
    if warmup <= 0:
        return (y_span != IGNORE_INDEX).sum()
    batch, span = y_span.shape
    carry = span // seq_len
    valid = y_span.reshape(batch, carry, seq_len)[:, :, warmup:]
    return (valid != IGNORE_INDEX).sum()


# ---------------------------------------------------------------------------
# Knowledge distillation losses
# ---------------------------------------------------------------------------


def validate_distillation_tokenizers(student_tokenizer, teacher_tokenizer) -> None:
    """Require identical token semantics before aligning teacher/student logits.

    Distillation feeds token IDs produced by the student tokenizer directly to
    the teacher. Equal vocabulary sizes are not sufficient: IDs can refer to
    different tokens in independently trained tokenizers.
    """
    if teacher_tokenizer.vocab_size != student_tokenizer.vocab_size:
        raise ValueError(
            f"Vocab teacher ({teacher_tokenizer.vocab_size}) != "
            f"student ({student_tokenizer.vocab_size})."
        )
    if teacher_tokenizer.to_config() != student_tokenizer.to_config():
        raise ValueError(
            "Teacher and student tokenizers must have identical tokenizer "
            "configurations for distillation. Student token IDs are passed "
            "directly to the teacher, and logits are aligned by token ID; "
            "matching vocabulary sizes alone is insufficient."
        )


def kd_loss_full(student_logits, teacher_logits, temperature):
    """Per-token KL(teacher || student) over the full vocabulary, both softened
    by `temperature`. Inputs (N, V) -> output (N,)."""
    log_ps = F.log_softmax(student_logits.float() / temperature, dim=-1)
    pt = F.softmax(teacher_logits.float() / temperature, dim=-1)
    return F.kl_div(log_ps, pt, reduction="none", log_target=False).sum(dim=-1)


KD_MODES = ("topk", "dtk", "legacy")


def _log1mexp(log_p):
    """log(1 - p) given log(p), accurate when p -> 0 and when p -> 1."""
    return torch.log((-torch.expm1(log_p)).clamp_min(torch.finfo(log_p.dtype).tiny))


def _bernoulli_kl(log_pt, log_ps):
    """KL(Bernoulli(exp(log_pt)) || Bernoulli(exp(log_ps))) in log space."""
    # exp(-inf) == 0 and log1mexp(-inf) == 0, so a fully saturated teacher
    # contributes exactly zero instead of producing NaN.
    log_qt = _log1mexp(log_pt)
    log_qs = _log1mexp(log_ps)
    return log_pt.exp() * (log_pt - log_ps) + log_qt.exp() * (log_qt - log_qs)


def _weighted_log_ratio(log_p, delta):
    """p * (log p_t - log p_s), zero wherever the ratio is undefined.

    ``delta`` is -inf only where the teacher assigns exactly zero probability,
    and ``p`` is then zero too, so the true contribution is zero; the guard
    keeps 0 * inf from becoming NaN through autograd.
    """
    return torch.where(torch.isfinite(delta), log_p.exp() * delta, torch.zeros_like(delta))


def kd_loss_topk(student_logits, teacher_logits, temperature, k, mode="topk"):
    """Per-token top-k distillation loss. Inputs (N, V) -> output (N,).

    ``mode="topk"`` (default) is the exact chain-rule split of KL(p_t || p_s).
    The teacher's top-k set I and its complement I^c give

        KL =  P_t*log(P_t/P_s) + P_t*KL(p_t|I  || p_s|I )
                  + Q_t*log(Q_t/Q_s) + Q_t*KL(p_t|I^c || p_s|I^c)

    where P_t, Q_t are the teacher masses inside and outside I and p|I is the
    renormalised distribution. Because p_t = P_t*q_t on I, the first two terms
    collapse to ``sum_I p_t*(log p_t - log p_s)``, which is what is evaluated,
    and likewise for the complement, so the result is an exact KL and its
    gradient is exact too.

    ``mode="dtk"`` is the LFM2 decoupled-temperature variant: the Bernoulli
    mass pair stays at T=1 while the head conditional is softened by T and
    weighted by T^2 * P_t. It is a loss, not a KL, and it is returned already
    scaled (callers must not apply another T^2).

    ``mode="legacy"`` reproduces the pre-2026-12 formula, whose tail bucket is
    a bare mass ratio rather than a KL. It can be negative and must not be used
    for new runs; it exists to resume and to reproduce earlier results.
    """
    if mode not in KD_MODES:
        raise ValueError(f"Unknown KD mode: {mode!r} (expected one of {KD_MODES})")
    s = student_logits.float() / temperature
    t = teacher_logits.float() / temperature
    k = max(1, min(int(k), t.size(-1)))
    if k == t.size(-1):
        return kd_loss_full(student_logits, teacher_logits, temperature)
    log_ps = F.log_softmax(s, dim=-1)
    log_pt = F.log_softmax(t, dim=-1)
    idx = torch.topk(t, k, dim=-1).indices  # temperature does not change the order
    lt = log_pt.gather(-1, idx)
    ls = log_ps.gather(-1, idx)
    # Sum the complement in log space. Subtracting top-k mass from 1 loses
    # tiny tails in float32; clamping them also removes the student's gradient.
    log_tail_t = torch.logsumexp(log_pt.scatter(-1, idx, float("-inf")), dim=-1)
    log_tail_s = torch.logsumexp(log_ps.scatter(-1, idx, float("-inf")), dim=-1)
    if mode == "legacy":
        head_kl = (lt.exp() * (lt - ls)).sum(dim=-1)
        tail_kl = log_tail_t.exp() * (log_tail_t - log_tail_s)
        return head_kl + tail_kl
    in_head = torch.zeros_like(log_pt, dtype=torch.bool).scatter(-1, idx, True)
    head = _weighted_log_ratio(lt, lt - ls).sum(dim=-1)
    delta = log_pt - log_ps
    tail = _weighted_log_ratio(log_pt, delta).masked_fill(in_head, 0.0).sum(dim=-1)
    if mode == "topk":
        return head + tail
    # DTK: untempered Bernoulli mass plus a tempered, mass-weighted conditional
    # KL inside the teacher's top-k. Only the head is conditioned on, which is
    # the reduced-cost form the LFM2 recipe uses.
    log_pt1 = F.log_softmax(teacher_logits.float(), dim=-1)
    log_ps1 = F.log_softmax(student_logits.float(), dim=-1)
    mass = _bernoulli_kl(torch.logsumexp(log_pt1.gather(-1, idx), dim=-1),
                         torch.logsumexp(log_ps1.gather(-1, idx), dim=-1))
    log_qt = F.log_softmax(lt, dim=-1)
    log_qs = F.log_softmax(ls, dim=-1)
    head_cond = (log_qt.exp() * (log_qt - log_qs)).sum(dim=-1)
    pt1 = torch.logsumexp(log_pt1.gather(-1, idx), dim=-1).exp()
    return mass + (temperature ** 2) * pt1 * head_cond


# ---------------------------------------------------------------------------
# Mixed precision
# ---------------------------------------------------------------------------


def resolve_amp_dtype(device, requested):
    if requested == "off" or device.type != "cuda":
        return None
    if requested == "fp16":
        return torch.float16
    if requested == "bf16":
        return torch.bfloat16
    if hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


def make_grad_scaler(enabled, device):
    if not enabled or device.type != "cuda":
        return None
    try:
        return torch.amp.GradScaler("cuda", enabled=True)
    except (AttributeError, TypeError):
        return torch.cuda.amp.GradScaler(enabled=True)


def autocast_context(device, amp_dtype):
    if amp_dtype is None:
        return torch.autocast(device_type=device.type, enabled=False)
    return torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=True)


def grad_scaler_step_succeeded(optimizer, scaler) -> bool:
    """Run one scaled optimizer step and detect GradScaler overflow skips.

    GradScaler lowers its scale when inf/NaN gradients cause it to skip the
    optimizer update. The LR scheduler, global step counter and EMA must only
    advance when the underlying optimizer actually updates the parameters.
    """
    scale_before = scaler.get_scale()
    scaler.step(optimizer)
    scaler.update()
    return scaler.get_scale() >= scale_before


def normalize_gradients_by_valid_tokens(model, max_tokens: int, valid_tokens: int) -> bool:
    """Rescale accumulated gradients to the mean over supervised target tokens.

    Each summed loss is divided by the maximum number of positions in the
    accumulation group. This rescales the resulting gradients to a mean over
    actually valid targets, which matters when dialogue loss masking is active.
    Returns False when the group contains no valid targets.
    """
    if max_tokens < 1:
        raise ValueError("max_tokens must be >= 1")
    valid_tokens = int(valid_tokens)
    if valid_tokens <= 0:
        return False
    factor = float(max_tokens) / valid_tokens
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter.grad.mul_(factor)
    return True


# ---------------------------------------------------------------------------
# Exponential moving average
# ---------------------------------------------------------------------------


class EMA:
    def __init__(self, model, decay=0.999):
        self.decay = float(decay)
        self.updates = 0
        self.shadow = {
            k: v.detach().clone()
            for k, v in get_base_model(model).state_dict().items()
            if v.dtype.is_floating_point
        }

    @classmethod
    def from_state(cls, state, decay, device=None):
        obj = cls.__new__(cls)
        obj.decay = float(decay)
        obj.updates = int(state.get("updates", 0))
        # Clone so later in-place EMA updates never alias/mutate the payload.
        obj.shadow = {
            k: (v.detach().clone().to(device=device) if device is not None
                else v.detach().clone())
            for k, v in state["shadow"].items()
        }
        return obj

    def state_dict(self):
        return {"updates": self.updates, "shadow": self.shadow}

    @torch.no_grad()
    def update(self, model):
        self.updates += 1
        d = min(self.decay, (1.0 + self.updates) / (10.0 + self.updates))
        msd = get_base_model(model).state_dict()
        keys = list(self.shadow.keys())
        shadow = [self.shadow[k] for k in keys]
        params = [msd[k] for k in keys]
        torch._foreach_mul_(shadow, d)
        torch._foreach_add_(shadow, params, alpha=1.0 - d)

    @torch.no_grad()
    def copy_to(self, model):
        msd = get_base_model(model).state_dict()
        for k, v in self.shadow.items():
            msd[k].copy_(v)


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------


@torch.inference_mode()
def evaluate(
    model, data, batch_size, seq_len, state_carry, device,
    split_start, split_end, batches, amp_dtype,
    train_mask=None, anchors=None, anchor_ratio=0.0, seed=1234,
):
    model.eval()
    base_model = get_base_model(model)
    gen = torch.Generator(device=data.device)
    # Deterministic per call; the caller rotates the seed by epoch so the
    # same validation windows are not reused every epoch, while raw and EMA
    # weights evaluated in one epoch share the seed and stay paired.
    gen.manual_seed(int(seed))
    loss_sum = torch.zeros((), device=data.device)
    token_sum = torch.zeros((), device=data.device)
    span = seq_len * state_carry
    for _ in range(batches):
        x_span, y_span = get_batch(
            data, batch_size, span, split_start, split_end, gen=gen,
            anchors=anchors, anchor_ratio=anchor_ratio, train_mask=train_mask,
        )
        hidden = None
        memory = chunk_memory_reset(base_model, x_span.shape[0], device)
        for k in range(state_carry):
            xk = x_span[:, k * seq_len : (k + 1) * seq_len]
            yk = y_span[:, k * seq_len : (k + 1) * seq_len]
            hidden = chunk_memory_read(base_model, hidden, memory)
            with autocast_context(device, amp_dtype):
                logits, hidden = model(xk, hidden=hidden)
                _loss, sum_loss, valid_count = masked_cross_entropy(
                    logits.reshape(-1, model.vocab_size), yk.reshape(-1),
                )
            loss_sum += sum_loss.detach().float()
            token_sum += valid_count.float()
            if k < state_carry - 1:
                memory = chunk_memory_write(base_model, hidden, memory)
                if memory is not None:
                    memory = memory.detach()
            hidden = detach_hidden(hidden)
            del logits, _loss, sum_loss, valid_count
    if token_sum.item() == 0:
        raise ValueError(
            "Validation produced zero unmasked target tokens. Increase --eval-batches "
            "or check --loss-mask and the validation data."
        )
    return (loss_sum / torch.clamp(token_sum, min=1.0)).item()


def _evaluate_test_split(args, model, tokenizer, device, amp_dtype, test_data=None, test_start=None, test_end=None):
    """Evaluate the held-out test split after training (never for selection).

    ``test_data``/``test_start``/``test_end`` are sliced from the
    already-encoded corpus in ``_run_training`` (isolated generator inside
    :func:`evaluate`). Returns ``None`` when no test split exists.
    """
    seq_len = int(getattr(args, "seq_len", 128))
    state_carry = max(1, int(getattr(args, "state_carry", 1)))
    if test_data is None:
        print("[TEST] No test split available; skipping.")
        return None
    data = test_data
    start = 0 if test_start is None else int(test_start)
    end = int(data.shape[0]) if test_end is None else int(test_end)
    if end - start <= seq_len * state_carry + 2:
        print("[TEST] Test split too small for seq_len/state_carry; skipping.")
        return None
    return evaluate(
        model, data, int(getattr(args, "batch_size", 16)), seq_len, state_carry,
        device, start, end,
        int(getattr(args, "eval_batches", 30)), amp_dtype, seed=987654,
    )


# ---------------------------------------------------------------------------
# Training loop
# ---------------------------------------------------------------------------


def run_training(args, device):
    # Always stop logger workers, including after failed forward/backward/save.
    with ExitStack() as resources:
        return _run_training(args, device, resources)


def _run_training(args, device, resources):
    data_dir = Path(args.data)
    checkpoint_path = Path(args.checkpoint)
    last_checkpoint_path = Path(args.last_checkpoint)
    control = TrainingControl.from_environment()
    if control is not None:
        control.check_output(checkpoint_path)
        control.check_output(last_checkpoint_path)
        control.update(status="preparing")

    start_epoch = 0
    global_step = 0
    best_val = math.inf
    bad_epochs = 0
    processed_tokens = 0
    resume_payload = None

    resume_tokenizer = None
    if args.resume:
        resume_payload = load_checkpoint_raw(last_checkpoint_path, torch.device("cpu"))
        saved_cfg = resume_payload["config"]
        validate_retired_config(saved_cfg)
        restore_resume_data_settings(args, saved_cfg)
        resume_tokenizer = tokenizer_from_checkpoint(resume_payload)

    tbptt_warmup = int(getattr(args, "tbptt_warmup", 0) or 0)
    if tbptt_warmup < 0:
        raise ValueError("--tbptt-warmup must be >= 0")
    if tbptt_warmup >= int(args.seq_len):
        raise ValueError(
            f"--tbptt-warmup ({tbptt_warmup}) must be < --seq-len ({args.seq_len}); "
            "otherwise every subchunk would have no supervised positions."
        )
    if tbptt_warmup > 0 and getattr(args, "train_cuda_graphs", False):
        raise ValueError(
            "--tbptt-warmup is incompatible with --train-cuda-graphs: the graphed "
            "chunk forward/backward assumes loss on every position. "
            "Disable one of the two flags."
        )

    val_split = float(args.val_split)
    if not 0.01 <= val_split <= 0.5:
        raise ValueError("--val-split must be between 0.01 and 0.5")
    test_split = float(getattr(args, "test_split", 0.0))
    if not 0.0 <= test_split < 1.0:
        raise ValueError("--test-split must satisfy 0 <= test-split < 1")
    if val_split + test_split >= 1.0:
        raise ValueError("--val-split + --test-split must be < 1")
    args.test_split = test_split

    try:
        corpus, boundaries = load_texts_with_boundaries(
            data_dir, min_chars=args.min_chars, max_file_mb=args.max_file_mb,
            shuffle_files=args.shuffle_files, file_headers=args.file_headers,
        )
    except Exception:
        corpus = load_texts(
            data_dir, min_chars=args.min_chars, max_file_mb=args.max_file_mb,
            shuffle_files=args.shuffle_files, file_headers=args.file_headers,
        )
        boundaries = None
    corpus_sha = hashlib.sha256(corpus.encode("utf-8", errors="ignore")).hexdigest()

    if args.resume:
        tokenizer = resume_tokenizer
        saved_config = resume_payload["config"]
        if args.tokenizer != tokenizer.kind:
            print(f"[RESUME] tokenizer: {args.tokenizer} -> {tokenizer.kind}")
        for name in ARCH_KEYS:
            saved = _arch_value(saved_config, name)
            if saved is None:
                continue
            current = getattr(args, name, None)
            if current != saved:
                print(f"[RESUME] {name}: {current} -> {saved} (from checkpoint)")
                setattr(args, name, saved)
        saved_sha = resume_payload.get("corpus_sha256")
        if saved_sha != corpus_sha and not getattr(args, "resume_allow_corpus_change", False):
            # A missing hash counts as a mismatch: without it we cannot prove
            # the corpus (and therefore the split/token meanings) is unchanged.
            raise ValueError(
                "Resume rejected: corpus differs from the checkpoint "
                f"(saved sha256={saved_sha!r}, current={corpus_sha!r}). "
                "Pass --resume-allow-corpus-change to override explicitly."
            )
        if saved_sha != corpus_sha:
            print("[RESUME] WARNING: corpus changed (explicitly allowed).")
    else:
        kind = args.tokenizer
        if kind == "bpe" and not _HAS_TOKENIZERS:
            print("[DATA] The 'tokenizers' library is not installed — falling back to char.")
            kind = "char"
        tok_corpus = corpus if kind == "char" else corpus[: int(len(corpus) * (1.0 - val_split - test_split))]
        tokenizer = build_tokenizer(tok_corpus, kind, args.vocab_size)
        args.data_split_policy = "characters_v1" if kind == "bpe" else "legacy_tokens"
        del tok_corpus

    vocab_size = tokenizer.vocab_size
    print(f"[DATA] Tokenizer: {tokenizer.kind} | vocab: {vocab_size}")

    if args.teacher_checkpoint and args.kd_topk > 0 and args.kd_topk >= vocab_size:
        # kd_loss_topk clamps k to the vocabulary and then falls back to the full
        # KL, so --kd-mode would be silently ignored: every mode produces the
        # same loss. Reject it instead of training under a misleading flag.
        raise ValueError(
            f"--kd-topk={args.kd_topk} covers the whole vocabulary ({vocab_size}), "
            "so top-k distillation degenerates to the full KL and --kd-mode has no "
            f"effect. Use --kd-topk in [1, {vocab_size - 1}] or --kd-topk 0 for "
            "the full-KL path explicitly."
        )

    if test_split > 0:
        if args.data_split_policy == "legacy_tokens":
            raise ValueError(
                "test_split is not supported with the legacy_tokens policy; "
                "use characters_v1 (BPE tokenizer)."
            )
        encoded, split, test_len = encode_corpus_split(
            tokenizer, corpus, val_split, args.data_split_policy,
            test_split=test_split, boundaries=boundaries,
        )
    else:
        encoded, split = encode_corpus_split(
            tokenizer, corpus, val_split, args.data_split_policy,
            boundaries=boundaries,
        )
        test_len = 0
    val_end = len(encoded) - test_len
    print(f"[DATA] Corpus tokens: {len(encoded):,}")
    print(f"[DATA] Split: {args.data_split_policy} | train: {split:,} | validation: {val_end - split:,}" + (f" | test: {test_len:,}" if test_len else ""))
    corpus_chars, corpus_tokens = len(corpus), len(encoded)
    del corpus
    state_carry = max(1, int(args.state_carry))
    long_epochs = max(0, int(args.long_epochs))
    long_state_carry = max(1, int(args.long_state_carry)) if long_epochs > 0 else state_carry
    max_state_carry = max(state_carry, long_state_carry)
    total_epochs = args.epochs + long_epochs
    if long_epochs > 0 and long_state_carry <= state_carry:
        print("[STAGE] WARNING: --long-state-carry is not larger than --state-carry; "
              "the final stage will not use a longer context.")
    if args.memory_slots > 0 and max_state_carry < 2:
        print("[MODEL] WARNING: --state-carry 1 provides no historical chunks; "
              "memory cannot learn retrieval from previous chunks.")
    span_len = args.seq_len * state_carry
    max_span_len = args.seq_len * max_state_carry
    if split <= max_span_len + 2:
        raise ValueError("Training portion is too small.")
    if val_end - split <= max_span_len + 2:
        raise ValueError("Validation portion is too small.")
    if test_len and test_len <= max_span_len + 2:
        raise ValueError("Test portion is too small.")

    data = torch.from_numpy(encoded.astype(np.int32))
    if device.type == "cuda":
        data = data.to(device)

    train_mask = None
    if args.loss_mask:
        train_mask_np = build_train_mask(encoded, tokenizer)
        validate_training_targets(train_mask_np, split)
        if not train_mask_np.all():
            train_mask = torch.from_numpy(train_mask_np)
            if device.type == "cuda":
                train_mask = train_mask.to(device)
            masked_frac = 1.0 - train_mask_np.mean()
            print(f"[DATA] Loss mask: {masked_frac * 100:.1f}% of tokens excluded from loss.")
        else:
            print("[DATA] No dialogue tags found in corpus — loss mask is unnecessary.")
        del train_mask_np

    dialogue_anchors = None
    val_dialogue_anchors = None
    if args.dialogue_anchor_ratio > 0.0:
        anchors_np = build_dialogue_anchors(encoded, tokenizer, max_span_len, 0, split)
        val_anchors_np = build_dialogue_anchors(encoded, tokenizer, max_span_len, split, val_end)
        if len(anchors_np) > 0:
            dialogue_anchors = torch.from_numpy(anchors_np)
            if device.type == "cuda":
                dialogue_anchors = dialogue_anchors.to(device)
            print(f"[DATA] Найдено {len(anchors_np):,} диалоговых примеров (train).")
        else:
            print("[DATA] No dialogue examples — sampling is random.")
        if len(val_anchors_np) > 0:
            val_dialogue_anchors = torch.from_numpy(val_anchors_np)
            if device.type == "cuda":
                val_dialogue_anchors = val_dialogue_anchors.to(device)
        del anchors_np, val_anchors_np

    del encoded

    model = LiquidLanguageModel(
        vocab_size=vocab_size,
        embedding_dim=args.embedding_dim,
        hidden_size=args.hidden_size,
        num_layers=args.num_layers,
        dropout=args.dropout,
        zoneout=args.zoneout,
        tie_weights=args.tie_weights,
        mlp_head=args.mlp_head,
        residual=args.residual,
        multi_tau=args.multi_tau,
        local_conv=args.local_conv,
        use_checkpoint=args.grad_checkpoint,
        gate_mode=args.gate_mode,
        memory_slots=args.memory_slots,
        memory_dim=args.memory_dim,
        ffn_mult=args.ffn_mult,
        norm_type=args.norm_type,
        innovation_memory_dim=args.innovation_memory_dim,
        recurrent_passes=args.recurrent_passes,
        chunk_scan=getattr(args, "chunk_scan", 1),
    ).to(device)
    model.set_sequence_batching(getattr(args, "sequence_batching", False))

    if args.gate_mode == "cfc" and args.multi_tau:
        print("[MODEL] --multi-tau is ignored with --gate-mode cfc (there is no tau parameter).")

    if resume_payload is not None:
        load_model_state_compat(model, resume_payload.pop("model_state"))

    base_model = get_base_model(model)
    if args.kernel != "torch":
        base_model.set_kernel(args.kernel)

    parameter_count = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[MODEL] Parameters: {parameter_count:,}")
    print(
        f"[MODEL] emb={args.embedding_dim} | hidden={args.hidden_size} | "
        f"layers={args.num_layers} | recurrent_passes={args.recurrent_passes} | "
        f"chunk_scan={getattr(args, 'chunk_scan', 1)} | "
        f"carry={state_carry} | gate={args.gate_mode} | "
        f"multi_tau={args.multi_tau if args.gate_mode == 'ltc' else False} | "
        f"memory_slots={args.memory_slots} | memory_dim={args.memory_dim} | "
        f"innovation_memory_dim={args.innovation_memory_dim} | "
        f"ffn_mult={args.ffn_mult} | norm={args.norm_type} | "
        f"local_conv={args.local_conv} | ckpt={args.grad_checkpoint}"
    )
    if long_epochs > 0:
        print(
            f"[STAGE] main: {args.epochs} эпох, carry={state_carry} (span {span_len}) | "
            f"long: {long_epochs} эпох, carry={long_state_carry} "
            f"(span {args.seq_len * long_state_carry}) | "
            f"LR на старте long-стадии = {args.stage_lr_ratio:g} от пика, "
            f"затем линейно до {args.min_lr_ratio:g}"
        )

    optimizer = make_optimizer(model, args, device)
    updates_per_epoch = math.ceil(args.steps_per_epoch / args.grad_accumulation)
    total_updates = total_epochs * updates_per_epoch
    scheduler = make_scheduler(
        optimizer=optimizer, total_steps=total_updates,
        warmup_steps=args.warmup_steps, min_lr_ratio=args.min_lr_ratio,
        stage_split_step=args.epochs * updates_per_epoch if long_epochs > 0 else None,
        stage_lr_ratio=args.stage_lr_ratio,
        schedule=getattr(args, "lr_schedule", "cosine"),
        wsd_cooldown_ratio=getattr(args, "wsd_cooldown_ratio", 0.2),
    )
    if getattr(args, "lr_schedule", "cosine") == "wsd":
        cooldown_ratio = float(getattr(args, "wsd_cooldown_ratio", 0.2))
        cooldown_start = total_updates - max(1, int(round(cooldown_ratio * total_updates)))
        print(
            f"[SCHED] wsd (experimental): warmup {args.warmup_steps} | stable to update "
            f"{cooldown_start} | 1-sqrt cooldown to {args.min_lr_ratio:g}"
        )

    amp_dtype = resolve_amp_dtype(device, args.amp)
    scaler = make_grad_scaler(amp_dtype == torch.float16, device)
    print(f"[AMP] {'Enabled: ' + str(amp_dtype) if amp_dtype is not None else 'Disabled'}")
    train_graphs = None
    if getattr(args, "train_cuda_graphs", False):
        if args.compile:
            raise ValueError("Training CUDA graphs cannot combine with --compile")
        train_graphs = TrainingCudaGraphs(base_model, amp_dtype)
        resources.callback(train_graphs.close)
        print("[TRAIN GRAPHS] Enabled for model forward/backward; loss and optimizer stay eager.")

    teacher = None
    if args.teacher_checkpoint:
        teacher_payload = load_inference_checkpoint(Path(args.teacher_checkpoint))
        teacher_tokenizer = tokenizer_from_checkpoint(teacher_payload)
        validate_distillation_tokenizers(tokenizer, teacher_tokenizer)
        teacher = create_model_from_config(
            vocab_size=vocab_size, config=teacher_payload["config"], device=device,
        )
        load_model_state_compat(teacher, teacher_payload.pop("model_state"))
        teacher.eval()
        if args.kernel != "torch":
            teacher.set_kernel(args.kernel)
        teacher.set_sequence_batching(getattr(args, "sequence_batching", False))
        for p in teacher.parameters():
            p.requires_grad = False
        del p, teacher_payload, teacher_tokenizer
        print(f"[KD] Teacher loaded: {args.teacher_checkpoint}")

    if args.compile and args.kernel == "triton":
        print("[COMPILE] Skipping torch.compile: --kernel triton uses the eager recurrent step.")
    elif args.compile:
        ok, mode_used = model.enable_compiled_step(
            args.compile_mode, batch_size=args.batch_size,
            seq_len=getattr(args, "seq_len", 128), amp_dtype=amp_dtype,
        )
        if ok:
            if model._has_compiled_chunk_scan():
                print(f"[COMPILE] Chunk-frozen scan compiled per cell (mode={mode_used}).")
            else:
                print(f"[COMPILE] Recurrent step compiled (mode={mode_used}).")
        else:
            print("[COMPILE] torch.compile failed — continuing in eager mode.")
    if getattr(args, "sequence_batching", False):
        print("[MODEL] Sequence batching enabled for eligible forwards; stochastic training and compiled steps use the original schedule.")

    ema = None
    if args.ema_decay > 0:
        if resume_payload is not None and resume_payload.get("ema_state"):
            ema = EMA.from_state(resume_payload["ema_state"], args.ema_decay, device=device)
            print(f"[EMA] Восстановлен (updates={ema.updates})")
        else:
            ema = EMA(model, decay=args.ema_decay)
        print(f"[EMA] Enabled (decay={args.ema_decay})")

    if resume_payload is not None:
        # Schedule fingerprint first: a different schedule than the one the
        # saved optimizer/scheduler state encodes must never resume silently.
        # Stored at payload top level; also accept it inside config for
        # forward compatibility with other writers.
        fingerprint_source = resume_payload.get("schedule_fingerprint")
        if not isinstance(fingerprint_source, dict):
            fingerprint_source = (resume_payload.get("config") or {}).get("schedule_fingerprint")
        validate_schedule_fingerprint(args, {"schedule_fingerprint": fingerprint_source})
        # Atomic load: optimizer, scheduler and scaler either all restore or
        # the resume fails. Continuing with a fresh optimizer but restored
        # epoch/step/best_val would silently change the training trajectory.
        try:
            optimizer.load_state_dict(resume_payload["optimizer_state"])
            scheduler.load_state_dict(resume_payload["scheduler_state"])
            if scaler is not None and resume_payload.get("scaler_state"):
                scaler.load_state_dict(resume_payload["scaler_state"])
        except (RuntimeError, ValueError, KeyError, TypeError) as exc:
            raise RuntimeError(
                "Resume rejected: optimizer/scheduler/scaler state does not match "
                f"the current model/optimizer ({exc}). Refusing to continue with a "
                "fresh optimizer under restored epoch/step counters; start a new "
                "run or resume from a compatible checkpoint."
            ) from exc
        start_epoch = int(resume_payload["epoch"])
        global_step = int(resume_payload.get("global_step", 0))
        best_val = float(resume_payload.get("best_val", resume_payload["val_loss"]))
        bad_epochs = int(resume_payload.get("bad_epochs", 0))
        processed_tokens = int(resume_payload.get("processed_tokens", 0))
        # Old checkpoints have no RNG state: skip restore (backward compatible).
        restore_rng_state(resume_payload.get("rng_state"))
        print(f"[RESUME] Продолжаем с эпохи {start_epoch + 1}, best_val={best_val:.6f}")
    del resume_payload

    print(f"[SYSTEM] Trainable parameters: {trainable_count:,}")
    print(f"[SYSTEM] {cuda_memory_report()}")

    run_name = args.run_name or Path(args.checkpoint).stem
    # W&B config is uploaded remotely: strip free-text prompts and local
    # paths so only hyperparameters leave the machine.
    _wandb_config = {
        k: v for k, v in vars(args).items()
        if k not in ("prompt", "data", "checkpoint", "last_checkpoint",
                     "teacher_checkpoint", "log_dir")
    }
    train_logger = TrainLogger(
        backend=args.log_backend, run_name=run_name, logdir=args.log_dir,
        wandb_project=args.wandb_project, config=_wandb_config,
    )
    resources.callback(train_logger.close)

    tokens_per_sec = 0.0
    # processed_tokens was restored from the checkpoint above on resume.
    stop_reason = None
    managed_metrics = {}
    stop_ids = default_stop_ids(tokenizer)

    epoch = start_epoch
    while epoch < total_epochs:
        epoch += 1
        in_long_stage = epoch > args.epochs
        epoch_state_carry = long_state_carry if in_long_stage else state_carry
        epoch_span_len = args.seq_len * epoch_state_carry
        if in_long_stage and epoch == args.epochs + 1:
            # val loss with a longer carry is not comparable with the main stage,
            # so "best" is tracked from scratch inside the long stage.
            best_val = math.inf
            bad_epochs = 0
            print(
                f"[STAGE] Стадия длинного контекста: carry={epoch_state_carry} "
                f"(span {epoch_span_len}), best_val сброшен."
            )

        model.train()
        loss_sum = torch.zeros((), device=device)
        objective_sum_total = torch.zeros((), device=device)
        token_sum = torch.zeros((), device=device)
        finite_ok = torch.ones((), dtype=torch.bool, device=device)
        epoch_start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        accumulated_valid_tokens = torch.zeros((), device=device, dtype=torch.long)

        for step in range(1, args.steps_per_epoch + 1):
            x_span, y_span = get_batch(
                data, args.batch_size, epoch_span_len, 0, split,
                anchors=dialogue_anchors, anchor_ratio=args.dialogue_anchor_ratio,
                train_mask=train_mask,
            )
            accumulated_valid_tokens += count_valid_targets(
                y_span, args.seq_len, tbptt_warmup
            )
            hidden = None
            memory = chunk_memory_reset(base_model, x_span.shape[0], device)
            t_hidden = None
            t_memory = (
                chunk_memory_reset(teacher, x_span.shape[0], device)
                if teacher is not None else None
            )
            full_steps = (args.steps_per_epoch // args.grad_accumulation) * args.grad_accumulation
            group_size = (
                args.grad_accumulation if step <= full_steps
                else args.steps_per_epoch - full_steps
            )
            max_tokens_per_group = args.batch_size * epoch_span_len * group_size

            for k in range(epoch_state_carry):
                xk = x_span[:, k * args.seq_len : (k + 1) * args.seq_len]
                yk = y_span[:, k * args.seq_len : (k + 1) * args.seq_len]
                hidden = chunk_memory_read(base_model, hidden, memory)

                # Interior-loss TBPTT (--tbptt-warmup N): the first N positions
                # of every subchunk only warm the carried state up (forward
                # under no_grad, no loss, no backward graph); loss/KD/backward
                # cover positions >= N. The carried hidden entering the loss
                # segment is detached, exactly like a subchunk boundary, so
                # gradients flow only from valid positions. warmup=0 keeps the
                # original full-subchunk path bit-for-bit.
                if tbptt_warmup > 0:
                    with torch.no_grad(), autocast_context(device, amp_dtype):
                        _, hidden = model(
                            xk[:, :tbptt_warmup], hidden=hidden
                        )
                    hidden = detach_hidden(hidden)
                    xk_loss = xk[:, tbptt_warmup:]
                    yk_loss = yk[:, tbptt_warmup:]
                else:
                    xk_loss = xk
                    yk_loss = yk

                # The graph wrapper owns its AMP cache and precision context.
                # Loss/scaler stay outside capture so masking, accumulation,
                # dynamic scales and optimizer-skip handling retain their path.
                graphed = train_graphs(xk_loss, hidden) if train_graphs is not None else None
                with autocast_context(device, amp_dtype):
                    logits, hidden = model(xk_loss, hidden=hidden) if graphed is None else graphed
                    del graphed
                    raw_loss, sum_loss, valid_count = masked_cross_entropy(
                        logits.reshape(-1, vocab_size), yk_loss.reshape(-1),
                    )
                    objective_sum = sum_loss

                    if teacher is not None:
                        # The teacher now sees the same carried context as the
                        # student (hidden state and chunk memory are carried
                        # across subchunks and reset at the start of a span).
                        # KD is masked to the same interior positions as CE.
                        with torch.no_grad():
                            t_hidden = chunk_memory_read(teacher, t_hidden, t_memory)
                            if tbptt_warmup > 0:
                                _, t_hidden = teacher(
                                    xk[:, :tbptt_warmup], hidden=t_hidden
                                )
                                t_hidden = detach_hidden(t_hidden)
                            t_logits, t_hidden = teacher(xk_loss, hidden=t_hidden)
                            t_hidden = detach_hidden(t_hidden)
                            if k < epoch_state_carry - 1:
                                t_memory = chunk_memory_write(teacher, t_hidden, t_memory)
                        T = args.kd_temperature
                        kd_weights = (yk_loss.reshape(-1) != IGNORE_INDEX).float()
                        s_flat = logits.reshape(-1, vocab_size)
                        t_flat = t_logits.reshape(-1, vocab_size)
                        kd_mode = getattr(args, "kd_mode", "topk")
                        if args.kd_topk > 0:
                            kd_per_token = kd_loss_topk(
                                s_flat, t_flat, T, args.kd_topk, mode=kd_mode
                            )
                        else:
                            kd_per_token = kd_loss_full(s_flat, t_flat, T)
                        # DTK already applies the LFM2 T^2 scaling internally.
                        kd_scale = 1.0 if kd_mode == "dtk" and args.kd_topk > 0 else T * T
                        kd_loss_sum = (kd_per_token * kd_weights).sum()
                        kd_loss = kd_loss_sum / kd_weights.sum().clamp(min=1.0)
                        raw_loss = (1 - args.kd_alpha) * raw_loss + args.kd_alpha * kd_loss * kd_scale
                        objective_sum = (
                            (1 - args.kd_alpha) * sum_loss
                            + args.kd_alpha * kd_loss_sum * kd_scale
                        )

                    loss = objective_sum / max_tokens_per_group

                if scaler is not None:
                    scaler.scale(loss).backward()
                else:
                    loss.backward()

                loss_sum += sum_loss.detach().float()
                objective_sum_total += objective_sum.detach().float()
                token_sum += valid_count.float()
                finite_ok &= torch.isfinite(raw_loss.detach())
                finite_ok &= torch.isfinite(loss.detach())
                if k < epoch_state_carry - 1:
                    memory = chunk_memory_write(base_model, hidden, memory)
                    if memory is not None:
                        memory = memory.detach()
                hidden = detach_hidden(hidden)
                # Release vocabulary-sized tensors before the next forward or
                # evaluation; backward has already consumed this graph.
                del logits, raw_loss, sum_loss, valid_count, objective_sum, loss
                if teacher is not None:
                    del t_logits, s_flat, t_flat, kd_per_token, kd_loss_sum, kd_loss, kd_weights

            should_update = (
                step % args.grad_accumulation == 0
                or step == args.steps_per_epoch
            )
            grad_norm_value = None
            if should_update:
                valid_tokens_in_group = int(accumulated_valid_tokens.item())
                if valid_tokens_in_group > 0:
                    if scaler is not None:
                        scaler.unscale_(optimizer)
                    normalize_gradients_by_valid_tokens(
                        model, max_tokens_per_group, valid_tokens_in_group,
                    )
                    # Without GradScaler an invalid gradient must fail BEFORE
                    # optimizer.step(), including when clipping is disabled.
                    grad_norm_value = torch.nn.utils.clip_grad_norm_(
                        model.parameters(), args.grad_clip if args.grad_clip > 0 else math.inf,
                        error_if_nonfinite=scaler is None,
                    ).item()
                    if scaler is not None:
                        update_succeeded = grad_scaler_step_succeeded(optimizer, scaler)
                    else:
                        optimizer.step()
                        update_succeeded = True
                else:
                    update_succeeded = False
                optimizer.zero_grad(set_to_none=True)
                accumulated_valid_tokens.zero_()
                if update_succeeded:
                    scheduler.step()
                    global_step += 1
                    if ema is not None:
                        ema.update(model)
                    # Log grad norm at every update step, not only when the
                    # periodic step log below happens to coincide with one.
                    if grad_norm_value is not None:
                        train_logger.log(
                            {"train/grad_norm": grad_norm_value}, step=global_step,
                        )

            if step % max(1, args.steps_per_epoch // 5) == 0:
                current_lr = optimizer.param_groups[0]["lr"]
                ok_t = finite_ok.item()
                if scaler is None and not ok_t:
                    raise FloatingPointError(f"Loss NaN/Inf около шага {step}.")
                step_loss = (loss_sum / torch.clamp(token_sum, min=1.0)).item()
                print(
                    f"  step {step:4d}/{args.steps_per_epoch} | "
                    f"loss={step_loss:.4f} | "
                    f"lr={current_lr:.6g}"
                )
                step_metrics = {"train/loss_running": step_loss}
                step_metrics.update(_lr_metrics(optimizer, scheduler))
                if grad_norm_value is not None:
                    step_metrics["train/grad_norm"] = grad_norm_value
                train_logger.log(step_metrics, step=global_step)

        train_loss = (loss_sum / torch.clamp(token_sum, min=1.0)).item()
        if scaler is None and not bool(finite_ok.item()):
            raise FloatingPointError("Loss NaN/Inf during the epoch.")

        elapsed = time.perf_counter() - epoch_start
        tokens_seen = args.batch_size * epoch_span_len * args.steps_per_epoch
        processed_tokens += tokens_seen
        tokens_per_sec = tokens_seen / max(elapsed, 1e-9)

        # Rotate the validation seed by epoch; raw and EMA evaluations in
        # this epoch share it, so they stay paired on identical windows.
        val_seed = 1234 + epoch
        val_loss = evaluate(
            model, data, args.batch_size, args.seq_len, epoch_state_carry,
            device, split, val_end, args.eval_batches, amp_dtype,
            train_mask=train_mask, anchors=val_dialogue_anchors,
            anchor_ratio=args.dialogue_anchor_ratio, seed=val_seed,
        )

        val_loss_ema = None
        using_ema_weights = False
        ema_backup = None
        if ema is not None:
            ema_backup = clone_float_state(model)
            ema.copy_to(model)
            val_loss_ema = evaluate(
                model, data, args.batch_size, args.seq_len, epoch_state_carry,
                device, split, val_end, args.eval_batches, amp_dtype,
                train_mask=train_mask, anchors=val_dialogue_anchors,
                anchor_ratio=args.dialogue_anchor_ratio, seed=val_seed,
            )
            if val_loss_ema < val_loss:
                using_ema_weights = True
            else:
                restore_float_state(model, ema_backup)

        # val/loss semantics: the candidate used for checkpoint selection
        # (min of raw/EMA when EMA is on). val/loss_raw and val/loss_ema
        # record the individual values; both checkpoint files store the
        # same candidate in val_loss plus the breakdown.
        candidate = val_loss if val_loss_ema is None else min(val_loss, val_loss_ema)
        train_ppl = math.exp(min(train_loss, 20.0))
        val_ppl = math.exp(min(candidate, 20.0))
        current_lr = optimizer.param_groups[0]["lr"]
        ema_note = f" | EMA val={val_loss_ema:.4f}" if val_loss_ema is not None else ""
        print(
            f"[EPOCH {epoch:03d}/{total_epochs}]{' [long]' if in_long_stage else ''} "
            f"train loss={train_loss:.4f} ppl={train_ppl:.2f} | "
            f"val loss={candidate:.4f} ppl={val_ppl:.2f}{ema_note} | "
            f"lr={current_lr:.6g} | {elapsed:.1f}s | {tokens_per_sec:,.0f} tok/s"
        )
        epoch_metrics = {
            "train/loss": train_loss,
            "train/perplexity": train_ppl,
            "val/loss": candidate,
            "val/perplexity": val_ppl,
            "perf/tokens_per_sec": tokens_per_sec,
        }
        epoch_metrics.update(_lr_metrics(optimizer, scheduler))
        if val_loss_ema is not None:
            epoch_metrics["val/loss_raw"] = val_loss
            epoch_metrics["val/loss_ema"] = val_loss_ema
        if args.kd_alpha > 0:
            # Blended KD objective, kept separate from the CE train/loss.
            epoch_metrics["train/objective"] = (
                objective_sum_total / torch.clamp(token_sum, min=1.0)
            ).item()
        train_logger.log(epoch_metrics, step=global_step)

        improved = candidate < best_val
        if improved:
            best_val = candidate
            bad_epochs = 0
            # An EMA-best artifact holds EMA weights in model_state, which do
            # not match the live optimizer moments: strip optimizer/scheduler/
            # scaler state (inference-only, marked via inference_only) instead
            # of persisting a resumable-looking but inconsistent checkpoint.
            # The last checkpoint remains the resumable artifact.
            _save_training_checkpoint(
                checkpoint_path, model, optimizer, scheduler, scaler,
                epoch, global_step, train_loss, candidate, best_val,
                tokenizer, args,
                ema_state=ema.state_dict() if ema is not None else None,
                corpus_sha256=corpus_sha,
                bad_epochs=bad_epochs, processed_tokens=processed_tokens,
                val_loss_raw=val_loss, val_loss_ema=val_loss_ema,
                inference_only=using_ema_weights,
            )
            print(f"[SAVE] New best -> {checkpoint_path}" + (" (EMA)" if using_ema_weights else ""))
        else:
            bad_epochs += 1

        stop_reason = control.stop_reason() if control is not None else None
        if not stop_reason and (epoch % 5 == 0 or epoch == total_epochs or improved):
            preview = model.generate(
                prompt=args.prompt, tokenizer=tokenizer,
                max_new_tokens=min(300, args.generate),
                memory_chunk_size=args.seq_len,
                temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
                repetition_penalty=args.repetition_penalty,
                repetition_window=args.repetition_window,
                device=device, stop_token_ids=stop_ids,
            )
            print("\n----- PREVIEW -----")
            print(preview)
            print("-------------------\n")

        if ema is not None and using_ema_weights:
            restore_float_state(model, ema_backup)
        ema_backup = None

        stop_reason = control.stop_reason() if control is not None else None
        if epoch % max(1, args.save_every) == 0 or epoch == total_epochs or stop_reason:
            # Same val_loss meaning as the best file: the selection candidate,
            # with val_loss_raw/val_loss_ema carrying the breakdown.
            _save_training_checkpoint(
                last_checkpoint_path, model, optimizer, scheduler, scaler,
                epoch, global_step, train_loss, candidate, best_val,
                tokenizer, args,
                ema_state=ema.state_dict() if ema is not None else None,
                corpus_sha256=corpus_sha,
                bad_epochs=bad_epochs, processed_tokens=processed_tokens,
                val_loss_raw=val_loss, val_loss_ema=val_loss_ema,
                inference_only=False,
            )
            print(f"[SAVE] Last -> {last_checkpoint_path}")

        if control is not None:
            managed_metrics = dict(epoch=epoch, global_step=global_step,
                processed_tokens=processed_tokens, train_loss=train_loss,
                validation_loss=candidate, best_validation_loss=best_val,
                corpus_sha256=corpus_sha, data_split_policy=args.data_split_policy,
                val_split=val_split, test_split=test_split,
                best_checkpoint=checkpoint_path.resolve().relative_to(control.directory).as_posix()
                    if checkpoint_path.exists() else None,
                last_checkpoint=last_checkpoint_path.resolve().relative_to(control.directory).as_posix()
                    if last_checkpoint_path.exists() else None,
                tokens_per_second=tokens_per_sec, parameters=parameter_count,
                pytorch=str(torch.__version__), cuda=torch.version.cuda, device=str(device),
                peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None)
            control.update(status="running", **managed_metrics)
            if stop_reason:
                print(f"[JOB] Checkpoint saved; stopping at epoch boundary: {stop_reason}")
                break

        if args.patience > 0 and bad_epochs >= args.patience:
            if not in_long_stage and long_epochs > 0:
                # Do not skip the long-context stage: fast-forward the LR
                # schedule to its start and continue from there. global_step
                # advances with the scheduler so step accounting (logging,
                # checkpoints, resume) stays consistent with the schedule.
                skipped = (args.epochs - epoch) * updates_per_epoch
                for _ in range(skipped):
                    scheduler.step()
                global_step += skipped
                print(
                    f"[EARLY STOP] {args.patience} эпох без улучшения в основной стадии "
                    f"— переход к стадии длинного контекста."
                )
                epoch = args.epochs
                bad_epochs = 0
                continue
            print(f"[EARLY STOP] {args.patience} эпох без улучшения.")
            break

    train_graph_stats = train_graphs.stats() if train_graphs is not None else None
    if train_graph_stats is not None:
        print(f"[TRAIN GRAPHS] {json.dumps(train_graph_stats, sort_keys=True)}")
        if control is not None:
            managed_metrics["training_cuda_graphs"] = train_graph_stats
    resources.close()

    if control is not None:
        # Sampling/evaluation belong to explicit, separately budgeted job stages.
        # Test evaluation is post-training only and never affects selection;
        # in managed mode it is recorded here without generation.
        test_loss = None
        if getattr(args, "eval_test_split", False) and test_len:
            test_loss = _evaluate_test_split(
                args, model, tokenizer, device, amp_dtype,
                test_data=data, test_start=val_end, test_end=len(data),
            )
            if test_loss is not None:
                print(f"[TEST] loss={test_loss:.4f}")
                managed_metrics["test_loss"] = test_loss
        control.update(status="stopped" if stop_reason else "completed",
                       stop_reason=stop_reason, **managed_metrics)
        return

    # The final preview needs one inference model, not both training models,
    # optimizer moments, EMA and a second full checkpoint on the GPU.
    test_data = data[val_end:] if test_len else None
    del optimizer, scheduler, scaler, ema, teacher, model, base_model
    del data, train_mask, dialogue_anchors, val_dialogue_anchors
    gc.collect()  # Compiled callables can contain cycles; collect at this phase boundary.

    final_path = checkpoint_path if checkpoint_path.exists() else last_checkpoint_path
    best_payload = load_inference_checkpoint(final_path)
    best_tokenizer = tokenizer_from_checkpoint(best_payload)
    best_model = create_model_from_config(
        vocab_size=best_tokenizer.vocab_size,
        config=best_payload["config"], device=device,
    )
    load_model_state_compat(best_model, best_payload.pop("model_state"))
    best_model.set_sequence_batching(getattr(args, "sequence_batching", False))
    if args.kernel != "torch":
        best_model.set_kernel(args.kernel)
    print("\n========== BEST CHECKPOINT ==========")
    print_checkpoint_info(best_payload)
    generated = best_model.generate(
        prompt=args.prompt, tokenizer=best_tokenizer, max_new_tokens=args.generate,
        memory_chunk_size=_memory_chunk_size(best_payload),
        temperature=args.temperature, top_k=args.top_k, top_p=args.top_p,
        repetition_penalty=args.repetition_penalty,
        repetition_window=args.repetition_window,
        device=device, stop_token_ids=default_stop_ids(best_tokenizer),
    )
    print("\n========== FINAL GENERATED TEXT ==========\n")
    print(generated)
    print("\n==========================================")
    print(f"[SYSTEM] {cuda_memory_report()}")

    # Held-out test evaluation: only after training completes, only when
    # explicitly requested, and never used for checkpoint selection.
    test_loss = None
    if getattr(args, "eval_test_split", False) and test_data is not None:
        test_loss = _evaluate_test_split(
            args, best_model, best_tokenizer, device, amp_dtype,
            test_data=test_data, test_start=0, test_end=int(test_data.shape[0]),
        )
        if test_loss is not None:
            print(f"[TEST] loss={test_loss:.4f}")

    info = {
        "device": str(device),
        "pytorch": torch.__version__,
        "cuda": torch.version.cuda,
        "parameters": parameter_count,
        "tokenizer": best_tokenizer.kind,
        "vocab_size": best_tokenizer.vocab_size,
        "corpus_chars": corpus_chars,
        "corpus_tokens": corpus_tokens,
        "corpus_sha256": corpus_sha,
        "data_split_policy": args.data_split_policy,
        "val_split": val_split,
        "test_split": test_split,
        "train_tokens": split,
        "validation_tokens": val_end - split,
        "test_tokens": test_len,
        "state_carry": state_carry,
        "long_epochs": long_epochs,
        "long_state_carry": long_state_carry,
        "kd_topk": args.kd_topk if args.teacher_checkpoint else None,
        "ffn_mult": args.ffn_mult,
        "norm_type": args.norm_type,
        "memory_dim": args.memory_dim,
        "innovation_memory_dim": args.innovation_memory_dim,
        "recurrent_passes": args.recurrent_passes,
        "chunk_scan": getattr(args, "chunk_scan", 1),
        "best_epoch": best_payload["epoch"],
        "train_loss": best_payload["train_loss"],
        "val_loss": best_payload["val_loss"],
        "val_loss_raw": best_payload.get("val_loss_raw"),
        "val_loss_ema": best_payload.get("val_loss_ema"),
        "test_loss": test_loss,
        "config": best_payload["config"],
        "amp": str(amp_dtype),
        "ema_decay": args.ema_decay,
        "multi_tau": args.multi_tau,
        "local_conv": args.local_conv,
        "grad_checkpoint": args.grad_checkpoint,
        "training_cuda_graphs": train_graph_stats,
        "tokens_per_sec_last_epoch": round(tokens_per_sec, 1),
    }
    Path("training_info.json").write_text(
        json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    Path("generated.txt").write_text(generated, encoding="utf-8")
    print("[SAVE] training_info.json")
    print("[SAVE] generated.txt")
