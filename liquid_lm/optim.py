"""Optimizers (Muon, AdamW) and lr schedulers."""

from __future__ import annotations

import math

import torch

from .model import get_base_model


def _zeropower_via_newton_schulz5(G, steps):
    assert G.ndim == 2
    a, b, c = 3.4445, -4.7750, 2.0315
    X = G.bfloat16()
    X = X / (X.norm() + 1e-7)
    transposed = X.size(0) > X.size(1)
    if transposed:
        X = X.T
    for _ in range(steps):
        A = X @ X.T
        B = b * A + c * A @ A
        X = a * X + B @ X
    if transposed:
        X = X.T
    return X.to(G.dtype)


MUON_SCALE_LEGACY = "legacy"
MUON_SCALE_RMS = "rms"
MUON_SCALES = (MUON_SCALE_LEGACY, MUON_SCALE_RMS)
# Moonlight (Liu et al., arXiv:2502.16982): scale the orthogonalized update
# so its RMS matches AdamW's typical update RMS (~0.2). For an m x n matrix
# the NS-orthogonalized update has Frobenius norm ~sqrt(min(m, n)), hence
# RMS ~ sqrt(min(m, n) / (m * n)) = 1 / sqrt(max(m, n)); multiplying by
# 0.2 * sqrt(max(m, n)) therefore gives RMS ~= 0.2 for every shape.
MUON_RMS_TARGET = 0.2

MUON_SCOPE_ALL = "all"
MUON_SCOPE_OUT_PROJ = "out_proj"
# ``all`` keeps the historical behaviour (every 2-D hidden matrix). ``out_proj``
# follows "Muon Meets Mamba", which finds that restricting Muon to output
# projections beats applying it to in/state matrices; the rest stay in AdamW.
MUON_SCOPES = (MUON_SCOPE_ALL, MUON_SCOPE_OUT_PROJ)


def is_muon_out_proj(name: str) -> bool:
    """True for parameter names that are output projections.

    Covers the cell/attention ``out_proj`` matrices and the FFN output
    projection (``w_out``). Input and state matrices (``in_proj``, ``x_proj``,
    ``h_proj``, ``tau_net``, ``w_in``) and any low-rank factors are excluded.
    """
    qualifier = name.rsplit(".", 1)[0]
    return qualifier.endswith(("out_proj", "w_out"))


def muon_update_scale(rows: int, cols: int, mode: str = MUON_SCALE_LEGACY) -> float:
    """Per-matrix Muon update scale for an ``rows`` x ``cols`` parameter.

    ``legacy`` is the original Keller Jordan heuristic
    ``max(1, rows / cols) ** 0.5`` (unchanged default, checkpoint-compatible).
    ``rms`` is the Moonlight RMS-matched rule
    ``0.2 * sqrt(max(rows, cols))``.
    """
    if mode == MUON_SCALE_LEGACY:
        return max(1.0, rows / cols) ** 0.5
    if mode == MUON_SCALE_RMS:
        return MUON_RMS_TARGET * math.sqrt(max(rows, cols))
    raise ValueError(f"Unknown Muon scale mode: {mode!r} (expected one of {MUON_SCALES})")


class Muon(torch.optim.Optimizer):
    def __init__(self, params, lr=0.02, momentum=0.95, weight_decay=0.0,
                 nesterov=True, ns_steps=5, muon_scale=MUON_SCALE_LEGACY):
        if muon_scale not in MUON_SCALES:
            raise ValueError(
                f"Unknown Muon scale mode: {muon_scale!r} (expected one of {MUON_SCALES})"
            )
        defaults = dict(lr=lr, momentum=momentum, weight_decay=weight_decay,
                        nesterov=nesterov, ns_steps=ns_steps, muon_scale=muon_scale)
        super().__init__(params, defaults)

    def load_state_dict(self, state_dict):
        # Param groups saved before muon_scale existed have no such key;
        # PyTorch replaces group keys wholesale, so backfill the legacy
        # default (the rule those checkpoints were trained with) instead
        # of leaving the key missing.
        for group in state_dict.get("param_groups", []):
            group.setdefault("muon_scale", MUON_SCALE_LEGACY)
        super().load_state_dict(state_dict)

    @torch.no_grad()
    def step(self, closure=None):
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        for group in self.param_groups:
            lr, momentum = group["lr"], group["momentum"]
            weight_decay, nesterov = group["weight_decay"], group["nesterov"]
            ns_steps = group["ns_steps"]
            # Old checkpoints predate muon_scale in param_groups; they were
            # trained with the legacy rule, so default to it on load.
            muon_scale = group.get("muon_scale", MUON_SCALE_LEGACY)
            for p in group["params"]:
                if p.grad is None:
                    continue
                g = p.grad
                if g.ndim != 2:
                    raise RuntimeError("Muon supports only 2D parameters.")
                if weight_decay != 0:
                    p.mul_(1 - lr * weight_decay)
                state = self.state[p]
                if "momentum_buffer" not in state:
                    state["momentum_buffer"] = torch.zeros_like(g)
                buf = state["momentum_buffer"]
                buf.mul_(momentum).add_(g)
                update_src = g.add(buf, alpha=momentum) if nesterov else buf
                u = _zeropower_via_newton_schulz5(update_src, steps=ns_steps)
                scale = muon_update_scale(g.size(-2), g.size(-1), muon_scale)
                p.add_(u, alpha=-lr * scale)
        return loss


class MuonAdamWHybrid:
    """
    Behaves like torch.optim.Optimizer (param_groups/step/zero_grad/
    state_dict/load_state_dict) via duck typing, but does NOT inherit from
    torch.optim.Optimizer directly: it has no parameter list of its own
    (it is assembled from two REAL nested optimizers), and there is nothing
    to call Optimizer.__init__() with — without it LRScheduler would fail on
    the nonexistent _step_count. GradScaler and clip_grad_norm_ work with
    this object purely via duck typing.

    LambdaLR in newer PyTorch versions checks isinstance(optimizer, Optimizer),
    so the scheduler for this object is created separately for Muon and AdamW
    (see MultiScheduler/make_scheduler).
    """

    def __init__(self, muon: Muon, adamw: torch.optim.AdamW):
        self.muon = muon
        self.adamw = adamw

    @property
    def param_groups(self):
        return self.muon.param_groups + self.adamw.param_groups

    def zero_grad(self, set_to_none: bool = True) -> None:
        self.muon.zero_grad(set_to_none=set_to_none)
        self.adamw.zero_grad(set_to_none=set_to_none)

    def step(self, closure=None):
        # Evaluate the closure once, before either optimizer consumes the
        # gradients it produces; passing it to both would run it twice.
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()
        self.muon.step()
        self.adamw.step()
        return loss

    def state_dict(self) -> dict:
        return {"muon": self.muon.state_dict(), "adamw": self.adamw.state_dict()}

    def load_state_dict(self, state: dict) -> None:
        self.muon.load_state_dict(state["muon"])
        self.adamw.load_state_dict(state["adamw"])


class MultiScheduler:
    """Several LambdaLR schedulers behind a single interface (step/state_dict/...)."""

    def __init__(self, schedulers):
        self.schedulers = list(schedulers)

    def step(self):
        for sch in self.schedulers:
            sch.step()

    def get_last_lr(self):
        return [lr for sch in self.schedulers for lr in sch.get_last_lr()]

    def state_dict(self):
        return {"schedulers": [sch.state_dict() for sch in self.schedulers]}

    def load_state_dict(self, state):
        states = state.get("schedulers") if isinstance(state, dict) else None
        if not states or len(states) != len(self.schedulers):
            raise ValueError("scheduler state format was not accepted")
        for sch, st in zip(self.schedulers, states):
            sch.load_state_dict(st)


LR_SCHEDULE_COSINE = "cosine"
LR_SCHEDULE_WSD = "wsd"
LR_SCHEDULES = (LR_SCHEDULE_COSINE, LR_SCHEDULE_WSD)


def make_scheduler(
    optimizer, total_steps, warmup_steps, min_lr_ratio,
    stage_split_step=None, stage_lr_ratio=0.3,
    schedule=LR_SCHEDULE_COSINE, wsd_cooldown_ratio=0.2,
):
    """Warmup + cosine decay, or the opt-in WSD shape.

    ``schedule="cosine"`` (default) is unchanged: a single cosine from the peak
    down to ``min_lr_ratio``. With stage_split_step (the update index where the
    long-context stage starts) the schedule has two phases:
      1. warmup, then cosine from 1.0 down to stage_lr_ratio, reached exactly
         at stage_split_step;
      2. an accelerated linear decay from stage_lr_ratio to min_lr_ratio over
         the remaining updates (the long-context stage).
    Without it (None) the schedule is the plain single cosine.

    ``schedule="wsd"`` (warmup-stable-decay, Hägele et al. arXiv:2405.18392) is
    experimental and opt-in: linear warmup, constant peak, then a cooldown over
    the last ``wsd_cooldown_ratio`` of the run with a ``1 - sqrt`` shape. It
    exists so a run can be branched from one stable checkpoint; it is *not*
    validated on this model and must not silently replace the cosine default.
    ``stage_split_step`` is rejected with it, because a two-stage long-context
    split and a decay window would both try to own the same tail of the run.
    """
    if schedule not in LR_SCHEDULES:
        raise ValueError(f"Unknown lr schedule: {schedule!r} (expected one of {LR_SCHEDULES})")
    total_steps = max(total_steps, 1)
    warmup_steps = max(0, min(warmup_steps, total_steps - 1))
    two_phase = stage_split_step is not None and 0 < stage_split_step < total_steps
    if schedule == LR_SCHEDULE_WSD and two_phase:
        raise ValueError(
            "--lr-schedule wsd cannot be combined with a long-context stage split: "
            "the cooldown window and the stage tail would both control the LR"
        )
    if two_phase:
        split = int(stage_split_step)
        warmup_steps = max(0, min(warmup_steps, split - 1))
        stage_ratio = min(1.0, max(float(stage_lr_ratio), float(min_lr_ratio)))
    if not 0.0 < float(wsd_cooldown_ratio) <= 1.0:
        raise ValueError("wsd_cooldown_ratio must be in (0, 1]")
    cooldown_steps = max(1, min(total_steps - warmup_steps, int(round(wsd_cooldown_ratio * total_steps))))
    cooldown_start = total_steps - cooldown_steps

    def lr_lambda(step):
        if step < warmup_steps:
            return max(step + 1, 1) / max(warmup_steps, 1)
        if schedule == LR_SCHEDULE_WSD:
            if step < cooldown_start:
                return 1.0
            progress = (step - cooldown_start) / max(cooldown_steps, 1)
            progress = min(max(progress, 0.0), 1.0)
            return min_lr_ratio + (1.0 - min_lr_ratio) * (1.0 - math.sqrt(progress))
        if two_phase:
            if step < split:
                progress = (step - warmup_steps) / max(split - warmup_steps, 1)
                progress = min(max(progress, 0.0), 1.0)
                cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
                return stage_ratio + (1.0 - stage_ratio) * cosine
            progress = (step - split) / max(total_steps - split, 1)
            progress = min(max(progress, 0.0), 1.0)
            return stage_ratio + (min_lr_ratio - stage_ratio) * progress
        progress = (step - warmup_steps) / max(total_steps - warmup_steps, 1)
        progress = min(max(progress, 0.0), 1.0)
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    if isinstance(optimizer, MuonAdamWHybrid):
        return MultiScheduler([
            torch.optim.lr_scheduler.LambdaLR(optimizer.muon, lr_lambda),
            torch.optim.lr_scheduler.LambdaLR(optimizer.adamw, lr_lambda),
        ])
    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def _is_no_decay(name: str) -> bool:
    """Biases, normalization gains and the learned initial hidden state h0
    must not be weight-decayed."""
    leaf = name.rsplit(".", 1)[-1]
    if leaf == "bias":
        return True
    if "norm" in name and leaf in ("weight", "gain"):
        return True
    parts = name.split(".")
    return "h0" in parts


def _adamw_param_groups(named_params, weight_decay):
    decay, no_decay = [], []
    for name, p in named_params:
        if not p.requires_grad:
            continue
        (no_decay if _is_no_decay(name) else decay).append(p)
    groups = []
    if decay:
        groups.append({"params": decay, "weight_decay": weight_decay})
    if no_decay:
        groups.append({"params": no_decay, "weight_decay": 0.0})
    return groups


class _LazyFusedAdamW(torch.optim.AdamW):
    """AdamW that retries without fused kernels if the first fused step fails.

    Construction-time fallback is not enough: some fused kernels only fail
    at step time (unsupported dtype/device combination), after gradients
    exist. On the first such failure the optimizer rebuilds itself unfused
    and retries the same step, so no update is silently lost.
    """

    def __init__(self, param_groups, **kwargs):
        kwargs.pop("fused", None)
        super().__init__(param_groups, fused=True, **kwargs)
        self._fused_failed = False

    def step(self, closure=None):
        if self._fused_failed:
            return super().step(closure)
        try:
            return super().step(closure)
        except (RuntimeError, TypeError):
            self._fused_failed = True
            for group in self.param_groups:
                group["fused"] = False
            return super().step(closure)


def make_optimizer(model, args, device):
    if args.optimizer == "muon":
        base = get_base_model(model)
        out_linear = base.readout[-1] if base.mlp_head else base.readout
        excluded_ids = {id(base.embedding.weight), id(out_linear.weight)}
        if out_linear.bias is not None:
            excluded_ids.add(id(out_linear.bias))
        # getattr: programmatic/test arg namespaces predating --muon-scope and
        # --muon-scale keep the historical behaviour instead of failing.
        muon_scope = getattr(args, "muon_scope", MUON_SCOPE_ALL)
        if muon_scope not in MUON_SCOPES:
            raise ValueError(
                f"Unknown Muon scope: {muon_scope!r} (expected one of {MUON_SCOPES})"
            )
        muon_params, adamw_params = [], []
        for name, p in base.named_parameters():
            if not p.requires_grad:
                continue
            eligible = p.ndim == 2 and id(p) not in excluded_ids
            if eligible and muon_scope == MUON_SCOPE_OUT_PROJ:
                eligible = is_muon_out_proj(name)
            if eligible:
                muon_params.append(p)
            else:
                adamw_params.append((name, p))
        muon_scale = getattr(args, "muon_scale", MUON_SCALE_LEGACY)
        print(
            f"[OPT] Muon: {sum(p.numel() for p in muon_params):,} parameters "
            f"(scope={muon_scope}, scale={muon_scale}) "
            f"| AdamW: {sum(p.numel() for _, p in adamw_params):,}"
        )
        muon = Muon(muon_params, lr=args.muon_lr, momentum=args.muon_momentum,
                    weight_decay=args.weight_decay, ns_steps=args.muon_ns_steps,
                    muon_scale=muon_scale)
        adamw = torch.optim.AdamW(
            _adamw_param_groups(adamw_params, args.weight_decay), lr=args.lr,
            weight_decay=args.weight_decay, betas=(0.9, 0.95),
        )
        return MuonAdamWHybrid(muon, adamw)
    groups = _adamw_param_groups(get_base_model(model).named_parameters(), args.weight_decay)
    kwargs = dict(lr=args.lr, weight_decay=args.weight_decay, betas=(0.9, 0.95))
    if device.type == "cuda":
        try:
            return _LazyFusedAdamW(groups, **kwargs)
        except (TypeError, RuntimeError):
            pass
    return torch.optim.AdamW(groups, **kwargs)
