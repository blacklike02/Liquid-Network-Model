"""Liquid model layers: dropout, Triton kernel, liquid cell and chunk memory."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import triton
    import triton.language as tl
    from triton.language.extra.cuda import libdevice
    _TRITON_AVAILABLE = True
except ImportError:
    _TRITON_AVAILABLE = False


# ---------------------------------------------------------------------------
# Locked dropout
# ---------------------------------------------------------------------------


class LockedDropout(nn.Module):
    def __init__(self, p: float = 0.0) -> None:
        super().__init__()
        self.p = p

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training or self.p == 0.0:
            return x
        if x.dim() == 0:
            raise ValueError(
                "LockedDropout requires at least 1D input "
                "(2D (batch, features) or 3D (batch, time, features))"
            )
        if x.dim() == 1:
            mask_shape = (x.size(0),)
        else:
            # Lock the mask over every middle (time) dimension: (B, 1, ..., 1, C).
            # For 2D input this is (B, C), i.e. ordinary per-element dropout.
            mask_shape = (x.size(0),) + (1,) * (x.dim() - 2) + (x.size(-1),)
        mask = x.new_empty(mask_shape).bernoulli_(1.0 - self.p)
        return x * mask / (1.0 - self.p)


# ---------------------------------------------------------------------------
# Normalization and channel-mixing block
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """RMSNorm without mean subtraction or bias.

    FP16/BF16 use FP32 statistics; explicit FP64 inputs retain FP64 precision.
    """

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Native operation with FP32 statistics for AMP; skip no-op casts.
        compute_dtype = torch.float64 if x.dtype == torch.float64 else torch.float32
        xf = x if x.dtype == compute_dtype else x.to(compute_dtype)
        weight = self.weight if self.weight.dtype == compute_dtype else self.weight.to(compute_dtype)
        out = F.rms_norm(xf, (self.weight.numel(),), weight, self.eps)
        return out if out.dtype == x.dtype else out.to(x.dtype)


def make_norm(kind: str, dim: int) -> nn.Module:
    # Keep the keyword for Python callers/checkpoint metadata, not as a choice.
    if kind != "rms":
        raise ValueError("Only RMSNorm is supported (norm_type='rms'). "
                         "LayerNorm has been retired; use an earlier revision for its checkpoints.")
    return RMSNorm(dim)


class ResidualFFN(nn.Module):
    """Pre-norm SwiGLU channel-mixing block with its own residual connection:

        x + Dropout(W_out(silu(W_gate(norm(x))) * W_up(norm(x))))

    It is applied per token between liquid layers (inside the recurrent step),
    so it adds only token-wise computation and no state. The cell itself mixes
    channels only through its recurrent/gate matrices; this block is the
    standard "MLP" half of a Transformer-style layer (the LFM2 backbone also
    uses SwiGLU MLPs).

    The output projection is scaled down by 1/sqrt(2 * num_layers) at init so
    that stacking blocks does not inflate the residual stream at the start.
    """

    def __init__(
        self,
        dim: int,
        mult: float,
        norm_type: str = "rms",
        dropout: float = 0.0,
        num_layers: int = 1,
    ) -> None:
        super().__init__()
        if mult <= 0:
            raise ValueError("ffn_mult must be > 0")
        inner = max(8, int(round(dim * mult / 8.0)) * 8)
        self.inner = inner
        self.norm = make_norm(norm_type, dim)
        self.w_in = nn.Linear(dim, 2 * inner, bias=False)
        self.w_out = nn.Linear(inner, dim, bias=False)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.w_in.weight)
        nn.init.xavier_uniform_(self.w_out.weight)
        with torch.no_grad():
            self.w_out.weight.mul_(1.0 / (2.0 * max(1, num_layers)) ** 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_in(self.norm(x)).chunk(2, dim=-1)
        return x + self.dropout(self.w_out(F.silu(gate) * up))


# ---------------------------------------------------------------------------
# Triton kernel (experimental: inference + first-order training backward)
# ---------------------------------------------------------------------------


# The recurrent batch is small: 1024 elements per CTA leaves most SMs idle at
# B16/H384. Use more independent activation CTAs without changing reductions.
_LTC_ELEMENTWISE_BLOCK = 256


if _TRITON_AVAILABLE:

    @triton.jit
    def _ltc_activations_kernel(
        fused_ptr, xp_ptr, tx_ptr, candidate_ptr, tau_hidden_ptr,
        n_elements, H: tl.constexpr,
        F0: tl.constexpr, F1: tl.constexpr,
        X0: tl.constexpr, X1: tl.constexpr,
        T0: tl.constexpr, T1: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        row, col = offs // H, offs % H
        f0 = tl.load(fused_ptr + row * F0 + col * F1, mask, other=0).to(tl.float32)
        f1 = tl.load(fused_ptr + row * F0 + (col + H) * F1, mask, other=0).to(tl.float32)
        xp = tl.load(xp_ptr + row * X0 + col * X1, mask, other=0).to(tl.float32)
        tx = tl.load(tx_ptr + row * T0 + col * T1, mask, other=0).to(tl.float32)
        # PyTorch rounds each addition before tanh under FP16/BF16 autocast.
        candidate_sum = (xp + f0).to(candidate_ptr.dtype.element_ty).to(tl.float32)
        tau_sum = (f1 + tx).to(tau_hidden_ptr.dtype.element_ty).to(tl.float32)
        tl.store(candidate_ptr + offs, libdevice.tanh(candidate_sum), mask)
        tl.store(tau_hidden_ptr + offs, libdevice.tanh(tau_sum), mask)

    @triton.jit
    def _ltc_activations_backward_kernel(
        candidate_ptr, tau_hidden_ptr, grad_candidate_ptr, grad_tau_hidden_ptr,
        grad_fused_ptr, grad_xp_ptr, grad_tx_ptr,
        n_elements, H: tl.constexpr,
        C0: tl.constexpr, C1: tl.constexpr,
        T0: tl.constexpr, T1: tl.constexpr,
        HAS_CANDIDATE_GRAD: tl.constexpr, HAS_TAU_GRAD: tl.constexpr,
        SHARED_GRADS: tl.constexpr, BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        row, col = offs // H, offs % H
        candidate = tl.load(candidate_ptr + offs, mask, other=0).to(tl.float32)
        tau_hidden = tl.load(tau_hidden_ptr + offs, mask, other=0).to(tl.float32)
        dc = tl.full((BLOCK,), 0, tl.float32)
        dt = tl.full((BLOCK,), 0, tl.float32)
        if HAS_CANDIDATE_GRAD:
            dc = tl.load(grad_candidate_ptr + row * C0 + col * C1, mask, other=0).to(tl.float32)
        if HAS_TAU_GRAD:
            dt = tl.load(grad_tau_hidden_ptr + row * T0 + col * T1, mask, other=0).to(tl.float32)
        # CUDA's native tanh backward uses scalar_t arithmetic: FP16/BF16
        # round the square and subtraction as well as the final product.
        # Keeping only FP32 intermediates here changes AMP training gradients.
        c_square = (candidate * candidate).to(candidate_ptr.dtype.element_ty).to(tl.float32)
        t_square = (tau_hidden * tau_hidden).to(tau_hidden_ptr.dtype.element_ty).to(tl.float32)
        c_slope = (1.0 - c_square).to(candidate_ptr.dtype.element_ty).to(tl.float32)
        t_slope = (1.0 - t_square).to(tau_hidden_ptr.dtype.element_ty).to(tl.float32)
        if candidate_ptr.dtype.element_ty == tl.float32:
            c_slope = libdevice.fma(-candidate, candidate, 1.0)
        if tau_hidden_ptr.dtype.element_ty == tl.float32:
            t_slope = libdevice.fma(-tau_hidden, tau_hidden, 1.0)
        dc = dc * c_slope
        dt = dt * t_slope
        tl.store(grad_fused_ptr + row * (2 * H) + col, dc, mask)
        tl.store(grad_fused_ptr + row * (2 * H) + H + col, dt, mask)
        if not SHARED_GRADS:
            tl.store(grad_xp_ptr + offs, dc, mask)
            tl.store(grad_tx_ptr + offs, dt, mask)

    @triton.jit
    def _ltc_tail_kernel(
        h_ptr, cand_ptr, tau_raw_ptr, w_ptr, out_ptr,
        sub_dt, min_tau, n_elements, H,
        MULTI_TAU: tl.constexpr, BLOCK: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        cand = tl.load(cand_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        if MULTI_TAU:
            row = offs // H
            col = offs - row * H
            base = row * (3 * H) + col
            r0 = tl.load(tau_raw_ptr + base, mask=mask, other=0.0).to(tl.float32) - 2.0
            r1 = tl.load(tau_raw_ptr + base + H, mask=mask, other=0.0).to(tl.float32)
            r2 = tl.load(tau_raw_ptr + base + 2 * H, mask=mask, other=0.0).to(tl.float32) + 2.0
            sp0 = tl.maximum(r0, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(r0)))
            sp1 = tl.maximum(r1, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(r1)))
            sp2 = tl.maximum(r2, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(r2)))
            w0 = tl.load(w_ptr).to(tl.float32)
            w1 = tl.load(w_ptr + 1).to(tl.float32)
            w2 = tl.load(w_ptr + 2).to(tl.float32)
            tau = w0 * (sp0 + 0.05) + w1 * (sp1 + 0.01) + w2 * (sp2 + 0.001)
        else:
            r = tl.load(tau_raw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            tau = tl.maximum(r, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(r))) + min_tau
        decay = tl.exp(-sub_dt / tau)
        res = decay * h + (1.0 - decay) * cand
        tl.store(out_ptr + offs, res.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _ltc_tail_backward_kernel(
        h_ptr, cand_ptr, tau_raw_ptr, mix_ptr, grad_ptr,
        grad_h_ptr, grad_cand_ptr, grad_tau_ptr, grad_mix_ptr,
        sub_dt, min_tau, n_elements, H,
        MULTI_TAU: tl.constexpr, BLOCK: tl.constexpr,
    ):
        """Fused first-order backward for the exact LTC Euler tail update."""
        pid = tl.program_id(0)
        offs = pid * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        h = tl.load(h_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        cand = tl.load(cand_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        grad = tl.load(grad_ptr + offs, mask=mask, other=0.0).to(tl.float32)
        row = offs // H
        col = offs - row * H
        base = row * (3 * H) + col

        if MULTI_TAU:
            r0 = tl.load(tau_raw_ptr + base, mask=mask, other=0.0).to(tl.float32) - 2.0
            r1 = tl.load(tau_raw_ptr + base + H, mask=mask, other=0.0).to(tl.float32)
            r2 = tl.load(tau_raw_ptr + base + 2 * H, mask=mask, other=0.0).to(tl.float32) + 2.0
            s0 = 1.0 / (1.0 + tl.exp(-r0))
            s1 = 1.0 / (1.0 + tl.exp(-r1))
            s2 = 1.0 / (1.0 + tl.exp(-r2))
            t0 = tl.maximum(r0, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(r0))) + 0.05
            t1 = tl.maximum(r1, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(r1))) + 0.01
            t2 = tl.maximum(r2, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(r2))) + 0.001
            w0 = tl.load(mix_ptr).to(tl.float32)
            w1 = tl.load(mix_ptr + 1).to(tl.float32)
            w2 = tl.load(mix_ptr + 2).to(tl.float32)
            tau = w0 * t0 + w1 * t1 + w2 * t2
        else:
            raw = tl.load(tau_raw_ptr + offs, mask=mask, other=0.0).to(tl.float32)
            sig = 1.0 / (1.0 + tl.exp(-raw))
            tau = tl.maximum(raw, 0.0) + tl.log(1.0 + tl.exp(-tl.abs(raw))) + min_tau

        decay = tl.exp(-sub_dt / tau)
        # d update / d tau = (h - candidate) * exp(-dt/tau) * dt / tau^2
        grad_tau = grad * (h - cand) * decay * sub_dt / (tau * tau)
        tl.store(grad_h_ptr + offs, grad * decay, mask=mask)
        tl.store(grad_cand_ptr + offs, grad * (1.0 - decay), mask=mask)

        if MULTI_TAU:
            tl.store(grad_tau_ptr + base, grad_tau * w0 * s0, mask=mask)
            tl.store(grad_tau_ptr + base + H, grad_tau * w1 * s1, mask=mask)
            tl.store(grad_tau_ptr + base + 2 * H, grad_tau * w2 * s2, mask=mask)
            # Sum within the CTA: global scratch is O(ceil(B*H/BLOCK)), not O(B*H).
            mix0 = tl.sum(tl.where(mask, grad_tau * t0, 0.0), axis=0)
            mix1 = tl.sum(tl.where(mask, grad_tau * t1, 0.0), axis=0)
            mix2 = tl.sum(tl.where(mask, grad_tau * t2, 0.0), axis=0)
            tl.store(grad_mix_ptr + pid * 3, mix0)
            tl.store(grad_mix_ptr + pid * 3 + 1, mix1)
            tl.store(grad_mix_ptr + pid * 3 + 2, mix2)
        else:
            tl.store(grad_tau_ptr + offs, grad_tau * sig, mask=mask)

def _ltc_activations_triton(fused, xp, tx):
    """Two add/tanh operations without intermediate sums or slice backward."""
    batch, hidden = xp.shape
    candidate = torch.empty((batch, hidden), device=xp.device,
                            dtype=torch.promote_types(fused.dtype, xp.dtype))
    tau_hidden = torch.empty((batch, hidden), device=tx.device,
                             dtype=torch.promote_types(fused.dtype, tx.dtype))
    block = _LTC_ELEMENTWISE_BLOCK
    _ltc_activations_kernel[(triton.cdiv(batch * hidden, block),)](
        fused, xp, tx, candidate, tau_hidden, batch * hidden, hidden,
        *fused.stride(), *xp.stride(), *tx.stride(), BLOCK=block,
    )
    return candidate, tau_hidden


class _LTCActivationsAutograd(torch.autograd.Function):
    """First-order backward also combines the two recurrent projection slices."""

    @staticmethod
    def forward(ctx, fused, xp, tx):
        candidate, tau_hidden = _ltc_activations_triton(fused, xp, tx)
        ctx.save_for_backward(candidate, tau_hidden)
        ctx.input_dtypes = fused.dtype, xp.dtype, tx.dtype
        ctx.set_materialize_grads(False)
        return candidate, tau_hidden

    @staticmethod
    def backward(ctx, grad_candidate, grad_tau_hidden):
        candidate, tau_hidden = ctx.saved_tensors
        batch, hidden = candidate.shape
        fused_dtype, xp_dtype, tx_dtype = ctx.input_dtypes
        grad_fused = torch.empty((batch, 2 * hidden), device=candidate.device, dtype=fused_dtype)
        shared = fused_dtype == xp_dtype == tx_dtype
        # Views of the combined gradient avoid both slice-scatter kernels and
        # separate buffers when all input dtypes match (including normal AMP).
        grad_xp = grad_fused[:, :hidden] if shared else torch.empty_like(candidate, dtype=xp_dtype)
        grad_tx = grad_fused[:, hidden:] if shared else torch.empty_like(tau_hidden, dtype=tx_dtype)
        gc = grad_candidate if grad_candidate is not None else candidate
        gt = grad_tau_hidden if grad_tau_hidden is not None else tau_hidden
        block = _LTC_ELEMENTWISE_BLOCK
        _ltc_activations_backward_kernel[(triton.cdiv(batch * hidden, block),)](
            candidate, tau_hidden, gc, gt, grad_fused, grad_xp, grad_tx,
            batch * hidden, hidden, *gc.stride(), *gt.stride(),
            HAS_CANDIDATE_GRAD=grad_candidate is not None,
            HAS_TAU_GRAD=grad_tau_hidden is not None,
            SHARED_GRADS=shared, BLOCK=block, enable_fp_fusion=False,
        )
        return grad_fused, grad_xp, grad_tx


def _ltc_activations_triton_autograd(fused, xp, tx):
    if torch.is_grad_enabled():
        return _LTCActivationsAutograd.apply(fused, xp, tx)
    return _ltc_activations_triton(fused, xp, tx)


def _ltc_tail_triton(h, candidate, tau_raw, mix_w, sub_dt, min_tau, multi_tau):
    """Run the fused forward tail; _LTCTailAutograd supplies its first-order backward."""
    h = h.contiguous()
    candidate = candidate.contiguous()
    tau_raw = tau_raw.contiguous()
    B, H = h.shape
    out = torch.empty_like(h)
    n = B * H
    BLOCK = 1024
    grid = (triton.cdiv(n, BLOCK),)
    _ltc_tail_kernel[grid](
        h, candidate, tau_raw, mix_w if mix_w is not None else h, out,
        float(sub_dt), float(min_tau), n, H,
        MULTI_TAU=bool(multi_tau), BLOCK=BLOCK,
    )
    return out


class _LTCTailAutograd(torch.autograd.Function):
    """Triton LTC tail with a first-order custom backward."""

    @staticmethod
    def forward(ctx, h, candidate, tau_raw, mix_w, sub_dt, min_tau, multi_tau):
        h_c = h.contiguous()
        cand_c = candidate.contiguous()
        tau_c = tau_raw.contiguous()
        has_mix = mix_w is not None
        mix_c = mix_w.contiguous() if has_mix else h.new_empty((0,))
        ctx.save_for_backward(h_c, cand_c, tau_c, mix_c)
        ctx.sub_dt = float(sub_dt)
        ctx.min_tau = float(min_tau)
        ctx.multi_tau = bool(multi_tau)
        return _ltc_tail_triton(
            h_c, cand_c, tau_c, mix_c if has_mix else None,
            ctx.sub_dt, ctx.min_tau, ctx.multi_tau,
        )

    @staticmethod
    def backward(ctx, grad_output):
        h, candidate, tau_raw, mix_w = ctx.saved_tensors
        batch, hidden = h.shape
        n_elements = batch * hidden
        grad_output = grad_output.contiguous()
        grad_h = torch.empty_like(h)
        grad_candidate = torch.empty_like(candidate)
        grad_tau_raw = torch.empty_like(tau_raw)
        block = 1024
        grid_size = triton.cdiv(n_elements, block)
        grad_mix_parts = (
            torch.empty((grid_size, 3), device=h.device, dtype=mix_w.dtype)
            if ctx.multi_tau else grad_h
        )
        _ltc_tail_backward_kernel[(grid_size,)](
            h, candidate, tau_raw, mix_w, grad_output,
            grad_h, grad_candidate, grad_tau_raw, grad_mix_parts,
            ctx.sub_dt, ctx.min_tau, n_elements, hidden,
            MULTI_TAU=ctx.multi_tau, BLOCK=block,
        )
        grad_mix = grad_mix_parts.sum(dim=0) if ctx.multi_tau else None
        return grad_h, grad_candidate, grad_tau_raw, grad_mix, None, None, None


def _ltc_tail_triton_autograd(h, candidate, tau_raw, mix_w, sub_dt, min_tau, multi_tau):
    # Custom autograd is needed only while recording a backward graph.
    if torch.is_grad_enabled():
        return _LTCTailAutograd.apply(
            h, candidate, tau_raw, mix_w, sub_dt, min_tau, multi_tau
        )
    return _ltc_tail_triton(h, candidate, tau_raw, mix_w, sub_dt, min_tau, multi_tau)


# ---------------------------------------------------------------------------
# Triton CfC kernel (experimental: inference + first-order training backward)
# ---------------------------------------------------------------------------
#
# CfC-specific counterpart of the LTC kernels above; a CfC cell never selects
# the LTC tail, and an LTC cell never selects this kernel (selection is
# explicit in LiquidCell._use_triton_cfc / _use_triton_tail). The closed-form
# update, with fused = [f1 | f2 | f3 | f4] (B, 4H), xp = [xp1 | xp2] and
# tx = [tx1 | tx2] (B, 2H), is
#   ff1 = tanh(xp1 + f1),  ff2 = tanh(xp2 + f2)
#   t_interp = sigmoid((f3 + tx1) * dt + (f4 + tx2))
#   out = ff1 * (1 - t_interp) + t_interp * ff2

_CFC_ELEMENTWISE_BLOCK = 256


if _TRITON_AVAILABLE:

    @triton.jit
    def _cfc_kernel(
        fused_ptr, xp_ptr, tx_ptr, ff1_ptr, ff2_ptr, ti_ptr, out_ptr,
        sub_dt, n_elements, H,
        F0: tl.constexpr, F1: tl.constexpr,
        X0: tl.constexpr, X1: tl.constexpr,
        T0: tl.constexpr, T1: tl.constexpr,
        SAVE_INTERMEDIATES: tl.constexpr, BLOCK: tl.constexpr,
    ):
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        row, col = offs // H, offs % H
        f1 = tl.load(fused_ptr + row * F0 + col * F1, mask, other=0).to(tl.float32)
        f2 = tl.load(fused_ptr + row * F0 + (col + H) * F1, mask, other=0).to(tl.float32)
        f3 = tl.load(fused_ptr + row * F0 + (col + 2 * H) * F1, mask, other=0).to(tl.float32)
        f4 = tl.load(fused_ptr + row * F0 + (col + 3 * H) * F1, mask, other=0).to(tl.float32)
        x1 = tl.load(xp_ptr + row * X0 + col * X1, mask, other=0).to(tl.float32)
        x2 = tl.load(xp_ptr + row * X0 + (col + H) * X1, mask, other=0).to(tl.float32)
        t1 = tl.load(tx_ptr + row * T0 + col * T1, mask, other=0).to(tl.float32)
        t2 = tl.load(tx_ptr + row * T0 + (col + H) * T1, mask, other=0).to(tl.float32)
        # PyTorch rounds each addition (and the dt product) to the tensor
        # dtype before tanh/sigmoid under FP16/BF16; mirror that rounding.
        D = ff1_ptr.dtype.element_ty
        s1 = (x1 + f1).to(D).to(tl.float32)
        s2 = (x2 + f2).to(D).to(tl.float32)
        ff1 = libdevice.tanh(s1)
        ff2 = libdevice.tanh(s2)
        ta = (f3 + t1).to(D).to(tl.float32)
        tb = (f4 + t2).to(D).to(tl.float32)
        arg = (ta * sub_dt).to(D).to(tl.float32)
        arg = (arg + tb).to(D).to(tl.float32)
        ti = 1.0 / (1.0 + tl.exp(-arg))
        # Blend in tensor-dtype arithmetic: round each product and the sum.
        ff1d = ff1.to(D).to(tl.float32)
        ff2d = ff2.to(D).to(tl.float32)
        tid = ti.to(D).to(tl.float32)
        u = (1.0 - tid).to(D).to(tl.float32)
        p1 = (ff1d * u).to(D).to(tl.float32)
        p2 = (tid * ff2d).to(D).to(tl.float32)
        tl.store(out_ptr + offs, p1 + p2, mask)
        if SAVE_INTERMEDIATES:
            tl.store(ff1_ptr + offs, ff1, mask)
            tl.store(ff2_ptr + offs, ff2, mask)
            tl.store(ti_ptr + offs, ti, mask)

    @triton.jit
    def _cfc_backward_kernel(
        ff1_ptr, ff2_ptr, ti_ptr, grad_ptr,
        grad_fused_ptr, grad_xp_ptr, grad_tx_ptr,
        sub_dt, n_elements, H, BLOCK: tl.constexpr,
    ):
        """Fused first-order backward for the CfC closed-form update."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        ff1 = tl.load(ff1_ptr + offs, mask, other=0).to(tl.float32)
        ff2 = tl.load(ff2_ptr + offs, mask, other=0).to(tl.float32)
        ti = tl.load(ti_ptr + offs, mask, other=0).to(tl.float32)
        g = tl.load(grad_ptr + offs, mask, other=0).to(tl.float32)
        D = ff1_ptr.dtype.element_ty
        g_ff1 = g * (1.0 - ti)
        g_ff2 = g * ti
        g_ti = g * (ff2 - ff1)
        # Native tanh backward rounds square/subtraction in the tensor dtype
        # (same emulation as _ltc_activations_backward_kernel).
        sq1 = (ff1 * ff1).to(D).to(tl.float32)
        sq2 = (ff2 * ff2).to(D).to(tl.float32)
        s1 = (1.0 - sq1).to(D).to(tl.float32)
        s2 = (1.0 - sq2).to(D).to(tl.float32)
        if D == tl.float32:
            s1 = libdevice.fma(-ff1, ff1, 1.0)
            s2 = libdevice.fma(-ff2, ff2, 1.0)
        g_s1 = g_ff1 * s1
        g_s2 = g_ff2 * s2
        g_arg = g_ti * (ti * (1.0 - ti))
        g_ta = g_arg * sub_dt
        row, col = offs // H, offs % H
        base4 = row * (4 * H) + col
        base2 = row * (2 * H) + col
        tl.store(grad_fused_ptr + base4, g_s1, mask)
        tl.store(grad_fused_ptr + base4 + H, g_s2, mask)
        tl.store(grad_fused_ptr + base4 + 2 * H, g_ta, mask)
        tl.store(grad_fused_ptr + base4 + 3 * H, g_arg, mask)
        tl.store(grad_xp_ptr + base2, g_s1, mask)
        tl.store(grad_xp_ptr + base2 + H, g_s2, mask)
        tl.store(grad_tx_ptr + base2, g_ta, mask)
        tl.store(grad_tx_ptr + base2 + H, g_arg, mask)


def _cfc_triton(fused, xp, tx, sub_dt, save_intermediates):
    """Run the fused CfC forward; _CfCStepAutograd supplies its backward."""
    batch, width = fused.shape
    hidden = width // 4
    out = torch.empty((batch, hidden), device=fused.device, dtype=fused.dtype)
    if save_intermediates:
        ff1 = torch.empty_like(out)
        ff2 = torch.empty_like(out)
        ti = torch.empty_like(out)
    else:
        ff1 = ff2 = ti = out
    block = _CFC_ELEMENTWISE_BLOCK
    _cfc_kernel[(triton.cdiv(batch * hidden, block),)](
        fused, xp, tx, ff1, ff2, ti, out,
        float(sub_dt), batch * hidden, hidden,
        *fused.stride(), *xp.stride(), *tx.stride(),
        SAVE_INTERMEDIATES=bool(save_intermediates), BLOCK=block,
        enable_fp_fusion=False,
    )
    return ff1, ff2, ti, out


class _CfCStepAutograd(torch.autograd.Function):
    """Triton CfC closed-form step with a first-order custom backward."""

    @staticmethod
    def forward(ctx, fused, xp, tx, sub_dt):
        ff1, ff2, ti, out = _cfc_triton(fused, xp, tx, sub_dt, True)
        ctx.save_for_backward(ff1, ff2, ti)
        ctx.sub_dt = float(sub_dt)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        ff1, ff2, ti = ctx.saved_tensors
        batch, hidden = ff1.shape
        grad_fused = torch.empty((batch, 4 * hidden), device=ff1.device, dtype=ff1.dtype)
        grad_xp = torch.empty((batch, 2 * hidden), device=ff1.device, dtype=ff1.dtype)
        grad_tx = torch.empty((batch, 2 * hidden), device=ff1.device, dtype=ff1.dtype)
        block = _CFC_ELEMENTWISE_BLOCK
        _cfc_backward_kernel[(triton.cdiv(batch * hidden, block),)](
            ff1, ff2, ti, grad_output.contiguous(),
            grad_fused, grad_xp, grad_tx,
            ctx.sub_dt, batch * hidden, hidden, BLOCK=block,
            enable_fp_fusion=False,
        )
        return grad_fused, grad_xp, grad_tx, None


def _cfc_triton_autograd(fused, xp, tx, sub_dt):
    # Custom autograd is needed only while recording a backward graph.
    if torch.is_grad_enabled():
        return _CfCStepAutograd.apply(fused, xp, tx, float(sub_dt))
    return _cfc_triton(fused, xp, tx, sub_dt, False)[3]


def _cfc_triton_supported(fused, xp, tx, sub_dt) -> bool:
    """Conservative gate: anything unusual falls back to the Torch CfC path."""
    if fused.dtype != xp.dtype or fused.dtype != tx.dtype:
        return False
    if fused.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return False
    if not (fused.is_cuda and xp.is_cuda and tx.is_cuda):
        return False
    if fused.device != xp.device or fused.device != tx.device:
        return False
    if fused.dim() != 2 or xp.dim() != 2 or tx.dim() != 2:
        return False
    batch, width = fused.shape
    if width % 4 != 0 or batch * width == 0:
        return False
    hidden = width // 4
    if xp.shape != (batch, 2 * hidden) or tx.shape != (batch, 2 * hidden):
        return False
    if torch.is_tensor(sub_dt) and sub_dt.requires_grad:
        return False
    return True

# ---------------------------------------------------------------------------
# Liquid cell
# ---------------------------------------------------------------------------


def validate_retired_architecture(ode_unfolds=1, ode_solver="euler", wiring="dense"):
    """Reject retired equations instead of silently changing old checkpoints."""
    for name, value, supported in (("ode_unfolds", ode_unfolds, 1),
                                   ("ode_solver", ode_solver, "euler"),
                                   ("wiring", wiring, "dense")):
        if value != supported:
            raise ValueError(f"{name}={value!r} is retired; only {supported!r} is supported. "
                             "Use the earlier repository revision for this checkpoint.")


_AFFINE_SCAN_BLOCK = 128


if _TRITON_AVAILABLE:

    @triton.jit
    def _affine_scan_kernel(
        a_ptr, b_ptr, h0_ptr, out_ptr,
        n_elements, T, H,
        A0, A1, A2, B0, B1, B2, H0, H1,
        BLOCK: tl.constexpr,
    ):
        """Explicit inclusive recurrence, one vector of independent channels."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        row = offs // H
        col = offs - row * H
        h = tl.load(
            h0_ptr + row * H0 + col * H1, mask=mask, other=0.0
        ).to(tl.float32)
        D = out_ptr.dtype.element_ty
        for t in range(0, T):
            av = tl.load(
                a_ptr + row * A0 + t * A1 + col * A2,
                mask=mask, other=0.0,
            ).to(tl.float32)
            bv = tl.load(
                b_ptr + row * B0 + t * B1 + col * B2,
                mask=mask, other=0.0,
            ).to(tl.float32)
            # Round each operation in the tensor dtype for FP16/BF16. This is
            # an explicit recurrence, not the Torch Hillis-Steele association;
            # low-precision results can therefore differ by rounding order.
            h = (av * h).to(D).to(tl.float32)
            h = (h + bv).to(D).to(tl.float32)
            tl.store(
                out_ptr + (row * T + t) * H + col,
                h.to(D), mask=mask,
            )

    @triton.jit
    def _affine_scan_backward_kernel(
        a_ptr, h0_ptr, out_ptr, grad_ptr,
        grad_a_ptr, grad_b_ptr, grad_h0_ptr,
        n_elements, T, H,
        A0, A1, A2, H0, H1,
        BLOCK: tl.constexpr,
    ):
        """Reverse adjoint recurrence for first-order a, b and h0 gradients."""
        offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        mask = offs < n_elements
        row = offs // H
        col = offs - row * H
        adj = tl.full((BLOCK,), 0.0, tl.float32)
        D = grad_a_ptr.dtype.element_ty
        for i in range(0, T):
            t = T - 1 - i
            g = tl.load(
                grad_ptr + (row * T + t) * H + col,
                mask=mask, other=0.0,
            ).to(tl.float32)
            # adj is d(loss)/d(h_t), including all later output consumers.
            adj = adj + g
            av = tl.load(
                a_ptr + row * A0 + t * A1 + col * A2,
                mask=mask, other=0.0,
            ).to(tl.float32)
            previous_t = tl.maximum(t - 1, 0)
            previous = tl.load(
                out_ptr + (row * T + previous_t) * H + col,
                mask=mask, other=0.0,
            ).to(tl.float32)
            initial = tl.load(
                h0_ptr + row * H0 + col * H1, mask=mask, other=0.0
            ).to(tl.float32)
            previous = tl.where(t == 0, initial, previous)
            tl.store(
                grad_a_ptr + (row * T + t) * H + col,
                (adj * previous).to(D), mask=mask,
            )
            tl.store(
                grad_b_ptr + (row * T + t) * H + col,
                adj.to(D), mask=mask,
            )
            adj = adj * av
        # The final adjoint is d(loss)/d(h0), after consuming a_0.
        tl.store(grad_h0_ptr + row * H + col, adj.to(D), mask=mask)


def _affine_scan_triton_supported(a, b, h0) -> bool:
    """Conservative gate for the scan-only CUDA/Triton implementation."""
    if not _TRITON_AVAILABLE:
        return False
    if a.shape != b.shape or a.dim() != 3:
        return False
    if h0.shape != a.shape[:1] + a.shape[2:]:
        return False
    if a.dtype != b.dtype or a.dtype != h0.dtype:
        return False
    if a.dtype not in (torch.float32, torch.float16, torch.bfloat16):
        return False
    if not (a.is_cuda and b.is_cuda and h0.is_cuda):
        return False
    if a.device != b.device or a.device != h0.device:
        return False
    if a.layout != torch.strided or b.layout != torch.strided or h0.layout != torch.strided:
        return False
    if a.size(1) < 1 or a.numel() == 0:
        return False
    # Explicit strides support ordinary views (including chunk-final states),
    # but negative-stride and other unusual layouts stay on the Torch path.
    for tensor in (a, b, h0):
        if any(stride < 0 for stride in tensor.stride()):
            return False
    return True


def _affine_scan_triton(a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor) -> torch.Tensor:
    """Run the explicit Triton recurrence; autograd is supplied separately."""
    batch, steps, hidden = a.shape
    out = torch.empty((batch, steps, hidden), device=a.device, dtype=a.dtype)
    block = _AFFINE_SCAN_BLOCK
    grid = (triton.cdiv(batch * hidden, block),)
    _affine_scan_kernel[grid](
        a, b, h0, out, batch * hidden, steps, hidden,
        *a.stride(), *b.stride(), *h0.stride(), BLOCK=block,
        enable_fp_fusion=False,
    )
    return out


class _AffineScanAutograd(torch.autograd.Function):
    """Triton affine scan with first-order gradients for all three inputs."""

    @staticmethod
    def forward(ctx, a, b, h0):
        out = _affine_scan_triton(a, b, h0)
        # The output supplies h_{t-1} for grad_a; h0 handles the first step.
        ctx.save_for_backward(a, b, h0, out)
        return out

    @staticmethod
    def backward(ctx, grad_output):
        a, b, h0, out = ctx.saved_tensors
        if grad_output is None:
            return torch.zeros_like(a), torch.zeros_like(b), torch.zeros_like(h0)
        batch, steps, hidden = a.shape
        grad_a = torch.empty(a.shape, device=a.device, dtype=a.dtype)
        grad_b = torch.empty(a.shape, device=a.device, dtype=a.dtype)
        grad_h0 = torch.empty(h0.shape, device=h0.device, dtype=h0.dtype)
        # Backward only needs a contiguous upstream gradient; input strides are
        # passed explicitly so noncontiguous chunk states remain supported.
        grad_output = grad_output.to(out.dtype).contiguous()
        block = _AFFINE_SCAN_BLOCK
        grid = (triton.cdiv(batch * hidden, block),)
        _affine_scan_backward_kernel[grid](
            a, h0, out, grad_output, grad_a, grad_b, grad_h0,
            batch * hidden, steps, hidden, *a.stride(), *h0.stride(),
            BLOCK=block, enable_fp_fusion=False,
        )
        return grad_a, grad_b, grad_h0


def _affine_scan_triton_autograd(a, b, h0):
    if not _affine_scan_triton_supported(a, b, h0):
        return _affine_scan(a, b, h0)
    if torch.is_grad_enabled():
        return _AffineScanAutograd.apply(a, b, h0)
    return _affine_scan_triton(a, b, h0)


def _affine_scan(
    a: torch.Tensor, b: torch.Tensor, h0: torch.Tensor, use_triton: bool = False,
) -> torch.Tensor:
    """Inclusive scan of h_t = a_t * h_{t-1} + b_t over dim 1.

    a, b: (B, T, H); h0: (B, H). Returns (B, T, H). The default Torch
    implementation is the functional Hillis-Steele scan: pair composition
    (a2, b2) ∘ (a1, b1) = (a2*a1, a2*b1 + b2) is associative, so log2(T)
    functional doubling steps replace the sequential loop. Updates are
    functional (cat-based) to keep autograd exact; T=1 reduces to a*h0 + b.

    ``use_triton=True`` opts into the explicit CUDA/Triton recurrence and its
    first-order backward. Unsupported dtypes, devices, shapes, or layouts use
    the Torch implementation instead.
    """
    if a.shape != b.shape or a.dim() != 3:
        raise ValueError("_affine_scan expects a, b with equal (B, T, H) shape")
    if h0.shape != a.shape[:1] + a.shape[2:]:
        raise ValueError("_affine_scan expects h0 with shape (B, H)")
    if use_triton and _affine_scan_triton_supported(a, b, h0):
        return _affine_scan_triton_autograd(a, b, h0)
    A, Bv = a, b
    offset = 1
    while offset < a.size(1):
        A_hi, B_hi = A[:, offset:], Bv[:, offset:]
        A_lo, B_lo = A[:, :-offset], Bv[:, :-offset]
        A_new = torch.cat((A[:, :offset], A_hi * A_lo), dim=1)
        B_new = torch.cat((Bv[:, :offset], A_hi * B_lo + B_hi), dim=1)
        A, Bv = A_new, B_new
        offset *= 2
    return A * h0.unsqueeze(1) + Bv


class LiquidCell(nn.Module):
    """Dense recurrent LTC exponential update or simplified closed-form CfC.

    The LTC candidate/time constant are evaluated once per token. Retired
    architecture arguments accept only their former baseline values so old
    baseline callers retain their exact equations and weight layout.

    Research variant (opt-in, default off): ``chunk_scan > 1`` enables the
    chunk-frozen scan in :meth:`forward_sequence_chunked` — recurrent
    feedback (candidate/tau) is frozen at each chunk's start state while
    per-token input projections stay exact, and the affine tail is evaluated
    with an associative scan. For chunk_scan > 1 this is a *different model*
    (coefficients lag by up to C-1 tokens), not an optimization of the LTC
    equations; chunk_scan == 1 reduces exactly to the sequential _ltc_step
    loop. Model-level wiring is in LiquidLanguageModel (chunk_scan plumbing
    in model.py).
    """

    def __init__(
        self,
        input_size: int,
        hidden_size: int,
        ode_unfolds: int = 1,
        min_tau: float = 0.05,
        dropout: float = 0.0,
        zoneout: float = 0.0,
        multi_tau: bool = True,
        gate_mode: str = "ltc",
        ode_solver: str = "euler",
        wiring: str = "dense",
        norm_type: str = "rms",
        chunk_scan: int = 1,
    ) -> None:
        super().__init__()
        validate_retired_architecture(ode_unfolds, ode_solver, wiring)
        if input_size < 1 or hidden_size < 1:
            raise ValueError("input_size and hidden_size must be > 0")
        if not isinstance(chunk_scan, int) or chunk_scan < 1:
            raise ValueError("chunk_scan must be a positive int (1 = sequential LTC)")
        if gate_mode not in ("ltc", "cfc"):
            raise ValueError(f"Неизвестный gate_mode: {gate_mode!r} (ожидался 'ltc' или 'cfc')")

        self.input_size = input_size
        self.hidden_size = hidden_size
        self.min_tau = min_tau
        self.zoneout = zoneout
        self.gate_mode = gate_mode
        self.kernel = "torch"
        self.multi_tau = bool(multi_tau) and gate_mode == "ltc"
        # Research variant only; 1 (default) preserves sequential LTC exactly.
        self.chunk_scan = chunk_scan

        if gate_mode == "cfc":
            self.ff1_x = nn.Linear(input_size, hidden_size)
            self.ff2_x = nn.Linear(input_size, hidden_size)
            self.ff1_h = nn.Linear(hidden_size, hidden_size, bias=False)
            self.ff2_h = nn.Linear(hidden_size, hidden_size, bias=False)
            self.time_net = nn.Linear(input_size + hidden_size, hidden_size * 2)
        else:
            self.x_proj = nn.Linear(input_size, hidden_size)
            self.h_proj = nn.Linear(hidden_size, hidden_size, bias=False)
            tau_out = hidden_size * 3 if self.multi_tau else hidden_size
            self.tau_net = nn.Sequential(
                nn.Linear(input_size + hidden_size, hidden_size),
                nn.Tanh(),
                nn.Linear(hidden_size, tau_out),
            )
            if self.multi_tau:
                self.tau_mix = nn.Parameter(torch.zeros(3))
                # Per-slot shift/offset for the three speed constants. Kept as
                # plain (non-buffer) tensors so checkpoints stay byte-identical,
                # and re-cast lazily because autocast changes dtype per pass.
                self._tau_shift_src = (-2.0, 0.0, 2.0)
                self._tau_offset_src = (0.05, 0.01, 0.001)
                self._tau_const_cache = {}

        self.norm = make_norm(norm_type, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.dropout_p = float(dropout)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.gate_mode == "cfc":
            for lin in (self.ff1_x, self.ff2_x):
                nn.init.xavier_uniform_(lin.weight)
                nn.init.zeros_(lin.bias)
            for lin in (self.ff1_h, self.ff2_h):
                nn.init.orthogonal_(lin.weight, gain=0.99)
            nn.init.xavier_uniform_(self.time_net.weight)
            nn.init.zeros_(self.time_net.bias)
            return
        nn.init.orthogonal_(self.h_proj.weight, gain=0.99)
        nn.init.xavier_uniform_(self.x_proj.weight)
        nn.init.zeros_(self.x_proj.bias)
        nn.init.xavier_uniform_(self.tau_net[0].weight)
        nn.init.zeros_(self.tau_net[0].bias)
        nn.init.xavier_uniform_(self.tau_net[2].weight)
        nn.init.constant_(self.tau_net[2].bias, 0.1)

    def fused_h_weights(self) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Pack recurrent projections once for a single linear operation."""
        H = self.hidden_size
        if self.gate_mode == "cfc":
            fused_w = torch.cat(
                [self.ff1_h.weight, self.ff2_h.weight, self.time_net.weight[:, self.input_size:]],
                dim=0,
            )
            fused_b = torch.cat([fused_w.new_zeros(2 * H), self.time_net.bias])
            return fused_w, fused_b
        fused_w = torch.cat(
            [self.h_proj.weight, self.tau_net[0].weight[:, self.input_size:]],
            dim=0,
        )
        fused_b = torch.cat([fused_w.new_zeros(H), self.tau_net[0].bias])
        return fused_w, fused_b

    def _tau_from_raw(
        self, tau_raw: torch.Tensor, mix_w: torch.Tensor | None,
    ) -> torch.Tensor:
        if not self.multi_tau:
            return F.softplus(tau_raw) + self.min_tau
        # One shift/offset pair per speed slot, broadcast over the whole tensor.
        # Splitting into three slices (the previous form) launched three
        # softplus kernels plus three adds per call, and this function is the
        # single hottest Python frame of the recurrent step (28% of CPU time).
        shifted = tau_raw.view(
            *tau_raw.shape[:-1], 3, self.hidden_size
        ) + self._tau_shift_type(tau_raw)
        tau = F.softplus(shifted) + self._tau_offset_type(tau_raw)
        w = F.softmax(self.tau_mix, dim=0) if mix_w is None else mix_w
        return (tau * w.view(3, 1)).sum(dim=-2)

    def _tau_shift_type(self, like: torch.Tensor) -> torch.Tensor:
        return self._tau_const("shift", tuple(self._tau_shift_src), like)

    def _tau_offset_type(self, like: torch.Tensor) -> torch.Tensor:
        return self._tau_const("offset", tuple(self._tau_offset_src), like)

    def _tau_const(self, name: str, values: tuple, like: torch.Tensor) -> torch.Tensor:
        key = (name, like.dtype, like.device)
        cached = self._tau_const_cache.get(key)
        if cached is None:
            # Shaped (3, 1) so it broadcasts against the (..., 3, H) view.
            cached = torch.tensor(
                values, dtype=like.dtype, device=like.device
            ).view(3, 1)
            self._tau_const_cache[key] = cached
        return cached

    def input_projection_weights(self):
        """Pack input-only affine projections once per sequence, retaining grads.

        In particular, slicing tau/time weights inside every recurrent step
        creates repeated full-weight scatter gradients. Packing here shares
        that graph and lets cuBLAS evaluate FP32 input heads in one GEMM.
        AMP keeps separate GEMMs: a joint low-precision input gradient rounds
        after summing heads instead of rounding each head before their FP32 sum.
        """
        parameter = self.ff1_x.weight if self.gate_mode == "cfc" else self.x_proj.weight
        if torch.is_autocast_enabled(parameter.device.type) or parameter.dtype in (torch.float16, torch.bfloat16):
            if self.gate_mode == "cfc":
                return (self.ff1_x.weight, self.ff1_x.bias, self.ff2_x.weight, self.ff2_x.bias,
                        self.time_net.weight[:, :self.input_size])
            return self.x_proj.weight, self.x_proj.bias, self.tau_net[0].weight[:, :self.input_size]
        if self.gate_mode == "cfc":
            weight = torch.cat((self.ff1_x.weight, self.ff2_x.weight,
                                self.time_net.weight[:, :self.input_size]), dim=0)
            bias = torch.cat((self.ff1_x.bias, self.ff2_x.bias,
                              self.time_net.bias.new_zeros(2 * self.hidden_size)))
        else:
            weight = torch.cat((self.x_proj.weight, self.tau_net[0].weight[:, :self.input_size]), dim=0)
            bias = torch.cat((self.x_proj.bias, self.x_proj.bias.new_zeros(self.hidden_size)))
        return weight, bias

    def precompute_x(self, x: torch.Tensor, input_projection=None) -> tuple[torch.Tensor, torch.Tensor]:
        """The part of the projections that depends only on x (not on h) — computed
        once for the whole sequence up front (see
        LiquidLanguageModel.forward) rather than anew at every step."""
        if input_projection is not None:
            if len(input_projection) == 3:
                weight, bias, time_weight = input_projection
                return F.linear(x, weight, bias), F.linear(x, time_weight)
            if len(input_projection) == 5:
                w1, b1, w2, b2, time_weight = input_projection
                return torch.cat((F.linear(x, w1, b1), F.linear(x, w2, b2)), dim=-1), F.linear(x, time_weight)
            projected = F.linear(x, *input_projection)
            width = self.hidden_size * (2 if self.gate_mode == "cfc" else 1)
            return projected.split(width, dim=-1)
        if self.gate_mode == "cfc":
            xp = torch.cat([self.ff1_x(x), self.ff2_x(x)], dim=-1)
            tx = F.linear(x, self.time_net.weight[:, :self.input_size])
        else:
            xp = self.x_proj(x)
            tx = F.linear(x, self.tau_net[0].weight[:, :self.input_size])
        return xp, tx

    def _use_triton_tail(self, h: torch.Tensor) -> bool:
        """Use the opt-in Triton LTC tail for CUDA inference/training.

        The experimental backward supports first-order gradients for LTC + Euler.
        CfC never selects this LTC tail; it has its own CfC kernel below.
        """
        return (
            self.kernel == "triton"
            and _TRITON_AVAILABLE
            and h.is_cuda
            and self.gate_mode == "ltc"
        )

    def _use_triton_cfc(self, h: torch.Tensor) -> bool:
        """Use the opt-in Triton CfC kernel for CUDA inference/training.

        Explicitly CfC-only: an LTC cell never selects this kernel, and a CfC
        cell never selects the LTC tail. The fused projection is computed by
        the caller first so unsupported layouts fall back to Torch here.
        """
        return (
            self.kernel == "triton"
            and _TRITON_AVAILABLE
            and h.is_cuda
            and self.gate_mode == "cfc"
        )
    def _ltc_step(
        self, h: torch.Tensor, xp: torch.Tensor, tx: torch.Tensor,
        sub_dt: float, fused_w: torch.Tensor, fused_b: torch.Tensor,
        mix_w: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """One explicit substep of the ltc gate: candidate/tau are evaluated at the
        point h (the start of the substep), then the ODE dh/dt=(candidate-h)/tau
        is solved exactly over this substep with "frozen" candidate/tau.
        Returns the updated state and diagnostic candidate/tau tensors."""
        H = self.hidden_size
        fused = F.linear(h, fused_w, fused_b)
        use_triton = self._use_triton_tail(h)
        if use_triton:
            candidate, tau_hidden = _ltc_activations_triton_autograd(fused, xp, tx)
        else:
            candidate = torch.tanh(xp + fused[:, :H])
            tau_hidden = torch.tanh(fused[:, H:] + tx)
        tau_raw = self.tau_net[2](tau_hidden)
        if use_triton:
            if self.multi_tau and mix_w is None:
                mix_w = F.softmax(self.tau_mix, dim=0)
            h_new = _ltc_tail_triton_autograd(
                h, candidate, tau_raw, mix_w, sub_dt, self.min_tau, self.multi_tau
            )
            return h_new, candidate, None
        tau = self._tau_from_raw(tau_raw, mix_w)
        decay = torch.exp(-sub_dt / tau)
        h_new = decay * h + (1.0 - decay) * candidate
        return h_new, candidate, tau

    def _ltc_coeffs_from_frozen(
        self, h_frozen: torch.Tensor, xp: torch.Tensor, tx: torch.Tensor,
        sub_dt: float, fused_w: torch.Tensor, fused_b: torch.Tensor,
        mix_w: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Per-token (decay, candidate) with recurrent feedback frozen at h_frozen.

        xp/tx are (B, T, H) input-only projections (exact per token); the
        recurrent part fused(h_frozen) is computed once and broadcast over T.
        Torch math only (no Triton tail): the scan path is a research variant.
        """
        H = self.hidden_size
        fused = F.linear(h_frozen, fused_w, fused_b)  # (B, 2H)
        candidate = torch.tanh(xp + fused[:, :H].unsqueeze(1))
        tau_hidden = torch.tanh(fused[:, H:].unsqueeze(1) + tx)
        tau_raw = self.tau_net[2](tau_hidden)
        tau = self._tau_from_raw(tau_raw, mix_w)
        decay = torch.exp(-sub_dt / tau)
        return decay, candidate

    def forward_sequence_chunked(
        self, h: torch.Tensor, xp: torch.Tensor, tx: torch.Tensor,
        sub_dt: float = 1.0, fused_w: torch.Tensor | None = None,
        fused_b: torch.Tensor | None = None,
        mix_w: torch.Tensor | None = None, chunk_scan: int | None = None,
    ) -> torch.Tensor:
        """Chunk-frozen LTC over a full sequence; returns (B, T, H) raw states.

        xp/tx: (B, T, H) precomputed input projections. Within each chunk of
        length C the recurrent feedback is frozen at the chunk-start state
        (see _ltc_coeffs_from_frozen) and the affine tail
        h_t = decay_t*h_{t-1} + (1-decay_t)*candidate_t is evaluated with
        _affine_scan. C == 1 reduces exactly to the sequential _ltc_step loop
        (Torch path). For C > 1 the equations differ from LTC (frozen
        coefficients lag by up to C-1 tokens): this is a research variant,
        default off, LTC-only. No norm/dropout/zoneout is applied here —
        callers own those, matching _ltc_step's raw-state contract.
        """
        if self.gate_mode != "ltc":
            raise ValueError("forward_sequence_chunked is LTC-only (research variant)")
        C = self.chunk_scan if chunk_scan is None else chunk_scan
        if not isinstance(C, int) or C < 1:
            raise ValueError("chunk_scan must be a positive int")
        if xp.dim() != 3 or xp.shape != tx.shape or xp.size(-1) != self.hidden_size:
            raise ValueError("xp/tx must both have shape (B, T, hidden_size)")
        if h.shape != xp.shape[:1] + xp.shape[2:]:
            raise ValueError("h must have shape (B, hidden_size)")
        if fused_w is None or fused_b is None:
            fused_w, fused_b = self.fused_h_weights()
        if C == 1:
            states = []
            state = h
            for t in range(xp.size(1)):
                state, _, _ = self._ltc_step(
                    state, xp[:, t], tx[:, t], sub_dt, fused_w, fused_b, mix_w)
                states.append(state)
            return torch.stack(states, dim=1)
        chunks = []
        state = h
        for start in range(0, xp.size(1), C):
            xp_c, tx_c = xp[:, start:start + C], tx[:, start:start + C]
            decay, candidate = self._ltc_coeffs_from_frozen(
                state, xp_c, tx_c, sub_dt, fused_w, fused_b, mix_w)
            states_c = _affine_scan(
                decay, (1.0 - decay) * candidate, state,
                use_triton=self.kernel == "triton",
            )
            chunks.append(states_c)
            state = states_c[:, -1]
        return torch.cat(chunks, dim=1)

    def _cfc_step(
        self, h: torch.Tensor, xp: torch.Tensor, tx: torch.Tensor,
        sub_dt: float, fused_w: torch.Tensor, fused_b: torch.Tensor,
    ) -> torch.Tensor:
        """Closed form of CfC: two candidates ff1/ff2 plus a learnable sigmoid
        interpolation t_interp(x,h,dt) between them — no ODE."""
        H = self.hidden_size
        fused = F.linear(h, fused_w, fused_b)
        if self._use_triton_cfc(h) and _cfc_triton_supported(fused, xp, tx, sub_dt):
            return _cfc_triton_autograd(fused, xp, tx, sub_dt)
        ff1 = torch.tanh(xp[:, :H] + fused[:, :H])
        ff2 = torch.tanh(xp[:, H:] + fused[:, H:2 * H])
        t_a = fused[:, 2 * H:3 * H] + tx[:, :H]
        t_b = fused[:, 3 * H:] + tx[:, H:]
        t_interp = torch.sigmoid(t_a * sub_dt + t_b)
        return ff1 * (1.0 - t_interp) + t_interp * ff2

    def forward(
        self,
        h: torch.Tensor,
        x: torch.Tensor,
        dt: float = 1.0,
        xp: torch.Tensor | None = None,
        tx: torch.Tensor | None = None,
        fused_w: torch.Tensor | None = None,
        fused_b: torch.Tensor | None = None,
        mix_w: torch.Tensor | None = None,
        input_projection=None,
    ) -> torch.Tensor:
        h_in = h

        if xp is None or tx is None:
            xp, tx = self.precompute_x(x, input_projection)
        if fused_w is None or fused_b is None:
            fused_w, fused_b = self.fused_h_weights()

        if self.gate_mode == "cfc":
            h = self._cfc_step(h, xp, tx, dt, fused_w, fused_b)
        else:
            h, _, _ = self._ltc_step(h, xp, tx, dt, fused_w, fused_b, mix_w)

        # Dropout(0) and zoneout == 0 are identity by definition. Skipping them
        # avoids two kernel launches per token per layer in the hot loop, which
        # measurably dominated once the tau path was fused.
        if self.dropout_p > 0.0:
            h = self.dropout(h)
        out = self.norm(h)

        if self.training and self.zoneout > 0.0:
            prev = h_in
            keep = torch.rand_like(out) < self.zoneout
            out = torch.where(keep, prev, out)

        return out


# ---------------------------------------------------------------------------
# Chunk memory
# ---------------------------------------------------------------------------


class ChunkMemory(nn.Module):
    """Historical full-width memory retained for existing checkpoint weights.

    Raw detached final states are compressed lazily during reads, so read
    projections receive gradients within the current chunk. Initial slots are
    learned. New training uses CompactChunkMemory with explicit occupancy.
    """

    def __init__(self, hidden_size: int, memory_slots: int) -> None:
        super().__init__()
        if memory_slots < 1:
            raise ValueError("--memory-slots must be >= 1")
        self.hidden_size = hidden_size
        self.memory_slots = memory_slots
        self.summarize = nn.Linear(hidden_size, hidden_size)
        self.query_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.key_proj = nn.Linear(hidden_size, hidden_size, bias=False)
        self.read_gate = nn.Linear(hidden_size * 2, hidden_size)
        self.init_slot = nn.Parameter(torch.zeros(hidden_size))
        self._scale = hidden_size ** 0.5
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.xavier_uniform_(self.summarize.weight)
        nn.init.zeros_(self.summarize.bias)
        nn.init.xavier_uniform_(self.query_proj.weight)
        nn.init.xavier_uniform_(self.key_proj.weight)
        nn.init.xavier_uniform_(self.read_gate.weight)
        nn.init.zeros_(self.read_gate.bias)

    def init_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        """Fresh buffer at the start of a new span — the analogue of initial_hidden().
        init_slot is NOT detached: it is a learnable parameter, and the gradient
        from read() in the first subchunk of the span must reach it."""
        return (
            self.init_slot
            .to(device=device)
            .view(1, 1, -1)
            .expand(batch_size, self.memory_slots, -1)
            .contiguous()
        )

    def read(self, h0: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        # CfC can return an autocast FP16/BF16 state. Reads between chunks run
        # outside autocast, so match the projection's parameter dtype here.
        h0 = h0.to(dtype=self.query_proj.weight.dtype)
        mem = torch.tanh(self.summarize(memory))                       # (B,slots,H)
        q = self.query_proj(h0).unsqueeze(1)                           # (B,1,H)
        k = self.key_proj(mem)                                         # (B,slots,H)
        attn = torch.softmax((q * k).sum(dim=-1) / self._scale, dim=-1)  # (B,slots)
        retrieved = (attn.unsqueeze(-1) * mem).sum(dim=1)              # (B,H)
        gate = torch.sigmoid(self.read_gate(torch.cat([h0, retrieved], dim=-1)))
        return h0 + gate * retrieved

    def write(self, h_final: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        raw = h_final.detach().to(memory.dtype).unsqueeze(1)           # (B,1,H)
        return torch.cat([memory[:, 1:, :], raw], dim=1)               # FIFO shift


class CompactChunkMemory(nn.Module):
    """Low-rank FIFO reads with explicit occupancy and detached raw-state writes.

    Slots retain raw states so the compression weights receive gradients at
    read time. The last channel records occupancy; empty slots contribute
    exactly zero, including at the start of a new conversation. No mutable
    memory lives on the module itself.
    """

    def __init__(self, hidden_size: int, memory_slots: int, memory_dim: int):
        super().__init__()
        if min(hidden_size, memory_slots, memory_dim) < 1:
            raise ValueError("hidden_size, memory_slots and memory_dim must be positive")
        self.hidden_size = hidden_size
        self.memory_slots = memory_slots
        self.memory_dim = min(memory_dim, hidden_size)
        dim = self.memory_dim
        self.summarize = nn.Linear(hidden_size, dim)
        self.query_proj = nn.Linear(hidden_size, dim, bias=False)
        self.key_proj = nn.Linear(dim, dim, bias=False)
        self.read_gate = nn.Linear(hidden_size + dim, dim)
        self.value_proj = nn.Linear(dim, hidden_size, bias=False)
        self._scale = dim ** -0.5
        for module in (self.summarize, self.query_proj, self.key_proj,
                       self.read_gate, self.value_proj):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        nn.init.constant_(self.read_gate.bias, -2.0)

    def init_memory(self, batch_size: int, device: torch.device) -> torch.Tensor:
        return torch.zeros(batch_size, self.memory_slots, self.hidden_size + 1,
                           device=device, dtype=self.query_proj.weight.dtype)

    def read(self, h0: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        h0 = h0.to(self.query_proj.weight.dtype)
        valid = memory[..., -1] > 0
        # Mask before projection too: invalid payloads cannot influence a read.
        raw = torch.where(valid.unsqueeze(-1), memory[..., :-1], 0).to(h0.dtype)
        summaries = torch.tanh(self.summarize(raw))
        query = self.query_proj(h0).unsqueeze(1)
        keys = self.key_proj(summaries)
        # Mirror RMSNorm/InnovationMemory: FP64 stays FP64, everything else FP32.
        compute_dtype = (
            torch.float64
            if query.dtype == torch.float64 or keys.dtype == torch.float64
            else torch.float32
        )
        scores = (query.to(compute_dtype) * keys.to(compute_dtype)).sum(-1) * self._scale
        # A finite sentinel keeps an all-empty row well defined. Re-normalizing
        # after masking yields zero weights when no slot has been written.
        weights = scores.masked_fill(~valid, torch.finfo(scores.dtype).min).softmax(-1)
        weights = weights * valid
        weights = weights / weights.sum(-1, keepdim=True).clamp_min(1e-12)
        retrieved = (weights.unsqueeze(-1).to(compute_dtype) * summaries.to(compute_dtype)).sum(1).to(h0.dtype)
        gate = torch.sigmoid(self.read_gate(torch.cat((h0, retrieved), -1)))
        return h0 + self.value_proj(gate * retrieved)

    def write(self, h_final: torch.Tensor, memory: torch.Tensor) -> torch.Tensor:
        raw = h_final.detach().to(memory.dtype).unsqueeze(1)
        valid = raw.new_ones(raw.shape[0], 1, 1)
        return torch.cat((memory[:, 1:], torch.cat((raw, valid), -1)), 1)


def chunk_memory_reset(base_model, batch_size: int, device: torch.device):
    """Fresh ChunkMemory buffer at the start of a new span — call it where hidden
    is reset. None if --memory-slots is disabled (0)."""
    if base_model.chunk_memory is None:
        return None
    return base_model.chunk_memory.init_memory(batch_size, device)


def chunk_memory_read(base_model, hidden, memory):
    """Mixes memory into the last layer's state BEFORE processing the next
    --state-carry subchunk. If hidden is not yet materialized (the very first
    subchunk of a span), takes the learnable h0 first — if chunk_memory is
    None, simply returns hidden as is."""
    if base_model.chunk_memory is None:
        return hidden
    if hidden is None:
        hidden = base_model.initial_hidden(memory.shape[0], memory.device)
    hidden = list(hidden)
    last = getattr(base_model, "recurrent_state_count", base_model.num_layers) - 1
    hidden[last] = base_model.chunk_memory.read(hidden[last], memory)
    return hidden


def chunk_memory_write(base_model, hidden, memory):
    """Store the final liquid stream after a subchunk, excluding side states."""
    if base_model.chunk_memory is None:
        return memory
    last = getattr(base_model, "recurrent_state_count", base_model.num_layers) - 1
    return base_model.chunk_memory.write(hidden[last], memory)
