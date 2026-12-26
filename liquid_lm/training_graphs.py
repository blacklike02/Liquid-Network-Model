"""Opt-in CUDA graphs for the model's first-order training forward/backward.

Loss, scaling, optimizer updates and TBPTT/memory boundaries stay eager. Each
forward must finish backward before another forward reuses its static buffers.
"""
from __future__ import annotations

from collections import OrderedDict
import gc
import time
import warnings
import weakref

import torch
from torch import nn

from .cuda_graphs import cuda_amp_settings, cuda_backend_flags, cuda_precision_settings


class _TrainingChunk(nn.Module):
    def __init__(self, model, amp_dtype):
        super().__init__()
        # Weak ownership: make_graphed_callables retains this wrapper (and its
        # autograd closure) inside the cached entry, so a strong reference
        # here would keep the model alive after the registry drops it.
        self._model = weakref.ref(model)
        self.amp_dtype = amp_dtype

    @property
    def model(self):
        resolved = self._model()
        if resolved is None:
            raise RuntimeError("The training model was released")
        return resolved

    def parameters(self, recurse=True):
        # make_graphed_callables snapshots wrapper.parameters() as the
        # autograd input surface for param gradients. Delegate to the
        # weakly-held model so capture sees the real leaves without the
        # cached entry strongly retaining the model module.
        return self.model.parameters(recurse=recurse)

    def buffers(self, recurse=True):
        return self.model.buffers(recurse=recurse)

    def forward(self, tokens, *hidden):
        # Own a fresh cache for every warmup/capture. Sharing native leaf-weight
        # casts WITHIN this forward preserves AMP gradient accumulation rounding.
        # No cast from warmup or a previous optimizer update can enter the graph.
        torch.clear_autocast_cache()
        try:
            with torch.autocast("cuda", dtype=self.amp_dtype or torch.float16,
                                enabled=self.amp_dtype is not None, cache_enabled=True):
                logits, updated = self.model(tokens, hidden=list(hidden) if hidden else None)
            # TBPTT carries these values after backward with no cross-chunk
            # gradient. Exclude them from the captured backward's output surface
            # so extra zero-gradient paths do not change accumulation order.
            return (logits, *(state.detach() for state in updated))
        finally:
            torch.clear_autocast_cache()


def _layout(tensor):
    return tuple(tensor.shape), tensor.dtype, tensor.device, tensor.requires_grad


def _model_signature(model):
    # Parameter values may change every optimizer step: all weight packing and
    # casts are captured operations. Rebuild only when their storage/semantics
    # change, rather than invalidating on ordinary in-place weight updates.
    tensors = tuple((id(p), p.data_ptr(), tuple(p.shape), tuple(p.stride()), p.dtype,
                     p.device, p.requires_grad) for p in (*model.parameters(), *model.buffers()))
    settings = ("eps", "min_tau", "multi_tau", "gate_mode", "kernel", "p", "zoneout",
                "padding", "stride", "dilation", "groups", "padding_mode", "approximate",
                "_conv_left_pad", "_do_residual", "recurrent_state_count", "chunk_scan")
    modules = tuple((id(m), id(getattr(m.forward, "__func__", m.forward)), m.training,
                     tuple((name, getattr(m, name)) for name in settings if hasattr(m, name)))
                    for m in model.modules())
    chunk_fns = tuple(id(fn) for fn in getattr(model, "_chunk_scan_fns", ()) if fn is not None)
    return (tensors, modules, model._kernel, model._sequence_batching, id(model._step_fn), chunk_fns,
            cuda_precision_settings(), cuda_backend_flags(), torch.backends.cudnn.enabled,
            torch.backends.cudnn.benchmark, torch.backends.cudnn.deterministic,
            torch.are_deterministic_algorithms_enabled())


class TrainingCudaGraphs:
    """A bounded, single-threaded cache of autograd-aware chunk graph pairs.

    This runner is owned by the training loop, not saved on the model. It never
    owns an optimizer or scaler. Failed capture restores RNG/stream and falls
    back before executing a real forward; replay failures propagate.
    """
    def __init__(self, model, amp_dtype=None, max_entries=2):
        if model._has_compiled_chunk_scan():
            raise ValueError("Training CUDA graphs cannot combine with a compiled chunk scan")
        if next(model.parameters()).device.type != "cuda":
            raise ValueError("Training CUDA graphs require a CUDA model")
        if (not hasattr(torch.cuda, "make_graphed_callables")
                or not hasattr(torch.Tensor, "register_post_accumulate_grad_hook")):
            raise ValueError("Training CUDA graphs require autograd-aware CUDA graphs and post-accumulation hooks")
        generator = torch.cuda.default_generators[next(model.parameters()).device.index]
        if not all(hasattr(generator, name) for name in ("clone_state", "graphsafe_set_state")):
            raise ValueError("Training CUDA graphs require graph-safe CUDA RNG APIs")
        if model.use_checkpoint or model._step_fn is not None:
            raise ValueError("Training CUDA graphs cannot combine with checkpointing or a compiled step")
        if amp_dtype not in (None, torch.bfloat16, torch.float16):
            raise ValueError("Training CUDA graphs support FP32, BF16 and FP16")
        if max_entries < 1:
            raise ValueError("max_entries must be positive")
        self._model = weakref.ref(model)
        self.amp_dtype = amp_dtype
        self.max_entries = max_entries
        self._entries = OrderedDict()
        self._signature = None
        self._grad_handles = []
        self._owned_grads = {}
        self.captures = 0
        self.replays = 0
        self.capture_ms = 0.0
        self.disabled_reason = None

    def close(self):
        """Release captured graphs and hooks; the runner stays reusable.

        Resetting ``disabled_reason``/``_signature`` means a later call
        re-attempts capture instead of staying permanently eager with no
        explanation. Counters are kept as lifetime diagnostics.
        """
        for handle in self._grad_handles:
            handle.remove()
        self._grad_handles.clear()
        self._owned_grads.clear()
        self._entries.clear()
        self._signature = None
        self.disabled_reason = None
        # make_graphed_callables creates a wrapper/forward closure cycle.
        gc.collect()

    @torch.no_grad()
    def _protect_accumulated_grad(self, parameter):
        # AccumulateGrad can adopt a returned graph gradient's storage when
        # .grad is None. A later replay would overwrite that accumulation.
        # Give each new accumulation buffer independent storage once; later
        # chunks add to it normally. autograd.grad during capture does not run
        # post-accumulation hooks, so these clones stay outside the graph.
        grad = parameter.grad
        owned = self._owned_grads.get(id(parameter))
        if grad is not None and (owned is None or owned() is not grad):
            parameter.grad = grad.clone(memory_format=torch.preserve_format)
            self._owned_grads[id(parameter)] = weakref.ref(parameter.grad)

    def _install_grad_hooks(self, model):
        for handle in self._grad_handles:
            handle.remove()
        self._grad_handles = [p.register_post_accumulate_grad_hook(self._protect_accumulated_grad)
                              for p in model.parameters() if p.requires_grad]
        self._owned_grads.clear()

    def _capture(self, model, inputs):
        device = inputs[0].device
        current = torch.cuda.current_stream(device)
        generator = torch.cuda.default_generators[device.index]
        backup_generator = generator.clone_state()
        cpu_rng = torch.get_rng_state()
        cuda_rng = torch.cuda.get_rng_state(device)
        samples = tuple(t.detach().clone().requires_grad_(t.requires_grad) for t in inputs)
        wrapper = _TrainingChunk(model, self.amp_dtype)
        start = time.perf_counter()
        succeeded = False
        try:
            with torch.cuda.device(device):
                result = torch.cuda.make_graphed_callables(wrapper, samples, allow_unused_input=True)
            succeeded = True
            return result
        finally:
            # A failed graph context can leave a different stream selected and
            # its generator state marked as capturing. The independent backup
            # restores a valid generator even in that case. Existing entries
            # must then be released because they refer to the old RNG state.
            torch.cuda.set_stream(current)
            torch.set_rng_state(cpu_rng)
            if succeeded:
                torch.cuda.set_rng_state(cuda_rng, device)
            else:
                generator.graphsafe_set_state(backup_generator)
                self._entries.clear()
                torch.clear_autocast_cache()
                # CUDA can report the invalidated capture once more on the
                # first subsequent launch. Consume that error with a scratch
                # copy, before an eager forward can have any logical effect.
                try:
                    inputs[0].clone()
                except RuntimeError as cleanup_error:
                    if "capture" not in str(cleanup_error).lower():
                        raise
                    inputs[0].clone()
            self.capture_ms += (time.perf_counter() - start) * 1000

    def __call__(self, tokens, hidden=None):
        model = self._model()
        if model is None:
            raise RuntimeError("The training model was released")
        if not model.training or not torch.is_grad_enabled():
            raise ValueError("Training CUDA graphs require train mode and enabled gradients")
        if cuda_amp_settings()[0]:
            raise ValueError("Call the training graph runner outside an autocast context")
        if model.use_checkpoint or model._step_fn is not None:
            raise ValueError("Training CUDA graphs cannot combine with checkpointing or a compiled step")
        if model._has_compiled_chunk_scan():
            raise ValueError("Training CUDA graphs cannot combine with a compiled chunk scan")
        inputs = (tokens, *(hidden or ()))
        if tokens.device.type != "cuda" or tokens.device != next(model.parameters()).device:
            raise ValueError("Training graph inputs must be on the model's CUDA device")
        if any(t.device != tokens.device for t in inputs):
            raise ValueError("Training graph inputs must share one CUDA device")
        hooks_module = torch.nn.modules.module
        if (any(m._forward_hooks or m._forward_pre_hooks or m._backward_hooks or m._backward_pre_hooks
                for m in model.modules())
                or getattr(hooks_module, "_global_forward_hooks", None)
                or getattr(hooks_module, "_global_forward_pre_hooks", None)
                or getattr(hooks_module, "_global_backward_hooks", None)
                or getattr(hooks_module, "_global_backward_pre_hooks", None)):
            raise ValueError("Training CUDA graphs require modules without hooks")
        if any(p._backward_hooks for p in model.parameters()):
            raise ValueError("Training CUDA graphs require parameters without gradient hooks")
        signature = self.amp_dtype, _model_signature(model)
        if signature != self._signature:
            self._entries.clear()
            self._install_grad_hooks(model)
            self._signature = signature
        key = tuple(_layout(t) for t in inputs)
        if self.disabled_reason is None and key not in self._entries:
            # Evict before capture so a new variant does not add a third pool.
            if len(self._entries) >= self.max_entries:
                self._entries.popitem(last=False)
                gc.collect()
            try:
                entry = self._capture(model, inputs)
            except (KeyboardInterrupt, SystemExit):
                raise
            except Exception as exc:
                self.disabled_reason = str(exc)
                warnings.warn(f"Training CUDA graph capture failed; using eager: {exc}", RuntimeWarning)
            else:
                self._entries[key] = entry
                self.captures += 1
        if self.disabled_reason is not None:
            with torch.autocast("cuda", dtype=self.amp_dtype or torch.float16,
                                enabled=self.amp_dtype is not None):
                return model(tokens, hidden=hidden)
        entry = self._entries[key]
        self._entries.move_to_end(key)
        # Keep replay outside the capture exception handler. A failed replay
        # must never be retried as if it had not consumed RNG/device work.
        result = entry(*inputs)
        self.replays += 1
        # Memory reads in the NEXT chunk save these values for their parameter
        # gradients. Reusing this graph must not overwrite that saved history.
        # Only the small carried states need copies; vocabulary logits are
        # consumed by the current loss/backward before the next forward.
        return result[0], [state.detach().clone() for state in result[1:]]

    def stats(self):
        return {"captures": self.captures, "replays": self.replays,
                "cached_pairs": len(self._entries), "capture_ms": self.capture_ms,
                "disabled_reason": self.disabled_reason}
