"""Paired GPU bottleneck audit without changing the liquid equations.

Compare the former temporal slicing against shared unbind views. Optional CPU
operator profiles explain dispatch/allocation work; they are not GPU durations.
Use Nsight Compute hardware counters to measure SM/Tensor Core/DRAM throughput.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time
from unittest.mock import patch

import torch
import torch.nn.functional as F

from benchmark_compute import autocast, sync
import liquid_lm.model as model_module
from liquid_lm.model import LiquidLanguageModel


def sliced_time_steps(sequence, full_slice=False):
    """Reference for the pre-unbind schedule, including its backward scatters."""
    for t in range(sequence.size(1)):
        yield sequence[:, t, :] if full_slice else sequence[:, t]


def implementation(reference, full_slice=False, reference_block=None):
    context = ExitStack()
    if reference:
        context.enter_context(patch.object(
            model_module, "_time_slices", lambda x: sliced_time_steps(x, full_slice)))
        if reference_block is not None:
            import liquid_lm.layers as layers
            context.enter_context(patch.object(layers, "_LTC_ELEMENTWISE_BLOCK", reference_block))
    return context


def operator_profile(step, device):
    # CPU-only intentionally: CUDA activities can fail at CUPTI initialization.
    # Counts remain useful, but self_cpu_us must never be called kernel time.
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU],
                                record_shapes=True) as profiler:
        step()
        sync(device)
    shapes = {}
    for event in profiler.key_averages(group_by_input_shape=True):
        if event.key in {"aten::_to_copy", "aten::mm", "aten::addmm", "aten::add_", "aten::zero_"}:
            shapes.setdefault(event.key, []).append({"inputs": event.input_shapes, "count": event.count})
    return sorted([{"name": event.key, "count": event.count,
                    "self_cpu_us": event.self_cpu_time_total,
                    "shapes": shapes.get(event.key, [])}
                   for event in profiler.key_averages()],
                  key=lambda event: event["self_cpu_us"], reverse=True)


def probe_ltc_launches(hidden, batches):
    """Amortize host submission over graphs of 64 identical kernel launches.

    Registers/spills are compiler metadata. Grid/SM coverage is an upper bound,
    not achieved occupancy. These microtimings cannot establish model speedup.
    """
    import triton
    from liquid_lm.layers import _ltc_activations_kernel, _ltc_tail_kernel
    rows = []
    sms = torch.cuda.get_device_properties(0).multi_processor_count
    for batch in batches:
        state = torch.randn(batch, hidden, device="cuda")
        fused = torch.randn(batch, hidden * 2, device="cuda")
        xp, tx = torch.randn_like(state), torch.randn_like(state)
        candidate, tau_hidden, out = (torch.empty_like(state) for _ in range(3))
        raw = torch.randn(batch, hidden * 3, device="cuda")
        mix = torch.ones(3, device="cuda") / 3
        for kind in ("activations", "tail"):
            reference = None
            for block in (1024, 512, 256, 128):
                grid = triton.cdiv(batch * hidden, block)

                def launch():
                    if kind == "activations":
                        return _ltc_activations_kernel[(grid,)](
                            fused, xp, tx, candidate, tau_hidden, batch * hidden, hidden,
                            *fused.stride(), *xp.stride(), *tx.stride(), BLOCK=block, num_warps=4)
                    return _ltc_tail_kernel[(grid,)](
                        state, xp, raw, mix, out, 1., .05, batch * hidden, hidden,
                        MULTI_TAU=True, BLOCK=block, num_warps=4)

                kernel = launch()
                values = torch.stack((candidate, tau_hidden)) if kind == "activations" else out.clone()
                if reference is None:
                    reference = values.clone()
                # Tail compiler instruction selection can change the last FP32
                # bits with block size; report it rather than requiring bit equality.
                torch.testing.assert_close(values, reference, atol=2e-6, rtol=2e-5)
                error = (values - reference).abs().max().item()
                for _ in range(3):
                    launch()
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    for _ in range(64):
                        launch()
                for _ in range(4):
                    graph.replay()
                torch.cuda.synchronize()
                samples = []
                for _ in range(5):
                    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
                    start.record()
                    for _ in range(16):
                        graph.replay()
                    end.record()
                    end.synchronize()
                    samples.append(start.elapsed_time(end) * 1000 / (64 * 16))
                rows.append({"batch": batch, "hidden": hidden, "kind": kind, "block": block,
                             "ctas": grid, "sm_coverage_upper_bound": min(grid / sms, 1),
                             "registers_per_thread": kernel.n_regs, "spills": kernel.n_spills,
                             "shared_bytes": kernel.metadata.shared, "median_us": statistics.median(samples),
                             "samples_us": samples, "max_output_abs_diff_from_block1024": error})
    return rows


def probe_training_graph(args):
    """Diagnostic fixed-shape FP32 ceiling, without integration into training.

    No data copies, state carry, chunk memory, regularization, scaler, clipping, EMA or
    scheduler. Paired updates must leave the same weights and optimizer count.
    """
    torch.manual_seed(2026)
    model = LiquidLanguageModel(args.vocab_size, args.hidden_size, args.hidden_size,
                                args.layers, dropout=0, zoneout=0,
                                ffn_mult=args.ffn_mult, recurrent_passes=args.recurrent_passes).cuda()
    model.set_sequence_batching(args.sequence_batching)
    models = [model, copy.deepcopy(model)]
    for current in models:
        if current.set_kernel(args.kernel) != args.kernel:
            raise RuntimeError("Requested backend is unavailable")
    tokens = torch.randint(args.vocab_size, (args.batch_size, args.seq_len), device="cuda")
    targets = torch.randint(args.vocab_size, tokens.shape, device="cuda")
    optimizers = [torch.optim.AdamW(m.parameters(), lr=.001, fused=True, capturable=True) for m in models]

    def step(index):
        optimizers[index].zero_grad(set_to_none=True)
        logits, _ = models[index](tokens)
        loss = F.cross_entropy(logits.flatten(0, 1), targets.flatten())
        loss.backward()
        optimizers[index].step()
        return loss.detach()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(3):
            for index in (0, 1):
                step(index)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    optimizers[1].zero_grad(set_to_none=True)
    start = time.perf_counter()
    with torch.cuda.graph(graph):
        graph_loss = step(1)
    torch.cuda.synchronize()
    capture_ms = (time.perf_counter() - start) * 1000
    for _ in range(3):
        step(0)
        graph.replay()
    torch.cuda.synchronize()
    pairs = []
    for iteration in range(args.pairs):
        row = {}
        for index in ((0, 1) if iteration % 2 == 0 else (1, 0)):
            torch.cuda.synchronize()
            start = time.perf_counter()
            if index == 0:
                eager_loss = step(0)
            else:
                graph.replay()
            torch.cuda.synchronize()
            row["eager_ms" if index == 0 else "graph_ms"] = (time.perf_counter() - start) * 1000
        torch.testing.assert_close(eager_loss, graph_loss, rtol=1e-5, atol=1e-6)
        row["speedup"] = row["eager_ms"] / row["graph_ms"]
        pairs.append(row)
    max_error = 0.0
    for p, q in zip(models[0].parameters(), models[1].parameters()):
        torch.testing.assert_close(p, q, rtol=1e-5, atol=1e-6)
        max_error = max(max_error, (p - q).abs().max().item())
    expected_updates = 6 + args.pairs
    for optimizer in optimizers:
        steps = [int(s["step"].item()) for s in optimizer.state.values()]
        if set(steps) != {expected_updates}:
            raise RuntimeError("Captured optimizer update count differs from eager")
    return {"scope": "fixed-shape FP32 forward/CE/backward/fused AdamW; same inputs every step",
            "excluded_features": "data copies, state carry, chunk memory, regularization, scaler, clipping, EMA, scheduler",
            "runtime_integration": False, "capture_ms": capture_ms, "pairs": pairs,
            "eager_median_ms": statistics.median(p["eager_ms"] for p in pairs),
            "graph_median_ms": statistics.median(p["graph_ms"] for p in pairs),
            "median_paired_speedup": statistics.median(p["speedup"] for p in pairs),
            "max_final_parameter_abs_diff": max_error, "updates_per_model": expected_updates}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    parser.add_argument("--kernel", choices=("torch", "triton"), default="triton")
    parser.add_argument("--precisions", nargs="+", choices=("fp32", "bf16", "fp16"), default=["fp32"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--hidden-size", type=int, default=384)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--recurrent-passes", type=int, default=1)
    parser.add_argument("--sequence-batching", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--regularized", action="store_true")
    parser.add_argument("--checkpoint", action="store_true")
    parser.add_argument("--ffn-mult", type=float, default=0)
    parser.add_argument("--pairs", type=int, default=9)
    parser.add_argument("--warmup", type=int, default=4)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--probe-launches", action="store_true")
    parser.add_argument("--probe-training-graph", action="store_true",
                        help="Diagnostic fixed-shape FP32 graph; not a training backend")
    parser.add_argument("--identical-control", action="store_true")
    parser.add_argument("--reference-block", type=int, choices=(128, 256, 512, 1024))
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.batch_size, args.seq_len, args.hidden_size, args.vocab_size,
           args.layers, args.recurrent_passes, args.pairs) < 1 or args.warmup < 0:
        parser.error("dimensions/pairs must be positive; warmup must be nonnegative")
    if args.device == "cpu" and args.kernel != "torch":
        parser.error("CPU requires --kernel torch")
    if args.ffn_mult < 0:
        parser.error("ffn-mult must be nonnegative")
    if args.probe_launches and (args.device != "cuda" or args.kernel != "triton"):
        parser.error("probe-launches requires CUDA/Triton")
    if args.probe_training_graph and (args.device != "cuda" or args.regularized or args.checkpoint):
        parser.error("probe-training-graph requires CUDA without regularized/checkpoint flags")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    result = {"started_utc": datetime.now(timezone.utc).isoformat(),
              "python": sys.executable, "torch": str(torch.__version__),
              "cuda_build": torch.version.cuda,
              "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "scope": "warm forward + CE + backward + fused AdamW on CUDA; synchronized wall time",
              "excludes": "JIT, model setup, data loading, clipping, EMA, evaluation, checkpoints",
              "hardware_counters": "not collected; operator counts and launch grids are not achieved utilization",
              "cases": []}
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        result["gpu"] = {"name": props.name, "sms": props.multi_processor_count,
                         "vram_bytes": props.total_memory, "compute_capability": [props.major, props.minor]}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

    if args.probe_launches:
        result["launch_probe"] = probe_ltc_launches(args.hidden_size, (1, 16, 64, 128))
        save()
    if args.probe_training_graph:
        result["training_graph_probe"] = probe_training_graph(args)
        save()

    for precision in args.precisions:
        torch.manual_seed(2026)
        before = LiquidLanguageModel(
            args.vocab_size, args.hidden_size, args.hidden_size, args.layers,
            dropout=0.05 if args.regularized else 0,
            zoneout=0.1 if args.regularized else 0, ffn_mult=args.ffn_mult,
            use_checkpoint=args.checkpoint, recurrent_passes=args.recurrent_passes).to(device)
        before.set_sequence_batching(args.sequence_batching)
        models = [before, copy.deepcopy(before)]
        for model in models:
            if model.set_kernel(args.kernel) != args.kernel:
                raise RuntimeError("Requested backend is unavailable")
        # Private _can_batch_sequence is acceptable here: this benchmark must
        # reproduce the exact production sequence-batching decision to select
        # the reference slicing; there is no public equivalent. The decision
        # is also recorded via row["sequence_path"] below.
        full_slice = not before._can_batch_sequence(args.seq_len)
        generator = torch.Generator().manual_seed(789)
        tokens = torch.randint(args.vocab_size, (args.batch_size, args.seq_len), generator=generator).to(device)
        targets = torch.randint(args.vocab_size, tokens.shape, generator=generator).to(device)

        def selected(index):
            return implementation(index == 0 and not args.identical_control,
                                  full_slice, args.reference_block)

        values = []
        for index, model in enumerate(models):
            model.zero_grad(set_to_none=True)
            torch.manual_seed(420)
            with selected(index):
                with autocast(device, precision):
                    logits, hidden = model(tokens)
                    loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
                loss.backward()
            values.append((logits.detach().clone(), [h.detach().clone() for h in hidden],
                           {name: p.grad.detach().clone() for name, p in model.named_parameters()}))
        atol, rtol = {"fp32": (2e-6, 2e-4), "bf16": (2e-4, 2e-2), "fp16": (2e-5, 3e-3)}[precision]
        torch.testing.assert_close(values[0][0], values[1][0], atol=0, rtol=0)
        for a, b in zip(values[0][1], values[1][1]):
            torch.testing.assert_close(a, b, atol=0, rtol=0)
        max_grad = 0.0
        for name, a in values[0][2].items():
            b = values[1][2][name]
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise RuntimeError(f"Nonfinite gradient: {name}")
            torch.testing.assert_close(a, b, atol=atol, rtol=rtol, msg=name)
            max_grad = max(max_grad, (a.float() - b.float()).abs().max().item())
        row = {"precision": precision, "sequence_path": not full_slice,
               "parameters": sum(p.numel() for p in before.parameters()),
               "parity": {"logits_and_states_exact": True, "max_gradient_abs_diff": max_grad,
                          "gradient_atol": atol, "gradient_rtol": rtol}, "pairs": []}
        result["cases"].append(row)
        del values
        optimizers = [torch.optim.AdamW(m.parameters(), lr=0.001, fused=device.type == "cuda") for m in models]
        scalers = [torch.amp.GradScaler(device.type, enabled=precision == "fp16", init_scale=1024) for _ in models]

        def step(index):
            optimizer, scaler = optimizers[index], scalers[index]
            optimizer.zero_grad(set_to_none=True)
            with autocast(device, precision):
                logits, _ = models[index](tokens)
                loss = F.cross_entropy(logits.float().flatten(0, 1), targets.flatten())
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            return loss.detach()

        for iteration in range(args.warmup):
            for index in (0, 1):
                torch.manual_seed(1000 + iteration)
                with selected(index):
                    step(index)
        for iteration in range(args.pairs):
            pair = {}
            for index in ((0, 1) if iteration % 2 == 0 else (1, 0)):
                torch.manual_seed(2000 + iteration)
                with selected(index):
                    sync(device)
                    start = time.perf_counter()
                    loss = step(index)
                    sync(device)
                    elapsed = (time.perf_counter() - start) * 1000
                if not torch.isfinite(loss):
                    raise RuntimeError("Nonfinite loss")
                pair["before_ms" if index == 0 else "after_ms"] = elapsed
            pair["speedup"] = pair["before_ms"] / pair["after_ms"]
            row["pairs"].append(pair)
        expected = args.warmup + args.pairs
        for model, optimizer in zip(models, optimizers):
            steps = [int(s["step"].item()) for s in optimizer.state.values() if "step" in s]
            if not steps or min(steps) != expected or max(steps) != expected:
                raise RuntimeError("Optimizer skipped an update")
            if not all(torch.isfinite(p).all() for p in model.parameters()):
                raise RuntimeError("Nonfinite parameter")
        row.update(optimizer_updates_per_model=expected,
                   before_median_ms=statistics.median(p["before_ms"] for p in row["pairs"]),
                   after_median_ms=statistics.median(p["after_ms"] for p in row["pairs"]),
                   median_paired_speedup=statistics.median(p["speedup"] for p in row["pairs"]),
                   faster_pairs=sum(p["speedup"] > 1 for p in row["pairs"]))
        row["before_tokens_per_second"] = args.batch_size * args.seq_len * 1000 / row["before_median_ms"]
        row["after_tokens_per_second"] = args.batch_size * args.seq_len * 1000 / row["after_median_ms"]
        row["peak_additional_live_cuda_bytes"] = []
        row["diagnostic_updates_per_model"] = int(device.type == "cuda") + int(args.profile)
        for index in (0, 1):
            models[index].zero_grad(set_to_none=True)
            if device.type == "cuda":
                sync(device)
                baseline = torch.cuda.memory_allocated(device)
                torch.cuda.reset_peak_memory_stats(device)
                with selected(index):
                    step(index)
                sync(device)
                row["peak_additional_live_cuda_bytes"].append(torch.cuda.max_memory_allocated(device) - baseline)
            if args.profile:
                with selected(index):
                    row["before_operators" if index == 0 else "after_operators"] = operator_profile(lambda: step(index), device)
        save()
        print(f"{precision}: {row['before_median_ms']:.2f} -> {row['after_median_ms']:.2f} ms; "
              f"paired {row['median_paired_speedup']:.3f}x; {row['faster_pairs']}/{args.pairs} faster", flush=True)
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save()


if __name__ == "__main__":
    main()
