"""Paired model-training graph timings with TBPTT, masks, AMP, clipping and EMA.

Synthetic resident batches; no corpus loading, evaluation or checkpoint I/O.
Cold execution includes capture/warmup. Warm samples include input copies,
memory boundaries, forward, CE, backward, normalization, optimizer and EMA.
"""
from __future__ import annotations

import argparse
import copy
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time

import torch

from liquid_lm.layers import chunk_memory_read, chunk_memory_reset, chunk_memory_write
from liquid_lm.model import LiquidLanguageModel, detach_hidden
from liquid_lm.training import (EMA, autocast_context, grad_scaler_step_succeeded,
                                masked_cross_entropy, normalize_gradients_by_valid_tokens)
from liquid_lm.training_graphs import TrainingCudaGraphs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", choices=("torch", "triton"), default="triton")
    parser.add_argument("--precisions", nargs="+", choices=("fp32", "bf16", "fp16"), default=["fp32", "bf16", "fp16"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--state-carry", type=int, default=2)
    parser.add_argument("--grad-accumulation", type=int, default=2)
    parser.add_argument("--hidden-size", type=int, default=384)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--memory-slots", type=int, default=3)
    parser.add_argument("--memory-dim", type=int, default=64)
    parser.add_argument("--ffn-mult", type=float, default=0)
    parser.add_argument("--recurrent-passes", type=int, default=1)
    parser.add_argument("--chunk-scan", type=int, default=1)
    parser.add_argument("--regularized", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--sequence-batching", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--identical-control", action="store_true")
    parser.add_argument("--pairs", type=int, default=9)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    if min(args.batch_size, args.seq_len, args.state_carry, args.grad_accumulation,
           args.hidden_size, args.layers, args.vocab_size, args.recurrent_passes,
           args.chunk_scan, args.pairs) < 1:
        parser.error("dimensions and measured pairs must be positive")
    if min(args.warmup, args.memory_slots, args.memory_dim, args.ffn_mult) < 0:
        parser.error("warmup, memory dimensions and ffn-mult must be nonnegative")
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass  # interop pool already started; best-effort single thread
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    result = {"started_utc": datetime.now(timezone.utc).isoformat(), "python": sys.executable,
              "torch": str(torch.__version__), "cuda": torch.version.cuda,
              "gpu": torch.cuda.get_device_name(device),
              "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
              "scope": "resident changing inputs, memory reads/writes, forward/CE/backward, AMP/scaler, gradient accumulation, valid-token normalization, clipping, fused AdamW, scheduler and EMA",
              "excludes": "data loading/transfers, evaluation and checkpoint I/O; cold_ms_incl_snapshots includes first-step capture/warmup plus output/state/gradient snapshot clones",
              "cases": []}
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

    for precision in args.precisions:
        dtype = {"fp32": None, "bf16": torch.bfloat16, "fp16": torch.float16}[precision]
        torch.manual_seed(2026)
        native = LiquidLanguageModel(
            args.vocab_size, args.hidden_size, args.hidden_size, args.layers,
            dropout=.05 if args.regularized else 0, zoneout=.1 if args.regularized else 0,
            memory_slots=args.memory_slots, memory_dim=args.memory_dim, ffn_mult=args.ffn_mult,
            recurrent_passes=args.recurrent_passes, chunk_scan=args.chunk_scan).to(device)
        native.set_sequence_batching(args.sequence_batching)
        if native.set_kernel(args.kernel) != args.kernel:
            raise RuntimeError("Requested kernel is unavailable")
        models = [native, copy.deepcopy(native)]
        runners = [TrainingCudaGraphs(m, dtype) if i == 1 or args.identical_control else None
                   for i, m in enumerate(models)]
        optimizers = [torch.optim.AdamW(m.parameters(), lr=.001, fused=True) for m in models]
        schedulers = [torch.optim.lr_scheduler.LambdaLR(o, lambda i: 1 / (1 + .01 * i)) for o in optimizers]
        scalers = [torch.amp.GradScaler("cuda", init_scale=1024, enabled=precision == "fp16") for _ in models]
        emas = [EMA(m) for m in models]
        generator = torch.Generator().manual_seed(789)
        shape = (3, args.grad_accumulation, args.batch_size, args.seq_len * args.state_carry)
        tokens = torch.randint(args.vocab_size, shape, generator=generator).to(device)
        targets = torch.randint(args.vocab_size, shape, generator=generator).to(device)
        targets[..., ::7] = -100
        max_tokens = args.batch_size * args.seq_len * args.state_carry * args.grad_accumulation

        def step(index, batch, record=False):
            model, runner = models[index], runners[index]
            optimizer, scaler = optimizers[index], scalers[index]
            optimizer.zero_grad(set_to_none=True)
            valid = torch.zeros((), dtype=torch.long, device=device)
            total = torch.zeros((), device=device)
            captured = []
            for span in range(args.grad_accumulation):
                xs, ys = tokens[batch, span], targets[batch, span]
                valid += (ys != -100).sum()
                hidden = None
                memory = chunk_memory_reset(model, args.batch_size, device)
                for k in range(args.state_carry):
                    x, y = xs[:, k * args.seq_len:(k + 1) * args.seq_len], ys[:, k * args.seq_len:(k + 1) * args.seq_len]
                    hidden = chunk_memory_read(model, hidden, memory)
                    graphed = runner(x, hidden) if runner is not None else None
                    with autocast_context(device, dtype):
                        logits, hidden = model(x, hidden) if graphed is None else graphed
                        del graphed
                        _, summed, _ = masked_cross_entropy(logits.flatten(0, 1), y.flatten())
                        loss = summed / max_tokens
                    scaler.scale(loss).backward()
                    total += summed.detach()
                    if record:
                        captured.append(logits.detach().clone())
                        captured.extend(h.detach().clone() for h in hidden)
                    if k + 1 < args.state_carry:
                        memory = chunk_memory_write(model, hidden, memory).detach() if memory is not None else None
                    hidden = detach_hidden(hidden)
                    del logits, summed, loss
            scaler.unscale_(optimizer)
            normalize_gradients_by_valid_tokens(model, max_tokens, int(valid.item()))
            if record:
                captured.extend(p.grad.clone() for p in model.parameters() if p.grad is not None)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1, error_if_nonfinite=precision != "fp16")
            if precision == "fp16":
                if not grad_scaler_step_succeeded(optimizer, scaler):
                    raise RuntimeError("Measured update overflowed")
            else:
                optimizer.step()
            schedulers[index].step()
            emas[index].update(model)
            return total.detach(), captured

        row = {"precision": precision, "parameters": sum(p.numel() for p in native.parameters()),
               "cold_ms": [], "cold_ms_incl_snapshots": [], "pairs": []}
        result["cases"].append(row)
        snapshots = []
        try:
            for index in (0, 1):
                torch.manual_seed(420)
                torch.cuda.synchronize()
                start = time.perf_counter()
                _, recorded = step(index, 0, record=True)
                torch.cuda.synchronize()
                cold_ms = (time.perf_counter() - start) * 1000
                row["cold_ms"].append(cold_ms)
                row["cold_ms_incl_snapshots"].append(cold_ms)
                snapshots.append(recorded)
            max_diff = 0.0
            for a, b in zip(*snapshots):
                torch.testing.assert_close(a, b, atol=2e-6, rtol=2e-4)
                max_diff = max(max_diff, (a.float() - b.float()).abs().max().item())
            row["initial_max_output_state_gradient_abs_diff"] = max_diff
            del snapshots
            for iteration in range(args.warmup):
                for index in (0, 1):
                    torch.manual_seed(1000 + iteration)
                    step(index, iteration % 3)
            for iteration in range(args.pairs):
                pair, losses, rngs = {}, {}, {}
                for index in ((0, 1) if iteration % 2 == 0 else (1, 0)):
                    torch.manual_seed(2000 + iteration)
                    torch.cuda.synchronize()
                    start = time.perf_counter()
                    losses[index], _ = step(index, iteration % 3)
                    torch.cuda.synchronize()
                    pair["before_ms" if index == 0 else "after_ms"] = (time.perf_counter() - start) * 1000
                    rngs[index] = torch.cuda.get_rng_state()
                torch.testing.assert_close(losses[0], losses[1], atol=2e-5, rtol=2e-5)
                if not torch.equal(rngs[0], rngs[1]):
                    raise RuntimeError("Training RNG diverged")
                pair["speedup"] = pair["before_ms"] / pair["after_ms"]
                row["pairs"].append(pair)
            max_param = 0.0
            for p, q in zip(models[0].parameters(), models[1].parameters()):
                torch.testing.assert_close(p, q, atol=2e-6, rtol=2e-4)
                max_param = max(max_param, (p - q).abs().max().item())
            expected = 1 + args.warmup + args.pairs
            for optimizer in optimizers:
                if {int(s["step"].item()) for s in optimizer.state.values()} != {expected}:
                    raise RuntimeError("Optimizer update counts differ")
            row.update(before_median_ms=statistics.median(p["before_ms"] for p in row["pairs"]),
                       after_median_ms=statistics.median(p["after_ms"] for p in row["pairs"]),
                       median_paired_speedup=statistics.median(p["speedup"] for p in row["pairs"]),
                       max_final_parameter_abs_diff=max_param, optimizer_updates_per_model=expected,
                       faster_pairs=sum(p["speedup"] > 1 for p in row["pairs"]),
                       graph_stats=[r.stats() if r is not None else None for r in runners])
            for runner in runners:
                if runner is not None and runner.disabled_reason is not None:
                    raise RuntimeError("Timing rejected: requested graph backend fell back")
            row["after_tokens_per_second"] = max_tokens * 1000 / row["after_median_ms"]
            segments = torch.cuda.memory_snapshot()
            graph_segments = [s for s in segments if tuple(s.get("segment_pool_id", (0, 0))) != (0, 0)]
            row["graph_private_pool_reserved_bytes"] = (
                sum(s["total_size"] for s in graph_segments)
                if all("segment_pool_id" in s for s in segments) else None)
            row["all_models_live_cuda_bytes"] = torch.cuda.memory_allocated(device)
            row["all_models_reserved_cuda_bytes"] = torch.cuda.memory_reserved(device)
            row["memory_scope"] = "both models/optimizers/EMA resident; private-pool bytes cover all cached training graphs, not a native-versus-graph peak difference"
            save()
            print(f"{precision}: {row['before_median_ms']:.2f} -> {row['after_median_ms']:.2f} ms; "
                  f"paired {row['median_paired_speedup']:.3f}x; parameter error {max_param:.3g}", flush=True)
        finally:
            for runner in runners:
                if runner is not None:
                    runner.close()
    result["finished_utc"] = datetime.now(timezone.utc).isoformat()
    save()


if __name__ == "__main__":
    main()
