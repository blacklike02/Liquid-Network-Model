"""Bounded batch-size/gradient-accumulation benchmark for chunk-frozen training.

The effective token budget per optimizer update is held constant: 4096 tokens
at the default ``--seq-len 64``, otherwise ``64 * seq_len``. Each case uses
independent resident synthetic inputs and the same initial weights. Cases are
interleaved in paired order; cold capture/compilation is reported separately.
No corpus loading, evaluation, checkpoint I/O, EMA, KD, TBPTT carry, or long
training run. Primary cases use training CUDA graphs; ``--eager-control`` adds
an eager arm with the same B=16/A=4 token budget for a backend comparison.

Example:
    python benchmark_training_batch.py --eager-control --output runs/training_batch.json
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import statistics
import sys
import time

import torch
import torch.nn.functional as F

from liquid_lm.model import LiquidLanguageModel
from liquid_lm.training_graphs import TrainingCudaGraphs


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--hidden-size", type=int, default=384)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--vocab-size", type=int, default=1024)
    parser.add_argument("--seq-len", type=int, default=64)
    parser.add_argument("--chunk-scan", type=int, default=16)
    parser.add_argument("--pairs", type=int, default=3)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--eager-control", action="store_true")
    args = parser.parse_args()
    if min(args.hidden_size, args.layers, args.vocab_size, args.seq_len,
           args.chunk_scan, args.pairs) < 1 or args.warmup < 0:
        parser.error("dimensions and pairs must be positive; warmup must be nonnegative")
    if not torch.cuda.is_available():
        parser.error("CUDA is required")
    return args


def main():
    args = parse_args()
    torch.set_num_threads(1)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    device = torch.device("cuda:0")
    # Every B/A configuration keeps 64 * seq_len tokens/update.
    configurations = [(16, 4, "graph"), (32, 2, "graph"), (64, 1, "graph")]
    if args.eager_control:
        configurations.append((16, 4, "eager"))
    result = {
        "started_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.executable,
        "torch": str(torch.__version__), "cuda": torch.version.cuda,
        "gpu": torch.cuda.get_device_name(device),
        "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "scope": "resident synthetic inputs; forward + summed CE + backward + grad clipping + AdamW; warm paired steps; no data/eval/checkpoint/EMA/KD/TBPTT carry",
        "backend_scope": "primary cases use TrainingCudaGraphs capture/replay; optional eager control uses native eager forward",
        "token_budget_note": (
            f"B * grad_accumulation * seq_len = {64 * args.seq_len} for every case, "
            "including the optional eager control (4096 at default seq_len=64)"
        ),
        "cases": [],
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)

    def save():
        args.output.write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")

    models = {}
    runners = {}
    optimizers = {}
    inputs = {}
    tokens_per_update = {}
    try:
        for batch_size, accumulation, backend in configurations:
            key = (batch_size, accumulation, backend)
            torch.manual_seed(2026)
            model = LiquidLanguageModel(
                args.vocab_size, args.hidden_size, args.hidden_size, args.layers,
                dropout=0, zoneout=0, memory_slots=0, ffn_mult=0,
                chunk_scan=args.chunk_scan,
            ).to(device).train()
            runner = TrainingCudaGraphs(model, amp_dtype=None) if backend == "graph" else None
            optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, fused=True)
            generator = torch.Generator().manual_seed(789 + batch_size * 10 + accumulation)
            tokens = torch.randint(args.vocab_size, (accumulation, batch_size, args.seq_len),
                                   generator=generator).to(device)
            targets = torch.randint(args.vocab_size, tokens.shape, generator=generator).to(device)
            models[key] = model
            runners[key] = runner
            optimizers[key] = optimizer
            inputs[key] = (tokens, targets)
            tokens_per_update[key] = batch_size * accumulation * args.seq_len

        def step(key):
            batch_size, accumulation, backend = key
            model, optimizer = models[key], optimizers[key]
            runner = runners[key]
            tokens, targets = inputs[key]
            optimizer.zero_grad(set_to_none=True)
            total_tokens = tokens_per_update[key]
            total_loss = torch.zeros((), device=device)
            for span in range(accumulation):
                if runner is None:
                    logits, _ = model(tokens[span])
                else:
                    logits, _ = runner(tokens[span])
                summed = F.cross_entropy(
                    logits.reshape(-1, args.vocab_size), targets[span].reshape(-1),
                    reduction="sum",
                )
                (summed / total_tokens).backward()
                total_loss += summed.detach()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            return total_loss

        # Cold capture and warmup are outside warm timings. Reject fallback before
        # any timing samples can be mistaken for graph results.
        for key in configurations:
            torch.cuda.synchronize()
            start = time.perf_counter()
            step(key)
            torch.cuda.synchronize()
            cold_ms = (time.perf_counter() - start) * 1000
            runner = runners[key]
            if runner is not None and runner.disabled_reason is not None:
                raise RuntimeError(f"Graph fallback in case {key}: {runner.disabled_reason}")
            for _ in range(args.warmup):
                step(key)
            torch.cuda.synchronize()
            if runner is not None and runner.disabled_reason is not None:
                raise RuntimeError(f"Graph fallback in case {key}: {runner.disabled_reason}")
            result["cases"].append({
                "batch_size": key[0], "grad_accumulation": key[1], "backend": key[2],
                "tokens_per_update": tokens_per_update[key], "cold_ms": cold_ms,
                "samples_ms": [], "graph_stats": runner.stats() if runner is not None else None,
            })
            save()

        rows = {(row["batch_size"], row["grad_accumulation"], row["backend"]): row
                for row in result["cases"]}
        for iteration in range(args.pairs):
            order = configurations if iteration % 2 == 0 else list(reversed(configurations))
            for key in order:
                torch.cuda.synchronize()
                start = time.perf_counter()
                step(key)
                torch.cuda.synchronize()
                rows[key]["samples_ms"].append((time.perf_counter() - start) * 1000)
            save()

        for key, row in rows.items():
            runner = runners[key]
            if runner is not None:
                row["graph_stats"] = runner.stats()
                if runner.disabled_reason is not None:
                    raise RuntimeError(f"Graph fallback in case {key}: {runner.disabled_reason}")
            samples = row["samples_ms"]
            row["median_ms"] = statistics.median(samples)
            row["min_ms"] = min(samples)
            row["max_ms"] = max(samples)
            row["tokens_per_second"] = row["tokens_per_update"] * 1000 / row["median_ms"]
        result["finished_utc"] = datetime.now(timezone.utc).isoformat()
        save()
        for row in result["cases"]:
            print(f"B={row['batch_size']} A={row['grad_accumulation']} {row['backend']}: "
                  f"median={row['median_ms']:.2f} ms, "
                  f"tokens/s={row['tokens_per_second']:.1f}", flush=True)
    finally:
        for runner in runners.values():
            if runner is not None:
                runner.close()


if __name__ == "__main__":
    main()
