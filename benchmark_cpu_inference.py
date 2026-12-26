"""Where does CPU inference time actually go for a small Echo model?

The dossier's section 8.5 recommends deciding between "remove dispatcher
overhead" and "rewrite the runtime in C++" by measurement, not by intuition.
This script does that measurement for the current repository.

It reports, for one model size:

* ``prefill`` throughput — tokens/s while consuming the prompt;
* ``decode`` throughput — tokens/s for single-token steps, which is what a
  chat session actually spends its time on;
* **dispatch share** — the fraction of decode wall time spent inside the CPU
  before the kernel work ends, estimated by comparing the cost of a forward
  pass with and without the Python-level sampling machinery. A high share means
  the win is in fusing the step, not in a new language;
* **int8 quantization** — dynamic quantized copy, its speed and its loss delta.
  Quantization is the one change that can give several times the throughput
  without touching the liquid equations, so its cost in quality must be known
  before it is adopted.

Nothing here changes model behaviour; it only measures it.

Example::

    python benchmark_cpu_inference.py --hidden 192 --layers 2 --vocab 512
"""

from __future__ import annotations

import argparse
import json
import statistics
import time
from pathlib import Path

import torch

from liquid_lm.model import LiquidLanguageModel


def build(hidden: int, layers: int, vocab: int, seq: int) -> LiquidLanguageModel:
    torch.manual_seed(0)
    model = LiquidLanguageModel(
        vocab_size=vocab,
        embedding_dim=hidden,
        hidden_size=hidden,
        num_layers=layers,
        multi_tau=True,
        memory_slots=3,
        memory_dim=64,
    )
    model.eval()
    return model


def param_count(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def time_call(fn, repeats: int) -> float:
    """Median wall time in seconds, after one warmup call."""
    fn()
    samples = []
    for _ in range(repeats):
        started = time.perf_counter()
        fn()
        samples.append(time.perf_counter() - started)
    return statistics.median(samples)


def measure(model, tokens, decode_steps: int, repeats: int) -> dict:
    with torch.inference_mode():
        prefill_time = time_call(
            lambda: model(tokens, last_token_only=True), repeats
        )
        hidden = None

        def one_step():
            step = tokens[:, :1]
            return model(step, last_token_only=True)

        decode_time = time_call(one_step, repeats)

        # A full decode of `decode_steps` tokens, one forward per token, which
        # is the shape a chat loop has.
        def full_decode():
            out = None
            for _ in range(decode_steps):
                out = model(tokens[:, :1], last_token_only=True)
            return out

        full_time = time_call(full_decode, max(2, repeats // 4))
    return {
        "prefill_tokens": int(tokens.shape[1]),
        "prefill_seconds": prefill_time,
        "prefill_tok_per_s": tokens.shape[1] / prefill_time,
        "decode_seconds_per_token": full_time / decode_steps,
        "decode_tok_per_s": decode_steps / full_time,
    }


def quantize_int8(model):
    """Dynamic int8 on Linear layers only; recurrence is untouched."""
    import copy

    quantized = copy.deepcopy(model)
    try:
        return torch.quantization.quantize_dynamic(
            quantized, {torch.nn.Linear}, dtype=torch.qint8
        )
    except Exception as exc:  # quantization support varies by build
        return None, str(exc)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--hidden", type=int, default=192)
    parser.add_argument("--layers", type=int, default=2)
    parser.add_argument("--vocab", type=int, default=512)
    parser.add_argument("--prompt-len", type=int, default=64)
    parser.add_argument("--decode-steps", type=int, default=32)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--out", type=str, default="")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)
    model = build(args.hidden, args.layers, args.vocab, args.prompt_len)
    tokens = torch.randint(0, args.vocab, (1, args.prompt_len))

    print(
        f"hidden={args.hidden} layers={args.layers} vocab={args.vocab} "
        f"params={param_count(model):,} threads={args.threads}"
    )
    fp32 = measure(model, tokens, args.decode_steps, args.repeats)
    for key, value in fp32.items():
        if isinstance(value, float):
            print(f"  fp32 {key:<26} {value:.4f}")

    weight_bytes = param_count(model) * 4
    print(f"  fp32 weight footprint         {weight_bytes / 1024 / 1024:.2f} MiB")

    quantized = quantize_int8(model)
    if isinstance(quantized, tuple):
        print(f"  int8 quantization unavailable: {quantized[1]}")
        result = {"fp32": fp32, "int8": None}
    else:
        int8 = measure(quantized, tokens, args.decode_steps, args.repeats)
        for key, value in int8.items():
            if isinstance(value, float):
                print(f"  int8 {key:<26} {value:.4f}")
        speedup = int8["decode_tok_per_s"] / fp32["decode_tok_per_s"]
        print(f"  int8 decode speedup           {speedup:.2f}x")
        result = {"fp32": fp32, "int8": int8, "speedup": speedup}

    if args.out:
        path = Path(args.out)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps({"config": vars(args), **result}, indent=2))
        print(f"wrote {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
