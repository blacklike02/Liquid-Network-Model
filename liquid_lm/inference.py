"""Text generation and interactive chat."""

from __future__ import annotations

import time
from pathlib import Path

from .data import BOT_TAG, EXAMPLE_END_TAG, USER_TAG
from .model import (
    create_model_from_config,
    load_inference_checkpoint,
    load_model_state_compat,
    print_checkpoint_info,
)
from .tokenizer import default_stop_ids, tokenizer_from_checkpoint
from .utils import cuda_memory_report


def _load_for_inference(args, device):
    checkpoint_path = Path(getattr(args, "checkpoint", "liquid_text_best.pt"))
    try:
        checkpoint = load_inference_checkpoint(checkpoint_path)
    except FileNotFoundError:
        raise
    except Exception as exc:
        raise RuntimeError(f"failed to load checkpoint {checkpoint_path}: {exc}") from exc
    if not isinstance(checkpoint, dict):
        raise RuntimeError(
            f"checkpoint {checkpoint_path} is malformed: expected a mapping, "
            f"got {type(checkpoint).__name__}"
        )
    for field in ("config", "model_state"):
        if field not in checkpoint:
            raise RuntimeError(
                f"checkpoint {checkpoint_path} is missing required field {field!r}"
            )
    print_checkpoint_info(checkpoint)
    try:
        tokenizer = tokenizer_from_checkpoint(checkpoint)
    except Exception as exc:
        raise RuntimeError(
            f"checkpoint {checkpoint_path} has no usable tokenizer: {exc}"
        ) from exc
    model = create_model_from_config(
        vocab_size=tokenizer.vocab_size, config=checkpoint["config"], device=device,
    )
    load_model_state_compat(model, checkpoint.pop("model_state"))
    model.set_sequence_batching(getattr(args, "sequence_batching", False))
    model.eval()
    model.set_cuda_graphs(getattr(args, "cuda_graphs", False))
    kernel = getattr(args, "kernel", "torch")
    if kernel != "torch":
        model.set_kernel(kernel)
    compile_enabled = getattr(args, "compile", False)
    if compile_enabled and kernel == "triton":
        print("[COMPILE] Skipping torch.compile: --kernel triton uses the eager recurrent step.")
    elif compile_enabled:
        ok, mode_used = model.enable_compiled_step(
            getattr(args, "compile_mode", "default"), batch_size=1, inference=True
        )
        print(
            f"[COMPILE] Шаг скомпилирован (mode={mode_used})."
            if ok else "[COMPILE] Failed — using eager mode."
        )
    return checkpoint, tokenizer, model


def _memory_chunk_size(checkpoint) -> int:
    config = checkpoint.get("config", {}) if isinstance(checkpoint, dict) else {}
    seq_len = config.get("seq_len", 128) if isinstance(config, dict) else 128
    try:
        seq_len = int(seq_len)
    except (TypeError, ValueError):
        seq_len = 128
    return max(1, seq_len)


def run_chat_repl(args, device):
    checkpoint, tokenizer, model = _load_for_inference(args, device)
    user_tid = tokenizer.token_to_id(USER_TAG)
    stop_ids = default_stop_ids(tokenizer)
    if user_tid is not None:
        stop_ids.append(user_tid)
    print(f"[SYSTEM] {cuda_memory_report()}")
    print("\n[CHAT] Interactive mode. Empty line/'exit' — quit.\n")
    history = ""
    history_chars = max(1, int(getattr(args, "chat_history_chars", 4000) or 1))
    while True:
        try:
            user_msg = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not user_msg or user_msg.lower() in ("exit", "quit", "q"):
            break
        history += f"{USER_TAG}\n{user_msg}\n{BOT_TAG}\n"
        if len(history) > history_chars:
            cut = history.find(USER_TAG, len(history) - history_chars)
            history = history[cut:] if cut != -1 else history[-history_chars:]
        try:
            text = model.generate(
                prompt=history, tokenizer=tokenizer,
                max_new_tokens=getattr(args, "generate", 800),
                temperature=getattr(args, "temperature", 0.85),
                top_k=getattr(args, "top_k", 40), top_p=getattr(args, "top_p", 0.95),
                repetition_penalty=getattr(args, "repetition_penalty", 1.05),
                repetition_window=getattr(args, "repetition_window", 128),
                memory_chunk_size=_memory_chunk_size(checkpoint),
                device=device, stop_token_ids=stop_ids, only_new=True,
            )
        except Exception as exc:
            print(f"[CHAT] generation failed: {exc}")
            continue
        if getattr(args, "cuda_graphs", False):
            print(f"[CUDA GRAPHS] {model.cuda_graph_stats()}")
        answer = text.strip()
        print(f"Бот: {answer}\n")
        history += f"{answer}\n{EXAMPLE_END_TAG}\n"


def run_generate_only(args, device):
    if getattr(args, "chat_repl", False):
        run_chat_repl(args, device)
        return
    checkpoint, tokenizer, model = _load_for_inference(args, device)
    stop_ids = default_stop_ids(tokenizer)
    if getattr(args, "chat", False):
        user_tid = tokenizer.token_to_id(USER_TAG)
        if user_tid is not None:
            stop_ids.append(user_tid)
        prompt = f"{USER_TAG}\n{str(getattr(args, 'prompt', '')).strip()}\n{BOT_TAG}\n"
    else:
        prompt = getattr(args, "prompt", "")
    print(f"[SYSTEM] {cuda_memory_report()}")
    start = time.perf_counter()
    text = model.generate(
        prompt=prompt, tokenizer=tokenizer,
        max_new_tokens=getattr(args, "generate", 800),
        temperature=getattr(args, "temperature", 0.85),
        top_k=getattr(args, "top_k", 40), top_p=getattr(args, "top_p", 0.95),
        repetition_penalty=getattr(args, "repetition_penalty", 1.05),
        repetition_window=getattr(args, "repetition_window", 128),
        memory_chunk_size=_memory_chunk_size(checkpoint),
        device=device, stop_token_ids=stop_ids, only_new=getattr(args, "chat", False),
    )
    elapsed = time.perf_counter() - start
    if getattr(args, "cuda_graphs", False):
        print(f"[CUDA GRAPHS] {model.cuda_graph_stats()}")
    print("\n========== GENERATED ==========\n")
    if getattr(args, "chat", False):
        print(text.strip())
    else:
        print(text)
    print("\n================================")
    print(f"[GEN] {getattr(args, 'generate', 800)} new tokens (max) in {elapsed:.2f}s")
    print(f"[SYSTEM] {cuda_memory_report()}")
