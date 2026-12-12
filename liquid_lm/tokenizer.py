"""Tokenizers (char / byte-level BPE) and helper functions."""

from __future__ import annotations

import numpy as np

try:
    from tokenizers import Tokenizer as _HFTokenizer
    from tokenizers.models import BPE as _BPEModel
    from tokenizers.trainers import BpeTrainer as _BpeTrainer
    from tokenizers.pre_tokenizers import ByteLevel as _ByteLevelPreTokenizer
    from tokenizers.decoders import ByteLevel as _ByteLevelDecoder
    _HAS_TOKENIZERS = True
except ImportError:
    _HAS_TOKENIZERS = False

from .data import DIALOGUE_SPECIAL_TOKENS, EXAMPLE_END_TAG

# Reserved historical IDs; this is not an active data transformation.
_LEGACY_RESERVED_TOKENS = ["<|fim_prefix|>", "<|fim_suffix|>", "<|fim_middle|>"]


class CharTokenizer:
    kind = "char"

    def __init__(self, char_to_idx: dict[str, int], idx_to_char: list[str]):
        if not idx_to_char:
            raise ValueError(
                "CharTokenizer requires a non-empty vocabulary; "
                "an empty corpus cannot produce a usable char tokenizer."
            )
        self.char_to_idx = char_to_idx
        self.idx_to_char = idx_to_char

    @property
    def vocab_size(self) -> int:
        return len(self.idx_to_char)

    @classmethod
    def train(cls, corpus: str) -> "CharTokenizer":
        if not corpus:
            raise ValueError(
                "CharTokenizer.train requires a non-empty corpus; "
                "an empty corpus would produce an empty vocabulary."
            )
        # Char tokenizer has no special tokens; unseen chars fall back to
        # the space id (or 0 when space is absent), which is always in range
        # because the vocabulary is guaranteed non-empty above.
        chars = sorted(set(corpus))
        return cls({ch: i for i, ch in enumerate(chars)}, chars)

    def encode(self, text: str) -> list[int]:
        fallback = self.char_to_idx.get(" ", 0)
        return [self.char_to_idx.get(ch, fallback) for ch in text]

    def encode_ids_np(self, text: str) -> np.ndarray:
        fallback = self.char_to_idx.get(" ", 0)
        return np.fromiter(
            (self.char_to_idx.get(ch, fallback) for ch in text),
            dtype=np.int64, count=len(text),
        )

    def decode(self, ids) -> str:
        size = len(self.idx_to_char)
        chars = []
        for raw in ids:
            idx = int(raw)
            if idx < 0 or idx >= size:
                raise IndexError(
                    f"CharTokenizer token id {idx} out of range for vocab size {size}"
                )
            chars.append(self.idx_to_char[idx])
        return "".join(chars)

    def token_to_id(self, token: str):
        return None

    def to_config(self) -> dict:
        return {"kind": self.kind, "char_to_idx": self.char_to_idx, "idx_to_char": self.idx_to_char}

    @classmethod
    def from_config(cls, config: dict) -> "CharTokenizer":
        return cls(config["char_to_idx"], config["idx_to_char"])


_BPE_ENCODE_CHUNK = 2_000_000


class BPETokenizer:
    kind = "bpe"

    def __init__(self, tokenizer: "_HFTokenizer"):
        self._tok = tokenizer

    @property
    def vocab_size(self) -> int:
        return self._tok.get_vocab_size()

    @classmethod
    def train(cls, corpus: str, vocab_size: int, special_tokens: list[str]) -> "BPETokenizer":
        if not _HAS_TOKENIZERS:
            raise RuntimeError("The 'tokenizers' library is not installed.")
        tok = _HFTokenizer(_BPEModel(unk_token="<unk>"))
        # add_prefix_space=False: otherwise an extra leading space gets added to
        # every text/chunk (and decode returns it back).
        tok.pre_tokenizer = _ByteLevelPreTokenizer(add_prefix_space=False)
        tok.decoder = _ByteLevelDecoder()
        trainer = _BpeTrainer(
            vocab_size=vocab_size,
            special_tokens=["<unk>", "<pad>"] + list(special_tokens),
            # All 256 bytes are in the vocabulary: any character unseen in train
            # is still encoded without <unk>.
            initial_alphabet=_ByteLevelPreTokenizer.alphabet(),
            show_progress=False,
        )
        # Train on the whole corpus as a single sequence so merges and
        # special tokens spanning any former chunk boundary are learned.
        # The HF trainer handles large inputs; correctness beats chunking.
        tok.train_from_iterator([corpus], trainer=trainer)
        actual = tok.get_vocab_size()
        if actual != vocab_size:
            print(
                f"[DATA] BPE vocab-size requested {vocab_size} but actual "
                f"vocab is {actual} (corpus too small or below the ~265 floor)."
            )
        return cls(tok)

    def encode(self, text: str) -> list[int]:
        return self._tok.encode(text).ids

    def encode_ids_np(self, text: str) -> np.ndarray:
        # Encode the whole string in one shot. Chunked encoding can change
        # tokens at chunk boundaries (a merge or special token may span the
        # cut), so no chunking is done here; HF handles large inputs.
        return np.asarray(self._tok.encode(text).ids, dtype=np.int64)

    def decode(self, ids) -> str:
        id_list = [int(i) for i in ids]
        size = self._tok.get_vocab_size()
        for idx in id_list:
            if idx < 0 or idx >= size:
                raise IndexError(
                    f"BPE token id {idx} out of range for vocab size {size}"
                )
        # skip_special_tokens=False so dialogue/FIM tags survive roundtrip.
        return self._tok.decode(id_list, skip_special_tokens=False)

    def token_to_id(self, token: str):
        return self._tok.token_to_id(token)

    def to_config(self) -> dict:
        return {"kind": self.kind, "tokenizer_json": self._tok.to_str()}

    @classmethod
    def from_config(cls, config: dict) -> "BPETokenizer":
        if not _HAS_TOKENIZERS:
            raise RuntimeError("The 'tokenizers' library is not installed.")
        return cls(_HFTokenizer.from_str(config["tokenizer_json"]))


def build_tokenizer(corpus: str, kind: str, vocab_size: int):
    if kind == "char":
        return CharTokenizer.train(corpus)
    if kind == "bpe":
        est_tokens = max(1, len(corpus) // 4)
        cap = max(300, est_tokens // 20)
        if vocab_size > cap:
            print(f"[DATA] vocab-size уменьшен {vocab_size} -> {cap}.")
            vocab_size = cap
        tokenizer = BPETokenizer.train(
            corpus, vocab_size=vocab_size,
            special_tokens=DIALOGUE_SPECIAL_TOKENS + _LEGACY_RESERVED_TOKENS,
        )
        if tokenizer.vocab_size != vocab_size:
            print(
                f"[DATA] BPE vocab-size requested {vocab_size} but actual "
                f"vocab is {tokenizer.vocab_size} (below the ~265 floor or "
                "corpus too small to reach the requested size)."
            )
        return tokenizer
    raise ValueError(f"Неизвестный тип токенизатора: {kind}")


def tokenizer_from_config(config: dict):
    kind = config.get("kind", "char")
    if kind == "char":
        return CharTokenizer.from_config(config)
    if kind == "bpe":
        return BPETokenizer.from_config(config)
    raise ValueError(f"Неизвестный тип токенизатора в чекпоинте: {kind}")


def tokenizer_from_checkpoint(checkpoint: dict):
    if "tokenizer" in checkpoint:
        return tokenizer_from_config(checkpoint["tokenizer"])
    if "char_to_idx" in checkpoint:
        return CharTokenizer(checkpoint["char_to_idx"], checkpoint["idx_to_char"])
    raise KeyError("The checkpoint contains no tokenizer data.")


def encode_corpus(tokenizer, text: str) -> np.ndarray:
    # Duck-typing seam: in-repo tokenizers implement encode_ids_np; the
    # encode() fallback accepts external tokenizers with that interface.
    method = getattr(tokenizer, "encode_ids_np", None)
    if method is not None:
        return method(text)
    return np.asarray(tokenizer.encode(text), dtype=np.int64)


def _validate_split_fractions(val_split: float, test_split: float) -> None:
    if not (0.0 <= val_split < 1.0):
        raise ValueError(f"val_split must satisfy 0 <= val_split < 1, got {val_split}")
    if not (0.0 <= test_split < 1.0):
        raise ValueError(f"test_split must satisfy 0 <= test_split < 1, got {test_split}")
    if val_split + test_split >= 1.0:
        raise ValueError(
            f"val_split + test_split must be < 1, got {val_split} + {test_split}"
        )


def _snap_to_boundary(position: int, boundaries) -> int:
    """Snap a character offset to the nearest file/example boundary.

    Boundaries are sorted offsets where a new file/example starts. The
    nearest boundary at or after ``position`` is preferred so a file never
    straddles a split; if none exists, the last boundary is used.
    """
    if not boundaries:
        return position
    ordered = sorted(int(b) for b in boundaries)
    for b in ordered:
        if b >= position:
            return b
    return ordered[-1]


def encode_corpus_split(
    tokenizer,
    text: str,
    val_split: float,
    policy: str,
    test_split: float = 0.0,
    boundaries=None,
):
    """Encode train/val(/test) separately so no merge crosses a split.

    Backward-compatible return shape:
    - ``test_split == 0`` (default): returns ``(encoded, train_len)`` exactly
      as before, where ``encoded`` is train+validation concatenated and
      ``train_len`` is the token count of the training part.
    - ``test_split > 0``: returns ``(encoded, train_len, test_len)`` where
      ``encoded`` is train+validation+test concatenated, ``train_len`` is the
      training token count and ``test_len`` is the test token count (the
      validation part is ``encoded[train_len:len(encoded)-test_len]``).

    ``boundaries`` is an optional iterable of character offsets (file or
    example starts, e.g. from ``data.load_texts_with_boundaries``). When
    given, split points snap to the nearest boundary so no file straddles
    train/val/test. Without boundaries the positional character cut is used.
    """
    _validate_split_fractions(val_split, test_split)
    if policy == "legacy_tokens":
        if test_split > 0:
            raise ValueError(
                "test_split is not supported with the legacy_tokens policy; "
                "use characters_v1."
            )
        encoded = encode_corpus(tokenizer, text)
        return encoded, int(len(encoded) * (1.0 - val_split))
    if policy != "characters_v1":
        raise ValueError(f"Unknown data split policy: {policy}")
    n = len(text)
    val_boundary = int(n * (1.0 - val_split - test_split))
    test_boundary = int(n * (1.0 - test_split)) if test_split > 0 else n
    if boundaries:
        val_boundary = _snap_to_boundary(val_boundary, boundaries)
        if test_split > 0:
            test_boundary = _snap_to_boundary(test_boundary, boundaries)
            if test_boundary < val_boundary:
                test_boundary = val_boundary
    val_boundary = max(0, min(val_boundary, n))
    test_boundary = max(val_boundary, min(test_boundary, n))
    train = encode_corpus(tokenizer, text[:val_boundary])
    validation = encode_corpus(tokenizer, text[val_boundary:test_boundary])
    if test_split > 0:
        test = encode_corpus(tokenizer, text[test_boundary:])
        encoded = np.concatenate((train, validation, test))
        return encoded, len(train), len(test)
    encoded = np.concatenate((train, validation))
    return encoded, len(train)


def default_stop_ids(tokenizer) -> list[int]:
    ids = []
    tid = tokenizer.token_to_id(EXAMPLE_END_TAG)
    if tid is not None:
        ids.append(tid)
    return ids
