"""Corpus: file constants, dialogue tags, file readers and corpus assembly."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

try:
    import pandas as pd
    _HAS_PANDAS = True
except ImportError:
    _HAS_PANDAS = False

try:
    from charset_normalizer import from_path as _charset_from_path
    _HAS_CHARSET_NORMALIZER = True
except ImportError:
    _HAS_CHARSET_NORMALIZER = False


# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------


SUPPORTED_SUFFIXES = {".txt", ".md", ".rst", ".log", ".csv", ".tsv", ".json", ".parquet", ".jsonl"}


EXCLUDED_DIR_NAMES = {
    ".git", "__pycache__", "node_modules", ".venv", "venv",
    ".idea", ".vscode", ".mypy_cache", ".pytest_cache",
}


TEXT_ENCODINGS = ("utf-8", "utf-8-sig", "cp1251", "cp1252", "latin-1")


# ---------------------------------------------------------------------------
# Dialogue tags
# ---------------------------------------------------------------------------


USER_TAG = "<|user|>"


BOT_TAG = "<|bot|>"


SYSTEM_TAG = "<|system|>"


EXAMPLE_END_TAG = "<|end|>"


DIALOGUE_SPECIAL_TOKENS = [USER_TAG, BOT_TAG, SYSTEM_TAG, EXAMPLE_END_TAG]


_ROLE_TAG_BY_NAME = {
    "user": USER_TAG, "human": USER_TAG,
    "assistant": BOT_TAG, "gpt": BOT_TAG, "bot": BOT_TAG, "model": BOT_TAG,
    "system": SYSTEM_TAG,
}


_QA_KEY_PAIRS = [
    ("instruction", "output"),
    ("instruction", "response"),
    ("question", "answer"),
    ("prompt", "response"),
    ("prompt", "completion"),
    ("input", "output"),
]


# ---------------------------------------------------------------------------
# File readers
# ---------------------------------------------------------------------------


def clean_text(text: str) -> str:
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def _format_turn(role_tag: str, text: str) -> str:
    return f"{role_tag}\n{text.strip()}"


def _content_to_text(content) -> str:
    """Join multimodal content: a string, or a list of parts with text fields."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                if part.strip():
                    parts.append(part)
            elif isinstance(part, dict):
                for key in ("text", "content", "value"):
                    value = part.get(key)
                    if isinstance(value, str) and value.strip():
                        parts.append(value)
                        break
        return "\n".join(parts)
    return ""


def dialogue_obj_to_text(obj) -> str | None:
    if not isinstance(obj, dict):
        return None
    for list_key, role_key, text_key in (
        ("messages", "role", "content"),
        ("conversations", "from", "value"),
    ):
        turns_raw = obj.get(list_key)
        if isinstance(turns_raw, list) and turns_raw:
            turns = []
            for msg in turns_raw:
                if not isinstance(msg, dict):
                    continue
                role_tag = _ROLE_TAG_BY_NAME.get(
                    str(msg.get(role_key, "")).lower().strip()
                )
                if role_tag is None:
                    # Unknown/missing role: skip the turn instead of
                    # mislabelling it as <|user|>.
                    continue
                content = _content_to_text(msg.get(text_key))
                if content.strip():
                    turns.append(_format_turn(role_tag, content))
            if turns:
                return "\n".join(turns)
    for q_key, a_key in _QA_KEY_PAIRS:
        question = obj.get(q_key)
        answer = obj.get(a_key)
        if (
            isinstance(question, str) and question.strip()
            and isinstance(answer, str) and answer.strip()
        ):
            extra_input = obj.get("input")
            if q_key != "input" and isinstance(extra_input, str) and extra_input.strip():
                question = f"{question.strip()}\n{extra_input.strip()}"
            return _format_turn(USER_TAG, question) + "\n" + _format_turn(BOT_TAG, answer)
    return None


def json_to_text(path: Path) -> str:
    try:
        raw_text, _ = read_text_robust(path)
        if not raw_text.strip():
            return ""
        obj = json.loads(raw_text)
    except (json.JSONDecodeError, OSError, RecursionError):
        return ""
    if isinstance(obj, list):
        parts = []
        for item in obj:
            dialogue = dialogue_obj_to_text(item)
            if dialogue:
                parts.append(dialogue + f"\n{EXAMPLE_END_TAG}")
            else:
                extracted = _extract_text_from_obj(item)
                if extracted:
                    parts.append(extracted)
        return "\n\n".join(parts)
    dialogue = dialogue_obj_to_text(obj)
    if dialogue:
        return dialogue + f"\n{EXAMPLE_END_TAG}"
    return _extract_text_from_obj(obj)


_MAX_EXTRACT_DEPTH = 32


def _extract_text_from_obj(obj, _depth: int = 0) -> str:
    if _depth > _MAX_EXTRACT_DEPTH:
        return ""
    if obj is None:
        return ""
    if isinstance(obj, str):
        return obj
    if isinstance(obj, list):
        parts = [_extract_text_from_obj(item, _depth + 1) for item in obj]
        return "\n".join(p for p in parts if p)
    if isinstance(obj, dict):
        for key in ("text", "content", "article", "body", "document"):
            if key in obj:
                value = obj[key]
                if isinstance(value, str):
                    return value
                if isinstance(value, list):
                    joined = _content_to_text(value)
                    if joined:
                        return joined
        parts = []
        for value in obj.values():
            chunk = _extract_text_from_obj(value, _depth + 1)
            if chunk:
                parts.append(chunk)
        return "\n".join(parts)
    # Numbers/bools/other scalars are not trainable text; never str() them
    # into the corpus (avoids id/count pollution such as "123").
    return ""


def jsonl_to_text(path: Path) -> str:
    lines_out: list[str] = []
    try:
        raw_text, _ = read_text_robust(path)
    except OSError:
        return ""
    for raw_line in raw_text.splitlines():
        raw_line = raw_line.strip()
        if not raw_line:
            continue
        try:
            obj = json.loads(raw_line)
        except (json.JSONDecodeError, RecursionError):
            lines_out.append(raw_line)
            continue
        try:
            dialogue = dialogue_obj_to_text(obj)
            if dialogue:
                lines_out.append(dialogue + f"\n{EXAMPLE_END_TAG}")
            else:
                lines_out.append(_extract_text_from_obj(obj))
        except RecursionError:
            lines_out.append(raw_line)
    return "\n\n".join(lines_out)


def _is_missing(value) -> bool:
    """pd.isna that never raises on list/dict cells (returns False for them)."""
    if value is None:
        return True
    if isinstance(value, (list, tuple, dict, set)):
        return False
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, bool) else False


def _cell_to_text(value) -> str:
    if _is_missing(value):
        return ""
    if isinstance(value, (list, tuple)):
        return "\n".join(_cell_to_text(v) for v in value if not _is_missing(v))
    return str(value).strip()


def _dataframe_to_text(df: "pd.DataFrame") -> str:
    cols_lower = {str(c).lower(): c for c in df.columns}
    for q_key, a_key in _QA_KEY_PAIRS:
        if q_key in cols_lower and a_key in cols_lower:
            q_col, a_col = cols_lower[q_key], cols_lower[a_key]
            input_col = cols_lower.get("input") if q_key != "input" else None
            questions = df[q_col].tolist()
            answers = df[a_col].tolist()
            extras = df[input_col].tolist() if input_col is not None else None
            parts: list[str] = []
            for i in range(len(questions)):
                question = _cell_to_text(questions[i])
                answer = _cell_to_text(answers[i])
                if not question or not answer:
                    continue
                if extras is not None:
                    extra = _cell_to_text(extras[i])
                    if extra:
                        question = f"{question}\n{extra}"
                parts.append(
                    _format_turn(USER_TAG, question)
                    + "\n"
                    + _format_turn(BOT_TAG, answer)
                    + f"\n{EXAMPLE_END_TAG}"
                )
            if parts:
                return "\n\n".join(parts)
    for preferred in ("text", "content", "article", "body", "document"):
        if preferred in cols_lower:
            series = df[cols_lower[preferred]]
            values = [_cell_to_text(v) for v in series.tolist()]
            return "\n".join(v for v in values if v)
    # Generic fallback: join ROW-wise (all columns of a row together),
    # never column-major, so a row's fields stay adjacent in the corpus.
    parts = []
    for row in df.itertuples(index=False, name=None):
        cells = [_cell_to_text(v) for v in row]
        joined = " ".join(c for c in cells if c)
        if joined:
            parts.append(joined)
    return "\n".join(parts)


def parquet_to_text(path: Path) -> str:
    if not _HAS_PANDAS:
        raise RuntimeError(f"pandas is not installed; cannot read parquet file {path}")
    df = pd.read_parquet(path)
    return _dataframe_to_text(df)


def _sniff_headerless(path: Path, sep: str, encoding: str | None) -> bool:
    """True when the first row looks like data, not a header.

    A single-column file whose first line is not a known text/QA column name
    is treated as headerless so its first row is not lost as a column name.
    """
    try:
        text, _ = read_text_robust(path)
    except OSError:
        return False
    lines = [ln for ln in text.splitlines() if ln.strip()]
    if not lines:
        return False
    first_cells = [c.strip().lower() for c in lines[0].split(sep)]
    known = {
        "text", "content", "article", "body", "document",
        "instruction", "output", "response", "question", "answer",
        "prompt", "completion", "input",
    }
    if len(first_cells) == 1:
        return first_cells[0] not in known
    # Multi-column: headerless when no cell matches a known column name and
    # the second row has the same arity (data-like rows).
    if any(c in known for c in first_cells):
        return False
    if len(lines) >= 2:
        return len(lines[1].split(sep)) == len(first_cells)
    return False


def tabular_to_text(path: Path, sep: str) -> str:
    if not _HAS_PANDAS:
        text, _ = read_text_robust(path)
        return text
    # Detect encoding first and propagate it so a low-confidence decode can
    # still be reported by load_texts via the returned encoding.
    _, detected = read_text_robust(path)
    encoding = None
    if detected:
        encoding = detected.split(":", 1)[-1] if detected.startswith("low-confidence:") else detected
    header = "infer"
    if _sniff_headerless(path, sep, encoding):
        header = None
    try:
        df = pd.read_csv(
            path, sep=sep, engine="python", on_bad_lines="skip",
            encoding=encoding, dtype=str, keep_default_na=False,
            header=header,
        )
        return _dataframe_to_text(df)
    except Exception as exc:
        print(f"[DATA] Ошибка чтения {path} как таблицы: {exc}")
        text, _ = read_text_robust(path)
        return text


_EXOTIC_ENCODINGS = {
    "big5", "shift_jis", "shift-jis", "euc_jp", "euc-jp", "iso2022_jp",
    "iso-2022-jp", "euc_kr", "euc-kr", "gb18030", "gbk", "hz", "johab",
    "iso2022_kr", "iso-2022-kr", "utf-16", "utf-32",
}

_LEGACY_CANDIDATES = ("utf-8", "cp1251", "cp866", "cp1252", "latin-1")


def _try_decode_bytes(raw: bytes, encoding: str) -> str | None:
    try:
        return raw.decode(encoding)
    except (UnicodeDecodeError, LookupError):
        return None


def _coherence_score(text: str) -> float:
    """Higher is more coherent: penalise replacement/control/CJK noise and
    rare Latin Extended letters typical of a wrong single-byte codec."""
    if not text:
        return -1.0
    bad = 0
    for ch in text:
        code = ord(ch)
        if ch == "\ufffd" or (code < 32 and ch not in "\n\r\t"):
            bad += 1
        elif 0x4E00 <= code <= 0x9FFF or 0x3040 <= code <= 0x30FF or 0xAC00 <= code <= 0xD7AF:
            # CJK ideographs/kana/hangul in a short non-CJK file usually mean
            # a mis-detected exotic encoding.
            bad += 1
        elif 0x0100 <= code <= 0x017F and ch.isalpha():
            # Latin Extended-A letters (e.g. cp1250 mis-decodes of Cyrillic
            # bytes) are rare in real text; penalise them lightly.
            bad += 0.5
    return 1.0 - (bad / len(text))


def read_text_robust(path: Path) -> tuple[str, str | None]:
    # UTF-8 is the common case. Avoid statistical detection (and a second read)
    # for valid Unicode; utf-8-sig also removes an optional leading BOM.
    try:
        return path.read_text(encoding="utf-8-sig"), "utf-8-sig"
    except UnicodeDecodeError:
        pass
    except OSError:
        return "", None
    try:
        raw = path.read_bytes()
    except OSError:
        return "", None
    if _HAS_CHARSET_NORMALIZER:
        try:
            best = _charset_from_path(path).best()
        except OSError:
            best = None
        if best is not None:
            detected = (best.encoding or "").lower()
            detected_text = str(best)
            # Do not trust the detector blindly for short files or exotic
            # guesses: compare against legacy candidates and keep the most
            # coherent decode. Also sanity-check longer files whose detected
            # encoding is a legacy single-byte codec that a legacy candidate
            # decodes more coherently (e.g. cp1250 vs cp1251 on Cyrillic).
            if len(raw) < 512 or detected in _EXOTIC_ENCODINGS or detected.startswith("cp12") or detected.startswith("iso-8859"):
                best_text, best_enc, best_score = detected_text, best.encoding, _coherence_score(detected_text)
                for candidate in _LEGACY_CANDIDATES:
                    decoded = _try_decode_bytes(raw, candidate)
                    if decoded is None:
                        continue
                    score = _coherence_score(decoded)
                    if score > best_score:
                        best_text, best_enc, best_score = decoded, candidate, score
                return best_text, best_enc
            return detected_text, best.encoding
    for encoding in TEXT_ENCODINGS[:-1]:
        decoded = _try_decode_bytes(raw, encoding)
        if decoded is not None:
            return decoded, encoding
    try:
        return raw.decode("latin-1"), f"low-confidence:{TEXT_ENCODINGS[-1]}"
    except (UnicodeDecodeError, LookupError):
        return "", None


def _tabular_encoding(path: Path) -> str | None:
    _, detected = read_text_robust(path)
    if not detected:
        return None
    if detected.startswith("low-confidence:"):
        return detected
    return detected


def load_one_file(path: Path) -> tuple[str, str | None]:
    suffix = path.suffix.lower()
    if suffix == ".json":
        return json_to_text(path), None
    if suffix == ".jsonl":
        return jsonl_to_text(path), None
    if suffix == ".parquet":
        return parquet_to_text(path), None
    if suffix == ".csv":
        return tabular_to_text(path, sep=","), _tabular_encoding(path)
    if suffix == ".tsv":
        return tabular_to_text(path, sep="\t"), _tabular_encoding(path)
    return read_text_robust(path)


# ---------------------------------------------------------------------------
# Corpus assembly
# ---------------------------------------------------------------------------


_EXCLUDED_DIR_NAMES_LOWER = {name.lower() for name in EXCLUDED_DIR_NAMES}

_FILE_HEADER_RE = re.compile(r"^===== .* =====$", re.MULTILINE)


def _normalize_for_dedup(text: str) -> str:
    return " ".join(text.casefold().split())


def _assemble_corpus(
    data_dir: Path, min_chars: int, max_file_mb: float,
    shuffle_files: bool, file_headers: bool,
) -> tuple[str, list[int]]:
    """Assemble the corpus and return (corpus, file-boundary offsets).

    Boundaries are character offsets in the returned corpus where each
    included file's text starts, so splits can avoid straddling files.
    File headers (``===== name =====``) are never part of the returned
    corpus text; they are only used internally to delimit files.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    # Prune before descending: filtering rglob results still walks all of a
    # virtual environment or node_modules tree inside a dataset directory.
    # Matching is case-insensitive (Windows filesystems are case-insensitive).
    files = []
    for root, directories, names in os.walk(data_dir):
        directories[:] = [
            d for d in directories
            if d.lower() not in _EXCLUDED_DIR_NAMES_LOWER and not d.startswith(".")
        ]
        for name in names:
            if name.startswith("."):
                continue
            path = Path(root) / name
            if path.suffix.lower() in SUPPORTED_SUFFIXES and path.is_file():
                # Reject symlinked files escaping the data directory: a
                # planted link must not pull arbitrary outside files into
                # the corpus. Links resolving inside data_dir stay allowed.
                try:
                    if not path.resolve().is_relative_to(data_dir.resolve()):
                        continue
                except (OSError, RuntimeError):
                    continue
                files.append(path)
    files.sort()
    if not files:
        raise ValueError(
            f"В {data_dir} нет файлов корпуса ({', '.join(sorted(SUPPORTED_SUFFIXES))}). "
            "Put text files there and run again."
        )
    if shuffle_files:
        files = sorted(
            files,
            key=lambda p: hashlib.sha256(
                p.relative_to(data_dir).as_posix().encode("utf-8")
            ).hexdigest(),
        )
    if max_file_mb < 0:
        raise ValueError(f"max_file_mb must be >= 0, got {max_file_mb}")
    max_file_bytes = None
    if max_file_mb > 0:
        max_file_bytes = int(max_file_mb * 1024 * 1024)
        if max_file_bytes <= 0:
            print(
                f"[DATA] WARNING: max_file_mb={max_file_mb} is too small to "
                "represent a positive byte limit; treating it as unlimited."
            )
            max_file_bytes = None
    parts: list[str] = []
    seen_hashes: set[str] = set()
    seen_normalized: set[str] = set()
    stats_by_suffix: dict[str, dict[str, int]] = {}
    skipped_too_large: list[str] = []
    skipped_empty: list[str] = []
    skipped_duplicate: list[str] = []
    skipped_errors: list[str] = []
    low_confidence_encodings: list[str] = []
    used_files = 0
    for path in files:
        suffix = path.suffix.lower()
        bucket = stats_by_suffix.setdefault(suffix, {"files": 0, "chars": 0})
        try:
            size = path.stat().st_size
        except OSError:
            continue
        if max_file_bytes is not None and size > max_file_bytes:
            skipped_too_large.append(f"{path} ({size / (1024 * 1024):.1f} MB)")
            continue
        if size == 0:
            skipped_empty.append(str(path))
            continue
        try:
            raw, encoding_used = load_one_file(path)
        except Exception as exc:  # per-file failure must not abort the corpus
            print(f"[DATA] WARNING: skipping unreadable file {path}: {exc}")
            skipped_errors.append(str(path))
            continue
        text = clean_text(raw)
        if not text:
            skipped_empty.append(str(path))
            continue
        if encoding_used and encoding_used.startswith("low-confidence"):
            low_confidence_encodings.append(str(path))
        digest = hashlib.sha256(text.encode("utf-8", errors="ignore")).hexdigest()
        normalized = _normalize_for_dedup(text)
        normalized_digest = hashlib.sha256(
            normalized.encode("utf-8", errors="ignore")
        ).hexdigest()
        if digest in seen_hashes or normalized_digest in seen_normalized:
            skipped_duplicate.append(str(path))
            continue
        seen_hashes.add(digest)
        seen_normalized.add(normalized_digest)
        if file_headers:
            parts.append(f"\n\n===== {path.name} =====\n\n{text}")
        else:
            parts.append(f"\n\n{text}")
        bucket["files"] += 1
        bucket["chars"] += len(text)
        used_files += 1
    joined = "".join(parts)
    # File headers must NOT enter the corpus as trainable text: strip them
    # and record where each remaining file's text starts in the final corpus.
    boundaries: list[int] = []
    cleaned_parts: list[str] = []
    offset = 0
    for chunk in joined.split("\n\n"):
        if _FILE_HEADER_RE.match(chunk.strip()):
            continue
        piece = chunk
        if cleaned_parts:
            cleaned_parts.append("\n\n")
            offset += 2
        boundaries.append(offset)
        cleaned_parts.append(piece)
        offset += len(piece)
    corpus = clean_text("".join(cleaned_parts))
    # clean_text strips/collapses whitespace; recompute boundaries against
    # the cleaned corpus by locating each file text in order.
    if boundaries:
        adjusted: list[int] = []
        search_from = 0
        for chunk in joined.split("\n\n"):
            if _FILE_HEADER_RE.match(chunk.strip()):
                continue
            needle = clean_text(chunk)
            if not needle:
                continue
            idx = corpus.find(needle, search_from)
            if idx >= 0:
                adjusted.append(idx)
                search_from = idx + len(needle)
        boundaries = adjusted
    if len(corpus) < min_chars:
        raise ValueError(
            f"Корпус слишком маленький: {len(corpus)} символов. Нужно хотя бы {min_chars}."
        )
    print(f"[DATA] Найдено файлов: {len(files)} | использовано: {used_files}")
    for suffix in sorted(stats_by_suffix):
        s = stats_by_suffix[suffix]
        if s["files"]:
            print(f"[DATA]   {suffix}: {s['files']} файлов, {s['chars']:,} символов")
    if skipped_too_large:
        print(f"[DATA] Пропущено (больше {max_file_mb:.0f} MB): {len(skipped_too_large)}")
    if skipped_empty:
        print(f"[DATA] Пропущено (пусто/не прочиталось): {len(skipped_empty)}")
    if skipped_duplicate:
        print(f"[DATA] Пропущено полных дублей: {len(skipped_duplicate)}")
    if skipped_errors:
        print(f"[DATA] Пропущено (ошибки чтения): {len(skipped_errors)}")
    if low_confidence_encodings:
        print(
            f"[DATA] ВНИМАНИЕ: {len(low_confidence_encodings)} файл(ов) прочитаны "
            f"с неуверенным определением кодировки (latin-1 fallback):"
        )
        for name in low_confidence_encodings[:10]:
            print(f"[DATA]   {name}")
    print(f"[DATA] Итоговый корпус: {len(corpus):,} символов")
    return corpus, boundaries


def load_texts(
    data_dir: Path, min_chars: int = 200, max_file_mb: float = 0.0,
    shuffle_files: bool = False, file_headers: bool = True,
) -> str:
    corpus, _ = _assemble_corpus(
        data_dir, min_chars, max_file_mb, shuffle_files, file_headers
    )
    return corpus


def load_texts_with_boundaries(
    data_dir: Path, min_chars: int = 200, max_file_mb: float = 0.0,
    shuffle_files: bool = False, file_headers: bool = True,
) -> tuple[str, list[int]]:
    """Like :func:`load_texts` but also returns file-boundary offsets.

    The offsets are character positions in the corpus where each included
    file's text starts; pass them to ``encode_corpus_split(...,
    boundaries=...)`` so no file straddles train/val/test.
    """
    return _assemble_corpus(
        data_dir, min_chars, max_file_mb, shuffle_files, file_headers
    )
