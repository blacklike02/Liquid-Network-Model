"""Small file-based bridge between native training and an unattended job."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time
import uuid


def sanitize_value(value):
    """Replace non-finite floats (NaN/Infinity) with None recursively."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {key: sanitize_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [sanitize_value(item) for item in value]
    return value


sanitize_metrics = sanitize_value


def write_json(path, value):
    """Publish complete snapshots; readers never observe a partial JSON file."""
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        text = json.dumps(sanitize_value(value), ensure_ascii=False, indent=2, allow_nan=False)
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(text)
            stream.flush()
            try:
                os.fsync(stream.fileno())
            except OSError:
                pass
        # Windows readers/antivirus may briefly hold a file without delete sharing.
        # Retry with exponential backoff for up to ~2 seconds before giving up.
        deadline = time.monotonic() + 2.0
        delay = 0.01
        while True:
            try:
                os.replace(temporary, path)
                break
            except (PermissionError, OSError):
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise
                time.sleep(min(delay, remaining))
                delay = min(delay * 2, 0.25)
    finally:
        temporary.unlink(missing_ok=True)


def read_json(path, limit=65536):
    with Path(path).open("rb") as stream:
        data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError(f"JSON snapshot exceeds {limit} bytes")
    return json.loads(data.decode("utf-8-sig"))


class TrainingControl:
    def __init__(self, directory):
        self.directory = Path(directory).resolve()
        if self.directory != Path.cwd().resolve():
            raise ValueError("Managed training must run in its isolated stage directory")
        self.started = time.monotonic()

    @classmethod
    def from_environment(cls):
        directory = os.environ.get("ECHO_JOB_CONTROL_DIR")
        return cls(directory) if directory else None

    def check_output(self, path):
        if not Path(path).resolve().is_relative_to(self.directory):
            raise ValueError("Managed checkpoint outputs must stay inside the stage directory")

    def stop_reason(self):
        # Fail-safe toward stop: any unreadable/malformed stop file means stop.
        try:
            data = read_json(self.directory / "stop.json")
        except FileNotFoundError:
            return None
        except Exception:
            return "user_stop"
        if not isinstance(data, dict):
            return "user_stop"
        reason = data.get("reason")
        return reason if isinstance(reason, str) and reason else "user_stop"

    def update(self, **metrics):
        write_json(self.directory / "training_progress.json",
                   sanitize_value(dict(elapsed_seconds=time.monotonic() - self.started, **metrics)))
