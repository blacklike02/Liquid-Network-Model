"""Launch unattended local recipes; inspect status/results or request a stop.

Only the controller monitors stages. No LLM calls or active chat are involved.

Trust boundary: launching a recipe executes its stage commands with the
caller's privileges, so treat recipes as trusted code.

Grace precondition: stage commands are expected to poll their stop.json at
epoch boundaries, so one epoch must finish well within stop_grace_seconds
for a cooperative stop to land before forced termination.

Exit codes: result.json records a shell-style exit_code (see EXIT_CODES) and
the controller process exits with the same code. The interactive CLI
(launch/status/stop) instead returns small convenience codes (0 ok, 1
failed/error, 2 not finished for result).
"""
from __future__ import annotations

import argparse
import hashlib
import io
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
import uuid

from liquid_lm.job_control import read_json, sanitize_value, write_json
from liquid_lm.job_process import ProcessTree, pdeathsig_preexec

ROOT = Path(__file__).resolve().parent
SCRIPT = Path(__file__).resolve()
TERMINAL = {"completed", "deadline", "stopped", "failed"}
EXIT_CODES = {"completed": 0, "failed": 1, "deadline": 124, "stopped": 130}
MAX_BUDGET_SECONDS = 30 * 24 * 3600  # 30 days
MAX_FINALIZATION_SECONDS = 7 * 24 * 3600
MAX_STOP_GRACE_SECONDS = 24 * 3600
MAX_OUTPUT_LOG_BYTES = 16 * 1024 * 1024
RESERVED_STAGE_NAMES = {"cache", "logs", "log", "status", "result", "recipe",
                        "controller", "stop", "report", "runs", "data", "tests"}
# Heartbeat threshold must exceed the worst-case close()/join() wait so a
# healthy controller finishing a stage is never reported unresponsive.
HEARTBEAT_UNRESPONSIVE_SECONDS = 30


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def redact(text):
    text = text.replace(str(ROOT), "<workspace>")
    text = re.sub(r"[A-Za-z]:[\\/]+Users[\\/]+[^\\/\s]+", "<user-profile>", text)
    return re.sub(r"/home/[^/\s]+", "<user-profile>", text)


def validate_recipe(recipe):
    if not isinstance(recipe, dict):
        raise ValueError("Recipe must be a JSON object")
    if set(recipe) - {"version", "budget_seconds", "finalization_seconds", "stop_grace_seconds", "stages"}:
        raise ValueError("Unknown recipe fields")
    if type(recipe.get("version")) is not int or recipe.get("version") != 1:
        raise ValueError("Recipe version must be the integer 1")
    if len(json.dumps(recipe).encode("utf-8")) > 200000:
        raise ValueError("Recipe exceeds 200000 bytes")
    recipe = json.loads(json.dumps(recipe))
    caps = {"budget_seconds": MAX_BUDGET_SECONDS,
            "finalization_seconds": MAX_FINALIZATION_SECONDS,
            "stop_grace_seconds": MAX_STOP_GRACE_SECONDS}
    for key, default in (("budget_seconds", None), ("finalization_seconds", 120), ("stop_grace_seconds", 60)):
        value = recipe.get(key, default)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value <= 0:
            raise ValueError(f"{key} must be finite and positive")
        if value > caps[key]:
            raise ValueError(f"{key} exceeds the maximum of {caps[key]} seconds")
        recipe[key] = value
    if recipe["budget_seconds"] <= recipe["finalization_seconds"] + recipe["stop_grace_seconds"]:
        raise ValueError("Budget must exceed finalization reserve plus stop grace")
    stages = recipe.get("stages")
    if not isinstance(stages, list) or not 1 <= len(stages) <= 32:
        raise ValueError("Recipe requires 1..32 stages")
    names, finalizing = set(), False
    for stage in stages:
        if not isinstance(stage, dict) or set(stage) - {"name", "phase", "command", "summary"}:
            raise ValueError("Invalid stage fields")
        name = stage.get("name", "")
        if not isinstance(name, str) or not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,47}", name) or name.lower() in names:
            raise ValueError("Stage names must be unique portable directory names")
        if name.upper().split(".")[0] in {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1,10)), *(f"LPT{i}" for i in range(1,10))}:
            raise ValueError("Reserved Windows stage name")
        if name.lower() in RESERVED_STAGE_NAMES:
            raise ValueError(f"Stage name {name!r} is reserved for job control files")
        names.add(name.lower())
        phase = stage.get("phase")
        if phase not in ("train", "finalize") or (finalizing and phase == "train"):
            raise ValueError("All train stages must precede finalize stages")
        finalizing |= phase == "finalize"
        command = stage.get("command")
        if not isinstance(command, list) or not command or any(not isinstance(x, str) or not x or "\0" in x for x in command):
            raise ValueError("Stage command must be a nonempty argument array")
        if len(json.dumps(command)) > 32768:
            raise ValueError("Stage command is too large")
        summary = stage.get("summary", "training_progress.json")
        if (not isinstance(summary, str) or not summary or summary in (".", "./")
                or Path(summary).is_absolute() or Path(summary).drive
                or ".." in Path(summary).parts or Path(summary).parts in ((), (".",))):
            raise ValueError("Summary must be a relative file path inside the stage")
        stage["summary"] = summary
    if len(json.dumps(recipe, ensure_ascii=False, indent=2).encode("utf-8")) > 200000:
        raise ValueError("Normalized recipe exceeds 200000 bytes")
    return recipe


def job_directory(value):
    path = Path(value)
    if not path.is_absolute():
        path = ROOT / path
    resolved = path.resolve()
    if resolved == ROOT or not resolved.is_relative_to(ROOT):
        raise ValueError("Job directories must stay inside the workspace")
    # Reject junctions as well as symlinks before writing through an ancestor.
    for ancestor in (path, *path.parents):
        if ancestor == ROOT.parent:
            break
        if ancestor.exists() and (ancestor.is_symlink() or getattr(ancestor.lstat(), "st_file_attributes", 0) & 0x400):
            raise ValueError("Job directory contains a reparse point or symlink")
    return resolved


def expand(command, directory, stage_dir):
    values = {"{python}": sys.executable, "{repo}": str(ROOT), "{run}": str(directory), "{stage}": str(stage_dir)}
    result = []
    for argument in command:
        for key, value in values.items():
            argument = argument.replace(key, value)
        result.append(argument)
    return result


def pump_output(pipe, log, errors):
    written = 0
    truncated = False
    try:
        with pipe, log:
            while True:
                chunk = pipe.readline(65536)
                if not chunk:
                    break
                text = redact(chunk)
                if written + len(text) > MAX_OUTPUT_LOG_BYTES:
                    if not truncated:
                        log.write("\n... output truncated (size cap reached) ...\n")
                        log.flush()
                        truncated = True
                    continue
                log.write(text)
                log.flush()
                written += len(text)
    except Exception as exc:
        errors.append(str(exc))


def collect_summary(stage_dir, name):
    stage_dir = Path(stage_dir)
    if not isinstance(name, str) or not name or name in (".", "./"):
        raise ValueError("Stage summary must name a file inside the stage")
    path = (stage_dir / name).resolve()
    if not path.is_relative_to(stage_dir.resolve()):
        raise ValueError("Stage summary escaped its directory")
    if path.is_dir():
        raise ValueError("Stage summary must be a file, not a directory")
    try:
        value = read_json(path, limit=4096)
    except (FileNotFoundError, OSError):
        return None
    if not isinstance(value, dict):
        raise ValueError("Stage summary must be a JSON object")
    # Non-finite metrics (NaN/Infinity) become None instead of failing the job.
    return json.loads(redact(json.dumps(sanitize_value(value), ensure_ascii=False, allow_nan=False)))


def publish_result(directory, state):
    state = dict(state, finished_utc=utc_now(),
                 exit_code=EXIT_CODES[state["status"]])
    rows = ["# Echo unattended job", "", f"Status: {state['status']}",
            f"Reason: {state['reason']}", f"Elapsed: {state['elapsed_seconds']:.3f} s", ""]
    for stage in state["stages"]:
        rows.extend([f"- {stage['name']}: {stage['status']}; exit={stage['exit_code']}; log: {stage['log']}"])
    rows.extend(["", "Structured measurements are in result.json. Missing summaries mean no metrics were supplied.", ""])
    # Atomic publish like the JSON snapshots: readers never see a partial report.
    report_tmp = directory / f".report.md.{uuid.uuid4().hex}.tmp"
    try:
        report_tmp.write_text("\n".join(rows), encoding="utf-8")
        os.replace(report_tmp, directory / "report.md")
    finally:
        report_tmp.unlink(missing_ok=True)
    write_json(directory / "result.json", state)
    write_json(directory / "status.json", state)


def acquire_controller_lock(directory):
    """Hold an OS lock on controller.lock for the controller's lifetime.

    The file itself is only a marker; the flock/LockFileEx on the open fd is
    what excludes a second controller, so a stale marker left by a crashed
    controller cannot block a legitimate restart of a new job directory.
    """
    path = directory / "controller.lock"
    stream = path.open("a+", encoding="utf-8")
    try:
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        stream.close()
        raise RuntimeError("Another controller already owns this job directory")
    stream.seek(0)
    stream.truncate()
    stream.write(str(os.getpid()))
    stream.flush()
    return stream


def release_controller_lock(stream):
    if stream is None:
        return
    try:
        if os.name == "nt":
            import msvcrt
            stream.seek(0)
            msvcrt.locking(stream.fileno(), msvcrt.LK_UNLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
    except Exception:
        pass
    try:
        stream.close()
    except Exception:
        pass


def controller(directory, expected_recipe_sha256=None):
    started = time.monotonic()
    state = dict(status="running", reason="running", controller_pid=os.getpid(),
                 started_utc=utc_now(), elapsed_seconds=0, stages=[])
    lock_stream = None
    tree = None
    deadline_reached = False
    hard_deadline = None
    try:
        # A second controller cannot execute an existing recipe again.
        lock_stream = acquire_controller_lock(directory)
        recipe = validate_recipe(read_json(directory / "recipe.json", limit=262144))
        recipe_sha256 = hashlib.sha256(
            json.dumps(recipe, sort_keys=True).encode("utf-8")).hexdigest()
        if expected_recipe_sha256 is not None and recipe_sha256 != expected_recipe_sha256:
            raise ValueError("Recipe changed after launch; refusing to execute a different recipe")
        state.update(budget_seconds=recipe["budget_seconds"], recipe_sha256=recipe_sha256)
        hard_deadline = started + recipe["budget_seconds"]
        train_end = hard_deadline - recipe["finalization_seconds"]
        soft_deadline = train_end - recipe["stop_grace_seconds"]
        for stage in recipe["stages"]:
            if (directory / "stop.json").exists():
                state.update(status="stopped", reason="user_stop")
                break
            now = time.monotonic()
            if stage["phase"] == "train" and (deadline_reached or now >= soft_deadline):
                deadline_reached = True
                state["stages"].append(dict(name=stage["name"], phase=stage["phase"],
                    status="skipped", exit_code=None, log=f"{stage['name']}/output.log",
                    reason="training_deadline"))
                continue
            if now >= hard_deadline:
                state.update(status="deadline", reason="total_deadline")
                break
            stage_dir = directory / stage["name"]
            stage_dir.mkdir()
            command = expand(stage["command"], directory, stage_dir)
            env = dict(os.environ, PYTHONUNBUFFERED="1", PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
                ECHO_JOB_CONTROL_DIR=str(stage_dir),
                TRITON_CACHE_DIR=str(directory / "cache/triton"),
                TORCHINDUCTOR_CACHE_DIR=str(directory / "cache/inductor"))
            log = (stage_dir / "output.log").open("w", encoding="utf-8")
            try:
                tree = ProcessTree([sys.executable, "-u", str(SCRIPT), "_stage", *command],
                    cwd=stage_dir, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
            except BaseException:
                log.close()
                raise
            process = tree.process
            errors = []
            reader = threading.Thread(target=pump_output, args=(
                io.TextIOWrapper(process.stdout, encoding="utf-8", errors="replace"), log, errors), daemon=True)
            reader.start()
            stage_start = time.monotonic()
            reason = None
            stop_started = None
            forced = False
            row = dict(name=stage["name"], phase=stage["phase"], status="running", exit_code=None,
                       log=f"{stage['name']}/output.log")
            state["stages"].append(row)
            # Record wrapper PID/PGID so `stop` can escalate if the controller
            # itself is unresponsive (see request_stop).
            wrapper_pgid = None
            if os.name != "nt":
                try:
                    wrapper_pgid = os.getpgid(process.pid)
                except OSError:
                    wrapper_pgid = process.pid
            state.update(active_stage=stage["name"], wrapper_pid=process.pid,
                         wrapper_pgid=wrapper_pgid, elapsed_seconds=time.monotonic()-started,
                         updated_utc=utc_now(), stop_requested=None)
            try:
                write_json(directory / "status.json", state)
            except Exception:
                pass
            while process.poll() is None:
                now = time.monotonic()
                # User cancellation supersedes any previously requested deadline.
                requested = "user_stop" if (directory / "stop.json").exists() else None
                if requested is None and stage["phase"] == "train" and now >= soft_deadline:
                    requested = "deadline"
                if requested and requested != reason:
                    if requested == "user_stop" and reason == "deadline":
                        # A user stop superseding a deadline gets a fresh grace clock.
                        stop_started = now
                    else:
                        stop_started = now if stop_started is None else stop_started
                    reason = requested
                    remaining_grace = max(0.0, recipe["stop_grace_seconds"] - (now - stop_started))
                    try:
                        write_json(stage_dir / "stop.json",
                                   dict(reason=reason, grace_seconds=remaining_grace))
                    except Exception:
                        pass
                limit = train_end if stage["phase"] == "train" else hard_deadline
                if now >= limit or (stop_started is not None and now-stop_started >= recipe["stop_grace_seconds"]):
                    reason = reason or "deadline"
                    forced = True
                    tree.close()
                    break
                state.update(active_stage=stage["name"], elapsed_seconds=now-started,
                             updated_utc=utc_now(), stop_requested=reason)
                try:
                    write_json(directory / "status.json", state)
                except Exception:
                    pass  # Retry next tick; a transient write failure must not kill the job.
                time.sleep(.25)
            exit_code = process.wait()
            # Close ownership even after success, killing abandoned descendants.
            tree.close()
            tree = None
            reader.join(timeout=5)
            if reader.is_alive() or errors:
                raise RuntimeError("Stage log collection failed: " + "; ".join(errors))
            row.update(exit_code=exit_code, elapsed_seconds=time.monotonic()-stage_start,
                       forced=forced, summary=collect_summary(stage_dir, stage["summary"]))
            with (stage_dir / "output.log").open("rb") as stream:
                stream.seek(0, os.SEEK_END)
                stream.seek(max(0, stream.tell()-2048))
                row["log_tail"] = stream.read().decode("utf-8", errors="replace")
            if (directory / "stop.json").exists():
                row["status"] = "stopped"
                state.update(status="stopped", reason="user_stop")
                break
            if reason == "deadline":
                row["status"] = "deadline"
                deadline_reached = True
                if forced:
                    # Forced stop: finalize only if time remains and a checkpoint
                    # exists; otherwise the hard deadline has passed.
                    if time.monotonic() < hard_deadline and (stage_dir / "best.pt").exists():
                        continue
                    state.update(status="deadline", reason="forced_deadline")
                    break
                # Cooperative deadline stop: a nonzero exit is still a deadline
                # stop (exit code preserved in the row), not a failure. But
                # finalization is unsafe without a checkpoint, so skip it.
                if exit_code and not (stage_dir / "best.pt").exists():
                    state.update(status="deadline", reason="stage_failed_during_stop")
                    break
                continue
            elif exit_code:
                row["status"] = "failed"
                state.update(status="failed", reason="stage_failed")
                break
            else:
                row["status"] = "completed"
        else:
            state.update(status="deadline" if deadline_reached else "completed",
                         reason="training_deadline" if deadline_reached else "all_stages_completed")
    except BaseException as exc:
        state.update(status="failed", reason="controller_error", error=redact(str(exc)))
        if state["stages"] and state["stages"][-1]["status"] == "running":
            state["stages"][-1]["status"] = "failed"
    finally:
        try:
            if tree is not None:
                tree.close()
        finally:
            state.update(elapsed_seconds=time.monotonic()-started)
            if hard_deadline is not None:
                state["deadline_overrun_seconds"] = max(0, time.monotonic()-hard_deadline)
            state.pop("active_stage", None)
            state.pop("wrapper_pid", None)
            state.pop("wrapper_pgid", None)
            try:
                # Only the lock owner publishes; a duplicate controller that
                # failed to acquire the lock must not overwrite the owner's result.
                if lock_stream is not None:
                    publish_result(directory, state)
            finally:
                release_controller_lock(lock_stream)
    # Controller process exit mirrors result.json's exit_code (see EXIT_CODES).
    return EXIT_CODES.get(state["status"], 1)


def launch(recipe_path, directory, startup_seconds=5):
    print("warning: launching executes the recipe's stage commands as trusted code",
          file=sys.stderr)
    recipe = validate_recipe(read_json(recipe_path, limit=262144))
    recipe_sha256 = hashlib.sha256(
        json.dumps(recipe, sort_keys=True).encode("utf-8")).hexdigest()
    directory.parent.mkdir(parents=True, exist_ok=True)
    directory.mkdir()  # Never overwrite or implicitly resume an existing job.
    write_json(directory / "recipe.json", recipe)
    write_json(directory / "status.json", dict(status="starting", created_utc=utc_now()))
    env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1")
    kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP} if os.name == "nt" else {"start_new_session": True}
    try:
        with (directory / "controller.log").open("w", encoding="utf-8") as log:
            process = subprocess.Popen([sys.executable, "-u", str(SCRIPT), "_run", str(directory), recipe_sha256],
                cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT,
                env=env, close_fds=True, **kwargs)
    except OSError as exc:
        publish_result(directory, dict(status="failed", reason="launch_failed", elapsed_seconds=0,
                       error=redact(str(exc)), stages=[]))
        raise
    end = time.monotonic() + startup_seconds
    while time.monotonic() < end:
        state = read_json(directory / "status.json", limit=262144)
        if "active_stage" in state or state["status"] in TERMINAL:
            return state
        if process.poll() is not None:
            raise RuntimeError("Controller exited before startup; inspect controller.log")
        time.sleep(.1)
    # Do not leave an uncertain launch running without an explicit stop request.
    write_json(directory / "stop.json", dict(reason="user_stop", requested_utc=utc_now()))
    # If the controller never confirms startup, publish a terminal result so
    # callers are not left waiting on a job that will never report.
    try:
        current = read_json(directory / "status.json", limit=262144)
    except Exception:
        current = {}
    if current.get("status") not in TERMINAL and process.poll() is None:
        publish_result(directory, dict(status="failed", reason="startup_timeout",
                       elapsed_seconds=0, stages=[], controller_pid=process.pid))
    raise TimeoutError("Startup was not confirmed; stop requested; inspect job status")


def _pid_alive(pid):
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    if os.name == "nt":
        import ctypes as c
        from ctypes import wintypes as w
        api = c.WinDLL("kernel32", use_last_error=True)
        api.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
        api.OpenProcess.restype = w.HANDLE
        api.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
        api.WaitForSingleObject.restype = w.DWORD
        api.CloseHandle.argtypes = [w.HANDLE]
        handle = api.OpenProcess(0x100000, False, pid)  # QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        try:
            return api.WaitForSingleObject(handle, 0) == 258  # WAIT_TIMEOUT
        finally:
            api.CloseHandle(handle)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    try:
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        return stat.rsplit(")", 1)[1].split()[0] != "Z"
    except Exception:
        return True


def _pid_identity_ok(pid, expected_names):
    """Verify a recorded PID still belongs to an expected process image.

    status.json is attacker-writable inside a job directory; killing by
    bare PID from that file could terminate an unrelated process after
    PID reuse or tampering. Require the live image name to match one of
    the expected controller/wrapper images before any termination.
    """
    if not isinstance(pid, int) or isinstance(pid, bool) or pid <= 0:
        return False
    try:
        if os.name == "nt":
            import ctypes as c
            from ctypes import wintypes as w
            api = c.WinDLL("kernel32", use_last_error=True)
            api.OpenProcess.argtypes = [w.DWORD, w.BOOL, w.DWORD]
            api.OpenProcess.restype = w.HANDLE
            api.QueryFullProcessImageNameW.argtypes = [w.HANDLE, w.DWORD, w.LPWSTR, w.PDWORD]
            api.QueryFullProcessImageNameW.restype = w.BOOL
            api.CloseHandle.argtypes = [w.HANDLE]
            handle = api.OpenProcess(0x1000, False, pid)  # QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                size = w.DWORD(1024)
                buf = c.create_unicode_buffer(1024)
                if not api.QueryFullProcessImageNameW(handle, 0, buf, c.byref(size)):
                    return False
                image = Path(buf.value).name.lower()
            finally:
                api.CloseHandle(handle)
        else:
            image = Path(f"/proc/{pid}/comm").read_text(
                encoding="utf-8", errors="replace").strip().lower()
    except Exception:
        return False
    return image in expected_names


def _terminate_pid(pid, force=False):
    if not _pid_alive(pid):
        return
    try:
        if os.name == "nt":
            subprocess.run(["taskkill", "/PID", str(pid)] + (["/F"] if force else []),
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=10)
        else:
            import signal as _signal
            os.kill(pid, _signal.SIGKILL if force else _signal.SIGTERM)
    except Exception:
        pass


def _terminate_pgid(pgid):
    if os.name == "nt" or not isinstance(pgid, int) or isinstance(pgid, bool) or pgid <= 0:
        return
    import signal as _signal
    try:
        os.killpg(pgid, _signal.SIGKILL)
    except Exception:
        pass


def request_stop(directory):
    """Write stop.json, wait the recipe grace, then escalate to recorded PIDs.

    Never restarts anything. Escalation only terminates the controller (and,
    if it stays unresponsive, the recorded stage wrapper group).
    """
    if not (directory / "recipe.json").is_file():
        raise ValueError("Not an Echo job directory")
    write_json(directory / "stop.json", dict(reason="user_stop", requested_utc=utc_now()))
    grace = 60
    controller_pid = wrapper_pid = wrapper_pgid = None
    try:
        recipe = validate_recipe(read_json(directory / "recipe.json", limit=262144))
        grace = float(recipe.get("stop_grace_seconds", 60))
    except Exception:
        pass
    try:
        status = read_json(directory / "status.json", limit=262144)
        controller_pid = status.get("controller_pid")
        wrapper_pid = status.get("wrapper_pid")
        wrapper_pgid = status.get("wrapper_pgid")
    except Exception:
        pass
    end = time.monotonic() + grace
    while time.monotonic() < end:
        if (directory / "result.json").exists():
            return
        if controller_pid is not None and not _pid_alive(controller_pid):
            return
        time.sleep(.1)
    if (directory / "result.json").exists():
        return
    # Controller ignored the cooperative stop: terminate it, then its stage group.
    # PIDs come from a writable status.json: verify process identity first so
    # a tampered/reused PID cannot aim termination at an unrelated process.
    python_images = {"python.exe", "pythonw.exe", "python", "python3"}
    if controller_pid is not None and _pid_identity_ok(controller_pid, python_images):
        _terminate_pid(controller_pid)
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline and _pid_alive(controller_pid):
            time.sleep(.1)
        if _pid_alive(controller_pid) and _pid_identity_ok(controller_pid, python_images):
            _terminate_pid(controller_pid, force=True)
    if wrapper_pgid is not None and _pid_identity_ok(wrapper_pgid, python_images):
        _terminate_pgid(wrapper_pgid)
    elif wrapper_pid is not None and _pid_identity_ok(wrapper_pid, python_images):
        _terminate_pid(wrapper_pid, force=True)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "_stage":
        if sys.stdin.buffer.readline() != b"START\n":
            return 1
        if os.name == "posix":
            # Wrapper death (incl. controller PDEATHSIG) kills the stage child.
            import signal as _signal
            try:
                import ctypes
                libc = ctypes.CDLL("libc.so.6", use_errno=True)
                libc.prctl(1, int(_signal.SIGKILL), 0, 0, 0)  # PR_SET_PDEATHSIG
            except Exception:
                pass
        return subprocess.call(argv[1:], stdin=subprocess.DEVNULL)
    if argv and argv[0] == "_run":
        try:
            expected = argv[2] if len(argv) > 2 else None
            return controller(job_directory(argv[1]), expected)
        except (OSError, ValueError, KeyError) as exc:
            print(redact(str(exc)), file=sys.stderr)
            return 1
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    launch_parser = sub.add_parser("launch")
    launch_parser.add_argument("--recipe", type=Path, required=True)
    launch_parser.add_argument("--run-dir", default=None)
    for name in ("status", "result", "stop"):
        sub.add_parser(name).add_argument("run_dir")
    args = parser.parse_args(argv)
    try:
        if args.action == "launch":
            name = args.run_dir or f"runs/job_{datetime.now(timezone.utc):%Y%m%d_%H%M%S}_{uuid.uuid4().hex[:6]}"
            directory = job_directory(name)
            state = launch(args.recipe, directory)
            print(json.dumps(dict(run_dir=directory.relative_to(ROOT).as_posix(), **state), ensure_ascii=False))
            return int(state["status"] == "failed")
        directory = job_directory(args.run_dir)
        if args.action == "stop" and not (directory / "result.json").exists():
            request_stop(directory)
        path = directory / ("result.json" if (directory / "result.json").exists() else "status.json")
        state = read_json(path, limit=262144)
        if state["status"] not in TERMINAL:
            if args.action == "stop":
                state["stop_requested"] = "user_stop"
            if args.action == "status" and state.get("active_stage"):
                active = state["active_stage"]
                valid = False
                try:
                    recipe = validate_recipe(read_json(directory / "recipe.json", limit=262144))
                    valid = active in {s["name"] for s in recipe["stages"]}
                except Exception:
                    valid = False
                stage_dir = (directory / active).resolve()
                if valid and stage_dir.is_relative_to(directory.resolve()):
                    try:
                        state["progress"] = collect_summary(stage_dir, "training_progress.json")
                    except Exception:
                        state["progress"] = None
                else:
                    state["progress"] = None
                    state["active_stage_invalid"] = True
            updated = state.get("updated_utc", state.get("created_utc"))
            if updated:
                age = (datetime.now(timezone.utc)-datetime.fromisoformat(updated)).total_seconds()
                state["heartbeat_age_seconds"] = round(age, 1)
                state["controller_unresponsive"] = age > HEARTBEAT_UNRESPONSIVE_SECONDS
        if args.action == "result" and state["status"] not in TERMINAL:
            print(json.dumps(dict(status="not_finished", job=state), ensure_ascii=False))
            return 2
        print(json.dumps(state, ensure_ascii=False))
        return int(state["status"] == "failed")
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        print(redact(str(exc)), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
