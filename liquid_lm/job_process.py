"""Own and terminate a stage's process tree, including orphaned descendants.

Windows: a Job Object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE owns the whole
tree, so closing it terminates every descendant even if the controller dies.

POSIX has no equivalent container. The controller therefore asks the kernel
(PR_SET_PDEATHSIG) to deliver SIGTERM to the stage wrapper when the controller
dies, and the wrapper applies the same mechanism (SIGKILL) to the stage child,
so the chain controller -> wrapper -> stage propagates termination. A /proc
ancestry sweep in close() is a fallback for descendants that changed process
group. Limitation: a descendant that double-forks, calls setsid, and is
reparented to init before the sweep can still escape both mechanisms.
"""
from __future__ import annotations

import os
import signal
import subprocess


def pdeathsig_preexec(sig):
    """Return a preexec_fn asking the kernel to signal this child if its parent dies."""
    parent_pid = os.getpid()

    def preexec():
        try:
            import ctypes
            try:
                libc = ctypes.CDLL("libc.so.6", use_errno=True)
            except OSError:
                libc = ctypes.CDLL(None, use_errno=True)
            if libc.prctl(1, int(sig), 0, 0, 0) != 0:  # PR_SET_PDEATHSIG
                os._exit(127)
        except Exception:
            os._exit(127)
        # Close the race where the parent died between fork and prctl.
        if os.getppid() != parent_pid:
            os._exit(127)

    return preexec


class ProcessTree:
    """A stage starts behind an stdin gate until ownership is established."""
    def __init__(self, command, **kwargs):
        self.process = None
        self.job = None
        if os.name == "nt":
            self._create_windows_job()
        elif os.name == "posix" and "preexec_fn" not in kwargs:
            # Controller death -> SIGTERM to the wrapper; the wrapper's own
            # PDEATHSIG (set in echo_jobs._stage) propagates SIGKILL to the stage.
            kwargs["preexec_fn"] = pdeathsig_preexec(signal.SIGTERM)
        try:
            self.process = subprocess.Popen(command, stdin=subprocess.PIPE,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name == "nt" else 0,
                start_new_session=os.name != "nt", **kwargs)
            if self.job is not None:
                self._assign_windows_job()
            self.process.stdin.write(b"START\n")
            self.process.stdin.close()
        except BaseException:
            self.close()
            raise

    def _create_windows_job(self):
        import ctypes as c
        from ctypes import wintypes as w

        class Basic(c.Structure):
            _fields_ = [("process_time", c.c_int64), ("job_time", c.c_int64),
                ("flags", w.DWORD), ("min_ws", c.c_size_t), ("max_ws", c.c_size_t),
                ("active", w.DWORD), ("affinity", c.c_size_t),
                ("priority", w.DWORD), ("scheduling", w.DWORD)]

        class IO(c.Structure):
            _fields_ = [(name, c.c_uint64) for name in ("read_ops", "write_ops", "other_ops",
                                                       "read_bytes", "write_bytes", "other_bytes")]

        class Extended(c.Structure):
            _fields_ = [("basic", Basic), ("io", IO), ("process_memory", c.c_size_t),
                ("job_memory", c.c_size_t), ("peak_process", c.c_size_t), ("peak_job", c.c_size_t)]

        self.api = c.WinDLL("kernel32", use_last_error=True)
        for name, restype, argtypes in (
            ("CreateJobObjectW", w.HANDLE, [c.c_void_p, w.LPCWSTR]),
            ("SetInformationJobObject", w.BOOL, [w.HANDLE, c.c_int, c.c_void_p, w.DWORD]),
            ("AssignProcessToJobObject", w.BOOL, [w.HANDLE, w.HANDLE]),
            ("OpenProcess", w.HANDLE, [w.DWORD, w.BOOL, w.DWORD]),
            ("CloseHandle", w.BOOL, [w.HANDLE]),
        ):
            function = getattr(self.api, name)
            function.restype, function.argtypes = restype, argtypes
        self.job = self.api.CreateJobObjectW(None, None)
        if not self.job:
            raise c.WinError(c.get_last_error())
        limits = Extended()
        limits.basic.flags = 0x2000  # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not self.api.SetInformationJobObject(self.job, 9, c.byref(limits), c.sizeof(limits)):
            error = c.WinError(c.get_last_error())
            self.api.CloseHandle(self.job)
            self.job = None
            raise error

    def _assign_windows_job(self):
        import ctypes as c
        handle = self.api.OpenProcess(0x0101, False, self.process.pid)  # SET_QUOTA | TERMINATE
        if not handle:
            raise c.WinError(c.get_last_error())
        try:
            if not self.api.AssignProcessToJobObject(self.job, handle):
                raise c.WinError(c.get_last_error())
        finally:
            self.api.CloseHandle(handle)

    def _posix_descendants(self, root_pid):
        """All descendants of root_pid found by scanning /proc (fallback sweep)."""
        children = {}
        try:
            entries = os.listdir("/proc")
        except OSError:
            return []
        for entry in entries:
            if not entry.isdigit():
                continue
            try:
                with open(f"/proc/{entry}/stat", "rb") as stream:
                    data = stream.read().decode("utf-8", errors="replace")
                # comm may contain spaces/parens; fields after the last ')' are ppid/pgrp.
                rest = data.rsplit(")", 1)[1].split()
                ppid = int(rest[1])
            except (OSError, ValueError, IndexError):
                continue
            children.setdefault(ppid, []).append(int(entry))
        found, stack = [], list(children.get(root_pid, []))
        while stack:
            pid = stack.pop()
            found.append(pid)
            stack.extend(children.get(pid, []))
        return found

    def close(self):
        """Terminate the tree; never raises so callers can always publish results."""
        try:
            if self.job is not None:
                try:
                    self.api.CloseHandle(self.job)
                except Exception:
                    pass
                self.job = None
            elif os.name != "nt" and self.process is not None:
                # Sweep descendants first (covers setsid escapes), then the group.
                for pid in self._posix_descendants(self.process.pid):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass
                try:
                    os.killpg(self.process.pid, signal.SIGKILL)
                except (ProcessLookupError, PermissionError, OSError):
                    pass
                for pid in self._posix_descendants(self.process.pid):
                    try:
                        os.kill(pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError, OSError):
                        pass
            if self.process is not None:
                try:
                    if self.process.poll() is None:
                        self.process.kill()
                except Exception:
                    pass
                try:
                    self.process.wait(timeout=10)
                except Exception:
                    pass
                try:
                    if self.process.stdin is not None:
                        self.process.stdin.close()
                except Exception:
                    pass
        except Exception:
            pass
