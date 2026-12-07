"""Bind a child process to THIS process, so the child cannot outlive it (3.10.2).

Windows: the child goes into a job object with JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE; the handle is held open for this
process's lifetime, so when this process ends for ANY reason (exit, crash, os._exit, taskkill /F) the system closes the
handle and kills the child. Elsewhere: a no-op (callers keep killing children explicitly).

Used at both levels of a GPU seat:
  * tools/sr_net/gpu_seat.py: the miner binds its tools/sr_seat.py child (3.10.2: before, stopping a miner left the seat
    and its GLM runner running, ~17 GB of VRAM on the 5090);
  * tools/sr_seat.py: the seat binds its GLM runner (3.10.0, e031103).
Stdlib only.
"""
import os
import subprocess

_JOB_HANDLES = []                                        # Windows job objects, held open for this process's lifetime


def bind_to_this_process(proc):
    """True when `proc` is now killed together with this process (Windows job object), else False."""
    if os.name != "nt":
        return False
    try:
        import ctypes
        from ctypes import wintypes
        k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        k32.CreateJobObjectW.restype = wintypes.HANDLE
        k32.OpenProcess.restype = wintypes.HANDLE

        class LIMIT(ctypes.Structure):
            _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64), ("PerJobUserTimeLimit", ctypes.c_int64),
                        ("LimitFlags", wintypes.DWORD), ("MinimumWorkingSetSize", ctypes.c_size_t),
                        ("MaximumWorkingSetSize", ctypes.c_size_t), ("ActiveProcessLimit", wintypes.DWORD),
                        ("Affinity", ctypes.c_size_t), ("PriorityClass", wintypes.DWORD),
                        ("SchedulingClass", wintypes.DWORD)]

        class IOC(ctypes.Structure):
            _fields_ = [(n, ctypes.c_uint64) for n in ("ReadOperationCount", "WriteOperationCount",
                                                         "OtherOperationCount", "ReadTransferCount",
                                                         "WriteTransferCount", "OtherTransferCount")]

        class EXT(ctypes.Structure):
            _fields_ = [("BasicLimitInformation", LIMIT), ("IoInfo", IOC), ("ProcessMemoryLimit", ctypes.c_size_t),
                        ("JobMemoryLimit", ctypes.c_size_t), ("PeakProcessMemoryUsed", ctypes.c_size_t),
                        ("PeakJobMemoryUsed", ctypes.c_size_t)]

        job = k32.CreateJobObjectW(None, None)
        if not job:
            return False
        info = EXT()
        info.BasicLimitInformation.LimitFlags = 0x2000                    # JOB_OBJECT_LIMIT_KILL_ON_JOB_CLOSE
        if not k32.SetInformationJobObject(wintypes.HANDLE(job), 9, ctypes.byref(info), ctypes.sizeof(info)):
            k32.CloseHandle(wintypes.HANDLE(job))
            return False
        h = k32.OpenProcess(0x0001 | 0x0100, False, int(proc.pid))       # PROCESS_TERMINATE | PROCESS_SET_QUOTA
        ok = bool(h) and bool(k32.AssignProcessToJobObject(wintypes.HANDLE(job), wintypes.HANDLE(h)))
        if h:
            k32.CloseHandle(wintypes.HANDLE(h))
        if not ok:
            k32.CloseHandle(wintypes.HANDLE(job))
            return False
        _JOB_HANDLES.append(job)                                          # never closed: closing kills the child
        return True
    except Exception:                                                     # noqa: BLE001
        return False


def run_bound(cmd, *, timeout=None, popen=subprocess.Popen, bind=bind_to_this_process, **popen_kw):
    """subprocess.run(cmd, timeout=...) with the child bound to this process. On a timeout the child is killed and
    subprocess.TimeoutExpired is raised, as subprocess.run does. Returns a CompletedProcess (no captured output)."""
    p = popen(cmd, **popen_kw)
    bind(p)
    try:
        code = p.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        p.kill()
        p.wait()
        raise
    return subprocess.CompletedProcess(cmd, code)
