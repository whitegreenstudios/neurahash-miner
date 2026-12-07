"""File lease that lets ONE GPU be time-sliced between a node's miner seat and its GPU validator (all-in-one node,
tools/neura_node.py). Default OFF: nothing creates or reads these files unless a lease directory is given.

Files in the lease directory (local disk of one box, never the relay):
  miner.want     the miner's seat wants the GPU (written before it waits, removed when its seat process exits)
  miner.busy     the miner's seat process is running
  validator.busy the GPU validator child holds the card (written by the supervisor BEFORE it starts the child,
                 removed after the child exited)
Rules (the miner always wins):
  * the supervisor never starts a GPU validator while miner.want or miner.busy exists;
  * the supervisor stops a running GPU validator as soon as miner.want appears;
  * the miner's seat waits only for validator.busy to disappear (bounded: the supervisor's poll + one child stop),
    then launches. A stale validator.busy (its pid gone) is ignored after `stale_s`.
"""
from __future__ import annotations

import json
import os
import time

WANT, MBUSY, VBUSY = "miner.want", "miner.busy", "validator.busy"


class GpuLease:
    def __init__(self, path, *, clock=time.time, sleep=time.sleep, pid_alive=None, stale_s=900.0):
        self.dir = path
        os.makedirs(path, exist_ok=True)
        self.clock, self.sleep, self.stale_s = clock, sleep, float(stale_s)
        self.pid_alive = pid_alive or _pid_alive

    def _p(self, name):
        return os.path.join(self.dir, name)

    def _put(self, name, pid=None):
        tmp = self._p(name + ".tmp")
        with open(tmp, "w", encoding="ascii") as f:
            json.dump({"pid": int(pid if pid is not None else os.getpid()), "t": self.clock()}, f)
        os.replace(tmp, self._p(name))

    def _drop(self, name):
        try:
            os.remove(self._p(name))
        except OSError:
            pass

    def _held(self, name):
        try:
            with open(self._p(name), encoding="ascii") as f:
                d = json.load(f)
        except (OSError, ValueError):
            return False
        if self.pid_alive(int(d.get("pid", -1))):
            return True
        return self.clock() - float(d.get("t", 0)) < self.stale_s    # a dead holder still counts for stale_s

    # miner side ---------------------------------------------------------------------------------------
    def miner_enter(self, wait_s=1800.0, poll_s=2.0, log=print):
        """Announce the seat, wait for the GPU validator to leave, mark the seat busy. Raises after wait_s."""
        self._put(WANT)
        t0 = self.clock()
        while self._held(VBUSY):
            if self.clock() - t0 > wait_s:
                self._drop(WANT)
                raise RuntimeError("GPU validator still holds the card after %d s: seat not launched" % wait_s)
            log("[lease] GPU validator holds the card: the seat waits")
            self.sleep(poll_s)
        self._put(MBUSY)

    def miner_exit(self):
        self._drop(MBUSY)
        self._drop(WANT)

    def miner_wants(self):
        return self._held(WANT) or self._held(MBUSY)

    # supervisor side ----------------------------------------------------------------------------------
    def validator_take(self, pid=None):
        """True and the lease written iff the miner neither wants nor holds the card."""
        if self.miner_wants():
            return False
        self._put(VBUSY, pid)
        if self.miner_wants():                  # the miner announced in between: back off (miner wins)
            self._drop(VBUSY)
            return False
        return True

    def validator_retag(self, pid):
        """Record the validator CHILD's pid (written after spawn): a supervisor crash leaves a lease that stays
        held while that child lives."""
        if pid is not None and self._held(VBUSY):
            self._put(VBUSY, pid)

    def validator_release(self):
        self._drop(VBUSY)

    def validator_holds(self):
        return self._held(VBUSY)


def _pid_alive(pid):
    if pid <= 0:
        return False
    if os.name == "nt":
        import ctypes
        h = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)      # PROCESS_QUERY_LIMITED_INFORMATION
        if not h:
            return False
        code = ctypes.c_ulong()
        ok = ctypes.windll.kernel32.GetExitCodeProcess(h, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(h)
        return bool(ok) and code.value == 259                           # STILL_ACTIVE
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False
