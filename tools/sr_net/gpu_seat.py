"""The GPU trainer of a MinerNode: the UNCHANGED seat path of the R18 harness, launched by the miner ITSELF.

In R18 / R18-B the central driver built every start bundle, shipped it to both boxes and launched both seats. Here the
miner builds its OWN bundle from what it derived (theta_r, its start state, SR.seat_rows) with
start_bundle.bundle_from_job and runs the seat entry script as a local child process:
    tools/sr_seat.py run --box 5090|4060 --bundle DIR --out-dir DIR
(PUBLIC 3.10.0: the public seat on the public GLM runner, glm-node/lib/runner/glm47_h1x_chain.py, for both card
classes; the private build's R18 seat scripts are not shipped.) The seat keeps the fingerprint refusal, the vram_policy
check of the recipe's vram_cap_gb, the runner's own --vram-cap (set before the first CUDA call), the RAM start floor
and the 2 s floor watchdog.

Before launch, the miner waits until no process matching `busy_patterns` holds the GPU (the owner's SRBMiner is
stopped by its keeper once the HOLD file exists; this trainer never stops anything itself).
"""
from __future__ import annotations

import os
import subprocess
import sys
import time

from neura_l1 import shared_round as SR
from shared_round_shadow import seat_adapter as SA
from shared_round_shadow import start_bundle as SB

from . import procbind as PB

HERE = os.path.dirname(os.path.abspath(__file__))
PUBLIC_SEAT = os.path.join(os.path.dirname(HERE), "sr_seat.py")
ENTRY = {"5090": PUBLIC_SEAT, "4060": PUBLIC_SEAT}           # PUBLIC 3.10.0 (see the module docstring)
SEAT_TIMEOUT_S = {"5090": 3.5 * 3600, "4060": 5.5 * 3600}       # R18's registered seat timeouts


def gpu_process_names(smi="nvidia-smi", run=subprocess.run):
    """Process names holding the GPU, or None when the query failed (a failed query is NEVER 'free')."""
    try:
        p = run([smi, "--query-compute-apps=pid,process_name", "--format=csv,noheader"], capture_output=True,
                encoding="utf-8", errors="replace", timeout=60,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    return [ln.replace("\r", "").strip() for ln in (p.stdout or "").split("\n") if ln.replace("\r", "").strip()]


def card_mem(smi="nvidia-smi", run=subprocess.run):
    """(used GiB, total GiB) of GPU 0, or None when the query failed (a failed query is NEVER 'free')."""
    try:
        p = run([smi, "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"], capture_output=True,
                encoding="utf-8", errors="replace", timeout=60,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.SubprocessError):
        return None
    if p.returncode != 0:
        return None
    for ln in (p.stdout or "").replace("\r", "").split("\n"):
        parts = [x.strip() for x in ln.split(",")]
        try:
            return float(parts[0]) / 1024.0, float(parts[1]) / 1024.0
        except (ValueError, IndexError):
            continue
    return None


def owner_share_check(seat_gib, margin_gib, mem_fn=card_mem):
    """All-in-one node (fix 1, owner 2026-12-05): a callable -> None (the seat may start: the card keeps the owner's
    8 GiB after adding the seat's card-level footprint) or the refusal reason. 8 GB class: always None (no owner share;
    the busy-pattern wait and the lease govern it)."""
    import vram_policy as VP

    def check():
        m = mem_fn()
        if m is None:
            return "nvidia-smi query failed (a failed check, not an idle GPU)"
        return VP.owner_share_refusal(m[1], m[0], seat_gib, margin_gib=margin_gib)
    return check


def gpu_busy(names, patterns):
    """Pure predicate: True (busy) when the query failed or any process name contains a pattern (case-blind)."""
    if names is None:
        return True
    low = [n.lower() for n in names]
    return any(p.lower() in n for p in patterns for n in low)


class SeatRunnerTrainer:
    """callable(SeatJob) -> SeatOutput through the real seat entry script on this box."""

    def __init__(self, box, recipe, fingerprint, workdir, *, python=None, entry=None, timeout_s=None,
                 busy_patterns=(), busy_wait_s=1800, spawn=PB.run_bound, names_fn=gpu_process_names,
                 sleep=time.sleep, log=print, lease=None, vram_check=None):
        if box not in ENTRY:
            raise ValueError("box must be 5090 or 4060")
        SB.check_recipe(recipe)
        self.box, self.recipe, self.fp, self.dir = box, dict(recipe), fingerprint, workdir
        self.python = python or sys.executable
        self.entry = entry or ENTRY[box]
        self.timeout_s = float(timeout_s or SEAT_TIMEOUT_S[box])
        self.busy_patterns, self.busy_wait_s = tuple(busy_patterns), float(busy_wait_s)
        self.spawn, self.names_fn, self.sleep, self.log = spawn, names_fn, sleep, log
        self.lease = lease              # all-in-one node: a gpu_lease.GpuLease (None = no time-slicing, unchanged)
        self.vram_check = vram_check    # all-in-one node: owner_share_check(...) (None = no VRAM gate, unchanged)

    def command(self, bundle_dir, out_dir):
        return [self.python, self.entry, "run", "--box", self.box, "--bundle", bundle_dir, "--out-dir", out_dir]

    def _wait_gpu(self):
        if not self.busy_patterns:
            return
        t0 = time.time()
        while True:
            names = self.names_fn()
            if not gpu_busy(names, self.busy_patterns):
                self.log("[seat] GPU free of %s (processes: %s)" % (list(self.busy_patterns), names))
                return
            if time.time() - t0 > self.busy_wait_s:
                raise RuntimeError("GPU still busy with %s after %d s (query: %s): seat not launched"
                                   % (list(self.busy_patterns), self.busy_wait_s, names))
            self.log("[seat] GPU busy / query failed (%s): waiting" % (names,))
            self.sleep(30)

    def _wait_vram(self):
        """Wait until adding the seat keeps the owner's share (all-in-one node, fix 1); never start without it."""
        if self.vram_check is None:
            return
        t0 = time.time()
        while True:
            why = self.vram_check()
            if why is None:
                return
            if time.time() - t0 > self.busy_wait_s:
                raise RuntimeError("seat not launched: owner VRAM share would be breached for %d s: %s"
                                   % (self.busy_wait_s, why))
            self.log("[seat] waiting: %s" % why)
            self.sleep(30)

    def __call__(self, job):
        b = SB.bundle_from_job(job, recipe=self.recipe, det_fingerprint=self.fp, holder=job.holder_device)
        rd = os.path.join(self.dir, "r%04d" % job.r)
        bd, od = os.path.join(rd, "bundle"), os.path.join(rd, "seat")
        os.makedirs(od, exist_ok=True)
        SB.write_bundle(bd, b)
        self._wait_gpu()
        env = dict(os.environ, NEURAHASH_SHARED_ROUND="shadow")
        env.pop("CUDA_VISIBLE_DEVICES", None)
        if self.lease is not None:
            self.lease.miner_enter(wait_s=self.busy_wait_s, log=self.log)
        try:
            self._wait_vram()                              # after the lease: the GPU validator has left the card
            with open(os.path.join(rd, "seat.out"), "ab") as lf:
                p = self.spawn(self.command(bd, od), env=env, stdout=lf, stderr=subprocess.STDOUT,
                               timeout=self.timeout_s, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        finally:
            if self.lease is not None:
                self.lease.miner_exit()
        path = os.path.join(od, SA.seat_file_name(job.r, job.seat, job.role, job.miner))
        if not os.path.exists(path):
            raise RuntimeError("seat produced no output (exit %s): see %s" % (getattr(p, "returncode", None),
                                                                              os.path.join(rd, "seat.out")))
        out = SA.load_seat_output(path)                    # the ARTEFACT decides, not the exit code
        if out.meta.get("bundle_id") != b.bundle_id or out.meta.get("start_state_sha") != job.start_state_sha:
            raise RuntimeError("seat output was not made from this round's bundle")
        if int(out.state_after["t"]) != b.t + job.h_steps:
            raise RuntimeError("seat output state t %s != %d" % (out.state_after["t"], b.t + job.h_steps))
        if SR.leaf_sha(out.leaf) != out.meta.get("leaf_sha"):
            raise RuntimeError("seat output leaf does not hash to its recorded leaf_sha")
        return out
