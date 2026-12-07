"""NeuraHash ALL-IN-ONE NODE (supervisor): one program every miner runs -- GPU miner, validator, and the
coordinator's former jobs shared out by protocol (rotating closer with hand-over). TEST-ONLY, DEFAULT OFF.

Design: docs/research/ALL_IN_ONE_NODE_DESIGN_2026-12-03.md. Owner approval 2026-12-03 ("validator, coordinator
and miner built all in one for every miner?" -> "yes"; "validator oso run in gpu ... all in one all running gpu").

What this file does
  * profile the box (RAM, cores, CPU vendor, GPU name + VRAM) WITHOUT initialising CUDA (nvidia-smi only);
  * PLAN the children: the GPU miner seat (VRAM cap), the shared-round validator (closer duties, CPU, tiny), and the
    S1 attester in one of four modes -- gpu-concurrent | gpu-timeslice | cpu-full | light -- with the GPU as the
    primary path, CPU full as the fallback, light (no model) on small PCs;
  * gate every mode on a START-UP SELF-CHECK: the shared-round KAT (GO line) always; Intel CPU full needs the
    cpu-repro strict-scalar self-check; a GPU validator needs the recorded GPU agreement verdict for its GPU class
    (glm_s1_gpu_agreement.py, variant "node", verdict GPU_AGREES) and a GPU determinism self-check at start;
  * supervise: start children (CPU children at below-normal priority, CUDA hidden), restart crashed ones with a
    backoff, time-slice the GPU through sr_net.gpu_lease (the miner always wins), stop on the STOP file.

Everything refuses unless NEURAHASH_SHARED_ROUND=shadow. The S1 attester child is always started with --no-publish
in this build (its verdicts are local evidence only; publishing is a later, owner-gated step).

Subcommands
  plan          print the plan for this box (or --profile-json FILE) as JSON (dry run, starts nothing)
  genesis       sr_miner genesis for N all-in-one nodes, from the ALL-IN-ONE TEMPLATE (owner 2026-12-04): closer
                hand-over --closer-handover 60,600, --close-wait 60, --bind-nodes, and the re-vote rule
                --revote-view 180 (owner 2026-12-05; the floor is close_wait_s 60 + handover_s 60 = 120, at which a
                closer failure after the header always VOIDs). Any of them given on the command line wins;
                --revote-view 0 turns re-vote off. Fewer --miners labels than --validators: validator-i runs the i-th
                label and the rest are VALIDATOR-ONLY nodes (--bind 0=label0,...). The P1 constraints (equal stakes,
                constant odd eligible count, e.g. 6 bound nodes) are checked by sr_net.core.check_manifest: genesis
                refuses otherwise.
  run           run one node: self-tests, plan, children, supervision. The work directory holds the node's state
                (round.json, revote.json); it must be DURABLE: a path under a temp folder is refused
                (--allow-temp-workdir is for tests only), and the default is D:/neura_node/<run_tag>. --theta0 and
                --keep-free-gib are passed to the sr_miner children (round validator + miner).
  record-agreement   store a glm_s1_gpu_agreement.py report as the agreement record of a GPU class; the record
                carries the class's GPU tolerance (REGISTERED_GPU_TOLERANCES, e.g. rtx5090 gain 9e-6 / z 0.3, or
                --gpu-tolerance-gain/-z); the GPU shadow comparison uses it, and still reports the CPU rule
  gpu-validator-child   (internal) apply the GPU validator's numerics, then run glm_s1_attester.main
"""
from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import asdict, dataclass

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

# ---------------------------------------------------------------------------------------------- budgets
# The card rule (owner share on >= 9 GiB cards, the standing 6.5 GiB cap on the 8 GB class) lives in ONE place,
# tools/vram_policy.py, shared with glm_s1_attester.py (--device cuda cap) and glm_s1_gpu_agreement.py (start gate).
from vram_policy import (CUDA_CONTEXT_GIB, DESKTOP_OTHERS_MAX_GIB, MINER_SEAT_CTX_GIB,  # noqa: E402,F401
                         OWNER_VRAM_GIB, SMALL_CARD_CAP_GIB, SMALL_CARD_GIB, VALIDATOR_GPU_FULL_GIB,
                         VALIDATOR_GPU_LOWMEM_GIB, VRAM_MARGIN_GIB, card_budget_gib, is_small_card,
                         owner_share_gib, owner_share_refusal)
MINER_SEAT_GIB = 6.4            # the GLM miner seat's VRAM cap (measured, brief 2026-12-03); card-level + 0.6 context
VALIDATOR_GPU_GIB = VALIDATOR_GPU_FULL_GIB   # fix 1 (2026-12-05): MEASURED, was a 4.0 GiB estimate (vram_policy.py)
GPU_SELFCHECK_CAP_GIB = 2.0     # the start-up GPU self-check's allocation cap (a 257x2048 bf16 battery)
GUARD_HYSTERESIS_GIB = 0.25     # the runtime guard stops the GPU validator below owner share 8 + this (react early)
LOWMEM_FLAGS = ("--expert-major", "--stream-experts")   # the S1 low-memory set's VRAM-deciding flags
FULL_CPU_PEAK_GIB = 3.0         # measured low-mem S1 peak (s1-memall 9999274)
FULL_CPU_MIN_TOTAL_GIB = 16.0   # owner decision: FULL validator, LIGHT on small PCs
FULL_CPU_MIN_AVAIL_GIB = 6.0    # peak + desktop headroom
GPU_AGREE_VARIANT = "node"      # glm_s1_gpu_agreement.py variant = exactly the numerics apply_gpu_numerics() sets
VALIDATOR_MODES = ("gpu-concurrent", "gpu-timeslice", "cpu-full", "light")
MINER_GPU_STAGES = ("start", "train")      # sr_net MinerNode stages that may hold the GPU
BELOW_NORMAL = 0x00004000
CREATE_NO_WINDOW = 0x08000000


def _say(msg):
    print(msg, flush=True)


# ---------------------------------------------------------------------------------------------- all-in-one template
# Genesis defaults for an all-in-one campaign (owner 2026-12-04, "yes do all four": re-vote ON). view_s must be
# >= close_wait_s + handover_s (sr_net.core.revote_view_floor): sr_miner's own --close-wait default (600 s) would
# refuse, so the template sets close_wait 60 s and handover 60 s (floor 120). open_timeout 600 s.
# view_s 180 (owner 2026-12-05, "do all five"): the 2026-12-04 two-PC run showed that AT the floor (view_s 120) the
# rank-1 hand-over close becomes due exactly when view 0 times out, so a closer failure after the header always VOIDed
# (ALL_IN_ONE_TWO_PC_RESULT_2026-12-04.md, drill). 180 leaves 60 s for the hand-over close's prevotes.
AIO_REVOTE_VIEW_S = 180
AIO_GENESIS_DEFAULTS = (("--close-wait", "60"), ("--closer-handover", "60,600"), ("--revote-view", str(AIO_REVOTE_VIEW_S)))
AIO_GENESIS_FLAGS = ("--bind-nodes",)


def _arg_value(rest, key, default=None):
    """The value of `key` in an argv list (`--k v` or `--k=v`), else default."""
    for i, x in enumerate(rest):
        if x == key and i + 1 < len(rest):
            return rest[i + 1]
        if x.startswith(key + "="):
            return x.split("=", 1)[1]
    return default


def aio_genesis_args(rest):
    """`rest` (sr_miner genesis arguments) with the all-in-one template filled in where the caller gave nothing.

    Node bindings (fix 4, owner 2026-12-05): with one --miners label per validator every validator is an all-in-one
    node (--bind-nodes, unchanged). With FEWER labels than validators, validator-i is bound to the i-th label for each
    label and the remaining validators are VALIDATOR-ONLY nodes (sr_miner --bind 0=label0,1=label1,...); the 2026-12-04
    run needed a hand-written genesis script for exactly this. An explicit --bind or --bind-nodes wins."""
    rest = list(rest)
    given = {x.split("=", 1)[0] for x in rest if x.startswith("--")}
    for k, v in AIO_GENESIS_DEFAULTS:
        if k not in given:
            rest += [k, v]
    if "--bind" not in given and "--bind-nodes" not in given:
        labels = [x.split("=", 1)[0] for x in str(_arg_value(rest, "--miners", "")).split(",") if x]
        try:
            n_val = int(_arg_value(rest, "--validators", "3"))     # sr_miner genesis's own default
        except ValueError:
            n_val = -1
        if labels and 0 < len(labels) < n_val:
            rest += ["--bind", ",".join("%d=%s" % (i, lab) for i, lab in enumerate(labels))]
        else:
            rest += list(AIO_GENESIS_FLAGS)
    return rest


# ---------------------------------------------------------------------------------------------- durable work dir
# The work directory holds the node's round state (sr_net round.json, revote.json: a validator's own signed
# messages). Losing it on a restart is the one honest path to a double vote (docs/research/REVOTE_RULE_DESIGN_
# 2026-12-04.md sec. 7), so it must not live where the OS (Storage Sense, Disk Cleanup, reboot tmp purge) may clear it.
DEFAULT_WORK_ROOT = r"D:\neura_node"


def volatile_roots(env=None):
    """Folders the OS or a cleanup tool may empty: the temp folders and their usual spellings."""
    import tempfile
    env = os.environ if env is None else env
    roots = [tempfile.gettempdir()]
    for k in ("TEMP", "TMP", "TMPDIR", "XDG_RUNTIME_DIR"):
        if env.get(k):
            roots.append(env[k])
    if env.get("LOCALAPPDATA"):
        roots.append(os.path.join(env["LOCALAPPDATA"], "Temp"))
    if env.get("SystemRoot"):
        roots.append(os.path.join(env["SystemRoot"], "Temp"))
    if os.name != "nt":
        roots += ["/tmp", "/var/tmp", "/dev/shm"]
    return roots


def _norm(p):
    return os.path.normcase(os.path.realpath(os.path.abspath(p)))


def workdir_refusal(path, env=None):
    """Why `path` may not hold a node's state (None = fine): it is, or is inside, a temp folder."""
    p = _norm(path)
    for r in volatile_roots(env):
        q = _norm(r)
        try:
            inside = os.path.commonpath([p, q]) == q
        except ValueError:                                         # different drives
            inside = False
        if inside:
            return ("work dir %s is inside the temp folder %s, which the OS may clear: a restart that lost the "
                    "round state could double-vote; use durable storage (default %s/<run_tag>)"
                    % (path, r, DEFAULT_WORK_ROOT))
    return None


def default_workdir(manifest_path, root=DEFAULT_WORK_ROOT):
    """(path, None) = <root>/<manifest run_tag>, or (None, why) when it cannot be derived / the root is missing."""
    try:
        with open(manifest_path, encoding="ascii") as f:
            tag = str(json.load(f)["run_tag"])
    except (OSError, ValueError, KeyError, TypeError) as e:
        return None, "cannot read run_tag from the manifest (%s): pass --workdir" % type(e).__name__
    if not tag or not all(c.isalnum() or c in "._:-" for c in tag):
        return None, "manifest run_tag %r is not a path-safe token: pass --workdir" % tag
    drive = os.path.splitdrive(root)[0]
    if drive and not os.path.isdir(drive + os.sep):
        return None, "default work root %s: drive %s is missing: pass --workdir on durable storage" % (root, drive)
    return os.path.join(root, tag.replace(":", "_")), None


def require_shadow():
    if os.environ.get("NEURAHASH_SHARED_ROUND", "").strip().lower() != "shadow":
        _say("REFUSED: neura_node is test-only and DEFAULT OFF: set NEURAHASH_SHARED_ROUND=shadow")
        return False
    return True


# ---------------------------------------------------------------------------------------------- public build
# The PUBLIC miner repo ships this supervisor without the private coordinator code (public release 3.10.0):
#   * the FULL S1 validator (GPU or CPU re-score) needs tools/sharddiloco_glm_coordinator.py; detected exactly as
#     tools/glm_s1_attester.py's coordinator_available() does, so the public build plans the LIGHT validator;
#   * the shared-round GPU miner seat is sr_net.gpu_seat.ENTRY (public: tools/sr_seat.py on the public GLM runner);
#     the plan starts a miner seat only when that entry exists AND its configuration is complete on this PC
#     (gpu_seat_status), and says why not otherwise.
PUBLIC_LIGHT_ONLY = ("public build: the full S1 validator (GPU or CPU re-score) needs the private coordinator code; "
                     "LIGHT validator only (docs/RUN_A_VALIDATOR.md)")
PUBLIC_NO_SEAT = ("the shared-round GPU miner seat (%s) is not in this tree: no miner seat")


def full_validator_available():
    """True when the private coordinator code is importable (the private repo), as glm_s1_attester.py checks it."""
    import importlib.util
    return importlib.util.find_spec("sharddiloco_glm_coordinator") is not None


def gpu_seat_entry(box):
    """The shared-round GPU seat entry script for `box` (sr_net.gpu_seat.ENTRY), or None when this tree lacks it."""
    from sr_net.gpu_seat import ENTRY
    path = ENTRY.get(box)
    return path if path and os.path.isfile(path) else None


def gpu_seat_status(box, environ=None):
    """True = this PC can run the GPU miner seat; False = the seat entry is not in this tree; else the reason the
    seat is not configured here (tools/sr_seat.py config_problems: runner, GLM config / packs, base corpus)."""
    entry = gpu_seat_entry(box)
    if entry is None:
        return False
    if os.path.basename(entry) != "sr_seat.py":
        return True                                     # the private build's seat scripts carry their own profiles
    import sr_seat
    probs = sr_seat.config_problems(sr_seat.seat_config(environ))
    return True if not probs else "GPU miner seat not configured: %s" % "; ".join(probs)


# ---------------------------------------------------------------------------------------------- profile
@dataclass
class Profile:
    ram_total_gib: float
    ram_avail_gib: float
    cores: int
    cpu_vendor: str             # intel | amd | other
    gpu_name: str = ""          # "" = no NVIDIA GPU visible to nvidia-smi
    gpu_total_gib: float = 0.0
    gpu_used_gib: float = 0.0   # card memory held at PLAN time (before this node's children): other processes,
                                # desktop included (fix 1, 2026-12-05: 12-04 ignored a foreign 4.6 GiB process)

    @property
    def gpu_class(self):
        return gpu_class_of(self.gpu_name)


def gpu_class_of(name):
    """'NVIDIA GeForce RTX 5090' -> 'rtx5090'; '' -> ''. The agreement record is per class."""
    s = re.sub(r"[^a-z0-9]", "", str(name).lower()).replace("nvidia", "").replace("geforce", "")
    return s


def cpu_vendor_of(ident):
    s = str(ident).lower()
    if "intel" in s:
        return "intel"
    if "amd" in s or "authenticamd" in s:
        return "amd"
    return "other"


def _ram_gib():
    try:
        import psutil
        vm = psutil.virtual_memory()
        return vm.total / 2 ** 30, vm.available / 2 ** 30
    except ImportError:
        pass
    if os.name == "nt":
        import ctypes

        class MS(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]
        m = MS()
        m.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(m))
        return m.ullTotalPhys / 2 ** 30, m.ullAvailPhys / 2 ** 30
    return 0.0, 0.0


def parse_smi(text):
    """First line of `nvidia-smi --query-gpu=name,memory.total --format=csv,noheader,nounits` -> (name, GiB)."""
    for ln in str(text).replace("\r", "").split("\n"):
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) >= 2 and parts[0] and re.fullmatch(r"\d+(\.\d+)?", parts[1]):
            return parts[0], float(parts[1]) / 1024.0
    return "", 0.0


def parse_smi_mem(text):
    """First line of `nvidia-smi --query-gpu=memory.used,memory.total --format=csv,noheader,nounits` -> (used GiB,
    total GiB), or None (unparsable = a failed check, never an idle card)."""
    for ln in str(text).replace("\r", "").split("\n"):
        parts = [x.strip() for x in ln.split(",")]
        if len(parts) >= 2 and all(re.fullmatch(r"\d+(\.\d+)?", x) for x in parts[:2]):
            return float(parts[0]) / 1024.0, float(parts[1]) / 1024.0
    return None


def gpu_mem_now(run=subprocess.run):
    """(used GiB, total GiB) of GPU 0 right now via nvidia-smi (no CUDA in this process), or None if the query
    failed."""
    try:
        r = run(["nvidia-smi", "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, encoding="ascii", errors="replace", timeout=30,
                creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0)
    except (OSError, subprocess.SubprocessError):
        return None
    return parse_smi_mem(r.stdout) if r.returncode == 0 else None


def probe_profile(run=subprocess.run):
    """This box, without touching CUDA (nvidia-smi is a separate tool; no torch import)."""
    tot, avail = _ram_gib()
    ident = os.environ.get("PROCESSOR_IDENTIFIER", "") or __import__("platform").processor()
    name, gib, used = "", 0.0, 0.0
    try:
        r = run(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
                capture_output=True, encoding="ascii", errors="replace", timeout=30,
                creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0)
        if r.returncode == 0:
            name, gib = parse_smi(r.stdout)
    except (OSError, subprocess.SubprocessError):
        pass
    if name:
        mem = gpu_mem_now(run)
        if mem is None:                 # cannot see what others hold: assume the card is full (no GPU work planned)
            used = gib
        else:
            used = mem[0]
    return Profile(round(tot, 2), round(avail, 2), os.cpu_count() or 1, cpu_vendor_of(ident), name, round(gib, 2),
                   round(used, 2))


# ---------------------------------------------------------------------------------------------- agreement record
def agreement_ok(record, gpu_class, variant=GPU_AGREE_VARIANT):
    """(ok, why). A GPU validator's verdicts count only on a GPU class whose recorded agreement run (CPU rows vs
    the GPU re-score under the node's numerics) says GPU_AGREES with no flip, at the live tolerance."""
    if not isinstance(record, dict):
        return False, "no agreement record for %s" % (gpu_class or "this GPU")
    if record.get("gpu_class") != gpu_class:
        return False, "agreement record is for %r, this GPU is %r" % (record.get("gpu_class"), gpu_class)
    if record.get("revoked"):
        return False, "agreement record revoked: %s" % record.get("revoked")
    v = (record.get("report") or {}).get("variants", {}).get(variant)
    s = (v or {}).get("summary") or {}
    if s.get("verdict") != "GPU_AGREES" or s.get("flips") or not s.get("compared"):
        return False, "variant %s verdict %s (flips %s, compared %s)" % (variant, s.get("verdict"), s.get("flips"),
                                                                       s.get("compared"))
    return True, "GPU_AGREES on %d event(s) (%s)" % (s["compared"], record.get("events"))


def load_agreement(path, gpu_class):
    try:
        with open(os.path.join(path, "%s.json" % gpu_class), encoding="utf-8") as f:
            return json.load(f)
    except (OSError, ValueError):
        return None


def revoke_agreement(path, gpu_class, why):
    """A GPU-vs-CPU disagreement beyond the tolerance on a live event revokes the class: every node of that class
    falls back to CPU full / light at its next start (design sec. 5.5)."""
    rec = load_agreement(path, gpu_class) or {"gpu_class": gpu_class}
    rec["revoked"] = str(why)
    with open(os.path.join(path, "%s.json" % gpu_class), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    return rec


# ---------------------------------------------------------------------------------------------- GPU votes: shadow
# Fix 2 (owner 2026-12-05): GPU-derived S1 verdicts are recorded and compared with the CPU rows, but they carry NO
# weight in any decision, finality or attestation until a GPU-SPECIFIC tolerance is registered (2026-12-04: one 5090
# verdict, event 1069, sat at |d gain| 3.11e-6 / |d z| 0.105, just outside the CPU tolerance 3e-6 / 0.1, decision
# unchanged). The switch is `neura_node run --gpu-votes`, default and only built value `shadow`: `count` refuses to
# start (it needs a registered `gpu_tolerance` in the class's agreement record AND a counting path, not built; the S1
# GPU child always runs --no-publish). A shadow disagreement never revokes the agreement record, never changes the
# plan and never touches the GPU child: it is evidence, written to <workdir>/gpu_shadow/.
GPU_VOTE_MODES = ("shadow", "count")
GPU_SHADOW_TAU = (3e-6, 0.1)    # the CPU tolerance rule the shadow comparison reports against (gain, z)

# GPU-SPECIFIC tolerances (owner 2026-12-06: "add the 5090 tolerance for event 1069"). Same method as the CPU rule
# (neurahash/glm_shadow_attester.py TAU_GATE_DEFAULT: ~3x the max observed difference, one significant figure).
# rtx5090, node numerics, 48 events vs the CPU rows: agreement run 1030-1049 (20) + live shadow 1050-1077 (28), the
# live set re-scored bit-for-bit on 2026-12-04 and 2026-12-05; all four numerics variants gave identical numbers.
# Max |d gain| 3.11e-6 and max |d z| 0.105, both at event 1069 (z-veto on both sides, no decision flip):
# 3 x 3.11e-6 = 9.3e-6 -> 9e-6; 3 x 0.105 = 0.315 -> 0.3. Sources: D:/neura_node/aio1205-t0/node-0/agreement/
# rtx5090.json, D:/neura_node/aio1205-t0/node-0/gpu_shadow/agreement.jsonl, docs/research/
# ALL_IN_ONE_TWO_PC_RESULT_2026-12-05.md. A tolerance only widens the WITHIN band: a decision or class flip is
# always a disagreement, and GPU verdicts still carry no weight (counting is not built).
REGISTERED_GPU_TOLERANCES = {
    "rtx5090": {"gain": 9e-6, "z": 0.3, "registered": "2026-12-06",
                "basis": "3x max observed over 48 events (1030-1077): |d gain| 3.11e-6, |d z| 0.105 at event 1069"},
}


def gpu_tolerance_refusal(tol):
    """None = a usable GPU tolerance; else why not. It may never be tighter than the CPU rule (the GPU is compared
    WITH the CPU rows, so the CPU's own drift is inside every GPU difference) and never zero or negative."""
    if not isinstance(tol, dict):
        return "not a dict"
    try:
        g, z = float(tol["gain"]), float(tol["z"])
    except (KeyError, TypeError, ValueError):
        return "needs numeric 'gain' and 'z'"
    if not (g > 0 and z > 0) or g != g or z != z:
        return "gain and z must be > 0"
    if g < GPU_SHADOW_TAU[0] or z < GPU_SHADOW_TAU[1]:
        return "tighter than the CPU rule (gain %g, z %g)" % GPU_SHADOW_TAU
    return None


def gpu_shadow_tau(record, gpu_class):
    """((gain, z), source) for the shadow comparison: the class's agreement record tolerance, else the registered
    one for the class, else the CPU rule. An unusable record tolerance falls back to the CPU rule (never wider)."""
    tol = record.get("gpu_tolerance") if isinstance(record, dict) else None
    if tol is not None:
        if gpu_tolerance_refusal(tol) is None:
            return (float(tol["gain"]), float(tol["z"])), "%s agreement record" % (gpu_class or "GPU")
        return GPU_SHADOW_TAU, "CPU rule (the agreement record's gpu_tolerance is unusable: %s)" % (
            gpu_tolerance_refusal(tol))
    reg = REGISTERED_GPU_TOLERANCES.get(gpu_class or "")
    if reg is not None:
        return (float(reg["gain"]), float(reg["z"])), "registered %s tolerance (%s)" % (gpu_class, reg["registered"])
    return GPU_SHADOW_TAU, "CPU rule"


def gpu_votes_refusal(mode, record):
    """None = this GPU-vote mode may start; else why not."""
    if mode == "shadow":
        return None
    if mode != "count":
        return "unknown --gpu-votes %r" % mode
    tol = (record or {}).get("gpu_tolerance") if isinstance(record, dict) else None
    if not tol:
        return ("GPU verdicts cannot count: no GPU-specific tolerance is registered in the %s agreement record "
                "(shadow until one is)" % ((record or {}).get("gpu_class") or "GPU class"))
    return "counting GPU verdicts is not built in this build (the S1 GPU child runs --no-publish): use shadow"


def gpu_verdict_weight(mode, record):
    """The weight a GPU-derived verdict carries in any decision / finality / attestation: 0 unless counting is
    allowed (never in this build)."""
    return 1.0 if mode == "count" and gpu_votes_refusal(mode, record) is None else 0.0


class GpuShadow:
    """Compares the GPU validator's rows (its --out JSONL) with the CPU validator's rows, event by event, at the GPU
    class's tolerance (gpu_shadow_tau: agreement record, else registered, else the CPU rule; every event also records
    whether it is within the CPU rule), and appends one record per newly comparable event to
    <out_dir>/agreement.jsonl (+ summary.json).
    Read-only on both rows files; it never revokes, re-plans, publishes or stops anything."""

    def __init__(self, gpu_rows, cpu_rows, out_dir, *, mode="shadow", record=None, tau=GPU_SHADOW_TAU,
                 tau_source="CPU rule", log=_say):
        self.gpu_rows, self.cpu_rows, self.dir = gpu_rows, cpu_rows, out_dir
        self.mode, self.record, self.tau, self.log = mode, record, tuple(tau), log
        self.seen, self.summary = set(), {"compared": 0, "within": 0, "outside": 0, "flips": 0, "max_d_gain": 0.0,
                                          "max_d_z": 0.0, "outside_events": [], "flip_events": [], "mode": mode,
                                          "weight": gpu_verdict_weight(mode, record), "tau": list(tau),
                                          "tau_source": tau_source, "within_cpu_rule": 0,
                                          "outside_cpu_rule_events": [], "tau_cpu_rule": list(GPU_SHADOW_TAU)}
        os.makedirs(out_dir, exist_ok=True)
        p = os.path.join(out_dir, "agreement.jsonl")
        if os.path.exists(p):                                      # resume: never re-record an event
            with open(p, encoding="utf-8") as f:
                for ln in f:
                    try:
                        self._count(json.loads(ln))
                    except (ValueError, KeyError, TypeError):
                        pass

    def _count(self, e):
        self.seen.add(int(e["event"]))
        s = self.summary
        s["compared"] += 1
        s["within" if e["within"] else "outside"] += 1
        if not e["within"]:
            s["outside_events"].append(int(e["event"]))
        if e.get("within_cpu_rule", e["within"]):                 # rows written before 2026-12-06: same rule
            s["within_cpu_rule"] += 1
        else:
            s["outside_cpu_rule_events"].append(int(e["event"]))
        if e["flip"]:
            s["flips"] += 1
            s["flip_events"].append(int(e["event"]))
        for k, sk in (("d_gain", "max_d_gain"), ("d_z", "max_d_z")):
            if e.get(k) is not None:
                s[sk] = max(s[sk], float(e[k]))

    def update(self):
        import glm_s1_gpu_agreement as GA
        gpu, cpu = GA.load_rows(self.gpu_rows), GA.load_rows(self.cpu_rows)
        new = []
        for ev in sorted(e for e in gpu if e in cpu and e not in self.seen):
            c = GA.compare_event(cpu[ev], gpu[ev], self.tau[0], self.tau[1])
            c_cpu = GA.compare_event(cpu[ev], gpu[ev], GPU_SHADOW_TAU[0], GPU_SHADOW_TAU[1])
            e = {"event": ev, "within": bool(c["within"]), "flip": bool(c["flip"]), "d_gain": c["d_gain"],
                 "within_cpu_rule": bool(c_cpu["within"]), "tau": list(self.tau),
                 "d_z": c["d_z"], "cpu_decision": c["cpu_decision"], "gpu_decision": c["gpu_decision"],
                 "mode": self.mode, "weight": gpu_verdict_weight(self.mode, self.record), "counted": False,
                 "t": time.strftime("%Y-%m-%dT%H:%M:%S")}
            with open(os.path.join(self.dir, "agreement.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(e, sort_keys=True) + "\n")
            self._count(e)
            new.append(e)
            if not e["within"] or e["flip"]:
                self.log("[node] GPU SHADOW event %d: %s%s (|d gain| %s, |d z| %s) -- shadow: no effect on any "
                         "decision, no revocation" % (ev, "OUTSIDE tolerance" if not e["within"] else "within",
                                                      ", DECISION FLIP" if e["flip"] else "", e["d_gain"], e["d_z"]))
        if new:
            with open(os.path.join(self.dir, "summary.json"), "w", encoding="utf-8") as f:
                json.dump(self.summary, f, indent=1, sort_keys=True)
        return new

    def line(self):
        s = self.summary
        return ("gpu_shadow=%d/%d within (gain %g / z %g, %s; %d/%d within the CPU rule), flips %d, max d_gain "
                "%.3g, max d_z %.3g, weight %s" % (
                    s["within"], s["compared"], self.tau[0], self.tau[1], s["tau_source"], s["within_cpu_rule"],
                    s["compared"], s["flips"], s["max_d_gain"], s["max_d_z"], s["weight"]))


# ---------------------------------------------------------------------------------------------- plan
def gpu_budget(p):
    """(small_card, budget GiB the node may use on the card). 8 GB class: the standing 6.5 cap, one tenant at a
    time. Larger: card - owner share (8 GiB) - one CUDA context."""
    if not p.gpu_name or p.gpu_total_gib <= 0:
        return False, 0.0
    return is_small_card(p.gpu_total_gib), card_budget_gib(p.gpu_total_gib)


def plan(p, *, agreement=None, gpu_selfcheck_ok=None, cpu_repro_ok=None, want="auto", miner_seat_gib=MINER_SEAT_GIB,
         validator_gpu_gib=None, full_validator=True, gpu_seat=True):
    """The node's children for this box. Pure: every probe result comes in as an argument (tests use fakes).
    want: auto | gpu | cpu | light (force a tier; a forced tier that is not available falls through, logged).
    full_validator / gpu_seat: whether this tree has the full S1 validator / the GPU miner seat (False in the public
    build: full_validator_available(); gpu_seat_status() gives True, False or a reason string); not True -> light
    validator / no GPU miner seat, with the reason."""
    reasons = []
    if not full_validator:
        reasons.append(PUBLIC_LIGHT_ONLY)
    small, budget = gpu_budget(p)
    # fix 1 (owner 2026-12-05): the owner's 8 GiB on a >= 9 GiB card is counted against EVERYTHING on the card: what
    # other processes hold at plan time (p.gpu_used_gib, desktop included) + each of our tenants at its MEASURED
    # card-level footprint (cap + CUDA context). 2026-12-04 ignored a foreign 4.6 GiB process and used a 4.0 GiB
    # validator estimate (measured 12.5): the owner share fell to 7.82 GiB.
    others = max(0.0, float(getattr(p, "gpu_used_gib", 0.0) or 0.0))
    room = round(p.gpu_total_gib - OWNER_VRAM_GIB - others, 2) if p.gpu_name else 0.0
    seat_fp = miner_seat_gib + MINER_SEAT_CTX_GIB
    val_fp = float(validator_gpu_gib if validator_gpu_gib is not None else
                   (VALIDATOR_GPU_LOWMEM_GIB if small else VALIDATOR_GPU_FULL_GIB))
    vram = {"total_gib": p.gpu_total_gib, "others_gib": round(others, 2), "owner_gib": None if small else
            OWNER_VRAM_GIB, "room_gib": None if small else room, "seat_gib": round(seat_fp, 2),
            "validator_gib": round(val_fp, 2), "margin_gib": VRAM_MARGIN_GIB, "small_card": small}
    miner = None
    if p.gpu_name and gpu_seat is not True:
        reasons.append(PUBLIC_NO_SEAT % "sr_net.gpu_seat.ENTRY" if gpu_seat is False else str(gpu_seat))
    elif p.gpu_name:
        if small:
            miner = {"device": "cuda", "vram_cap_gib": SMALL_CARD_CAP_GIB, "gpu_class": p.gpu_class}
        elif room >= seat_fp + VRAM_MARGIN_GIB:
            miner = {"device": "cuda", "vram_cap_gib": round(miner_seat_gib, 2), "gpu_class": p.gpu_class}
        else:
            reasons.append("owner share: card %.2f GiB - others %.2f - owner %.1f leaves %.2f < miner seat %.2f "
                           "(+%.1f margin): no miner seat" % (p.gpu_total_gib, others, OWNER_VRAM_GIB, room, seat_fp,
                                                             VRAM_MARGIN_GIB))
    else:
        reasons.append("no NVIDIA GPU: validator-only node")
    cpu_repro = "strict-scalar" if p.cpu_vendor == "intel" else "off"
    threads = max(1, min(4, p.cores // 2))
    v = None
    if want in ("auto", "gpu") and p.gpu_name and full_validator:
        ok, why = agreement_ok(agreement, p.gpu_class)
        if not ok:
            reasons.append("GPU validator off: %s" % why)
        elif gpu_selfcheck_ok is not True:
            reasons.append("GPU validator off: GPU self-check %s" % ("FAILED" if gpu_selfcheck_ok is False
                                                                     else "not run"))
        else:
            reasons.append("GPU validator: %s" % why)
            if small:
                if others > DESKTOP_OTHERS_MAX_GIB:
                    reasons.append("GPU validator off: %.2f GiB of the %.2f GiB card held by others (> %.1f desktop "
                                   "allowance)" % (others, p.gpu_total_gib, DESKTOP_OTHERS_MAX_GIB))
                elif val_fp > SMALL_CARD_CAP_GIB + CUDA_CONTEXT_GIB:
                    reasons.append("GPU validator off: footprint %.2f GiB > the %.2f GiB card's standing cap %.1f "
                                   "(use the low-memory set)" % (val_fp, p.gpu_total_gib, SMALL_CARD_CAP_GIB))
                else:
                    v = {"mode": "gpu-timeslice", "device": "cuda", "vram_cap_gib": SMALL_CARD_CAP_GIB}
            elif miner is not None and room >= seat_fp + val_fp + VRAM_MARGIN_GIB:
                v = {"mode": "gpu-concurrent", "device": "cuda",
                     "vram_cap_gib": round(room - seat_fp - VRAM_MARGIN_GIB - CUDA_CONTEXT_GIB, 2)}
            elif room >= val_fp + VRAM_MARGIN_GIB:
                if miner is not None:
                    reasons.append("no gpu-concurrent: card %.2f - others %.2f - miner seat %.2f - validator %.2f "
                                   "(measured) = owner share %.2f < %.1f + %.1f margin: time-slice"
                                   % (p.gpu_total_gib, others, seat_fp, val_fp,
                                      p.gpu_total_gib - others - seat_fp - val_fp, OWNER_VRAM_GIB, VRAM_MARGIN_GIB))
                v = {"mode": "gpu-timeslice", "device": "cuda",
                     "vram_cap_gib": round(room - VRAM_MARGIN_GIB - CUDA_CONTEXT_GIB, 2)}
            else:
                reasons.append("GPU validator off: card %.2f - others %.2f - owner %.1f leaves %.2f < validator %.2f "
                               "(measured, +%.1f margin)" % (p.gpu_total_gib, others, OWNER_VRAM_GIB, room, val_fp,
                                                             VRAM_MARGIN_GIB))
    if v is None and want in ("auto", "gpu", "cpu") and full_validator:
        if p.ram_total_gib < FULL_CPU_MIN_TOTAL_GIB or p.ram_avail_gib < FULL_CPU_MIN_AVAIL_GIB:
            reasons.append("CPU full off: RAM %.1f GiB total / %.1f avail < %.0f / %.0f" % (
                p.ram_total_gib, p.ram_avail_gib, FULL_CPU_MIN_TOTAL_GIB, FULL_CPU_MIN_AVAIL_GIB))
        elif cpu_repro == "strict-scalar" and cpu_repro_ok is not True:
            reasons.append("CPU full off: Intel cpu-repro strict-scalar self-check %s (refuse full CPU)"
                           % ("FAILED" if cpu_repro_ok is False else "not run"))
        else:
            v = {"mode": "cpu-full", "device": "cpu", "cpu_repro": cpu_repro}
            reasons.append("CPU full: %s" % ("strict-scalar (bit-identical rule)" if cpu_repro != "off"
                                             else "%s CPU: the tolerance rule (gain 3e-6, z 0.1)" % p.cpu_vendor))
    if v is None:
        v = {"mode": "light", "device": "cpu"}
        reasons.append("LIGHT validator (no model)")
    v.update({"threads": threads, "priority": "below_normal" if v["device"] == "cpu" else "normal"})
    if v["device"] == "cpu":
        v.setdefault("cpu_repro", cpu_repro if v["mode"] == "cpu-full" else "off")
    return {"profile": asdict(p), "miner": miner, "validator": v, "round_validator": {"device": "cpu",
            "priority": "below_normal", "threads": 1}, "reasons": reasons, "vram": vram}


def validator_gpu_footprint(attester_args, small):
    """The MEASURED card-level footprint of the S1 GPU validator for its live-lane args: the low-memory set
    (LOWMEM_FLAGS) -> VALIDATOR_GPU_LOWMEM_GIB, else the full flags -> VALIDATOR_GPU_FULL_GIB. No args (no S1
    child): the card class's default."""
    if attester_args is None:
        return VALIDATOR_GPU_LOWMEM_GIB if small else VALIDATOR_GPU_FULL_GIB
    return VALIDATOR_GPU_LOWMEM_GIB if all(f in attester_args for f in LOWMEM_FLAGS) else VALIDATOR_GPU_FULL_GIB


# ---------------------------------------------------------------------------------------------- GPU scheduling
class GpuScheduler:
    """When may the GPU validator run beside / between the node's own miner seats? The miner always wins.
      gpu-concurrent : both run at once inside their own caps (the plan proved they fit the budget).
      gpu-timeslice  : the validator runs only while the miner is NOT in a GPU stage and does not want the card;
                       when the miner wants it, the validator is stopped at once (it resumes from its rows file and
                       replay cache), so a validation never delays the node's own seat by more than one poll + stop.
      cpu-full/light : never touches the GPU."""

    def __init__(self, mode, min_window_s=0.0):
        if mode not in VALIDATOR_MODES:
            raise ValueError("unknown validator mode %r" % mode)
        self.mode, self.min_window_s = mode, float(min_window_s)

    def decide(self, *, miner_stage, miner_wants, running, next_seat_in_s=None):
        """-> 'start' | 'stop' | 'keep' | 'wait'."""
        if self.mode in ("cpu-full", "light"):
            return "keep" if running else "start"
        if self.mode == "gpu-concurrent":
            return "keep" if running else "start"
        busy = miner_wants or miner_stage in MINER_GPU_STAGES
        if busy:
            return "stop" if running else "wait"
        if running:
            return "keep"
        if next_seat_in_s is not None and next_seat_in_s < self.min_window_s:
            return "wait"                       # too short a gap to be worth a start (replay cost)
        return "start"


def apply_gpu_numerics(torch_mod, environ):
    """The GPU validator's numerics (set BEFORE any CUDA allocation): no bf16 / fp16 reduced-precision reductions
    (measured as the 5090 box term), no TF32, deterministic algorithms, fixed (non-benchmarked) cuDNN kernels. The
    agreement variant "node" sets exactly these (glm_s1_gpu_agreement.apply_variant)."""
    import glm_s1_gpu_agreement as GA
    return GA.apply_variant(GPU_AGREE_VARIANT, torch_mod, environ)


def gpu_selfcheck(cap_gib, torch_mod=None):
    """Start-up GPU self-check (run ONLY by a real node, never by the CPU tests): under the node numerics, the same
    seeded bf16 matmul + log_softmax battery computed twice must be bit-identical, inside the VRAM cap. Returns
    (ok, detail). It does not prove cross-GPU agreement -- the recorded agreement run does that."""
    if torch_mod is None:
        import torch as torch_mod
    if not torch_mod.cuda.is_available():
        return False, "no CUDA device"
    total = torch_mod.cuda.get_device_properties(0).total_memory / 2 ** 30
    torch_mod.cuda.set_per_process_memory_fraction(min(1.0, float(cap_gib) / total), 0)
    apply_gpu_numerics(torch_mod, os.environ)

    def run():
        g = torch_mod.Generator(device="cpu").manual_seed(20261203)
        a = torch_mod.randn(257, 2048, generator=g).to("cuda", torch_mod.bfloat16)
        b = torch_mod.randn(2048, 1031, generator=g).to("cuda", torch_mod.bfloat16)
        y = torch_mod.log_softmax((a @ b).float(), dim=-1)
        return y.cpu().numpy().tobytes()

    x, y = run(), run()
    return x == y, "bit-identical twice" if x == y else "two runs differ"


def gpu_selfcheck_subprocess(cap_gib, python=None, run=subprocess.run):
    """gpu_selfcheck in a FRESH process, so the supervisor never holds a CUDA context (its VRAM would otherwise
    count against the owner share / the 8 GB card's desktop allowance for the node's whole life; opus review
    2026-12-05). (ok, detail)."""
    env = dict(os.environ, NEURAHASH_SHARED_ROUND="shadow", PYTHONIOENCODING="utf-8")
    env.pop("CUDA_VISIBLE_DEVICES", None)
    try:
        r = run([python or sys.executable, os.path.abspath(__file__), "gpu-selfcheck-child", str(float(cap_gib))],
                env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=600,
                creationflags=CREATE_NO_WINDOW if os.name == "nt" else 0)
    except (OSError, subprocess.SubprocessError) as e:
        return False, "self-check process failed: %s" % type(e).__name__
    line = [ln for ln in (r.stdout or "").split("\n") if ln.startswith("GPU_SELFCHECK ")]
    if r.returncode != 0 or not line:
        return False, "no sentinel (rc %s)" % r.returncode
    return line[-1].split()[1] == "PASS", line[-1][len("GPU_SELFCHECK "):]


# ---------------------------------------------------------------------------------------------- children
@dataclass
class ChildSpec:
    name: str
    argv: list
    env: dict
    gpu: bool = False           # holds the GPU (timeslice-managed when name == "attester")
    below_normal: bool = True
    required: bool = True       # the node's run ends when every REQUIRED child exited 0


def child_env(base, *, gpu, threads):
    env = dict(base, NEURAHASH_SHARED_ROUND="shadow", PYTHONIOENCODING="utf-8", OMP_NUM_THREADS=str(threads))
    if gpu:
        env.pop("CUDA_VISIBLE_DEVICES", None)
    else:
        env["CUDA_VISIBLE_DEVICES"] = "-1"      # the GPU belongs to the miner (CPU children never see it)
    return env


def build_children(pl, a, base_env=None):
    """ChildSpecs for one node from its plan and CLI args (pure)."""
    base_env = dict(os.environ if base_env is None else base_env)
    py = a.python or sys.executable
    srm = os.path.join(HERE, "sr_miner.py")
    common = ["--manifest", a.manifest, "--manifest-sha", a.manifest_sha, "--relay", a.relay, "--poll", str(a.poll)]
    if a.max_round:
        common += ["--max-round", str(a.max_round)]
    if a.fixture:
        common += ["--fixture-theta"]
    if getattr(a, "theta0", ""):                  # fix 4 (2026-12-05): theta_0 to both sr_miner children
        common += ["--theta0", a.theta0]
    if getattr(a, "keep_free_gib", ""):           # fix 4: the relay keep-free gate (sr_miner default 8 GiB)
        common += ["--keep-free-gib", str(a.keep_free_gib)]
    key_v = ["--key-file", a.validator_key] if a.validator_key else ["--test-key", "validator-%d" % a.index]
    key_m = ["--key-file", a.miner_key] if a.miner_key else ["--test-key", "node-%d" % a.index]
    wd = a.workdir
    out = [ChildSpec("round", [py, srm, "validator", "--workdir", os.path.join(wd, "round")] + key_v + common,
                     child_env(base_env, gpu=False, threads=1))]
    if pl["miner"] is not None or a.fixture:
        m = [py, srm, "miner", "--workdir", os.path.join(wd, "miner"), "--box", a.box,
             "--trainer", "fixture" if a.fixture else "gpu"] + key_m + common
        if pl["validator"]["mode"] == "gpu-timeslice":
            m += ["--gpu-lease", os.path.join(wd, "lease")]
        if not a.fixture and pl["miner"] is not None and not (pl.get("vram") or {}).get("small_card", True):
            # >= 9 GiB card: every seat waits until it keeps the owner's 8 GiB (fix 1; the seat had no live check)
            m += ["--owner-share-seat-gib", "%.2f" % (pl["miner"]["vram_cap_gib"] + MINER_SEAT_CTX_GIB)]
        out.append(ChildSpec("miner", m, child_env(base_env, gpu=not a.fixture, threads=2), gpu=not a.fixture,
                             below_normal=False))
    if a.attester_args:                         # the S1 validator child: only when its live-lane args are given
        with open(a.attester_args, encoding="utf-8") as f:
            extra = [str(x) for x in json.load(f)]
        v = pl["validator"]
        if v["mode"] == "light":
            att = [py, os.path.join(HERE, "glm_s1_attester.py"), "--mode", "light", "--no-publish"] + extra
        else:
            att = ["--mode", "full", "--no-publish", "--threads", str(v["threads"])] + extra
            if v["device"] == "cuda":
                att = [py, os.path.abspath(__file__), "gpu-validator-child", "--"] + att + [
                    "--device", "cuda", "--vram-cap-gib", str(v["vram_cap_gib"])]
            else:
                att = [py, os.path.join(HERE, "glm_s1_attester.py")] + att + (
                    ["--cpu-repro", v["cpu_repro"]] if v.get("cpu_repro", "off") != "off" else [])
        if "--no-publish" not in att:
            raise AssertionError("the S1 child must not publish in this build")
        out.append(ChildSpec("attester", att, child_env(base_env, gpu=v["device"] == "cuda", threads=v["threads"]),
                             gpu=v["device"] == "cuda", below_normal=v["device"] == "cpu", required=False))
    return out


class ProcTree:
    """The process TREE under a child this supervisor started (fix 3, owner 2026-12-05: on 2026-12-04 node 0's STOP
    terminated its miner child but the miner's GPU seat, a grandchild, kept 6.4 GiB until killed by hand). A process
    is named by (pid, create_time), so a reused pid is never mistaken for, or killed as, a descendant.
    psutil when available; else (Windows) `taskkill /T /F` on the child before it is terminated."""

    def __init__(self):
        try:
            import psutil
        except ImportError:
            psutil = None
        self.ps = psutil

    def descendants(self, pid):
        """[(pid, create_time)] of the live descendants of pid, [] when it has none / is gone, None = unknown.
        Walked level by level and a child counts only if it started AFTER its direct parent: Windows reuses pids and
        keeps a dead parent's pid in its children, so psutil's recursive walk (which only compares with the root) can
        list an unrelated process whose old parent pid was reused by one of ours (opus review 2026-12-05)."""
        if self.ps is None or pid is None:
            return None
        try:
            root = self.ps.Process(int(pid))
            todo, out, seen = [(root, root.create_time())], [], {int(pid)}
        except self.ps.Error:
            return []
        while todo:
            node, nct = todo.pop()
            try:
                kids = node.children(recursive=False)
            except self.ps.Error:
                continue
            for c in kids:
                try:
                    ct = c.create_time()
                except self.ps.Error:
                    continue
                if c.pid in seen or ct < nct:
                    continue
                seen.add(c.pid)
                out.append((c.pid, ct))
                todo.append((c, ct))
        return sorted(out)

    def alive(self, pid, ctime):
        if self.ps is None:
            return False
        try:
            p = self.ps.Process(int(pid))
            return abs(p.create_time() - float(ctime)) < 1e-3 and p.status() != self.ps.STATUS_ZOMBIE
        except self.ps.Error:
            return False

    def kill(self, pid, ctime):
        """Kill pid only if it is still the same process (create time)."""
        if self.ps is None:
            return
        try:
            p = self.ps.Process(int(pid))
            if abs(p.create_time() - float(ctime)) < 1e-3:
                p.kill()
        except self.ps.Error:
            pass

    def kill_tree_fallback(self, pid):
        """No psutil: kill the whole tree under (and including) a LIVE child of ours with taskkill /T."""
        if os.name == "nt" and pid is not None:
            try:
                subprocess.run(["taskkill", "/PID", str(int(pid)), "/T", "/F"], capture_output=True, timeout=60,
                               creationflags=CREATE_NO_WINDOW)
            except (OSError, subprocess.SubprocessError):
                pass


class VramGuard:
    """Fix 1 (owner 2026-12-05): live VRAM checks for the GPU validator, from card-level nvidia-smi readings
    (reader() -> (used GiB, total GiB) or None = the query failed).
      start_refusal(miner_in_gpu): measured just before the GPU validator starts. >= 9 GiB card: used now + the
        validator's measured footprint (+ the miner seat's, in gpu-concurrent while the seat is not up yet) must leave
        the owner 8 GiB + margin. 8 GB class (no owner share): only desktop-sized use by others and room for the
        footprint. A failed query refuses.
      check(): while the GPU validator runs on a >= 9 GiB card: owner share (total - used) < 8 GiB -> stop it now;
        two failed queries in a row also stop it (a failed check is never a pass)."""

    def __init__(self, reader, *, small, mode, validator_gib, seat_gib, owner_gib=OWNER_VRAM_GIB,
                 margin_gib=VRAM_MARGIN_GIB, every_s=5.0, backoff_s=300.0, others_gib=None,
                 hysteresis_gib=GUARD_HYSTERESIS_GIB):
        self.others_gib = None if others_gib is None else float(others_gib)   # held by others at plan time
        self.hysteresis_gib = float(hysteresis_gib)
        self.reader, self.small, self.mode = reader, bool(small), mode
        self.validator_gib, self.seat_gib = float(validator_gib), float(seat_gib)
        self.owner_gib, self.margin_gib = float(owner_gib), float(margin_gib)
        self.every_s, self.backoff_s = float(every_s), float(backoff_s)
        self.fails, self.min_share, self.samples, self.guard_stops = 0, None, 0, 0

    def _read(self):
        m = self.reader()
        if m is None:
            return None
        used, total = m
        self.samples += 1
        if not self.small:
            sh = owner_share_gib(total, used)
            self.min_share = sh if self.min_share is None else min(self.min_share, sh)
        return used, total

    def start_refusal(self, miner_in_gpu=False):
        m = self._read()
        if m is None:
            return "nvidia-smi query failed (a failed check, not an idle GPU)"
        used, total = m
        if self.small:
            if not miner_in_gpu and used > DESKTOP_OTHERS_MAX_GIB:
                return "8 GB card: %.2f GiB held by others (> %.1f desktop allowance)" % (used, DESKTOP_OTHERS_MAX_GIB)
            if total - used < self.validator_gib:
                return "8 GB card: free %.2f GiB < validator %.2f GiB" % (total - used, self.validator_gib)
            return None
        seat = 0.0
        if self.mode == "gpu-concurrent":
            # reserve the seat unless the card SHOWS it: "miner in a GPU stage" is not "seat loaded" (it may still be
            # loading), so the seat counts as present only when used - others-at-plan-time already covers most of it
            loaded = miner_in_gpu and self.others_gib is not None and used - self.others_gib >= 0.75 * self.seat_gib
            seat = 0.0 if loaded else self.seat_gib
        return owner_share_refusal(total, used, self.validator_gib + seat, self.owner_gib, self.margin_gib)

    def check(self):
        if self.small:
            return None
        m = self._read()
        if m is None:
            self.fails += 1
            return "nvidia-smi query failed twice in a row" if self.fails >= 2 else None
        self.fails = 0
        used, total = m
        sh = owner_share_gib(total, used)
        if sh < self.owner_gib + self.hysteresis_gib:            # act BEFORE the share is below 8 GiB
            return "owner share %.2f GiB < %.1f + %.2f GiB guard band (card %.2f, used %.2f)" % (
                sh, self.owner_gib, self.hysteresis_gib, total, used)
        return None


class Supervisor:
    """Starts / restarts / time-slices the children. spawn(spec) -> handle with poll() / terminate() / wait() / pid;
    miner_stage() -> the miner's sr_net stage (or None); lease -> sr_net.gpu_lease.GpuLease or None;
    tree -> ProcTree (or a fake): when given, stopping a child stops its whole process tree and verifies it by
    re-query, and a child that exits on its own has its orphaned descendants killed (None = children only, tests)."""

    def __init__(self, specs, *, mode, spawn, miner_stage=lambda: None, lease=None, clock=time.time, log=_say,
                 max_restarts=5, backoff_s=10.0, stop_file=None, tree=None, snap_every_s=1.0, sleep=time.sleep,
                 vram=None, shadow=None, shadow_every_s=60.0):
        self.vram, self._vram_t, self._vram_refused = vram, -1e18, None   # VramGuard (GPU validator only) or None
        self.shadow, self.shadow_every_s, self._shadow_t = shadow, float(shadow_every_s), -1e18   # GpuShadow or None
        self.specs = {s.name: s for s in specs}
        self.sched = GpuScheduler(mode)
        self.spawn, self.miner_stage, self.lease = spawn, miner_stage, lease
        self.clock, self.log = clock, log
        self.max_restarts, self.backoff_s, self.stop_file = max_restarts, float(backoff_s), stop_file
        self.procs, self.restarts, self.next_try, self.done = {}, {}, {}, {}
        self.preempted = 0
        self.tree, self.snap_every_s, self.sleep = tree, float(snap_every_s), sleep
        self.desc, self._snap_t = {}, {}    # name -> last known descendants [(pid, ctime)] of the running child
        self.leftover = []                  # (pid, ctime) we could not stop (reported in NEURA_NODE_EXIT)

    def _start(self, name):
        sp = self.specs[name]
        if sp.gpu and name == "attester" and self.lease is not None and self.sched.mode == "gpu-timeslice":
            if not self.lease.validator_take():
                return False
        self.procs[name] = self.spawn(sp)
        if sp.gpu and name == "attester" and self.lease is not None and self.sched.mode == "gpu-timeslice":
            self.lease.validator_retag(getattr(self.procs[name], "pid", None))   # the CHILD holds the card
        self.log("[node] started %s (pid %s)" % (name, getattr(self.procs[name], "pid", "?")))
        return True

    def _snapshot(self, name, h, force=False):
        """Refresh the known descendants of a RUNNING child (kept so orphans can be found after it dies)."""
        if self.tree is None or h is None:
            return
        now = self.clock()
        if not force and now - self._snap_t.get(name, -1e18) < self.snap_every_s:
            return
        self._snap_t[name] = now
        d = self.tree.descendants(getattr(h, "pid", None))
        if d is not None:
            known = {x[0]: x for x in self.desc.get(name, []) if self.tree.alive(*x)}
            known.update({x[0]: x for x in d})
            self.desc[name] = sorted(known.values())

    def _reap_tree(self, name, desc):
        """Kill every still-alive process of `desc` and VERIFY by re-query (twice). Returns the survivors."""
        if self.tree is None or not desc:
            return []
        for attempt in range(3):
            alive = [x for x in desc if self.tree.alive(*x)]
            if not alive:
                return []
            if attempt == 2:
                break
            for x in alive:
                self.tree.kill(*x)
            self.sleep(1.0 + attempt)
        alive = [x for x in desc if self.tree.alive(*x)]
        if alive:
            self.log("[node] WARNING: %d process(es) of %s's tree still alive after kill: pids %s"
                     % (len(alive), name, [x[0] for x in alive]))
        return alive

    def _stop(self, name, why):
        h = self.procs.pop(name, None)
        desc = []
        if self.tree is not None and h is not None:
            self._snapshot(name, h, force=True)  # the tree as it is NOW, before the parent goes
            desc = list(self.desc.get(name, []))
            if getattr(self.tree, "ps", True) is None and h.poll() is None:     # no psutil: cannot enumerate
                self.tree.kill_tree_fallback(getattr(h, "pid", None))
        if h is not None and h.poll() is None:
            h.terminate()                       # only children this supervisor started
            try:
                h.wait(60)
            except Exception:                   # noqa: BLE001
                pass
            if h.poll() is None:
                h.kill()
                try:
                    h.wait(30)
                except Exception:               # noqa: BLE001
                    pass
        left = self._reap_tree(name, desc)
        if h is not None and h.poll() is None:  # the child itself survived terminate + kill
            left.append((getattr(h, "pid", None), 0.0))
            self.log("[node] WARNING: %s (pid %s) did not exit after terminate + kill" % (name, getattr(h, "pid", "?")))
        self.desc.pop(name, None)
        self.leftover += [x for x in left if x not in self.leftover]
        if name == "attester" and self.lease is not None:
            if (h is None or h.poll() is not None) and not left:
                self.lease.validator_release()  # only once the child (and its tree) is really gone
            else:
                self.log("[node] attester did not exit: the GPU lease stays (the miner waits for it)")
        tree_note = ""
        if self.tree is not None and h is not None:
            tree_note = " (+%d descendant(s): %s)" % (len(desc), "verified gone" if not left else
                                                     "%d STILL ALIVE" % len(left)) if desc else " (no descendants)"
        self.log("[node] stopped %s: %s%s" % (name, why, tree_note))

    def shadow_update(self):
        """Record newly comparable GPU-vs-CPU rows (evidence only: fix 2). A failure is logged, never fatal."""
        if self.shadow is None:
            return []
        try:
            return self.shadow.update()
        except Exception as e:                                     # noqa: BLE001
            self.log("[node] GPU shadow compare failed: %s: %s" % (type(e).__name__, e))
            return []

    def tick(self):
        """One supervision pass. Returns True while the node should keep running."""
        if self.stop_file and os.path.exists(self.stop_file):
            for n in list(self.procs):
                self._stop(n, "stop file")
            return False
        now = self.clock()
        for name, h in list(self.procs.items()):
            rc = h.poll()
            if rc is None:
                self._snapshot(name, h)
                continue
            self.procs.pop(name)
            orphans = [x for x in self.desc.pop(name, []) if self.tree is not None and self.tree.alive(*x)]
            if orphans:                         # e.g. a crashed miner's GPU seat: a restart would start a second one
                self.log("[node] %s exited leaving %d orphan(s) %s: killing them" % (name, len(orphans),
                                                                                  [x[0] for x in orphans]))
                left = self._reap_tree(name, orphans)
                self.leftover += [x for x in left if x not in self.leftover]
            else:
                left = []
            if name == "attester" and self.lease is not None and not left:
                self.lease.validator_release()
            if rc == 0:
                self.done[name] = True
                self.log("[node] %s finished (rc 0)" % name)
            else:
                self.restarts[name] = self.restarts.get(name, 0) + 1
                self.next_try[name] = now + self.backoff_s * min(8, 2 ** (self.restarts[name] - 1))
                self.log("[node] %s exited rc %s (restart %d/%d)" % (name, rc, self.restarts[name],
                                                                    self.max_restarts))
        for name, sp in self.specs.items():
            if name in self.done or self.restarts.get(name, 0) > self.max_restarts:
                continue
            running = name in self.procs
            if name == "attester" and sp.gpu:
                stage = self.miner_stage()
                if running and self.vram is not None and now - self._vram_t >= self.vram.every_s:
                    self._vram_t = now                     # the runtime owner-share guard (fix 1)
                    why = self.vram.check()
                    if why:
                        self.vram.guard_stops += 1
                        self._stop(name, "VRAM GUARD: %s" % why)
                        self.next_try[name] = now + self.vram.backoff_s
                        continue
                act = self.sched.decide(miner_stage=stage,
                                        miner_wants=bool(self.lease and self.lease.miner_wants()), running=running)
                if act == "stop":
                    self.preempted += 1
                    self._stop(name, "the miner wants the GPU")
                elif act == "start" and now >= self.next_try.get(name, 0):
                    why = None if self.vram is None else self.vram.start_refusal(stage in MINER_GPU_STAGES)
                    if why:                                # measured right before the start (fix 1)
                        if why != self._vram_refused:
                            self.log("[node] GPU validator NOT started: %s" % why)
                        self._vram_refused = why
                        self.next_try[name] = now + 60.0
                    else:
                        self._vram_refused = None
                        self._start(name)
            elif not running and now >= self.next_try.get(name, 0):
                self._start(name)
        if self.shadow is not None and now - self._shadow_t >= self.shadow_every_s:
            self._shadow_t = now
            self.shadow_update()
        req = [n for n, s in self.specs.items() if s.required]
        if all(self.done.get(n) for n in req):
            for n in list(self.procs):
                self._stop(n, "required children finished")
            return False
        if any(self.restarts.get(n, 0) > self.max_restarts for n in req):
            for n in list(self.procs):
                self._stop(n, "a required child keeps failing")
            return False
        return True


def popen_spawn(log_dir):
    def spawn(sp):
        os.makedirs(log_dir, exist_ok=True)
        lf = open(os.path.join(log_dir, sp.name + ".out"), "ab")
        flags = (CREATE_NO_WINDOW | (BELOW_NORMAL if sp.below_normal else 0)) if os.name == "nt" else 0
        return subprocess.Popen(sp.argv, env=sp.env, stdout=lf, stderr=subprocess.STDOUT, creationflags=flags)
    return spawn


def miner_stage_reader(workdir):
    def read():
        try:
            with open(os.path.join(workdir, "miner", "round.json"), encoding="ascii") as f:
                return json.load(f).get("stage")
        except (OSError, ValueError):
            return None
    return read


# ---------------------------------------------------------------------------------------------- self-tests
def kat_selftest():
    """The shared-round integer self-test (hash-pinned KAT vectors). (ok, GO/NO-GO line)."""
    from neura_l1.shared_round_selftest import format_line, run_selftest
    ok, rep = run_selftest()
    return ok, format_line(ok, rep)


def cpu_repro_selftest(mode, threads, python=None, run=subprocess.run):
    """The cpu-repro self-check in a FRESH CPU-only process (the MKL / ATen env must be set before torch loads):
    True iff it prints the PASS sentinel and exits 0."""
    if mode == "off":
        return True, "off (tolerance rule)"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    r = run([python or sys.executable, os.path.join(HERE, "glm_cpu_repro.py"), "--mode", mode, "--threads",
             str(threads)], env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=1800)
    line = [ln for ln in (r.stdout or "").split("\n") if ln.startswith("[cpu-repro] SELFCHECK")]
    ok = r.returncode == 0 and bool(line) and " PASS" in line[-1]
    return ok, (line[-1] if line else "no sentinel (rc %s)" % r.returncode)


def validator_address(a, run_tag):
    """This node's validator address, derived exactly as its round child (sr_miner validator) derives it."""
    from eth_account import Account
    import hashlib
    if a.validator_key:
        with open(a.validator_key, encoding="ascii") as f:
            return Account.from_key(f.read().strip()).address.lower()
    label = "validator-%d" % a.index
    return Account.from_key(hashlib.sha256(("sr-net-test-key|%s|%s" % (run_tag, label)).encode())
                            .digest()).address.lower()


def bound_miner_role(man, vaddr):
    """-> (has_miner, reason). With manifest node_bindings, a validator absent from them is a VALIDATOR-ONLY node: it
    gets no miner child even when it has a GPU (owner 2026-12-05: on the 12-05 re-run validator-only nodes 2-5 on the
    5090 each started a miner that crashed 5x on a KeyError for an unbound key). No node_bindings = every node may
    mine (unchanged)."""
    nb = man.get("node_bindings") if isinstance(man, dict) else None
    if nb is None:
        return True, None
    if nb.get(str(vaddr).lower()):
        return True, None
    return False, "validator-only node (not in the manifest's node_bindings): no miner"


def manifest_refusal(path):
    """Why this node must not start the campaign in `path` (None = fine). The children refuse the same manifest at
    their own start (sr_net.core.Campaign); checking here keeps a refused campaign from starting any child, e.g. a
    closer hand-over campaign with too few eligible validators (owner fix (a), 2026-12-04). An unreadable file is left
    to the children, which report it themselves."""
    try:
        with open(path, encoding="ascii") as f:
            man = json.load(f)
    except (OSError, ValueError):
        return None
    from sr_net import core as C
    try:
        C.check_manifest(man)
    except Exception as e:                                         # noqa: BLE001  (any malformed manifest: refuse)
        return "%s: %s" % (type(e).__name__, e)
    return None


# ---------------------------------------------------------------------------------------------- commands
def cmd_plan(a):
    p = Profile(**json.load(open(a.profile_json, encoding="utf-8"))) if a.profile_json else probe_profile()
    rec = load_agreement(a.agreement_dir, p.gpu_class) if a.agreement_dir and p.gpu_name else None
    extra = None
    if getattr(a, "attester_args", ""):
        with open(a.attester_args, encoding="utf-8") as f:
            extra = [str(x) for x in json.load(f)]
    ok = True if getattr(a, "assume_selfchecks", False) else None      # dry run: "if the self-checks pass"
    pl = plan(p, agreement=rec, gpu_selfcheck_ok=ok, cpu_repro_ok=ok, want=a.want,
              validator_gpu_gib=validator_gpu_footprint(extra, bool(p.gpu_name) and is_small_card(p.gpu_total_gib)),
              full_validator=full_validator_available(), gpu_seat=gpu_seat_status(getattr(a, "box", "5090")))
    _say(json.dumps(pl, indent=1, sort_keys=True))
    return 0


def cmd_genesis(a, rest):
    import sr_miner
    return sr_miner.main(["genesis"] + aio_genesis_args(rest))


def cmd_record_agreement(a):
    with open(a.report, encoding="utf-8") as f:
        rep = json.load(f)
    rec = {"gpu_class": gpu_class_of(a.gpu_name), "gpu_name": a.gpu_name, "events": rep.get("events"),
           "report": rep, "recorded": time.strftime("%Y-%m-%dT%H:%M:%S")}
    gain, z = getattr(a, "gpu_tolerance_gain", None), getattr(a, "gpu_tolerance_z", None)
    if (gain is None) != (z is None):
        _say("AGREEMENT_RECORD REFUSED: give both --gpu-tolerance-gain and --gpu-tolerance-z, or neither")
        return 2
    if gain is not None:
        tol = {"gain": gain, "z": z, "registered": time.strftime("%Y-%m-%d"), "basis": "given on the command line"}
    else:
        tol = REGISTERED_GPU_TOLERANCES.get(rec["gpu_class"])
    if tol is not None:
        why_tol = gpu_tolerance_refusal(tol)
        if why_tol:
            _say("AGREEMENT_RECORD REFUSED: GPU tolerance %s" % why_tol)
            return 2
        rec["gpu_tolerance"] = dict(tol)
    ok, why = agreement_ok(rec, rec["gpu_class"])
    os.makedirs(a.out_dir, exist_ok=True)
    with open(os.path.join(a.out_dir, "%s.json" % rec["gpu_class"]), "w", encoding="utf-8") as f:
        json.dump(rec, f, indent=1, sort_keys=True)
    _say("AGREEMENT_RECORD %s %s: %s; GPU tolerance %s" % (
        rec["gpu_class"], "ACCEPTED" if ok else "NOT ACCEPTED", why,
        "gain %g / z %g" % (rec["gpu_tolerance"]["gain"], rec["gpu_tolerance"]["z"]) if "gpu_tolerance" in rec
        else "none (the CPU rule applies)"))
    return 0 if ok else 3


def cmd_gpu_validator_child(rest):
    if not full_validator_available():
        _say("REFUSED: " + PUBLIC_LIGHT_ONLY)
        return 2
    import torch
    flags = apply_gpu_numerics(torch, os.environ)
    _say("[node] GPU validator numerics %s" % json.dumps(flags, sort_keys=True))
    import glm_s1_attester
    return glm_s1_attester.main(rest)


def cmd_run(a, *, spawn=None, profile=None, selftests=None, tree=None, vram_reader=None):
    """Self-tests, plan, supervise. `spawn`, `profile`, `selftests` are injectable (tests)."""
    if not a.workdir:
        a.workdir, why = default_workdir(a.manifest)
        if why:
            _say("NEURA_NODE_EXIT NO-START %s" % why)
            return 6
    bad = None if getattr(a, "allow_temp_workdir", False) else workdir_refusal(a.workdir)
    if bad:
        _say("NEURA_NODE_EXIT NO-START %s" % bad)
        return 6
    _say("[node] work dir %s" % a.workdir)
    os.makedirs(a.workdir, exist_ok=True)
    st = selftests or {}
    ok, line = st.get("kat", kat_selftest)()
    _say(line)
    if not ok:
        _say("NEURA_NODE_EXIT NO-START shared-round self-test NO-GO")
        return 3
    bad = manifest_refusal(a.manifest)
    if bad:
        _say("NEURA_NODE_EXIT NO-START manifest refused: %s" % bad)
        return 5
    probed = not (profile or a.profile_json)
    p = profile or (Profile(**json.load(open(a.profile_json, encoding="utf-8"))) if a.profile_json
                    else probe_profile())
    rec = load_agreement(a.agreement_dir, p.gpu_class) if a.agreement_dir and p.gpu_name else None
    why = gpu_votes_refusal(getattr(a, "gpu_votes", "shadow"), rec)     # fix 2: GPU votes shadow by default
    if why:
        _say("NEURA_NODE_EXIT NO-START --gpu-votes %s: %s" % (a.gpu_votes, why))
        return 7
    full_ok = full_validator_available()
    seat_ok = gpu_seat_status(a.box) if not a.fixture else True
    if not full_ok:
        _say("[node] %s" % PUBLIC_LIGHT_ONLY)
    gpu_ok = None
    if full_ok and agreement_ok(rec, p.gpu_class)[0] and a.want in ("auto", "gpu"):
        _small, budget = gpu_budget(p)
        gpu_ok, why = st.get("gpu", lambda cap: gpu_selfcheck_subprocess(cap, a.python))(
            min(GPU_SELFCHECK_CAP_GIB, budget))
        _say("[node] GPU self-check: %s" % why)
        if probed:                  # the self-check left a CUDA context in THIS process: count it as held (fix 1)
            mem = gpu_mem_now()
            p.gpu_used_gib = round(p.gpu_total_gib if mem is None else mem[0], 2)
    att_extra = None
    if a.attester_args:
        with open(a.attester_args, encoding="utf-8") as f:
            att_extra = [str(x) for x in json.load(f)]
    small_card = bool(p.gpu_name) and is_small_card(p.gpu_total_gib)
    val_fp = validator_gpu_footprint(att_extra, small_card)
    if p.gpu_name:
        _say("[node] VRAM at plan time: card %.2f GiB, held by others %.2f GiB%s; GPU validator footprint %.2f GiB "
             "(measured)" % (p.gpu_total_gib, p.gpu_used_gib, "" if small_card else
                             ", owner share kept %.1f GiB" % OWNER_VRAM_GIB, val_fp))
    cpu_mode = "strict-scalar" if p.cpu_vendor == "intel" else "off"
    cpu_ok = None
    if full_ok and cpu_mode != "off" and a.want in ("auto", "cpu", "gpu"):
        cpu_ok, why = st.get("cpu", lambda m, t: cpu_repro_selftest(m, t, a.python))(cpu_mode, max(1, min(4,
                                                                                         p.cores // 2)))
        _say("[node] cpu-repro %s self-check: %s" % (cpu_mode, why))
    pl = plan(p, agreement=rec, gpu_selfcheck_ok=gpu_ok, cpu_repro_ok=cpu_ok, want=a.want, validator_gpu_gib=val_fp,
              full_validator=full_ok, gpu_seat=seat_ok)
    if not a.fixture:
        try:
            with open(a.manifest, encoding="ascii") as f:
                man = json.load(f)
        except (OSError, ValueError):
            man = None
        if isinstance(man, dict):
            has_miner, why = bound_miner_role(man, validator_address(a, man.get("run_tag", "")))
            if not has_miner:
                pl["miner"] = None
                pl["reasons"].append(why)
    pl["validator"]["gpu_votes"] = a.gpu_votes if pl["validator"]["device"] == "cuda" else None
    with open(os.path.join(a.workdir, "plan.json"), "w", encoding="utf-8") as f:
        json.dump(pl, f, indent=1, sort_keys=True)
    _say("[node] plan: miner %s | validator %s | %s" % (pl["miner"], pl["validator"]["mode"],
                                                        "; ".join(pl["reasons"])))
    specs = build_children(pl, a)
    lease = None
    if pl["validator"]["mode"] == "gpu-timeslice":
        from sr_net.gpu_lease import GpuLease
        lease = GpuLease(os.path.join(a.workdir, "lease"))
    guard = None
    if pl["validator"]["device"] == "cuda" and any(s.name == "attester" for s in specs):
        guard = VramGuard(vram_reader or gpu_mem_now, small=small_card, mode=pl["validator"]["mode"],
                          validator_gib=val_fp, seat_gib=MINER_SEAT_GIB + MINER_SEAT_CTX_GIB,
                          others_gib=p.gpu_used_gib)
    shadow = None
    if pl["validator"]["device"] == "cuda" and att_extra and getattr(a, "gpu_shadow_cpu_rows", ""):
        out = att_extra[att_extra.index("--out") + 1] if "--out" in att_extra[:-1] else ""
        if out:
            tau, tau_src = gpu_shadow_tau(rec, p.gpu_class)
            shadow = GpuShadow(out, a.gpu_shadow_cpu_rows, os.path.join(a.workdir, "gpu_shadow"), mode=a.gpu_votes,
                               record=rec, tau=tau, tau_source=tau_src)
            _say("[node] GPU votes: %s (weight %s): GPU rows %s compared with CPU rows %s at gain %g / z %g (%s)"
                 % (a.gpu_votes, gpu_verdict_weight(a.gpu_votes, rec), out, a.gpu_shadow_cpu_rows, tau[0], tau[1],
                    tau_src))
    sup = Supervisor(specs, mode=pl["validator"]["mode"], spawn=spawn or popen_spawn(os.path.join(a.workdir, "logs")),
                     miner_stage=miner_stage_reader(a.workdir), lease=lease,
                     stop_file=a.stop_file or os.path.join(a.workdir, "STOP"),
                     tree=(tree if tree is not None else ProcTree() if spawn is None else None),   # a test spawn
                     vram=guard, shadow=shadow)      # fakes pids: never walk the real process table for them
    try:
        while sup.tick():
            time.sleep(float(a.tick))
    except KeyboardInterrupt:
        for n in list(sup.procs):
            sup._stop(n, "interrupted")
        return 130
    finally:                                     # any supervisor failure: never leave a child (or its seat) running
        for n in list(sup.procs):
            try:
                sup._stop(n, "supervisor exiting")
            except Exception as e:               # noqa: BLE001
                _say("[node] could not stop %s: %s" % (n, e))
    failed = [n for n, s in sup.specs.items() if s.required and not sup.done.get(n)]
    sup.shadow_update()
    if shadow is not None:
        _say("[node] %s" % shadow.line())
    vr = "" if guard is None else " vram_samples=%d owner_min_gib=%s guard_stops=%d" % (
        guard.samples, None if guard.min_share is None else round(guard.min_share, 2), guard.guard_stops)
    _say("NEURA_NODE_EXIT %s done=%s failed=%s preempted=%d leftover=%s%s" % (a.index, sorted(sup.done), failed,
                                                                           sup.preempted,
                                                                           [x[0] for x in sup.leftover], vr))
    return 0 if not failed else 4


def parse_args(argv):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("plan")
    pp.add_argument("--profile-json")
    pp.add_argument("--agreement-dir", default="")
    pp.add_argument("--want", choices=("auto", "gpu", "cpu", "light"), default="auto")
    pp.add_argument("--attester-args", default="", help="JSON list: the S1 child's args (decides its VRAM footprint)")
    pp.add_argument("--box", choices=("5090", "4060"), default="5090", help="which GPU seat entry to look for")
    pp.add_argument("--assume-selfchecks", action="store_true", help="dry run: plan as if the GPU / cpu-repro "
                    "self-checks passed (they are never run by `plan`)")
    r = sub.add_parser("run")
    r.add_argument("--manifest", required=True)
    r.add_argument("--manifest-sha", required=True)
    r.add_argument("--relay", required=True)
    r.add_argument("--workdir", default="", help="node state (durable; temp folders are refused); default "
                   "%s/<manifest run_tag>" % DEFAULT_WORK_ROOT)
    r.add_argument("--allow-temp-workdir", action="store_true", help="TESTS ONLY: accept a work dir in a temp folder")
    r.add_argument("--index", type=int, required=True, help="node index: test keys node-I (miner), validator-I")
    r.add_argument("--miner-key", default="")
    r.add_argument("--validator-key", default="")
    r.add_argument("--box", choices=("5090", "4060"), default="5090")
    r.add_argument("--fixture", action="store_true", help="numpy fixture miner (CPU tests)")
    r.add_argument("--profile-json")
    r.add_argument("--agreement-dir", default="")
    r.add_argument("--attester-args", default="", help="JSON list: the S1 child's live-lane args (optional)")
    r.add_argument("--want", choices=("auto", "gpu", "cpu", "light"), default="auto")
    r.add_argument("--python", default="")
    r.add_argument("--poll", default="1")
    r.add_argument("--tick", default="1")
    r.add_argument("--max-round", type=int, default=0)
    r.add_argument("--stop-file", default="")
    r.add_argument("--theta0", default="", help="theta_0 npz, passed to the round validator and the miner child "
                   "(a real campaign's children refuse without theta_0)")
    r.add_argument("--gpu-votes", choices=GPU_VOTE_MODES, default="shadow", help="GPU-derived S1 verdicts: "
                   "shadow (default: recorded + compared, weight 0); count refuses to start in this build")
    r.add_argument("--gpu-shadow-cpu-rows", default="", help="the CPU validator's rows JSONL to compare the GPU "
                   "validator's rows with (shadow evidence in <workdir>/gpu_shadow)")
    r.add_argument("--keep-free-gib", default="", help="relay keep-free gate for the sr_miner children "
                   "(absent = their default, 8 GiB)")
    ra = sub.add_parser("record-agreement")
    ra.add_argument("--report", required=True)
    ra.add_argument("--gpu-name", required=True)
    ra.add_argument("--out-dir", required=True)
    ra.add_argument("--gpu-tolerance-gain", type=float, default=None,
                    help="GPU-specific |d gain| tolerance for this class (default: the registered one, if any)")
    ra.add_argument("--gpu-tolerance-z", type=float, default=None,
                    help="GPU-specific |d z| tolerance for this class (give both or neither)")
    return ap.parse_args(argv)


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv and argv[0] == "gpu-validator-child":
        rest = argv[1:]
        if rest and rest[0] == "--":
            rest = rest[1:]
        return cmd_gpu_validator_child(rest) if require_shadow() else 2
    if argv and argv[0] == "gpu-selfcheck-child":
        ok, why = gpu_selfcheck(float(argv[1]))
        _say("GPU_SELFCHECK %s %s" % ("PASS" if ok else "FAIL", why))
        return 0
    if argv and argv[0] == "genesis":
        return cmd_genesis(None, argv[1:]) if require_shadow() else 2
    a = parse_args(argv)
    if a.cmd in ("run",) and not require_shadow():
        return 2
    return {"plan": cmd_plan, "run": cmd_run, "record-agreement": cmd_record_agreement}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
