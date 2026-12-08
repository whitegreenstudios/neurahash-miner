"""PUBLIC SHARED-ROUND GPU SEAT (release 3.10.0): run ONE shared-round seat on the PUBLIC GLM runner.

The all-in-one node's miner (tools/sr_miner.py miner --trainer gpu -> tools/sr_net/gpu_seat.SeatRunnerTrainer) builds a
protocol START BUNDLE (tools/shared_round_shadow/start_bundle.py) for every seat it holds and launches this script:

    python tools/sr_seat.py run --box 5090|4060 --bundle DIR --out-dir DIR

It trains the seat on the GLM-4.7-Flash LoRA runner that this repository already ships for the glm-node trial
(glm-node/lib/runner/glm47_h1x_chain.py, single-node "twin" mode: the dense LoRA surface, --expert-targets from the
recipe) and writes the seat's output npz (seat_adapter.save_seat_output: leaf = bf16(theta_r - theta_H), the AdamW state
after H steps) under the name sr_net expects. TEST-ONLY / DEFAULT OFF like the rest of the shared round.

How each protocol input reaches the UNCHANGED runner
  rows      a DERIVED corpus: the bundle's rows, in protocol order, at lines [t*rps, (t+H)*rps), the recipe's row
            universe (the first n_rows_universe usable rows of the base corpus) everywhere else; the runner reads it
            with --row-order file and stops at --steps-limit t+H. verify_binding() proves, with the runner's OWN
            selection functions (extracted from the runner file by AST, nothing else executed), that steps t+1..t+H
            train exactly the bundle's rows.
  t         --resume-from a small seat HEADER (step = t, the recipe's expert targets). The runner runs in a FRESH
            process (tools/sr_seat_child.py, laid out as glm-node starts it: cwd = the runner's directory, nothing of
            this repository's tools/ on sys.path, the runner's model paths in NEURAHASH_SD_* as glm-node sets them).
            There the runner module is imported and its load_step_ckpt replaced: the runner's own fresh surface is
            kept and the optimizer's load_state_dict is called, which an AdamW hook turns into installing theta_r and
            the bundle's AdamW state (m, v, t), read back bit for bit. The runner's lr schedule and row window continue
            from t. No template checkpoint and no file of any earlier run is needed.
  outputs   the child snapshots the optimizer before optimizer call 1 and after call H; this script checks the start
            snapshot against the bundle (params, state, lr of step t+1) and writes the seat output.
  numerics  bf16 reduced-precision reductions OFF (read back) before the runner starts; this box's determinism
            fingerprint (nvidia-smi + torch, no CUDA context; runner_sha = sha256 of the runner file) must be the
            bundle's registered class, else the seat is REFUSED (exit 3).
  VRAM      tools/vram_policy.py: the recipe's vram_cap_gb must pass cap_refusal on this card (8 GB class: <= the
            standing 6.5 GiB cap; larger cards: card - cap >= the owner's 8 GiB) or the seat REFUSES (exit 3); the
            runner's own --vram-cap (set_per_process_memory_fraction before its first CUDA call) enforces it, and
            this script refuses if CUDA was initialised before the runner.
  floors    start only with available RAM >= the start floor; a 2 s watchdog ends this process below the kill floor.

Configuration (no machine paths in the code; every path comes from the environment or a profile file):
  NEURAHASH_SEAT_RUNNER       the runner file (default: glm-node/lib/runner/glm47_h1x_chain.py in this repository)
  NEURAHASH_SEAT_CONFIG_DIR   GLM-4.7-Flash config directory (the glm-node install's <base>/config)
  NEURAHASH_SEAT_SHARD_DIR    the trunk shards (the glm-node install's <base>; default: the config directory)
  NEURAHASH_SEAT_PACK_DIR     expert layer packs (the glm-node install's --pack-dir)
  NEURAHASH_SEAT_BASE_DATA    the base corpus file named by the recipe (public: glm-node/fetch_corpus.py builds
                              e5_scimc_train.jsonl); its sha256 must equal the recipe's base_corpus_sha
  NEURAHASH_SEAT_MIN_START_RAM_GIB / NEURAHASH_SEAT_KILL_RAM_GIB   RAM floors (defaults 16/10 GiB, 8 GB class 10/6)
  NEURAHASH_SEAT_PIN_LAYERS / NEURAHASH_SEAT_VRAM_CAP_GB   3.10.2, optional: THIS PC's expert residency -- keep N MoE
                              layers in VRAM (cap >= 6.4 + 1.125 x N GiB at micro_batch 18, 6.0 + 1.125 x N at 2;
                              and the owner's VRAM share rule) instead of streaming them from disk every step. Placement only: the campaign recipe, the bundle and
                              every hash are unchanged; unset = the recipe's values (e.g. a 5090: 8 and 16).
  NEURAHASH_SEAT_PROFILE      optional JSON file with the same keys in lower case (runner, config_dir, shard_dir,
                              pack_dir, base_data, min_start_ram_gib, kill_ram_gib); the environment wins over the file
  NEURAHASH_ST_*              passed to the runner unchanged (its read-ahead knobs; defaults READ_THREADS 4, PREFETCH 1)
  NEURAHASH_ST_GPU4=1         3.11.2, optional: read the expert packs through a compressed (nibble-4, lossless) copy
                              made by glm-node/tools/nb4_convert.py and decode it on the GPU. Placement only: the
                              decoded bytes are the raw pack's, every slab is checked, and any layer whose copy does
                              not match its raw pack is read raw. With it on (and a converted set present) the seat
                              uses 8 read threads instead of 4. Unset = 3.11.1 exactly.
  NEURAHASH_SEAT_PACK_C4_DIR  3.11.2, optional: where the compressed set is (default: <pack_dir>_c4); passed to the
                              runner as NEURAHASH_ST_GPU4_DIR, only when NEURAHASH_ST_GPU4=1

Other subcommands (run on the GPU PC; nothing here runs in the CPU tests except through fakes):
  fingerprint --box B          print this box's raw / canonical determinism fingerprint and class (no CUDA context)
  setup --box B --out FILE     add this box's raw fingerprint to a genesis --setup-json file
  recipe [--out FILE]          the PUBLIC recipe (E0 recipe on the public corpus) for genesis --recipe-json
  theta0 --out FILE.npz        the runner's fresh trainable surface in optimizer order (genesis --theta0): one
                               runner start, captured before optimizer call 1, nothing trained
"""
from __future__ import annotations

import argparse
import ast
import hashlib
import io
import json
import math
import os
import random
import subprocess
import sys
import threading
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from neura_l1 import shared_round as SR  # noqa: E402
from shared_round_shadow import seat_adapter as SA  # noqa: E402
from shared_round_shadow import start_bundle as SB  # noqa: E402
import vram_policy as VP  # noqa: E402
import sr_seat_child as CH  # noqa: E402  (stdlib only at import)
from sr_net import procbind as PB  # noqa: E402  (stdlib only)

EXIT_REFUSED, EXIT_FLOOR, EXIT_START_MISMATCH, EXIT_NO_OUTPUT = 3, 86, 4, 5
DEFAULT_RUNNER = os.path.join(ROOT, "glm-node", "lib", "runner", "glm47_h1x_chain.py")
SEAT_HEADER_TAG = CH.HEADER_TAG
CHILD = os.path.join(HERE, "sr_seat_child.py")
TEST_SMI_ENV = "NEURAHASH_SEAT_TEST_SMI"        # TESTS ONLY: "gpu name|driver|total GiB" instead of nvidia-smi

# The public corpus the glm-node trial pins (glm-node/manifests/corpus_manifest.json; built by glm-node/fetch_corpus.py).
PUBLIC_CORPUS = {"name": "e5_scimc_train.jsonl",
                 "sha256": "f9b00e91e50d9eea668e6e520d1b0ba5e1228fa5911de7cb4b4b35520fbf85da", "rows": 19792}
# The shared round's E0 recipe with the public corpus as its base (the E0 replay corpus is not distributed).
# 3.11.0: micro_batch 18 (one pass per 18-row step) with a 1620 tokens-per-pass cap (18 x 90, the largest pass
# measured to fit an 8 GB card under its 6.5 GiB cap; a step over it is split into the fewest equal groups, ~2% of the
# public corpus' steps, each 2 x 9). Measured 2026-12-08: RTX 4060 91.0 -> 47.7 s/step, RTX 5090 ~40 -> ~19 s/step.
# A campaign records its recipe at genesis: campaigns made by 3.10.x (micro_batch 2, no cap key) keep running exactly
# as they were made.
PUBLIC_RECIPE = dict(SB.E0_RECIPE, micro_batch=18, max_tokens_per_pass=1620,
                     base_corpus=PUBLIC_CORPUS["name"], base_corpus_sha=PUBLIC_CORPUS["sha256"])
ENV_KEYS = {"runner": "NEURAHASH_SEAT_RUNNER", "config_dir": "NEURAHASH_SEAT_CONFIG_DIR",
            "shard_dir": "NEURAHASH_SEAT_SHARD_DIR",
            "pack_dir": "NEURAHASH_SEAT_PACK_DIR", "base_data": "NEURAHASH_SEAT_BASE_DATA",
            "min_start_ram_gib": "NEURAHASH_SEAT_MIN_START_RAM_GIB", "kill_ram_gib": "NEURAHASH_SEAT_KILL_RAM_GIB",
            # 3.10.2: this PC's expert residency (placement only; unset = the recipe's values, behaviour unchanged)
            "pin_layers": "NEURAHASH_SEAT_PIN_LAYERS", "vram_cap_gb": "NEURAHASH_SEAT_VRAM_CAP_GB",
            # 3.11.2: the compressed (nibble-4) pack set; used only when NEURAHASH_ST_GPU4=1 (placement only)
            "pack_c4_dir": "NEURAHASH_SEAT_PACK_C4_DIR"}
# 3.11.2: the compressed-pack opt-in. With it on, the runner's GPU decoder reads ~25% fewer bytes per step, and the
# read side is the bottleneck, so the seat uses 8 read threads (measured 2026-12-08, RTX 4060: 46.49 s/step raw at 8
# threads -> 34.61 s/step compressed, bit-identical); unset, everything is exactly 3.11.1 (4 threads).
ENV_GPU4 = "NEURAHASH_ST_GPU4"
ENV_GPU4_DIR = "NEURAHASH_ST_GPU4_DIR"
NB4_SET_NAME = "nb4_set.json"
GPU4_READ_THREADS = "8"
# GLM-4.7-Flash: MoE layers 1..46 can be held resident (the runner pins range(1, 1 + pin_layers)); each resident layer
# costs ~1.125 GiB of VRAM; with no layer resident a seat peaks at 5.54-5.76 GiB at micro_batch 2 (measured
# 2026-12-07, 5090). 3.11.0: at micro_batch 18 with the 1620 tokens-per-pass cap the base peak is ~6.36 GiB reserved
# (measured 2026-12-08: RTX 4060 pin 0 6.359 GiB under its 6.5 cap; RTX 5090 pin 10 17.61 GiB = 6.36 + 10 x 1.125),
# so a recipe with micro_batch > 2 is checked against SEAT_BASE_PEAK_GIB_WIDE. Unpinned seats are not checked here
# (the recipe's own cap applies), so the 8 GB class's 6.5 GiB cap is unchanged.
GLM_MOE_LAYERS = 46
PIN_LAYER_GIB = 1.125
SEAT_BASE_PEAK_GIB = 6.0
SEAT_BASE_PEAK_GIB_WIDE = 6.4


def _say(msg):
    print(msg, flush=True)


def _sha_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ configuration
def seat_config(environ=None, small_card=False):
    """The seat's paths and floors: NEURAHASH_SEAT_* variables, else the NEURAHASH_SEAT_PROFILE file, else defaults
    (the in-repo runner; RAM floors 16 / 10 GiB, 8 GB class 10 / 6). Paths without a default stay ""."""
    env = os.environ if environ is None else environ
    prof = {}
    pf = env.get("NEURAHASH_SEAT_PROFILE", "").strip()
    if pf:
        with open(pf, encoding="utf-8") as f:
            prof = json.load(f)
    cfg = {"runner": DEFAULT_RUNNER, "config_dir": "", "shard_dir": "", "pack_dir": "", "base_data": "",
           "min_start_ram_gib": 10.0 if small_card else 16.0, "kill_ram_gib": 6.0 if small_card else 10.0,
           "pin_layers": None, "vram_cap_gb": None, "pack_c4_dir": ""}
    for k, ek in ENV_KEYS.items():
        v = env.get(ek, "").strip() or prof.get(k)
        if v not in (None, ""):
            if k == "pin_layers":
                cfg[k] = int(v)
            elif k.endswith("_gib") or k == "vram_cap_gb":
                cfg[k] = float(v)
            else:
                cfg[k] = str(v)
    cfg["shard_dir"] = cfg["shard_dir"] or cfg["config_dir"]
    return cfg


def config_problems(cfg):
    """What stops a real seat from starting on this PC (empty list = configured)."""
    out = []
    if not os.path.isfile(cfg["runner"]):
        out.append("runner %s not found (NEURAHASH_SEAT_RUNNER)" % cfg["runner"])
    for k, what in (("config_dir", "GLM config / trunk directory"), ("pack_dir", "expert layer packs")):
        if not cfg[k]:
            out.append("%s not set (%s)" % (what, ENV_KEYS[k]))
        elif not os.path.isdir(cfg[k]):
            out.append("%s %s is not a directory (%s)" % (what, cfg[k], ENV_KEYS[k]))
    if cfg["shard_dir"] and cfg["shard_dir"] != cfg["config_dir"] and not os.path.isdir(cfg["shard_dir"]):
        out.append("trunk shard directory %s is not a directory (%s)" % (cfg["shard_dir"], ENV_KEYS["shard_dir"]))
    if not cfg["base_data"]:
        out.append("base corpus not set (%s)" % ENV_KEYS["base_data"])
    elif not os.path.isfile(cfg["base_data"]):
        out.append("base corpus %s not found (%s)" % (cfg["base_data"], ENV_KEYS["base_data"]))
    return out


# ------------------------------------------------------------------------------------------------ GPU queries
def smi(query, environ=None, run=subprocess.run):
    """One nvidia-smi --query-gpu row as strings. TESTS ONLY: TEST_SMI_ENV answers name / driver_version /
    memory.total instead (no GPU is touched by the CPU tests)."""
    env = os.environ if environ is None else environ
    fake = env.get(TEST_SMI_ENV, "").strip()
    if fake:
        name, driver, total = (fake.split("|") + ["", "", "0"])[:3]
        table = {"name": name, "driver_version": driver, "memory.total": str(float(total) * 1024.0)}
        return [table[q] for q in query.split(",")]
    r = run(["nvidia-smi", "--query-gpu=" + query, "--format=csv,noheader,nounits"], capture_output=True,
            encoding="utf-8", errors="replace", timeout=60, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    lines = [x.strip() for x in (r.stdout or "").replace("\r", "").split("\n") if x.strip()]
    if r.returncode != 0 or not lines:
        raise RuntimeError("nvidia-smi %s failed: rc %s %r" % (query, r.returncode, (r.stderr or "")[:200]))
    return [x.strip() for x in lines[0].split(",")]


def card_total_gib(environ=None, run=subprocess.run):
    """GPU 0's size in GiB, or 0.0 when no NVIDIA GPU answers."""
    try:
        return float(smi("memory.total", environ, run)[0]) / 1024.0
    except (RuntimeError, OSError, subprocess.SubprocessError, ValueError, IndexError):
        return 0.0


def vram_refusal(total_gib, cap_gib):
    """None = the recipe's per-process cap is allowed on this card (tools/vram_policy.cap_refusal), else why not."""
    if float(total_gib) <= 0:
        return "no NVIDIA GPU answered nvidia-smi"
    return VP.cap_refusal(total_gib, cap_gib)


def box_fingerprint(runner_sha, torch_mod, smi_fn=None):
    """The RAW determinism fingerprint of this box (SR.DET_FINGERPRINT_KEYS) without a CUDA context: GPU name and
    driver from nvidia-smi, builds and flags from torch's Python-side state."""
    smi_fn = smi_fn or smi
    name, driver = smi_fn("name,driver_version")[:2]
    t = torch_mod
    flags = {"bf16_reduced_precision_reduction": bool(t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
             "cudnn_benchmark": bool(t.backends.cudnn.benchmark),
             "cudnn_deterministic": bool(t.backends.cudnn.deterministic),
             "deterministic_algorithms": bool(t.are_deterministic_algorithms_enabled()),
             "tf32_matmul": bool(t.backends.cuda.matmul.allow_tf32)}
    return {"gpu_model": name, "framework_build": "torch-" + str(t.__version__),
            "toolkit_build": "cuda-" + str(t.version.cuda), "dnn_build": "cudnn-" + str(t.backends.cudnn.version()),
            "driver_major": driver, "runner_sha": str(runner_sha)[:64], "determinism_flags": flags}


def check_box(bundle, raw_fp):
    """(ok, reason): this box's fingerprint is the bundle's registered class, with the bf16 flag OFF."""
    try:
        fp = SR.canonical_fingerprint(raw_fp)
    except ValueError as e:
        return False, "bad_fingerprint: %s" % e
    if fp["determinism_flags"].get("bf16_reduced_precision_reduction") != "0":
        return False, "bf16_reduced_precision_reduction_not_off"
    if fp != bundle.manifest["det_fingerprint"]:
        diff = sorted(k for k in fp if fp[k] != bundle.manifest["det_fingerprint"].get(k))
        return False, "fingerprint_differs: %s" % ",".join(diff)
    if SR.det_class(fp) != bundle.manifest["det_class"]:
        return False, "det_class_mismatch"
    return True, "ok"


# ------------------------------------------------------------------------------------------------ rows / corpus
def universe_lines(base_path, n_universe):
    """The first n_universe USABLE rows of the base corpus as raw JSON lines (the runner's load_rows_file_order rule:
    file-object iteration, blank lines skipped, prompt AND completion truthy)."""
    out = []
    with io.open(base_path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("completion") and d.get("prompt"):
                out.append(line.rstrip("\r\n"))
                if len(out) == n_universe:
                    break
    if len(out) < n_universe:
        raise ValueError("base corpus has %d usable rows, the universe needs %d" % (len(out), n_universe))
    return out


def derived_layout(n_universe, rows, t, rows_per_step):
    """Universe index of every line of the derived corpus: the seat's rows at [t*rps, t*rps + len(rows)), the
    universe (cycled) elsewhere. Its length is the --n-rows the runner gets."""
    lo = int(t) * int(rows_per_step)
    n = max(int(n_universe), lo + len(rows))
    lay = [i % int(n_universe) for i in range(n)]
    for j, r in enumerate(rows):
        lay[lo + j] = int(r)
    return lay


def write_derived_corpus(base_path, out_path, bundle):
    man = bundle.manifest
    uni = universe_lines(base_path, man["recipe"]["n_rows_universe"])
    lay = derived_layout(len(uni), man["rows"], man["t"], man["rows_per_step"])
    with io.open(out_path, "w", encoding="utf-8", newline="\n") as fh:
        for i in lay:
            fh.write(uni[i] + "\n")
    lo = man["t"] * man["rows_per_step"]
    return {"path": out_path, "sha": _sha_file(out_path), "n_rows": len(lay), "window": [lo, lo + len(man["rows"])],
            "layout_sha": hashlib.sha256(SR.canonical(lay)).hexdigest()}


def runner_functions(runner_path, names=("load_rows_file_order", "row_id", "rows_for_step", "lr_at")):
    """The named top-level functions of the runner file, compiled from ITS source (AST; nothing else is executed)."""
    with io.open(runner_path, encoding="utf-8") as fh:
        src = fh.read()
    tree = ast.parse(src)
    ns = {"io": io, "json": json, "hashlib": hashlib, "random": random, "math": math}
    found = {n.name: ast.get_source_segment(src, n) for n in tree.body
             if isinstance(n, ast.FunctionDef) and n.name in names}
    missing = [n for n in names if n not in found]
    if missing:
        raise ValueError("runner %s lacks %s" % (runner_path, missing))
    for n in names:
        exec(compile(found[n], runner_path, "exec"), ns)            # noqa: S102 (the configured runner's own code)
    return {n: ns[n] for n in names}


class _TwinPlan:
    mode, node, n_nodes, node_index = "twin", "A", 1, 0


def verify_binding(runner_path, corpus_path, bundle, n_rows_flag, base_path=None):
    """Prove with the runner's own selection code that steps t+1..t+H of a twin run over `corpus_path`
    (--row-order file, --n-rows n_rows_flag) train exactly the bundle's rows, in order."""
    fn = runner_functions(runner_path)
    man = bundle.manifest
    rows, info = fn["load_rows_file_order"](corpus_path, n_rows_flag, shuffle_seed=None)
    got = []
    for s in range(man["t"] + 1, man["t"] + man["h_steps"] + 1):
        blk = fn["rows_for_step"](rows, s, _TwinPlan(), man["rows_per_step"])
        if len(blk) != man["rows_per_step"]:
            return {"ok": False, "why": "step %d gets %d rows" % (s, len(blk))}
        got.extend(blk)
    want = None
    if base_path is not None:
        uni = [json.loads(x) for x in universe_lines(base_path, man["recipe"]["n_rows_universe"])]
        want = [uni[i] for i in man["rows"]]
    ok = (want is None or got == want) and info["rows_selected"] == n_rows_flag and info["row_order"] == "file"
    ids = [fn["row_id"](r) for r in got]
    return {"ok": bool(ok), "checked_content": want is not None, "n_rows_selected": info["rows_selected"],
            "selected_order_sha256": info["selected_order_sha256"],
            "seat_ids_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()}


def expected_lr(runner_path, bundle, step):
    rc = bundle.manifest["recipe"]
    return runner_functions(runner_path)["lr_at"](step, rc["lr"], rc["warmup"], total_steps=None,
                                                  schedule=rc["lr_schedule"])


# ------------------------------------------------------------------------------------------------ runner command
def run_id_of(bundle):
    m = bundle.manifest
    return "sr_r%04d_s%02d_%s_%s" % (m["r"], m["seat"], m["role"][:4], m["miner"][:12])


def runner_argv(cfg, bundle, *, data, data_sha, n_rows, out_dir, resume_from=None, steps_limit=None, pin_layers=None,
                vram_cap_gb=None):
    """The runner's argv for one seat: the recipe's flags plus the seat's corpus, row count, step limit, resume
    header and output directory. --ckpt-every 0: a seat never writes runner checkpoints (the seat output is the
    artefact). resume_from None = a fresh start (theta0)."""
    rc, m = bundle.manifest["recipe"], bundle.manifest
    rid = run_id_of(bundle)
    argv = ["--mode", rc["runner_mode"], "--expert-targets", rc["expert_targets"], "--run-id", rid,
            "--ns", rid.replace("_", ""),
            "--steps-limit", str(steps_limit if steps_limit is not None else m["t"] + m["h_steps"]),
            "--rows-per-step", str(rc["rows_per_step"]), "--seq-len", str(rc["seq_len"]),
            "--micro-batch", str(rc["micro_batch"])]
    if SB.max_tokens_per_pass_of(rc) is not None:       # 3.11.0: the campaign's cap; an older campaign has none
        argv += ["--max-tokens-per-pass", str(SB.max_tokens_per_pass_of(rc))]
    argv += ["--seed", str(rc["seed"]), "--n-rows", str(n_rows),
              "--row-order", rc["row_order"], "--lr", repr(float(rc["lr"])), "--warmup", str(rc["warmup"]),
              "--lr-schedule", rc["lr_schedule"], "--config-dir", cfg["config_dir"], "--pack-dir", cfg["pack_dir"],
              "--data", data, "--expect-corpus-sha", data_sha, "--out-dir", out_dir,
              "--vram-cap", repr(float(rc["vram_cap_gb"] if vram_cap_gb is None else vram_cap_gb)),
              "--g1-max-mean", repr(float(rc["g1_max_mean"])), "--max-hours", repr(float(rc["max_hours"])),
              "--pin-layers", str(rc["pin_layers"] if pin_layers is None else int(pin_layers)), "--ckpt-every", "0"]
    if resume_from:
        argv += ["--resume-from", resume_from]
    return argv


def check_start(bundle, snap_start, lr_expected=None):
    """(ok, reason): the runner's state before optimizer call 1 is the bundle's (params, m, v, t; lr of step t+1)."""
    params = SA.params_from_snapshot(snap_start)
    if sorted(params) != bundle.names:
        return False, "param_count %d != bundle %d" % (len(params), len(bundle.names))
    if SR.theta_root(params) != bundle.manifest["theta_root"]:
        return False, "start_params_differ_from_theta_r"
    if bundle.fresh:
        if any(x is not None for x in snap_start["m"]) or any(float(s) != 0.0 for s in snap_start["step"]):
            return False, "fresh_bundle_but_optimizer_state_present"
    else:
        st = SA.state_from_snapshot(snap_start)
        if st["t"] != bundle.t:
            return False, "start_t %d != bundle %d" % (st["t"], bundle.t)
        if SR.state_sha(SR.state_blob(st)) != bundle.manifest["start_state_sha"]:
            return False, "start_state_differs"
    if lr_expected is not None and any(float(x) != float(lr_expected) for x in snap_start.get("lr", [])):
        return False, "lr %s != expected %r (step offset not applied)" % (snap_start.get("lr"), lr_expected)
    return True, "ok"


def collect(bundle, snap_start, snap_end, fingerprint=None, meta=None, lr_expected=None):
    """The seat's SeatOutput from its two snapshots, verified against the bundle."""
    ok, why = check_start(bundle, snap_start, lr_expected)
    if not ok:
        raise ValueError("start snapshot is not the bundle's: %s" % why)
    st_end = SA.state_from_snapshot(snap_end)
    want_t = bundle.t + bundle.manifest["h_steps"]
    if st_end["t"] != want_t:
        raise ValueError("end snapshot at t=%d, need t+H=%d" % (st_end["t"], want_t))
    n_rows = bundle.manifest["h_steps"] * bundle.manifest["rows_per_step"]
    md = dict(meta or {})
    md.update({"bundle_id": bundle.bundle_id, "start_state_sha": bundle.manifest["start_state_sha"],
               "theta_root": bundle.manifest["theta_root"], "rows_sha": bundle.manifest["rows_sha"]})
    out = SA.seat_output_from_snapshots(snap_start, snap_end, n_rows, fingerprint=fingerprint, meta=md)
    out.meta["leaf_sha"] = SR.leaf_sha(out.leaf)
    out.meta["state_after_sha"] = SR.state_sha(SR.state_blob(out.state_after))
    return out


def output_path(out_dir, bundle):
    m = bundle.manifest
    return os.path.join(out_dir, SA.seat_file_name(m["r"], m["seat"], m["role"], m["miner"]))


# ------------------------------------------------------------------------------------------------ floors
def available_ram_gib():
    try:
        import psutil
        return psutil.virtual_memory().available / float(1 << 30)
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
        s = MS()
        s.dwLength = ctypes.sizeof(MS)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        return s.ullAvailPhys / float(1 << 30)
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable:"):
                return int(line.split()[1]) / float(1 << 20)
    raise RuntimeError("cannot read available RAM")


_LIVE_CHILDREN = []                                      # runner processes of THIS seat (killed on a floor breach)


def _bind_child_to_this_process(proc):
    """Windows: put the runner in a job object with KILL_ON_JOB_CLOSE, so it dies whenever THIS process dies (floor
    breach, timeout kill by the miner, a stopped miner). Before 3.10.0-rc fix: os._exit / a parent kill left the
    runner orphaned with ~10 GiB of RAM and its VRAM. Elsewhere: no-op (the floor path kills it explicitly).
    3.10.2: the job-object code lives in sr_net/procbind.py, shared with the miner (which binds this seat)."""
    return PB.bind_to_this_process(proc)


def _floor_kill():
    """Floor breach: end every live runner of this seat, then this process (exit 86)."""
    for p in list(_LIVE_CHILDREN):
        try:
            if p.poll() is None:
                p.kill()
                p.wait(timeout=30)
        except Exception:                                                 # noqa: BLE001
            pass
    os._exit(EXIT_FLOOR)


def start_ram_watchdog(kill_gib, log_path, ram_fn=available_ram_gib, period=2.0, kill=_floor_kill):
    """2 s polls; ends the runner(s) and THIS process when available RAM falls below kill_gib (an unreadable value
    counts as a breach after 5 polls in a row)."""
    stop, miss = threading.Event(), [0]

    def loop():
        while not stop.is_set():
            try:
                ram, miss[0] = ram_fn(), 0
            except Exception:                                               # noqa: BLE001
                ram, miss[0] = None, miss[0] + 1
            breach = (ram is not None and ram < kill_gib) or miss[0] >= 5
            with open(log_path, "a", encoding="utf-8") as f:
                f.write("%s ram_avail %s%s\n" % (time.strftime("%H:%M:%S"), "MISSING" if ram is None else
                                                 "%.2f" % ram, " FLOOR KILL" if breach else ""))
            if breach:
                kill()
                return
            stop.wait(period)

    th = threading.Thread(target=loop, name="seat-floor", daemon=True)
    th.start()
    return stop


def seat_base_peak_gib(recipe):
    """A seat's measured VRAM peak with no expert layer resident, for this recipe's micro-batch (see the constants)."""
    return SEAT_BASE_PEAK_GIB if int(recipe["micro_batch"]) <= 2 else SEAT_BASE_PEAK_GIB_WIDE


def residency(cfg, recipe, total_gib):
    """This PC's (pin_layers, vram_cap_gb) and why not. 3.10.2: NEURAHASH_SEAT_PIN_LAYERS / NEURAHASH_SEAT_VRAM_CAP_GB
    let a big card keep expert layers resident instead of streaming them every step. They change WHERE weights live,
    never the math: the bundle, the recipe and every hash stay the campaign's (the in-class replica pair proves
    bit-identity at commit). Unset = the recipe's values. Returns {"pin_layers", "vram_cap_gb", "override", "why"}."""
    pin = int(recipe["pin_layers"]) if cfg.get("pin_layers") is None else int(cfg["pin_layers"])
    cap = float(recipe["vram_cap_gb"]) if cfg.get("vram_cap_gb") is None else float(cfg["vram_cap_gb"])
    out = {"pin_layers": pin, "vram_cap_gb": cap, "why": None,
           "override": (pin, cap) != (int(recipe["pin_layers"]), float(recipe["vram_cap_gb"]))}
    if not 0 <= pin <= GLM_MOE_LAYERS:
        out["why"] = "pin_layers %d outside 0..%d" % (pin, GLM_MOE_LAYERS)
        return out
    base = seat_base_peak_gib(recipe)
    need = base + PIN_LAYER_GIB * pin
    if pin and cap < need:
        out["why"] = ("pin_layers %d needs a VRAM cap of at least %.2f GiB (%.1f + %.3f x %d); cap is %.2f"
                      % (pin, need, base, PIN_LAYER_GIB, pin, cap))
        return out
    out["why"] = vram_refusal(total_gib, cap)
    return out


# ------------------------------------------------------------------------------------------------ driver
def prepare(box, bundle_dir, out_dir, cfg, environ=None):
    """CPU side, torch-free: configuration, bundle, VRAM rule, base corpus, derived corpus, row binding proof, runner
    argv. Raises SystemExit("REFUSED: ...") on anything that stops the seat."""
    b = SB.read_bundle(bundle_dir)
    SB.check_recipe(b.manifest["recipe"])
    rc = b.manifest["recipe"]
    os.makedirs(out_dir, exist_ok=True)
    probs = config_problems(cfg)
    if probs:
        raise SystemExit("REFUSED: seat not configured: %s" % "; ".join(probs))
    total = card_total_gib(environ)
    res = residency(cfg, rc, total)
    if res["why"]:
        raise SystemExit("REFUSED: VRAM: %s" % res["why"])
    if _sha_file(cfg["base_data"]) != rc["base_corpus_sha"]:
        raise SystemExit("REFUSED: base corpus %s sha256 differs from the recipe's base_corpus_sha"
                         % cfg["base_data"])
    data = os.path.join(out_dir, "seat_corpus.jsonl")
    dc = write_derived_corpus(cfg["base_data"], data, b)
    vb = verify_binding(cfg["runner"], data, b, dc["n_rows"], base_path=cfg["base_data"])
    if not vb["ok"]:
        raise SystemExit("REFUSED: the derived corpus does not bind the bundle's rows: %s" % vb)
    plan = {"box": box, "bundle_id": b.bundle_id, "out_dir": out_dir, "t": b.t, "h_steps": b.manifest["h_steps"],
            "fresh": b.fresh, "runner": cfg["runner"], "runner_sha": _sha_file(cfg["runner"]),
            "card_total_gib": round(total, 2), "vram_cap_gb": res["vram_cap_gb"], "pin_layers": res["pin_layers"],
            "recipe_vram_cap_gb": rc["vram_cap_gb"], "recipe_pin_layers": rc["pin_layers"],
            "residency_override": res["override"], "corpus": dc, "binding": vb,
            "lr_expected_step1": expected_lr(cfg["runner"], b, b.t + 1), "output": output_path(out_dir, b),
            "resume_header": os.path.join(out_dir, "seat_resume_header.pt")}
    plan["runner_argv"] = runner_argv(cfg, b, data=data, data_sha=dc["sha"], n_rows=dc["n_rows"],
                                      out_dir=os.path.join(out_dir, "runner"), resume_from=plan["resume_header"],
                                      pin_layers=res["pin_layers"], vram_cap_gb=res["vram_cap_gb"])
    return b, plan


def child_env(cfg, recipe, environ=None):
    """The runner process's environment, as glm-node builds it (glm_node.child_env): every NEURAHASH_* variable and
    PYTHONPATH removed, then the model paths, the reader knobs (NEURAHASH_ST_* of this environment kept) and the cap."""
    env = dict(os.environ if environ is None else environ)
    st = {k: v for k, v in env.items() if k.upper().startswith("NEURAHASH_ST_")}
    for k in [k for k in env if k.upper().startswith("NEURAHASH_")] + ["PYTHONPATH", "PYTHONHOME", "PYTHONSTARTUP",
                                                                         "CUBLAS_WORKSPACE_CONFIG"]:
        env.pop(k, None)
    env.update({"PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "USE_TF": "0", "USE_TORCH": "1",
                "TRANSFORMERS_NO_TF": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
                "NEURAHASH_SD_SHARD_DIR": cfg["shard_dir"], "NEURAHASH_SD_CONFIG_DIR": cfg["config_dir"],
                "NEURAHASH_SD_LAYER_PACK_DIR": cfg["pack_dir"], "NEURAHASH_ST_READ_THREADS": "4",
                "NEURAHASH_ST_PREFETCH": "1", "NEURAHASH_VRAM_CAP_GB": repr(float(recipe["vram_cap_gb"]))})
    if str(st.get(ENV_GPU4, "")).strip() == "1":
        c4 = gpu4_dir(cfg, st)
        env[ENV_GPU4_DIR] = c4
        if os.path.isfile(os.path.join(c4, NB4_SET_NAME)):
            env["NEURAHASH_ST_READ_THREADS"] = GPU4_READ_THREADS
    env.update(st)
    return env


def gpu4_dir(cfg, st=None):
    """3.11.2: the compressed pack set's directory: an explicit NEURAHASH_ST_GPU4_DIR (passed to the runner unchanged,
    so it wins), else NEURAHASH_SEAT_PACK_C4_DIR (or the profile's pack_c4_dir), else <pack_dir>_c4 (the runner's own
    default)."""
    st = st or {}
    d = str(st.get(ENV_GPU4_DIR, "")).strip() or cfg.get("pack_c4_dir")
    if not d and cfg.get("pack_dir"):
        d = os.path.normpath(cfg["pack_dir"]) + "_c4"
    return d


def _parent_torch():
    """torch in THIS process only for the fingerprint's Python-side fields (no CUDA context is created)."""
    import torch
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is not False:
        raise SystemExit("REFUSED: bf16 reduced-precision flag did not read back False")
    return torch


def run_child(job, job_path, log_path, env, timeout_s=None, python=None, popen=subprocess.Popen,
              bind=_bind_child_to_this_process):
    """Start tools/sr_seat_child.py on `job`; returns (exit code, snapshots, meta) -- snapshots {} when none. The
    runner is bound to this process (it cannot outlive it) and registered for the RAM-floor kill."""
    with open(job_path, "w", encoding="utf-8") as f:
        json.dump(job, f, indent=1, sort_keys=True)
    with open(log_path, "ab") as lf:
        p = popen([python or sys.executable, CHILD, "--job", job_path], env=env, stdout=lf, stderr=subprocess.STDOUT,
                  creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        _LIVE_CHILDREN.append(p)
        try:
            bind(p)
            try:
                code = p.wait(timeout=timeout_s)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
                raise
        finally:
            if p in _LIVE_CHILDREN:
                _LIVE_CHILDREN.remove(p)
    if not os.path.exists(job["snaps_out"] + ".json"):
        return code, {}, {}
    snaps, meta = CH.load_snaps(job["snaps_out"])
    return code, snaps, meta


def run(box, bundle_dir, out_dir, *, dry_run=False, environ=None, log=_say):
    env = os.environ if environ is None else environ
    total = card_total_gib(env)
    cfg = seat_config(env, small_card=VP.is_small_card(total))
    b, plan = prepare(box, bundle_dir, out_dir, cfg, env)
    if dry_run:
        log(json.dumps(plan, indent=1, sort_keys=True, default=str))
        return 0
    ram = available_ram_gib()
    if ram < cfg["min_start_ram_gib"]:
        raise SystemExit("REFUSED: available RAM %.2f GiB < start floor %.1f" % (ram, cfg["min_start_ram_gib"]))
    torch = _parent_torch()
    fp_pre = box_fingerprint(plan["runner_sha"], torch, smi_fn=lambda q: smi(q, env))
    ok, why = check_box(b, fp_pre)
    if not ok:
        log("[seat] REFUSED: %s | box %s" % (why, json.dumps(fp_pre, sort_keys=True)))
        return EXIT_REFUSED
    start_npz = os.path.join(out_dir, "seat_start.npz")
    arrays = {"theta_" + n: b.theta[n] for n in b.names}
    if not b.fresh:
        arrays.update({"m_" + n: np.asarray(b.state["m"][n], np.float32) for n in b.names})
        arrays.update({"v_" + n: np.asarray(b.state["v"][n], np.float32) for n in b.names})
    with open(start_npz, "wb") as f:
        np.savez(f, **arrays)
    job = {"mode": "run", "runner": cfg["runner"], "argv": plan["runner_argv"], "names": b.names, "fresh": b.fresh,
           "t": b.t, "h_steps": b.manifest["h_steps"], "rows_per_step": b.manifest["rows_per_step"],
           "expert_targets": b.manifest["recipe"]["expert_targets"], "bundle_id": b.bundle_id,
           "start_npz": start_npz, "resume_header": plan["resume_header"],
           "snaps_out": os.path.join(out_dir, "seat_snaps")}
    rec = dict(plan, fingerprint_pre=fp_pre, started=time.strftime("%Y-%m-%d %H:%M:%S"))
    jpath = os.path.join(out_dir, "SEAT_RUN.json")

    def dump():
        with open(jpath, "w", encoding="utf-8") as f:
            json.dump(rec, f, indent=1, sort_keys=True, default=str)

    dump()
    stop = start_ram_watchdog(cfg["kill_ram_gib"], os.path.join(out_dir, "floors.log"))
    try:
        code, snaps, cmeta = run_child(job, os.path.join(out_dir, "seat_job.json"),
                                       os.path.join(out_dir, "runner.out"),
                                       child_env(cfg, dict(b.manifest["recipe"], vram_cap_gb=plan["vram_cap_gb"],
                                                           pin_layers=plan["pin_layers"]), env))
    finally:
        stop.set()
    rec["runner_exit"], rec["optimizer_calls"] = code, cmeta.get("optimizer_calls")
    name, driver = smi("name,driver_version", env)[:2]
    fp_post = dict(cmeta.get("torch") or {}, gpu_model=name, driver_major=driver, runner_sha=plan["runner_sha"][:64])
    rec["fingerprint_post"] = fp_post
    if "start" not in snaps or "end" not in snaps:
        rec["result"] = "NO_OUTPUT (snapshots %s; see runner.out)" % sorted(snaps)
        dump()
        return EXIT_NO_OUTPUT
    if not check_box(b, fp_post)[0]:
        rec["result"] = "REFUSED_POST: the runner process's fingerprint is not the bundle's class"
        dump()
        return EXIT_REFUSED
    try:
        out = collect(b, snaps["start"], snaps["end"], fingerprint=fp_post,
                      lr_expected=plan["lr_expected_step1"],
                      meta={"box": box, "runner_sha": plan["runner_sha"], "corpus": plan["corpus"],
                            "binding": plan["binding"], "fingerprint_pre": fp_pre})
    except ValueError as e:
        rec["result"] = "START_MISMATCH: %s" % e
        dump()
        return EXIT_START_MISMATCH
    SA.save_seat_output(plan["output"], out)
    rec["result"] = "OK"
    rec["leaf_sha"], rec["state_after_sha"] = out.meta["leaf_sha"], out.meta["state_after_sha"]
    dump()
    log("[seat] wrote %s leaf %s state_after %s" % (plan["output"], rec["leaf_sha"][:16], rec["state_after_sha"][:16]))
    return code


def theta0(out_path, recipe, *, environ=None, log=_say):
    """genesis --theta0: start the runner fresh (no resume) on the recipe's universe in the runner process, capture
    its trainable surface before optimizer call 1 (optimizer order -> p%04d fp32), write the npz and print its
    theta_root. Nothing trains."""
    env = os.environ if environ is None else environ
    SB.check_recipe(recipe)
    total = card_total_gib(env)
    cfg = seat_config(env, small_card=VP.is_small_card(total))
    probs = config_problems(cfg)
    if probs:
        raise SystemExit("REFUSED: seat not configured: %s" % "; ".join(probs))
    why = vram_refusal(total, recipe["vram_cap_gb"])
    if why:
        raise SystemExit("REFUSED: VRAM: %s" % why)
    work = os.path.splitext(os.path.abspath(out_path))[0] + "_work"
    os.makedirs(work, exist_ok=True)
    data = os.path.join(work, "universe.jsonl")
    uni = universe_lines(cfg["base_data"], recipe["n_rows_universe"])
    with io.open(data, "w", encoding="utf-8", newline="\n") as fh:
        for line in uni:
            fh.write(line + "\n")
    fake = SB.Bundle(manifest={"recipe": recipe, "t": 0, "h_steps": 1, "r": 0, "seat": 0, "role": "theta0",
                               "miner": "genesis"}, theta={}, state={})
    argv = runner_argv(cfg, fake, data=data, data_sha=_sha_file(data), n_rows=len(uni),
                       out_dir=os.path.join(work, "runner"), steps_limit=1)
    job = {"mode": "theta0", "runner": cfg["runner"], "argv": argv, "names": [], "fresh": True, "t": 0, "h_steps": 1,
           "rows_per_step": recipe["rows_per_step"], "expert_targets": recipe["expert_targets"],
           "bundle_id": "theta0", "snaps_out": os.path.join(work, "theta0_snaps")}
    _code, snaps, _meta = run_child(job, os.path.join(work, "theta0_job.json"), os.path.join(work, "runner.out"),
                                    child_env(cfg, recipe, env))
    if "start" not in snaps:
        raise SystemExit("theta0: the runner never reached optimizer call 1 (see %s)" % os.path.join(work, "runner.out"))
    theta = {"p%04d" % i: np.ascontiguousarray(p, np.float32) for i, p in enumerate(snaps["start"]["params"])}
    with open(out_path, "wb") as f:
        np.savez(f, **theta)
    log("THETA0 %s params=%d theta_root=%s" % (out_path, len(theta), SR.theta_root(theta)))
    return 0


def merge_setup(path, box, raw_fp):
    """Add {box: {"raw": fp}} under "fingerprints" in a genesis --setup-json file (created if absent)."""
    setup = {}
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            setup = json.load(f)
    setup.setdefault("fingerprints", {})[box] = {"raw": raw_fp}
    with open(path, "w", encoding="utf-8") as f:
        json.dump(setup, f, indent=1, sort_keys=True)
    return setup


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("fingerprint", "setup"):
        p = sub.add_parser(name)
        p.add_argument("--box", required=True, choices=("5090", "4060"))
        if name == "setup":
            p.add_argument("--out", required=True)
    rp = sub.add_parser("recipe")
    rp.add_argument("--out", default="")
    tp = sub.add_parser("theta0")
    tp.add_argument("--out", required=True)
    tp.add_argument("--recipe-json", default="", help="default: the public recipe")
    r = sub.add_parser("run")
    r.add_argument("--box", required=True, choices=("5090", "4060"))
    r.add_argument("--bundle", required=True)
    r.add_argument("--out-dir", required=True)
    r.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if os.environ.get(TEST_SMI_ENV, "").strip():
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"      # a faked nvidia-smi is a test: never let it see a real GPU
    if os.environ.get("NEURAHASH_SHARED_ROUND", "").strip().lower() != "shadow":
        _say("REFUSED: the shared-round seat is test-only and DEFAULT OFF: set NEURAHASH_SHARED_ROUND=shadow")
        return 2
    if a.cmd == "recipe":
        txt = json.dumps(PUBLIC_RECIPE, indent=1, sort_keys=True)
        if a.out:
            with open(a.out, "w", encoding="utf-8") as f:
                f.write(txt + "\n")
        _say(txt)
        return 0
    if a.cmd in ("fingerprint", "setup"):
        import torch
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
        cfg = seat_config()
        fp = box_fingerprint(_sha_file(cfg["runner"]), torch)
        if a.cmd == "setup":
            merge_setup(a.out, a.box, fp)
        _say(json.dumps({"raw": fp, "canonical": SR.canonical_fingerprint(fp),
                         "det_class": SR.det_class(SR.canonical_fingerprint(fp)),
                         "cuda_initialized": torch.cuda.is_initialized()}, indent=1, sort_keys=True))
        return 0
    if a.cmd == "theta0":
        recipe = PUBLIC_RECIPE
        if a.recipe_json:
            with open(a.recipe_json, encoding="utf-8") as f:
                recipe = json.load(f)
        return theta0(a.out, recipe)
    return run(a.box, a.bundle, a.out_dir, dry_run=a.dry_run)


if __name__ == "__main__":
    sys.exit(main())
