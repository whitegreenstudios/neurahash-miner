"""Protocol START BUNDLE for one shared-round seat executed by the real GLM runner (step 3, P1).

A bundle is everything the protocol fixes for one (round, seat, role, executing miner):
  theta_r       the start adapter, {p%04d: fp32} in the runner's OPTIMIZER ORDER (the e0_wrap / seat_adapter naming)
  start state   the seat's inner AdamW state {"t", "m", "v"} (the holder's ledger-bound kept state), or the symbolic
                fresh init (SR.init_state_id: t = 0, m = v = 0, never stored)
  rows          the seat's row indices into the row universe (SR.seat_rows), in protocol order
  H, rows/step  the seat's step count and batch
  recipe        the runner recipe flags the seat must use, incl. bf16_reduced_precision_reduction = "0"
  fingerprint   the CANONICAL determinism fingerprint of the class the executing box is registered in

Content addresses are the protocol's (no file hash anywhere; X1: hash tensor bytes, never files):
  theta_root        SR.theta_root(theta)                      (= what the round header binds)
  start_state_sha   SR.state_sha(SR.state_blob(state)), or SR.init_state_id(param_spec) for the fresh init
                    (= SeatJob.start_state_sha, = the commit's start_state_sha)
  rows_sha          sha256(canonical [ROWS_TAG, rows])
  bundle_id         sha256(canonical manifest)
On disk: <dir>/bundle.json (manifest), <dir>/theta.npz (allow_pickle False), <dir>/state.bin (the canonical
SR.state_blob bytes; absent for the fresh init). read_bundle re-derives every address and refuses on any mismatch.
CPU only, numpy only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass

import numpy as np

from neura_l1 import shared_round as SR

BUNDLE_TAG = "nrh-shared-round-start-bundle/1"
ROWS_TAG = "nrh-shared-round-bundle-rows/1"
_PNAME = re.compile(r"p[0-9]{4}")

# The C1-S3 / E0 Part B recipe (RESULTS_E0_CROSS_GPU_RECOMPUTE_BAND_2026-11-29.md; E0_WRAP.json "flags"). The box
# paths (config/pack/data dirs) are profile fields in seat_runner, not recipe: they differ per box, the bytes do not.
E0_RECIPE = {
    "runner_mode": "twin", "expert_targets": "none", "rows_per_step": 18, "seq_len": 1024, "micro_batch": 2,
    "seed": 20260831, "row_order": "file", "lr": 1e-5, "warmup": 20, "lr_schedule": "constant",
    "vram_cap_gb": 6.5, "pin_layers": 0, "g1_max_mean": 170.0, "max_hours": 36.0,
    "base_corpus": "e5_scimc_replay_c1_fwe4_s3_r2x450.jsonl",
    "base_corpus_sha": "6a3c95e6490c2e7b6a2b89c7e7971a9cce7e8d08a17e9232cb7ee6f385217e9c",
    "n_rows_universe": 8100,
    "bf16_reduced_precision_reduction": "0",
}
RECIPE_KEYS = tuple(sorted(E0_RECIPE))
# 3.11.0: OPTIONAL recipe keys. A recipe either omits one (a campaign made by an older genesis: the behaviour it was
# made with, unchanged) or carries it with a valid value; the bundle copies the campaign's recipe, so every seat of a
# campaign runs the campaign's value, never a local one.
#   max_tokens_per_pass  the runner's --max-tokens-per-pass: rows x longest-row per micro-batch pass; a step over it
#                        is split into the fewest equal consecutive groups (data-only: the same split on every PC).
#                        Absent = no cap (exactly the pre-3.11 runner command).
OPTIONAL_RECIPE_KEYS = ("max_tokens_per_pass",)


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def rows_sha(rows):
    return _sha(SR.canonical([ROWS_TAG, [int(i) for i in rows]]))


def theta_root(theta):
    return SR.theta_root(theta)


def state_address(state, param_spec):
    """The protocol address of a start state: the symbolic init id for the fresh init, else the state blob's sha."""
    if is_fresh(state, param_spec):
        return SR.init_state_id(param_spec)
    return SR.state_sha(SR.state_blob(state))


def is_fresh(state, param_spec):
    if int(state["t"]) != 0:
        return False
    for n, _s in param_spec:
        if np.any(np.asarray(state["m"][n]) != 0) or np.any(np.asarray(state["v"][n]) != 0):
            return False
    return True


def max_tokens_per_pass_of(recipe):
    """The recipe's tokens-per-pass cap, or None when the recipe has no such key (an older campaign: no cap)."""
    v = recipe.get("max_tokens_per_pass")
    return None if v is None else int(v)


def check_recipe(recipe):
    allowed = set(RECIPE_KEYS) | set(OPTIONAL_RECIPE_KEYS)
    if not set(RECIPE_KEYS) <= set(recipe) <= allowed:
        raise ValueError("recipe keys differ from E0_RECIPE: extra %s missing %s"
                         % (sorted(set(recipe) - allowed), sorted(set(RECIPE_KEYS) - set(recipe))))
    for k in ("micro_batch", "rows_per_step"):
        v = recipe[k]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError("recipe %s must be a positive integer (got %r)" % (k, v))
    if "max_tokens_per_pass" in recipe:                 # present = a real cap; an old campaign omits the key
        v = recipe["max_tokens_per_pass"]
        if isinstance(v, bool) or not isinstance(v, int) or v < 1:
            raise ValueError("recipe max_tokens_per_pass must be a positive integer, or the key absent for no cap "
                             "(got %r)" % (v,))
    if str(recipe["bf16_reduced_precision_reduction"]) != "0":
        raise ValueError("recipe must set bf16_reduced_precision_reduction = \"0\" (the E0 band was measured OFF)")
    if recipe["row_order"] != "file":
        raise ValueError("row binding needs --row-order file (the bundle fixes the order, not the runner)")
    if recipe["runner_mode"] != "twin":
        raise ValueError("a seat runs the runner in twin mode (single node, no anchor)")
    if recipe["lr_schedule"] != "constant":
        raise ValueError("only the constant schedule is supported (cosine reads total_steps, which the derived "
                         "corpus may change)")


@dataclass
class Bundle:
    manifest: dict
    theta: dict             # {p%04d: fp32}
    state: dict             # {"t", "m", "v"} (fresh_state for the init)

    @property
    def bundle_id(self):
        return _sha(SR.canonical(self.manifest))

    @property
    def t(self):
        return int(self.manifest["t"])

    @property
    def names(self):
        return [n for n, _s in self.manifest["param_spec"]]

    @property
    def fresh(self):
        return bool(self.manifest["start_state_is_init"])


def make_bundle(*, r, seat, role, miner, holder, theta, state, rows, h_steps, rows_per_step, recipe, det_fingerprint,
                start_state_sha=None):
    """A Bundle from the protocol's seat inputs. `det_fingerprint`: the registered (raw or canonical) fingerprint of
    the executing box's class. `start_state_sha` (optional): the SeatJob's bound address; it must re-derive."""
    check_recipe(recipe)
    names = sorted(theta)
    if names != ["p%04d" % i for i in range(len(names))] or not names:
        raise ValueError("theta names must be p0000..p%04d in optimizer order (the runner maps by position)"
                         % (len(names) - 1))
    th = {n: np.ascontiguousarray(np.asarray(theta[n], np.float32)) for n in names}
    spec = SR.param_spec_of(th)
    if sorted(state["m"]) != names or sorted(state["v"]) != names:
        raise ValueError("start state names differ from theta names")
    st = {"t": int(state["t"]), "m": {n: np.asarray(state["m"][n], np.float32) for n in names},
          "v": {n: np.asarray(state["v"][n], np.float32) for n in names}}
    for n, s in spec:
        if tuple(st["m"][n].shape) != tuple(s) or tuple(st["v"][n].shape) != tuple(s):
            raise ValueError("start state shape differs from theta on %s" % n)
    if st["t"] < 0:
        raise ValueError("negative t")
    rows = [int(i) for i in rows]
    if len(rows) != int(h_steps) * int(rows_per_step):
        raise ValueError("rows: %d, need H x rows_per_step = %d" % (len(rows), int(h_steps) * int(rows_per_step)))
    if int(rows_per_step) != int(recipe["rows_per_step"]):
        raise ValueError("rows_per_step %d != recipe %d" % (rows_per_step, recipe["rows_per_step"]))
    nu = int(recipe["n_rows_universe"])
    if any(i < 0 or i >= nu for i in rows):
        raise ValueError("row index outside the universe [0, %d)" % nu)
    fp = SR.canonical_fingerprint(det_fingerprint)
    if fp["determinism_flags"].get("bf16_reduced_precision_reduction") != "0":
        raise ValueError("the registered fingerprint must carry bf16_reduced_precision_reduction = 0")
    fresh = is_fresh(st, spec)
    addr = state_address(st, spec)
    if start_state_sha is not None and start_state_sha != addr:
        raise ValueError("start_state_sha does not re-derive from the given state")
    man = {"tag": BUNDLE_TAG, "r": int(r), "seat": int(seat), "role": str(role), "miner": str(miner),
           "holder": str(holder), "h_steps": int(h_steps), "rows_per_step": int(rows_per_step), "rows": rows,
           "rows_sha": rows_sha(rows), "t": st["t"], "param_spec": spec, "theta_root": SR.theta_root(th),
           "start_state_sha": addr, "start_state_is_init": bool(fresh), "recipe": dict(recipe),
           "det_fingerprint": fp, "det_class": SR.det_class(fp)}
    return Bundle(manifest=man, theta=th, state=(SR.fresh_state(spec) if fresh else st))


def bundle_from_job(job, *, recipe, det_fingerprint, holder=None):
    """Bundle of a round_driver SeatJob (the harness side)."""
    return make_bundle(r=job.r, seat=job.seat, role=job.role, miner=job.miner,
                       holder=holder if holder is not None else job.holder_device, theta=job.theta,
                       state=job.start_state, rows=job.rows, h_steps=job.h_steps, rows_per_step=job.rows_per_step,
                       recipe=recipe, det_fingerprint=det_fingerprint, start_state_sha=job.start_state_sha)


def bundle_dir_name(man):
    return "bundle_r%04d_s%02d_%s_%s" % (man["r"], man["seat"], man["role"], man["miner"])


def write_bundle(path, b):
    """Write a Bundle to directory `path`. Returns the bundle id."""
    os.makedirs(path, exist_ok=True)
    with open(os.path.join(path, "theta.npz"), "wb") as f:
        np.savez(f, **{n: b.theta[n] for n in b.names})
    sp = os.path.join(path, "state.bin")
    if b.fresh:
        if os.path.exists(sp):
            os.remove(sp)
    else:
        with open(sp, "wb") as f:
            f.write(SR.state_blob(b.state))
    with open(os.path.join(path, "bundle.json"), "wb") as f:
        f.write(SR.canonical(b.manifest))
    return b.bundle_id


def read_bundle(path, expect_id=None):
    """Read and VERIFY a bundle directory: every content address re-derives from the stored bytes."""
    with open(os.path.join(path, "bundle.json"), "rb") as f:
        raw = f.read()
    man = json.loads(raw.decode("ascii"))
    if SR.canonical(man) != raw:
        raise ValueError("bundle.json is not canonical")
    if man.get("tag") != BUNDLE_TAG:
        raise ValueError("not a start bundle (tag %r)" % man.get("tag"))
    check_recipe(man["recipe"])
    spec = [[str(n), [int(x) for x in s]] for n, s in man["param_spec"]]
    names = [n for n, _s in spec]
    with np.load(os.path.join(path, "theta.npz"), allow_pickle=False) as z:
        if sorted(z.files) != names:
            raise ValueError("theta.npz names differ from the manifest param_spec")
        theta = {n: z[n].astype(np.float32) for n in names}
    for n, s in spec:
        if tuple(theta[n].shape) != tuple(s):
            raise ValueError("theta %s shape differs from the manifest" % n)
    if SR.theta_root(theta) != man["theta_root"]:
        raise ValueError("theta bytes do not re-derive theta_root")
    sp = os.path.join(path, "state.bin")
    if man["start_state_is_init"]:
        if os.path.exists(sp):
            raise ValueError("an init-state bundle carries a state.bin")
        if man["start_state_sha"] != SR.init_state_id(spec) or int(man["t"]) != 0:
            raise ValueError("init-state bundle address / t wrong")
        state = SR.fresh_state(spec)
    else:
        with open(sp, "rb") as f:
            blob = f.read()
        if SR.state_sha(blob) != man["start_state_sha"]:
            raise ValueError("state.bin does not re-derive start_state_sha")
        ok, why = SR.check_state_blob(blob, spec, man["t"])
        if not ok:
            raise ValueError("state.bin invalid: %s" % why)
        state, _ = SR.parse_state_blob(blob, spec)
    if rows_sha(man["rows"]) != man["rows_sha"] or len(man["rows"]) != man["h_steps"] * man["rows_per_step"]:
        raise ValueError("rows do not re-derive rows_sha / count")
    fp = SR.canonical_fingerprint(man["det_fingerprint"])
    if fp != man["det_fingerprint"] or SR.det_class(fp) != man["det_class"]:
        raise ValueError("det_fingerprint not canonical or det_class does not re-derive")
    b = Bundle(manifest=man, theta=theta, state=state)
    if expect_id is not None and b.bundle_id != expect_id:
        raise ValueError("bundle id %s != expected %s" % (b.bundle_id[:16], expect_id[:16]))
    return b
