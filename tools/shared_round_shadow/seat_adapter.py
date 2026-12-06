"""Seat adapter: one runner seat's outputs -> step-1 protocol objects (public SR API only).

A seat output (SeatOutput) is what one box produced for one (round, seat, role):
  leaf           {name: bf16 uint16} pseudo-gradient theta_r - theta_H (or derive it from start/end fp32 params)
  state_after    the inner AdamW state after the H steps {"t": int, "m": {name: fp32}, "v": {name: fp32}}
  n_rows         rows consumed (H x rows_per_step)
  fingerprint    the box's RAW determinism fingerprint (SR.DET_FINGERPRINT_KEYS) or None (undeclared)
The start state is the protocol's (the ledger-bound state the harness handed the seat), so it is not part of the output.

The real runner snapshots parameters in OPTIMIZER ORDER (tools/e0/e0_wrap.py: {"params": [...], "m": [...], "v":
[...], "step": [...]}); names are "p%04d" by position, the same naming as tools/e0/e0_partB_band.py. Leaf = bf16(start
- end), round-to-nearest-even (SR.fp32_to_bf16; equals e0's bf16u16 for finite values).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

import numpy as np

from neura_l1 import shared_round as SR


@dataclass
class SeatJob:
    """What the harness asks a seat to compute (everything the protocol fixes for that seat)."""
    r: int
    miner: str
    role: str
    seat: int
    device: str                 # the executing box's TRUE device id (shadow bookkeeping only)
    holder_device: str          # the seat holder's true device (a replica recomputes for it)
    theta: dict                 # theta_r, {name: fp32}
    start_state: dict           # the bound start state {"t", "m", "v"}
    start_state_sha: str
    rows: list                  # row indices (SR.seat_rows)
    h_steps: int
    rows_per_step: int


@dataclass
class SeatOutput:
    leaf: dict
    state_after: dict
    n_rows: int
    fingerprint: dict = None
    meta: dict = field(default_factory=dict)


def _np(x):
    if hasattr(x, "detach"):            # a torch tensor (only if a caller passes one; this module never imports torch)
        x = x.detach().cpu().float().numpy()
    elif hasattr(x, "numpy") and not isinstance(x, np.ndarray):
        x = x.numpy()
    return np.asarray(x)


def snapshot_names(n):
    return ["p%04d" % i for i in range(int(n))]


def leaf_from_params(start, end):
    """{name: bf16 uint16} = bf16(start - end) per tensor, names sorted. start/end: {name: fp32-like}."""
    if sorted(start) != sorted(end):
        raise ValueError("start and end carry different names")
    out = {}
    for k in sorted(start):
        a, b = _np(start[k]).astype(np.float32), _np(end[k]).astype(np.float32)
        if a.shape != b.shape:
            raise ValueError("shape mismatch on %r" % k)
        out[k] = SR.fp32_to_bf16(a - b)
    return out


def params_from_snapshot(snap):
    """{p%04d: fp32} from an e0_wrap snapshot dict (optimizer parameter order)."""
    ps = snap["params"]
    return {n: _np(p).astype(np.float32) for n, p in zip(snapshot_names(len(ps)), ps)}


def state_from_snapshot(snap):
    """The inner AdamW state of an e0_wrap snapshot: m / v per param (None -> zeros: no step yet) and t = the common
    step count. Raises if parameters disagree on t (the protocol keeps ONE t per miner)."""
    ps = snap["params"]
    names = snapshot_names(len(ps))
    steps = sorted(set(int(round(float(s))) for s in snap["step"]))
    if len(steps) != 1:
        raise ValueError("snapshot parameters disagree on the optimizer step: %s" % steps)
    m, v = {}, {}
    for n, p, mi, vi in zip(names, ps, snap["m"], snap["v"]):
        shp = _np(p).shape
        m[n] = np.zeros(shp, np.float32) if mi is None else _np(mi).astype(np.float32)
        v[n] = np.zeros(shp, np.float32) if vi is None else _np(vi).astype(np.float32)
    return {"t": steps[0], "m": m, "v": v}


def seat_output_from_snapshots(snap_start, snap_end, n_rows, fingerprint=None, meta=None):
    """SeatOutput of one runner seat from its start / end snapshots (e0_wrap format)."""
    leaf = leaf_from_params(params_from_snapshot(snap_start), params_from_snapshot(snap_end))
    return SeatOutput(leaf=leaf, state_after=state_from_snapshot(snap_end), n_rows=int(n_rows),
                      fingerprint=fingerprint, meta=dict(meta or {}))


# ------------------------------------------------------------------------------------------------ fixed point
def fixed_sha(fx):
    h = hashlib.sha256()
    for k in sorted(fx):
        v = np.ascontiguousarray(np.asarray(fx[k], np.int64)).astype("<i8", copy=False)
        h.update(("%s:%s:" % (k, tuple(v.shape))).encode())
        h.update(v.tobytes())
    return h.hexdigest()


def fixed_to_bf16(fx, scale_exp=SR.DEFAULT_SCALE_EXP):
    """Re-encode fixed-point integers to bf16 bits (exact division by 2^scale_exp, then fp32 -> bf16 RNE)."""
    return {k: SR.fp32_to_bf16((np.asarray(v, np.float64) / float(1 << scale_exp)).astype(np.float32))
            for k, v in sorted(fx.items())}


def fixed_roundtrip(leaf, scale_exp=SR.DEFAULT_SCALE_EXP, elem_clip_exp=SR.DEFAULT_ELEM_CLIP_EXP):
    """leaf bytes -> fixed point -> bf16 -> fixed point. Returns {leaf_sha, reencoded_sha, fixed_sha, refixed_sha,
    n_inexact, lossless}. refixed_sha == fixed_sha always (fixed point is idempotent through bf16 for values the
    protocol keeps); leaf_sha == reencoded_sha iff no element was clamped (|x| > 2^-elem_clip_exp) or rounded below
    2^-scale_exp (n_inexact == 0)."""
    fx = SR.to_fixed(leaf, scale_exp, elem_clip_exp)
    back = fixed_to_bf16(fx, scale_exp)
    fx2 = SR.to_fixed(back, scale_exp, elem_clip_exp)
    n_inexact = int(sum(np.count_nonzero(np.asarray(leaf[k], np.uint16) != back[k]) for k in leaf))
    out = {"leaf_sha": SR.leaf_sha(leaf), "reencoded_sha": SR.leaf_sha(back), "fixed_sha": fixed_sha(fx),
           "refixed_sha": fixed_sha(fx2), "n_inexact": n_inexact}
    out["lossless"] = out["leaf_sha"] == out["reencoded_sha"]
    return out


# ------------------------------------------------------------------------------------------------ fingerprint
def fingerprint_class(raw):
    """(canonical fingerprint, det_class id) of a box's raw fingerprint; ValueError if it is malformed."""
    fp = SR.canonical_fingerprint(raw)
    return fp, SR.det_class(fp)


def check_environment(hd, miner, raw_fp):
    """(ok, reason): the box that produced a seat is in the class the round header registered for `miner`, and its
    bf16 reduced-precision reduction flag is OFF ("0"). raw_fp None = an undeclared miner (always its own class)."""
    want = hd["det_classes"].get(miner)
    if raw_fp is None:
        return (want == SR.undeclared_class(miner)), ("ok" if want == SR.undeclared_class(miner)
                                                      else "declared_class_but_no_fingerprint")
    try:
        fp, cid = fingerprint_class(raw_fp)
    except ValueError as e:
        return False, "bad_fingerprint: %s" % e
    if fp["determinism_flags"].get("bf16_reduced_precision_reduction") != "0":
        return False, "bf16_reduced_precision_reduction_not_off"
    if cid != want:
        return False, "det_class_mismatch"
    return True, "ok"


# ------------------------------------------------------------------------------------------------ protocol objects
def seat_objects(acct, hd, job, out, salt, for_holder=""):
    """(commit, reveal, leaf, blobs) of one seat via SR.make_commit / SR.make_reveal. blobs = {sha: bytes} of the
    published after-state (and the start state unless it is the symbolic fresh init)."""
    ok, why = SR.spec_ok(hd["param_spec"], out.leaf)
    if not ok:
        raise ValueError("seat leaf does not match the header param_spec: %s" % why)
    blobs = {}
    if job.start_state_sha != hd["init_state_sha"]:
        blobs[job.start_state_sha] = SR.state_blob(job.start_state)
    ab = SR.state_blob(out.state_after)
    after = SR.state_sha(ab)
    blobs[after] = ab
    c = SR.make_commit(acct, hd, job.seat, job.role, out.leaf, out.n_rows, job.start_state_sha, salt, after,
                       for_holder)
    rv = SR.make_reveal(acct, hd, c, out.leaf, salt)
    return c, rv, out.leaf, blobs


# ------------------------------------------------------------------------------------------------ npz I/O
def save_seat_output(path, out):
    """Write a SeatOutput as a plain npz (allow_pickle=False on read): what the GPU-side seat wrapper emits."""
    names = sorted(out.leaf)
    if sorted(out.state_after["m"]) != names:
        raise ValueError("state names differ from leaf names")
    meta = {"names": names, "t": int(out.state_after["t"]), "n_rows": int(out.n_rows),
            "fingerprint": out.fingerprint, "meta": out.meta}
    arrs = {"meta": np.frombuffer(json.dumps(meta, sort_keys=True).encode("ascii"), np.uint8)}
    for i, n in enumerate(names):
        arrs["leaf_%04d" % i] = np.asarray(out.leaf[n], np.uint16)
        arrs["m_%04d" % i] = np.asarray(out.state_after["m"][n], np.float32)
        arrs["v_%04d" % i] = np.asarray(out.state_after["v"][n], np.float32)
    with open(path, "wb") as f:
        np.savez(f, **arrs)


def load_seat_output(path):
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(bytes(z["meta"]).decode("ascii"))
        names = meta["names"]
        leaf = {n: z["leaf_%04d" % i].astype(np.uint16) for i, n in enumerate(names)}
        m = {n: z["m_%04d" % i].astype(np.float32) for i, n in enumerate(names)}
        v = {n: z["v_%04d" % i].astype(np.float32) for i, n in enumerate(names)}
    return SeatOutput(leaf=leaf, state_after={"t": meta["t"], "m": m, "v": v}, n_rows=meta["n_rows"],
                      fingerprint=meta["fingerprint"], meta=meta["meta"])


def seat_file_name(r, seat, role, miner):
    return "r%04d_s%02d_%s_%s.npz" % (int(r), int(seat), role, miner)


class RecordingTrainer:
    """Wraps a trainer and saves every SeatOutput to `out_dir` (seat_file_name)."""

    def __init__(self, inner, out_dir):
        self.inner, self.out_dir = inner, out_dir

    def __call__(self, job):
        import os
        out = self.inner(job)
        save_seat_output(os.path.join(self.out_dir, seat_file_name(job.r, job.seat, job.role, job.miner)), out)
        return out


class ReplayTrainer:
    """Serves SeatOutputs from a directory of npz files (the real shadow run: the GPU boxes wrote them)."""

    def __init__(self, in_dir):
        self.in_dir = in_dir

    def __call__(self, job):
        import os
        p = os.path.join(self.in_dir, seat_file_name(job.r, job.seat, job.role, job.miner))
        if not os.path.exists(p):
            raise FileNotFoundError("no seat output for r=%d seat=%d role=%s miner=%s" % (job.r, job.seat, job.role,
                                                                                        job.miner))
        return load_seat_output(p)


# ------------------------------------------------------------------------------------------------ safetensors
# X1 (2026-11-30, E:/rsft_runs/e0_band_1129/x1/RESULTS_X1.md): a same-box repeat gave byte-identical snapshots, but
# expert_lora.safetensors differed in its JSON HEADER bytes only (same tensor data). So nothing here ever hashes a
# whole file: every sha is over TENSOR BYTES in canonical order (names sorted, fixed dtype + shape encoding), via
# SR.leaf_sha / SR.state_blob / tensors_sha. Pure-python reader (no torch, no safetensors package).
_ST_DTYPES = {"F32": "<f4", "F64": "<f8", "F16": "<f2", "BF16": "<u2", "I64": "<i8", "I32": "<i4", "I16": "<i2",
              "I8": "i1", "U8": "u1", "U16": "<u2", "U32": "<u4", "U64": "<u8", "BOOL": "?"}


def read_safetensors(path):
    """{name: (dtype_tag, np.ndarray)} of a .safetensors file; BF16 is returned as its uint16 bits. The JSON header
    (its key order, whitespace, padding, __metadata__) is parsed and then IGNORED for identity."""
    with open(path, "rb") as f:
        blob = f.read()
    if len(blob) < 8:
        raise ValueError("truncated safetensors file")
    n = int.from_bytes(blob[:8], "little")
    if n > len(blob) - 8:
        raise ValueError("safetensors header overruns the file")
    hdr = json.loads(blob[8:8 + n].decode("utf-8"))
    base = 8 + n
    out = {}
    for name, ent in hdr.items():
        if name == "__metadata__":
            continue
        dt = _ST_DTYPES.get(ent["dtype"])
        if dt is None:
            raise ValueError("unsupported safetensors dtype %r" % ent["dtype"])
        lo, hi = (int(x) for x in ent["data_offsets"])
        shape = tuple(int(x) for x in ent["shape"])
        a = np.frombuffer(blob, dtype=dt, count=(hi - lo) // np.dtype(dt).itemsize, offset=base + lo)
        out[name] = (ent["dtype"], a.reshape(shape).copy())
    return out


def tensors_sha(tensors):
    """sha256 over canonical tensor bytes: for every name (sorted) 'name:dtype:shape:' + little-endian data.
    `tensors` = {name: (dtype_tag, array)} (read_safetensors) or {name: array}."""
    h = hashlib.sha256()
    for k in sorted(tensors):
        v = tensors[k]
        tag, a = v if isinstance(v, tuple) else (np.asarray(v).dtype.str, np.asarray(v))
        a = np.ascontiguousarray(a)
        a = a.astype(a.dtype.newbyteorder("<"), copy=False) if a.dtype.byteorder == ">" else a
        h.update(("%s:%s:%s:" % (k, tag, tuple(a.shape))).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def leaf_from_safetensors(start_path, end_path):
    """bf16 leaf of start - end from two adapter files (F32 or BF16 tensors); identity is tensor bytes only."""
    def fp32(t):
        tag, a = t
        return SR.bf16_to_fp32(a) if tag == "BF16" else a.astype(np.float32)
    s, e = read_safetensors(start_path), read_safetensors(end_path)
    return leaf_from_params({k: fp32(v) for k, v in s.items()}, {k: fp32(v) for k, v in e.items()})
