"""Spec-only reference for the shared round's integer path.

Written from docs/research/SHARED_ROUND_INTEGER_PATH_SPEC_2026-12-02.md ALONE, without
reading neura_l1/shared_round.py (or any other implementation of this path). Python
standard library only; exact integer / fractions.Fraction arithmetic; RN64 and RN32
(round to nearest, ties to even) are implemented here in exact arithmetic and do not
use the platform's float operations. Not used by any production path: its only job is
to reproduce the frozen known-answer vectors (shared_round_kat.json) independently.

Shapes: a tensor is {"shape": [ints], "data": [flat list]}; a leaf is {name: tensor}.
Every function returns NEW objects and never mutates its inputs.

Run as a script: loads shared_round_kat.json next to this file and prints
REF_VECTORS reproduced=<n_ok>/<n_total> failures=<n_fail>.
"""

import hashlib
import json
import math
import os
import struct
import sys
from fractions import Fraction

__all__ = [
    "Rules", "DEFAULT_RULES", "bf16_value", "rn64", "rn32_bits", "f32_value",
    "to_fixed", "norm2", "clip_fixed", "round_tau", "partial_hash",
    "aggregate_tree", "apply_aggregate", "theta_root", "miner_set_sha",
    "assign_roles", "close_integer_path", "run_vectors", "count_cases",
]

NORM_ELEM_BOUND = 1 << 37      # spec sec. 3
INT64_BOUND = 1 << 63          # spec sec. 6 step 2
APPLY_LR_BOUND = 1 << 53       # spec sec. 7


# ---------------------------------------------------------------------------
# Primitive rounding choices (overridable by a test harness)
# ---------------------------------------------------------------------------

def _floor_frac(q):
    q = Fraction(q)
    return q.numerator // q.denominator


def _rne_int(q):
    """Nearest integer to the rational q, ties to even."""
    q = Fraction(q)
    fl = _floor_frac(q)
    rem = q - fl
    half = Fraction(1, 2)
    if rem > half:
        return fl + 1
    if rem < half:
        return fl
    return fl if fl % 2 == 0 else fl + 1


class Rules(object):
    """The primitive rounding choices of the integer path. Subclass to build a
    deliberately wrong engine; every function below calls them only through a
    Rules instance."""

    def round_to_int(self, q):
        """Nearest integer, ties to even (spec sec. 2 step 3)."""
        return _rne_int(q)

    def elem_clamp(self, q, lim):
        """Clamp q to [-lim, lim] (spec sec. 2 step 2)."""
        q = Fraction(q)
        if q > lim:
            return Fraction(lim)
        if q < -lim:
            return Fraction(-lim)
        return q

    def clip_sqrt(self, n2):
        """Integer square root rounded UP (spec sec. 4 step 3)."""
        if n2 < 0:
            raise ValueError("negative square")
        r = math.isqrt(n2)
        return r if r * r == n2 else r + 1

    def clip_to_int(self, y):
        """Truncate toward zero (spec sec. 4 step 3)."""
        y = Fraction(y)
        n, d = y.numerator, y.denominator
        if n >= 0:
            return n // d
        return -((-n) // d)

    def median_index(self, n):
        """Lower median index floor((n - 1) / 2) (spec sec. 5)."""
        return (n - 1) // 2

    def apply_clip(self):
        """True: clip_fixed is applied in the close path (spec sec. 9 step 3)."""
        return True


DEFAULT_RULES = Rules()


def _r(rules):
    return DEFAULT_RULES if rules is None else rules


# ---------------------------------------------------------------------------
# Exact binary floating-point rounding
# ---------------------------------------------------------------------------

def _floor_log2(x):
    """floor(log2(x)) for a positive Fraction x."""
    n, d = x.numerator, x.denominator
    e = n.bit_length() - d.bit_length()
    # now 2^(e-1) < n/d < 2^(e+1)
    if e >= 0:
        if n < (d << e):
            e -= 1
    else:
        if (n << (-e)) < d:
            e -= 1
    return e


def _round_binary(y, prec, emin):
    """Round Fraction y to the nearest number with `prec` significand bits and
    minimum normal exponent `emin` (subnormals included), ties to even.
    Returns (sign, N, k) with |result| = N * 2^k, sign in {0, 1}; N == 0 for zero."""
    y = Fraction(y)
    if y == 0:
        return 0, 0, 0
    sign = 1 if y < 0 else 0
    a = -y if sign else y
    e = _floor_log2(a)
    k = max(e, emin) - (prec - 1)
    scaled = a / (Fraction(2) ** k)
    N = _rne_int(scaled)
    return sign, N, k


def rn64(y):
    """RN64(y): nearest binary64 value to the rational y, ties to even."""
    sign, N, k = _round_binary(y, 53, -1022)
    if N == 0:
        return Fraction(0)
    v = Fraction(N) * (Fraction(2) ** k)
    if v >= Fraction(2) ** 1024:
        raise OverflowError("RN64 overflow")
    return -v if sign else v


def _rn32_parts(y):
    sign, N, k = _round_binary(y, 24, -126)
    return sign, N, k


def rn32_bits(y, zero_sign=0):
    """u32 bit pattern of RN32(y); zero_sign is the sign bit used if y == 0.
    A non-zero y that rounds to zero keeps the sign of y."""
    y = Fraction(y)
    if y == 0:
        return (zero_sign & 1) << 31
    sign, N, k = _rn32_parts(y)
    if N == 0:
        return sign << 31
    v = Fraction(N) * (Fraction(2) ** k)
    if v >= Fraction(2) ** 128:
        raise OverflowError("RN32 overflow")
    if v < Fraction(2) ** -126:
        mant = v / (Fraction(2) ** -149)
        assert mant.denominator == 1
        return (sign << 31) | int(mant)
    E = _floor_log2(v)
    mant = v / (Fraction(2) ** (E - 23)) - (1 << 23)
    assert mant.denominator == 1 and 0 <= mant < (1 << 23)
    return (sign << 31) | ((E + 127) << 23) | int(mant)


def f32_value(bits):
    """Value of a finite binary32 bit pattern (-0 gives 0)."""
    bits = int(bits)
    if not 0 <= bits < (1 << 32):
        raise ValueError("not a u32")
    s = bits >> 31
    e = (bits >> 23) & 255
    m = bits & ((1 << 23) - 1)
    if e == 255:
        raise ValueError("binary32 infinity or NaN")
    if e == 0:
        v = Fraction(m) * (Fraction(2) ** -149)
    else:
        v = Fraction((1 << 23) + m) * (Fraction(2) ** (e - 150))
    return -v if s else v


def bf16_value(u):
    """Value of a u16 bf16 pattern (spec sec. 1); ValueError if invalid."""
    u = int(u)
    if not 0 <= u <= 0xFFFF:
        raise ValueError("not a u16")
    s = u >> 15
    e = (u >> 7) & 255
    m = u & 127
    if e == 255:
        raise ValueError("bf16 infinity or NaN")
    if e == 0:
        v = Fraction(m) * (Fraction(2) ** -133)
    else:
        v = Fraction(128 + m) * (Fraction(2) ** (e - 134))
    return -v if s else v


# ---------------------------------------------------------------------------
# Leaves
# ---------------------------------------------------------------------------

def _names(leaf):
    return sorted(leaf.keys())


def _shape_text(shape):
    shape = list(shape)
    if len(shape) == 0:
        return "()"
    if len(shape) == 1:
        return "(%d,)" % shape[0]
    return "(" + ", ".join(str(int(x)) for x in shape) + ")"


def _tensor(shape, data):
    return {"shape": [int(x) for x in shape], "data": list(data)}


def to_fixed(leaf_u16, scale_exp=40, elem_clip_exp=3, rules=None):
    """bf16 leaf -> fixed-point leaf of integers (spec sec. 2)."""
    rules = _r(rules)
    # whole leaf refused if any element is invalid
    values = {}
    for name in _names(leaf_u16):
        t = leaf_u16[name]
        values[name] = [bf16_value(u) for u in t["data"]]
    for name in _names(leaf_u16):
        if len(leaf_u16[name]["shape"]) == 0:
            raise TypeError("tensor without dimensions is not supported")
    scale = Fraction(2) ** scale_exp
    lim = Fraction(2) ** (scale_exp - elem_clip_exp)
    out = {}
    for name in _names(leaf_u16):
        t = leaf_u16[name]
        res = []
        for v in values[name]:
            q = v * scale
            q = rules.elem_clamp(q, lim)
            res.append(int(rules.round_to_int(q)))
        out[name] = _tensor(t["shape"], res)
    return out


def norm2(fx):
    """Exact sum of squares (spec sec. 3)."""
    total = 0
    for name in _names(fx):
        for x in fx[name]["data"]:
            x = int(x)
            if abs(x) > NORM_ELEM_BOUND:
                raise ValueError("element above 2^37")
            total += x * x
    return total


def clip_fixed(fx, tau, rules=None):
    """Clip a fixed-point leaf to norm tau (spec sec. 4). Returns (leaf, clipped)."""
    rules = _r(rules)
    tau = int(tau)
    n2 = norm2(fx)
    if tau < 0:
        raise ValueError("tau < 0")
    if n2 <= tau * tau:
        return ({n: _tensor(fx[n]["shape"], [int(x) for x in fx[n]["data"]])
                 for n in _names(fx)}, False)
    nrm = int(rules.clip_sqrt(n2))
    f = rn64(Fraction(tau, nrm))
    out = {}
    for name in _names(fx):
        t = fx[name]
        out[name] = _tensor(t["shape"],
                            [int(rules.clip_to_int(rn64(int(x) * f))) for x in t["data"]])
    return out, True


def round_tau(norm2s, clip_beta=(2, 1), rules=None):
    """Clip threshold from the lower median of the squared norms (spec sec. 5)."""
    rules = _r(rules)
    vals = sorted(int(x) for x in norm2s)
    if not vals:
        return 0
    bn, bd = int(clip_beta[0]), int(clip_beta[1])
    med = vals[rules.median_index(len(vals))]
    return (math.isqrt(med) * bn) // bd


def partial_hash(fx):
    """PH(leaf) (spec sec. 6): names in order, header text, int64 LE elements."""
    h = hashlib.sha256()
    for name in _names(fx):
        t = fx[name]
        h.update((name + ":" + _shape_text(t["shape"]) + ":").encode("ascii"))
        for x in t["data"]:
            x = int(x)
            if not -INT64_BOUND <= x < INT64_BOUND:
                raise OverflowError("element does not fit int64")
            h.update(struct.pack("<q", x))
    return h.hexdigest()


def _sum_leaves(leaves):
    out = {}
    for lf in leaves:
        for name in _names(lf):
            t = lf[name]
            if name not in out:
                out[name] = _tensor(t["shape"], [0] * len(t["data"]))
            acc = out[name]["data"]
            if len(acc) != len(t["data"]):
                raise ValueError("leaves differ in shape for %r" % name)
            for i, x in enumerate(t["data"]):
                acc[i] += int(x)
    return out


def aggregate_tree(leaves, fanin):
    """Integer aggregate with a fanin-ary tree of partial hashes (spec sec. 6)."""
    leaves = list(leaves)
    fanin = int(fanin)
    if fanin < 2:
        raise ValueError("fanin < 2")
    m = 0
    for lf in leaves:
        for name in lf:
            for x in lf[name]["data"]:
                ax = abs(int(x))
                if ax > m:
                    m = ax
    if m * max(1, len(leaves)) >= INT64_BOUND:
        raise OverflowError("aggregate may overflow int64")
    count = len(leaves)
    if count == 0:
        return {"root_sum": {}, "count": 0,
                "root_sha": hashlib.sha256(b"").hexdigest(), "levels": [[]]}
    root_sum = _sum_leaves(leaves)
    root_sha = partial_hash(root_sum)
    level = []
    sums = []
    for i, lf in enumerate(leaves):
        s = _sum_leaves([lf])
        sums.append(s)
        level.append({"level": 0, "index": i, "child_shas": [], "count": 1,
                      "sum_sha": partial_hash(s)})
    levels = [level]
    lvl = 0
    while len(level) > 1:
        lvl += 1
        new_level, new_sums = [], []
        for g, start in enumerate(range(0, len(level), fanin)):
            kids = level[start:start + fanin]
            ksums = sums[start:start + fanin]
            s = _sum_leaves(ksums)
            new_sums.append(s)
            new_level.append({"level": lvl, "index": g,
                              "child_shas": [k["sum_sha"] for k in kids],
                              "count": sum(k["count"] for k in kids),
                              "sum_sha": partial_hash(s)})
        level, sums = new_level, new_sums
        levels.append(level)
    return {"root_sum": root_sum, "count": count, "root_sha": root_sha, "levels": levels}


def apply_aggregate(theta_bits, root_sum, count, scale_exp=40, outer_lr=(1, 1)):
    """New binary32 parameters from the aggregate (spec sec. 7). Bits in, bits out."""
    count = int(count)
    if count <= 0:
        return {n: _tensor(theta_bits[n]["shape"], [int(b) for b in theta_bits[n]["data"]])
                for n in _names(theta_bits)}
    ln, ld = int(outer_lr[0]), int(outer_lr[1])
    if ln != 1:
        for name in root_sum:
            for a in root_sum[name]["data"]:
                if abs(int(a) * ln) >= APPLY_LR_BOUND:
                    raise OverflowError("|a * ln| >= 2^53")
    d = count * (1 << scale_exp) * ld
    out = {}
    for name in _names(theta_bits):
        t = theta_bits[name]
        if name in root_sum:
            avals = [int(a) for a in root_sum[name]["data"]]
        else:
            avals = [0] * len(t["data"])
        if len(avals) != len(t["data"]):
            raise ValueError("root_sum shape differs for %r" % name)
        res = []
        for bits, a in zip(t["data"], avals):
            bits = int(bits)
            tval = f32_value(bits)
            t_negzero = (bits == (1 << 31))
            q = rn64(Fraction(a * ln, d))
            diff = tval - q
            if diff == 0:
                res.append((1 << 31) if (t_negzero and a == 0) else 0)
                continue
            y = rn64(diff)
            res.append(rn32_bits(y))
        out[name] = _tensor(t["shape"], res)
    return out


def theta_root(theta_bits):
    """sha256 over names in order: header text, then 4 LE bytes per binary32 (spec sec. 7)."""
    h = hashlib.sha256()
    for name in _names(theta_bits):
        t = theta_bits[name]
        h.update((name + ":" + _shape_text(t["shape"]) + ":").encode("ascii"))
        for b in t["data"]:
            h.update(struct.pack("<I", int(b)))
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Roles
# ---------------------------------------------------------------------------

_HEX = set("0123456789abcdefABCDEF")


def _J(x):
    return json.dumps(x, sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def _sha_text(s):
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _norm_addr(a):
    if not isinstance(a, str) or len(a) != 42 or a[:2] != "0x" or any(c not in _HEX for c in a[2:]):
        raise ValueError("bad address: %r" % (a,))
    return "0x" + a[2:].lower()


def _norm_miners(miners):
    out = []
    seen = set()
    for a in miners:
        n = _norm_addr(a)
        if n in seen:
            raise ValueError("duplicate address after normalisation")
        seen.add(n)
        out.append(n)
    return out


def miner_set_sha(miners):
    """sha256(J(sorted normalised addresses)) (spec sec. 8)."""
    return _sha_text(_J(sorted(_norm_miners(miners))))


def _norm_map(mp):
    out = {}
    for k, v in (mp or {}).items():
        try:
            out[_norm_addr(k)] = v
        except ValueError:
            out[k] = v
    return out


def _pass(cap, ms, campaign, r, beacon, k, n_agg, max_per_class, cls, op, eligible):
    def draw(tag, key, cands):
        best, best_h = None, None
        for m in cands:
            h = _sha_text(_J(["nrh-shared-round-draw/1", campaign, r, beacon, tag, key, m]))
            if best_h is None or h < best_h:
                best, best_h = m, h
        return best

    rank_pos = {m: i for i, m in enumerate(ms)}
    free = list(ms)
    seats = []          # dicts: contributor, replica, exact
    op_held = set()
    class_count = {}
    n_screen = 0
    for m in ms:
        if len(seats) >= k:
            break
        if m not in free:
            continue
        if op.get(m) in op_held:
            continue
        if class_count.get(cls.get(m), 0) >= max_per_class:
            continue
        c_m, o_m = cls.get(m), op.get(m)
        same = [x for x in free if x != m and cls.get(x) == c_m and op.get(x) != o_m]
        if c_m in eligible and same:
            rep = draw("replica", m, same)
            free.remove(rep)
            seats.append({"contributor": m, "replica": rep, "exact": True})
        elif n_screen < cap and any(x != m and cls.get(x) != c_m and op.get(x) != o_m
                                    for x in free):
            seats.append({"contributor": m, "replica": None, "exact": False})
            n_screen += 1
        else:
            continue
        free.remove(m)
        op_held.add(o_m)
        class_count[c_m] = class_count.get(c_m, 0) + 1
    # step 2
    for s in seats:
        if s["exact"]:
            continue
        c = s["contributor"]
        cands = [x for x in free if cls.get(x) != cls.get(c) and op.get(x) != op.get(c)]
        if cands:
            rep = draw("screen-replica", c, cands)
            free.remove(rep)
            s["replica"] = rep
    # step 3
    kept = []
    for s in seats:
        if s["replica"] is None:
            free.append(s["contributor"])
        else:
            kept.append(s)
    free.sort(key=lambda x: rank_pos[x])
    roles = {}
    for i, s in enumerate(kept, 1):
        roles[s["contributor"]] = ("contributor", i)
        roles[s["replica"]] = ("replica", i)
    # step 4
    for _ in range(n_agg):
        if not free:
            break
        roles[free.pop(0)] = ("aggregator", 0)
    # step 5
    screener = {}
    for i, s in enumerate(kept, 1):
        if not s["exact"]:
            continue
        c, rp = s["contributor"], s["replica"]
        cands = [x for x in free if cls.get(x) != cls.get(c)
                 and op.get(x) != op.get(c) and op.get(x) != op.get(rp)]
        if cands:
            sc = draw("screener", c, cands)
            free.remove(sc)
            screener[i] = sc
            roles[sc] = ("replica", i)
    # step 6
    for i, s in enumerate(kept, 1):
        if not s["exact"]:
            continue
        c, rp = s["contributor"], s["replica"]
        bad_ops = [op.get(c), op.get(rp)]
        if i in screener:
            bad_ops.append(op.get(screener[i]))
        cands = [x for x in free if cls.get(x) == cls.get(c) and op.get(x) not in bad_ops]
        if cands:
            au = draw("auditor", c, cands)
            free.remove(au)
            roles[au] = ("auditor", i)
    # step 7
    backed = list(range(1, len(kept) + 1)) if kept else list(range(1, k + 1))
    for j, m in enumerate(free):
        roles[m] = ("spare", backed[j % len(backed)])
    n_exact = sum(1 for s in kept if s["exact"])
    return roles, n_exact


def assign_roles(beacon, header, miners):
    """Role assignment (spec sec. 8). Returns {address: (role, seat)}."""
    addrs = _norm_miners(miners)
    if beacon != header["beacon"]:
        raise ValueError("beacon mismatch")
    if _sha_text(_J(sorted(addrs))) != header["miner_set_sha"]:
        raise ValueError("miner set changed")
    k = int(header["k"])
    n_agg = int(header["n_agg"])
    if len(addrs) < 2 * k + n_agg:
        raise ValueError("too few miners")
    campaign = header["campaign"]
    r = int(header["r"])
    cls = _norm_map(header.get("det_classes"))
    op = _norm_map(header.get("operators"))
    stakes = _norm_map(header.get("stakes"))

    def rank(m):
        return _sha_text("nrh-shared-round-roles/1|%s|%d|%s|%s" % (campaign, r, beacon, m))

    ms = sorted(addrs, key=rank)
    min_ops = int(header["min_class_operators"])
    ops_by_class = {}
    for m in ms:
        if int(stakes.get(m, 0)) > 0:
            ops_by_class.setdefault(cls.get(m), set()).add(op.get(m))
    eligible = set(c for c, s in ops_by_class.items() if len(s) >= min_ops)
    args = (ms, campaign, r, beacon, k, n_agg, int(header["max_seats_per_class"]),
            cls, op, eligible)
    roles, n_exact = _pass(min(int(header["max_screen_seats"]), k), *args)
    if n_exact == 0:
        roles, n_exact = _pass(k, *args)
    return roles


# ---------------------------------------------------------------------------
# One close
# ---------------------------------------------------------------------------

def close_integer_path(leaves_u16_by_seat, theta_bits, *, scale_exp=40, elem_clip_exp=3,
                       clip_beta=(2, 1), fanin=32, outer_lr=(1, 1), rules=None):
    """The integer path of one close (spec sec. 9)."""
    rules = _r(rules)
    seats = sorted(int(s) for s in leaves_u16_by_seat)
    by_seat = {int(s): v for s, v in leaves_u16_by_seat.items()}
    fx = {s: to_fixed(by_seat[s], scale_exp, elem_clip_exp, rules=rules) for s in seats}
    n2 = {s: norm2(fx[s]) for s in seats}
    tau = round_tau([n2[s] for s in seats], clip_beta, rules=rules)
    clipped = []
    c = {}
    for s in seats:
        if rules.apply_clip():
            c[s], was = clip_fixed(fx[s], tau, rules=rules)
            if was:
                clipped.append(s)
        else:
            c[s] = fx[s]
    tree = aggregate_tree([c[s] for s in seats], fanin)
    theta_next = apply_aggregate(theta_bits, tree["root_sum"], tree["count"],
                                 scale_exp, outer_lr)
    return {"norm2": n2, "tau": tau, "clipped": clipped,
            "clipped_norm2": {s: norm2(c[s]) for s in seats},
            "count": tree["count"], "aggregate_sha": tree["root_sha"],
            "theta_next_root": theta_root(theta_next)}


# ---------------------------------------------------------------------------
# Vector runner
# ---------------------------------------------------------------------------

_SECTIONS = ["to_fixed", "norm2", "clip_fixed", "round_tau", "aggregate_tree",
             "apply", "assign_roles", "close"]


def count_cases(kat):
    return sum(len(kat.get(s, [])) for s in _SECTIONS)


def _run_case(sec, c, rules):
    """Returns a list of mismatch descriptions (empty = reproduced)."""
    bad = []
    if sec == "to_fixed":
        got = to_fixed(c["leaf"], c["scale_exp"], c["elem_clip_exp"], rules=rules)
        if got != c["expect"]:
            bad.append("leaf differs")
    elif sec == "norm2":
        got = norm2(c["fx"])
        if str(got) != c["expect"]:
            bad.append("norm2 %s != %s" % (got, c["expect"]))
    elif sec == "clip_fixed":
        got, was = clip_fixed(c["fx"], int(c["tau"]), rules=rules)
        if got != c["expect"]:
            bad.append("leaf differs")
        if bool(was) != bool(c["clipped"]):
            bad.append("clipped %s != %s" % (was, c["clipped"]))
        if str(norm2(got)) != c["norm2_after"]:
            bad.append("norm2_after %s != %s" % (norm2(got), c["norm2_after"]))
    elif sec == "round_tau":
        got = round_tau([int(x) for x in c["norm2s"]], tuple(c["clip_beta"]), rules=rules)
        if str(got) != c["expect"]:
            bad.append("tau %s != %s" % (got, c["expect"]))
    elif sec == "aggregate_tree":
        got = aggregate_tree(c["leaves"], c["fanin"])
        e = c["expect"]
        for f in ("root_sum", "count", "root_sha", "levels"):
            if got[f] != e[f]:
                bad.append("%s differs" % f)
    elif sec == "apply":
        if theta_root(c["theta"]) != c["theta_root_before"]:
            bad.append("theta_root_before differs")
        got = apply_aggregate(c["theta"], c["root_sum"], c["count"], c["scale_exp"],
                              tuple(c["outer_lr"]))
        if got != c["expect_theta"]:
            nd = 0
            for n in got:
                for x, y in zip(got[n]["data"], c["expect_theta"].get(n, {}).get("data", [])):
                    nd += (x != y)
            bad.append("theta differs (%d elements)" % nd)
        if theta_root(got) != c["expect_root"]:
            bad.append("expect_root differs")
    elif sec == "assign_roles":
        got = assign_roles(c["beacon"], c["header"], c["miners"])
        gotj = {a: [rv[0], rv[1]] for a, rv in got.items()}
        if gotj != c["expect"]:
            diff = sorted(set(gotj) ^ set(c["expect"])) + sorted(
                a for a in set(gotj) & set(c["expect"]) if gotj[a] != c["expect"][a])
            bad.append("roles differ at %d addresses" % len(diff))
    elif sec == "close":
        got = close_integer_path(c["leaves"], c["theta"], scale_exp=c["scale_exp"],
                                 elem_clip_exp=c["elem_clip_exp"],
                                 clip_beta=tuple(c["clip_beta"]), fanin=c["fanin"],
                                 outer_lr=tuple(c["outer_lr"]), rules=rules)
        e = c["expect"]
        if {str(s): str(v) for s, v in got["norm2"].items()} != e["norm2"]:
            bad.append("norm2 differs")
        if str(got["tau"]) != str(e["tau"]):
            bad.append("tau %s != %s" % (got["tau"], e["tau"]))
        if [int(x) for x in got["clipped"]] != [int(x) for x in e["clipped"]]:
            bad.append("clipped %s != %s" % (got["clipped"], e["clipped"]))
        if {str(s): str(v) for s, v in got["clipped_norm2"].items()} != e["clipped_norm2"]:
            bad.append("clipped_norm2 differs")
        if got["count"] != e["count"]:
            bad.append("count differs")
        if got["aggregate_sha"] != e["aggregate_sha"]:
            bad.append("aggregate_sha differs")
        if got["theta_next_root"] != e["theta_next_root"]:
            bad.append("theta_next_root differs")
    else:
        bad.append("unknown section")
    return bad


def run_vectors(kat, rules=None):
    """Run every case of every section; return one string per mismatch."""
    fails = []
    for sec in _SECTIONS:
        for c in kat.get(sec, []):
            cid = c.get("id", "?")
            if "error" in c:
                try:
                    _run_case(sec, c, rules)
                except Exception as ex:   # noqa: BLE001 -- class name is the check
                    if type(ex).__name__ != c["error"]:
                        fails.append("%s/%s: raised %s, expected %s"
                                     % (sec, cid, type(ex).__name__, c["error"]))
                else:
                    fails.append("%s/%s: no error, expected %s" % (sec, cid, c["error"]))
                continue
            try:
                bad = _run_case(sec, c, rules)
            except Exception as ex:   # noqa: BLE001
                bad = ["raised %s: %s" % (type(ex).__name__, ex)]
            for b in bad:
                fails.append("%s/%s: %s" % (sec, cid, b))
    return fails


def _main():
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shared_round_kat.json")
    with open(path, "r", encoding="utf-8") as fh:
        kat = json.load(fh)
    fails = run_vectors(kat)
    total = count_cases(kat)
    failed_ids = set(f.split(":", 1)[0] for f in fails)
    print("REF_VECTORS reproduced=%d/%d failures=%d" % (total - len(failed_ids), total, len(failed_ids)))
    for f in fails[:10]:
        print(f.encode("ascii", "replace").decode("ascii"))
    return 0 if not fails else 1


if __name__ == "__main__":
    sys.exit(_main())
