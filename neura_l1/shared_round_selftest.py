"""Self-test of the shared round's INTEGER PATH: known-answer vectors, negative controls, order independence.

    C:/Python313/python.exe -m neura_l1.shared_round_selftest          # prints a GO / NO-GO line, exit code 0 / 1
    from neura_l1.shared_round_selftest import run_selftest             # (ok, report) for a caller's own self-test

What it checks (CPU only, numpy + standard library, no model, no network, about a second):
  1. the frozen vector file neura_l1/shared_round_kat.json is the pinned one (sha256);
  2. the PRODUCTION code (neura_l1.shared_round) reproduces every vector;
  3. the SPEC-ONLY reference (neura_l1.shared_round_ref: exact rationals, no numpy, written from
     docs/research/SHARED_ROUND_INTEGER_PATH_SPEC_2026-12-02.md without reading shared_round.py) reproduces every vector;
  4. NEGATIVE CONTROLS: the checks can fail. A one-unit change of an expected value or of an input, a wrong engine
     (wrong tie rule, no clamp, wrong median, floor for truncation, square root rounded down, clip bypassed) and a
     changed role seed are each DETECTED;
  5. ORDER INDEPENDENCE: permuting the contributors leaves tau, the aggregate root and the next model root unchanged;
  6. a differential run: fresh inputs that are not in the vector file give the same result in both implementations.

A pass prints the positive sentinel `SHARED_ROUND_SELFTEST GO ...`. Anything else (NO-GO, a traceback, no line at
all) is a failure: a missing line is never a pass.

The shared round is DEFAULT OFF (NEURAHASH_SHARED_ROUND). The production functions refuse to run while it is off, so
this self-test switches the flag to "shadow" inside the process for its own duration and restores the old value.
Nothing here is wired into any miner; see docs/research/SHARED_ROUND_SECURITY_PAGE_2026-12-02.md section 8.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import itertools
import json
import os
import sys
import time

from . import shared_round_ref as REF

KAT_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shared_round_kat.json")
KAT_SHA256_LF = "c53af54c4a0a84d96dfdb47355141ac1e28636b1071f4f14e98336efd064f884"   # of the file with LF endings
KAT_FORMAT = "nrh-shared-round-kat/1"
SECTIONS = ("to_fixed", "norm2", "clip_fixed", "round_tau", "aggregate_tree", "apply", "assign_roles", "close")
SENTINEL_GO = "SHARED_ROUND_SELFTEST GO"
SENTINEL_NOGO = "SHARED_ROUND_SELFTEST NO-GO"
_MODE_ENV = "NEURAHASH_SHARED_ROUND"


@contextlib.contextmanager
def _flag_on():
    """Run with the shared-round flag at "shadow" (the production functions refuse while it is off); restore after."""
    old = os.environ.get(_MODE_ENV)
    os.environ[_MODE_ENV] = "shadow"
    try:
        yield
    finally:
        if old is None:
            os.environ.pop(_MODE_ENV, None)
        else:
            os.environ[_MODE_ENV] = old


def load_kat(path=KAT_PATH):
    """(vectors, sha256 of the LF-normalised file)."""
    with open(path, "rb") as f:
        raw = f.read().replace(b"\r\n", b"\n")
    return json.loads(raw.decode("ascii")), hashlib.sha256(raw).hexdigest()


# ------------------------------------------------------------------------------------------------ engines
# An ENGINE runs the integer path on the vector file's plain JSON shapes (tensor = {"shape", "data"}), so ONE
# comparator checks both implementations.
def _T(shape, data):
    return {"shape": [int(s) for s in shape], "data": [int(x) for x in data]}


class ProdEngine:
    """The production code: neura_l1.shared_round (numpy)."""
    name = "prod"

    def __init__(self, bypass_clip=False):
        import numpy as np
        from . import shared_round as SR
        self.np, self.SR, self.bypass_clip = np, SR, bool(bypass_clip)

    def _np(self, leaf, dtype):
        return {k: self.np.asarray(v["data"], dtype=dtype).reshape(tuple(v["shape"])) for k, v in leaf.items()}

    def _js(self, d):
        np = self.np
        return {k: _T(np.asarray(v).shape, np.asarray(v).ravel().tolist()) for k, v in d.items()}

    def _theta(self, theta):
        np = self.np
        return {k: np.asarray(v["data"], dtype=np.uint32).view(np.float32).reshape(tuple(v["shape"]))
                for k, v in theta.items()}

    def _theta_js(self, d):
        np = self.np
        return {k: _T(np.asarray(v).shape,
                      np.ascontiguousarray(np.asarray(v, np.float32)).view(np.uint32).ravel().tolist())
                for k, v in d.items()}

    def to_fixed(self, leaf, se, ce):
        return self._js(self.SR.to_fixed(self._np(leaf, self.np.uint16), se, ce))

    def norm2(self, fx):
        return int(self.SR.norm2_fixed(self._np(fx, self.np.int64)))

    def clip_fixed(self, fx, tau):
        c, was = self.SR.clip_fixed(self._np(fx, self.np.int64), int(tau))
        return self._js(c), bool(was)

    def round_tau(self, norm2s, beta):
        return int(self.SR.round_tau({"clip_beta": (int(beta[0]), int(beta[1]))}, [int(x) for x in norm2s]))

    def aggregate_tree(self, leaves, fanin):
        t = self.SR.aggregate_tree([self._np(x, self.np.int64) for x in leaves], fanin)
        return {"root_sum": self._js(t["root_sum"]), "count": int(t["count"]), "root_sha": t["root_sha"],
                "levels": [[{"level": p["level"], "index": p["index"], "child_shas": list(p["child_shas"]),
                             "count": p["count"], "sum_sha": p["sum_sha"]} for p in lvl] for lvl in t["levels"]]}

    def theta_root(self, theta):
        return self.SR.theta_root(self._theta(theta))

    def apply(self, theta, root_sum, count, se, lr):
        return self._theta_js(self.SR.apply_aggregate(self._theta(theta), self._np(root_sum, self.np.int64), count,
                                                      scale_exp=se, outer_lr=(int(lr[0]), int(lr[1]))))

    def assign_roles(self, beacon, header, miners):
        ro = self.SR.assign_roles(beacon, header, miners)
        return {m: [ro[m][0], int(ro[m][1])] for m in ro}

    def close(self, leaves_by_seat, theta, se, ce, beta, fanin, lr):
        """The arithmetic of shared_round.build_close_body, composed from the production functions."""
        SR, np = self.SR, self.np
        seats = sorted(int(s) for s in leaves_by_seat)
        by = {int(s): v for s, v in leaves_by_seat.items()}
        fxs = {s: SR.to_fixed(self._np(by[s], np.uint16), se, ce) for s in seats}
        n2 = {s: int(SR.norm2_fixed(fxs[s])) for s in seats}
        tau = int(SR.round_tau({"clip_beta": (int(beta[0]), int(beta[1]))}, n2.values()))
        cl, clipped = [], []
        for s in seats:
            if self.bypass_clip:
                cl.append(fxs[s])
                continue
            c, was = SR.clip_fixed(fxs[s], tau)
            cl.append(c)
            if was:
                clipped.append(s)
        tree = SR.aggregate_tree(cl, fanin)
        th2 = SR.apply_aggregate(self._theta(theta), tree["root_sum"], tree["count"], scale_exp=se,
                                 outer_lr=(int(lr[0]), int(lr[1])))
        return {"norm2": n2, "tau": tau, "clipped": clipped,
                "clipped_norm2": {s: int(SR.norm2_fixed(c)) for s, c in zip(seats, cl)},
                "count": int(tree["count"]), "aggregate_sha": tree["root_sha"], "theta_next_root": SR.theta_root(th2)}


class RefEngine:
    """The spec-only reference (exact rationals). `rules` selects a deliberately wrong engine in the controls."""
    name = "ref"

    def __init__(self, rules=None):
        self.rules = rules

    def to_fixed(self, leaf, se, ce):
        return REF.to_fixed(leaf, se, ce, rules=self.rules)

    def norm2(self, fx):
        return REF.norm2(fx)

    def clip_fixed(self, fx, tau):
        return REF.clip_fixed(fx, int(tau), rules=self.rules)

    def round_tau(self, norm2s, beta):
        return REF.round_tau([int(x) for x in norm2s], (int(beta[0]), int(beta[1])), rules=self.rules)

    def aggregate_tree(self, leaves, fanin):
        return REF.aggregate_tree(leaves, fanin)

    def theta_root(self, theta):
        return REF.theta_root(theta)

    def apply(self, theta, root_sum, count, se, lr):
        return REF.apply_aggregate(theta, root_sum, count, se, (int(lr[0]), int(lr[1])))

    def assign_roles(self, beacon, header, miners):
        ro = REF.assign_roles(beacon, header, miners)
        return {m: [ro[m][0], int(ro[m][1])] for m in ro}

    def close(self, leaves_by_seat, theta, se, ce, beta, fanin, lr):
        return REF.close_integer_path({int(s): v for s, v in leaves_by_seat.items()}, theta, scale_exp=se,
                                      elem_clip_exp=ce, clip_beta=(int(beta[0]), int(beta[1])), fanin=fanin,
                                      outer_lr=(int(lr[0]), int(lr[1])), rules=self.rules)


# ------------------------------------------------------------------------------------------------ the comparator
def _leaf_eq(a, b):
    """Two leaves are equal iff same names, same shapes, same integers (exact)."""
    if sorted(a) != sorted(b):
        return False
    return all([int(s) for s in a[k]["shape"]] == [int(s) for s in b[k]["shape"]]
               and [int(x) for x in a[k]["data"]] == [int(x) for x in b[k]["data"]] for k in a)


def _close_out(o):
    return {"norm2": {str(s): str(int(v)) for s, v in o["norm2"].items()}, "tau": str(int(o["tau"])),
            "clipped": [int(s) for s in o["clipped"]],
            "clipped_norm2": {str(s): str(int(v)) for s, v in o["clipped_norm2"].items()},
            "count": int(o["count"]), "aggregate_sha": o["aggregate_sha"], "theta_next_root": o["theta_next_root"]}


def _run_close(eng, c):
    return _close_out(eng.close(c["leaves"], c["theta"], c["scale_exp"], c["elem_clip_exp"], c["clip_beta"],
                                c["fanin"], c["outer_lr"]))


def _case(eng, sec, c):
    """Run one case; return a list of mismatch strings (empty = reproduced). May raise (error cases)."""
    bad = []
    if sec == "to_fixed":
        if not _leaf_eq(eng.to_fixed(c["leaf"], c["scale_exp"], c["elem_clip_exp"]), c["expect"]):
            bad.append("fixed-point leaf differs")
    elif sec == "norm2":
        if str(eng.norm2(c["fx"])) != c["expect"]:
            bad.append("norm2 differs")
    elif sec == "clip_fixed":
        out, was = eng.clip_fixed(c["fx"], int(c["tau"]))
        if not _leaf_eq(out, c["expect"]):
            bad.append("clipped leaf differs")
        if bool(was) != c["clipped"]:
            bad.append("clipped flag differs")
        if str(eng.norm2(out)) != c["norm2_after"]:
            bad.append("norm2_after differs")
    elif sec == "round_tau":
        if str(eng.round_tau(c["norm2s"], c["clip_beta"])) != c["expect"]:
            bad.append("tau differs")
    elif sec == "aggregate_tree":
        t, e = eng.aggregate_tree(c["leaves"], c["fanin"]), c["expect"]
        if not _leaf_eq(t["root_sum"], e["root_sum"]):
            bad.append("root_sum differs")
        if int(t["count"]) != e["count"] or t["root_sha"] != e["root_sha"]:
            bad.append("count or root_sha differs")
        if json.dumps(t["levels"], sort_keys=True) != json.dumps(e["levels"], sort_keys=True):
            bad.append("levels differ")
    elif sec == "apply":
        if eng.theta_root(c["theta"]) != c["theta_root_before"]:
            bad.append("theta_root_before differs")
        t2 = eng.apply(c["theta"], c["root_sum"], c["count"], c["scale_exp"], c["outer_lr"])
        if not _leaf_eq(t2, c["expect_theta"]):
            bad.append("theta' bits differ")
        if eng.theta_root(t2) != c["expect_root"]:
            bad.append("theta' root differs")
    elif sec == "assign_roles":
        if eng.assign_roles(c["beacon"], c["header"], c["miners"]) != c["expect"]:
            bad.append("roles differ")
    elif sec == "close":
        got, e = _run_close(eng, c), c["expect"]
        for k in sorted(e):
            if got[k] != e[k]:
                bad.append("%s differs" % k)
    else:
        raise KeyError(sec)
    return bad


def check_vectors(kat, eng, sections=SECTIONS):
    """(number of cases reproduced, number of cases, failure strings). An "error" case passes only if the engine
    raises that exception class."""
    ok, n, fails = 0, 0, []
    for sec in sections:
        for c in kat.get(sec, []):
            n += 1
            tag = "%s:%s/%s" % (eng.name, sec, c.get("id", "?"))
            try:
                bad = _case(eng, sec, c)
            except Exception as e:                            # noqa: BLE001 - the class name is the check
                if c.get("error") == type(e).__name__:
                    ok += 1
                else:
                    fails.append("%s: raised %s, expected %s" % (tag, type(e).__name__, c.get("error", "a value")))
                continue
            if "error" in c:
                fails.append("%s: no error, expected %s" % (tag, c["error"]))
            elif bad:
                fails.append("%s: %s" % (tag, "; ".join(bad)))
            else:
                ok += 1
    return ok, n, fails


# ------------------------------------------------------------------------------------------------ negative controls
class _HalfUp(REF.Rules):
    def round_to_int(self, q):                                # ties away from zero instead of ties to even
        q = REF.Fraction(q)
        return int((2 * abs(q).numerator + abs(q).denominator) // (2 * abs(q).denominator)) * (1 if q >= 0 else -1)


class _NoClamp(REF.Rules):
    def elem_clamp(self, q, lim):
        return REF.Fraction(q)


class _SqrtDown(REF.Rules):
    def clip_sqrt(self, n2):
        import math
        return max(1, math.isqrt(n2))


class _Floor(REF.Rules):
    def clip_to_int(self, y):                                 # floor instead of truncation toward zero
        y = REF.Fraction(y)
        return y.numerator // y.denominator


class _UpperMedian(REF.Rules):
    def median_index(self, n):
        return n // 2


class _NoClip(REF.Rules):
    def apply_clip(self):
        return False


WRONG_ENGINES = (("half-up-ties", _HalfUp), ("no-element-clamp", _NoClamp), ("sqrt-rounded-down", _SqrtDown),
                 ("floor-not-trunc", _Floor), ("upper-median", _UpperMedian), ("clip-bypassed", _NoClip))


def _first_value_case(kat, sec):
    return next(c for c in kat[sec] if "error" not in c)


def _tamper_expected(kat, sec):
    """A copy of ONE value case of `sec` whose expected answer is off by one unit (or one hex digit)."""
    c = copy.deepcopy(_first_value_case(kat, sec))

    def bump_leaf(leaf):
        k = next(k for k in sorted(leaf) if leaf[k]["data"])
        leaf[k]["data"][0] += 1

    def bump_hex(h):
        return h[:-1] + ("0" if h[-1] != "0" else "1")

    if sec in ("to_fixed", "clip_fixed"):
        bump_leaf(c["expect"])
    elif sec in ("norm2", "round_tau"):
        c["expect"] = str(int(c["expect"]) + 1)
    elif sec == "aggregate_tree":
        c["expect"]["root_sha"] = bump_hex(c["expect"]["root_sha"])
    elif sec == "apply":
        c["expect_root"] = bump_hex(c["expect_root"])
    elif sec == "assign_roles":
        m = sorted(c["expect"])[0]
        c["expect"][m] = [c["expect"][m][0], c["expect"][m][1] + 1]
    elif sec == "close":
        c["expect"]["tau"] = str(int(c["expect"]["tau"]) + 1)
    return c


def _flip_one_input_bit(c):
    """A copy of a `close` case with ONE bit of ONE bf16 input changed: the lowest mantissa bit of the first element
    (lowest seat, first name) that is neither zero nor at the element clamp, so the change must reach the aggregate."""
    c = copy.deepcopy(c)
    lim_exp = 127 - c["elem_clip_exp"]                        # biased exponent of the clamp bound 2^-elem_clip_exp
    for s in sorted(c["leaves"], key=int):
        for k in sorted(c["leaves"][s]):
            d = c["leaves"][s][k]["data"]
            for i, u in enumerate(d):
                e = (u >> 7) & 255
                if 127 - c["scale_exp"] + 8 <= e < lim_exp:   # at least one whole unit of the lowest mantissa bit
                    d[i] = u ^ 1
                    return c
    raise ValueError("no usable element")


def _rehash(s):
    return hashlib.sha256(("selftest-reseed|%s" % s).encode()).hexdigest()


def negative_controls(kat, engines):
    """[(name, detected, detail)]: every control must be DETECTED (the check must fail on it)."""
    out = []
    for eng in engines:
        for sec in SECTIONS:                                  # 1. the comparator fails on a one-unit wrong answer
            ok, n, fails = check_vectors({sec: [_tamper_expected(kat, sec)]}, eng)
            out.append(("%s: expected value of %s off by one unit" % (eng.name, sec), ok == 0 and len(fails) == 1,
                        "reproduced %d/%d" % (ok, n)))
        hit, tot = 0, 0                                       # 2. a one-bit input change moves the aggregate root
        for c in kat["close"]:
            tot += 1
            got = _run_close(eng, _flip_one_input_bit(c))
            hit += got["aggregate_sha"] != c["expect"]["aggregate_sha"] and \
                got["theta_next_root"] != c["expect"]["theta_next_root"]
        out.append(("%s: one input bit flipped in every close case" % eng.name, hit == tot, "%d/%d roots changed" % (hit, tot)))
        hit, tot = 0, 0                                       # 3. a changed role seed gives other roles
        for c in kat["assign_roles"]:
            if "error" in c or len(c["miners"]) < 10:
                continue
            tot += 1
            hd = dict(c["header"], beacon=_rehash(c["beacon"]))
            hit += eng.assign_roles(hd["beacon"], hd, c["miners"]) != c["expect"]
        out.append(("%s: role seed (beacon) changed" % eng.name, tot > 0 and hit == tot, "%d/%d role maps changed" % (hit, tot)))
        c = next(x for x in kat["aggregate_tree"] if x["id"] == "ag-eight-fanin2")   # 4. element order DOES matter
        leaves = copy.deepcopy(c["leaves"])
        k = next(k for k in sorted(leaves[0]) if len(leaves[0][k]["data"]) >= 2)
        d = leaves[0][k]["data"]
        d[0], d[1] = d[1], d[0]
        out.append(("%s: two elements swapped inside one leaf" % eng.name,
                    d[0] != d[1] and eng.aggregate_tree(leaves, 2)["root_sha"] != c["expect"]["root_sha"], "root changed"))
    for name, cls in WRONG_ENGINES:                           # 5. deliberately wrong engines fail the vectors
        eng = RefEngine(cls())
        eng.name = "wrong(%s)" % name
        ok, n, fails = check_vectors(kat, eng)
        out.append(("wrong engine: %s" % name, len(fails) > 0, "%d vectors fail" % len(fails)))
    prod = next((e for e in engines if e.name == "prod"), None)
    if prod is not None:                                      # 6. the production path with the clip step skipped
        byp = ProdEngine(bypass_clip=True)
        byp.name = "prod(clip bypassed)"
        ok, n, fails = check_vectors(kat, byp, sections=("close",))
        over = 0
        for c in kat["close"]:                                # ... and the unclipped leaves are visibly over tau
            got = byp.close(c["leaves"], c["theta"], c["scale_exp"], c["elem_clip_exp"], c["clip_beta"], c["fanin"],
                            c["outer_lr"])
            over += any(v > got["tau"] ** 2 for v in got["clipped_norm2"].values())
        want = sum(1 for c in kat["close"] if c["expect"]["clipped"])
        out.append(("prod: clip step bypassed", len(fails) == want and over == want and want > 0,
                    "%d/%d clipping cases fail, %d show a leaf norm above tau" % (len(fails), want, over)))
    return out


# ------------------------------------------------------------------------------------------------ order independence
def _perms(n, limit, tag):
    """All permutations of range(n) if there are at most `limit`, else `limit` sha256-seeded shuffles."""
    import math
    if math.factorial(n) <= limit:
        return [list(p) for p in itertools.permutations(range(n))]
    out = []
    for j in range(limit):
        out.append(sorted(range(n), key=lambda i: hashlib.sha256(("%s|%d|%d" % (tag, j, i)).encode()).digest()))
    return out


def order_independence(kat, engines):
    """(number of permuted runs, failure strings): contributor order never changes tau or a root."""
    runs, fails = 0, []
    by_id = {c["id"]: c for sec in SECTIONS for c in kat[sec]}
    for eng in engines:
        for cid, fanins, limit in (("ag-five-fanin2", (2, 3), 120), ("ag-eight-fanin2", (2, 3, 32), 24)):
            c = by_id[cid]
            levels_moved = 0
            for p in _perms(len(c["leaves"]), limit, cid):
                for f in fanins:
                    t = eng.aggregate_tree([c["leaves"][i] for i in p], f)
                    runs += 1
                    if t["root_sha"] != c["expect"]["root_sha"] or not _leaf_eq(t["root_sum"], c["expect"]["root_sum"]) \
                            or t["count"] != c["expect"]["count"]:
                        fails.append("%s: %s order %s fanin %d changes the root" % (eng.name, cid, p, f))
                    levels_moved += f == c["fanin"] and json.dumps(t["levels"], sort_keys=True) != \
                        json.dumps(c["expect"]["levels"], sort_keys=True)
            if not levels_moved:                              # sensitivity: the per-level hashes DO depend on the order
                fails.append("%s: %s level hashes never moved under permutation (insensitive check)" % (eng.name, cid))
        for cid, limit in (("close-k4-two-large", 24), ("close-k8-mixed-scales", 12), ("close-k2-throttle", 2)):
            c = by_id[cid]                                    # the same leaves handed to the seats in another order
            seats = sorted(c["leaves"], key=int)
            for p in _perms(len(seats), limit, cid):
                relabel = {seats[i]: c["leaves"][seats[j]] for i, j in enumerate(p)}
                got = _close_out(eng.close(relabel, c["theta"], c["scale_exp"], c["elem_clip_exp"], c["clip_beta"],
                                           c["fanin"], c["outer_lr"]))
                runs += 1
                for k in ("tau", "count", "aggregate_sha", "theta_next_root"):
                    if got[k] != c["expect"][k]:
                        fails.append("%s: %s seat order %s changes %s" % (eng.name, cid, p, k))
        for c in kat["round_tau"]:
            for p in _perms(len(c["norm2s"]), 6, c["id"]):
                runs += 1
                if str(eng.round_tau([c["norm2s"][i] for i in p], c["clip_beta"])) != c["expect"]:
                    fails.append("%s: %s order %s changes tau" % (eng.name, c["id"], p))
        for c in kat["assign_roles"]:
            if "error" in c:
                continue
            for p in _perms(len(c["miners"]), 2, c["id"]):
                runs += 1
                if eng.assign_roles(c["beacon"], c["header"], [c["miners"][i] for i in p]) != c["expect"]:
                    fails.append("%s: %s miner list order changes the roles" % (eng.name, c["id"]))
    return runs, fails


# ------------------------------------------------------------------------------------------------ differential run
class _Stream:
    def __init__(self, tag):
        self.tag, self.n = str(tag), 0

    def below(self, n):
        self.n += 1
        return int.from_bytes(hashlib.sha256(("%s|%d" % (self.tag, self.n)).encode()).digest()[:8], "little") % int(n)


def differential(prod, ref, n_cases=40, seed="selftest-diff"):
    """Fresh close cases that are NOT in the vector file: both implementations must agree exactly. Also counts how
    often a clipped leaf's exact norm exceeds tau (the code's docstring says never; see the spec, section 11.1).
    Returns (cases, failure strings, clipped leaves seen, clipped leaves with norm^2 > tau^2)."""
    st = _Stream(seed)
    fails, n_clip, n_over = [], 0, 0
    for j in range(int(n_cases)):
        k = 1 + st.below(8)
        se = (40, 40, 40, 30, 20)[st.below(5)]
        beta = ((2, 1), (2, 1), (1, 1), (3, 2))[st.below(4)]
        lr = ((1, 1), (1, 1), (1, 2), (3, 4))[st.below(4)]
        shapes = {"lora_A": [2, 1 + st.below(4)], "lora_B": [1 + st.below(5)]}
        leaves = {}
        for s in range(1, k + 1):
            base = 96 + st.below(24)
            leaves[str(s)] = {nm: _T(sh, [(st.below(2) << 15) | ((base + st.below(6)) << 7) | st.below(128)
                                          for _ in range(sh[0] * (sh[1] if len(sh) > 1 else 1))])
                              for nm, sh in shapes.items()}
        theta = {nm: _T(sh, [(st.below(2) << 31) | ((112 + st.below(12)) << 23) | st.below(1 << 23)
                             for _ in range(sh[0] * (sh[1] if len(sh) > 1 else 1))]) for nm, sh in shapes.items()}
        a = _close_out(prod.close(leaves, theta, se, 3, beta, 2 + st.below(4), lr)) if prod else None
        b = _close_out(ref.close(leaves, theta, se, 3, beta, 2, lr))
        if a is not None:
            for key in ("norm2", "tau", "clipped", "clipped_norm2", "count", "aggregate_sha", "theta_next_root"):
                if a[key] != b[key]:
                    fails.append("diff case %d: %s differs between prod and ref" % (j, key))
        tau = int(b["tau"])
        for s in b["clipped"]:
            n_clip += 1
            n_over += int(b["clipped_norm2"][str(s)]) > tau * tau
    return int(n_cases), fails, n_clip, n_over


# ------------------------------------------------------------------------------------------------ entry points
def run_selftest(kat_path=KAT_PATH, with_prod=True):
    """Run everything. Returns (ok, report) where report is a dict of counts and failure strings. Never raises for a
    failed check; an unexpected exception inside a check is reported as a failure."""
    t0 = time.perf_counter()
    rep = {"failures": [], "seconds": 0.0}
    try:
        kat, sha = load_kat(kat_path)
        rep["kat_sha256"] = sha
        if kat.get("format") != KAT_FORMAT:
            rep["failures"].append("vector file format is %r, expected %r" % (kat.get("format"), KAT_FORMAT))
        if sha != KAT_SHA256_LF:
            rep["failures"].append("vector file sha256 %s is not the pinned %s (the frozen file changed)" % (sha, KAT_SHA256_LF))
        with _flag_on():
            engines = ([ProdEngine()] if with_prod else []) + [RefEngine()]
            for eng in engines:
                ok, n, fails = check_vectors(kat, eng)
                rep["%s_vectors" % eng.name] = "%d/%d" % (ok, n)
                rep["failures"] += fails
            own = REF.run_vectors(kat)                        # the reference's own runner, as a second comparator
            rep["ref_own_runner_failures"] = len(own)
            rep["failures"] += ["ref own runner: %s" % x for x in own]
            ctl = negative_controls(kat, engines)
            rep["negative_controls"] = "%d/%d" % (sum(1 for _, d, _ in ctl if d), len(ctl))
            rep["negative_control_rows"] = [(nm, bool(d), det) for nm, d, det in ctl]
            rep["failures"] += ["negative control NOT detected: %s (%s)" % (nm, det) for nm, d, det in ctl if not d]
            runs, fails = order_independence(kat, engines)
            rep["permutation_runs"] = runs
            rep["failures"] += fails
            prod = engines[0] if with_prod else None
            n, fails, n_clip, n_over = differential(prod, RefEngine())
            rep["differential_cases"] = n
            rep["differential_clipped_leaves"] = n_clip
            rep["differential_clipped_over_tau"] = n_over
            rep["failures"] += fails
    except Exception as e:                                    # noqa: BLE001 - a crash is a NO-GO, not a pass
        rep["failures"].append("self-test crashed: %s: %s" % (type(e).__name__, e))
    rep["seconds"] = round(time.perf_counter() - t0, 3)
    return (not rep["failures"]), rep


def format_line(ok, rep):
    body = "prod=%s ref=%s negative_controls=%s permutation_runs=%s differential=%s seconds=%.2f" % (
        rep.get("prod_vectors", "not-run"), rep.get("ref_vectors", "not-run"), rep.get("negative_controls", "not-run"),
        rep.get("permutation_runs", "not-run"), rep.get("differential_cases", "not-run"), rep.get("seconds", 0.0))
    return "%s %s" % (SENTINEL_GO if ok else SENTINEL_NOGO, body) + ("" if ok else " failures=%d" % len(rep["failures"]))


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ok, rep = run_selftest()
    if "-v" in argv or "--verbose" in argv:
        for nm, det, detail in rep.get("negative_control_rows", []):
            print("  control %-62s %s (%s)" % (nm, "DETECTED" if det else "MISSED", detail))
        print("  clipped leaves in the differential run: %s, with exact norm above tau: %s" % (
            rep.get("differential_clipped_leaves"), rep.get("differential_clipped_over_tau")))
    for f in rep["failures"][:20]:
        print("  FAIL " + f)
    print(format_line(ok, rep))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
