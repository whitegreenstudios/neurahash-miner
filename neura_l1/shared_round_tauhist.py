"""PROTOTYPE, DEFAULT OFF, NOT WIRED: a history-anchored clip threshold for the shared round ("tau floor").

Recommendation and measurements: docs/research/TAU_FLOOR_RECOMMENDATION_2026-12-03.md. Enabling this rule is a
CONSENSUS change and the owner's decision. Nothing in neura_l1/shared_round.py calls this module, and that file is
unchanged by this prototype (its hash is pinned inside the frozen vector file shared_round_kat.json).

Today's rule (shared_round.round_tau): tau = floor(beta * isqrt(LOWER median of the included squared norms)). With an
even number n of included seats the lower median is the smaller of the two middle norms, so n/2 seats that submit
tiny leaves set tau near 0 for everyone (a throttle).

The rule here (parameter `tau_hist` = [an, ad], alpha = an/ad, 0 < alpha <= 1):

    tau_lo = floor(beta * isqrt(norm2 at sorted index floor((n-1)/2)))      # today's tau
    tau_hi = floor(beta * isqrt(norm2 at sorted index floor(n/2)))          # the same with the UPPER median
    h      = floor(alpha * prev_tau)                                        # prev_tau = tau of the last COMMIT round
    tau    = max(tau_lo, min(h, tau_hi))                                    # the middle one of (tau_lo, h, tau_hi)
    no history (prev_tau is None)  ->  tau = tau_lo                         # today's rule

So tau always lies in [tau_lo, tau_hi]. For odd n the two medians are the same element and tau = tau_lo: the rule is
today's rule, history is not read. For even n, history picks the point between the two middle norms.

FLAG OFF: a header / parameter dict WITHOUT the key "tau_hist" makes every function here call the current production
function (shared_round.round_tau) and return its result unchanged.

All arithmetic is on Python integers (isqrt, floor division): no float, same on every machine.
"""
from __future__ import annotations

import math
import re

from . import shared_round as SR

PARAM_KEY = "tau_hist"          # optional round parameter [an, ad]; ABSENT = off (today's rule, today's bytes)
RECORD_KEY = "tau_mem"          # optional round-record field: decimal string of the last COMMIT round's tau, "" = none
TAU_HIST_MAX_DEN = 1 << 16
RECOMMENDED_TAU_HIST = (3, 4)   # docs/research/TAU_FLOOR_RECOMMENDATION_2026-12-03.md section 5 (owner decision)
_CANON_DEC = re.compile(r"\A(0|[1-9][0-9]*)\Z")    # the record field is hashed: one spelling per number, ASCII only


def check_tau_hist(tau_hist):
    """None (off) or two ints with 0 < an <= ad <= 2^16. alpha > 1 is refused: history could then pull tau up to the
    upper median every round, which lets exactly half of the seats inflate it."""
    if tau_hist is None:
        return True
    if not isinstance(tau_hist, (list, tuple)) or len(tau_hist) != 2 \
            or any(isinstance(x, bool) or not isinstance(x, int) for x in tau_hist):
        raise ValueError("tau_hist must be two ints [an, ad]")
    an, ad = tau_hist
    if not 0 < an <= ad <= TAU_HIST_MAX_DEN:
        raise ValueError("tau_hist needs 0 < an <= ad <= %d" % TAU_HIST_MAX_DEN)
    return True


def _prev(prev_tau):
    if prev_tau is None or prev_tau == "":
        return None
    if isinstance(prev_tau, bool) or (not isinstance(prev_tau, int) and not (isinstance(prev_tau, str)
                                                                               and _CANON_DEC.match(prev_tau))):
        raise ValueError("prev_tau must be None, '' or a non-negative integer (int or canonical decimal string)")
    p = int(prev_tau)
    if p < 0:
        raise ValueError("prev_tau < 0")
    return p


def tau_window(hd, committed_norm2s):
    """(tau_lo, tau_hi): beta x the integer square root of the lower and of the upper median squared norm. (0, 0) for
    an empty list. tau_lo is today's tau."""
    SR.require_on()
    ns = sorted(int(x) for x in committed_norm2s)
    if not ns:
        return 0, 0
    bn, bd = hd["clip_beta"]
    lo = (math.isqrt(ns[(len(ns) - 1) // 2]) * bn) // bd
    hi = (math.isqrt(ns[len(ns) // 2]) * bn) // bd
    return lo, hi


def round_tau_hist(hd, committed_norm2s, prev_tau=None):
    """The clip threshold of one round. `hd` needs "clip_beta" and MAY carry "tau_hist". Without "tau_hist" this IS
    shared_round.round_tau (flag off). `prev_tau`: tau of the last committed round (int or decimal string), or
    None / "" when the campaign has no committed round yet."""
    th = hd.get(PARAM_KEY)
    if th is None:
        return SR.round_tau(hd, committed_norm2s)
    check_tau_hist(th)
    lo, hi = tau_window(hd, committed_norm2s)
    p = _prev(prev_tau)
    if p is None:
        return lo
    h = (p * int(th[0])) // int(th[1])
    return max(lo, min(h, hi))


def tau_mem_next(prev_mem, status, tau, count):
    """The record field `tau_mem` after a round: a COMMIT close with at least one included leaf stores its tau; a void
    or no-round record (or a commit with no leaf) carries the previous value. Returns a decimal string or ""."""
    SR.require_on()
    p = _prev(prev_mem)
    if status == "commit" and int(count) > 0:
        if isinstance(tau, bool) or int(tau) < 0:
            raise ValueError("bad tau")
        return str(int(tau))
    if status not in ("commit", "void", "noround", "genesis"):
        raise ValueError("unknown record status")
    return "" if p is None else str(p)


def close_integer_path(hd, fxs_by_seat, theta, prev_tau=None, fanin=None):
    """The arithmetic of shared_round.build_close_body (spec section 9) with the threshold from round_tau_hist.
    `fxs_by_seat` = {seat: fixed-point leaf} of the INCLUDED seats. Returns the integer-path outputs plus the window.
    With no "tau_hist" in `hd` the outputs equal today's close."""
    seats = sorted(fxs_by_seat)
    norms = {s: SR.norm2_fixed(fxs_by_seat[s]) for s in seats}
    tau = round_tau_hist(hd, norms.values(), prev_tau)
    lo, hi = tau_window(hd, norms.values())
    cl, clipped = [], []
    for s in seats:
        c, was = SR.clip_fixed(fxs_by_seat[s], tau)
        cl.append(c)
        if was:
            clipped.append(s)
    tree = SR.aggregate_tree(cl, hd["fanin"] if fanin is None else fanin)
    th2 = SR.apply_aggregate(theta, tree["root_sum"], tree["count"], scale_exp=hd["scale_exp"],
                             outer_lr=tuple(hd["outer_lr"]))
    return {"norm2": norms, "tau": tau, "tau_lo": lo, "tau_hi": hi, "clipped": clipped,
            "clipped_norm2": {s: SR.norm2_fixed(c) for s, c in zip(seats, cl)}, "count": tree["count"],
            "aggregate_sha": tree["root_sha"], "theta_next_root": SR.theta_root(th2),
            "tau_mem_next": tau_mem_next(prev_tau, "commit", tau, tree["count"])}
