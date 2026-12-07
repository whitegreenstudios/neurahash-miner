"""The TAU-FLOOR rule (owner decision 2026-12-03: ENABLED for the coordinator-free two-PC test) wired AROUND the
unchanged close path.

Rule G2 (neura_l1/shared_round_tauhist.py, docs/research/TAU_FLOOR_RECOMMENDATION_2026-12-03.md), alpha = 3/4:
    tau = the middle one of (today's lower-median tau, floor(alpha x previous committed tau), the upper-median tau);
    a campaign's first committed round has no history and uses today's rule.

neura_l1/shared_round.py is NOT edited (its hash is pinned by the frozen known-answer vectors), so the rule is applied
as a deterministic re-statement of the four tau-dependent fields of a commit close body:
    native body  (SR.close_round / SR.derive_close: today's tau)
      --apply-->  body under the rule: tau, clipped, aggregate_sha, theta_next_root recomputed with
                  shared_round_tauhist.close_integer_path (the same production functions, in the same order)
and a validator checks a published body by the inverse: restate the four fields under TODAY'S rule, run the unchanged
V.rederive on that, apply the rule to the re-derived body, and require byte equality with what was published.
The previous committed tau ("tau_mem") is carried NEXT TO each round record, inside every finality vote, so the
certificate binds it and every validator and joiner can check it (core.Campaign.vote / is_final).

FLAG OFF (manifest without "tau_hist"): every function returns its input unchanged; no byte of any object changes.
"""
from __future__ import annotations

from neura_l1 import shared_round as SR
from neura_l1 import shared_round_tauhist as TH

TAU_FIELDS = ("tau", "clipped", "aggregate_sha", "theta_next_root")


def _restate(hd, body, leaves, theta, tau_hist, prev_mem):
    fxs = {e["seat"]: SR.to_fixed(leaves[e["leaf_sha"]], hd["scale_exp"], hd["elem_clip_exp"])
           for e in body["included"]}
    hx = dict(hd) if tau_hist is None else dict(hd, **{TH.PARAM_KEY: [int(tau_hist[0]), int(tau_hist[1])]})
    tau = TH.round_tau_hist(hx, [SR.norm2_fixed(f) for f in fxs.values()], prev_mem or None)
    if str(tau) == body["tau"]:
        return body, hx, fxs                    # same threshold: nothing else can differ
    o = TH.close_integer_path(hx, fxs, theta, prev_mem or None)
    return dict(body, tau=str(o["tau"]), clipped=o["clipped"], aggregate_sha=o["aggregate_sha"],
                theta_next_root=o["theta_next_root"]), hx, fxs


def apply_rule(hd, body, leaves, theta, tau_hist, prev_mem):
    """A NATIVE close body -> the body under the rule. Void bodies and flag-off are returned unchanged."""
    if tau_hist is None or body.get("status") != "commit":
        return body
    return _restate(hd, body, leaves, theta, tau_hist, prev_mem)[0]


def native_of(hd, body, leaves, theta, tau_hist):
    """A body under the rule -> the body today's rule gives for the same included seats (the input of V.rederive).
    Raises KeyError / ValueError on a body whose leaves are missing or malformed."""
    if tau_hist is None or body.get("status") != "commit":
        return body
    return _restate(hd, body, leaves, theta, None, None)[0]


def window(hd, body, leaves):
    """(tau_lo, tau_hi) of a commit body's included leaves (report only)."""
    fxs = [SR.to_fixed(leaves[e["leaf_sha"]], hd["scale_exp"], hd["elem_clip_exp"]) for e in body["included"]]
    return TH.tau_window(hd, [SR.norm2_fixed(f) for f in fxs])


def mem_next(prev_mem, body_or_status):
    """tau_mem after a round: a commit with >= 1 included leaf stores its tau; void / no-round carry the old value."""
    if isinstance(body_or_status, dict) and body_or_status.get("status") == "commit":
        return TH.tau_mem_next(prev_mem, "commit", int(body_or_status["tau"]), int(body_or_status["count"]))
    st = body_or_status.get("status") if isinstance(body_or_status, dict) else body_or_status
    return TH.tau_mem_next(prev_mem, st, 0, 0)
