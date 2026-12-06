"""neura_l1.shared_round_verify -- what a validator runs on a shared-update round (design
docs/research/SHARED_UPDATE_LANE_DESIGN_2026-11-29.md sec. 2.1, sec. 7). CPU-only, pure, DEFAULT OFF.

  rederive(close_body, header, *, header_sig, prev_record, anchor, validators, commits, reveals, receipts, leaves,
      blobs, theta) -> (True, Verified) | (False, first_mismatch). ALL inputs are required. Re-checks the header
      against the round's EXTERNAL ANCHOR (anchor_sha, lane step, randomness -> beacon, registry -> miner set) and the
      previous round's record (hash = beacon_ref, round r-1, theta_next_root = theta_root, params_sha = the header's
      parameters), the closer of record's header signature, the validator set and theta, then re-derives the WHOLE
      close (commit or void) from EXACTLY the receipt set frozen in the body (receipt_ids, receipt_root; it must be
      the CANONICAL set of those receipts) and compares it field by field. Only a (True, Verified) result can feed the
      payout functions or next_record.
  canonical_close(a, b) -> (Verified, None | "superseded" | "equivocation"): the canonical close of one header. A
      larger receipt set wins ONLY if it changes the OUTCOME; outcome-equal closes are not flagged (lowest body hash).
  close_wrongly_void(close_body, header, receipts, ...) -> Advisory | None: a void refuted by quorum receipts.
  check_censorship(close_body, header, commit, reveal, receipts) -> True iff a seat's commit and reveal are valid
      (canonical) and on time by receipts, yet the close does not account for that commit's canonical id.
  close_omits_receipt(close_body, header, receipt(s), ...) -> Advisory | None: ADVISORY evidence only (receipt
      times are unanchored) that valid receipts with t <= D3 + grace were left out of the close's frozen set AND
      adding them changes the re-derived close. Never a slashing verdict.
  verify_partial(partial, children) / fraud_proof(partial, children) / check_fraud_proof(proof)
      One aggregator partial against its children's integer sums; a mismatch yields a self-contained proof that any
      node can check without trusting the reporter.
  spot_sample(beacon, seats, p_ppm) -> seats to recompute (default p = 100%: every seat has a replica, review fix).
  band_check(a_u16, b_u16, ...) -> (ok, stats)
      SCREEN-tier replica comparison (a cross-class replica, 2026-11-30) inside a tolerance band, in EXACT integer
      arithmetic on the fixed-point leaves, so every validator reaches the same verdict bit for bit. The defaults are
      experiment E0 Part B's measured GLM-4.7-Flash band (H = 25, fresh init, worst 5090 vs 4060 pair, S = 4;
      docs/research/RESULTS_E0_CROSS_GPU_RECOMPUTE_BAND_2026-11-29.md) = SR.DEFAULT_BAND. It is a GROSS-ERROR SCREEN:
      a failure drops a seat, never faults anyone, and a pass never certifies honesty. Exact-tier seats (same
      determinism class, distinct operators) are checked by sha equality AND (review fix 2026-11-30) screened by this
      band against a cross-class screener; only both together make a seat VERIFIED.
"""
from __future__ import annotations

import hashlib
import math

import numpy as np

from . import shared_round as SR


# ------------------------------------------------------------------------------------------------ band check
def band_check(a_u16, b_u16, *, c_min_ppm=SR.DEFAULT_BAND["c_min_ppm"], l_max_ppm=SR.DEFAULT_BAND["l_max_ppm"],
               ppm_max=SR.DEFAULT_BAND["ppm_max"], elem_atol_exp=SR.DEFAULT_BAND["elem_atol_exp"],
               scale_exp=SR.DEFAULT_SCALE_EXP, elem_clip_exp=SR.DEFAULT_ELEM_CLIP_EXP, param_spec=None):
    """Compare a claimed leaf `a` with its cross-class replica `b` (both {name: bf16 uint16}). Defaults: the E0
    Part B band (c_min 904986, l_max 436706, ppm_max 507, elem_atol 2^-13), a gross-error screen only. PASS iff all
    three hold:
      cosine(a, b) >= c_min_ppm / 1e6,
      ||a - b|| / ||b|| <= l_max_ppm / 1e6,
      parts-per-million of elements with |a - b| > 2^-elem_atol_exp  <= ppm_max.
    Exact: computed on the fixed-point integers with Python big ints, so the verdict is identical on every node.
    Mismatched names/shapes, NaN/inf, or a zero replica norm FAIL. With `param_spec` (the header's), BOTH leaves must
    match it exactly (names, shapes, bf16; no broadcasting). Returns (ok, stats); stats floats are display only."""
    if param_spec is not None:
        for x in (a_u16, b_u16):
            ok, why = SR.spec_ok(param_spec, x)
            if not ok:
                return False, {"reason": why}
    if sorted(a_u16) != sorted(b_u16) or any(np.shape(a_u16[k]) != np.shape(b_u16[k]) for k in a_u16):
        return False, {"reason": "shape_mismatch"}
    try:
        fa = SR._flat(SR.to_fixed(a_u16, scale_exp, elem_clip_exp))
        fb = SR._flat(SR.to_fixed(b_u16, scale_exp, elem_clip_exp))
    except ValueError as e:
        return False, {"reason": str(e)}
    na, nb, ab = SR.dot_exact(fa, fa), SR.dot_exact(fb, fb), SR.dot_exact(fa, fb)
    if nb == 0 or na == 0:
        return False, {"reason": "zero_norm"}
    diff = fa - fb                                   # |diff| <= 2^38: exact in int64
    dd = SR.dot_exact(diff >> 1, diff >> 1) * 4 + 4 * SR.dot_exact(diff >> 1, diff & 1) + int(np.sum(diff & 1))
    atol = 1 << (scale_exp - elem_atol_exp) if elem_atol_exp <= scale_exp else 0
    n_far = int(np.count_nonzero(np.abs(diff) > atol))
    cos_ok = ab > 0 and (ab * 1_000_000) ** 2 >= (c_min_ppm ** 2) * na * nb
    l2_ok = dd * 1_000_000 ** 2 <= (l_max_ppm ** 2) * nb
    far_ok = n_far * 1_000_000 <= ppm_max * fa.size
    stats = {"cosine": ab / math.sqrt(na * nb), "rel_l2": math.sqrt(dd / nb),
             "far_ppm": n_far * 1e6 / max(1, fa.size), "cos_ok": cos_ok, "l2_ok": l2_ok, "far_ok": far_ok}
    return bool(cos_ok and l2_ok and far_ok), stats


def spot_sample(beacon, seats, p_ppm=1_000_000):
    """Seats to recompute this round: seat s is sampled iff sha256(beacon|s) as a 64-bit int < p x 2^64. Default
    p = 100% (every seat; the old 2% sampling was dropped by the review). Deterministic, sorted."""
    p_ppm = int(p_ppm)
    out = []
    for s in sorted(int(x) for x in seats):
        h = int.from_bytes(hashlib.sha256(("nrh-shared-round-spot|%s|%d" % (beacon, s)).encode()).digest()[:8], "big")
        if h * 1_000_000 < p_ppm * (1 << 64):
            out.append(s)
    return out


def spot_results(verified):
    """{seat: band verdict} of a Verified close (rederive re-derived each)."""
    return {e["seat"]: e["band"] for e in SR._need_verified(verified).body["included"]}


# ------------------------------------------------------------------------------------------------ partials
def _child_sums(children):
    return [({k: np.asarray(v, np.int64) for k, v in c.items()}, 1) for c in children]


def verify_partial(partial, children):
    """children: list of {name: int64 sum} in the partial's child order (each child's own count is taken from
    `child_counts` if present on the partial, else 1). Checks every child hash, the integer sum hash and the count."""
    shas = [SR.partial_hash(c) for c in children]
    if shas != list(partial["child_shas"]):
        return False, "child_sha_mismatch"
    tot, _ = SR.PA.combine_partials(_child_sums(children))
    if SR.partial_hash(tot) != partial["sum_sha"]:
        return False, "sum_mismatch"
    return True, None


def fraud_proof(partial, children):
    """None if the partial is honest, else a self-contained proof: the (signed) partial, the children's integer sums,
    and the recomputed sum hash. check_fraud_proof needs nothing else."""
    ok, why = verify_partial(partial, children)
    if ok:
        return None
    tot, _ = SR.PA.combine_partials(_child_sums(children))
    return {"kind": "partial_fraud", "reason": why, "partial": dict(partial),
            "children": [{k: np.asarray(v, np.int64).copy() for k, v in c.items()} for c in children],
            "recomputed_sum_sha": SR.partial_hash(tot)}


def check_fraud_proof(proof, expected_signer=None):
    """True iff the proof shows a signed partial whose children (which hash to the partial's own child_shas) do not
    sum to the partial's sum_sha. A forged proof (children that do not hash to the committed child_shas) is False."""
    p = proof["partial"]
    if "sig" in p:
        who = SR.partial_signer(p)
        if who is None or (expected_signer is not None and who.lower() != expected_signer.lower()):
            return False
    shas = [SR.partial_hash(c) for c in proof["children"]]
    if shas != list(p["child_shas"]):
        return False                                  # the reporter did not show the committed children
    tot, _ = SR.PA.combine_partials(_child_sums(proof["children"]))
    return SR.partial_hash(tot) != p["sum_sha"]


# ------------------------------------------------------------------------------------------------ re-derivation
BODY_FIELDS = ("v", "status", "header_sha", "r", "included", "dropped", "faults", "refused", "leaf_root", "tau",
               "clipped", "count", "aggregate_sha", "state_updates", "unverified", "screen_weight_ppm", "auditor_weight",
               "receipt_ids",
               "receipt_root", "theta_next_root")
VOID_FIELDS = ("v", "status", "header_sha", "r", "reason", "dropped", "faults", "refused", "state_updates",
               "receipt_ids", "receipt_root", "theta_next_root")


def _frozen_receipts(close_body, hd, receipts):
    """(selected receipts, None) | (None, mismatch): exactly the receipts named by the body's receipt_ids, each valid,
    the list sorted and unique, and its Merkle root equal to receipt_root."""
    ids = close_body.get("receipt_ids")
    if not isinstance(ids, list) or not all(isinstance(x, str) for x in ids) or ids != sorted(set(ids)):
        return None, {"field": "receipt_ids"}
    if close_body.get("receipt_root") != SR.merkle_root(ids):
        return None, {"field": "receipt_root"}
    have = {}
    for rc in receipts:
        try:
            rid = SR.receipt_id(rc)
        except Exception:
            continue
        if SR.receipt_problem(hd, rc) is None:
            have.setdefault(rid, rc)
    missing = [x for x in ids if x not in have]
    if missing:
        return None, {"field": "missing_receipt", "ids": missing[:5]}
    return [have[x] for x in ids], None


def rederive(close_body, header, *, header_sig, prev_record, anchor, validators, commits, reveals, receipts, leaves,
             blobs, theta, fanin=None):
    """Re-derive a round's close (commit OR void) exactly from the published round record. `header_sig` is the
    closer of record's signature on the header. `fanin` lets a validator use its own tree shape (the integer
    aggregate is shape-invariant). Returns (True, Verified) or (False, first_mismatch) with first_mismatch =
    {"field", ...}."""
    hd = header
    try:
        SR.validate_header(hd)
    except (ValueError, KeyError, TypeError) as e:
        return False, {"field": "header", "why": str(e)}
    try:
        SR.check_anchor_binding(hd, anchor)
    except (ValueError, KeyError, TypeError) as e:
        return False, {"field": "anchor", "why": str(e)}
    try:
        SR.check_header_sig(hd, header_sig)
    except (ValueError, KeyError, TypeError) as e:
        return False, {"field": "header_sig", "why": str(e)}
    try:
        SR.check_prev(hd, prev_record)
    except (ValueError, KeyError, TypeError) as e:
        return False, {"field": "prev_record", "why": str(e)}
    try:
        vals = sorted(SR.canon_addr(v) for v in validators)
    except ValueError:
        vals = None
    if vals != hd["validators"]:
        return False, {"field": "validators"}
    try:
        SR.check_theta(hd, theta)
    except ValueError as e:
        return False, {"field": "theta", "why": str(e)}
    if not isinstance(close_body, dict) or close_body.get("header_sha") != SR.header_sha(hd):
        return False, {"field": "header_sha"}
    status = close_body.get("status")
    fields = {"commit": BODY_FIELDS, "void": VOID_FIELDS}.get(status)
    if fields is None:
        return False, {"field": "status"}
    extra = sorted(set(close_body) - set(fields))
    if extra:
        return False, {"field": "unknown_fields", "keys": extra}
    inc = close_body.get("included", [])
    if status == "commit":
        seats = [e.get("seat") for e in inc]
        if len(set(seats)) != len(seats) or seats != sorted(seats) or any(not 1 <= s <= hd["k"] for s in seats):
            return False, {"field": "included_seats"}
        need = -(-hd["q_min_ppm"] * hd["k"] // 1_000_000)
        if len(inc) < need:
            return False, {"field": "quorum"}
        for e in inc:
            d = leaves.get(e.get("leaf_sha"))
            if d is None or SR.leaf_sha(d) != e["leaf_sha"]:
                return False, {"field": "leaf_missing_or_sha", "seat": e["seat"]}
            if e.get("band") != "pass":
                return False, {"field": "band_status", "seat": e["seat"]}
            rep = leaves.get(e.get("replica_sha"))
            if e.get("tier") == "exact":            # same determinism class: bit-identical leaf AND after-state
                if rep is None or e.get("replica_sha") != e["leaf_sha"] \
                        or e.get("replica_after_sha") != e.get("state_after_sha"):
                    return False, {"field": "exact_recheck", "seat": e["seat"]}
            elif e.get("tier") != "screen" or rep is None or not band_check(
                    d, rep, scale_exp=hd["scale_exp"], elem_clip_exp=hd["elem_clip_exp"], param_spec=hd["param_spec"],
                    **hd["band"])[0]:
                return False, {"field": "band_recheck", "seat": e["seat"]}
            # review fix 2026-11-30: an exact seat's screener pass is re-checked, and "verified" needs both
            if e.get("screen_band") == "pass":
                scr = leaves.get(e.get("screen_sha"))
                if e.get("tier") != "exact" or scr is None or not band_check(
                        d, scr, scale_exp=hd["scale_exp"], elem_clip_exp=hd["elem_clip_exp"],
                        param_spec=hd["param_spec"], **hd["band"])[0]:
                    return False, {"field": "screen_recheck", "seat": e["seat"]}
            elif e.get("screen_band") not in ("none", "absent"):
                return False, {"field": "screen_band", "seat": e["seat"]}
            if e.get("verified") is not False and not (e.get("verified") is True and e.get("tier") == "exact"
                                                       and e.get("screen_band") == "pass"):
                return False, {"field": "verified_claim", "seat": e["seat"]}
    rset, why = _frozen_receipts(close_body, hd, receipts)
    if rset is None:
        return False, why
    try:
        st, want = SR.derive_close(hd, prev_record, commits, reveals, rset, leaves, blobs, theta, fanin=fanin,
                                   anchor=anchor)
    except SR.MissingObject as e:
        return False, {"field": "missing_object", "why": str(e)}
    if st != status:
        return False, {"field": "void" if st == "void" else "status", "why": want.get("reason", st)}
    for f in fields:
        if f == "included":
            if len(want["included"]) != len(inc):
                return False, {"field": "included"}
            for a, b in zip(want["included"], inc):
                if a != b:
                    return False, {"field": "included", "seat": a["seat"],
                                   "keys": sorted(k for k in set(a) | set(b) if a.get(k) != b.get(k))}
        elif want.get(f) != close_body.get(f):
            return False, {"field": f, "want": want.get(f), "got": close_body.get(f)}
    return True, SR._seal(want)


OUTCOME_FIELDS = ("status", "included", "dropped", "faults", "refused", "tau", "clipped", "count", "aggregate_sha",
                  "state_updates", "unverified", "theta_next_root", "leaf_root")


def close_outcome(body):
    """Everything a close DECIDES (status, included seats, faults, ledger updates, theta_next, ...): every field but
    the frozen receipt set (receipt_ids / receipt_root) and the void's free-text reason."""
    return SR.canonical({f: body.get(f) for f in OUTCOME_FIELDS})


def canonical_close(a, b):
    """Given two Verified closes for the SAME header, return (canonical, flag). Round 4 (finding 1):
      * OUTCOME-EQUAL closes (close_outcome identical: they differ only in which receipts were frozen) are
        interchangeable: the canonical one is the LOWEST BODY HASH and the flag is None. Neither closer is flagged,
        so freezing receipts more or less earns or costs nothing (and nothing random depends on it any more).
      * different outcomes, one frozen set strictly containing the other: the LARGER set wins, flag "superseded"
        (the smaller close omitted receipts that change the outcome);
      * different outcomes, incomparable sets: "equivocation" (each omitted outcome-changing receipts the other
        holds; adjudicated in slice 2's challenge window); the larger set wins, ties by lowest body hash.
    Both must be Verified (rederive) closes for one header, else TypeError / ValueError."""
    SR._need_verified(a)
    SR._need_verified(b)
    if a.header_sha != b.header_sha:
        raise ValueError("closes are for different headers")
    if a.body_sha == b.body_sha:
        return a, None
    ba, bb = a.body, b.body
    if close_outcome(ba) == close_outcome(bb):
        return min((a, b), key=lambda v: v.body_sha), None
    sa, sb = set(ba["receipt_ids"]), set(bb["receipt_ids"])
    best = min((a, b), key=lambda v: (-len(v.body["receipt_ids"]), v.body_sha))
    if sa < sb or sb < sa:
        return best, "superseded"
    return best, "equivocation"


class Advisory:
    """EVIDENCE, never a verdict (round 3, finding 7). Receipt times are the validators' own claims and are not
    anchored, so one validator can back-date a receipt after the close and make an honest closer look censoring.
    close_omits_receipt therefore returns this advisory object: it is not a Verified close, it is not a fault entry
    of any close body, and nothing in this slice accepts it as grounds for a fault or slashing (share_lines,
    next_record, payable and the canary functions refuse it). Slashing on omitted receipts needs anchored receipt
    times (a later slice)."""
    __slots__ = ("kind", "header_sha", "receipt_ids", "reason")
    advisory = True

    def __init__(self, kind, header_sha, receipt_ids, reason):
        object.__setattr__(self, "kind", str(kind))
        object.__setattr__(self, "header_sha", str(header_sha))
        object.__setattr__(self, "receipt_ids", tuple(receipt_ids))
        object.__setattr__(self, "reason", str(reason))

    def __setattr__(self, k, v):
        raise AttributeError("Advisory is immutable")

    def __repr__(self):
        return "Advisory(%s, %s, %d receipts)" % (self.kind, self.reason, len(self.receipt_ids))


def close_omits_receipt(close_body, header, receipt, *, prev_record, anchor, commits, reveals, receipts, leaves,
                        blobs, theta):
    """ADVISORY evidence that a close froze a CENSORED receipt set: an Advisory iff `receipt` (one receipt or a list)
    is valid for this round with t <= D3 + receipt_grace, absent from the body's receipt_ids, and re-deriving from the
    frozen set PLUS it changes the close (any field but the receipt set itself); else None. Never a slashing verdict:
    receipt times are the validator's own claim, so a receipt signed AFTER the close with an earlier t (back-dating,
    even by a single validator) is not distinguishable here from an omitted one. Anchoring is a later slice."""
    hd = header
    omitted = list(receipt) if isinstance(receipt, (list, tuple)) else [receipt]
    frozen = set(close_body.get("receipt_ids", []))
    if not omitted or any(SR.receipt_problem(hd, rc) is not None or SR.receipt_id(rc) in frozen for rc in omitted):
        return None
    rset, why = _frozen_receipts(close_body, hd, receipts)
    if rset is None:
        return None
    ids = sorted(SR.receipt_id(rc) for rc in omitted)
    # round 4: the canonical set drops a minority's receipts, so re-derive from the record's valid receipts plus the
    # omitted ones (the frozen set is a subset of them), then canonicalise as always
    pool = [rc for rc in receipts if SR.receipt_problem(hd, rc) is None] + omitted
    try:
        st, want = SR.derive_close(hd, prev_record, commits, reveals, pool, leaves, blobs, theta, anchor=anchor)
    except SR.MissingObject:
        return Advisory("close_omits_receipt", SR.header_sha(hd), ids, "record_incomplete")
    if st != close_body.get("status"):
        return Advisory("close_omits_receipt", SR.header_sha(hd), ids, "status_changes")
    keys = [f for f in (BODY_FIELDS if st == "commit" else VOID_FIELDS) if f not in ("receipt_ids", "receipt_root")]
    if any(want.get(f) != close_body.get(f) for f in keys):
        return Advisory("close_omits_receipt", SR.header_sha(hd), ids, "close_changes")
    return None


def close_wrongly_void(close_body, header, receipts, *, prev_record, anchor, commits, reveals, leaves, blobs, theta):
    """ADVISORY evidence (round 4) that a VOID close is wrong: an Advisory iff `close_body` is a void and re-deriving
    from the presented `receipts` (each valid for this round, t <= D3 + grace) PLUS the void's frozen ones yields a
    COMMIT, i.e. receipts for a quorum of commits / reveals / bytes existed and the closer froze an empty or below-
    quorum set. Advisory like close_omits_receipt (receipt times are unanchored): never a fault entry or a penalty. A
    void states its reason in its body; canonical_close prefers the refuting commit (different outcome, larger set)."""
    hd = header
    if not isinstance(close_body, dict) or close_body.get("status") != "void" \
            or close_body.get("header_sha") != SR.header_sha(hd):
        return None
    frozen = set(close_body.get("receipt_ids") or [])
    pool = [rc for rc in receipts if SR.receipt_problem(hd, rc) is None]
    have = {SR.receipt_id(rc) for rc in pool}
    if not frozen <= have:
        return None                                    # the void's own frozen receipts must be presented too
    try:
        st, want = SR.derive_close(hd, prev_record, commits, reveals, pool, leaves, blobs, theta, anchor=anchor)
    except SR.MissingObject:
        return None
    if st != "commit":
        return None
    return Advisory("close_wrongly_void", SR.header_sha(hd), want["receipt_ids"], "quorum_receipts_refute_void")


def _accounted(close_body):
    ids = set()
    for e in close_body.get("included", []):
        ids.update([e.get("leaf_commit"), e.get("replica_commit"), e.get("screen_commit"), e.get("auditor_commit")])
        ids.update(x[2] for x in e.get("extra", []) if len(x) > 2)
        ids.update(e.get("seat_commits", []))          # every commit of an included seat (auditor, screener, spares)
    for d in close_body.get("dropped", []):
        ids.update(d.get("commits", []))
    for f in close_body.get("faults", []):
        ids.update(f.get("commits", []))
    for r in close_body.get("refused", []):
        ids.add(r.get("obj"))
    return ids


def check_censorship(close_body, header, commit, reveal, receipts):
    """Censorship proof a seat owner can show: its commit and reveal are well-formed, canonically signed, open each
    other, and are on time by validator receipts (commit receipted by a quorum by D1; reveal by a quorum in (D1, D3]
    and not before D1), yet the close body does not account for that commit's canonical id anywhere (included,
    dropped, faults, refused). A re-encoded copy of an accounted commit has the SAME id, so it proves nothing. True =
    the close is censoring. (A close that accounts for it with a false reason is caught by rederive instead.)"""
    hd = header
    ok, _ = SR.verify_commit(commit, hd)
    if not ok:
        return False
    if SR.opening_problem(reveal, commit, hd) is not None:
        return False
    idx = SR.receipt_index(hd, receipts)
    need, cid, rid = hd["receipt_min"], SR.obj_id(commit), SR.obj_id(reveal)
    if SR._n_in(idx, "commit", cid, None, hd["d_commit"]) < need:
        return False
    if SR._n_in(idx, "reveal", rid, None, hd["d_commit"]) >= need or \
            SR._n_in(idx, "reveal", rid, None, hd["d_close"]) < need:
        return False
    return close_body.get("header_sha") == SR.header_sha(hd) and cid not in _accounted(close_body)


SR._install_gate(globals(), __name__)
