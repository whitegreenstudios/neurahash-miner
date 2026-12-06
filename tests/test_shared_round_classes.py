"""Determinism classes (2026-11-30) for neura_l1.shared_round (slice 1, CPU-only, default off).

Experiment E0 showed a GLM seat recomputes BIT-EXACTLY on the same GPU but drifts across GPU models (5090 vs 4060:
leaf cosine 0.994, rel L2 10.9 %, no valid per-element optimizer-state band). So a seat is checked by EXACT recompute
inside its determinism class; a cross-class replica is only a gross-error SCREEN (E0 band) that can drop a seat but
never faults anyone or certifies honesty; the per-element after-state band is retired. In this numpy fixture a
recompute on the SAME (true) GPU as its holder runs in fp32 like the holder (bit-identical), on another GPU with bf16
matmul inputs (F.build_round `true_gpu`).

REVIEW FIXES (2026-11-30, tests/test_shared_round_review5.py has the reviewer probes): an exact seat is VERIFIED only
with a passing cross-class screener and a verified start lineage; any in-class mismatch drops the seat (the auditor
only attributes evidence, never includes or faults); checkers are beacon-uniform draws of other operators; seats are
capped per class (ceil(K/2)) and per operator (1). Assertions changed here are listed in the security doc section
"Determinism classes - review fixes (2026-11-30)".
"""
from __future__ import annotations

import os
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault("NEURAHASH_SHARED_ROUND", "shadow")

from neura_l1 import shared_round as SR  # noqa: E402
from neura_l1 import shared_round_verify as V  # noqa: E402
import _shared_round_fixture as F  # noqa: E402

N = 12
N2 = 16           # two-class fleets: 8 + 8, so every exact seat also gets a cross-class screener
A, B = F.gpu_class("RTX 5090"), F.gpu_class("RTX 4060")
GEN_BAND = {"c_min_ppm": 990_000, "l_max_ppm": 150_000, "ppm_max": 50_000, "elem_atol_exp": 10}   # fresh-init screen


def _all(cls):
    return {m: cls for m in F.miner_addrs(N)}


def _seat(r, role, seat):
    return r["by_role"][role][seat][0]


def _who(r, role, seat):
    return [m for m, (ro, s) in r["roles"].items() if ro == role and s == seat][0]


def _faults(body, kind, **match):
    return [f for f in body["faults"] if f["kind"] == kind and all(f.get(k) == v for k, v in match.items())]


def _paid(ver):
    return {ln["miner"]: ln for ln in SR.share_lines(ver, V.spot_results(ver), 10 ** 9)}


def _two(n=N2):
    return {m: (A if i < n // 2 else B) for i, m in enumerate(F.miner_addrs(n))}


def _chk(r):
    return SR.seat_checkers(r["header"], r["roles"])


def _dropped(body, seat):
    return [d["reason"] for d in body["dropped"] if d["seat"] == seat]


def _recommit(r, m, leaf):
    """Replace miner m's commit + reveal with ones for `leaf` (same start / after / for_holder); returns close kwargs."""
    hd = r["header"]
    role, seat = r["roles"][m]
    old = [c for c in r["commits"] if c["signer"] == m][0]
    salt = F.salt_for(hd, seat, m)
    b = old["body"]
    c = SR.make_commit(r["accts"][m], hd, seat, role, leaf, b["rows"], b["start_state_sha"], salt,
                       b["state_after_sha"], b["for_holder"])
    rv = SR.make_reveal(r["accts"][m], hd, c, leaf, salt)
    commits = [x for x in r["commits"] if x["signer"] != m] + [c]
    reveals = [x for x in r["reveals"] if x["signer"] != m] + [rv]
    leaves = dict(r["leaves"], **{SR.leaf_sha(leaf): leaf})
    return dict(commits=commits, reveals=reveals, leaves=leaves, receipts=F.record(r, commits=commits, reveals=reveals))


@pytest.fixture(scope="module")
def same():
    """All 12 miners registered in ONE class (and truly on that GPU). Review fix: at most ceil(K/2) = 2 seats per
    class, and no cross-class miner exists, so both seats are exact but screen-less (included UNVERIFIED)."""
    return F.build_round(k=4, n_miners=N, campaign="cls-same", classes=_all(A), max_screen_seats=1)


@pytest.fixture(scope="module")
def two():
    """16 miners, 8 in A and 8 in B: four exact seats (2 per class), each with a cross-class screener."""
    return F.build_round(k=4, n_miners=N2, campaign="cls-two", classes=_two(), max_screen_seats=1)


@pytest.fixture(scope="module")
def top():
    """The top-ranked miner of campaign cls-single, round 1 (ranks depend only on the beacon, not on classes)."""
    return _who(F.build_round(k=4, n_miners=N2, campaign="cls-single"), "contributor", 1)


# ------------------------------------------------------------------------------------------------ exact tier
def test_same_class_pair_identical_leaf_and_state_is_exact_pass_and_paid(two, same):
    hd = two["header"]
    assert set(SR.seat_tiers(hd, two["roles"]).values()) == {"exact"}
    for s in range(1, 5):
        c, r = _who(two, "contributor", s), _chk(two)[s]["replica"]
        assert hd["det_classes"][c] == hd["det_classes"][r] and hd["operators"][c] != hd["operators"][r]
        cl = _seat(two, "contributor", s)[1]
        rl = [x for x in two["by_role"]["replica"][s] if x[0] == r][0][1]
        assert cl is not rl and SR.leaf_sha(cl) == SR.leaf_sha(rl)
    st, body = F.close(two)
    ver = F.verified(two, body)
    assert st == "commit" and [e["seat"] for e in body["included"]] == [1, 2, 3, 4]
    assert all(e["tier"] == "exact" and e["band"] == "pass" and e["replica_sha"] == e["leaf_sha"]
               and e["replica_after_sha"] == e["state_after_sha"] and e["verified"] is True
               for e in body["included"])
    paid = _paid(ver)
    for e in body["included"]:
        assert paid[e["leaf_signer"]]["tiers"] == ["exact"] and e["replica_signer"] in paid
    assert len(body["state_updates"]) == 4 and body["unverified"] == []
    rec = SR.next_record(two["prev"], hd, ver, two["anchor"])
    assert rec["unverified"] == [] and not rec["faults"]
    # CHANGED (review fix, item 1): a one-class fleet has no screener: its exact seats are included UNVERIFIED
    st, b1 = F.close(same)
    assert st == "commit" and len(b1["included"]) == 2
    assert all(e["tier"] == "exact" and not e["verified"] for e in b1["included"])
    assert set(b1["unverified"]) == {e["leaf_signer"] for e in b1["included"]}


def test_same_class_one_differing_byte_drops_seat_with_evidence_no_penalty(two):
    """A one-bit leaf difference on an exact seat is seat_mismatch EVIDENCE naming both, the seat is dropped, nobody
    is faulted (no mismatch_fault) and nothing enters the ledger for that holder."""
    s = next(x for x, c in _chk(two).items() if not c["auditor"])
    h = _who(two, "contributor", s)
    r = F.build_round(k=4, n_miners=N2, campaign="cls-two", classes=_two(), max_screen_seats=1, perturb={h})
    st, body = F.close(r)
    ver = F.verified(r, body)
    assert st == "commit" and s not in [e["seat"] for e in body["included"]]
    assert _dropped(body, s) == ["seat_mismatch"]
    ev = _faults(body, "seat_mismatch", seat=s, leaf_signer=h, replica_signer=_chk(r)[s]["replica"])
    assert ev and ev[0]["leaf_sha"] != ev[0]["replica_sha"] and ev[0]["leaf_after_sha"] == ev[0]["replica_after_sha"]
    assert ev[0]["auditor_agrees"] == "none"
    assert not _faults(body, "mismatch_fault") and SR.FAULTS_ARE_SHADOW_ONLY is True
    assert h not in _paid(ver) and h not in [u[0] for u in body["state_updates"]]
    assert len(body["included"]) == 3                                   # reachability: the other seats are unharmed


def test_in_class_mismatch_always_drops_and_the_auditor_only_attributes(two):
    """CHANGED (review fix, item 3; was test_two_of_three_in_class_resolution_faults_the_odd_one): on an audited
    seat a differing REPLICA no longer gets mismatch_fault with the seat included against the auditor, and a differing
    HOLDER no longer gets mismatch_fault: ANY in-class mismatch drops the seat; the auditor's recompute is recorded
    as evidence (auditor_agrees = holder / replica / neither); no fault, nobody paid for that seat."""
    s = next(x for x, c in _chk(two).items() if c["auditor"])
    c = _chk(two)[s]
    hol, rep, aud = c["contributor"], c["replica"], c["auditor"]
    for pert, agree in (({rep}, "holder"), ({hol}, "replica"), ({rep, aud}, "replica")):
        r = F.build_round(k=4, n_miners=N2, campaign="cls-two", classes=_two(), max_screen_seats=1, perturb=pert)
        st, body = F.close(r)
        ver = F.verified(r, body)
        assert _dropped(body, s) == ["seat_mismatch"], pert
        ev = _faults(body, "seat_mismatch", seat=s)[0]
        assert ev["auditor_signer"] == aud and ev["auditor_agrees"] == agree, pert
        assert not _faults(body, "mismatch_fault") and not [f for f in body["faults"] if f["kind"] != "seat_mismatch"]
        paid = _paid(ver)
        assert hol not in paid and rep not in paid and aud not in paid
    r3 = F.build_round(k=4, n_miners=N2, campaign="cls-two", classes=_two(), max_screen_seats=1,
                       perturb={rep, aud}, true_gpu={aud: "other-gpu"})      # all three different: "neither"
    st, b3 = F.close(r3)
    assert _dropped(b3, s) == ["seat_mismatch"]
    assert _faults(b3, "seat_mismatch", seat=s)[0]["auditor_agrees"] == "neither" and not _faults(b3, "mismatch_fault")


# ------------------------------------------------------------------------------------------------ screen tier
def _single_round(top, **kw):
    cls = {m: c for m, c in _two().items() if m != top}                # `top` stays undeclared: a singleton class
    return F.build_round(k=4, n_miners=N2, campaign="cls-single", classes=cls, max_screen_seats=1, **kw)


def test_singleton_seat_is_screen_tier_included_and_unverified(top):
    r = _single_round(top)
    hd = r["header"]
    tiers = SR.seat_tiers(hd, r["roles"])
    assert r["roles"][top] == ("contributor", 1) and tiers == {1: "screen", 2: "exact", 3: "exact", 4: "exact"}
    assert _chk(r)[1]["replica"] is None and _chk(r)[1]["screen"] == _who(r, "replica", 1)
    assert hd["det_classes"][top] == SR.undeclared_class(top) != hd["det_classes"][_who(r, "replica", 1)]
    st, body = F.close(r)
    ver = F.verified(r, body)
    e1 = [e for e in body["included"] if e["seat"] == 1][0]
    assert st == "commit" and e1["tier"] == "screen" and e1["band"] == "pass" and e1["replica_sha"] != e1["leaf_sha"]
    assert body["unverified"] == [top]
    assert _paid(ver)[top]["tiers"] == ["screen"]
    rec = SR.next_record(r["prev"], hd, ver, r["anchor"])
    assert rec["unverified"] == [top] and rec["states"][top][0] == e1["state_after_sha"]


def test_screen_failure_drops_the_seat_and_is_never_a_fault(top):
    r = _single_round(top)
    rep = _who(r, "replica", 1)
    junk = {k: SR.fp32_to_bf16(SR.bf16_to_fp32(v) * 0.5) for k, v in _seat(r, "replica", 1)[1].items()}
    st, body = F.close(r, **_recommit(r, rep, junk))
    ver = F.verified(r, body, **_recommit(r, rep, junk))
    assert st == "commit" and _dropped(body, 1) == ["band_fail"]
    assert not [f for f in body["faults"] if f.get("seat") == 1]
    assert top not in _paid(ver) and rep not in _paid(ver) and body["unverified"] == []
    rec = SR.next_record(r["prev"], r["header"], ver, r["anchor"])
    assert not [f for f in rec["faults"] if f[1] in (top, rep)] and top not in rec["unverified"]


def test_screen_weight_ppm_scales_screen_pay(top):
    """CHANGED (review fix, item 7): screen_weight_ppm scales the CONTRIBUTOR of an unverified seat only; its screen
    replica earns the full replica weight (was: the whole screen seat, replica included, was scaled)."""
    r = _single_round(top, screen_weight_ppm=250_000)
    st, body = F.close(r)
    ver = F.verified(r, body)
    paid = _paid(ver)
    vx = [e for e in body["included"] if e["verified"]][0]
    sc = [e for e in body["included"] if e["seat"] == 1][0]
    assert body["screen_weight_ppm"] == 250_000
    assert paid[top]["units"] * 4 == paid[vx["leaf_signer"]]["units"] and paid[top]["unverified"] is True
    assert paid[sc["replica_signer"]]["units"] == paid[vx["replica_signer"]]["units"]
    assert sum(ln["amount_nano"] for ln in paid.values()) == 10 ** 9
    for bad in (-1, 1_000_001, 0.5, True):
        with pytest.raises(ValueError):
            SR.check_params(dict(F.params(r["theta"]), screen_weight_ppm=bad))


def test_max_screen_seats_is_respected():
    """CHANGED (review fix, item 4): max_screen_seats bounds screen seats only when the round has an exact seat; a
    fleet of singleton classes (every miner undeclared) fills all K seats as screen seats for every cap (was: cap 0
    or 1 left the round short / void)."""
    hd_roles = []
    for cap in (0, 1, 2, 8):
        r = F.build_round(k=4, n_miners=N, campaign="cls-cap", max_screen_seats=cap)  # every miner undeclared
        roles = r["roles"]
        assert sum(1 for ro, _ in roles.values() if ro == "contributor") == 4, cap
        assert sum(1 for ro, _ in roles.values() if ro == "replica") == 4
        assert set(SR.seat_tiers(r["header"], roles).values()) == {"screen"}
        st, body = F.close(r)
        assert st == "commit" and len(body["included"]) == 4 and not any(e["verified"] for e in body["included"])
        hd_roles.append(roles)
    assert len(set(map(lambda x: tuple(sorted(x.items())), hd_roles))) == 1      # the cap is irrelevant here
    cls = {m: A for m in F.miner_addrs(N2)[:8]}                                  # with an exact class the cap binds
    for cap in (0, 1, 2):
        r = F.build_round(k=4, n_miners=N2, campaign="cls-cap2", classes=cls, max_screen_seats=cap)
        tiers = SR.seat_tiers(r["header"], r["roles"])
        assert "exact" in tiers.values() and sum(1 for v in tiers.values() if v == "screen") <= cap
    with pytest.raises(ValueError):
        F.params(F.task().warm_start()[0], max_screen_seats=SR.K_MAX + 1)


# ------------------------------------------------------------------------------------------------ class binding
def test_commit_det_class_differing_from_registry_is_refused(same):
    hd, m = same["header"], _who(same, "contributor", 1)
    _, d, c, rv, salt, _, _ = _seat(same, "contributor", 1)
    b = c["body"]
    for wrong in (B, SR.undeclared_class(m)):
        bad = SR.make_commit(same["accts"][m], hd, 1, "contributor", d, b["rows"], b["start_state_sha"], salt,
                             b["state_after_sha"], det_class=wrong)
        assert SR.verify_commit(bad, hd, same["roles"]) == (False, "det_class_mismatch")
        bad_rv = SR.make_reveal(same["accts"][m], hd, bad, d, salt)
        commits = [x for x in same["commits"] if x is not c] + [bad]
        reveals = [x for x in same["reveals"] if x is not rv] + [bad_rv]
        st, body = F.close(same, commits=commits, reveals=reveals,
                           receipts=F.record(same, commits=commits, reveals=reveals))
        assert {"obj": SR.obj_id(bad), "signer": m, "reason": "det_class_mismatch"} in body["refused"]
        assert all(e["leaf_signer"] != m for e in body.get("included", []))       # CHANGED: a spare may hold it
    assert SR.verify_commit(c, hd, same["roles"]) == (True, "ok")           # reachability
    # the header's classes are bound to the anchor: a header claiming another class map is refused
    with pytest.raises(ValueError):
        SR.check_anchor_binding(dict(hd, det_classes=dict(hd["det_classes"], **{m: B})), same["anchor"])
    with pytest.raises(ValueError):
        SR.check_anchor(dict(same["anchor"], classes=dict(same["anchor"]["classes"], **{m: "zz"})))
    with pytest.raises(ValueError):                                     # review fix (item 6): no free class hex
        SR.check_anchor(dict(same["anchor"], classes=dict(same["anchor"]["classes"], **{m: "ee" * 32})))
    with pytest.raises(ValueError):
        SR.make_anchor("cls-same", 1, "aa" * 32, "bb" * 32, F.miner_addrs(4), {F.miner_addrs(5)[4]: A})


def test_replica_assignment_prefers_same_class_deterministically_and_rederive_agrees():
    """CHANGED (review fix, items 1 and 5): the in-class replica is a beacon-uniform draw among class-mates of ANOTHER
    operator (was: the best-ranked unplaced class-mate); "replica == best-ranked class-mate" is replaced by: same
    class, another operator, reproducible from _draw; every seat's screener is of another class and operator."""
    ms = F.miner_addrs(N2)
    cls = {m: (A if i % 2 else B) for i, m in enumerate(ms)}
    r = F.build_round(k=4, n_miners=N2, campaign="cls-mixed", classes=cls, max_screen_seats=1)
    hd, roles = r["header"], r["roles"]
    assert SR.assign_roles(hd["beacon"], hd, r["miners"]) == roles               # deterministic
    for s in range(1, 5):
        c, rep = _who(r, "contributor", s), _chk(r)[s]["replica"]
        assert cls[c] == cls[rep] and hd["operators"][c] != hd["operators"][rep]
        scr = _chk(r)[s]["screen"]
        assert scr and cls[scr] != cls[c] and hd["operators"][scr] not in (hd["operators"][c], hd["operators"][rep])
    ranked = sorted(r["miners"], key=lambda m: SR._rank(hd, m))
    c1 = _who(r, "contributor", 1)
    assert _chk(r)[1]["replica"] == SR._draw(hd, "replica", c1, [x for x in ranked if x != c1 and cls[x] == cls[c1]])
    assert set(SR.seat_tiers(hd, roles).values()) == {"exact"}
    st, body = F.close(r)
    ok, ver = F.rederive(r, body)
    assert st == "commit" and ok and ver.body == body and len(body["included"]) == 4
    # a forged body that claims a seat as screen, or verified without its screener, never re-derives
    forged = dict(body, included=[dict(body["included"][0], tier="screen")] + body["included"][1:])
    assert not F.rederive(r, forged)[0]
    forged2 = dict(body, included=[dict(body["included"][0], screen_band="none")] + body["included"][1:])
    assert not F.rederive(r, forged2)[0]
    # the same miners, all undeclared: every seat would be screen; the class map, not the ranks, changed the pairing
    r0 = F.build_round(k=4, n_miners=N2, campaign="cls-mixed")
    assert r0["header"]["beacon"] == hd["beacon"] and set(SR.seat_tiers(r0["header"], r0["roles"]).values()) == {"screen"}


def test_a_lying_class_claim_drops_the_seat_and_faults_nobody(two):
    """CHANGED (review fix, item 3; was test_a_lying_class_claim_only_hurts_the_declarer): two miners register their
    class but truly run another GPU (liar 1 = an audited seat's in-class replica, liar 2 = another seat's holder).
    Both seats are DROPPED (seat_mismatch evidence; was: liar 1's seat included against the auditor and both liars
    got mismatch_fault). Nobody is faulted, the liars are not paid, the other seats are unharmed. The cost: the honest
    holder paired with liar 1 loses that seat too (two-of-three can no longer include)."""
    ch = _chk(two)
    s1 = next(x for x, c in ch.items() if c["auditor"])
    s2 = next(x for x in sorted(ch) if x != s1)
    liar1, liar2 = ch[s1]["replica"], ch[s2]["contributor"]
    r = F.build_round(k=4, n_miners=N2, campaign="cls-two", classes=_two(), max_screen_seats=1,
                      true_gpu={liar1: "RTX 3060", liar2: "RTX 3060"})
    st, body = F.close(r)
    ver = F.verified(r, body)
    assert not _faults(body, "mismatch_fault") and {f["kind"] for f in body["faults"]} <= {"seat_mismatch"}
    assert _faults(body, "seat_mismatch", seat=s1)[0]["auditor_agrees"] == "holder"
    paid = _paid(ver)
    assert liar1 not in paid and liar2 not in paid
    inc = [e["seat"] for e in body["included"]]
    assert s1 not in inc and s2 not in inc and len(inc) == 2


# ------------------------------------------------------------------------------------------------ chained + gating
def test_chained_rounds_with_two_classes():
    """From the pinned GENESIS over 4 rounds with two GPU classes and one undeclared miner (screen seats possible);
    every close re-derives, the ledger and the unverified set chain, check_chain walks every record."""
    k, camp = 4, "cls-chain"
    th, _ = F.task().warm_start()
    ms = F.miner_addrs(N)
    cls = {m: (A if i < 6 else B) for i, m in enumerate(ms) if i != 11}      # miner 11 undeclared
    prm = F.params(th, k=k, band=GEN_BAND, max_screen_seats=1)
    cfg, prev, pin = F.genesis(camp, th, ms, prm)
    stub = SR.StubAnchor(camp, ms, classes=cls)
    states, chain, anchors, tiers_seen, statuses, verified_seen = {}, [prev], [], set(), [], False
    for r in range(1, 5):
        rnd_ = F.build_round(k=k, n_miners=N, r=r, prev=prev, theta=th, miner_states=states, campaign=camp,
                             band=GEN_BAND, max_screen_seats=1, anchor=stub.anchor(r), classes=cls)
        st, body = F.close(rnd_)
        ver = F.verified(rnd_, body)
        tiers_seen |= {e["tier"] for e in body.get("included", [])}
        verified_seen |= any(e["verified"] for e in body.get("included", []))
        for e in body.get("included", []):       # item 2: an update from an unverified start stays unverified
            if e["leaf_signer"] in prev["unverified"] and e["start_state_sha"] != rnd_["header"]["init_state_sha"]:
                assert not e["verified"]
        prev, states, th = F.advance(rnd_, body, ver, states, th)
        assert set(prev["unverified"]) <= set(prev["states"])
        statuses.append(st)
        chain.append(prev)
        anchors.append(stub.anchor(r))
    assert SR.check_chain(chain, cfg, pin, anchors)
    assert statuses.count("commit") >= 3 and "exact" in tiers_seen
    assert verified_seen, "some exact seat was verified (screened, verified start)"
    assert max(t for _, t in prev["states"].values()) >= 10                 # someone held a seat twice: t = 2H


def test_new_public_functions_are_flag_gated(monkeypatch):
    fp = F.fingerprint("RTX 5090")
    hd = F.build_round(k=4, n_miners=8, n_agg=0, campaign="cls-gate")
    names = ("det_fingerprint", "check_det_fingerprint", "det_class", "undeclared_class", "round_classes",
             "seat_tiers")
    for n in names:
        assert getattr(getattr(SR, n), "__shared_round_gated__", False), n
    assert SR.det_class(fp) == A and SR.det_class(F.fingerprint("RTX 5090")) == A           # reachability
    assert SR.det_class(F.fingerprint("RTX 5090", determinism_flags={"bf16_reduced_precision_reduction": "1"})) != A
    with pytest.raises(ValueError):
        SR.det_fingerprint(**dict(fp, determinism_flags={"deterministic_algorithms": "1"}))  # the bf16 flag is required
    with pytest.raises(ValueError):
        SR.check_det_fingerprint(dict(fp, extra="x"))
    monkeypatch.delenv(SR.MODE_ENV, raising=False)
    calls = {"det_fingerprint": lambda: SR.det_fingerprint(**fp), "check_det_fingerprint": lambda: SR.check_det_fingerprint(fp),
             "det_class": lambda: SR.det_class(fp), "undeclared_class": lambda: SR.undeclared_class(F.addr(0)),
             "round_classes": lambda: SR.round_classes(hd["anchor"], hd["header"]["validators"]),
             "seat_tiers": lambda: SR.seat_tiers(hd["header"], hd["roles"])}
    for n in names:
        with pytest.raises(SR.SharedRoundOff):
            calls[n]()
