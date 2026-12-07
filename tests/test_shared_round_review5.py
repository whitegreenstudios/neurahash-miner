"""Determinism classes - REVIEW FIXES (2026-11-30) for neura_l1.shared_round (slice 1, CPU-only, default off).

A fresh review of c0eaabd broke the class design: det_class is SELF-DECLARED and the in-class replica was the
best-ranked class-mate, so Sybil identities picked their own checker (an exact pair certified itself), two
colluders out-voted an honest holder 2-of-3, and an unverified (screen) state was laundered to verified by one exact
round. Each reviewer probe is a regression test here: its docstring quotes the c0eaabd outcome, the test asserts it is
blocked now. The fixes (decided by the main session; security doc "Determinism classes - review fixes"):
  1 exact never self-certifies: operator ids + stake in the registry, min_class_operators, beacon-uniform draws,
    a cross-class screener on every exact seat, per-class / per-operator seat caps;
  2 unverified follows lineage (sticky; pay and merge read it);
  3 any in-class mismatch drops the seat; the auditor only attributes evidence;
  4 a round without exact seats fills screen seats up to K; seat_feasibility / genesis refusal;
  5 the screen replica is a uniform draw among other classes AND other operators;
  6 canonical fingerprints, class ids recomputable from the anchor;
  7 replicas / screeners paid in full, screen_weight on the unverified CONTRIBUTOR only, auditor_weight.
"""
from __future__ import annotations

import collections
import os
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
os.environ.setdefault("NEURAHASH_SHARED_ROUND", "shadow")

from neura_l1 import shared_round as SR  # noqa: E402
from neura_l1 import shared_round_verify as V  # noqa: E402
import _shared_round_fixture as F  # noqa: E402
import test_shared_round_round3 as R3  # noqa: E402

A, B = F.gpu_class("RTX 5090"), F.gpu_class("RTX 4060")
X = F.gpu_class("attacker-private-gpu")          # a private class: a REAL fingerprint (free hex is refused now)


def _who(r, role, seat):
    return [m for m, (ro, s) in r["roles"].items() if ro == role and s == seat]


def _chk(r):
    return SR.seat_checkers(r["header"], r["roles"])


def _paid(ver):
    return {ln["miner"]: ln for ln in SR.share_lines(ver, V.spot_results(ver), 10 ** 9)}


def _faults(body, kind, **match):
    return [f for f in body["faults"] if f["kind"] == kind and all(f.get(k) == v for k, v in match.items())]


def _dropped(body, seat):
    return [d["reason"] for d in body["dropped"] if d["seat"] == seat]


def _inc(body, seat):
    return [e for e in body.get("included", []) if e["seat"] == seat]


def _recommit(r, ms_leaf):
    """Replace each miner's commit + reveal with ones for its given leaf (same start / after / for_holder)."""
    hd = r["header"]
    commits, reveals, leaves = list(r["commits"]), list(r["reveals"]), dict(r["leaves"])
    for m, leaf in ms_leaf.items():
        role, seat = r["roles"][m]
        old = [c for c in commits if c["signer"] == m][0]
        salt = F.salt_for(hd, seat, m)
        b = old["body"]
        c = SR.make_commit(r["accts"][m], hd, seat, role, leaf, b["rows"], b["start_state_sha"], salt,
                           b["state_after_sha"], b["for_holder"])
        rv = SR.make_reveal(r["accts"][m], hd, c, leaf, salt)
        commits = [x for x in commits if x["signer"] != m] + [c]
        reveals = [x for x in reveals if x["signer"] != m] + [rv]
        leaves[SR.leaf_sha(leaf)] = leaf
    return dict(commits=commits, reveals=reveals, leaves=leaves, receipts=F.record(r, commits=commits, reveals=reveals))


def _leaf_of(r, m):
    role, seat = r["roles"][m]
    return [x for x in r["by_role"][role][seat] if x[0] == m][0][1]


def _anti(leaf):
    return {n: (v ^ np.uint16(0x8000)).astype(np.uint16) for n, v in leaf.items()}    # the sign-flipped update


def _roles_only(camp, miners, classes=None, operators=None, stakes=None, r=1, **pkw):
    """(header, roles) of round r WITHOUT training anybody (assignment statistics)."""
    th = F.task().warm_start()[0]
    prm = F.params(th, **pkw)
    anc = SR.StubAnchor(camp, miners, classes=classes, operators=operators, stakes=stakes).anchor(r)
    prev = F.warm_record(camp, r - 1, miners, {}, prm, SR.theta_root(th))
    hd = SR.make_header(prev, prm, anc)
    return hd, SR.assign_roles(hd["beacon"], hd, SR.round_miners(anc, prm["validators"]))


def _two_class(n=16):
    ms = F.miner_addrs(n)
    return {m: (A if i < n // 2 else B) for i, m in enumerate(ms)}


def _round(camp, n=16, classes=None, operators=None, **kw):
    """A round on n miners with the given classes and operators (an explicit anchor carries both)."""
    ms = F.miner_addrs(n)
    anc = SR.StubAnchor(camp, ms, classes=classes, operators=operators).anchor(kw.pop("r", 1))
    return F.build_round(k=4, n_miners=n, campaign=camp, classes=classes, anchor=anc, max_screen_seats=1, **kw)


@pytest.fixture(scope="module")
def mixed():
    """16 miners, 8 in class A and 8 in class B, each its own operator: 4 exact seats (2 per class, the cap),
    every seat with a cross-class screener; honest."""
    return _round("rv5-mixed", classes=_two_class())


# ================================================================================================ reviewer probes
def test_p2_two_colluders_cannot_frame_an_honest_holder():
    """probe_func.py P2 on c0eaabd: the seat's replica and auditor (two colluders, both in-class) commit the same
    perturbed leaf; c0eaabd printed "P2 ... honest holder faulted=True ... holder paid=False": 2-of-3 put a
    mismatch_fault on the HONEST holder. Now (item 3) a mismatch DROPS the seat and nobody is faulted; the auditor's
    vote is only evidence (auditor_agrees = "replica")."""
    r0 = _round("rv5-p2", classes=_two_class())
    seat = next(s for s, c in _chk(r0).items() if c["auditor"])
    c = _chk(r0)[seat]
    hol, rep, aud = c["contributor"], c["replica"], c["auditor"]
    r = _round("rv5-p2", classes=_two_class(), perturb={rep, aud})
    st, body = F.close(r)
    ver = F.verified(r, body)
    assert not _faults(body, "mismatch_fault") and not [f for f in body["faults"] if f.get("signer") == hol]
    assert _dropped(body, seat) == ["seat_mismatch"] and not _inc(body, seat)
    ev = _faults(body, "seat_mismatch", seat=seat)[0]
    assert ev["leaf_signer"] == hol and ev["replica_signer"] == rep and ev["auditor_signer"] == aud
    assert ev["auditor_agrees"] == "replica"
    rec = SR.next_record(r["prev"], r["header"], ver, r["anchor"])
    assert not [f for f in rec["faults"] if f[0] != "seat_mismatch"]          # evidence only, shadow
    assert rep not in _paid(ver) and aud not in _paid(ver)
    assert st == "commit" and len(body["included"]) == 3                       # reachability: other seats unharmed


def test_pa_auditor_assisted_inclusion_is_blocked():
    """probe_aud.py on c0eaabd: holder and auditor collude (same perturbed leaf) against an honest in-class replica;
    c0eaabd INCLUDED the tampered holder leaf (2-of-3), faulted the honest replica and paid both colluders. Now the
    seat is dropped, the honest replica is not faulted and the colluders are not paid."""
    r0 = _round("rv5-pa", classes=_two_class())
    seat = next(s for s, c in _chk(r0).items() if c["auditor"])
    c = _chk(r0)[seat]
    hol, rep, aud = c["contributor"], c["replica"], c["auditor"]
    r = _round("rv5-pa", classes=_two_class(), perturb={hol, aud})
    st, body = F.close(r)
    ver = F.verified(r, body)
    assert not _inc(body, seat) and _dropped(body, seat) == ["seat_mismatch"]
    assert _faults(body, "seat_mismatch", seat=seat)[0]["auditor_agrees"] == "holder"
    assert not _faults(body, "mismatch_fault") and not [f for f in body["faults"] if f.get("signer") == rep]
    paid = _paid(ver)
    assert hol not in paid and aud not in paid and rep not in paid


def _seated_attacker(attackers, honest_cls, att_cls, att_ops, prefix, need_screen=False):
    ms = F.miner_addrs(16)
    cls = dict(honest_cls)
    cls.update({m: att_cls for m in attackers})
    for i in range(200):
        camp = "%s-%d" % (prefix, i)
        hd, ro = _roles_only(camp, ms, classes=cls, operators=att_ops, k=4, max_screen_seats=1)
        ch = SR.seat_checkers(hd, ro)
        seated = [m for m in attackers if ro[m][0] == "contributor" and (ch[ro[m][1]]["screen"] or not need_screen)]
        if seated:
            return camp, cls, seated[0]
    raise AssertionError("no campaign seats an attacker")


def test_p3_private_sybil_pair_never_self_certifies():
    """probe_func.py P3 on c0eaabd: two Sybils registered a private class (free hex "aa" * 32), one held a seat and
    the other was its only class-mate, so it became the in-class replica: c0eaabd printed "P3 ... tier=exact
    included=True replica_is_sybil=True auditor=[] rederive=True paid holder=True paid sybil replica=True" for the
    sign-flipped ANTI-update. Now: free hex is refused (item 6); a 2-operator class is not exact-eligible (item 1), so
    the Sybil seat is screen tier with a cross-class, other-operator replica (item 5) that rejects the anti-update."""
    ms = F.miner_addrs(16)
    with pytest.raises(ValueError):
        SR.StubAnchor("rv5-p3", ms, classes={ms[14]: "aa" * 32, ms[15]: "aa" * 32}).anchor(1)
    honest = {m: (A if i < 8 else B) for i, m in enumerate(ms[:14])}
    camp, cls, h = _seated_attacker(ms[14:], honest, X, None, "rv5-p3")
    r = _round(camp, classes=cls)
    seat = r["roles"][h][1]
    c = _chk(r)[seat]
    assert c["replica"] is None and c["screen"] not in ms[14:]                  # screen tier, honest checker
    assert SR.seat_tiers(r["header"], r["roles"])[seat] == "screen" and X not in SR.exact_classes(r["header"], ms)
    other = ms[15] if h == ms[14] else ms[14]
    evil = _anti(_leaf_of(r, h))
    kw = _recommit(r, {h: evil})
    st, body = F.close(r, **kw)
    ok, ver = F.rederive(r, body, **kw)
    assert ok and not _inc(body, seat) and _dropped(body, seat) == ["band_fail"]
    assert h not in _paid(ver) and other not in _paid(ver)


def test_p3b_three_sybil_operators_are_caught_by_the_cross_class_screener():
    """P3 with THREE Sybils that self-declare three distinct operator ids (the stub cannot tell; slice 2's stake
    can): class X is exact-eligible, the Sybil seat's in-class replica is necessarily a Sybil and both commit the
    anti-update bit-identically. On c0eaabd an equal in-class pair was the whole check (included, paid). Now the
    seat's cross-class SCREENER (another class, another operator) fails the band: the seat is dropped, no fault."""
    ms = F.miner_addrs(16)
    honest = {m: (A if i < 7 else B) for i, m in enumerate(ms[:13])}
    att = ms[13:]
    camp, cls, h = _seated_attacker(att, honest, X, None, "rv5-p3b", need_screen=True)
    r = _round(camp, classes=cls)
    seat = r["roles"][h][1]
    c = _chk(r)[seat]
    assert X in SR.exact_classes(r["header"], ms) and c["replica"] in att and c["screen"] not in att
    evil = _anti(_leaf_of(r, h))
    kw = _recommit(r, {h: evil, c["replica"]: evil})
    st, body = F.close(r, **kw)
    ok, ver = F.rederive(r, body, **kw)
    assert ok and not _inc(body, seat) and _dropped(body, seat) == ["screen_fail"]
    assert not [f for f in body["faults"] if f.get("seat") == seat]
    assert h not in _paid(ver) and c["replica"] not in _paid(ver)
    # reachability: the HONEST attacker-class seat (no anti-update) passes the screen, verified
    st0, b0 = F.close(r)
    assert _inc(b0, seat) and _inc(b0, seat)[0]["verified"] is True
    # the same three Sybils under ONE operator id: never exact-eligible
    one_op = {m: "op:attacker" for m in att}
    hd, ro = _roles_only(camp, ms, classes=cls, operators=one_op, k=4, max_screen_seats=1)
    assert X not in SR.exact_classes(hd, ms)
    assert sum(1 for m in att if ro[m][0] == "contributor") <= 1                # one seat per operator


def test_p4_unverified_lineage_is_not_laundered_by_an_exact_round():
    """probe_func.py P4 on c0eaabd: round 1 (all undeclared: screen seats) put crafted after-states into the ledger
    marked unverified; round 2 put those miners on EXACT seats starting FROM the crafted state, and c0eaabd printed
    "P4 r1 crafted states in ledger=4 ... r2 exact seats started FROM the crafted state ... still_unverified False,
    paid True". Now (item 2) an update from an unverified start stays unverified, its contributor is paid at
    screen_weight_ppm and lineage_verified says so; a rejoin from the fresh init is verified."""
    th, warm = F.task().warm_start()
    cs = R3._crafted(th, t=10 + 5)
    csha = F.state_id(cs)
    n, camp, kw = 16, "rv5-p4", dict(screen_weight_ppm=250_000)
    ms = F.miner_addrs(n)
    r1 = F.build_round(k=4, n_miners=n, campaign=camp, **kw)
    holders = [m for m, (ro, s) in r1["roles"].items() if ro in ("contributor", "spare")]
    r1 = F.build_round(k=4, n_miners=n, campaign=camp, after_override={m: cs for m in holders}, **kw)
    st1, b1 = F.close(r1)
    v1 = F.verified(r1, b1)
    rec1 = SR.next_record(r1["prev"], r1["header"], v1, r1["anchor"])
    crafted = sorted(m for m, (s, t) in rec1["states"].items() if s == csha)
    assert st1 == "commit" and len(crafted) == 4 and set(crafted) <= set(rec1["unverified"])
    assert not any(SR.lineage_verified(rec1, m) for m in crafted)
    lv = r1["leaves"]
    fx = [SR.clip_fixed(SR.to_fixed(lv[x["leaf_sha"]]), int(b1["tau"]))[0] for x in b1["included"]]
    tree = SR.aggregate_tree(fx, r1["header"]["fanin"])
    th2 = SR.apply_aggregate(r1["theta"], tree["root_sum"], tree["count"])
    states = {m: (cs if rec1["states"][m][0] == csha else warm) for m in rec1["states"]}
    cls = _two_class(n)
    found = None
    for i in range(200):                      # an anchor seed where >= 2 crafted miners hold screened exact seats
        stub = SR.StubAnchor(camp, ms, classes=cls, seed="rv5-p4-%d" % i)
        hd2 = SR.make_header(rec1, r1["params"], stub.anchor(2))
        ch = SR.seat_checkers(hd2, SR.assign_roles(hd2["beacon"], hd2, SR.round_miners(stub.anchor(2),
                                                                                         hd2["validators"])))
        on = [c["contributor"] for c in ch.values() if c["contributor"] in crafted and c["replica"] and c["screen"]]
        if len(on) >= 2:
            found = stub
            break
    assert found, "no anchor seed seats two crafted miners on screened exact seats"
    stub = found
    r2 = F.build_round(k=4, n_miners=n, r=2, prev=rec1, theta=th2, miner_states=states, campaign=camp,
                       classes=cls, anchor=stub.anchor(2), **kw)
    st2, b2 = F.close(r2)
    v2 = F.verified(r2, b2)
    rec2 = SR.next_record(rec1, r2["header"], v2, stub.anchor(2))
    paid = _paid(v2)
    for m in on:
        e = [x for x in b2["included"] if x["leaf_signer"] == m][0]
        assert e["start_state_sha"] == csha and e["tier"] == "exact" and e["screen_band"] == "pass"
        assert e["verified"] is False and m in b2["unverified"] and m in rec2["unverified"]
        assert not SR.lineage_verified(rec2, m) and paid[m]["unverified"] is True
    vfd = [x for x in b2["included"] if x["verified"]]
    assert vfd, "reachability: an honest verified-start exact seat is verified"
    assert paid[vfd[0]["leaf_signer"]]["units"] == 4 * paid[on[0]]["units"]     # contributor at 250000 ppm
    assert SR.merge_lineage(v2) == "unverified"
    # rejoin: the crafted miner declares the fresh INIT instead: its update is verified and the flag clears
    m0 = on[0]
    r3 = F.build_round(k=4, n_miners=n, r=2, prev=rec1, theta=th2, miner_states=states, campaign=camp,
                       classes=cls, anchor=stub.anchor(2), start_override={m0: "init"}, **kw)
    st3, b3 = F.close(r3)
    v3 = F.verified(r3, b3)
    rec3 = SR.next_record(rec1, r3["header"], v3, stub.anchor(2))
    e = [x for x in b3["included"] if x["leaf_signer"] == m0]
    if e:                                     # holder_reset drops are possible; then the ledger resets to init
        assert e[0]["verified"] is True and SR.lineage_verified(rec3, m0)
    else:
        assert rec3["states"][m0][1] == 0 and SR.lineage_verified(rec3, m0)
    assert m0 not in rec3["unverified"]


# ================================================================================================ item 1 / 5 roles
def test_seat_caps_and_operator_distinct_checkers():
    """Per round: <= max_seats_per_class seats per class, <= 1 contributor seat per operator, and no checker
    (in-class replica, screener, auditor) shares the holder's operator; the screener is of another class; the auditor
    is a third distinct operator."""
    ms = F.miner_addrs(24)
    cls = {m: (A if i < 12 else B) for i, m in enumerate(ms)}
    ops = {m: "op%d" % (i // 3) for i, m in enumerate(ms)}         # 8 operators of 3 addresses each
    for t in range(40):
        hd, ro = _roles_only("rv5-caps-%d" % t, ms, classes=cls, operators=ops, k=8, max_screen_seats=1)
        ch = SR.seat_checkers(hd, ro)
        per_cls = collections.Counter(cls[c["contributor"]] for c in ch.values())
        assert max(per_cls.values()) <= hd["max_seats_per_class"] == 4
        con_ops = [ops[c["contributor"]] for c in ch.values()]
        assert len(con_ops) == len(set(con_ops))
        for c in ch.values():
            h = c["contributor"]
            used = {ops[h]}
            for key in ("replica", "screen", "auditor"):
                x = c[key]
                if x is None:
                    continue
                assert ops[x] not in used, (t, key)
                used.add(ops[x])
            if c["replica"]:
                assert cls[c["replica"]] == cls[h]
            if c["screen"]:
                assert cls[c["screen"]] != cls[h]
            if c["auditor"]:
                assert cls[c["auditor"]] == cls[h]


def test_in_class_replica_and_screener_are_beacon_uniform_not_best_ranked():
    """c0eaabd took the BEST-RANKED unplaced class-mate as the replica. Now the replica is a beacon-uniform draw among
    eligible class-mates: over 400 beacons the rank-1 contributor's replica is the best-ranked candidate about
    1 / (#candidates) of the time (here 1/7: 8 class-mates), never always; the same for the screener."""
    ms = F.miner_addrs(16)
    cls = _two_class()
    best_rep = best_scr = n = 0
    for t in range(400):
        hd, ro = _roles_only("rv5-unif-%d" % t, ms, classes=cls, k=4, max_screen_seats=1)
        ranked = sorted(ms, key=lambda m: SR._rank(hd, m))
        c = SR.seat_checkers(hd, ro)[1]
        h = c["contributor"]
        assert h == ranked[0]
        cands = [x for x in ranked if x != h and cls[x] == cls[h]]
        best_rep += c["replica"] == cands[0]
        n += 1
        placed = {x for x, (role, s) in ro.items() if role in ("contributor", "aggregator")} | {
            v["replica"] for v in SR.seat_checkers(hd, ro).values()}
        scands = [x for x in ranked if cls[x] != cls[h] and x not in placed]
        best_scr += c["screen"] == (scands[0] if scands else None)
    assert 0.05 < best_rep / n < 0.25, best_rep / n                              # p = 1/7 ~ 0.143
    assert best_scr / n < 0.5, best_scr / n


def test_screen_slot_capture_by_sybils_is_bounded():
    """probe_roles.py S5 (screen-slot capture: 10 attacker Sybils, each its own class, vs 20 honest singletons). With
    no exact class in the fleet every seat is screen tier (item 4) and the attacker's seat share is its population
    share (~1/3), never more; its seats are always checked by ANOTHER operator and NONE is ever verified (no exact
    seat exists), so the attacker can never self-certify."""
    ms = [F.addr(i) for i in range(30)]
    att = set(ms[20:])
    seats = att_seats = 0
    for t in range(150):
        hd, ro = _roles_only("rv5-s5-%d" % t, ms, k=4, max_screen_seats=1)
        for c in SR.seat_checkers(hd, ro).values():
            seats += 1
            att_seats += c["contributor"] in att
            assert c["replica"] is None and c["screen"] != c["contributor"]
    assert seats == 150 * 4                                                       # item 4: K screen seats
    assert att_seats / seats < 0.45


# ================================================================================================ item 1 / 3 closes
def test_exact_seat_needs_the_screener_to_be_verified(mixed):
    """Honest two-class round: every seat exact, bit-equal in class, screener passes: all VERIFIED, paid in full,
    nothing unverified, merge lineage "verified". The SAME round with every miner in ONE class (no cross-class miner
    exists) is exact but screen-less: included UNVERIFIED (item 1)."""
    st, body = F.close(mixed)
    ver = F.verified(mixed, body)
    assert st == "commit" and len(body["included"]) == 4
    for e in body["included"]:
        assert e["tier"] == "exact" and e["screen_band"] == "pass" and e["verified"] is True
        assert e["replica_sha"] == e["leaf_sha"] and e["screen_sha"] != e["leaf_sha"]
    assert body["unverified"] == [] and SR.merge_lineage(ver) == "verified"
    paid = _paid(ver)
    for e in body["included"]:
        assert paid[e["leaf_signer"]]["unverified"] is False and e["screen_signer"] in paid
    one = {m: A for m in F.miner_addrs(16)}
    r1 = _round("rv5-mixed", classes=one)
    st1, b1 = F.close(r1)
    assert st1 == "commit" and all(e["tier"] == "exact" and e["screen_band"] == "none" and not e["verified"]
                                   for e in b1["included"])
    assert len(b1["included"]) == 2 and set(b1["unverified"]) == {e["leaf_signer"] for e in b1["included"]}


def test_screener_junk_drops_the_seat_silent_screener_leaves_it_unverified(mixed):
    seat = 1
    scr = _chk(mixed)[seat]["screen"]
    junk = {k: SR.fp32_to_bf16(SR.bf16_to_fp32(v) * 0.5) for k, v in _leaf_of(mixed, scr).items()}
    kw = _recommit(mixed, {scr: junk})
    st, body = F.close(mixed, **kw)
    assert _dropped(body, seat) == ["screen_fail"] and not [f for f in body["faults"] if f.get("seat") == seat]
    commits = [c for c in mixed["commits"] if c["signer"] != scr]
    reveals = [x for x in mixed["reveals"] if x["signer"] != scr]
    st, body = F.close(mixed, commits=commits, reveals=reveals,
                       receipts=F.record(mixed, commits=commits, reveals=reveals))
    e = _inc(body, seat)[0]
    assert e["screen_band"] == "absent" and e["verified"] is False and e["leaf_signer"] in body["unverified"]


def test_auditor_is_paid_auditor_weight_for_a_matching_recompute(mixed):
    st, body = F.close(mixed)
    ver = F.verified(mixed, body)
    paid = _paid(ver)
    audited = [e for e in body["included"] if e["auditor_signer"]]
    assert audited, "the fixture round has an auditor"
    a = audited[0]
    w = SR.DEFAULT_SHARE_WEIGHTS
    # units: holder 4 x 1e6, replica 2 x 1e6, auditor 2 x 250000 -> divided by gcd 250000: 16, 8, 2
    assert paid[a["auditor_signer"]]["units"] * 4 * w["seat"] == paid[a["leaf_signer"]]["units"] * w["replica"]
    assert paid[a["replica_signer"]]["units"] == paid[a["screen_signer"]]["units"] == 4 * paid[a["auditor_signer"]]["units"]
    assert sum(ln["amount_nano"] for ln in paid.values()) == 10 ** 9
    # an auditor whose recompute DIFFERS from an equal pair: the seat stays included (the auditor never decides), the
    # auditor is unpaid, and its commit is still accounted in the body (no false censorship proof)
    aud = a["auditor_signer"]
    r = _round("rv5-mixed", classes=_two_class(), perturb={aud})
    st, b2 = F.close(r)
    v2 = F.verified(r, b2)
    e = _inc(b2, a["seat"])[0]
    assert e["auditor_signer"] == "" and e["verified"] is True and aud not in _paid(v2)
    c = [x for x in r["commits"] if x["signer"] == aud][0]
    rv = [x for x in r["reveals"] if x["signer"] == aud][0]
    assert SR.obj_id(c) in e["seat_commits"]
    assert V.check_censorship(b2, r["header"], c, rv, r["receipts"]) is False


def test_unverified_contributor_weight_and_full_screen_replica_pay():
    """Item 7: screen_weight_ppm scales only an UNVERIFIED seat's CONTRIBUTOR; its (screen) replica earns the full
    replica weight."""
    ms = F.miner_addrs(16)
    cls = {m: A for m in ms[:12]}                          # 12 in A, 4 undeclared singletons
    for i in range(40):
        camp = "rv5-w-%d" % i
        hd, ro = _roles_only(camp, ms, classes=cls, k=4, max_screen_seats=1)
        ch = SR.seat_checkers(hd, ro)
        if any(c["replica"] is None for c in ch.values()) and any(c["replica"] and c["screen"] for c in ch.values()):
            break
    r = _round(camp, classes=cls, screen_weight_ppm=250_000)
    st, body = F.close(r)
    ver = F.verified(r, body)
    paid = _paid(ver)
    sc = [e for e in body["included"] if e["tier"] == "screen"][0]
    vx = [e for e in body["included"] if e["verified"]][0]
    assert paid[sc["leaf_signer"]]["units"] * 4 == paid[vx["leaf_signer"]]["units"]
    assert paid[sc["replica_signer"]]["units"] == paid[vx["replica_signer"]]["units"]
    # pay and merge READ the lineage: a line edited to look verified is refused; a verdict claiming "verified"
    # for this round (it has an unverified seat) does not merge
    lines = SR.share_lines(ver, V.spot_results(ver), 10 ** 9)
    v = SR.canary_verdict(ver, "PASS")
    assert v["lineage"] == "unverified" and SR.payable(lines, v, ver) == lines
    forged = [dict(ln, unverified=False) if ln["miner"] == sc["leaf_signer"] else ln for ln in lines]
    with pytest.raises(ValueError):
        SR.payable(forged, v, ver)
    assert not SR.merge_allowed(dict(v, lineage="verified"), ver)


# ================================================================================================ item 4
def test_two_singleton_classes_chain_commits_as_screen_seats():
    """Today's fleet: one 5090 and one 4060 (two singleton classes, one operator each). K = 1, n_agg = 0: every round
    commits as a SCREEN seat (no exact seat is possible), every lineage stays unverified; the genesis feasibility
    check accepts it; a chained 3-round run re-derives and check_chain walks it."""
    n, k, camp = 2, 1, "rv5-today"
    th, _ = F.task().warm_start()
    ms = F.miner_addrs(n)
    cls = {ms[0]: A, ms[1]: B}
    prm = F.params(th, k=k, n_agg=0, max_screen_seats=1)
    stub = SR.StubAnchor(camp, ms, classes=cls)
    fz = SR.seat_feasibility(prm, stub.anchor(1))
    assert fz["ok"] and fz["need"] == 1 and fz["exact_classes"] == 0 and fz["warnings"]
    cfg = SR.make_config(camp, SR.theta_root(th), ms, prm, anchor=stub.anchor(1))
    states = F.per_miner_states(n)
    prev = F.warm_record(camp, 0, ms, states, prm, SR.theta_root(th))
    statuses = []
    for r in range(1, 4):
        rnd_ = F.build_round(k=k, n_miners=n, r=r, prev=prev, theta=th, miner_states=states, campaign=camp,
                             n_agg=0, max_screen_seats=1, anchor=stub.anchor(r), classes=cls)
        st, body = F.close(rnd_)
        ver = F.verified(rnd_, body)
        assert st == "commit" and [e["tier"] for e in body["included"]] == ["screen"]
        assert body["included"][0]["verified"] is False
        prev, states, th = F.advance(rnd_, body, ver, states, th)
        assert body["included"][0]["leaf_signer"] in prev["unverified"]
        assert not SR.lineage_verified(prev, body["included"][0]["leaf_signer"])
        statuses.append(st)
    assert statuses == ["commit"] * 3 and cfg["campaign"] == camp
    # refusal: a fleet that can never reach its quorum is refused at genesis
    prm2 = F.params(th, k=4, q_min_ppm=1_000_000, max_seats_per_class=1, max_screen_seats=1)
    ms4 = F.miner_addrs(12)
    anc = SR.StubAnchor(camp, ms4, classes={m: A for m in ms4}).anchor(1)    # one class: <= 1 seat per round
    assert not SR.seat_feasibility(prm2, anc)["ok"]
    with pytest.raises(ValueError):
        SR.make_config(camp, SR.theta_root(th), ms4, prm2, anchor=anc)


def test_max_screen_seats_bounds_screen_seats_only_when_exact_seats_exist():
    ms = F.miner_addrs(16)
    cls = {m: A for m in ms[:8]}                         # 8 in A, 8 undeclared singletons
    for cap in (0, 1, 2):
        for t in range(20):
            hd, ro = _roles_only("rv5-cap-%d-%d" % (cap, t), ms, classes=cls, k=4, max_screen_seats=cap)
            tiers = SR.seat_tiers(hd, ro)
            assert "exact" in tiers.values()
            assert sum(1 for v in tiers.values() if v == "screen") <= cap
    hd, ro = _roles_only("rv5-cap-none", ms, k=4, max_screen_seats=0)        # no class at all: K screen seats
    assert list(SR.seat_tiers(hd, ro).values()) == ["screen"] * 4


# ================================================================================================ item 6
def test_fingerprint_is_canonical_and_class_ids_recomputable():
    fp = F.fingerprint("RTX 5090")
    assert fp["gpu_model"] == "nvidia-rtx-5090" and fp["driver_major"] == 581
    assert SR.det_class(F.fingerprint("NVIDIA GeForce RTX 5090", driver_major=581)) == A
    assert SR.det_class(F.fingerprint("  rtx_5090 ", driver_major="581.29")) == A
    assert SR.det_class(F.fingerprint("RTX 5090", determinism_flags={"Deterministic_Algorithms": "true",
                                                                     "bf16_reduced_precision_reduction": False})) == A
    for bad in (dict(determinism_flags={"bf16_reduced_precision_reduction": "0", "evil_flag": "1"}),
                dict(determinism_flags={"bf16_reduced_precision_reduction": "maybe"}),
                dict(driver_major="r581"), dict(driver_major=True), dict(gpu_model="RTX 5090 é"),
                dict(gpu_model="")):
        with pytest.raises(ValueError):
            F.fingerprint(bad.pop("gpu_model", "RTX 5090"), **bad)
    with pytest.raises(ValueError):
        SR.check_det_fingerprint(dict(fp, gpu_model="RTX 5090"))         # not canonical form
    ms = F.miner_addrs(4)
    with pytest.raises(ValueError):
        SR.make_anchor("rv5-fp", 1, "aa" * 32, "bb" * 32, ms, {ms[0]: "cc" * 32})     # free hex
    a = SR.make_anchor("rv5-fp", 1, "aa" * 32, "bb" * 32, ms, {ms[0]: A}, fingerprints={A: fp})
    assert SR.det_class(a["fingerprints"][A]) == A
    other = F.fingerprint("RTX 4060")
    with pytest.raises(ValueError):
        SR.check_anchor(dict(a, fingerprints={A: other}))                      # does not hash to its id
    with pytest.raises(ValueError):
        SR.check_anchor(dict(a, fingerprints={}))                              # declared class without fingerprint
    ents = SR.registry_entries(a)
    assert {"addr": ms[0], "det_class": A, "operator_id": ms[0], "stake": 1} in ents and len(ents) == 4
    assert [e["addr"] for e in ents] == sorted(ms)
    with pytest.raises(ValueError):
        SR.make_anchor("rv5-fp", 1, "aa" * 32, "bb" * 32, ms, operators={ms[0]: "Bad Op"})
    with pytest.raises(ValueError):
        SR.make_anchor("rv5-fp", 1, "aa" * 32, "bb" * 32, ms, stakes={ms[0]: -1})


def test_header_binds_operators_and_stakes(mixed):
    hd, anc = mixed["header"], mixed["anchor"]
    m = mixed["miners"][0]
    assert SR.check_anchor_binding(hd, anc)
    with pytest.raises(ValueError):
        SR.check_anchor_binding(dict(hd, operators=dict(hd["operators"], **{m: "op:other"})), anc)
    with pytest.raises(ValueError):
        SR.check_anchor_binding(dict(hd, stakes=dict(hd["stakes"], **{m: 99})), anc)
    # zero stake: an operator with no stake does not count toward min_class_operators
    ms = F.miner_addrs(16)
    cls = {m: A for m in ms[:3]}
    hd3, _ = _roles_only("rv5-stake", ms, classes=cls, k=4)
    assert A in SR.exact_classes(hd3, ms)
    anc0 = SR.StubAnchor("rv5-stake", ms, classes=cls, stakes={ms[0]: 0}).anchor(1)
    th = F.task().warm_start()[0]
    prm = F.params(th, k=4)
    hd0 = SR.make_header(F.warm_record("rv5-stake", 0, ms, {}, prm, SR.theta_root(th)), prm, anc0)
    assert A not in SR.exact_classes(hd0, ms)


# ================================================================================================ item 8: DEFAULT_BAND
def _e0_pair(n=200_000, seed=5, far=25, far_diff=2.69e-4):
    """A synthetic pair with E0 Part B's measured 5090-vs-4060 statistics (cosine 0.994062, rel L2 0.10918, far ppm at
    2^-13 126.6, max |diff| 2.69e-4; docs/research/RESULTS_E0_CROSS_GPU_RECOMPUTE_BAND_2026-11-29.md)."""
    rng = np.random.default_rng(seed)
    b = rng.standard_normal(n) * 4e-4
    u = 0.10918 * 4e-4 * np.sqrt(3.0)
    a = b + rng.uniform(-u, u, n)
    idx = rng.choice(n, far, replace=False)
    a[idx] = b[idx] + far_diff
    q = lambda x: {"w": SR.fp32_to_bf16(x.astype(np.float32))}          # noqa: E731
    return q(a), q(b)


def test_default_band_positive_control_and_reachability():
    """The production DEFAULT_BAND (E0 Part B): an honest E0-like pair passes (reachability), the E0-measured numbers
    pass the band's own inequalities, and a sign-flipped update fails (positive control); so do pairs just outside
    each bound."""
    band = SR.DEFAULT_BAND
    a, b = _e0_pair()
    ok, st = V.band_check(a, b, **band)
    assert ok, st
    assert 0.990 < st["cosine"] < 0.997 and 0.10 < st["rel_l2"] < 0.12 and 50 < st["far_ppm"] < 300
    # the E0-measured statistics themselves sit inside the band
    assert 0.994062 * 1e6 >= band["c_min_ppm"] and 0.10918 * 1e6 <= band["l_max_ppm"] and 126.6 <= band["ppm_max"]
    neg = {"w": (a["w"] ^ np.uint16(0x8000)).astype(np.uint16)}
    assert not V.band_check(neg, b, **band)[0]                                # sign-flipped update
    a2, b2 = _e0_pair(far=150)                                                  # 750 ppm far elements > 507
    assert not V.band_check(a2, b2, **band)[0]
    rng = np.random.default_rng(9)
    noisy = {"w": SR.fp32_to_bf16((SR.bf16_to_fp32(b["w"]) + rng.standard_normal(200_000) * 4e-4 * 0.5)
                                  .astype(np.float32))}
    assert not V.band_check(noisy, b, **band)[0]                               # rel L2 ~0.5 > 0.437
    mixed_ok = F.params(F.task().warm_start()[0], band=dict(band))
    assert mixed_ok["band"] == band                                             # a valid genesis band


def test_new_public_functions_are_flag_gated(monkeypatch):
    names = ("canonical_fingerprint", "exact_classes", "seat_checkers", "seat_feasibility", "lineage_verified",
             "merge_lineage", "registry_entries", "round_operators", "round_stakes", "default_operator")
    for n in names:
        assert getattr(getattr(SR, n), "__shared_round_gated__", False), n
    monkeypatch.delenv(SR.MODE_ENV, raising=False)
    with pytest.raises(SR.SharedRoundOff):
        SR.default_operator(F.addr(0))
    with pytest.raises(SR.SharedRoundOff):
        SR.canonical_fingerprint({})
