"""Regression tests for the 2026-11-29 security review of shared-round slice 1 (commit ad2acdd). Each test is one probe
scenario (P1-P10) or finding (receipts / censorship, beacon, per-miner start state, mode flag) that the old code got
wrong; each carries a reachability control (the honest round still closes and re-derives).
Write-up: docs/research/SHARED_ROUND_SLICE1_SECURITY_2026-11-29.md. CPU only, numpy only, no network."""
import copy
import os
import sys

import numpy as np
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["NEURAHASH_SHARED_ROUND"] = "shadow"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from neura_l1 import shared_round as SR  # noqa: E402
from neura_l1 import shared_round_verify as V  # noqa: E402
from neura_l1.signing import sign_bytes  # noqa: E402
import _shared_round_fixture as F  # noqa: E402


@pytest.fixture(scope="module")
def rnd():
    return F.build_round(k=4, n_miners=12)


def _seat(rnd, role, seat):
    return rnd["by_role"][role][seat][0]


def _paid(ver, who):
    """Units paid to `who` by a Verified close (payouts take nothing else, round 2 finding 12)."""
    return {ln["miner"]: ln["units"] for ln in SR.share_lines(ver, V.spot_results(ver), 10 ** 9)}.get(who, 0)


def _close_with(rnd, commits, reveals, leaves=None, receipts=None, blobs=None, **rec):
    """Close a modified round record; returns (status, body, receipts, leaves, Verified) (the body must rederive)."""
    lv = rnd["leaves"] if leaves is None else leaves
    bl = rnd["blobs"] if blobs is None else blobs
    rc = F.record(rnd, commits=commits, reveals=reveals, **rec) if receipts is None else receipts
    st, body = F.close(rnd, commits=commits, reveals=reveals, receipts=rc, leaves=lv, blobs=bl, now=200)
    ok, ver = F.rederive(rnd, body, commits=commits, reveals=reveals, receipts=rc, leaves=lv, blobs=bl)
    assert ok, ver
    return st, body, rc, lv, ver


def _resign(acct, body):
    # canonical encoding (round 3: lower-case signer; low-s hex signature without 0x)
    return {"body": body, "signer": acct.address.lower(), "sig": SR._sign(acct, body, SR.COMMIT_DOMAIN)}


def test_reachability_honest_round(rnd):
    st, body = F.close(rnd)
    assert st == "commit" and body["count"] == 4 and [e["band"] for e in body["included"]] == ["pass"] * 4
    ok, ver = F.rederive(rnd, body)
    assert ok and isinstance(ver, SR.Verified) and ver.body == body


# ------------------------------------------------------------------------------------------------ P1 copy-commit
def test_p1_lazy_replica_copying_contributor_commit_is_unpaid(rnd):
    """P1: the replica re-signs the contributor's public commit as role=replica and never does the work. Old code:
    band compared the leaf with itself and paid the replica 2 units."""
    cm, cd, cc, crv, csalt, _, _ = _seat(rnd, "contributor", 1)
    rm, rd, rc, rrv, rsalt, _, _ = _seat(rnd, "replica", 1)
    lazy = _resign(rnd["accts"][rm], dict(cc["body"], role="replica", signer=rm, for_holder=cm,
                                          det_class=rnd["header"]["det_classes"][rm]))   # 2026-11-30: own class
    # after D1 the contributor's reveal (leaf_sha, salt) is public; the lazy replica tries to open with it
    lazy_rv = SR.make_reveal(rnd["accts"][rm], rnd["header"], lazy, cd, csalt)
    commits = [x for x in rnd["commits"] if x is not rc] + [lazy]
    reveals = [x for x in rnd["reveals"] if x is not rrv] + [lazy_rv]
    st, body, rec, lv, ver = _close_with(rnd, commits, reveals)
    assert st == "commit" and 1 not in [e["seat"] for e in body["included"]]
    assert _paid(ver, rm) == 0
    assert any(r["obj"] == SR.obj_id(lazy_rv) and r["reason"] == "commit_hash_mismatch" for r in body["refused"])
    # round 2: the seat is dropped as the REPLICA's fault (its commit was never opened); the contributor is not faulted
    assert any(f["kind"] == "replica_fault" and f["signer"] == rm and f["reason"] == "no_reveal" for f in body["faults"])
    assert not any(f.get("signer") == cm for f in body["faults"])


def test_p1b_replica_with_the_contributors_exact_bytes_passes(rnd):
    """Round 2 (finding 8, decision): a replica whose committed leaf is bit-identical to the contributor's PASSES. Its
    salted, signer-bound commit was receipted before D1 and the contributor's reveal only opens after D1, so it could
    not have copied bytes it never saw (the ordering guarantee is tested in test_shared_round_round2.py). Round 1
    refused it as `duplicate_leaf`, which made honest deterministic hardware unpayable."""
    cm, cd, cc, crv, csalt, _, _ = _seat(rnd, "contributor", 2)
    rm, rd, rc, rrv, rsalt, _, _ = _seat(rnd, "replica", 2)
    hd = rnd["header"]
    cp = SR.make_commit(rnd["accts"][rm], hd, 2, "replica", cd, 40, rc["body"]["start_state_sha"], rsalt,
                        rc["body"]["state_after_sha"], cm)
    cprv = SR.make_reveal(rnd["accts"][rm], hd, cp, cd, rsalt)
    commits = [x for x in rnd["commits"] if x is not rc] + [cp]
    reveals = [x for x in rnd["reveals"] if x is not rrv] + [cprv]
    st, body, rec, lv, ver = _close_with(rnd, commits, reveals)
    e2 = [e for e in body["included"] if e["seat"] == 2][0]
    assert e2["replica_sha"] == e2["leaf_sha"] and e2["band"] == "pass"
    assert _paid(ver, rm) == SR.DEFAULT_SHARE_WEIGHTS["replica"] and _paid(ver, cm) == SR.DEFAULT_SHARE_WEIGHTS["seat"]
    assert not any(r["reason"] == "duplicate_leaf" for r in body["refused"])


def test_p1c_reveal_before_d1_is_refused(rnd):
    """No reveal is accepted if a validator quorum saw it at or before D1 (its bytes were public before the commit
    deadline, so anyone could have copied them)."""
    cm, cd, cc, crv, csalt, _, _ = _seat(rnd, "contributor", 3)
    rec = F.record(rnd, rt=lambda rv: 90 if rv is crv else 150)
    st, body = F.close(rnd, receipts=rec)
    assert 3 not in [e["seat"] for e in body["included"]]
    assert any(r["obj"] == SR.obj_id(crv) and r["reason"] == "reveal_before_deadline" for r in body["refused"])


# ------------------------------------------------------------------------------------------------ P2 spare pay
def test_p2_spares_unpaid_unless_they_fill_a_seat(rnd):
    """P2: spares copying their seat contributor's commit were each paid 1 unit (old code paid every spare for any
    leaf). Now a copied commit cannot be opened, and an honest spare that does not fill a seat earns 0."""
    hd, roles = rnd["header"], rnd["roles"]
    spares = [m for m, (r, s) in roles.items() if r == "spare"]
    assert spares
    st, body = F.close(rnd)
    assert sum(_paid(F.verified(rnd, body), m) for m in spares) == 0       # honest spares, contributor present: 0
    commits = [x for x in rnd["commits"] if x["signer"] not in spares]
    reveals = [x for x in rnd["reveals"] if x["body"]["signer"] not in spares]
    for m in spares:
        s = roles[m][1]
        cc, crv, csalt, cd = (_seat(rnd, "contributor", s)[i] for i in (2, 3, 4, 1))
        fake = _resign(rnd["accts"][m], dict(cc["body"], role="spare", signer=m))
        commits.append(fake)
        reveals.append(SR.make_reveal(rnd["accts"][m], hd, fake, cd, csalt))
    st, body, rec, lv, ver = _close_with(rnd, commits, reveals)
    assert st == "commit" and body["count"] == 4
    assert sum(_paid(ver, m) for m in spares) == 0
    assert all(e["extra"] == [] for e in body["included"])


# ------------------------------------------------------------------------------------------------ P3 / P4 closer payees
def test_p3_closer_cannot_add_a_payee(rnd):
    st, body = F.close(rnd)
    b2 = copy.deepcopy(body)
    b2["included"][0]["extra"].append(["0xCLOSERCLOSERCLOSER", b2["included"][0]["leaf_sha"], "00" * 32])
    ok, why = F.rederive(rnd, b2)
    assert not ok and why["field"] == "included" and "extra" in why["keys"]
    with pytest.raises(TypeError):
        SR.share_lines(b2, {}, 10 ** 9)                                    # an unverified body is never paid
    b3 = copy.deepcopy(body)
    b3["included"][1]["replica_role"] = "spare"
    assert F.rederive(rnd, b3)[1]["field"] == "included"
    b4 = copy.deepcopy(body)
    b4["refused"] = [{"obj": "00" * 32, "signer": "0xCLOSER", "reason": "malformed"}]
    assert F.rederive(rnd, b4)[1]["field"] == "refused"
    b6 = copy.deepcopy(body)
    b6["state_updates"] = b6["state_updates"][1:]                          # round 2: the ledger update is checked
    assert F.rederive(rnd, b6)[1]["field"] == "state_updates"
    b5 = dict(body, bonus={"0xCLOSER": 1})
    assert F.rederive(rnd, b5)[1]["field"] == "unknown_fields"


def test_p4_rederive_requires_commits_and_checks_leaf_signer(rnd):
    st, body = F.close(rnd)
    b3 = copy.deepcopy(body)
    b3["included"][0]["leaf_signer"] = "0xCLOSERCLOSERCLOSER"
    with pytest.raises(TypeError):
        V.rederive(b3, rnd["header"], theta=rnd["theta"])                 # record / commits / receipts are REQUIRED
    ok, why = F.rederive(rnd, b3)
    assert not ok and why["field"] == "included" and why["keys"] == ["leaf_signer"]


# ------------------------------------------------------------------------------------------------ P5 censorship
def _forge_without(rnd, body, seat):
    b = copy.deepcopy(body)
    drop = [e for e in b["included"] if e["seat"] == seat][0]
    b["included"] = [e for e in b["included"] if e["seat"] != seat]
    b["dropped"] = sorted(b["dropped"] + [{"seat": seat, "reason": "no_valid_leaf", "commits": []}],
                          key=lambda d: d["seat"])
    lv = rnd["leaves"]
    fx = [SR.to_fixed(lv[e["leaf_sha"]]) for e in b["included"]]
    tau = SR.round_tau(rnd["header"], [SR.norm2_fixed(f) for f in fx])
    cl, clp = [], []
    for e, f in zip(b["included"], fx):
        c, w = SR.clip_fixed(f, tau)
        cl.append(c)
        if w:
            clp.append(e["seat"])
    tr = SR.aggregate_tree(cl, 32)
    b.update(tau=str(tau), clipped=clp, count=tr["count"], aggregate_sha=tr["root_sha"],
             leaf_root=SR.merkle_root([e["leaf_sha"] for e in b["included"]]),
             theta_next_root=SR.theta_root(SR.apply_aggregate(rnd["theta"], tr["root_sum"], tr["count"])))
    return b, drop


def test_p5_censored_seat_is_rejected_and_provable(rnd):
    """P5: the closer drops a valid seat as no_valid_leaf (old rederive accepted it, since inclusion came from the
    closer's own list). Now inclusion is re-derived from validator receipts."""
    st, body = F.close(rnd)
    forged, drop = _forge_without(rnd, body, 1)
    ok, why = F.rederive(rnd, forged)
    assert not ok and why["field"] == "included"
    # the closer also withholds the seat's objects from what it publishes: still rejected (receipted but missing)
    cid = drop["leaf_commit"]
    partial = [c for c in rnd["commits"] if SR.obj_id(c) != cid]
    assert F.rederive(rnd, forged, commits=partial)[1]["field"] == "missing_object"
    # the seat owner proves censorship with its commit, reveal and the receipts
    m, d, c, rv, salt, _, _ = _seat(rnd, "contributor", 1)
    assert V.check_censorship(forged, rnd["header"], c, rv, rnd["receipts"])
    assert not V.check_censorship(body, rnd["header"], c, rv, rnd["receipts"])      # honest close accounts for it
    one = [x for x in rnd["receipts"] if x["body"]["validator"] == rnd["vals"][0].address.lower()]
    assert not V.check_censorship(forged, rnd["header"], c, rv, one)        # 1 of 3 receipts is not on time


def test_p5b_hidden_equivocation_and_receipt_quorum(rnd):
    hd = rnd["header"]
    m, d, c, rv, salt, _, _ = _seat(rnd, "contributor", 2)
    other = _seat(rnd, "contributor", 3)[1]
    eq = SR.make_commit(rnd["accts"][m], hd, 2, "contributor", other, 40, c["body"]["start_state_sha"], "s2",
                        c["body"]["state_after_sha"])
    commits = rnd["commits"] + [eq]
    st, body, rec, lv, ver = _close_with(rnd, commits, rnd["reveals"])
    assert any(f["kind"] == "commit_equivocation" for f in body["faults"])
    hidden = copy.deepcopy(body)
    hidden["faults"] = [f for f in hidden["faults"] if f["kind"] != "commit_equivocation"]
    assert F.rederive(rnd, hidden, commits=commits, receipts=rec)[1]["field"] == "faults"
    # an equivocating commit receipted by only ONE validator is not part of the round record: no fault, seat stays
    rec1 = F.record(rnd) + F.receipts_for(hd, rnd["vals"][:1], "commit", eq, 10)
    st, body1, _, _, _ = _close_with(rnd, commits, rnd["reveals"], receipts=rec1)
    assert 2 in [e["seat"] for e in body1["included"]] and body1["faults"] == []
    # receipts signed by a key outside the validator set do not count
    outsider = F.key(77, tag="not-a-validator")
    rec_bad = [x for x in F.record(rnd) if not (x["body"]["kind"] == "reveal" and x["body"]["obj"] == SR.obj_id(rv))]
    rec_bad += F.receipts_for(hd, [rnd["vals"][0], outsider], "reveal", rv, 150)
    st, body2, _, _, ver2 = _close_with(rnd, rnd["commits"], rnd["reveals"], receipts=rec_bad)
    e2 = [e for e in body2["included"] if e["seat"] == 2]
    assert all(e["leaf_signer"] != m for e in e2) and _paid(ver2, m) == 0   # the contributor's reveal is not on time


def test_p5c_early_close_is_refused_and_detected(rnd):
    """A closer cannot close before D3, and a body built at an early cutoff (ignoring a reveal receipted on time at
    t=190) is caught. Round 2: rederive re-derives from the receipt set FROZEN in the body (so it reproduces the
    forged body); the omission is proven with close_omits_receipt and the omitted receipts."""
    assert F.close(rnd, now=199) == ("wait", None)
    m, d, c, rv, salt, _, _ = _seat(rnd, "contributor", 4)
    rec = F.record(rnd, rt=lambda x: 190 if x is rv else 150)
    early = F.record(rnd, rt=lambda x: 250 if x is rv else 150)            # what a closer "saw" at t=160
    st, forged = F.close(rnd, receipts=early)
    assert st == "commit" and 4 not in [e["seat"] for e in forged["included"]]
    omitted = [x for x in rec if x["body"]["kind"] == "reveal" and x["body"]["obj"] == SR.obj_id(rv)]
    kw = dict(prev_record=rnd["prev"], anchor=rnd["anchor"], commits=rnd["commits"], reveals=rnd["reveals"], receipts=rec,
              leaves=rnd["leaves"], blobs=rnd["blobs"], theta=rnd["theta"])
    assert V.close_omits_receipt(forged, rnd["header"], omitted, **kw)
    st, honest = F.close(rnd, receipts=rec)
    assert 4 in [e["seat"] for e in honest["included"]] and F.rederive(rnd, honest, receipts=rec)[0] is True
    assert not V.close_omits_receipt(honest, rnd["header"], omitted, **kw)     # nothing omitted from the honest close


# ------------------------------------------------------------------------------------------------ P6 shapes
def test_p6_scalar_unknown_and_unbroadcastable_leaves_rejected(rnd):
    """P6: a colluding pair revealed 0-d scalar leaves that broadcast through the integer sum (effective norm 3.46 vs
    tau 0.68, clipped=[], rederive OK). Now every leaf must match the header's param_spec exactly."""
    hd = rnd["header"]
    cm, cd, cc, crv, csalt, _, _ = _seat(rnd, "contributor", 2)
    rm, rd, rc, rrv, rsalt, _, _ = _seat(rnd, "replica", 2)
    ss = cc["body"]["start_state_sha"]
    th = rnd["theta"]
    evils = {
        "scalar": ({k: np.array(SR.fp32_to_bf16(np.float32(0.125))) for k in sorted(th)}, "shape_mismatch"),
        "unknown_name": (dict(cd, zzz=SR.fp32_to_bf16(np.full(8, 0.1, np.float32))), "names_mismatch"),
        "unbroadcastable": (dict(cd, lora_A=SR.fp32_to_bf16(np.full(3, 0.1, np.float32))), "shape_mismatch"),
        "wrong_dtype": ({k: v.astype(np.int32) for k, v in cd.items()}, "dtype_mismatch"),
    }
    for name, (evil, reason) in evils.items():
        nudge = {k: np.asarray(v).copy() for k, v in evil.items()}
        a = SR.make_commit(rnd["accts"][cm], hd, 2, "contributor", evil, 40, ss, csalt, ss)
        b = SR.make_commit(rnd["accts"][rm], hd, 2, "replica", nudge, 40, ss, rsalt, ss, cm)
        ar = SR.make_reveal(rnd["accts"][cm], hd, a, evil, csalt)
        br = SR.make_reveal(rnd["accts"][rm], hd, b, nudge, rsalt)
        commits = [x for x in rnd["commits"] if x not in (cc, rc)] + [a, b]
        reveals = [x for x in rnd["reveals"] if x not in (crv, rrv)] + [ar, br]
        lv = dict(rnd["leaves"], **{SR.leaf_sha(evil): evil})
        st, body, rec, _, _ = _close_with(rnd, commits, reveals, leaves=lv)
        assert st == "commit" and 2 not in [e["seat"] for e in body["included"]], name
        assert any(r["obj"] == SR.obj_id(ar) and r["reason"] == reason for r in body["refused"]), (name, body["refused"])
        assert body["clipped"] == [] and body["count"] == 3, name
        assert F.rederive(rnd, body, commits=commits, reveals=reveals, receipts=rec, leaves=lv)[0] is True, name


# ------------------------------------------------------------------------------------------------ P7 start state
def test_p7_no_unchecked_include_and_bogus_state_caught(rnd):
    """P7: under unchecked_policy='include' a bogus state_sha let a junk leaf in without any band check. The policy
    is gone. Round 2 (finding 2): a holder's start state must be the state its ledger entry binds it to, so a bogus
    declared state makes the contributor INELIGIBLE (fault start_state/state_unbound), published or not; the seat is
    then held by its bound spare (if any) and compared with the replica as usual."""
    hd = rnd["header"]
    with pytest.raises(TypeError):
        SR.make_header(prev_record=rnd["prev"], theta_root_hex=hd["theta_root"], param_spec=hd["param_spec"],
                       validators=hd["validators"], k=4, d_commit=100, d_close=200, h_steps=5, rows_per_step=8,
                       epoch_beacon=hd["epoch_beacon"], unchecked_policy="include")
    cm, cd, cc, crv, csalt, _, _ = _seat(rnd, "contributor", 1)
    rm = _seat(rnd, "replica", 1)[0]
    junk = {k: SR.fp32_to_bf16(np.random.default_rng(0).standard_normal(np.shape(v)).astype(np.float32) * 1e-3)
            for k, v in rnd["theta"].items()}
    bogus = "ee" * 32                                                      # never bound to this miner
    jc = SR.make_commit(rnd["accts"][cm], hd, 1, "contributor", junk, 40, bogus, csalt, bogus)
    jr = SR.make_reveal(rnd["accts"][cm], hd, jc, junk, csalt)
    commits = [x for x in rnd["commits"] if x is not cc] + [jc]
    reveals = [x for x in rnd["reveals"] if x is not crv] + [jr]
    lv = dict(rnd["leaves"], **{SR.leaf_sha(junk): junk})
    for blobs in (rnd["blobs"], dict(rnd["blobs"], **{bogus: b"x"})):    # the bogus state published: no help
        st, body, rec, _, ver = _close_with(rnd, commits, reveals, leaves=lv, blobs=blobs, states=list(blobs))
        assert all(e["leaf_sha"] != SR.leaf_sha(junk) for e in body["included"])
        assert any(f["kind"] == "start_state" and f["reason"] == "state_unbound" and f["signer"] == cm
                   for f in body["faults"])
        assert _paid(ver, cm) == 0


# ------------------------------------------------------------------------------------------------ per-miner state
def test_per_miner_state_multi_round_completes_and_wrong_state_caught():
    """Finding 6: with per-miner kept AdamW state and rotating seats, the old 'exclude' policy VOIDed every round
    after round 1 (replicas could not reproduce). Now each seat publishes its start state and the replica starts
    from it: >= 3 rounds commit with every seat passing the band."""
    out = F.run_rounds(n_rounds=3)
    assert [o[1] for o in out] == ["commit"] * 3
    for rnd, st, body, ver in out:
        assert [e["band"] for e in body["included"]] == ["pass"] * 4
        assert len({e["start_state_sha"] for e in body["included"]}) == 4   # every seat has its own state
        assert F.rederive(rnd, body)[0] is True
    # chained: each header's beacon_ref is the hash of the record the previous round produced
    for (a, _, _, va), (b, _, _, _) in zip(out, out[1:]):
        assert b["header"]["beacon_ref"] == SR.record_sha(SR.next_record(a["prev"], a["header"], va, a["anchor"]))
    contribs = [sorted(m for m, (r, s) in o[0]["roles"].items() if r == "contributor") for o in out]
    assert len({tuple(c) for c in contribs}) == 3                            # seats rotate
    # wrong declared state: in round 3 a contributor declares its (published) round-start state of an EARLIER round.
    # Round 1 relied on the band to catch it; round 2 refuses it outright: it is not the state the ledger binds
    rnd = out[2][0]
    hd = rnd["header"]
    cm, cd, cc, crv, csalt, _, start = _seat(rnd, "contributor", 1)
    rm, rd, rc, rrv, rsalt, _, _ = _seat(rnd, "replica", 1)
    stale = F.per_miner_states(12)[cm]
    stale_blob = SR.state_blob(stale)
    stale_sha = SR.state_sha(stale_blob)
    assert stale_sha != cc["body"]["start_state_sha"]
    tk = F.task()
    rows = SR.seat_rows(rnd["epoch_beacon"], len(tk.rows), hd, 1)
    rd2, _, _ = F.inner_train(tk, rnd["theta"], rows, 5, state=stale, bf16_inputs=True)
    lie = SR.make_commit(rnd["accts"][cm], hd, 1, "contributor", cd, 40, stale_sha, csalt,
                         cc["body"]["state_after_sha"])
    lie_rv = SR.make_reveal(rnd["accts"][cm], hd, lie, cd, csalt)
    rep = SR.make_commit(rnd["accts"][rm], hd, 1, "replica", rd2, 40, stale_sha, rsalt, rc["body"]["state_after_sha"],
                         cm)
    rep_rv = SR.make_reveal(rnd["accts"][rm], hd, rep, rd2, rsalt)
    commits = [x for x in rnd["commits"] if x not in (cc, rc)] + [lie, rep]
    reveals = [x for x in rnd["reveals"] if x not in (crv, rrv)] + [lie_rv, rep_rv]
    lv = dict(rnd["leaves"], **{SR.leaf_sha(rd2): rd2})
    blobs = dict(rnd["blobs"], **{stale_sha: stale_blob})
    st, body, rec, _, ver = _close_with(rnd, commits, reveals, leaves=lv, blobs=blobs, states=list(blobs))
    assert all(e["leaf_signer"] != cm for e in body["included"]) and _paid(ver, cm) == 0
    assert any(f["kind"] == "start_state" and f["reason"] == "state_unbound" and f["signer"] == cm
               for f in body["faults"])


# ------------------------------------------------------------------------------------------------ P7 beacon
def test_beacon_derived_from_previous_record_and_its_registry(rnd):
    """Round 2 (finding 9): neither the beacon reference nor the miner set is a free argument of close_round /
    rederive. Round 4 (findings 1, 2): the beacon comes from the round's EXTERNAL ANCHOR randomness and the miner set
    from its finalized registry (not from the previous record, whose hash a closer could grind); the record link
    (beacon_ref = previous record hash) is still fixed. Changed assertion: derive_beacon takes the anchor."""
    hd, prev = rnd["header"], rnd["prev"]
    assert hd["beacon_ref"] == SR.record_sha(prev)
    assert hd["beacon"] == SR.derive_beacon(hd["campaign"], hd["r"], rnd["anchor"])
    assert hd["miner_set_sha"] == SR.miner_set_sha(SR.round_miners(rnd["anchor"], hd["validators"]))
    with pytest.raises(ValueError):
        SR.validate_header(dict(hd, beacon="00" * 32))                     # a ground beacon
    with pytest.raises(TypeError):
        SR.make_header(prev, rnd["params"], beacon="b")                   # round 3: no free header field at all
    st, body = F.close(rnd)
    other = SR.make_record(prev["campaign"], prev["r"], "cd" * 32, prev["registry"], {}, params_sha=prev["params_sha"],
                           theta_next_root=prev["theta_next_root"], status=prev["status"])
    assert F.rederive(rnd, body, prev_record=other)[1]["field"] == "prev_record"
    sybil = dict(prev, registry=sorted(prev["registry"] + ["0xSYBIL"]))
    assert F.rederive(rnd, body, prev_record=sybil)[1]["field"] in ("header", "prev_record")
    sybil_anchor = SR.make_anchor(hd["campaign"], hd["r"], rnd["anchor"]["lane_step_sha"], rnd["anchor"]["randomness"],
                                  rnd["anchor"]["registry"] + ["0x" + "5b" * 20])
    assert F.rederive(rnd, body, anchor=sybil_anchor)[1]["field"] == "anchor"
    assert F.rederive(rnd, body, validators=[v.address for v in rnd["vals"][:2]])[1]["field"] == "validators"
    with pytest.raises(ValueError):
        F.close(dict(rnd, prev=other))
    with pytest.raises(TypeError):
        F.rederive(rnd, body, miners=rnd["miners"], finalized_ref=hd["beacon_ref"])   # no free arguments any more


# ------------------------------------------------------------------------------------------------ P8 header bound
def test_p8_header_fixed_point_bound_37():
    kw = dict(param_spec=[["w", [4]]], validators=["0x" + "11" * 20], k=1, d_commit=1, d_close=2, h_steps=1,
              rows_per_step=1, epoch_beacon="cd" * 32)
    with pytest.raises(ValueError):
        SR.make_params(scale_exp=50, elem_clip_exp=3, **kw)               # 2^47 per element > dot_exact's 2^37
    prm = SR.make_params(scale_exp=40, elem_clip_exp=3, **kw)              # the bound itself is fine
    cfg = SR.make_config("x", "00" * 32, ["0x" + "aa" * 20, "0x" + "bb" * 20], prm)
    anc = SR.make_anchor("x", 1, "aa" * 32, "bb" * 32, ["0x" + c * 20 for c in ("aa", "bb", "cc", "dd")])
    h = SR.make_header(SR.genesis_record(cfg, "r"), prm, anc)            # round 4: 2K + n_agg = 4 anchor miners
    d = {"w": SR.fp32_to_bf16(np.full(4, 0.1, np.float32))}
    assert int(SR.commit_body(h, 1, "contributor", d, 1, "00" * 32, "s", "0xa", "00" * 32)["norm2"]) > 0


# ------------------------------------------------------------------------------------------------ P9 canary
def test_p9_canary_needs_bound_verdict_object(rnd):
    st, body = F.close(rnd)
    ver = F.verified(rnd, body)
    lines = SR.share_lines(ver, {}, 1000)
    assert SR.payable(lines, "PASS", ver) == [] and not SR.merge_allowed("PASS", ver)
    v = SR.canary_verdict(ver, "PASS")
    assert SR.payable(lines, v, ver) == lines
    assert SR.payable(lines, dict(v, theta_next_root="33" * 32), ver) == []  # a verdict for another theta
    other = copy.deepcopy(body)
    other["theta_next_root"] = "33" * 32
    with pytest.raises(TypeError):
        SR.payable(lines, v, other)                                        # an edited, unverified body


# ------------------------------------------------------------------------------------------------ P10 duplicates
def test_p10_invalid_duplicate_commit_does_not_shadow_the_valid_one(rnd):
    """P10: _check_commits took the FIRST (signer, sha) commit, so an invalid duplicate listed first broke a valid
    seat. Round 2: an object's id is its canonical body, so a copy with a broken signature IS the same object; the
    valid copy is used, the broken one is ignored (round 1 recorded it as a refused object of its own)."""
    m, d, c, rv, salt, _, _ = _seat(rnd, "contributor", 2)
    bad = dict(c, sig=c["sig"][:-4] + ("0000" if not c["sig"].endswith("0000") else "1111"))
    assert SR.obj_id(bad) == SR.obj_id(c) and not SR.verify_commit(bad, rnd["header"])[0]
    commits = [bad] + list(rnd["commits"])
    st, body, rec, lv, ver = _close_with(rnd, commits, rnd["reveals"])
    assert 2 in [e["seat"] for e in body["included"]] and _paid(ver, m) == SR.DEFAULT_SHARE_WEIGHTS["seat"]
    assert not any(r["obj"] == SR.obj_id(c) for r in body["refused"])
    assert F.rederive(rnd, body, commits=commits, receipts=rec)[0] is True
    assert F.rederive(rnd, body, commits=list(reversed(commits)), receipts=rec)[0] is True   # order-free
    # with ONLY the broken copy supplied, the receipted object has no valid copy: refused, never silently dropped
    only_bad = [x for x in rnd["commits"] if x is not c] + [bad]
    st, body = F.close(rnd, commits=only_bad, receipts=rec)
    assert any(r["obj"] == SR.obj_id(c) and r["reason"] in ("bad_signature", "noncanonical_signature")
               for r in body["refused"])
