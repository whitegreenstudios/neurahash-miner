"""Regression tests for the SECOND security review of shared-round slice 1 (commit 59bebb0). Each test reproduces one
reviewer probe scenario (scratchpad sr_review/p1_malleate.py, p2_state.py, p3_misc.py a-f, p4_spares.py) or finding
(1-12) and shows it blocked; the outcome of the same scenario on 59bebb0 is quoted in each docstring (probe output).
Every test carries a reachability control (the honest path still closes, re-derives and pays).
Write-up: docs/research/SHARED_ROUND_SLICE1_SECURITY_2026-11-29.md, "Fix round 2". CPU only, numpy only, no network."""
import inspect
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
import _shared_round_fixture as F  # noqa: E402

N = SR.SECP256K1_N


@pytest.fixture(scope="module")
def rnd():
    return F.build_round(k=4, n_miners=12)


def _seat(rnd, role, seat):
    return rnd["by_role"][role][seat][0]


def _paid(ver, who):
    return {ln["miner"]: ln["units"] for ln in SR.share_lines(ver, V.spot_results(ver), 10 ** 9)}.get(who, 0)


def _faults(body, kind, **match):
    return [f for f in body["faults"] if f["kind"] == kind and all(f.get(k) == v for k, v in match.items())]


def _close(rnd, commits=None, reveals=None, leaves=None, blobs=None, receipts=None, **rec):
    commits = rnd["commits"] if commits is None else commits
    reveals = rnd["reveals"] if reveals is None else reveals
    lv = rnd["leaves"] if leaves is None else leaves
    bl = rnd["blobs"] if blobs is None else blobs
    rc = F.record(rnd, commits=commits, reveals=reveals, **rec) if receipts is None else receipts
    st, body = F.close(rnd, commits=commits, reveals=reveals, receipts=rc, leaves=lv, blobs=bl)
    ver = None
    if st == "commit":
        ok, ver = F.rederive(rnd, body, commits=commits, reveals=reveals, receipts=rc, leaves=lv, blobs=bl)
        assert ok, ver
    return st, body, rc, ver


def _high_s(sig):
    b = bytes.fromhex(sig)
    r, s, v = b[:32], int.from_bytes(b[32:64], "big"), b[64]
    return (r + (N - s).to_bytes(32, "big") + bytes([55 - v])).hex()


def _crafted_state(th, seed=123, t=10 ** 6):
    """The reviewer's crafted optimizer state: m = sign(target), v = 1e-12, t = 1e6 (probe p2_state.py)."""
    rng = np.random.default_rng(seed)
    target = {k: rng.standard_normal(v.shape).astype(np.float32) for k, v in th.items()}
    return {"t": t, "m": {k: np.sign(target[k]).astype(np.float32) for k in th},
            "v": {k: np.full(th[k].shape, 1e-12, np.float32) for k in th}}


# ================================================================================================ finding 1
def test_f1_malleated_commit_copies_are_the_same_object(rnd):
    """59bebb0 (p1_malleate.py): a third party wrapped the contributor's public commit with an extra key, ground
    obj_id below the original's in 15 tries; the close then paid the seat to a SPARE ("contrib1 paid None", seat 1
    leaf_role spare), rederive accepted it, and check_censorship returned True against the honest close. A malleated
    replica commit dropped seat 2 ("no_replica"). Now ids are the canonical body hash and every re-encoding is refused."""
    hd = rnd["header"]
    m, d, c, rv, salt, _, _ = _seat(rnd, "contributor", 1)
    cid = SR.obj_id(c)
    variants = {"extra_key": dict(c, x=1), "0x_sig": dict(c, sig="0x" + c["sig"]),
                "upper_sig": dict(c, sig=c["sig"].upper()), "high_s": dict(c, sig=_high_s(c["sig"])),
                "signer_case": dict(c, signer=c["signer"].upper().replace("0X", "0x"))}
    assert SR.sig_canonical(c["sig"]) and SR.verify_commit(c, hd, rnd["roles"]) == (True, "ok")   # reachability
    from neura_l1.signing import recover_bytes
    assert recover_bytes(SR.canonical(c["body"]), _high_s(c["sig"]), domain=SR.COMMIT_DOMAIN).lower() == m  # alt sig
    for name, v in variants.items():
        assert SR.obj_id(v) == cid, name
        assert SR.verify_commit(v, hd, rnd["roles"])[1] in ("malformed", "noncanonical_signature"), name
    # every malleated copy supplied (first, and receipted under the same id): the contributor keeps its seat
    commits = list(variants.values()) + rnd["commits"]
    st, body, rc, ver = _close(rnd, commits=commits)
    e1 = [e for e in body["included"] if e["seat"] == 1][0]
    assert e1["leaf_signer"] == m and e1["leaf_role"] == "contributor" and e1["leaf_commit"] == cid
    assert _paid(ver, m) == SR.DEFAULT_SHARE_WEIGHTS["seat"]
    assert not [r for r in body["refused"] if r["signer"] == m]
    for v in [c] + list(variants.values()):
        assert not V.check_censorship(body, hd, v, rv, rc)               # no false censorship proof
    # the replica's commit malleated the same way: seat 2 still included, replica paid
    rm, rd, rcm, rrv, *_ = _seat(rnd, "replica", 2)
    commits2 = [dict(rcm, pad=0), dict(rcm, sig=_high_s(rcm["sig"]))] + rnd["commits"]
    st, body2, _, ver2 = _close(rnd, commits=commits2)
    assert 2 in [e["seat"] for e in body2["included"]] and _paid(ver2, rm) == SR.DEFAULT_SHARE_WEIGHTS["replica"]
    # a genuinely different body from the same signer for the same seat is equivocation (identical bodies are one)
    other = SR.make_commit(rnd["accts"][m], hd, 1, "contributor", d, 40, c["body"]["start_state_sha"], "salt-2",
                           c["body"]["state_after_sha"])
    st, body3, _, _ = _close(rnd, commits=rnd["commits"] + [other])
    assert _faults(body3, "commit_equivocation", seat=1) and all(e["leaf_signer"] != m for e in body3["included"])
    # a reveal can only reference the body id (wrapper fields do not exist in it)
    assert rv["body"]["commit_id"] == cid


# ================================================================================================ finding 2
def test_f2_crafted_start_state_is_unbound_and_refused(rnd):
    """59bebb0 (p2_state.py): a contributor published a crafted state (m = sign(target), v = 1e-12, t = 1e6); the
    honest replica started from it, the band passed, the steered leaf (cos to target 0.643 vs honest 0.100) was
    included and PAID 4 units, rederive (True, None). Now the start state must be the miner's ledger state."""
    hd, th = rnd["header"], rnd["theta"]
    tk = F.task()
    cm, cd, cc, crv, csalt, _, _ = _seat(rnd, "contributor", 1)
    rm, rd, rcm, rrv, rsalt, _, _ = _seat(rnd, "replica", 1)
    crafted = _crafted_state(th)
    blob = SR.state_blob(crafted)
    ssha = SR.state_sha(blob)
    rows = SR.seat_rows(rnd["epoch_beacon"], len(tk.rows), hd, 1)
    dc, _, _ = F.inner_train(tk, th, rows, hd["h_steps"], state=crafted)
    dr, _, _ = F.inner_train(tk, th, rows, hd["h_steps"], state=crafted, bf16_inputs=True)
    assert V.band_check(dc, dr, param_spec=hd["param_spec"], **hd["band"])[0]     # the attack WOULD pass the band
    commits = [c for c in rnd["commits"] if c["signer"] not in (cm, rm)]
    reveals = [r for r in rnd["reveals"] if r["signer"] not in (cm, rm)]
    leaves = dict(rnd["leaves"])
    blobs = dict(rnd["blobs"], **{ssha: blob})
    for who, d, role, salt in ((cm, dc, "contributor", csalt), (rm, dr, "replica", rsalt)):
        c = SR.make_commit(rnd["accts"][who], hd, 1, role, d, 40, ssha, salt, ssha, cm if role == "replica" else "")
        commits.append(c)
        reveals.append(SR.make_reveal(rnd["accts"][who], hd, c, d, salt))
        leaves[SR.leaf_sha(d)] = d
    st, body, rc, ver = _close(rnd, commits=commits, reveals=reveals, leaves=leaves, blobs=blobs,
                               states=list(blobs))
    assert st == "commit" and SR.leaf_sha(dc) not in [e["leaf_sha"] for e in body["included"]]
    assert _faults(body, "start_state", signer=cm, reason="state_unbound")
    assert _paid(ver, cm) == 0
    assert len(body["included"]) >= 3                                      # reachability: the rest of the round


def test_f2_blob_content_validation():
    """A start-state blob must parse, match the param_spec, be finite with v >= 0 and carry the ledger's t."""
    th, st = F.task().warm_start()
    spec = SR.param_spec_of(th)
    good = SR.state_blob(st)
    assert SR.check_state_blob(good, spec, st["t"]) == (True, "ok")         # reachability
    assert SR.check_state_blob(good, spec, st["t"] + 1) == (False, "t_mismatch")
    assert SR.check_state_blob(SR.state_blob(_crafted_state(th)), spec, st["t"]) == (False, "t_mismatch")
    nan = {"t": st["t"], "m": dict(st["m"]), "v": dict(st["v"])}
    nan["m"] = {k: v.copy() for k, v in st["m"].items()}
    nan["m"]["lora_A"].flat[0] = np.nan
    assert SR.check_state_blob(SR.state_blob(nan), spec, st["t"]) == (False, "non_finite")
    neg = {"t": st["t"], "m": st["m"], "v": {k: v.copy() for k, v in st["v"].items()}}
    neg["v"]["lora_B"].flat[3] = -1.0
    assert SR.check_state_blob(SR.state_blob(neg), spec, st["t"]) == (False, "negative_v")
    assert SR.check_state_blob(b"", spec, 0)[1] == "bad_magic"
    assert SR.check_state_blob(good[:-4], spec, st["t"])[1] == "size_mismatch"
    assert SR.check_state_blob(good + b"\x00" * 4, spec, st["t"])[1] == "size_mismatch"
    wrong = SR.state_blob({"t": st["t"], "m": {"x": np.zeros(3, np.float32)}, "v": {"x": np.zeros(3, np.float32)}})
    assert SR.check_state_blob(wrong, spec, st["t"])[1] == "spec_mismatch"
    assert SR.check_state_blob(good[:12] + b"x" + good[13:], spec, st["t"])[0] is False   # damaged header
    # the documented init is symbolic and fixed by the spec
    assert SR.init_state_id(spec) == SR.init_state_id([[n, s] for n, s in spec]) and SR.fresh_state(spec)["t"] == 0


def test_f2_unpublished_state_is_a_fault_not_a_stall(rnd):
    """A bound start state whose bytes no validator quorum receipted: the holder is dropped with a fault (the round
    never raises on a participant's missing bytes); receipted but not supplied = incomplete record (MissingObject)."""
    cm, cc = _seat(rnd, "contributor", 1)[0], _seat(rnd, "contributor", 1)[2]
    ssha = cc["body"]["start_state_sha"]                                    # every miner shares the warm state here
    st, body, rc, ver = _close(rnd, states=[])                             # no blob receipts at all
    assert st == "void" or all(e["leaf_signer"] != cm for e in body["included"])
    full = F.record(rnd, states=[])
    st, body = F.close(rnd, receipts=full)
    assert st == "void"                                                    # every holder's state is unpublished
    roles = SR.assign_roles(rnd["header"]["beacon"], rnd["header"], rnd["prev"]["registry"])
    _, faults, _, _, _ = SR.evaluate_seats(rnd["header"], roles, rnd["prev"], rnd["commits"], rnd["reveals"], full,
                                           rnd["leaves"], rnd["blobs"])
    assert any(f["kind"] == "start_state" and f["reason"] == "state_unavailable" and f["signer"] == cm
               for f in faults)
    with pytest.raises(SR.MissingObject):
        F.close(rnd, blobs={})                                             # receipted by a quorum, not supplied
    st, body = F.close(rnd)
    assert F.rederive(rnd, body, blobs={})[1]["field"] == "missing_object"
    assert ssha in rnd["blobs"]


def test_f2_multi_round_state_after_binding_and_crafted_ledger_state():
    """Multi-round: the state_after a holder commits in round r is the ONLY state it may start round r+1 from. On
    59bebb0 a start state was any published blob (p2_state.py: crafted state accepted, contributor paid); on 20d0895
    round A's holders could CLAIM the crafted state (t = 1e6) as state_after and next_record bound it into the ledger
    (t = 10 + H); round B then refused those holders (state_invalid_t_mismatch). Round 3 (finding 4): the after-state
    is itself checked in round A: it must be published, carry t = start t + H and pass the band against the replica's
    own after-state, else the holder is faulted, its seat dropped and the ledger KEEPS its previous bound state."""
    tk = F.task()
    th, warm = tk.warm_start()
    first = F.build_round(k=4, n_miners=12, campaign="sr-chain")
    holders = [m for m, (r, s) in first["roles"].items() if r in ("contributor", "spare")]
    crafted = _crafted_state(th)
    csha = F.state_id(crafted)
    rA = F.build_round(k=4, n_miners=12, campaign="sr-chain", after_override={m: crafted for m in holders})
    st, bodyA = F.close(rA)
    verA = F.verified(rA, bodyA)
    assert st == "void" and bodyA["state_updates"] == []                   # every seat's after-state refused
    for m in [m for m, (r, s) in rA["roles"].items() if r == "contributor"]:
        assert _faults(bodyA, "state_after", signer=m, reason="after_invalid_t_mismatch"), m
    recA = SR.next_record(rA["prev"], rA["header"], verA, rA["anchor"])
    assert recA["states"] == rA["prev"]["states"] and csha not in {v[0] for v in recA["states"].values()}
    assert recA["close_sha"] == verA.body_sha and recA["prev"] == SR.record_sha(rA["prev"])
    assert recA["status"] == "void" and recA["voids"] == 1
    # reachability: the same round with honest after-states commits and binds every included holder's after-state
    st, bodyH = F.close(first)
    assert st == "commit" and len(bodyH["state_updates"]) == len(bodyH["included"]) == 4
    # a holder declaring a crafted start that is NOT its ledger state is unbound (chained round 3)
    out = F.run_rounds(n_rounds=3)
    r3 = out[2][0]
    hd3 = r3["header"]
    cm, cd, cc, crv, csalt, _, _ = _seat(r3, "contributor", 1)
    blob = SR.state_blob(crafted)
    lie = SR.make_commit(r3["accts"][cm], hd3, 1, "contributor", cd, 40, csha, csalt, csha)
    lie_rv = SR.make_reveal(r3["accts"][cm], hd3, lie, cd, csalt)
    commits = [x for x in r3["commits"] if x is not cc] + [lie]
    reveals = [x for x in r3["reveals"] if x is not crv] + [lie_rv]
    blobs = dict(r3["blobs"], **{csha: blob})
    st, body, rc, ver = _close(r3, commits=commits, reveals=reveals, blobs=blobs, states=list(blobs))
    assert _faults(body, "start_state", signer=cm, reason="state_unbound") and _paid(ver, cm) == 0


def test_f2_genesis_round_one_starts_from_the_fresh_init():
    """Round 1 = the genesis record (empty ledger): every holder must declare the documented fresh init; a chained
    3-round run from genesis commits each round and advances each holder's t by H."""
    band = {"c_min_ppm": 990_000, "l_max_ppm": 150_000, "ppm_max": 50_000, "elem_atol_exp": 10}
    out = F.run_rounds(n_rounds=3, genesis=True, band=band)
    assert [o[1] for o in out] == ["commit"] * 3
    r1, _, b1, _ = out[0]
    assert {e["start_state_sha"] for e in b1["included"]} == {r1["header"]["init_state_sha"]}
    assert {u[2] for u in b1["state_updates"]} == {5}
    assert max(u[2] for u in out[2][2]["state_updates"]) >= 10            # someone held a seat twice: t = 2H


# ================================================================================================ finding 3
def test_f3_spare_is_compared_only_with_the_assigned_replica():
    """59bebb0 (p4_spares.py): with the contributor absent, a filling spare declared a start state the replica did not
    use, so the honest replica was skipped and a COLLUDING second spare (a 1-ulp nudge) became its comparison: seat 1
    included ('spare', 'spare'), spare paid 4, honest replica unpaid, rederive (True, None)."""
    states = F.per_miner_states(15)
    base = F.build_round(k=4, n_miners=15, miner_states=states)
    roles, th = base["roles"], base["theta"]
    sp = sorted([m for m, (r, s) in roles.items() if r == "spare" and s == 1], key=lambda m: SR._rank(base["header"], m))
    assert len(sp) == 2
    poison = {k: SR.fp32_to_bf16(np.full(th[k].shape, 0.05, np.float32)) for k in th}
    nudge = {k: (v + np.uint16(1)).astype(np.uint16) for k, v in poison.items()}

    def attack(rnd):
        hd = rnd["header"]
        cm = [m for m, (r, s) in roles.items() if r == "contributor" and s == 1][0]
        commits = [c for c in rnd["commits"] if c["signer"] not in [cm] + sp]
        reveals = [r for r in rnd["reveals"] if r["signer"] not in [cm] + sp]
        leaves = dict(rnd["leaves"])
        for who, d in zip(sp, (poison, nudge)):
            ss = SR.bound_state(hd, rnd["prev"], who)[0]                     # the spares' OWN bound states
            salt = F.salt_for(hd, 1, who)
            c = SR.make_commit(rnd["accts"][who], hd, 1, "spare", d, 40, ss, salt, ss)
            commits.append(c)
            reveals.append(SR.make_reveal(rnd["accts"][who], hd, c, d, salt))
            leaves[SR.leaf_sha(d)] = d
        return _close(rnd, commits=commits, reveals=reveals, leaves=leaves)

    rep = [m for m, (r, s) in roles.items() if r == "replica" and s == 1][0]
    # (a) the honest replica recomputed for the seat's holder (spare 1, the best-ranked bound spare): band FAIL
    honest = F.build_round(k=4, n_miners=15, miner_states=states, replica_from={1: sp[0]})
    st, body, rc, ver = attack(honest)
    assert 1 not in [e["seat"] for e in body["included"]]
    # 2026-11-30: a SCREEN band failure only drops the seat; it is never a fault (was: seat_dispute naming both)
    assert {"seat": 1, "reason": "band_fail"} in [{k: d[k] for k in ("seat", "reason")} for d in body["dropped"]]
    assert not _faults(body, "seat_dispute") and not [f for f in body["faults"] if f.get("seat") == 1
                                                      and f["kind"] != "start_state"]
    assert _paid(ver, sp[0]) == _paid(ver, sp[1]) == 0
    assert all(e["replica_role"] == "replica" for e in body["included"])  # never spare vs spare
    # (b) the replica recomputed for (and NAMES) the absent contributor: seat dropped as holder_ineligible, still no
    # spare comparison; round 3 (finding 5) no longer blames the honest replica (20d0895: replica_fault)
    st, body, rc, ver = attack(base)
    assert [d["reason"] for d in body["dropped"] if d["seat"] == 1] == ["holder_ineligible"]
    assert not _faults(body, "replica_fault", seat=1)
    assert _paid(ver, sp[0]) == _paid(ver, sp[1]) == _paid(ver, rep) == 0
    # reachability: the honest spare fills the seat against the honest replica and is paid
    cm = [m for m, (r, s) in roles.items() if r == "contributor" and s == 1][0]
    commits = [c for c in honest["commits"] if c["signer"] != cm]
    reveals = [r for r in honest["reveals"] if r["signer"] != cm]
    st, body, rc, ver = _close(honest, commits=commits, reveals=reveals)
    e1 = [e for e in body["included"] if e["seat"] == 1][0]
    assert e1["leaf_signer"] == sp[0] and e1["replica_signer"] == rep and _paid(ver, sp[0]) == 4


# ================================================================================================ finding 4
def test_f4_withheld_leaf_bytes_never_stop_the_round(rnd):
    """59bebb0 (p3_misc.py a): one spare revealed and withheld its leaf bytes; every closer and validator raised
    MissingObject (the round halted). Now leaf bytes need a receipt quorum; without one the reveal is refused as
    leaf_unavailable with a fault on its signer, and the round closes."""
    sp = [m for m, (r, s) in rnd["roles"].items() if r == "spare"][0]
    sd = _seat(rnd, "spare", rnd["roles"][sp][1])[1]
    cm, cdd = _seat(rnd, "contributor", 3)[0], _seat(rnd, "contributor", 3)[1]
    withheld = {SR.leaf_sha(sd), SR.leaf_sha(cdd)}
    lv = {k: v for k, v in rnd["leaves"].items() if k not in withheld}
    rc = F.record(rnd, leaves=set(lv))                                     # nobody receipts the withheld bytes
    st, body = F.close(rnd, leaves=lv, receipts=rc)
    assert st == "commit" and 3 not in [e["seat"] for e in body["included"]]
    assert _faults(body, "leaf_unavailable", signer=sp) and _faults(body, "leaf_unavailable", signer=cm)
    assert {r["reason"] for r in body["refused"] if r["signer"] in (sp, cm)} == {"leaf_unavailable"}
    assert F.rederive(rnd, body, receipts=rc, leaves=lv)[0] is True
    # bytes a validator quorum DID receipt but the evaluator lacks: the record is incomplete (held by validators)
    with pytest.raises(SR.MissingObject):
        F.close(rnd, leaves=lv)
    st, honest = F.close(rnd)
    assert F.rederive(rnd, honest, leaves=lv)[1]["field"] in ("missing_object", "leaf_missing_or_sha")


# ================================================================================================ finding 5
def test_f5_receipt_set_is_frozen_and_omission_provable(rnd):
    """59bebb0 (p3_misc.py e): A@99, B@101, C@101 closed seat 4 in; validator C later signed a second, earlier receipt
    and the SAME body stopped re-deriving ((False, 'included')). Now the body freezes its receipt set: rederive gives
    the same verdict whatever arrives later; receipts after D3 + grace are refused; an omitted on-time receipt that
    changes the close is provable with close_omits_receipt."""
    hd = rnd["header"]
    c5, r5 = _seat(rnd, "contributor", 4)[2], _seat(rnd, "contributor", 4)[3]
    others = [r for r in rnd["reveals"] if r is not r5]
    A, B, C = rnd["vals"]
    rid = SR.obj_id(r5)
    rc_ok = F.record(rnd, reveals=others) + [SR.make_receipt(A, hd, "reveal", rid, 99),
                                             SR.make_receipt(B, hd, "reveal", rid, 101),
                                             SR.make_receipt(C, hd, "reveal", rid, 101)] \
        + F.receipts_for(hd, rnd["vals"], "leaf", r5["body"]["leaf_sha"], 150)
    st, body = F.close(rnd, receipts=rc_ok)
    assert 4 in [e["seat"] for e in body["included"]] and F.rederive(rnd, body, receipts=rc_ok)[0] is True
    late = SR.make_receipt(C, hd, "reveal", rid, 99)
    assert F.rederive(rnd, body, receipts=rc_ok + [late])[0] is True       # frozen: later receipts change nothing
    kw = dict(prev_record=rnd["prev"], anchor=rnd["anchor"], commits=rnd["commits"], reveals=rnd["reveals"], receipts=rc_ok + [late],
              leaves=rnd["leaves"], blobs=rnd["blobs"], theta=rnd["theta"])
    # documented limit: a validator BACK-DATING a receipt after the close is indistinguishable from an omitted one
    # round 3 (finding 7): the result is ADVISORY evidence (V.Advisory), never a verdict (was True / False)
    assert isinstance(V.close_omits_receipt(body, hd, late, **kw), V.Advisory)
    assert V.close_omits_receipt(body, hd, rc_ok[0], **kw) is None          # an included receipt proves nothing
    after = SR.make_receipt(C, hd, "reveal", rid, hd["d_close"] + hd["receipt_grace"] + 1)
    assert SR.receipt_problem(hd, after) == "after_cutoff"
    assert V.close_omits_receipt(body, hd, after, **kw) is None
    assert SR.receipt_id(after) not in body["receipt_ids"] and len(body["receipt_ids"]) == len(
        SR.canonical_receipts(hd, rc_ok, rnd["commits"], rnd["reveals"]))                  # round 4: the canonical set
    # the frozen set is bound: tampering with it, or omitting a listed receipt, never verifies
    tam = dict(body, receipt_ids=body["receipt_ids"][1:])
    assert F.rederive(rnd, tam, receipts=rc_ok)[1]["field"] == "receipt_root"
    assert F.rederive(rnd, body, receipts=rc_ok[1:])[1]["field"] == "missing_receipt"
    # an honest close with an omitted QUORUM of on-time receipts (closer censoring) is provable
    cut = [x for x in rc_ok if not (x["body"]["kind"] == "commit" and x["body"]["obj"] == SR.obj_id(c5))]
    st, censored = F.close(rnd, receipts=cut)
    omitted = [x for x in rc_ok if x not in cut]
    assert isinstance(V.close_omits_receipt(censored, hd, omitted, **dict(kw, receipts=rc_ok)), V.Advisory)


# ================================================================================================ finding 6
def test_f6_receipt_min_is_a_protocol_constant():
    """59bebb0 (p3_misc.py b): make_header(receipt_min=3) of 3 validators was accepted, so ONE validator could
    withhold its receipt and censor anything. Now receipt_min = floor(n/2)+1, fixed; duplicates and validator keys
    that are miners are refused. Round 4: the miner set comes from the round's anchor and validator keys are EXCLUDED
    from it (round_miners), so a validator registered as a miner never holds a role and cannot brick the round."""
    rnd = F.build_round(k=4, n_miners=8, n_agg=0)
    hd, prev = rnd["header"], rnd["prev"]
    # round 3: a header takes only (previous record, parameter set); validators live in the parameter set
    kw = dict(param_spec=hd["param_spec"], k=4, d_commit=100, d_close=200, h_steps=5, rows_per_step=8,
              epoch_beacon=hd["epoch_beacon"], max_screen_seats=hd["max_screen_seats"], band=hd["band"])
    vals = [v.address for v in rnd["vals"]]
    assert SR.make_header(prev, SR.make_params(validators=vals, n_agg=0, **kw),
                          rnd["anchor"])["receipt_min"] == 2                                    # reachability
    with pytest.raises(TypeError):
        SR.make_params(validators=vals, receipt_min=3, **kw)
    for bad in (3, 1):
        with pytest.raises(ValueError):
            SR.validate_header(dict(hd, receipt_min=bad))
    with pytest.raises(ValueError):
        SR.make_params(validators=vals + [vals[0].upper().replace("0X", "0x")], **kw)    # duplicate key
    bad_prm = SR.make_params(validators=vals[:2] + [prev["registry"][0]], n_agg=0, **kw)   # a validator is a miner
    bad_prev = SR.make_record(prev["campaign"], prev["r"], prev["prev"], prev["registry"], prev["states"],
                              params_sha=SR.params_sha(prev["campaign"], bad_prm),
                              theta_next_root=prev["theta_next_root"], status=prev["status"])
    assert prev["registry"][0] not in SR.round_miners(rnd["anchor"], bad_prm["validators"])   # never a miner role
    with pytest.raises(SR.NoRound):                                    # 7 non-validator miners < 2K: a no-round
        SR.make_header(bad_prev, bad_prm, rnd["anchor"])
    with pytest.raises(ValueError):
        SR.validate_header(dict(hd, validators=sorted(hd["validators"] + [hd["validators"][0]])))
    sneaky = sorted(vals[:2] + [prev["registry"][0]])
    forged = dict(hd, validators=sorted(v.lower() for v in sneaky))
    with pytest.raises(ValueError):
        SR.validate_header(forged, rnd["anchor"])


# ================================================================================================ finding 7
def test_f7_replica_cannot_deny_a_contributor_for_free(rnd):
    """59bebb0 (p3_misc.py d): a replica declared another start state; seat 3 was dropped as state_mismatch and
    NO fault was recorded (free griefing). Now the replica gets a replica_fault (and no pay); the contributor is
    not faulted."""
    hd = rnd["header"]
    cm = _seat(rnd, "contributor", 3)[0]
    rm, rd, rcm, rrv, rsalt, _, _ = _seat(rnd, "replica", 3)
    fake = "ee" * 32
    c4 = SR.make_commit(rnd["accts"][rm], hd, 3, "replica", rd, 40, fake, rsalt, fake, cm)
    r4 = SR.make_reveal(rnd["accts"][rm], hd, c4, rd, rsalt)
    cases = {
        "state_mismatch": ([c for c in rnd["commits"] if c is not rcm] + [c4],
                           [r for r in rnd["reveals"] if r is not rrv] + [r4]),
        "no_reveal": (rnd["commits"], [r for r in rnd["reveals"] if r is not rrv]),
        "no_commit": ([c for c in rnd["commits"] if c is not rcm], [r for r in rnd["reveals"] if r is not rrv]),
    }
    for reason, (commits, reveals) in cases.items():
        st, body, rc, ver = _close(rnd, commits=commits, reveals=reveals)
        assert [d["reason"] for d in body["dropped"] if d["seat"] == 3] == ["replica_fault"], reason
        assert _faults(body, "replica_fault", seat=3, signer=rm, reason=reason), reason
        assert not [f for f in body["faults"] if cm in (f.get("signer"), f.get("leaf_signer"))], reason
        assert _paid(ver, rm) == 0 and _paid(ver, cm) == 0, reason


# ================================================================================================ finding 8
def test_f8_bit_identical_replica_passes_and_ordering_holds(rnd):
    """59bebb0 (p3_misc.py c): an honest replica on identical hardware produced the contributor's exact bytes; the
    seat was dropped (duplicate_leaf -> 'no_replica') and the contributor went unpaid. Now an identical leaf is a
    PASS; the guarantee that makes it safe is ordering: a replica commit receipted after D1, or a reveal receipted
    at or before D1, is refused."""
    hd = rnd["header"]
    cm, dc, cc, crv, csalt, _, _ = _seat(rnd, "contributor", 2)
    rm, rd, rcm, rrv, rsalt, _, _ = _seat(rnd, "replica", 2)
    crep = SR.make_commit(rnd["accts"][rm], hd, 2, "replica", dc, 40, cc["body"]["start_state_sha"], rsalt,
                          rcm["body"]["state_after_sha"], cm)
    rrep = SR.make_reveal(rnd["accts"][rm], hd, crep, dc, rsalt)
    commits = [c for c in rnd["commits"] if c is not rcm] + [crep]
    reveals = [r for r in rnd["reveals"] if r is not rrv] + [rrep]
    st, body, rc, ver = _close(rnd, commits=commits, reveals=reveals)
    assert 2 in [e["seat"] for e in body["included"]]
    assert _paid(ver, cm) == 4 and _paid(ver, rm) == 2
    # the copy would have to be committed AFTER the contributor's reveal opened: a commit receipted after D1
    st, late, _, ver2 = _close(rnd, commits=commits, reveals=reveals, ct=lambda c: 101 if c is crep else 10)
    assert any(r["obj"] == SR.obj_id(crep) and r["reason"] == "commit_after_deadline" for r in late["refused"])
    assert 2 not in [e["seat"] for e in late["included"]] and _paid(ver2, rm) == 0
    # and the contributor's bytes are not public before D1: a reveal receipted at or before D1 is refused
    st, early, _, _ = _close(rnd, commits=commits, reveals=reveals, rt=lambda r: 100 if r is crv else 150)
    assert any(r["obj"] == SR.obj_id(crv) and r["reason"] == "reveal_before_deadline" for r in early["refused"])


# ================================================================================================ finding 9
def test_f9_beacon_reference_and_miner_set_fixed_by_rule(rnd):
    """59bebb0: rederive took finalized_ref and miners as free arguments checked only against the header the
    closer wrote, so the header author could pick any reference that ground a favourable beacon. Now the reference is
    the previous round's record (its hash). Round 4: the beacon and the miner set come from the round's EXTERNAL
    ANCHOR; a header with any other randomness is self-consistent but not bound to the anchor."""
    hd, prev = rnd["header"], rnd["prev"]
    assert hd["beacon_ref"] == SR.record_sha(prev) and hd["r"] == prev["r"] + 1
    params = inspect.signature(V.rederive).parameters                     # round 3: no __wrapped__ (finding 9)
    assert "finalized_ref" not in params and "miners" not in params and "prev_record" in params
    assert "miners" not in inspect.signature(SR.close_round).parameters
    assert hd["beacon"] == SR.derive_beacon(hd["campaign"], hd["r"], rnd["anchor"])
    ground = dict(hd, anchor_randomness="cd" * 32)
    ground["beacon"] = SR._beacon(ground["campaign"], ground["r"], ground["anchor_randomness"])
    ground["closer"] = SR.derive_closer(ground["beacon"], ground["validators"])
    SR.validate_header(ground)                                             # self-consistent on its own ...
    with pytest.raises(ValueError):
        SR.validate_header(ground, rnd["anchor"])                          # ... but not bound to the anchor
    with pytest.raises(ValueError):
        SR.close_round(ground, prev, rnd["commits"], rnd["reveals"], rnd["receipts"], rnd["leaves"], rnd["blobs"],
                       200, rnd["theta"], header_sig=rnd["header_sig"], anchor=rnd["anchor"])
    with pytest.raises(ValueError):
        SR.check_prev(dict(hd, beacon_ref="cd" * 32), prev)                 # the chain link is fixed too
    wrong_r = SR.make_record(prev["campaign"], prev["r"] + 1, prev["prev"], prev["registry"], {},
                             params_sha=prev["params_sha"], theta_next_root=prev["theta_next_root"])
    with pytest.raises(ValueError):
        SR.check_prev(dict(hd, beacon_ref=SR.record_sha(wrong_r)), wrong_r)


# ================================================================================================ finding 10
def test_f10_every_public_function_is_gated(monkeypatch):
    """59bebb0 (p3_misc.py f): with the flag off derive_close, evaluate_seats, payable, band_check and verify_commit
    still ran ({'derive_close': 'commit', ...}). Now EVERY public function of both modules refuses."""
    fns = []
    for mod in (SR, V):
        for name, obj in inspect.getmembers(mod, inspect.isfunction):
            if not name.startswith("_") and obj.__module__ == mod.__name__ and name not in ("mode", "require_on"):
                fns.append((mod.__name__, name, obj))
    assert len(fns) >= 60
    assert all(getattr(fn, "__shared_round_gated__", False) for _, _, fn in fns)
    monkeypatch.delenv(SR.MODE_ENV, raising=False)
    for modname, name, fn in fns:
        with pytest.raises(SR.SharedRoundOff):
            fn()
    monkeypatch.setenv(SR.MODE_ENV, "shadow")
    assert SR.canonical([1]) == b"[1]"                                     # reachability with the flag on


# ================================================================================================ finding 11
def test_f11_epoch_beacon_is_a_bound_header_field(rnd):
    """59bebb0: seat_rows took any epoch_beacon (not a header field), so rows were not bound by the round."""
    hd = rnd["header"]
    tk = F.task()
    rows = SR.seat_rows(hd["epoch_beacon"], len(tk.rows), hd, 1)            # reachability
    assert len(rows) == hd["h_steps"] * hd["rows_per_step"]
    with pytest.raises(ValueError):
        SR.seat_rows("99" * 32, len(tk.rows), hd, 1)
    with pytest.raises(ValueError):
        SR.validate_header(dict(hd, epoch_beacon="not-hex"))
    assert SR.header_sha(dict(hd, epoch_beacon="99" * 32)) != SR.header_sha(hd)


# ================================================================================================ finding 12
def test_f12_payouts_take_only_a_sealed_verified_close(rnd):
    """59bebb0: share_lines / spot_results trusted any body dict. Now they take only the sealed object rederive
    returns: it cannot be constructed elsewhere, it is immutable, and its body is a fresh copy of the sealed bytes."""
    st, body = F.close(rnd)
    ok, ver = F.rederive(rnd, body)
    assert ok and isinstance(ver, SR.Verified) and len(SR.share_lines(ver, {}, 1000)) == 8   # reachability
    with pytest.raises(TypeError):
        SR.Verified(object(), body)
    with pytest.raises(TypeError):
        SR.share_lines(body, {}, 1000)
    with pytest.raises(TypeError):
        V.spot_results(body)
    with pytest.raises(TypeError):
        SR.canary_verdict(body, "PASS")
    with pytest.raises(AttributeError):
        ver.body_sha = "00" * 32
    b = ver.body
    b["included"][0]["leaf_signer"] = "0xCLOSER"
    assert ver.body["included"][0]["leaf_signer"] != "0xCLOSER"            # mutation of a copy changes nothing
    assert SR.share_lines(ver, {}, 1000) == SR.share_lines(F.verified(rnd, body), {}, 1000)
