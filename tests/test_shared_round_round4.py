"""Security review round 4 (2026-11-29) regressions for neura_l1.shared_round (slice 1, CPU-only, default off).

Root cause of round 4's two HIGH findings: the round derived its own RANDOMNESS (beacon from the previous record's
hash, which includes the receipt set a validator / closer controls) and its own MINER REGISTRY (a closer-chosen
next_registry) from data its participants control. Fix: both come from an EXTERNAL ANCHOR (slice 2: a finalized
neura_l1 lane step after round r-1's close; here StubAnchor). Every test names the a2c5fca probe output it reproduces
(scratchpad/sr4/p*.py) and checks the attack is blocked, next to a reachability check that the honest path still works.
"""
from __future__ import annotations

import inspect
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

GEN_BAND = {"c_min_ppm": 990_000, "l_max_ppm": 150_000, "ppm_max": 50_000, "elem_atol_exp": 10}
# From the FRESH init the first AdamW steps differ more between the fp32 holder and the bf16-input replica (measured
# on round 1 from genesis: max |dv|/v 0.157, max |dm|/sqrt(v) 0.379 vs 0.028 / 0.115 warm), so a genesis chain uses a
# looser after-state band, like GEN_BAND for leaves. Both are E0 placeholders (the GLM bands are unmeasured).
GEN_STATE_BAND = dict(SR.DEFAULT_STATE_BAND, v_rtol_ppm=400_000, m_vtol_ppm=800_000)   # 2026-11-30: unused by rounds


@pytest.fixture(scope="module")
def rnd():
    return F.build_round(k=4, n_miners=12, campaign="r4")


def _seat(r, role, seat):
    return r["by_role"][role][seat][0]


def _faults(body, kind, **match):
    return [f for f in body["faults"] if f["kind"] == kind and all(f.get(k) == v for k, v in match.items())]


def _paid(ver):
    return {ln["miner"] for ln in SR.share_lines(ver, {}, 10 ** 9)}


def _anchor(campaign, r, n=12):
    return SR.StubAnchor(campaign, [F.addr(i) for i in range(n)]).anchor(r)


# ================================================================================================ F1 (p1)
def test_r4f1_junk_receipts_cannot_grind_the_beacon_or_the_close(rnd):
    """a2c5fca p1: "closer keeps closing after 1 tries; canonical_close picks ground close: True flag superseded";
    "target miner ground into contributor seat 1 after 4 tries". The closer added junk receipts (its own key,
    arbitrary objects): every variant re-derived, each moved beacon_{r+1}. Now junk receipts are refused from the
    canonical set (the close body is byte-identical), and the next beacon comes from the next anchor whatever the
    record holds."""
    hd = rnd["header"]
    st, body = F.close(rnd)
    ver = F.verified(rnd, body)
    rec = SR.next_record(rnd["prev"], hd, ver, rnd["anchor"])
    a2 = _anchor("r4", 2)
    h2 = SR.make_header(rec, rnd["params"], a2)
    closer = F.closer_acct(hd, rnd["vals"])
    for i in range(1, 25):
        junk = [SR.make_receipt(closer, hd, "blob", SR._sha(b"junk%d" % i), 0),
                SR.make_receipt(closer, hd, "commit", SR._sha(b"jc%d" % i), 0),
                SR.make_receipt(closer, hd, "leaf", SR._sha(b"jl%d" % i), 0)]
        rc = rnd["receipts"] + junk
        st2, b2 = F.close(rnd, receipts=rc)
        assert b2 == body                                                 # junk is not counted, not included
        ok, v2 = F.rederive(rnd, b2, receipts=rc)
        assert ok and v2.body_sha == ver.body_sha
        rec2 = SR.next_record(rnd["prev"], hd, v2, rnd["anchor"])
        h22 = SR.make_header(rec2, rnd["params"], a2)
        assert h22["beacon"] == h2["beacon"] and h22["closer"] == h2["closer"]
        # a body that DOES freeze junk receipt ids never re-derives (the frozen set must be the canonical set)
        ids = sorted(body["receipt_ids"] + [SR.receipt_id(junk[0])])
        forged = dict(body, receipt_ids=ids, receipt_root=SR.merkle_root(ids))
        assert F.rederive(rnd, forged, receipts=rc)[1]["field"] == "receipt_ids"
    # the beacon does not depend on the record at all: a different (void) record of round 1 gives the SAME beacon
    rcv = F.record(rnd, reveals=[])
    stv, bv = F.close(rnd, receipts=rcv)
    recv = SR.next_record(rnd["prev"], hd, F.verified(rnd, bv, receipts=rcv), rnd["anchor"])
    assert SR.record_sha(recv) != SR.record_sha(rec)
    assert SR.make_header(recv, rnd["params"], a2)["beacon"] == h2["beacon"]
    # positive control: another anchor randomness DOES move the beacon
    other = SR.StubAnchor("r4", [F.addr(i) for i in range(12)], seed="another-lane").anchor(2)
    assert SR.make_header(rec, rnd["params"], other)["beacon"] != h2["beacon"]


def test_r4f1_canonical_receipt_set_is_bounded_and_earliest(rnd):
    """The canonical set keeps at most one receipt per (validator, kind, obj), the EARLIEST t, only for objects the
    record references and a quorum receipted; its size is bounded by validators x referenced objects."""
    hd = rnd["header"]
    m, d, c, rv, *_ = _seat(rnd, "contributor", 1)
    later = [SR.make_receipt(v, hd, "commit", SR.obj_id(c), 50) for v in rnd["vals"]]   # same objects, later t
    can = SR.canonical_receipts(hd, rnd["receipts"] + later, rnd["commits"], rnd["reveals"])
    assert SR.receipt_id(later[0]) not in {SR.receipt_id(x) for x in can}
    assert can == SR.canonical_receipts(hd, rnd["receipts"], rnd["commits"], rnd["reveals"])
    ref = SR.referenced_objects(hd, rnd["commits"], rnd["reveals"])
    assert len(can) <= len(hd["validators"]) * len(ref)
    keys = [(x["body"]["validator"], x["body"]["kind"], x["body"]["obj"]) for x in can]
    assert len(keys) == len(set(keys))
    # an object only a minority receipted is not in the set (its receipts can never change an outcome)
    one = [x for x in rnd["receipts"] if not (x["body"]["obj"] == SR.obj_id(c)
                                              and x["body"]["validator"] != rnd["vals"][0].address.lower())]
    can1 = SR.canonical_receipts(hd, one, rnd["commits"], rnd["reveals"])
    assert all(x["body"]["obj"] != SR.obj_id(c) for x in can1)


def test_r4f1_outcome_equal_closes_are_not_flagged(rnd):
    """a2c5fca p1: canonical_close flagged the honest close "superseded" by a ground variant with more receipts.
    Now outcome-equal closes are interchangeable (lowest body hash, no flag)."""
    st, body = F.close(rnd)
    ver = F.verified(rnd, body)
    c = SR.obj_id(_seat(rnd, "contributor", 2)[2])
    v0 = rnd["vals"][0].address.lower()
    rc = [x for x in rnd["receipts"] if not (x["body"]["obj"] == c and x["body"]["validator"] == v0)]
    st2, b2 = F.close(rnd, receipts=rc)
    v2 = F.verified(rnd, b2, receipts=rc)
    assert v2.body_sha != ver.body_sha and V.close_outcome(b2) == V.close_outcome(body)
    best, flag = V.canonical_close(ver, v2)
    assert flag is None and best.body_sha == min(ver.body_sha, v2.body_sha)


def test_r4f1_wrongly_void_close_is_refuted(rnd):
    """A closer that freezes an EMPTY (or below-quorum) receipt set gets a Verified void. It states its reason;
    close_wrongly_void (Advisory, never a penalty) refutes it with the quorum receipts, and canonical_close prefers the
    refuting commit (different outcome, larger set)."""
    hd = rnd["header"]
    st, vbody = F.close(rnd, receipts=[])
    assert st == "void" and "quorum" in vbody["reason"]
    ok, vv = F.rederive(rnd, vbody, receipts=[])
    assert ok
    kw = dict(prev_record=rnd["prev"], anchor=rnd["anchor"], commits=rnd["commits"], reveals=rnd["reveals"],
              leaves=rnd["leaves"], blobs=rnd["blobs"], theta=rnd["theta"])
    adv = V.close_wrongly_void(vbody, hd, rnd["receipts"], **kw)
    assert isinstance(adv, V.Advisory) and adv.kind == "close_wrongly_void"
    st, cbody = F.close(rnd)
    vc = F.verified(rnd, cbody)
    assert V.canonical_close(vv, vc) == (vc, "superseded")
    assert V.close_wrongly_void(cbody, hd, rnd["receipts"], **kw) is None          # not a void
    # an honest void (every holder withheld its reveal) is not refuted by the receipts that exist
    rcw = F.record(rnd, reveals=[])
    st, hv = F.close(rnd, receipts=rcw)
    assert st == "void" and V.close_wrongly_void(hv, hd, rcw, **kw) is None
    with pytest.raises(TypeError):
        SR.share_lines(adv, {}, 1)


# ================================================================================================ F2 (p3, p5)
def test_r4f2_registry_comes_only_from_the_anchor():
    """a2c5fca p3: an all-sybil next registry was accepted by the closer's header and round 2's roles were all held by
    sybils. Now there is no next-registry input at all: round r's miners are its anchor's finalized registry, and a
    header / record built against any other anchor does not verify against the real one."""
    assert "next_registry" not in inspect.signature(SR.make_header).parameters
    assert not hasattr(SR, "make_registry")
    th, _ = F.task().warm_start()
    miners = [F.addr(i) for i in range(12)]
    prm = F.params(th)
    cfg, g, pin = F.genesis("sr-p3", th, miners, prm)
    sybils = [F.addr(i, tag="sybil") for i in range(12)]
    real = SR.StubAnchor("sr-p3", miners).anchor(1)
    fake = SR.make_anchor("sr-p3", 1, real["lane_step_sha"], real["randomness"], sybils)
    h_real, h_fake = SR.make_header(g, prm, real), SR.make_header(g, prm, fake)
    with pytest.raises(ValueError):
        SR.validate_header(h_fake, real)
    vals = F.validators()
    sig = SR.sign_header(F.closer_acct(h_fake, vals), h_fake)["sig"]
    with pytest.raises(ValueError):
        SR.close_round(h_fake, g, [], [], [], {}, {}, 300, th, header_sig=sig, anchor=real)
    st, body = SR.close_round(h_fake, g, [], [], [], {}, {}, 300, th, header_sig=sig, anchor=fake)
    ok, why = V.rederive(body, h_fake, header_sig=sig, prev_record=g, anchor=real,
                         validators=[v.address for v in vals], commits=[], reveals=[], receipts=[], leaves={},
                         blobs={}, theta=th)
    assert not ok and why["field"] == "anchor"
    # reachability: against the real anchor the round is closable and its record chains with the real anchor only
    sig_r = SR.sign_header(F.closer_acct(h_real, vals), h_real)["sig"]
    st, body = SR.close_round(h_real, g, [], [], [], {}, {}, 300, th, header_sig=sig_r, anchor=real)
    ok, ver = V.rederive(body, h_real, header_sig=sig_r, prev_record=g, anchor=real,
                         validators=[v.address for v in vals], commits=[], reveals=[], receipts=[], leaves={},
                         blobs={}, theta=th)
    assert ok
    rec1 = SR.next_record(g, h_real, ver, real)
    assert rec1["registry"] == sorted(miners) and SR.check_chain([g, rec1], cfg, pin, [real])
    with pytest.raises(ValueError):
        SR.check_chain([g, rec1], cfg, pin, [fake])


def test_r4f2_empty_registry_is_a_no_round_never_a_brick():
    """a2c5fca p5: "empty next registry accepted; chain ok: True registry len 0" then "round 2 cannot close, not
    even void". Now an anchor registry below 2K + n_agg is a documented NO-ROUND (record produced, ledger and model
    unchanged) and the campaign continues with the next anchor."""
    th, _ = F.task().warm_start()
    miners = [F.addr(i) for i in range(12)]
    prm = F.params(th)
    cfg, g, pin = F.genesis("sr-p5", th, miners, prm)
    stub = SR.StubAnchor("sr-p5", miners)
    stub.set_registry(1, [])
    a1 = stub.anchor(1)
    with pytest.raises(SR.NoRound):
        SR.make_header(g, prm, a1)
    rec1 = SR.noround_record(g, prm, a1)
    assert rec1["status"] == "noround" and rec1["registry"] == [] and rec1["states"] == g["states"]
    assert rec1["theta_next_root"] == g["theta_next_root"] and SR.check_chain([g, rec1], cfg, pin, [a1])
    with pytest.raises(ValueError):
        SR.noround_record(g, prm, stub.anchor(2))                          # wrong round
    with pytest.raises(ValueError):
        SR.noround_record(g, prm, SR.StubAnchor("sr-p5", miners).anchor(1))   # a round was possible: not a no-round
    # a validator registered as a miner is excluded, never bricks: 2K + n_agg - 1 real miners + 1 validator key
    stub.set_registry(1, miners[:9] + [prm["validators"][0]])
    with pytest.raises(SR.NoRound):
        SR.make_header(g, prm, stub.anchor(1))
    # the campaign continues: round 2's anchor carries a full registry and the round closes (void here: no work)
    a2 = stub.anchor(2)
    h2 = SR.make_header(rec1, prm, a2)
    vals = F.validators()
    sig2 = SR.sign_header(F.closer_acct(h2, vals), h2)["sig"]
    st, body = SR.close_round(h2, rec1, [], [], [], {}, {}, 300, th, header_sig=sig2, anchor=a2)
    ok, ver = V.rederive(body, h2, header_sig=sig2, prev_record=rec1, anchor=a2,
                         validators=[v.address for v in vals], commits=[], reveals=[], receipts=[], leaves={},
                         blobs={}, theta=th)
    assert st == "void" and ok
    rec2 = SR.next_record(rec1, h2, ver, a2)
    assert SR.check_chain([g, rec1, rec2], cfg, pin, [a1, a2])
    # a forged no-round for a round that had enough miners never chains
    forged = dict(rec1, registry=SR.round_miners(SR.StubAnchor("sr-p5", miners).anchor(1), prm["validators"]))
    with pytest.raises(ValueError):
        SR.check_chain([g, forged], cfg, pin, [SR.StubAnchor("sr-p5", miners).anchor(1)])


# ================================================================================================ F3 (p4)
def test_r4f3_replica_cannot_grief_the_holder_alone(rnd):
    """a2c5fca p4: the replica committed an after-state with negated m; the HOLDER got the state_after fault and lost
    its pay while the replica was unblamed. Round 4 made it a symmetric state_dispute. 2026-11-30 (determinism
    classes): the after-state band is RETIRED; on this SCREEN seat (undeclared = singleton classes) the replica's
    after-state is not compared at all, so a crafted replica after-state cannot touch the holder: the holder is
    included, paid and its own after-state enters the ledger marked UNVERIFIED; nobody gets a state fault."""
    holder = _seat(rnd, "contributor", 1)[0]
    rep = _seat(rnd, "replica", 1)[0]
    st_rep = rnd["by_role"]["replica"][1][0][5]
    bad = {"t": st_rep["t"], "m": {k: (-v).astype(np.float32) for k, v in st_rep["m"].items()},
           "v": {k: v.copy() for k, v in st_rep["v"].items()}}
    r1 = F.build_round(k=4, n_miners=12, campaign="r4", after_override={rep: bad})
    st, body = F.close(r1)
    ver = F.verified(r1, body)
    e1 = [e for e in body["included"] if e["seat"] == 1][0]
    assert e1["tier"] == "screen" and e1["leaf_signer"] == holder and e1["replica_signer"] == rep
    assert not [d for d in body["dropped"] if d["seat"] == 1]
    assert not _faults(body, "state_after", signer=holder) and not _faults(body, "state_dispute")
    assert holder in _paid(ver)
    hc = _seat(r1, "contributor", 1)[2]
    assert [holder, hc["body"]["state_after_sha"], r1["prev"]["states"][holder][1] + 5] in body["state_updates"]
    rec = SR.next_record(r1["prev"], r1["header"], ver, r1["anchor"])
    assert rec["states"][holder][0] == hc["body"]["state_after_sha"] and holder in rec["unverified"]
    assert not [f for f in rec["faults"] if f[1] == holder]
    # reachability: all four seats commit, bind and pay
    assert st == "commit" and len(body["included"]) == 4
    assert not SR.lineage_verified(rec, holder)                    # screen tier: the lineage stays unverified


def test_r4f3_exact_tier_compares_after_states_by_sha():
    """REVIEW FIX 2026-11-30 (item 8): on an EXACT seat the after-states ARE compared again, by sha: the in-class
    replica commits a crafted after-state (negated m). The pair is not bit-equal, so the seat is DROPPED with
    seat_mismatch evidence naming both (no fault on either: item 3), neither is paid for the seat, the holder keeps its
    previous bound state; the other three seats are unharmed and verified."""
    ga, gb = F.gpu_class("gpu-A"), F.gpu_class("gpu-B")
    cls = {m: (ga if i < 8 else gb) for i, m in enumerate(F.miner_addrs(16))}
    r0 = F.build_round(k=4, n_miners=16, campaign="r4x", classes=cls, max_screen_seats=1)
    c1 = SR.seat_checkers(r0["header"], r0["roles"])[1]
    holder, rep = c1["contributor"], c1["replica"]
    st_rep = [x for x in r0["by_role"]["replica"][1] if x[0] == rep][0][5]
    bad = {"t": st_rep["t"], "m": {k: (-v).astype(np.float32) for k, v in st_rep["m"].items()},
           "v": {k: v.copy() for k, v in st_rep["v"].items()}}
    r1 = F.build_round(k=4, n_miners=16, campaign="r4x", classes=cls, max_screen_seats=1, after_override={rep: bad})
    st, body = F.close(r1)
    ver = F.verified(r1, body)
    assert [d["reason"] for d in body["dropped"] if d["seat"] == 1] == ["seat_mismatch"]
    ev = _faults(body, "seat_mismatch", seat=1, leaf_signer=holder, replica_signer=rep)
    assert ev and ev[0]["leaf_sha"] == ev[0]["replica_sha"] and ev[0]["leaf_after_sha"] != ev[0]["replica_after_sha"]
    assert not [f for f in body["faults"] if f["kind"] != "seat_mismatch"]
    assert holder not in _paid(ver) and rep not in _paid(ver)
    assert holder not in [u[0] for u in body["state_updates"]]
    rec = SR.next_record(r1["prev"], r1["header"], ver, r1["anchor"])
    assert rec["states"][holder] == r1["prev"]["states"][holder]
    assert st == "commit" and len(body["included"]) == 3 and all(e["verified"] for e in body["included"])


# ================================================================================================ F4 (p2)
def _cp(s):
    return {"t": s["t"], "m": {k: v.copy() for k, v in s["m"].items()}, "v": {k: v.copy() for k, v in s["v"].items()}}


def test_r4f4_after_state_compared_per_element_in_fp32(rnd):
    """a2c5fca p2: the after-state band went through bf16 and the fixed-point clamp, so (a) values above 2^-3 set to
    3e38 and (b) every v below 2^-41 zeroed (the Adam step there becomes m / eps) both passed. Now m and v are compared
    per element in fp32 with relative + absolute tolerance (E0 placeholders): both tamperings fail, honest replicas
    pass."""
    hd = rnd["header"]
    h, r = _seat(rnd, "contributor", 1)[5], _seat(rnd, "replica", 1)[5]
    assert SR.state_band_ok(hd, h, r) and SR.state_band_ok(hd, r, r)      # reachability: honest replica passes
    a = _cp(r)
    for k in a["v"]:
        a["v"][k] = np.where(a["v"][k] >= 0.125, 3e38, a["v"][k]).astype(np.float32)
        a["v"][k].ravel()[0] = 3e38
    assert not SR.state_band_ok(hd, a, r)
    rng = np.random.default_rng(0)
    S = {"t": r["t"], "m": {}, "v": {}}
    for nm, shp in hd["param_spec"]:
        n = int(np.prod(shp))
        S["v"][nm] = (10.0 ** rng.uniform(-16, -1, n)).astype(np.float32).reshape(shp)
        S["m"][nm] = (rng.standard_normal(n) * np.sqrt(S["v"][nm].ravel())).astype(np.float32).reshape(shp)
    assert SR.state_band_ok(hd, _cp(S), S)
    X = _cp(S)
    for k in X["v"]:
        X["v"][k] = np.where(X["v"][k] < 2.0 ** -41, 0, X["v"][k]).astype(np.float32)        # (b')
    assert not SR.state_band_ok(hd, X, S)
    Y, S2 = _cp(S), _cp(S)
    nm0 = hd["param_spec"][0][0]
    S2["v"][nm0].ravel()[0] = 0.2
    Y["v"][nm0].ravel()[0] = 3e38                                           # (a')
    assert not SR.state_band_ok(hd, Y, S2)
    Z = _cp(r)
    Z["m"][nm0] = -Z["m"][nm0]                                              # m sign flip
    assert not SR.state_band_ok(hd, Z, r)
    for bad in (np.nan, np.inf, -1e-9):
        W = _cp(r)
        W["v"][nm0].ravel()[0] = bad
        assert not SR.state_band_ok(hd, W, r) and not SR.state_band_ok(hd, r, W)
    T = _cp(r)
    T["t"] = r["t"] + 1
    assert not SR.state_band_ok(hd, T, r)
    th, _ = F.task().warm_start()
    # 2026-11-30: the state band is no longer a round parameter (retired from the accept path)
    for sb in ({"m_atol_exp": 60}, dict(SR.DEFAULT_STATE_BAND)):
        with pytest.raises(TypeError):
            F.params(th, state_band=sb)
        with pytest.raises(ValueError):
            SR.check_params(dict(F.params(th), state_band=sb))


# ================================================================================================ shadow-only
def test_r4_faults_are_shadow_only_evidence(rnd):
    """Every fault in this slice is EVIDENCE: no function maps a fault to a penalty (no slashing, no pay cut beyond
    'not included', no ledger change keyed on a fault)."""
    assert SR.FAULTS_ARE_SHADOW_ONLY is True
    for mod in (SR, V):
        for name in dir(mod):
            if callable(getattr(mod, name)) and not name.startswith("__"):
                assert not any(w in name.lower() for w in ("slash", "penal", "punish", "burn", "fine_", "jail")), name
    st, body = F.close(rnd)
    ver = F.verified(rnd, body)
    lines = SR.share_lines(ver, {}, 10 ** 9)
    # adding fault entries never changes pay or the ledger: the payout and the record read only included / updates
    forged = dict(body, faults=body["faults"] + [{"kind": "state_dispute", "seat": 1, "leaf_signer": lines[0]["miner"],
                                                  "replica_signer": lines[1]["miner"], "commits": []}])
    vf = SR._seal(forged)
    assert SR.share_lines(vf, {}, 10 ** 9) == lines
    rec, recf = (SR.next_record(rnd["prev"], rnd["header"], x, rnd["anchor"]) for x in (ver, vf))
    assert rec["states"] == recf["states"] and rec["theta_next_root"] == recf["theta_next_root"]


# ================================================================================================ chained
def test_r4_chained_rounds_with_void_noround_and_rejoin():
    """A chained run from the pinned GENESIS over >= 5 rounds using StubAnchor: round 1 commits, round 2 is VOID
    (reveals withheld), round 3 is a NO-ROUND (the anchor's registry is too small), round 4 commits with a holder that
    REJOINS from the fresh init (holder_reset), round 5 commits; check_chain walks every record against its anchor."""
    n, k, camp = 12, 4, "r4-chain"
    th, _ = F.task().warm_start()
    miners = [F.addr(i) for i in range(n)]
    prm = F.params(th, k=k, band=GEN_BAND)
    cfg, prev, pin = F.genesis(camp, th, miners, prm)
    stub = SR.StubAnchor(camp, miners)
    stub.set_registry(3, miners[:2 * k + prm["n_agg"] - 1])
    states, chain, anchors, log = {}, [prev], [], []

    def one(r, withhold=False, **kw):
        nonlocal prev, states, th
        rnd_ = F.build_round(k=k, n_miners=n, r=r, prev=prev, theta=th, miner_states=states, campaign=camp,
                             band=GEN_BAND, anchor=stub.anchor(r), **kw)
        rc = F.record(rnd_, reveals=[]) if withhold else rnd_["receipts"]
        st, body = F.close(rnd_, receipts=rc)
        ver = F.verified(rnd_, body, receipts=rc)
        prev, states, th = F.advance(rnd_, body, ver, states, th)
        chain.append(prev)
        anchors.append(rnd_["anchor"])
        log.append((r, st))
        return rnd_, st, body

    r1, st, b1 = one(1)
    assert st == "commit" and len(b1["included"]) >= 2
    rec1 = prev
    r2, st, b2 = one(2, withhold=True)
    assert st == "void" and prev["states"] == rec1["states"] and prev["voids"] == 1
    a3 = stub.anchor(3)
    with pytest.raises(SR.NoRound):
        SR.make_header(prev, prm, a3)
    prev = SR.noround_record(prev, prm, a3)
    chain.append(prev)
    anchors.append(a3)
    log.append((3, "noround"))
    assert prev["states"] == rec1["states"] and prev["theta_next_root"] == rec1["theta_next_root"]
    rejoined = None
    for r in range(4, 12):                    # commit rounds until a contributor holds a non-init ledger state
        probe = F.build_round(k=k, n_miners=n, r=r, prev=prev, theta=th, miner_states=states, campaign=camp,
                              band=GEN_BAND, anchor=stub.anchor(r))
        cands = [_seat(probe, "contributor", s)[0] for s in range(1, k + 1)]
        bound = [m for m in cands if SR.bound_state(probe["header"], prev, m)[0] != probe["header"]["init_state_sha"]]
        if not bound:
            _, st_, b_ = one(r)
            assert st_ == "commit", [(d["seat"], d["reason"]) for d in b_["dropped"]]
            continue
        cm = bound[0]
        rj, st, bj = one(r, start_override={cm: "init"})
        assert st == "commit" and "holder_reset" in [d["reason"] for d in bj["dropped"]]
        assert prev["states"][cm] == [rj["header"]["init_state_sha"], 0]
        rejoined = r
        break
    assert rejoined is not None, log
    assert one(rejoined + 1)[1] == "commit"
    assert SR.check_chain(chain, cfg, pin, anchors)
    assert [x[1] for x in log][:3] == ["commit", "void", "noround"] and len(log) >= 5
    assert all(x[1] == "commit" for x in log[3:])
    assert len({SR.record_sha(x) for x in chain}) == len(chain) == len(log) + 1
