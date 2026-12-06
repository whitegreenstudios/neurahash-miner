"""Regression tests for the THIRD security review of shared-round slice 1 (commit 20d0895): the CHAIN level. Each test
reproduces one reviewer probe (scratchpad sr3/p_a.py, p_b.py, p_b2.py, p_c.py, p_d.py, p_e.py, p_g.py) or finding
(1-10, LOW) and shows it blocked. The outcome of the same scenario on 20d0895 is quoted in each docstring (probe output,
re-run on an archive of 20d0895). Every test carries a reachability control (the honest path still closes, re-derives
and pays). Write-up: docs/research/SHARED_ROUND_SLICE1_SECURITY_2026-11-29.md, "Fix round 3". CPU only, numpy only."""
import copy
import inspect
import itertools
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


@pytest.fixture(scope="module")
def rnd():
    return F.build_round(k=4, n_miners=12, campaign="r3")


def _seat(rnd, role, seat):
    return rnd["by_role"][role][seat][0]


def _paid(ver):
    return {ln["miner"]: ln["units"] for ln in SR.share_lines(ver, V.spot_results(ver), 10 ** 9)}


def _faults(body, kind, **match):
    return [f for f in body["faults"] if f["kind"] == kind and all(f.get(k) == v for k, v in match.items())]


def _crafted(th, t, seed=123):
    """The reviewer's crafted optimizer state (p_a.py common.crafted): m = sign(target), v = 1e-12, t CONSISTENT."""
    rng = np.random.default_rng(seed)
    tg = {k: rng.standard_normal(v.shape).astype(np.float32) for k, v in th.items()}
    return {"t": t, "m": {k: np.sign(tg[k]).astype(np.float32) for k in th},
            "v": {k: np.full(th[k].shape, 1e-12, np.float32) for k in th}}


def _anc(campaign, r, n=12):
    """Round r's anchor from the fixture's simulated finalized lane source (StubAnchor; slice 2: the lane step)."""
    return SR.StubAnchor(campaign, [F.addr(i) for i in range(n)]).anchor(r)


def _r1_and_record(campaign):
    r1 = F.build_round(k=4, n_miners=12, campaign=campaign)
    st, b1 = F.close(r1)
    v1 = F.verified(r1, b1)
    return r1, b1, v1, SR.next_record(r1["prev"], r1["header"], v1, r1["anchor"])


# ================================================================================================ finding 1
def test_r3f1_header_is_chained_to_the_record(rnd):
    """20d0895 (p_b.py 1): round 2 ran on an ARBITRARY theta with a DIFFERENT validator set ("r2 theta_root == r1
    theta_next? False", "r2 validators == r1 validators? False", "r2 close commit rederive True Verified"). Now the
    record carries theta_next_root and params_sha: the header's theta_root IS the record's theta_next_root, its
    parameters (validators included) must hash to the record's params_sha, and a header author chooses nothing."""
    r1, b1, v1, rec1 = _r1_and_record("r3-chain")
    th, _ = F.task().warm_start()
    a2 = _anc("r3-chain", 2)
    hd2 = SR.make_header(rec1, r1["params"], a2)                          # reachability: derived, not chosen
    assert hd2["theta_root"] == b1["theta_next_root"] == rec1["theta_next_root"] and hd2["r"] == 2
    attacker = [F.key(100 + i, tag="attacker-validators") for i in range(3)]
    with pytest.raises(ValueError, match="previous record"):
        SR.make_header(rec1, F.params(th, vals=attacker), a2)             # another validator set
    with pytest.raises(ValueError, match="previous record"):
        SR.make_header(rec1, F.params(th, k=3), a2)                       # any other parameter
    junk = {k: (v * 0 + np.float32(0.5)).astype(np.float32) for k, v in th.items()}
    assert SR.make_header(rec1, F.params(junk), a2)["theta_root"] == rec1["theta_next_root"]   # theta: no input
    forged = dict(hd2, theta_root=SR.theta_root(junk))
    with pytest.raises(ValueError, match="theta_next_root"):
        SR.check_prev(forged, rec1)
    # a round-2 close on junk theta: the header binds round 1's model, so the close refuses it
    sig2 = SR.sign_header(F.closer_acct(hd2, r1["vals"]), hd2)["sig"]
    with pytest.raises(ValueError, match="theta"):
        SR.close_round(hd2, rec1, [], [], [], {}, {}, 300, junk, header_sig=sig2, anchor=a2)
    # tampering a parameter inside the header breaks its params_sha (and the record check)
    for key, val in (("validators", sorted(v.address.lower() for v in attacker)), ("k", 3),
                     ("band", dict(SR.DEFAULT_BAND, l_max_ppm=400_000)), ("d_close", 900)):
        bad = dict(hd2, **{key: val})
        with pytest.raises(ValueError):
            SR.validate_header(bad, a2)


def test_r3f1_band_keys_and_ranges():
    """20d0895 (p_b.py 2-3, p_b2.py): the header author set band c_min_ppm = 0 and seat 1 was included with an
    OPPOSITE-direction replica ("negative-band: seat1 included with opposite-direction replica: True"); an extra band
    key was accepted ("extra band key: built") and then broke every close ("TypeError ... band_check() got multiple
    values"). Now the band lives in the genesis parameters with exactly its four keys, each range-checked."""
    th, _ = F.task().warm_start()
    assert F.params(th)["band"] == F.FIXTURE_BAND                         # reachability (fixture's screen band)
    bad_bands = [
        {"c_min_ppm": 0, "l_max_ppm": 10 ** 12, "ppm_max": 10 ** 6, "elem_atol_exp": 10},     # p_b's band
        dict(SR.DEFAULT_BAND, c_min_ppm=-1), dict(SR.DEFAULT_BAND, c_min_ppm=899_999),
        dict(SR.DEFAULT_BAND, c_min_ppm=1_000_001), dict(SR.DEFAULT_BAND, l_max_ppm=0),
        dict(SR.DEFAULT_BAND, l_max_ppm=500_001), dict(SR.DEFAULT_BAND, ppm_max=-1),
        dict(SR.DEFAULT_BAND, ppm_max=1_000_001), dict(SR.DEFAULT_BAND, elem_atol_exp=0),
        dict(SR.DEFAULT_BAND, elem_atol_exp=41), dict(SR.DEFAULT_BAND, c_min_ppm=999_000.0),
        dict(SR.DEFAULT_BAND, scale_exp=40),                                                  # p_b2's extra key
        {k: v for k, v in SR.DEFAULT_BAND.items() if k != "ppm_max"},                         # a missing key
    ]
    for band in bad_bands:
        with pytest.raises(ValueError):
            F.params(th, band=band)
    # the loosest legal band still refuses an opposite-direction replica (cosine >= 0.9 > 0)
    loose = {"c_min_ppm": 900_000, "l_max_ppm": 500_000, "ppm_max": 1_000_000, "elem_atol_exp": 1}
    r = F.build_round(k=4, n_miners=12, campaign="r3-band", band=loose)
    d = _seat(r, "contributor", 1)[1]
    opposite = {k: (v ^ np.uint16(0x8000)).astype(np.uint16) for k, v in d.items()}
    assert not V.band_check(d, opposite, param_spec=r["header"]["param_spec"], **loose)[0]


def test_r3f1_header_signed_by_its_closer_of_record(rnd):
    """New in round 3: the header carries a closer derived from the beacon (rotating, never chosen) and must be
    signed by it; close_round and rederive refuse any other signature."""
    hd = rnd["header"]
    assert hd["closer"] == SR.derive_closer(hd["beacon"], hd["validators"]) and hd["closer"] in hd["validators"]
    st, body = F.close(rnd)
    assert st == "commit" and F.rederive(rnd, body)[0] is True              # reachability
    other = [v for v in rnd["vals"] if v.address.lower() != hd["closer"]][0]
    wrong = SR.sign_header(other, hd)["sig"]
    with pytest.raises(ValueError, match="closer"):
        F.close(rnd, header_sig=wrong)
    assert F.rederive(rnd, body, header_sig=wrong)[1]["field"] == "header_sig"
    with pytest.raises(ValueError, match="closer"):
        SR.validate_header(dict(hd, closer=other.address.lower()))         # the closer is derived, not chosen
    closers = {SR.derive_closer("%064x" % i, hd["validators"]) for i in range(64)}
    assert closers == set(hd["validators"])                                # it rotates over the validator set


def test_r3f1_genesis_pin_and_chain_walk():
    """The analogue of the lane genesis: a genesis config whose record hash is pinned; check_chain walks the records
    and refuses a broken link or a parameter change (parameters change only through a new genesis config)."""
    th, _ = F.task().warm_start()
    miners = [F.addr(i) for i in range(12)]
    band = {"c_min_ppm": 990_000, "l_max_ppm": 150_000, "ppm_max": 50_000, "elem_atol_exp": 10}
    prm = F.params(th, band=band)
    cfg, gen, pin = F.genesis("r3-gen", th, miners, prm)
    assert SR.check_genesis(gen, cfg, pin) and gen["theta_next_root"] == SR.theta_root(th)
    with pytest.raises(ValueError):
        SR.check_genesis(gen, cfg, "00" * 32)                              # not the pinned genesis
    out = F.run_rounds(n_rounds=2, genesis=True, campaign="r3-gen", band=band)
    chain, anchors = [gen], [rnd_["anchor"] for rnd_, *_ in out]
    for rnd_, st, body, ver in out:
        chain.append(SR.next_record(chain[-1], rnd_["header"], ver, rnd_["anchor"]))
    assert SR.check_chain(chain, cfg, pin, anchors)                        # reachability
    with pytest.raises(ValueError, match="anchor"):
        SR.check_chain(chain, cfg, pin, anchors[::-1])                     # round 4: each record names its anchor
    other_prm = F.params(th, band=dict(band, l_max_ppm=160_000))
    swapped = dict(chain[2], params_sha=SR.params_sha("r3-gen", other_prm))
    with pytest.raises(ValueError, match="parameters"):
        SR.check_chain(chain[:2] + [swapped], cfg, pin, anchors)
    with pytest.raises(ValueError, match="chain"):
        SR.check_chain([chain[0], chain[2]], cfg, pin, anchors)
    with pytest.raises(ValueError):
        SR.make_config("r3-gen", SR.theta_root(th), miners + [prm["validators"][0]], prm)   # validator = miner


# ================================================================================================ finding 2 / 6
def test_r3f2_registry_is_a_fixed_object_with_canonical_addresses():
    """20d0895 (p_b.py 4, p_b2.py): next_record took the registry as a FREE list ("registry accepted, len 15"),
    accepted case duplicates and junk and let the record author grind roles. Round 3 made it an object fixed by the
    header (next_registry_sha); round 4 (finding 2) found that the CLOSER chose that object. Now the registry of round
    r comes ONLY from round r's external anchor (the lane-finalized registration set): next_record has no registry
    argument, the record names its anchor, addresses are canonical, invalid formats and duplicates are refused.
    (Changed in round 4: make_registry / next_registry_sha no longer exist.)"""
    r1, b1, v1, rec1 = _r1_and_record("r3-reg")
    a = F.addr(0)
    assert rec1["registry"] == SR.round_miners(r1["anchor"], r1["header"]["validators"])   # reachability
    assert rec1["anchor_sha"] == SR.anchor_sha(r1["anchor"])
    for junk in (["not-an-address"], [a.upper().replace("0X", "0x")], ["0X" + a[2:]], [a + " "], [a[:-1]]):
        reg = list(rec1["registry"]) + junk
        with pytest.raises(ValueError):
            SR.make_anchor("r3-reg", 2, "aa" * 32, "bb" * 32, reg)
        with pytest.raises(ValueError):
            SR.make_record("r3-reg", 1, rec1["prev"], reg, {}, params_sha=rec1["params_sha"],
                           theta_next_root=rec1["theta_next_root"])
    with pytest.raises(ValueError):
        SR.miner_set_sha(list(rec1["registry"]) + [a.upper().replace("0X", "0x")])
    assert "registry" not in inspect.signature(SR.next_record).parameters
    grind_hits = 0
    for i in range(50):                                                   # p_b's grind: every variant refused
        pad = "0x%040x" % (i + 1)
        other = SR.make_anchor("r3-reg", 1, r1["anchor"]["lane_step_sha"], r1["anchor"]["randomness"],
                               list(r1["anchor"]["registry"]) + [pad])
        with pytest.raises(ValueError, match="anchor"):
            SR.next_record(r1["prev"], r1["header"], v1, other)
        grind_hits += 1
    assert grind_hits == 50


def test_r3f6_rank_cannot_be_ground_via_signer_case():
    """20d0895 (p_d.py): spare order used _rank(body signer STRING); the low spare re-signed with a case variant of its
    own address ("variant found after 4 tries", "object_problem None (True, 'ok')") and took the seat ("ground holder
    seat1: ['0x7cb8...7CEf3'] rederive True"), paid under a non-canonical key. Now body signers must be canonical
    (lower-case) and _rank canonicalises, so a variant is refused and ranks identically anyway."""
    r = F.build_round(k=4, n_miners=16, campaign="rd")
    hd = r["header"]
    cm, cd, cc, crv, *_ = _seat(r, "contributor", 1)
    order = sorted(r["by_role"]["spare"][1], key=lambda x: SR._rank(hd, x[0]))
    top, low = order[0], order[1]
    commits = [c for c in r["commits"] if c is not cc]
    reveals = [x for x in r["reveals"] if x is not crv]
    m, d, c, rv, salt, sa, ss = low
    hexs = m[2:]
    letters = [i for i, ch in enumerate(hexs) if ch.isalpha()]
    variants = []
    for bits in itertools.product([0, 1], repeat=min(10, len(letters))):
        s = list(hexs)
        for i, bt in zip(letters, bits):
            if bt:
                s[i] = s[i].upper()
        variants.append("0x" + "".join(s))
    assert all(SR._rank(hd, v) == SR._rank(hd, m) for v in variants)       # no variant ranks differently
    var = variants[-1]
    assert var != m
    body = SR.commit_body(hd, 1, "spare", d, c["body"]["rows"], c["body"]["start_state_sha"], salt, var,
                          c["body"]["state_after_sha"])
    gc = {"body": body, "signer": var, "sig": SR._sign(r["accts"][m], body, SR.COMMIT_DOMAIN)}
    assert SR.object_problem(gc, "commit") == "malformed"
    commits2 = [x for x in commits if x is not c] + [gc]
    rc = F.record(r, commits=commits2, reveals=reveals)
    st, b = F.close(r, commits=commits2, reveals=reveals, receipts=rc)
    ok, ver = F.rederive(r, b, commits=commits2, reveals=reveals, receipts=rc)
    assert ok
    assert any(x["obj"] == SR.obj_id(gc) and x["reason"] == "malformed" for x in b["refused"])
    # reachability: the honest top spare holds seat 1 (against a replica that recomputed for it)
    assert all(SR.is_canon_addr(mm) for mm in _paid(ver))
    assert all(e["leaf_signer"] != var for e in b["included"])
    r2 = F.build_round(k=4, n_miners=16, campaign="rd", replica_from={1: top[0]})
    commits = [c for c in r2["commits"] if c["signer"] != cm]
    reveals = [x for x in r2["reveals"] if x["signer"] != cm]
    rc = F.record(r2, commits=commits, reveals=reveals)
    st, b = F.close(r2, commits=commits, reveals=reveals, receipts=rc)
    assert [e["leaf_signer"] for e in b["included"] if e["seat"] == 1] == [top[0]]


# ================================================================================================ finding 3
def test_r3f3_void_round_produces_a_record_and_roles_move_on(rnd):
    """20d0895 (p_e.py): a void round produced no record, so the re-run used the same previous record ("re-run after
    void: same r True same beacon True same roles True"): a withholder could freeze the roles. Now a void close is a
    re-derivable body; its record (ledger and model unchanged, void counter + 1, faults recorded) moves the chain."""
    hd = rnd["header"]
    rc = F.record(rnd, reveals=[])                                       # every holder withholds its reveal
    st, vb = F.close(rnd, receipts=rc)
    assert st == "void" and vb["status"] == "void" and vb["state_updates"] == []
    ok, vv = F.rederive(rnd, vb, receipts=rc)
    assert ok and isinstance(vv, SR.Verified)
    assert SR.share_lines(vv, {}, 10 ** 9) == []                          # a void close pays nothing
    rec = SR.next_record(rnd["prev"], hd, vv, rnd["anchor"])
    assert rec["status"] == "void" and rec["voids"] == 1 and rec["states"] == rnd["prev"]["states"]
    assert rec["theta_next_root"] == hd["theta_root"] and rec["r"] == hd["r"]
    # a forged void claim for a round that commits does not re-derive (and vice versa)
    st, cb = F.close(rnd)
    # a void re-derived from a SUBSET of the receipts is superseded by the commit of the maximal set (finding 10)
    vc = F.verified(rnd, cb)
    assert V.canonical_close(vv, vc) == (vc, "superseded")
    claim = dict(cb, receipt_ids=vb["receipt_ids"], receipt_root=vb["receipt_root"])
    assert F.rederive(rnd, claim, receipts=rc)[1]["field"] == "void"     # the withheld record voids
    a2 = _anc("r3", 2)                                                    # round 4: roles move with the next anchor
    hd2 = SR.make_header(rec, rnd["params"], a2)
    roles2 = SR.assign_roles(hd2["beacon"], hd2, SR.round_miners(a2, hd2["validators"]))
    assert hd2["r"] == hd["r"] + 1 and hd2["beacon"] != hd["beacon"] and roles2 != rnd["roles"]


# ================================================================================================ finding 4
def test_r3f4_crafted_after_state_never_enters_the_ledger():
    """20d0895 (p_a.py): round A's holders committed honest leaves but CLAIMED a crafted after-state with a CONSISTENT
    t = 10 + H; the ledger bound it; in round B the honest replica followed the crafted start, the band passed and
    the steered leaf (cos to target 0.585 vs honest ~0.10) was included and PAID ("paid crafted holders
    {'0x3F2Fd8': 4}", rederive True). Now the replica commits its OWN after-state and the holder's is accepted only if
    it passes the band against it; the ledger keeps the previous bound state. Round 4 (finding 3): a band failure
    between the two after-states cannot tell which side lied, so it is a symmetric state_dispute naming BOTH the
    holder and the replica (was: a one-sided state_after fault on the holder, which let a replica grief it)."""
    tk = F.task()
    th, warm = tk.warm_start()
    first = F.build_round(k=4, n_miners=12, campaign="ra")
    holders = [m for m, (r, s) in first["roles"].items() if r in ("contributor", "spare")]
    cs = _crafted(th, t=10 + 5)
    csha = F.state_id(cs)
    st, bH = F.close(first)
    assert st == "commit" and len(bH["state_updates"]) == 4               # reachability: honest after-states bind
    # 2026-11-30 (determinism classes) + REVIEW FIXES 2026-11-30 (assertions CHANGED with the rule, see the security
    # doc). EXACT tier: 16 miners in two classes (8 gpu-A, 8 gpu-B, distinct operators): four exact seats, each with a
    # cross-class screener. The crafted after-state never equals the honest in-class replica's sha -> seat_mismatch
    # EVIDENCE on every seat, every seat DROPPED, the round voids and NOTHING enters the ledger. CHANGED: no
    # mismatch_fault on the crafting holder any more (item 3: an auditor never produces a fault; was: 2-of-3 faulted it).
    ga, gb = F.gpu_class("gpu-A"), F.gpu_class("gpu-B")
    cls = {m: (ga if i < 8 else gb) for i, m in enumerate(F.miner_addrs(16))}
    fx = F.build_round(k=4, n_miners=16, campaign="ra", classes=cls, max_screen_seats=1)
    assert set(SR.seat_tiers(fx["header"], fx["roles"]).values()) == {"exact"}
    hx = [m for m, (r, s) in fx["roles"].items() if r == "contributor"]
    rX = F.build_round(k=4, n_miners=16, campaign="ra", classes=cls, max_screen_seats=1,
                       after_override={m: cs for m in hx})
    st, bX = F.close(rX)
    vX = F.verified(rX, bX)
    assert st == "void" and bX["state_updates"] == []
    for m in hx:
        assert _faults(bX, "seat_mismatch", leaf_signer=m), m
    assert sorted(d["reason"] for d in bX["dropped"]) == ["seat_mismatch"] * 4
    assert not _faults(bX, "mismatch_fault")
    recX = SR.next_record(rX["prev"], rX["header"], vX, rX["anchor"])
    assert recX["states"] == rX["prev"]["states"] and csha not in {v[0] for v in recX["states"].values()}
    # SCREEN tier (undeclared miners = singleton classes): there is NO cross-class after-state check any more (E0
    # Part B: no valid per-element state band), so a crafted after-state behind a screen-passing leaf enters the
    # ledger MARKED UNVERIFIED (the documented screen-tier limit, bounded by max_screen_seats and the canary).
    rA = F.build_round(k=4, n_miners=12, campaign="ra", after_override={m: cs for m in holders})
    st, bA = F.close(rA)
    vA = F.verified(rA, bA)
    contribs = [m for m, (r, s) in rA["roles"].items() if r == "contributor"]
    assert st == "commit" and set(bA["unverified"]) == set(contribs)
    assert not _faults(bA, "state_after") and not _faults(bA, "state_dispute")
    recA = SR.next_record(rA["prev"], rA["header"], vA, rA["anchor"])
    assert all(recA["states"][m][0] == csha for m in contribs) and set(contribs) <= set(recA["unverified"])
    # REVIEW FIX (item 2): the crafted state NEVER counts as verified: not in this close, not in the ledger's lineage,
    # and not later either (an update from an unverified start stays unverified; the two-round laundering attempt is
    # test_shared_round_review5.py::test_p4_unverified_lineage_is_not_laundered_by_an_exact_round)
    assert not any(e["verified"] for e in bA["included"])
    assert not any(SR.lineage_verified(recA, m) for m in contribs)
    # mixed screen round: only seat 2's holder crafts; its state enters UNVERIFIED, the honest ones too (screen)
    m2 = _seat(first, "contributor", 2)[0]
    rM = F.build_round(k=4, n_miners=12, campaign="ra", after_override={m2: cs})
    st, bM = F.close(rM)
    vM = F.verified(rM, bM)
    assert st == "commit" and 2 in [e["seat"] for e in bM["included"]] and m2 in bM["unverified"]
    assert [m2, csha, 15] in bM["state_updates"]
    # an unpublished after-state is refused the same way (after_unavailable)
    rU = F.build_round(k=4, n_miners=12, campaign="ra", after_override={m2: csha})
    st, bU = F.close(rU)
    assert _faults(bU, "state_after", signer=m2, reason="after_unavailable")
    # a replica that withholds its own after-state cannot vouch: replica_fault, seat dropped
    rm2 = _seat(first, "replica", 2)[0]
    rR = F.build_round(k=4, n_miners=12, campaign="ra", after_override={rm2: "77" * 32})
    st, bR = F.close(rR)
    assert _faults(bR, "replica_fault", seat=2, reason="replica_after_unavailable")
    assert 2 not in [e["seat"] for e in bR["included"]]


def test_r3f4_a_spare_that_does_not_hold_never_feeds_the_ledger():
    """20d0895 :1126: every eligible opened candidate (also a spare that did NOT hold the seat) wrote its after-state
    into the ledger. Now only seat holders with an accepted after-state (or a reset to init) update it."""
    states = F.per_miner_states(12)
    r = F.build_round(k=4, n_miners=12, n_agg=0, miner_states=states, campaign="r3-spare")
    st, b = F.close(r)
    assert st == "commit" and all(len(e["extra"]) == 1 for e in b["included"])     # every seat has an opened spare
    spares = {x[0] for lst in r["by_role"]["spare"].values() for x in lst}
    assert {u[0] for u in b["state_updates"]} == {e["leaf_signer"] for e in b["included"]}
    assert not spares & {u[0] for u in b["state_updates"]}


# ================================================================================================ finding 5
def test_r3f5_contributor_cannot_get_an_honest_replica_blamed():
    """20d0895 (p_c.py): the contributor made itself ineligible AFTER the replica committed, (i) publishing its start
    blob to one validator only or (ii) equivocating; the honest replica was blamed ("faults: start_state ... ,
    replica_fault state_mismatch 0x5Ddd45", "seat1 dropped: replica_fault"). Now the replica's commit names the holder
    it recomputed for; that holder being ineligible drops the seat as holder_ineligible with NO replica fault."""
    states = F.per_miner_states(16)
    r = F.build_round(k=4, n_miners=16, miner_states=states, campaign="rc")
    hd = r["header"]
    cm, cd, cc, crv, csalt, _, cstart = _seat(r, "contributor", 1)
    rm = _seat(r, "replica", 1)[0]
    rcm = _seat(r, "replica", 1)[2]
    assert rcm["body"]["for_holder"] == cm
    st, b = F.close(r)
    assert st == "commit" and 1 in [e["seat"] for e in b["included"]]   # reachability
    # (i) the contributor's start blob reaches ONE validator (needs 2)
    csha = cc["body"]["start_state_sha"]
    rc = F.record(r, states=[s for s in r["start_blobs"] if s != csha]) + F.receipts_for(hd, r["vals"][:1], "blob",
                                                                                        csha, 10)
    st, b = F.close(r, receipts=rc)
    ver = F.verified(r, b, receipts=rc)
    assert _faults(b, "start_state", signer=cm, reason="state_unavailable")
    assert not _faults(b, "replica_fault")
    assert [d["reason"] for d in b["dropped"] if d["seat"] == 1] == ["holder_ineligible"]
    assert rm not in _paid(ver) and cm not in _paid(ver)
    # (ii) the contributor equivocates with a second commit receipted by D1
    c2 = SR.make_commit(r["accts"][cm], hd, 1, "contributor", cd, cc["body"]["rows"], csha, "f" * 64,
                        cc["body"]["state_after_sha"])
    commits = r["commits"] + [c2]
    st, b = F.close(r, commits=commits, receipts=F.record(r, commits=commits))
    assert _faults(b, "commit_equivocation", signer=cm) and not _faults(b, "replica_fault")
    assert [d["reason"] for d in b["dropped"] if d["seat"] == 1] == ["holder_ineligible"]
    # positive control: a replica naming somebody who is NOT a candidate of the seat is still faulted
    stranger = _seat(r, "contributor", 3)[0]
    r2 = F.build_round(k=4, n_miners=16, miner_states=states, campaign="rc", replica_for={1: stranger})
    st, b2 = F.close(r2, receipts=F.record(r2, states=[s for s in r2["start_blobs"] if s != csha])
                     + F.receipts_for(r2["header"], r2["vals"][:1], "blob", csha, 10))
    assert _faults(b2, "replica_fault", seat=1, reason="wrong_holder")


# ================================================================================================ finding 7
def test_r3f7_omitted_receipt_check_is_advisory_only():
    """20d0895 (p_g.py): ONE validator back-dated a receipt after an honest close and close_omits_receipt returned True
    ("one validator's back-dated receipt -> close_omits_receipt = True"): a false conviction. Decision: advisory only.
    It now returns a V.Advisory (evidence) or None; nothing accepts an Advisory as a verdict."""
    r = F.build_round(k=4, n_miners=12, campaign="rg")
    hd, vals = r["header"], r["vals"]
    cm, cd, cc, crv, *_ = _seat(r, "contributor", 1)
    cid = SR.obj_id(cc)
    rc = [x for x in F.record(r) if not (x["body"]["kind"] == "commit" and x["body"]["obj"] == cid
                                         and x["body"]["validator"] != vals[0].address.lower())]
    st, b = F.close(r, receipts=rc)
    ok, ver = F.rederive(r, b, receipts=rc)
    assert st == "commit" and ok and all(e["leaf_signer"] != cm for e in b["included"])
    late = SR.make_receipt(vals[1], hd, "commit", cid, 10)                 # signed AFTER the close, back-dated
    kw = dict(prev_record=r["prev"], anchor=r["anchor"], commits=r["commits"], reveals=r["reveals"], receipts=rc, leaves=r["leaves"],
              blobs=r["blobs"], theta=r["theta"])
    adv = V.close_omits_receipt(b, hd, late, **kw)
    assert isinstance(adv, V.Advisory) and adv.advisory is True and adv is not True and not isinstance(adv, bool)
    assert adv.kind == "close_omits_receipt" and adv.receipt_ids == (SR.receipt_id(late),)
    assert V.close_omits_receipt(b, hd, rc[0], **kw) is None                # an included receipt: no evidence
    for fn in (lambda: SR.share_lines(adv, {}, 1), lambda: SR.next_record(r["prev"], hd, adv, r["anchor"]),
               lambda: SR.payable([], adv, adv), lambda: SR.canary_verdict(adv, "PASS"), lambda: V.spot_results(adv),
               lambda: V.canonical_close(adv, ver)):
        with pytest.raises(TypeError):
            fn()
    assert SR.merge_allowed(adv, ver) is False
    with pytest.raises(AttributeError):
        adv.reason = "slash"
    # an advisory cannot be smuggled into a close body's faults: the body would no longer re-derive
    forged = copy.deepcopy(b)
    forged["faults"].append({"kind": "close_omits_receipt", "signer": hd["closer"], "commits": []})
    assert F.rederive(r, forged, receipts=rc)[1]["field"] == "faults"


# ================================================================================================ finding 8
def test_r3f8_crashed_miner_rejoins_from_the_fresh_init():
    """20d0895 :1002, :1091: a miner that lost its kept state could never hold a seat again (its ledger state is
    unrecoverable and only that state was accepted). Now a holder may always declare the init id: its ledger resets
    to (init, 0) even if this seat is dropped because its replica used the old ledger state (holder_reset), and on
    its next seat it trains from the fresh init and is included."""
    states = F.per_miner_states(12)
    r = F.build_round(k=4, n_miners=12, miner_states=states, campaign="r3-rejoin")
    cm = _seat(r, "contributor", 1)[0]
    assert SR.bound_state(r["header"], r["prev"], cm)[0] != r["header"]["init_state_sha"]
    rj = F.build_round(k=4, n_miners=12, miner_states=states, campaign="r3-rejoin", start_override={cm: "init"})
    st, b = F.close(rj)
    ver = F.verified(rj, b)
    assert st == "commit" and [d["reason"] for d in b["dropped"] if d["seat"] == 1] == ["holder_reset"]
    assert not _faults(b, "replica_fault") and not _faults(b, "start_state", signer=cm)
    assert [cm, rj["header"]["init_state_sha"], 0] in b["state_updates"]
    rec = SR.next_record(rj["prev"], rj["header"], ver, rj["anchor"])
    assert rec["states"][cm] == [rj["header"]["init_state_sha"], 0]
    assert rec["states"] != rj["prev"]["states"]                           # positive control: the ledger did move


# ================================================================================================ finding 9
def test_r3f9_seal_body_hash_checked_and_no_wrapped(rnd, monkeypatch):
    """20d0895 (p_e.py, p_g.py): with the flag off share_lines.__wrapped__ ran ("-> 8 lines", "V.rederive.__wrapped__
    exists: True"); object.__setattr__ on a Verified's bytes paid 0xEVIL ("mutated Verified pays: 16 body_sha stale:
    True"). Now no gated function exposes __wrapped__, and every consumer re-hashes the sealed bytes. The seal is
    documented as an in-process convenience, NOT a trust boundary (validators re-derive)."""
    st, b = F.close(rnd)
    v = F.verified(rnd, b)
    assert len(SR.share_lines(v, {}, 10 ** 9)) == 8                       # reachability
    for mod in (SR, V):
        for name in dir(mod):
            fn = getattr(mod, name)
            if getattr(fn, "__shared_round_gated__", False):
                assert not hasattr(fn, "__wrapped__"), name
    evil = copy.deepcopy(b)
    evil["included"] = [dict(e, leaf_signer="0x" + "ee" * 20) for e in b["included"]]
    w = F.verified(rnd, b)                                                 # a second, private Verified to tamper
    object.__setattr__(w, "_bytes", SR.canonical(evil))
    for fn in (lambda: SR.share_lines(w, {}, 10 ** 9), lambda: w.body, lambda: SR.canary_verdict(w, "PASS"),
               lambda: SR.next_record(rnd["prev"], rnd["header"], w, rnd["anchor"]), lambda: V.spot_results(w)):
        with pytest.raises(TypeError, match="tampered"):
            fn()
    assert SR.merge_allowed(SR.canary_verdict(v, "PASS"), w) is False
    assert "NOT A TRUST BOUNDARY" in SR.Verified.__doc__
    monkeypatch.setenv(SR.MODE_ENV, "off")
    with pytest.raises(SR.SharedRoundOff):
        SR.share_lines(v, {}, 10)


# ================================================================================================ finding 10
def test_r3f10_canonical_close_and_equivocation():
    """20d0895: rederive accepted any frozen receipt subset, so two Verified closes could exist for one header (a
    fork). Round 3 picked the MAXIMAL receipt set and flagged any strict subset "superseded". Round 4 (finding 1, p1:
    a closer froze junk receipts and its ground close was picked and the honest one flagged): the larger set wins ONLY
    if it changes the OUTCOME; outcome-equal closes (each still a quorum for every object) are interchangeable, the
    canonical one is the lowest body hash and NOBODY is flagged. Changed assertions: va/vf and va/vb were flagged
    "superseded" / "equivocation" for outcome-equal variants; they are now (lowest body hash, None)."""
    r = F.build_round(k=4, n_miners=12, campaign="r3-fork")
    vals = r["vals"]
    full = r["receipts"]
    st, bf = F.close(r)
    vf = F.verified(r, bf)
    c1 = SR.obj_id(_seat(r, "contributor", 1)[2])
    c2 = SR.obj_id(_seat(r, "contributor", 2)[2])

    def drop(objs_who):
        return [x for x in full if not any(x["body"]["obj"] == o and x["body"]["validator"] == w.address.lower()
                                           for o, w in objs_who)]
    ra, rb = drop([(c1, vals[0])]), drop([(c2, vals[1])])                  # each still a quorum: same seats
    sa, ba = F.close(r, receipts=ra)
    sb, bb = F.close(r, receipts=rb)
    va, vb = F.verified(r, ba, receipts=ra), F.verified(r, bb, receipts=rb)
    assert va.body_sha != vb.body_sha != vf.body_sha
    assert V.close_outcome(ba) == V.close_outcome(bf) == V.close_outcome(bb)
    assert V.canonical_close(vf, vf) == (vf, None)
    for x, y in ((va, vf), (vf, va), (va, vb)):
        best, flag = V.canonical_close(x, y)
        assert flag is None and best.body_sha == min(x.body_sha, y.body_sha)
    # outcome-CHANGING omissions: seat 1's (or seat 2's) REPLICA commit loses its quorum (seat dropped)
    q1, q2 = SR.obj_id(_seat(r, "replica", 1)[2]), SR.obj_id(_seat(r, "replica", 2)[2])
    rc1, rc2 = drop([(q1, vals[0]), (q1, vals[1])]), drop([(q2, vals[0]), (q2, vals[1])])
    s1, b1 = F.close(r, receipts=rc1)
    s2, b2 = F.close(r, receipts=rc2)
    v1, v2 = F.verified(r, b1, receipts=rc1), F.verified(r, b2, receipts=rc2)
    assert 1 not in [e["seat"] for e in b1["included"]] and 2 not in [e["seat"] for e in b2["included"]]
    assert V.canonical_close(v1, vf) == (vf, "superseded") and V.canonical_close(vf, v1) == (vf, "superseded")
    best, flag = V.canonical_close(v1, v2)
    assert flag == "equivocation" and best.body_sha == min(v1.body_sha, v2.body_sha)
    other = F.build_round(k=4, n_miners=12, campaign="r3-fork-2")
    st, bo = F.close(other)
    with pytest.raises(ValueError):
        V.canonical_close(vf, F.verified(other, bo))
    with pytest.raises(TypeError):
        V.canonical_close(bf, vf)


# ================================================================================================ LOW
def test_r3_low_payout_remainder_and_negative_weights(rnd):
    """Static review: the payout remainder went to the FIRST address in sort order (grindable, <= n-1 nano) and
    negative weights were accepted. Now the remainder goes to the lowest H(header_sha | miner) and weights < 0 are
    refused."""
    st, b = F.close(rnd)
    v = F.verified(rnd, b)
    reward = 10 ** 9 + 5
    lines = SR.share_lines(v, {}, reward)
    assert sum(ln["amount_nano"] for ln in lines) == reward                # reachability: exact
    tot = sum(ln["units"] for ln in lines)
    extra = {ln["miner"]: ln["amount_nano"] - reward * ln["units"] // tot for ln in lines}
    lucky = min(extra, key=lambda m: SR._remainder_rank(b["header_sha"], m))
    assert extra[lucky] == reward - sum(reward * ln["units"] // tot for ln in lines)
    assert all(x == 0 for m, x in extra.items() if m != lucky)
    for bad in ({"seat": -4, "replica": 2}, {"seat": 4, "replica": -1}):
        with pytest.raises(ValueError):
            SR.share_lines(v, {}, reward, weights=bad)
    assert SR.share_lines(v, {}, reward, weights={"seat": 4, "replica": 0})   # zero is allowed


# ================================================================================================ chained fixture
def test_r3_chained_rounds_with_void_and_rejoin():
    """A multi-round chained run with per-miner kept state (>= 4 rounds): round 1 commits; rounds 2 and 3 are VOID
    (every holder withholds its reveal), the ledger and the model stay unchanged while the beacon and the roles move
    on each time; in round 4 a contributor that lost its state rejoins from the fresh init (seat dropped as
    holder_reset, ledger reset); on its next contributor seat it trains from the init and is included. The chain
    uses the genesis-test band: from the FRESH init AdamW's first steps are sign-like and the bf16-input replica
    fails the warm-start placeholder band (measured: 3 consecutive band_fail seats for the rejoined miner; the GLM
    band is unmeasured, experiment E0 must cover fresh-init seats)."""
    n, k = 12, 4
    band = {"c_min_ppm": 990_000, "l_max_ppm": 150_000, "ppm_max": 50_000, "elem_atol_exp": 10}
    tk = F.task()
    th, _ = tk.warm_start()
    miners = [F.addr(i) for i in range(n)]
    prm = F.params(th, k=k, band=band)
    states = F.per_miner_states(n)
    prev = F.warm_record("r3-multi", 0, miners, states, prm, SR.theta_root(th))
    log, roles_seen = [], []

    def one(r, withhold=False, **kw):
        nonlocal prev, states, th
        rnd_ = F.build_round(k=k, n_miners=n, r=r, prev=prev, theta=th, miner_states=states, campaign="r3-multi",
                             band=band, **kw)
        rc = F.record(rnd_, reveals=[]) if withhold else rnd_["receipts"]
        st, body = F.close(rnd_, receipts=rc)
        ver = F.verified(rnd_, body, receipts=rc)
        before = prev
        prev, states, th = F.advance(rnd_, body, ver, states, th)
        assert SR.make_header(prev, prm, SR.StubAnchor("r3-multi", miners).anchor(r + 1))["theta_root"] \
            == prev["theta_next_root"]
        log.append((r, st, prev["voids"]))
        roles_seen.append(rnd_["roles"])
        return rnd_, st, body, before

    r1, st, b1, _ = one(1)
    assert st == "commit" and len(b1["included"]) == 4
    rec1 = prev
    for r in (2, 3):
        rr, st, b, before = one(r, withhold=True)
        assert st == "void" and prev["states"] == before["states"] == rec1["states"]
        assert prev["theta_next_root"] == rec1["theta_next_root"] and prev["voids"] == r - 1
    assert roles_seen[0] != roles_seen[1] != roles_seen[2] != roles_seen[0]   # withholding cannot freeze roles
    rnd4 = F.build_round(k=k, n_miners=n, r=4, prev=prev, theta=th, miner_states=states, campaign="r3-multi",
                         band=band)
    cm = _seat(rnd4, "contributor", 1)[0]
    assert SR.bound_state(rnd4["header"], prev, cm)[0] != rnd4["header"]["init_state_sha"]
    r4, st, b4, _ = one(4, start_override={cm: "init"})
    assert st == "commit" and [d["reason"] for d in b4["dropped"] if d["seat"] == 1] == ["holder_reset"]
    assert prev["states"][cm] == [r4["header"]["init_state_sha"], 0] and prev["voids"] == 0
    rejoined = None
    for r in range(5, 17):
        rr, st, b, _ = one(r)
        assert st == "commit"
        hit = [e for e in b["included"] if e["leaf_signer"] == cm]
        if hit:
            rejoined = (r, hit[0])
            break
    assert rejoined is not None, log
    r_j, e = rejoined
    assert e["start_state_sha"] == SR.init_state_id(prm["param_spec"])
    assert prev["states"][cm][1] == 5                                     # t = H from the fresh init
    assert len(log) >= 5
