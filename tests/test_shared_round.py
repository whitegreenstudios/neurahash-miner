"""Shared-update round protocol, first slice (design SHARED_UPDATE_LANE_DESIGN_2026-11-29.md sec. 7): T1-T5, T8, T10
plus seat assignment, overflow bound, seat-counted-once and the canary gate. CPU only, numpy only, no network.
Each property test carries a positive control (the check can fire) and a reachability control (honest input passes).
The security-review regressions (P1-P10, receipts, beacon, per-miner state) are in test_shared_round_security.py."""
import collections
import hashlib
import os
import subprocess
import sys

import numpy as np
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["NEURAHASH_SHARED_ROUND"] = "shadow"          # the module refuses to run with the flag off (T10)
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from neura_l1 import shared_round as SR  # noqa: E402
import _shared_round_fixture as F  # noqa: E402

PY = sys.executable
def _m(i, tag="m"):
    """A synthetic CANONICAL miner address (lower-case 0x + 40 hex): the only form the protocol accepts (round 3)."""
    return "0x" + hashlib.sha256(("%s|%d" % (tag, i)).encode()).hexdigest()[:40]


MINERS30 = [_m(i) for i in range(30)]
VALS3 = [_m(i, "v") for i in range(3)]


def _hd(miners=MINERS30, beacon_ref="ee" * 32, **kw):
    """Header r = 3. Round 4: the beacon and the miner set come from the round's EXTERNAL ANCHOR; `beacon_ref` now
    seeds the anchor's randomness (a stand-in for another finalized lane step) and `miners` is its registry."""
    base = dict(param_spec=[["w", [4]]], validators=VALS3, k=8, d_commit=100, d_close=200, h_steps=5,
                rows_per_step=8, epoch_beacon="cd" * 32,
                max_screen_seats=SR.K_MAX)       # 2026-11-30: undeclared miners = singleton classes = screen seats
    base.update(kw)
    prm = SR.make_params(**base)
    prev = SR.make_record("c", 2, beacon_ref, miners, {}, params_sha=SR.params_sha("c", prm),
                          theta_next_root="00" * 32)   # the previous round's record: header r = 3
    anc = SR.make_anchor("c", 3, "aa" * 32, hashlib.sha256(beacon_ref.encode()).hexdigest(), miners)
    return SR.make_header(prev, prm, anc)


def _rand_leaves(n, seed=1, size=257):
    rng = np.random.default_rng(seed)
    lim = (1 << 37)
    return [{"a": rng.integers(-lim, lim, size=size, dtype=np.int64),
             "b": rng.integers(-lim, lim, size=(3, 5), dtype=np.int64)} for _ in range(n)]


def _contrib(rnd, seat):
    return rnd["by_role"]["contributor"][seat][0]


# ------------------------------------------------------------------------------------------------ seat assignment
def test_assign_roles_deterministic_and_complete():
    hd = _hd()
    miners = MINERS30
    a1 = SR.assign_roles(hd["beacon"], hd, miners)
    a2 = SR.assign_roles(hd["beacon"], hd, list(reversed(miners)))      # order irrelevant
    assert a1 == a2
    with pytest.raises(ValueError):                                      # round 3: duplicates are REFUSED
        SR.assign_roles(hd["beacon"], hd, list(reversed(miners)) + miners[:3])
    c = collections.Counter(r for r, _ in a1.values())
    assert c == {"contributor": 8, "replica": 8, "aggregator": 2, "spare": 12}
    assert sorted(s for r, s in a1.values() if r == "contributor") == list(range(1, 9))
    assert sorted(s for r, s in a1.values() if r == "replica") == list(range(1, 9))
    hd2 = _hd(beacon_ref="ff" * 32)                                     # another anchor randomness
    assert SR.assign_roles(hd2["beacon"], hd2, miners) != a1            # positive control: a new beacon reshuffles
    with pytest.raises(ValueError):
        SR.assign_roles("11" * 32, hd, miners)                         # beacon must match the header
    with pytest.raises(ValueError):
        SR.assign_roles(hd["beacon"], hd, miners[:29])                 # not the header's frozen miner set
    with pytest.raises(SR.NoRound):                                    # round 4: < 2K + n_agg miners is a no-round
        _hd(miners=miners[:15])


def test_assign_roles_unbiased_enough():
    """Stated test: over 2000 beacons with 40 miners and K = 8, each miner's contributor frequency must lie within
    5 binomial sigmas of p = 8/40 (sigma = sqrt(p(1-p)/n) ~ 0.0089, so |f - 0.2| <= 0.045), and a chi-square over
    the 40 miners must be below 100 (39 dof; the 99.99th percentile is ~76)."""
    miners = [_m(i) for i in range(40)]
    n = 2000
    cnt = collections.Counter()
    for b in range(n):
        ref = hashlib.sha256(b"beacon|%d" % b).hexdigest()
        hd = _hd(miners=miners, beacon_ref=ref, n_agg=0)
        for m, (role, _) in SR.assign_roles(hd["beacon"], hd, miners).items():
            if role == "contributor":
                cnt[m] += 1
    p = 8 / 40
    sig = (p * (1 - p) / n) ** 0.5
    assert all(abs(cnt[m] / n - p) <= 5 * sig for m in miners)
    exp = n * p
    chi2 = sum((cnt[m] - exp) ** 2 / exp for m in miners)
    assert chi2 < 100, chi2


def test_seat_rows_disjoint_within_round():
    hd = _hd(k=4, h_steps=5)
    rows = [SR.seat_rows("cd" * 32, 4000, hd, s) for s in range(1, 5)]
    flat = [i for r in rows for i in r]
    assert all(len(r) == 40 for r in rows) and len(set(flat)) == 160
    assert SR.seat_rows("cd" * 32, 4000, hd, 1) == rows[0]                 # deterministic


# ------------------------------------------------------------------------------------------------ T1 / T2
def test_t1_tree_shape_invariance():
    leaves = _rand_leaves(200)
    roots = [SR.aggregate_tree(leaves, f)["root_sum"] for f in (2, 3, 7, 32, 1000)]
    flat = {k: np.sum(np.stack([lf[k] for lf in leaves]), axis=0) for k in ("a", "b")}
    for rt in roots:
        assert all(np.array_equal(rt[k], flat[k]) for k in flat)
    shas = {SR.aggregate_tree(leaves, f)["root_sha"] for f in (2, 3, 7, 32, 1000)}
    assert len(shas) == 1
    # arrival order is irrelevant too
    rev = SR.aggregate_tree(list(reversed(leaves)), 5)
    assert rev["root_sha"] in shas and rev["count"] == 200
    # positive control: a one-unit change in one leaf changes the root
    leaves[57]["a"][3] += 1
    assert SR.aggregate_tree(leaves, 7)["root_sha"] not in shas


def test_t1_cross_process_threads():
    code = ("import sys; sys.path.insert(0, %r); sys.path.insert(0, %r);"
            "import test_shared_round as T; from neura_l1 import shared_round as SR;"
            "print(SR.aggregate_tree(T._rand_leaves(200), 7)['root_sha'])") % (ROOT, HERE)
    out = []
    for th in ("1", "4"):
        env = dict(os.environ, OMP_NUM_THREADS=th, OPENBLAS_NUM_THREADS=th, MKL_NUM_THREADS=th,
                   CUDA_VISIBLE_DEVICES="-1")
        r = subprocess.run([PY, "-c", code], capture_output=True, text=True, encoding="utf-8", env=env, timeout=120)
        assert r.returncode == 0, r.stderr[-2000:]
        out.append(r.stdout.strip().splitlines()[-1])
    assert out[0] == out[1] == SR.aggregate_tree(_rand_leaves(200), 7)["root_sha"]


def test_t2_fixed_point_precision_vs_float64():
    rnd = F.build_round(k=8, n_miners=16, n_agg=0)
    leaves = [x[0][1] for x in rnd["by_role"]["contributor"].values()]
    fx = [SR.to_fixed(d) for d in leaves]
    tree = SR.aggregate_tree(fx, 3)
    mean = SR.mean_float64(tree["root_sum"], tree["count"])
    ref = {k: np.mean(np.stack([SR.bf16_to_fp32(d[k]).astype(np.float64) for d in leaves]), axis=0) for k in mean}
    err = max(float(np.abs(mean[k] - ref[k]).max()) for k in mean)
    assert err <= 2.0 ** -39, err
    assert any(np.abs(ref[k]).max() > 1e-3 for k in ref)                  # reachability: real, non-trivial leaves


# ------------------------------------------------------------------------------------------------ overflow bound
def test_no_int64_overflow_at_k8_max_clip():
    hd = _hd(k=8)
    lim = SR.elem_clip_int(hd)
    assert lim == 1 << 37
    big = {"w": SR.fp32_to_bf16(np.full(1000, 1e6, np.float32))}         # far beyond the clip: clamped to 2^-3
    fx = SR.to_fixed(big)
    assert int(fx["w"].max()) == lim
    for sign in (1, -1):
        leaves = [{"w": np.full(1000, sign * lim, np.int64)} for _ in range(8)]
        t = SR.aggregate_tree(leaves, 2)
        assert np.all(t["root_sum"]["w"] == sign * 8 * lim)              # exact, no wrap
        assert abs(int(t["root_sum"]["w"][0])) < SR.FLOAT64_EXACT
        assert SR.norm2_fixed(leaves[0]) == 1000 * lim * lim              # exact norm at the bound
    with pytest.raises(ValueError):
        _hd(k=9)                                                           # K_MAX = 8
    with pytest.raises(ValueError):
        _hd(scale_exp=52, elem_clip_exp=0)                                 # 8 * 2^52 >= 2^53
    with pytest.raises(OverflowError):
        SR.aggregate_tree([{"w": np.full(4, 1 << 61, np.int64)}] * 8, 2)  # generic guard
    nan = {"w": np.array([0x7FC0], np.uint16)}
    with pytest.raises(ValueError):
        SR.to_fixed(nan)


# ------------------------------------------------------------------------------------------------ T3 deadlines
def test_t3_deadline_quorum():
    # no spares: exactly one leaf per seat. receipt_grace = 60: receipts up to t = 260 are part of the record, so a
    # reveal receipted at 250 is IN the record and refused as late (round 2: receipts after the cutoff never count)
    rnd = F.build_round(k=4, n_miners=8, n_agg=0, receipt_grace=60)
    # no early close: the closer could otherwise pick the cutoff (security review finding 5), nor before the grace
    assert F.close(rnd, now=150) == ("wait", None)
    assert F.close(rnd, now=200) == ("wait", None)
    st, body = F.close(rnd, now=260)
    assert st == "commit" and body["count"] == 4                          # all in by D3
    c1, c2, c3 = (_contrib(rnd, s) for s in (1, 2, 3))
    late = {SR.obj_id(c1[3]), SR.obj_id(c2[3])}                            # seats 1, 2 reveal after D3
    rec = F.record(rnd, rt=lambda rv: 250 if SR.obj_id(rv) in late else 150)
    assert F.close(rnd, receipts=rec, now=150) == ("wait", None)
    st, body = F.close(rnd, receipts=rec, now=260)
    assert st == "commit" and [e["seat"] for e in body["included"]] == [3, 4]      # 2 of 4 = q_min 50%
    assert any(d["seat"] == 1 and d["reason"] == "no_valid_leaf" for d in body["dropped"])
    assert sum(r["reason"] == "reveal_after_deadline" for r in body["refused"]) == 2
    lines = SR.share_lines(F.verified(rnd, body, receipts=rec), {}, 1000)
    assert c1[0] not in {ln["miner"] for ln in lines}                     # late leaf unpaid
    late3 = late | {SR.obj_id(c3[3])}
    rec3 = F.record(rnd, rt=lambda rv: 250 if SR.obj_id(rv) in late3 else 150)
    st, why = F.close(rnd, receipts=rec3, now=261)
    assert st == "void" and "quorum 1 < 2" in why["reason"]          # round 3: a void close is a body too
    c4 = _contrib(rnd, 4)[2]
    rec4 = F.record(rnd, ct=lambda c: 101 if c is c4 else 10)
    st, body = F.close(rnd, receipts=rec4, now=260)
    assert st == "commit" and 4 not in [e["seat"] for e in body["included"]]
    assert any(x["reason"] == "commit_after_deadline" for x in body["refused"])


# ------------------------------------------------------------------------------------------------ T4 commit-reveal
def test_t4_commit_reveal():
    rnd = F.build_round(k=4, n_miners=8, n_agg=0)
    hd, roles = rnd["header"], rnd["roles"]
    m, d, c, rv, salt, _, _ = _contrib(rnd, 2)
    assert SR.verify_commit(c, hd, roles) == (True, "ok")                  # reachability
    assert SR.verify_reveal(rv, c, hd, d) == (True, "ok")
    other = _contrib(rnd, 3)[1]
    assert SR.verify_reveal(rv, c, hd, other) == (False, "reveal_sha_mismatch")
    assert "leaf_sha" not in c["body"] and c["body"]["commit_hash"] != SR.leaf_sha(d)   # the leaf hash is not public
    bad = dict(c, body=dict(c["body"], norm2=str(int(c["body"]["norm2"]) + 1)))
    assert SR.verify_commit(bad, hd, roles)[1] == "bad_signature"          # body edited after signing
    aft = c["body"]["state_after_sha"]
    lie = SR.make_commit(rnd["accts"][m], hd, 2, "contributor", d, 40, c["body"]["start_state_sha"], salt, aft)
    lie["body"]["norm2"] = "1"
    from neura_l1.signing import sign_bytes
    lie["sig"] = sign_bytes(rnd["accts"][m], SR.canonical(lie["body"]), domain=SR.COMMIT_DOMAIN)
    assert SR.verify_commit(lie, hd, roles) == (True, "ok")
    assert SR.verify_reveal(SR.make_reveal(rnd["accts"][m], hd, lie, d, salt), lie, hd, d) \
        == (False, "norm2_mismatch")                                       # a lied norm cannot dodge the clip
    wrong_seat = SR.make_commit(rnd["accts"][m], hd, 3, "contributor", d, 40, c["body"]["start_state_sha"], salt,
                                aft)
    assert SR.verify_commit(wrong_seat, hd, roles) == (False, "not_assigned")
    assert SR.verify_commit(SR.make_commit(rnd["accts"][m], hd, 2, "contributor", d, 39,
                                           c["body"]["start_state_sha"], salt, aft), hd, roles)[1] == "wrong_rows"
    # a published leaf whose bytes do not hash to the revealed sha is refused at close: the seat has no valid leaf
    lv = dict(rnd["leaves"])
    lv[SR.leaf_sha(d)] = other
    st, body = F.close(rnd, leaves=lv, now=200)
    assert 2 not in [e["seat"] for e in body["included"]]
    assert any(r["reason"] == "reveal_sha_mismatch" for r in body["refused"])
    # equivocation: a second on-time commit for the same seat with different bytes
    eq = SR.make_commit(rnd["accts"][m], hd, 2, "contributor", other, 40, c["body"]["start_state_sha"], "s2", aft)
    commits = rnd["commits"] + [eq]
    st, body = F.close(rnd, commits=commits, receipts=F.record(rnd, commits=commits), now=200)
    assert any(f["kind"] == "commit_equivocation" and f["seat"] == 2 for f in body["faults"])
    assert 2 not in [e["seat"] for e in body["included"]]


# ------------------------------------------------------------------------------------------------ T5 clipping
def test_t5_clipping_caps_poisoned_leaf():
    # The clip must hold even when a colluding contributor + replica pair gets a 1000x leaf past the band (the
    # replica reveals the same poison with a 1-ulp bf16 nudge, so it is not a byte copy and passes the band).
    rnd = F.build_round(k=8, n_miners=16, n_agg=0)
    hd = rnd["header"]
    st, honest = F.close(rnd, now=200)
    assert st == "commit" and honest["clipped"] == [] and honest["count"] == 8   # reachability: no honest clip
    m, d, c, rv, salt, _, start = _contrib(rnd, 5)
    rm, rd, rc, rrv, rsalt, _, _ = rnd["by_role"]["replica"][5][0]
    poison = {k: SR.fp32_to_bf16(SR.bf16_to_fp32(v) * 1000.0) for k, v in d.items()}
    nudge = {k: SR.fp32_to_bf16(SR.bf16_to_fp32(v) * np.float32(1 + 2 ** -7)) for k, v in poison.items()}
    ss = c["body"]["start_state_sha"]
    pc = SR.make_commit(rnd["accts"][m], hd, 5, "contributor", poison, 40, ss, salt, c["body"]["state_after_sha"])
    prv = SR.make_reveal(rnd["accts"][m], hd, pc, poison, salt)
    qc = SR.make_commit(rnd["accts"][rm], hd, 5, "replica", nudge, 40, ss, rsalt, rc["body"]["state_after_sha"], m)
    qrv = SR.make_reveal(rnd["accts"][rm], hd, qc, nudge, rsalt)
    commits = [x for x in rnd["commits"] if x is not c and x is not rc] + [pc, qc]
    reveals = [x for x in rnd["reveals"] if x is not rv and x is not rrv] + [prv, qrv]
    lv = dict(rnd["leaves"], **{SR.leaf_sha(poison): poison, SR.leaf_sha(nudge): nudge})
    st, body = F.close(rnd, commits=commits, reveals=reveals, leaves=lv,
                       receipts=F.record(rnd, commits=commits, reveals=reveals), now=200)
    assert st == "commit" and body["clipped"] == [5]
    tau = int(body["tau"])
    fx = {e["seat"]: SR.to_fixed(lv[e["leaf_sha"]]) for e in body["included"]}
    clipped = {s: SR.clip_fixed(v, tau)[0] for s, v in fx.items()}
    with_att = SR.aggregate_tree(list(clipped.values()), 32)["root_sum"]
    without = SR.aggregate_tree([v for s, v in clipped.items() if s != 5], 32)["root_sum"]
    move2 = SR.norm2_fixed({k: with_att[k] - without[k] for k in with_att})
    assert move2 <= tau * tau                                                    # influence on the mean <= tau / K
    assert SR.norm2_fixed(fx[5]) > (3 * tau) ** 2      # positive control: > 3 tau unclipped, even after the 2^-3 clamp
    assert SR.norm2_fixed(clipped[5]) <= tau * tau


# ------------------------------------------------------------------------------------------------ seat counted once
def test_seat_delivered_twice_counts_once():
    # per-miner kept state: spares train from their OWN state, so their leaves differ (not byte copies)
    states = F.per_miner_states(12)
    rnd = F.build_round(k=4, n_miners=12, n_agg=0, miner_states=states)    # 4 spares, one backing each seat
    st, body = F.close(rnd, now=200)
    assert st == "commit" and body["count"] == 4
    for e in body["included"]:
        assert e["leaf_role"] == "contributor" and len(e["extra"]) == 1   # the spare only compares
    spare_m = rnd["by_role"]["spare"][1][0][0]
    lines = SR.share_lines(F.verified(rnd, body), {}, 10_000)
    by = {ln["miner"]: ln for ln in lines}
    assert spare_m not in by                     # a spare that did not FILL a seat earns nothing (review finding 2)
    assert len(lines) == len(set(by)) == 8       # 4 contributors + 4 replicas
    # the contributor of seat 1 is absent: the spare's leaf fills the seat, still once, and is paid as the seat
    # (shared start state, so the replica's comparison is valid)
    rnd2 = F.build_round(k=4, n_miners=12, n_agg=0)
    c1 = _contrib(rnd2, 1)
    commits = [c for c in rnd2["commits"] if c is not c1[2]]
    reveals = [x for x in rnd2["reveals"] if x is not c1[3]]
    st, body = F.close(rnd2, commits=commits, reveals=reveals,
                       receipts=F.record(rnd2, commits=commits, reveals=reveals), now=200)
    e1 = body["included"][0]
    spare2 = rnd2["by_role"]["spare"][1][0][0]
    assert e1["seat"] == 1 and e1["leaf_role"] == "spare" and e1["leaf_signer"] == spare2 and body["count"] == 4
    rec2 = F.record(rnd2, commits=commits, reveals=reveals)
    by = {ln["miner"]: ln["units"]
          for ln in SR.share_lines(F.verified(rnd2, body, commits=commits, reveals=reveals, receipts=rec2), {}, 10_000)}
    assert by[spare2] == SR.DEFAULT_SHARE_WEIGHTS["seat"]
    # per-miner states: the filling spare's bound state differs from the absent contributor's. The replica recomputed
    # from the contributor's state and NAMES the contributor (for_holder): it acted on the rule, the named holder did
    # not hold, so the seat is dropped as holder_ineligible with NO replica fault (round 3, finding 5; round 2 blamed
    # the honest replica with a replica_fault here). The spare is not faulted either.
    c1 = _contrib(rnd, 1)
    commits = [c for c in rnd["commits"] if c is not c1[2]]
    reveals = [x for x in rnd["reveals"] if x is not c1[3]]
    st, body = F.close(rnd, commits=commits, reveals=reveals,
                       receipts=F.record(rnd, commits=commits, reveals=reveals), now=200)
    assert 1 not in [e["seat"] for e in body["included"]]
    assert {"seat": 1, "reason": "holder_ineligible"} in [{k: d[k] for k in ("seat", "reason")}
                                                          for d in body["dropped"]]
    assert not [f for f in body["faults"] if f["kind"] == "replica_fault"]
    assert not any(f.get("signer") == spare_m or f.get("leaf_signer") == spare_m for f in body["faults"])
    # positive control: a replica that NAMES the spare (the actual holder) but recomputed from another state is
    # faulted (state_mismatch), so the replica-fault path still fires when the replica's own claim is false
    rnd4 = F.build_round(k=4, n_miners=12, n_agg=0, miner_states=states, replica_for={1: spare_m})
    c1 = _contrib(rnd4, 1)
    commits = [c for c in rnd4["commits"] if c is not c1[2]]
    reveals = [x for x in rnd4["reveals"] if x is not c1[3]]
    st, body = F.close(rnd4, commits=commits, reveals=reveals,
                       receipts=F.record(rnd4, commits=commits, reveals=reveals), now=200)
    rep1 = rnd4["by_role"]["replica"][1][0][0]
    assert [(f["signer"], f["reason"]) for f in body["faults"] if f["kind"] == "replica_fault"] \
        == [(rep1, "state_mismatch")]
    assert {"seat": 1, "reason": "replica_fault"} in [{k: d[k] for k in ("seat", "reason")} for d in body["dropped"]]
    # the honest replica recomputes from the spare's bound state (the holder fixed at D1): the spare fills the seat
    rnd3 = F.build_round(k=4, n_miners=12, n_agg=0, miner_states=states, replica_from={1: spare_m})
    c1 = _contrib(rnd3, 1)
    commits = [c for c in rnd3["commits"] if c is not c1[2]]
    reveals = [x for x in rnd3["reveals"] if x is not c1[3]]
    rec3 = F.record(rnd3, commits=commits, reveals=reveals)
    st, body = F.close(rnd3, commits=commits, reveals=reveals, receipts=rec3, now=200)
    e1 = [e for e in body["included"] if e["seat"] == 1][0]
    assert e1["leaf_signer"] == spare_m and e1["replica_role"] == "replica"
    by = {ln["miner"]: ln["units"]
          for ln in SR.share_lines(F.verified(rnd3, body, commits=commits, reveals=reveals, receipts=rec3), {}, 10_000)}
    assert by[spare_m] == SR.DEFAULT_SHARE_WEIGHTS["seat"]


# ------------------------------------------------------------------------------------------------ apply sign
def test_apply_aggregate_sign_matches_runner():
    rnd = F.build_round(k=4, n_miners=8, n_agg=0)
    tk, th = F.task(), rnd["theta"]
    d = _contrib(rnd, 1)[1]
    rows = SR.seat_rows(rnd["epoch_beacon"], len(tk.rows), rnd["header"], 1)
    _, _, th_h = F.inner_train(tk, th, rows, 5, state=rnd["state"])
    t = SR.aggregate_tree([SR.to_fixed(d)], 2)
    new = SR.apply_aggregate(th, t["root_sum"], t["count"])                # theta - Delta, Delta = theta - theta_H
    for k in th:
        ulp = np.abs(SR.bf16_to_fp32(d[k])) * 2.0 ** -7 + 1e-12            # Delta was rounded to bf16
        assert np.all(np.abs(new[k] - th_h[k]) <= ulp + 1e-6)
    assert SR.apply_aggregate(th, t["root_sum"], 0)["lora_A"].tobytes() == th["lora_A"].tobytes()


# ------------------------------------------------------------------------------------------------ T8 payout
def test_t8_payout_lines_exact():
    rnd = F.build_round(k=4, n_miners=12)
    st, body = F.close(rnd, now=200)
    ver = F.verified(rnd, body)
    for reward in (1, 7, 999_999_937, 10 ** 15 + 3):
        lines = SR.share_lines(ver, {}, reward)
        assert sum(ln["amount_nano"] for ln in lines) == reward
        assert all(isinstance(ln["amount_nano"], int) and not isinstance(ln["amount_nano"], bool) for ln in lines)
        assert [ln["miner"] for ln in lines] == sorted(ln["miner"] for ln in lines)
        assert len({ln["miner"] for ln in lines}) == len(lines)          # no double pay
    l1 = SR.share_lines(ver, {}, 12345)
    assert SR.share_root(l1) == SR.share_root(list(reversed(l1)))         # root stable, order-free
    assert SR.share_lines(ver, {}, 12345) == l1                           # deterministic
    with pytest.raises(TypeError):
        SR.share_lines(ver, {}, 1.5)
    with pytest.raises(TypeError):
        SR.share_lines(ver, {}, 100, weights={"seat": 1.0, "replica": 1})
    with pytest.raises(TypeError):
        SR.share_root([{"miner": "x", "units": 1, "amount_nano": 2.0}])
    failed = SR.share_lines(ver, {1: "fail"}, 12345)                     # a spot-failed seat earns nothing
    s1 = body["included"][0]
    assert s1["leaf_signer"] not in {ln["miner"] for ln in failed}
    dup = dict(body, included=body["included"] + body["included"][:1])
    assert F.rederive(rnd, dup)[0] is False                               # a seat listed twice never verifies
    with pytest.raises(TypeError):
        SR.share_lines(dup, {}, 100)                                      # and payouts take only a Verified close
    # canary gate (review finding 9): only a verdict OBJECT bound to (header_sha, r, theta_next_root)
    ok = SR.canary_verdict(ver, "PASS")
    assert SR.payable(l1, ok, ver) == l1 and SR.merge_allowed(ok, ver)
    assert SR.payable(l1, "PASS", ver) == [] and not SR.merge_allowed("PASS", ver)   # bare string refused
    assert SR.payable(l1, None, ver) == [] and SR.payable(l1, SR.canary_verdict(ver, "FAIL"), ver) == []
    assert not SR.merge_allowed(dict(ok, r=body["r"] + 1), ver)
    assert not SR.merge_allowed(dict(ok, theta_next_root="11" * 32), ver)
    assert not SR.merge_allowed(dict(ok, header_sha="22" * 32), ver)
    assert not SR.merge_allowed(ok, body)                                 # an unverified body never merges


# ------------------------------------------------------------------------------------------------ T10 default off
def test_t10_default_off_and_no_gpu(monkeypatch):
    env = {k: v for k, v in os.environ.items() if k != SR.MODE_ENV}
    env["CUDA_VISIBLE_DEVICES"] = "-1"
    # PUBLIC 3.10.0: the lane / payout modules of the private list are not shipped; import those this tree has
    # (pool_allreduce always: the shared round's only neura_l1 import at load).
    mods = [m for m in ("glm_lane_step", "lane_payout_rule", "glm_payout", "canary_l1", "pool_allreduce")
            if os.path.isfile(os.path.join(ROOT, "neura_l1", m + ".py"))]
    assert "pool_allreduce" in mods
    code = ("import sys; sys.path.insert(0, %r);"
            "import " + ", ".join("neura_l1." + m for m in mods) + ";"
            "print('LEAK' if 'neura_l1.shared_round' in sys.modules else 'CLEAN')") % ROOT
    r = subprocess.run([PY, "-c", code], capture_output=True, text=True, encoding="utf-8", env=env, timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert r.stdout.strip().splitlines()[-1] == "CLEAN"
    assert SR.mode({}) == "off" and SR.mode({SR.MODE_ENV: "shadow"}) == "shadow"
    assert SR.mode({SR.MODE_ENV: "enforce"}) == "off"                     # unknown value -> off
    for name in ("shared_round.py", "shared_round_verify.py"):
        src = open(os.path.join(ROOT, "neura_l1", name), encoding="utf-8").read()
        assert "torch" not in src and "cuda" not in src.lower().replace("cuda_visible", "")
    # default off is ENFORCED: with the flag unset, every public entry point refuses
    rnd = F.build_round(k=4, n_miners=8, n_agg=0)
    st, body = F.close(rnd, now=200)
    assert st == "commit"                                                 # reachability with the flag on
    monkeypatch.delenv(SR.MODE_ENV, raising=False)
    with pytest.raises(SR.SharedRoundOff):
        F.close(rnd, now=200)
    with pytest.raises(SR.SharedRoundOff):
        F.rederive(rnd, body)
    with pytest.raises(SR.SharedRoundOff):
        SR.share_lines(body, {}, 100)
    with pytest.raises(SR.SharedRoundOff):
        SR.to_fixed({"w": np.zeros(2, np.uint16)})                        # round 2: every public function
    with pytest.raises(SR.SharedRoundOff):
        _hd()
    with pytest.raises(SR.SharedRoundOff):
        SR.assign_roles(rnd["header"]["beacon"], rnd["header"], rnd["miners"])
    monkeypatch.setenv(SR.MODE_ENV, "enforce")                            # unknown value is still off
    with pytest.raises(SR.SharedRoundOff):
        F.close(rnd, now=200)
