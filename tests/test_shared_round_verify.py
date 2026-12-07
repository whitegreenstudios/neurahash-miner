"""Validator side of the shared-update round (design sec. 2.1, sec. 7): T6 band, T7 partial fraud, re-derivation and
a dishonest closer, spot sampling, and T9 (archived N3-C1FO DiLoCo parts, read-only, skipped if absent)."""
import hashlib
import json
import lzma
import os
import struct
import sys

import numpy as np
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["NEURAHASH_SHARED_ROUND"] = "shadow"          # the module refuses to run with the flag off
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
    return F.build_round(k=4, n_miners=12)


def _leaves(r):
    return r["leaves"]


# ------------------------------------------------------------------------------------------------ T6 band
def test_t6_band_reachability_and_positive_controls(rnd):
    tk, th, hd = F.task(), rnd["theta"], rnd["header"]
    rows = SR.seat_rows(rnd["epoch_beacon"], len(tk.rows), hd, 2)
    st0 = rnd["state"]
    honest, _, _ = F.inner_train(tk, th, rows, 5, state=st0)
    replica, _, _ = F.inner_train(tk, th, rows, 5, state=st0, bf16_inputs=True)   # a different GPU
    diff = sum(int((honest[k] != replica[k]).sum()) for k in honest)
    assert diff > 100                                                         # genuinely not bit-identical
    # 2026-11-30: SR.DEFAULT_BAND is now E0's GLM band; this fixture's honest cross-'GPU' noise is checked with
    # its own screen band (F.FIXTURE_BAND, the pre-E0 values this test always used)
    ok, st = V.band_check(honest, replica, **F.FIXTURE_BAND)
    assert ok, st                                                             # reachability
    rng = np.random.default_rng(0)
    bad = {
        "random": {k: SR.fp32_to_bf16(rng.standard_normal(v.shape).astype(np.float32) * 1e-2)
                   for k, v in honest.items()},
        "scaled_x0.5": {k: SR.fp32_to_bf16(SR.bf16_to_fp32(v) * 0.5) for k, v in honest.items()},
        "h_minus_1": F.inner_train(tk, th, rows[:32], 4, state=st0)[0],
        "wrong_shard": F.inner_train(tk, th, SR.seat_rows(rnd["epoch_beacon"], len(tk.rows), hd, 3), 5,
                                     state=st0)[0],
        "fresh_state": F.inner_train(tk, th, rows, 5)[0],      # inner moments reset: outside the band too
    }
    hd99 = dict(hd, epoch_beacon="99" * 32)                                 # another epoch's row order
    th_next = F.inner_train(tk, th, SR.seat_rows("99" * 32, len(tk.rows), hd99, 1), 5, state=st0)[2]
    bad["stale_theta"] = honest
    for name, d in bad.items():
        ref = replica if name != "stale_theta" else F.inner_train(tk, th_next, rows, 5, state=st0, bf16_inputs=True)[0]
        ok, st = V.band_check(d, ref, **F.FIXTURE_BAND)
        assert not ok, (name, st)
    assert not V.band_check({"x": np.zeros(3, np.uint16)}, {"y": np.zeros(3, np.uint16)})[0]
    assert not V.band_check(honest, {k: np.zeros_like(v) for k, v in honest.items()})[0]
    # with the header's param_spec, a leaf with any other names / shapes / dtype fails (no broadcasting)
    spec = hd["param_spec"]
    assert V.band_check(honest, replica, param_spec=spec, **F.FIXTURE_BAND)[0]                  # reachability with the spec
    scalar = {k: np.array(SR.fp32_to_bf16(np.float32(0.125))) for k in honest}
    assert not V.band_check(scalar, scalar, param_spec=spec)[0]
    assert V.band_check(scalar, scalar, param_spec=spec)[1]["reason"] == "shape_mismatch"
    # the band is a parameter: a band loose enough admits x0.5 (shows the defaults, not the code, decide)
    assert V.band_check(bad["scaled_x0.5"], honest, c_min_ppm=900_000, l_max_ppm=600_000, ppm_max=1_000_000)[0]


def test_replica_mismatch_flags_and_excludes_seat(rnd):
    hd, roles = rnd["header"], rnd["roles"]
    m, d, c, rv, salt, _, _ = rnd["by_role"]["replica"][3][0]
    junk = {k: SR.fp32_to_bf16(SR.bf16_to_fp32(v) * 0.5) for k, v in d.items()}   # replica disagrees
    holder = rnd["by_role"]["contributor"][3][0][0]
    jc = SR.make_commit(rnd["accts"][m], hd, 3, "replica", junk, 40, c["body"]["start_state_sha"], salt,
                        c["body"]["state_after_sha"], holder)
    jr = SR.make_reveal(rnd["accts"][m], hd, jc, junk, salt)
    commits = [jc if x is c else x for x in rnd["commits"]]
    reveals = [jr if x is rv else x for x in rnd["reveals"]]
    st, body = F.close(rnd, commits=commits, reveals=reveals, leaves=dict(rnd["leaves"], **{SR.leaf_sha(junk): junk}),
                       receipts=F.record(rnd, commits=commits, reveals=reveals), now=200)
    assert st == "commit" and [e["seat"] for e in body["included"]] == [1, 2, 4]
    assert {"seat": 3, "reason": "band_fail"} in [{k: x[k] for k in ("seat", "reason")} for x in body["dropped"]]
    assert not any(f.get("seat") == 3 for f in body["faults"])           # 2026-11-30: a screen fail is never a fault
    st, body = F.close(rnd, now=200)
    assert [e["band"] for e in body["included"]] == ["pass"] * 4               # within the band: accepted


# ------------------------------------------------------------------------------------------------ T7 partials
def test_t7_partial_tamper_and_fraud_proof():
    rng = np.random.default_rng(3)
    leaves = [{"w": rng.integers(-1 << 30, 1 << 30, size=64, dtype=np.int64)} for _ in range(9)]
    agg = F.key(99)
    t = SR.aggregate_tree(leaves, 3, sign_with=agg, round_tag="r1")
    p = t["levels"][1][1]                                                     # covers leaves 3..5
    kids = leaves[3:6]
    assert V.verify_partial(p, kids) == (True, None) and V.fraud_proof(p, kids) is None
    assert SR.partial_signer(p) == agg.address
    bad_sum = {"w": kids[0]["w"] + kids[1]["w"] + kids[2]["w"]}
    bad_sum["w"][7] += 1
    forged = SR.sign_partial(agg, dict(p, sum_sha=SR.partial_hash(bad_sum)), "r1")   # a signed lie
    ok, why = V.verify_partial(forged, kids)
    assert not ok and why == "sum_mismatch"
    proof = V.fraud_proof(forged, kids)
    proof = json.loads(json.dumps(proof, default=lambda a: a.tolist()))       # self-contained: survives the wire
    proof["children"] = [{k: np.asarray(v, np.int64) for k, v in c.items()} for c in proof["children"]]
    assert V.check_fraud_proof(proof, expected_signer=agg.address)
    honest_claim = dict(proof, partial=p)
    assert not V.check_fraud_proof(honest_claim)                              # no fraud in an honest partial
    fake = dict(proof, children=[{"w": kids[0]["w"] + 1}] + proof["children"][1:])
    assert not V.check_fraud_proof(fake)                                      # reporter must show the real children
    assert not V.check_fraud_proof(proof, expected_signer=F.key(98).address)


# ------------------------------------------------------------------------------------------------ re-derivation
def test_rederive_honest_and_dishonest_closer(rnd):
    st, body = F.close(rnd, now=200)
    lv = _leaves(rnd)
    assert F.rederive(rnd, body)[0] is True
    # bit-exact across tree shapes: a validator using another fan-in gets the same aggregate
    assert F.rederive(rnd, body, fanin=2)[0] is True

    def bad(**kw):
        b = json.loads(json.dumps(body))
        b.update(kw)
        return b
    cases = {
        "aggregate_sha": bad(aggregate_sha="00" * 32),
        "tau": bad(tau=str(int(body["tau"]) // 3)),
        "theta_next_root": bad(theta_next_root="11" * 32),
        "count": bad(count=body["count"] + 1),
        "clipped": bad(clipped=[1]),
        "leaf_root": bad(leaf_root="22" * 32),
    }
    for field, b in cases.items():
        ok, why = F.rederive(rnd, b)
        assert not ok and why["field"] in (field, "tau", "clipped"), (field, why)
    # a closer that puts another seat's (valid, revealed) leaf into seat 2, with no commit for it there
    swap = json.loads(json.dumps(body))
    swap["included"][1]["leaf_sha"] = SR.leaf_sha(rnd["by_role"]["contributor"][3][0][1])
    ok, why = F.rederive(rnd, swap)
    assert not ok
    # a closer that includes a seat whose leaf fails the band against its replica
    d = rnd["by_role"]["contributor"][4][0][1]
    junk = {k: SR.fp32_to_bf16(SR.bf16_to_fp32(v) * 0.5) for k, v in d.items()}
    lie = json.loads(json.dumps(body))
    lie["included"][3]["leaf_sha"] = SR.leaf_sha(junk)
    lv2 = dict(lv)
    lv2[SR.leaf_sha(junk)] = junk
    ok, why = F.rederive(rnd, lie, leaves=lv2)
    assert not ok and why["field"] == "band_recheck"
    dup = json.loads(json.dumps(body))
    dup["included"][1]["seat"] = 1
    assert F.rederive(rnd, dup)[1]["field"] == "included_seats"
    short = json.loads(json.dumps(body))
    short["included"] = short["included"][:1]
    assert F.rederive(rnd, short)[1]["field"] == "quorum"


def test_spot_sample():
    seats = range(1, 9)
    assert V.spot_sample("ab" * 32, seats) == list(range(1, 9))               # default p = 100%
    assert V.spot_sample("ab" * 32, seats, p_ppm=0) == []
    half = [V.spot_sample(hashlib.sha256(b"%d" % i).hexdigest(), seats, 500_000) for i in range(400)]
    frac = sum(len(h) for h in half) / (400 * 8)
    assert 0.45 < frac < 0.55
    assert V.spot_sample("cd" * 32, seats, 500_000) == V.spot_sample("cd" * 32, seats, 500_000)


# ------------------------------------------------------------------------------------------------ T9 archived parts
ARCH = "E:/rsft_runs/glm47h1x/anchor_archive_s3_2026-11-07"
RUN = "glm47n3c1fo_s3r4"


def _decode_nhpc(wire, raw_len):
    """Read-only port of the runner's repl_part_decode (bf16hi-xz1)."""
    assert wire[:4] == b"NHPC"
    ver, cid, n, zl = struct.unpack("<BBQQ", wire[4:22])
    assert ver == 1 and cid == 1 and n == raw_len and len(wire) == 22 + zl + raw_len // 2
    hi = lzma.LZMADecompressor(format=lzma.FORMAT_XZ, memlimit=1 << 26).decompress(wire[22:22 + zl],
                                                                                   max_length=raw_len // 2 + 1)
    assert len(hi) == raw_len // 2
    out = np.empty(raw_len, np.uint8)
    out[1::2] = np.frombuffer(hi, np.uint8)
    out[0::2] = np.frombuffer(wire[22 + zl:], np.uint8)
    return out.view("<u2")


def test_t9_archived_n3c1fo_parts():
    path = os.path.join(ARCH, "ARCHIVE.json")
    if not os.path.exists(path):
        pytest.skip("archived N3-C1FO parts not on disk: %s" % path)
    nm = json.load(open(path, encoding="utf-8"))["name_map"]
    parts, metas = [], []
    for node in "ABC":
        g = nm["eph/op/%s/%s/g0001" % (RUN, node)]
        meta = json.loads(open(os.path.join(ARCH, "objects", g["sha256"]), "rb").read())
        x = nm["eph/op/%s/%s/x0001" % (RUN, node)]
        wire = open(os.path.join(ARCH, "objects", x["sha256"]), "rb").read()
        assert hashlib.sha256(wire).hexdigest() == x["sha256"]
        u16 = _decode_nhpc(wire, meta["raw_bytes"])
        del wire
        assert hashlib.sha256(u16.tobytes()).hexdigest() == meta["raw_sha"]
        parts.append(u16)
        metas.append(meta)
    rows = [m["rows"] for m in metas]
    print("T9: run %s r1 parts A/B/C, numel %d, rows %s" % (RUN, parts[0].size, rows))
    chunk = 1 << 21
    n2 = [0, 0, 0]
    worst = 0.0
    over_ulp = 0
    for s in range(0, parts[0].size, chunk):
        fx = [SR.to_fixed({"d": p[s:s + chunk]}) for p in parts]
        for i in range(3):
            n2[i] += SR.norm2_fixed(fx[i])
        t = SR.aggregate_tree(fx, 2)
        mine = SR.mean_float64(t["root_sum"], t["count"])["d"].astype(np.float32)
        ref = (sum(SR.bf16_to_fp32(p[s:s + chunk]).astype(np.float64) for p in parts) / 3.0).astype(np.float32)
        ulp = np.spacing(np.abs(ref)).astype(np.float64)
        err = np.abs(mine.astype(np.float64) - ref.astype(np.float64))
        # Spec T9 says "within 1 fp32 ULP". That cannot hold where parts CANCEL: fixed point at 2^-40 has an
        # absolute error <= 2^-41 per part, which exceeds 1 ULP of a mean much smaller than its parts (measured:
        # 1 of 29,535,232 elements, parts -2.57e-5 / +2.31e-5 / +3.7e-11, mean -8.7e-7). Bound used: 1 ULP + 2^-41.
        assert not (err > ulp + 2.0 ** -41).any(), "outside 1 ULP + 2^-41 at %d elements" % int((err > ulp + 2.0 ** -41).sum())
        over_ulp += int((err > ulp).sum())
        worst = max(worst, float(np.max(err / np.maximum(ulp, 1e-45))))
    hd = {"clip_beta": [2, 1]}
    tau = SR.round_tau(hd, n2)
    print("T9: norms %s, tau %d, worst %.3f ULP, elements > 1 ULP: %d of %d"
          % ([int(np.sqrt(float(x))) for x in n2], tau, worst, over_ulp, parts[0].size))
    assert over_ulp <= 10
    assert all(x <= tau * tau for x in n2)                                   # no honest part clipped at beta = 2
