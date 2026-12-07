"""Known-answer vectors, negative controls and the spec-only reference for the shared round's INTEGER PATH
(neura_l1/shared_round_kat.json, neura_l1/shared_round_ref.py, neura_l1/shared_round_selftest.py;
spec docs/research/SHARED_ROUND_INTEGER_PATH_SPEC_2026-12-02.md). CPU only, no network, no model.

Every property test carries a positive control (the check can fire) and a reachability control (the honest input
passes): rules/20-judgment.md section 8."""
import ast
import copy
import hashlib
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
os.environ["NEURAHASH_SHARED_ROUND"] = "shadow"          # the production module refuses to run with the flag off
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE):
    if p not in sys.path:
        sys.path.insert(0, p)

from neura_l1 import shared_round as SR  # noqa: E402
from neura_l1 import shared_round_ref as REF  # noqa: E402
from neura_l1 import shared_round_selftest as ST  # noqa: E402
import _shared_round_fixture as F  # noqa: E402

PY = sys.executable
KAT, KAT_SHA = ST.load_kat()
PROD, REFE = ST.ProdEngine(), ST.RefEngine()


def _env(**kw):
    e = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="4", PYTHONIOENCODING="utf-8")
    e.update(kw)
    return e


# ------------------------------------------------------------------------------------------------ the frozen file
def test_vector_file_is_the_pinned_one_and_covers_every_section():
    assert KAT["format"] == ST.KAT_FORMAT and KAT_SHA == ST.KAT_SHA256_LF
    for sec in ST.SECTIONS:
        assert len(KAT[sec]) >= 8, sec
    assert REF.count_cases(KAT) == sum(len(KAT[s]) for s in ST.SECTIONS) == 132
    # branch coverage of the vectors themselves: both outcomes of the clip, error cases, exact + screen seats
    assert {c["clipped"] for c in KAT["clip_fixed"] if "error" not in c} == {True, False}
    assert any(c["expect"]["clipped"] for c in KAT["close"]) and any(not c["expect"]["clipped"] for c in KAT["close"])
    roles = {r for c in KAT["assign_roles"] if "expect" in c for r, _ in c["expect"].values()}
    assert roles == set(SR.ROLES)
    for sec in ("to_fixed", "norm2", "clip_fixed", "aggregate_tree", "apply", "assign_roles"):
        assert any("error" in c for c in KAT[sec]), sec


@pytest.mark.skipif(not os.path.isfile(os.path.join(ROOT, "tools", "gen_shared_round_kat.py")),
                    reason="PUBLIC 3.10.0: the KAT generator is not shipped; the frozen vectors are still checked "
                    "against both engines below and by the start-up self-test")
def test_vector_file_regenerates_byte_identically_from_the_current_code():
    r = subprocess.run([PY, os.path.join(ROOT, "tools", "gen_shared_round_kat.py"), "--check"], capture_output=True,
                       encoding="utf-8", errors="replace", env=_env(), cwd=ROOT, timeout=120)
    assert r.returncode == 0 and "KAT_REGEN IDENTICAL" in r.stdout, r.stdout + r.stderr
    r = subprocess.run([PY, os.path.join(ROOT, "tools", "gen_shared_round_kat.py")], capture_output=True,
                       encoding="utf-8", errors="replace", env=_env(), cwd=ROOT, timeout=120)
    assert r.returncode == 2 and "refusing to overwrite" in r.stdout           # frozen: no silent rewrite


# ------------------------------------------------------------------------------------------------ both engines
@pytest.mark.parametrize("eng", [PROD, REFE], ids=["prod", "ref"])
def test_engine_reproduces_every_vector(eng):
    ok, n, fails = ST.check_vectors(KAT, eng)
    assert fails == [] and ok == n == 132


def test_reference_own_runner_agrees():
    assert REF.run_vectors(KAT) == []


def test_reference_is_standard_library_only_and_independent_of_the_production_module():
    path = os.path.join(ROOT, "neura_l1", "shared_round_ref.py")
    with open(path, "r", encoding="ascii") as f:               # ASCII only, or this raises
        src = f.read()
    mods = set()
    for node in ast.walk(ast.parse(src)):
        if isinstance(node, ast.Import):
            mods |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom):
            assert node.level == 0, "relative import"
            mods.add((node.module or "").split(".")[0])
    assert mods <= {"hashlib", "json", "math", "os", "struct", "sys", "fractions"}, mods
    for word in ("numpy", "torch", "shared_round import", "pool_allreduce"):
        assert word not in src, word
    # it runs with the package NOT importable (isolated interpreter, another cwd) and with the flag off
    env = {k: v for k, v in _env().items() if k != "NEURAHASH_SHARED_ROUND"}
    r = subprocess.run([PY, "-I", path], capture_output=True, encoding="utf-8", errors="replace", env=env,
                       cwd=os.path.dirname(ROOT), timeout=120)
    assert r.returncode == 0 and "REF_VECTORS reproduced=132/132 failures=0" in r.stdout, r.stdout + r.stderr


# ------------------------------------------------------------------------------------------------ negative controls
def test_every_negative_control_is_detected():
    rows = ST.negative_controls(KAT, [PROD, REFE])
    assert len(rows) == 29
    missed = [(nm, det) for nm, d, det in rows if not d]
    assert missed == []


WRONG_ENGINE_FAILS = {"half-up-ties": 6, "no-element-clamp": 5, "sqrt-rounded-down": 9, "floor-not-trunc": 22,
                      "upper-median": 13, "clip-bypassed": 10}             # vectors (of 132) each wrong engine fails


@pytest.mark.parametrize("name,cls", ST.WRONG_ENGINES, ids=[n for n, _ in ST.WRONG_ENGINES])
def test_wrong_engine_fails_the_vectors(name, cls):
    eng = ST.RefEngine(cls())
    ok, n, fails = ST.check_vectors(KAT, eng)
    assert fails and ok < n
    assert len(fails) == WRONG_ENGINE_FAILS[name]                              # measured 2026-12-02, deterministic
    assert ST.check_vectors(KAT, ST.RefEngine(REF.Rules()))[2] == []          # reachability: the right rules pass


@pytest.mark.parametrize("eng", [PROD, REFE], ids=["prod", "ref"])
def test_one_unit_input_change_is_detected(eng):
    # fixed point: one mantissa bit of one bf16 element
    c = next(x for x in KAT["to_fixed"] if x["id"] == "tf-rand-typical")
    leaf = copy.deepcopy(c["leaf"])
    leaf["lora_A"]["data"][0] ^= 1
    assert not ST._leaf_eq(eng.to_fixed(leaf, 40, 3), c["expect"])
    assert ST._leaf_eq(eng.to_fixed(c["leaf"], 40, 3), c["expect"])
    # norm: one unit of one element
    c = next(x for x in KAT["norm2"] if x["id"] == "n2-rand-2^36")
    fx = copy.deepcopy(c["fx"])
    fx["a"]["data"][3] += 1
    assert str(eng.norm2(fx)) != c["expect"] and str(eng.norm2(c["fx"])) == c["expect"]
    # tau: the lower median moved by one square
    assert eng.round_tau(["100", "400", "900"], [2, 1]) == 40 and eng.round_tau(["100", "441", "900"], [2, 1]) == 42
    # clip: tau one unit lower changes the clipped leaf
    c = next(x for x in KAT["clip_fixed"] if x["id"] == "cl-rand-3")
    out, was = eng.clip_fixed(c["fx"], int(c["tau"]) - (1 << 20))
    assert was and not ST._leaf_eq(out, c["expect"])
    # theta: one bit of one parameter moves the next root
    c = KAT["close"][0]
    th = copy.deepcopy(c["theta"])
    th["lora_A"]["data"][0] ^= 1
    got = eng.close(c["leaves"], th, c["scale_exp"], c["elem_clip_exp"], c["clip_beta"], c["fanin"], c["outer_lr"])
    assert got["theta_next_root"] != c["expect"]["theta_next_root"] and got["aggregate_sha"] == c["expect"]["aggregate_sha"]


@pytest.mark.parametrize("eng", [PROD, REFE], ids=["prod", "ref"])
def test_changed_role_seed_changes_roles_and_same_seed_does_not(eng):
    changed = same = 0
    for c in KAT["assign_roles"]:
        if "error" in c or len(c["miners"]) < 10:
            continue
        assert eng.assign_roles(c["beacon"], c["header"], list(reversed(c["miners"]))) == c["expect"]
        same += 1
        for field, val in (("beacon", ST._rehash(c["beacon"])), ("r", c["header"]["r"] + 1),
                           ("campaign", c["header"]["campaign"] + "-x")):
            hd = dict(c["header"], **{field: val})
            changed += eng.assign_roles(hd["beacon"], hd, c["miners"]) != c["expect"]
    assert same == 24 and changed == 3 * same


def test_clip_bypass_is_detected_in_the_production_path():
    byp = ST.ProdEngine(bypass_clip=True)
    n_clip = 0
    for c in KAT["close"]:
        got = byp.close(c["leaves"], c["theta"], c["scale_exp"], c["elem_clip_exp"], c["clip_beta"], c["fanin"],
                        c["outer_lr"])
        tau = int(c["expect"]["tau"])
        if c["expect"]["clipped"]:
            n_clip += 1
            assert got["aggregate_sha"] != c["expect"]["aggregate_sha"]         # the root gives the bypass away
            assert max(got["clipped_norm2"].values()) > tau * tau               # and a leaf norm is over tau
        else:
            assert got["aggregate_sha"] == c["expect"]["aggregate_sha"]         # nothing to clip: same root
        honest = PROD.close(c["leaves"], c["theta"], c["scale_exp"], c["elem_clip_exp"], c["clip_beta"], c["fanin"],
                            c["outer_lr"])
        assert max(honest["clipped_norm2"].values()) <= tau * tau               # reachability: the real path obeys tau
    assert n_clip == 10


# ------------------------------------------------------------------------------------------------ order independence
def test_aggregation_and_close_do_not_depend_on_contributor_order():
    runs, fails = ST.order_independence(KAT, [PROD, REFE])
    assert fails == [] and runs == 968          # 968 permuted runs over both engines, 0 changed a root or tau


def test_aggregate_root_is_order_and_fanin_independent_on_fresh_leaves():
    """A permutation property test on leaves that are NOT in the vector file: every order and fan-in of 6 leaves at
    the element bound gives the same integer root in both engines; a changed leaf gives another root."""
    rng = np.random.default_rng(20261202)
    lim = 1 << 37
    leaves = [{"a": ST._T([3, 2], rng.integers(-lim, lim + 1, 6).tolist()), "b": ST._T([4], rng.integers(-lim, lim + 1, 4).tolist())}
              for _ in range(6)]
    want = PROD.aggregate_tree(leaves, 2)
    assert REFE.aggregate_tree(leaves, 2)["root_sha"] == want["root_sha"]
    assert want["root_sum"]["a"]["data"] == [sum(x["a"]["data"][i] for x in leaves) for i in range(6)]
    seen = 0
    for j in range(60):
        p = rng.permutation(6).tolist()
        for fanin in (2, 3, 4, 32):
            for eng in (PROD, REFE):
                t = eng.aggregate_tree([leaves[i] for i in p], fanin)
                assert t["root_sha"] == want["root_sha"] and t["count"] == 6
                seen += 1
    assert seen == 480
    other = copy.deepcopy(leaves)
    other[3]["b"]["data"][0] += 1                                               # positive control
    assert PROD.aggregate_tree(other, 2)["root_sha"] != want["root_sha"]
    assert REFE.aggregate_tree(other, 2)["root_sha"] != want["root_sha"]


# ------------------------------------------------------------------------------------------------ differential
def test_production_and_reference_agree_on_fresh_inputs():
    n, fails, n_clip, n_over = ST.differential(PROD, REFE, n_cases=150, seed="pytest-diff")
    assert n == 150 and fails == []             # 150 fresh closes, 0 differences between the two implementations
    assert n_clip == 321            # the clip branch really ran: 321 clipped leaves
    assert n_over == 0              # none of the 321 had an exact norm above tau (the exact claim is unproven: spec 11.1)


def test_reference_agrees_with_a_real_close_body_of_the_round_fixture():
    """The vectors compose the integer path by hand. Here the SAME path is taken from a real close of the protocol
    fixture (commits, reveals, receipts, replica checks), honest and with a 1000x leaf that must be clipped, and the
    spec-only reference must reproduce tau, the clipped seats, the aggregate root and the next model root."""
    rnd = F.build_round(k=8, n_miners=16, n_agg=0)
    hd = rnd["header"]
    st, honest = F.close(rnd, now=200)
    assert st == "commit" and honest["clipped"] == []
    m, d, c, rv, salt, _, start = rnd["by_role"]["contributor"][5][0]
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
    st, bad = F.close(rnd, commits=commits, reveals=reveals, leaves=lv,
                      receipts=F.record(rnd, commits=commits, reveals=reveals), now=200)
    assert st == "commit" and bad["clipped"] == [5]

    def js16(leaf):
        return {k: ST._T(np.asarray(v).shape, np.asarray(v, np.uint16).ravel().tolist()) for k, v in leaf.items()}

    theta = {k: ST._T(np.asarray(v).shape, np.ascontiguousarray(np.asarray(v, np.float32)).view(np.uint32).ravel().tolist())
             for k, v in rnd["theta"].items()}
    for body, leaves in ((honest, rnd["leaves"]), (bad, lv)):
        by_seat = {e["seat"]: js16(leaves[e["leaf_sha"]]) for e in body["included"]}
        got = REF.close_integer_path(by_seat, theta, scale_exp=hd["scale_exp"], elem_clip_exp=hd["elem_clip_exp"],
                                     clip_beta=tuple(hd["clip_beta"]), fanin=hd["fanin"], outer_lr=tuple(hd["outer_lr"]))
        assert str(got["tau"]) == body["tau"] and got["clipped"] == body["clipped"] and got["count"] == body["count"]
        assert got["aggregate_sha"] == body["aggregate_sha"]
        assert got["theta_next_root"] == body["theta_next_root"]
    assert honest["aggregate_sha"] != bad["aggregate_sha"]                      # the two closes really differ


# ------------------------------------------------------------------------------------------------ the bound's lemmas
def test_lower_median_rule_at_small_k_matches_the_security_page():
    """Security page section 4: with n included seats, k of them hostile. The lower median is an honest-bounded norm
    iff k <= (n - 1) // 2 from below and k <= n // 2 from above. Checked exhaustively for n <= 8 on both engines."""
    honest = [10 ** 12 + 7 * i for i in range(8)]
    for eng in (PROD, REFE):
        for n in range(1, 9):
            for k in range(0, n + 1):
                h = honest[: n - k]
                lo = eng.round_tau([str(x) for x in h + [0] * k], [1, 1]) ** 2          # hostile seats commit tiny norms
                hi = eng.round_tau([str(x) for x in h + [10 ** 30] * k], [1, 1]) ** 2   # hostile seats commit huge norms
                if not h:
                    continue
                floor_ok = lo >= (int(min(h) ** 0.5) - 1) ** 2
                cap_ok = hi <= max(h)
                assert floor_ok == (k <= (n - 1) // 2), (n, k)      # deflating tau needs k >= ceil(n / 2)
                assert cap_ok == (k <= n // 2), (n, k)              # inflating tau needs k >= floor(n / 2) + 1


def test_clip_bound_lemma_on_the_vectors_and_fresh_leaves():
    """Lemma 2: ||clip(x, tau)||^2 <= tau^2 (1 + 2^-50) and |x'_j| <= |x_j|. On every vector and 300 fresh leaves the
    stronger exact claim ||x'|| <= tau also held (0 counter-examples; it is unproven for tau >= 2^25)."""
    st = ST._Stream("pytest-clip-lemma")                      # sha256 counters: the same cases on every machine
    cases = [(c["fx"], int(c["tau"])) for c in KAT["clip_fixed"] if "error" not in c]
    for _ in range(300):
        mag = 1 << (8 + st.below(30))
        fx = {"w": ST._T([24], [st.below(2 * mag + 1) - mag for _ in range(24)])}
        cases.append((fx, math.isqrt(PROD.norm2(fx)) * st.below(1201) // 1000))
    n_clipped = n_big = 0
    for fx, tau in cases:
        out, was = PROD.clip_fixed(fx, tau)
        out2, was2 = REFE.clip_fixed(fx, tau)
        assert ST._leaf_eq(out, out2) and was == was2
        n2 = PROD.norm2(out)
        assert n2 * (1 << 50) <= tau * tau * ((1 << 50) + 1)
        assert n2 <= tau * tau or not was
        for k in fx:
            assert all(abs(a) <= abs(b) and (a == 0 or (a > 0) == (b > 0)) for a, b in zip(out[k]["data"], fx[k]["data"]))
        n_clipped += was
        n_big += was and tau >= (1 << 25)
    # 320 leaves, 261 clipped, 118 of those with tau >= 2^25 (where the exact claim is unproven): 0 above tau
    assert (len(cases), n_clipped, n_big) == (320, 261, 118)


# ------------------------------------------------------------------------------------------------ the entry point
def test_selftest_prints_go_with_the_flag_off_and_restores_it():
    env = {k: v for k, v in _env().items() if k != "NEURAHASH_SHARED_ROUND"}    # default OFF, like a public miner
    r = subprocess.run([PY, "-m", "neura_l1.shared_round_selftest"], capture_output=True, encoding="utf-8",
                       errors="replace", env=env, cwd=ROOT, timeout=120)
    last = r.stdout.strip().splitlines()[-1]
    assert r.returncode == 0 and last.startswith(ST.SENTINEL_GO + " prod=132/132 ref=132/132 negative_controls=29/29"), \
        r.stdout + r.stderr
    old = os.environ.pop("NEURAHASH_SHARED_ROUND")
    try:
        ok, rep = ST.run_selftest()
        assert ok and rep["failures"] == [] and "NEURAHASH_SHARED_ROUND" not in os.environ   # flag restored to unset
        with pytest.raises(SR.SharedRoundOff):
            SR.to_fixed({"w": np.zeros(2, np.uint16)})                                       # still default off
    finally:
        os.environ["NEURAHASH_SHARED_ROUND"] = old


def test_selftest_says_no_go_on_a_changed_vector_file(tmp_path):
    bad = copy.deepcopy(KAT)
    bad["round_tau"][1]["expect"] = str(int(bad["round_tau"][1]["expect"]) + 1)     # one unit
    p = tmp_path / "kat.json"
    p.write_text(json.dumps(bad, sort_keys=True, separators=(",", ":")) + "\n", encoding="ascii")
    ok, rep = ST.run_selftest(kat_path=str(p))
    line = ST.format_line(ok, rep)
    assert not ok and line.startswith(ST.SENTINEL_NOGO) and ST.SENTINEL_GO not in line
    assert any("pinned" in f for f in rep["failures"])                # the pin sees the file changed
    assert any("round_tau/rt-one" in f for f in rep["failures"])      # and both engines refuse the wrong answer
    ok, rep = ST.run_selftest(kat_path=str(tmp_path / "missing.json"))
    assert not ok and ST.format_line(ok, rep).startswith(ST.SENTINEL_NOGO)         # a crash is a NO-GO, not a pass
    assert hashlib.sha256(open(ST.KAT_PATH, "rb").read().replace(b"\r\n", b"\n")).hexdigest() == ST.KAT_SHA256_LF


# ------------------------------------------------------------------------------------------------ the page's checker
@pytest.mark.skipif(not os.path.isfile(os.path.join(ROOT, "tools", "check_page_sources.py")),
                    reason="PUBLIC 3.10.0: the page-citation checker (private docs tooling) is not shipped")
def test_page_source_checker_can_fail_and_can_pass(tmp_path):
    """tools/check_page_sources.py backs the security page's citations: a line that carries the text passes, a line
    that does not is a MISS, and an empty list is never a pass."""
    tool = os.path.join(ROOT, "tools", "check_page_sources.py")
    good = "ok@@neura_l1/shared_round.py@@1502@@1502@@def round_tau("
    bad = "bad@@neura_l1/shared_round.py@@1502@@1502@@def clip_fixed("
    gone = "gone@@neura_l1/no_such_file.py@@1@@1@@x"
    for name, lines, rc, last in (("good", [good], 0, "PAGE_SOURCES checks=1 miss=0"),
                                  ("mixed", ["# comment", good, bad, gone], 1, "PAGE_SOURCES checks=3 miss=2"),
                                  ("empty", ["# nothing"], 1, "PAGE_SOURCES checks=0 miss=0")):
        p = tmp_path / (name + ".txt")
        p.write_text("\n".join(lines) + "\n", encoding="utf-8")
        r = subprocess.run([PY, tool, str(p)], capture_output=True, encoding="utf-8", errors="replace", env=_env(),
                           cwd=ROOT, timeout=60)
        assert r.returncode == rc and r.stdout.strip().splitlines()[-1] == last, r.stdout + r.stderr
