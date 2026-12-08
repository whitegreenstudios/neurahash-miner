"""3.11.0: the runner's tokens-per-pass cap (--max-tokens-per-pass) and the public recipe micro_batch 18 / cap 1620.

CPU only. The REAL runner (glm-node/lib/runner/glm47_h1x_chain.py) is imported here the way tests/test_sr_seat.py
does (no CUDA call happens at import); its split rule, its None path, its argument parser and its step-0 peer check
are driven directly. The GPU measurements behind the recipe (RTX 4060 + RTX 5090, 2026-12-08) are in the 3.11.0
release notes, not done by this suite.

The rule: with a cap N, a step whose normal grouping (consecutive chunks of micro_batch) has a chunk with
rows x longest-row > N is split into the FEWEST equal-size consecutive groups (the largest divisor g of the step's row
count, g < micro_batch, with every chunk's g x longest-row <= N; floor g = 1). None = exactly the pre-3.11 runner."""
import inspect
import json
import os
import random
import sys

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tools"), os.path.join(ROOT, "tests")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("NEURAHASH_SHARED_ROUND", "shadow")

import sr_seat as S  # noqa: E402
from shared_round_shadow import start_bundle as SB  # noqa: E402
import _shared_round_fixture as F  # noqa: E402

CAP = 1620
PAD = 0


@pytest.fixture(scope="module")
def R():
    """The real runner module; sys.path / sys.modules are restored afterwards (the runner adds glm-node dirs)."""
    import importlib.util
    path0, mods0 = list(sys.path), set(sys.modules)
    spec = importlib.util.spec_from_file_location("mtpp_runner_under_test", S.DEFAULT_RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    sys.path[:] = path0
    for k in set(sys.modules) - mods0:
        del sys.modules[k]


def _pairs(lengths, seed=0):
    """Tokenised rows (ids, labels) with the given lengths; token ids from `seed` (labels: -100 prompt, then ids)."""
    rnd = random.Random(seed)
    out = []
    for n in lengths:
        ids = [rnd.randrange(1, 50000) for _ in range(int(n))]
        lab = [-100] * (int(n) // 2) + ids[int(n) // 2:]
        out.append((ids, lab))
    return out


def _cat(groups):
    """Every real (unpadded) row of the groups, in order, as tuples of ids -- to check order and coverage."""
    rows = []
    for g in groups:
        for r in g["ids"].tolist():
            rows.append(r)
    return rows


# ------------------------------------------------------------------------------------------------ the split rule
def test_cap_none_is_the_old_runner_exactly(R):
    rnd = random.Random(7)
    for trial in range(20):
        lens = [rnd.randrange(20, 400) for _ in range(18)]
        pairs = _pairs(lens, seed=trial)
        assert R.pass_size_for_cap(pairs, 18, None) == 18
        assert R.pass_size_for_cap(pairs, 2, None) == 2
        for mb in (2, 18):
            old = R.make_groups(pairs, mb, PAD)
            new = R.make_groups_capped(pairs, mb, PAD, None)
            assert len(old) == len(new)
            for a, b in zip(old, new):
                assert a.keys() == b.keys()
                assert all(bool((a[k] == b[k]).all()) and a[k].shape == b[k].shape for k in a)


def test_18_rows_with_a_144_token_row_split_into_2x9(R):
    lens = [60] * 17 + [144]                       # 18 x 144 = 2592 > 1620; 9 x 144 = 1296 <= 1620
    pairs = _pairs(lens)
    assert R.pass_size_for_cap(pairs, 18, CAP) == 9
    sizes, padded = R.pass_plan(pairs, 9)
    assert sizes == [9, 9] and padded == [9 * 60, 9 * 144]
    groups = R.make_groups_capped(pairs, 18, PAD, CAP)
    assert [g["ids"].shape[0] for g in groups] == [9, 9]
    assert all(g["ids"].shape[0] * g["ids"].shape[1] <= CAP for g in groups)
    # order and coverage: the split keeps every row, in the existing order (padding stripped by length)
    flat = [r[:n] for r, n in zip(_cat(groups), lens)]
    assert flat == [ids for ids, _lab in pairs]


def test_no_split_at_exactly_1620_and_a_split_one_token_over(R):
    at = _pairs([90] * 18)                          # 18 x 90 = 1620 = the cap: one pass
    assert R.pass_size_for_cap(at, 18, CAP) == 18
    assert R.pass_plan(at, 18) == ([18], [1620])
    over = _pairs([90] * 17 + [91])                 # positive control: one token more must split
    assert R.pass_size_for_cap(over, 18, CAP) == 9


def test_fewest_equal_groups_and_the_floor(R):
    assert R.pass_size_for_cap(_pairs([200] * 18), 18, CAP) == 6     # 9 x 200 = 1800 > cap; 6 x 200 = 1200
    assert R.pass_size_for_cap(_pairs([2000] * 18), 18, CAP) == 1    # even one row is over: the floor is 1
    assert R.pass_size_for_cap(_pairs([300] * 18), 18, CAP) == 3     # 6 x 300 = 1800 > cap; 3 x 300 = 900
    # only the chunk holding the long row matters, but the group size is ONE value for the whole step
    mixed = _pairs([200] + [10] * 17)
    assert R.pass_size_for_cap(mixed, 18, CAP) == 6
    assert R.pass_plan(mixed, 6)[0] == [6, 6, 6]
    # a group size is always a divisor of the step's rows (equal groups): 18 has no divisor 7 or 8
    for T in range(1, 2100, 37):
        g = R.pass_size_for_cap(_pairs([T] * 18), 18, CAP)
        assert 18 % g == 0 and (g == 1 or g * T <= CAP)
        assert g == 18 or g == 1 or (18 // g > 1 and all(not (18 % h == 0 and h * T <= CAP) for h in range(g + 1, 18)))


def test_the_split_depends_only_on_token_lengths_and_is_deterministic(R):
    rnd = random.Random(11)
    for trial in range(30):
        lens = [rnd.randrange(10, 260) for _ in range(18)]
        a, b = _pairs(lens, seed=trial), _pairs(lens, seed=1000 + trial)     # same lengths, different tokens
        assert [x for x, _ in a] != [x for x, _ in b]
        ga = R.pass_size_for_cap(a, 18, CAP)
        assert ga == R.pass_size_for_cap(b, 18, CAP) == R.pass_size_for_cap(a, 18, CAP)
        assert R.pass_plan(a, ga) == R.pass_plan(b, ga)
    # the rule reads nothing from the GPU: no torch.cuda in the three functions
    for fn in (R.pass_size_for_cap, R.pass_plan, R.make_groups_capped):
        assert "cuda" not in inspect.getsource(fn)


def test_the_pass_plan_log_line(R):
    logs = []
    R.make_groups_capped(_pairs([60] * 17 + [144]), 18, PAD, CAP, log=logs.append, step=143)
    R.make_groups_capped(_pairs([90] * 18), 18, PAD, CAP, log=logs.append, step=9)
    R.make_groups_capped(_pairs([90] * 18), 18, PAD, None, log=logs.append, step=10)   # None: no line at all
    assert logs == [
        "PASS PLAN step 143: passes 2 | group sizes [9, 9] | padded tokens per pass [540, 1296] | cap 1620 | SPLIT "
        "(micro-batch 18 -> 9)",
        "PASS PLAN step 9: passes 1 | group sizes [18] | padded tokens per pass [1620] | cap 1620"]


# ------------------------------------------------------------------------------------------------ the runner
def test_the_runner_parser_takes_the_flag_and_defaults_to_none(R):
    ap = R.build_parser()
    assert ap.parse_args([]).max_tokens_per_pass is None
    assert ap.parse_args(["--max-tokens-per-pass", "1620"]).max_tokens_per_pass == 1620
    # every training path goes through the capped grouping (no bare make_groups left at a call site)
    src = inspect.getsource(R)
    assert src.count("make_groups_capped(") == 4                  # the definition + _train, _train_repl, _train_diloco
    for fn in (R._train, R._train_repl, R._train_diloco):
        s = inspect.getsource(fn)
        assert "make_groups_capped(" in s and "make_groups(" not in s.replace("make_groups_capped(", "")
    assert 'init_meta["max_tokens_per_pass"] = int(a.max_tokens_per_pass)' in inspect.getsource(R._train)


class _Plan:
    node, peer, n_nodes = "B", "A", 2


class _Args:
    peer_timeout_s, poll_s, g3_max_misses = 1.0, 0.01, 3


class _Anchor:
    def __init__(self):
        self.puts = []

    def put(self, data, name):
        self.puts.append(name)


class _Reached(Exception):
    pass


def _step0(R, monkeypatch, mine, peers):
    monkeypatch.setattr(R, "wait_names", lambda anchor, names, *a, **k: (names[0], "sha-of-" + names[0]))
    monkeypatch.setattr(R, "fetch_verified", lambda *a, **k: json.dumps(peers).encode("utf-8"))

    def reached(*_a, **_k):                         # the first call AFTER the init_meta comparison (node B)
        raise _Reached()
    monkeypatch.setattr(R, "init_cache_dir", reached)
    R.step0_exchange(_Anchor(), "ns", _Plan(), {}, mine, "sha", _Args(), lambda *_: None, None)


def test_two_peers_with_different_caps_refuse_at_step_0(R, monkeypatch):
    base = {"run": "r", "ns": "ns", "micro_batch": 18, "corpus_sha": "c"}
    capped = dict(base, max_tokens_per_pass=1620)
    # positive control: equal metas pass the comparison (reach the init download)
    with pytest.raises(_Reached):
        _step0(R, monkeypatch, dict(capped, node="B"), dict(capped, node="A"))
    with pytest.raises(_Reached):
        _step0(R, monkeypatch, dict(base, node="B"), dict(base, node="A"))      # both uncapped: unchanged
    # a different cap, and a cap on one side only, are a step-0 VOID
    for mine, peer in ((dict(capped), dict(base, max_tokens_per_pass=1296)), (dict(capped), dict(base)),
                       (dict(base), dict(capped))):
        with pytest.raises(R.Void) as e:
            _step0(R, monkeypatch, dict(mine, node="B"), dict(peer, node="A"))
        assert "max_tokens_per_pass" in str(e.value)
        assert not isinstance(e.value, _Reached)


# ------------------------------------------------------------------------------------------------ the recipe
OLD_RECIPE = dict(SB.E0_RECIPE, base_corpus=S.PUBLIC_CORPUS["name"], base_corpus_sha=S.PUBLIC_CORPUS["sha256"])


def test_the_public_recipe_is_micro_batch_18_cap_1620():
    assert S.PUBLIC_RECIPE["micro_batch"] == 18 and S.PUBLIC_RECIPE["max_tokens_per_pass"] == 1620
    assert S.PUBLIC_RECIPE["rows_per_step"] == 18 and S.PUBLIC_RECIPE["vram_cap_gb"] == 6.5   # 8 GB cap unchanged
    SB.check_recipe(S.PUBLIC_RECIPE)
    assert SB.max_tokens_per_pass_of(S.PUBLIC_RECIPE) == 1620
    assert SB.E0_RECIPE["micro_batch"] == 2 and "max_tokens_per_pass" not in SB.E0_RECIPE      # the E0 record stays


def test_an_older_campaigns_recipe_keeps_its_behaviour():
    """A 3.10.x campaign's recipe (micro_batch 2, no cap key) is still valid and means: no cap, micro_batch 2."""
    assert "max_tokens_per_pass" not in OLD_RECIPE and OLD_RECIPE["micro_batch"] == 2
    SB.check_recipe(OLD_RECIPE)
    assert SB.max_tokens_per_pass_of(OLD_RECIPE) is None


def test_the_recipe_check_refuses_bad_caps_and_unknown_keys():
    for bad in (0, -1, True, "1620", 1620.0, None):
        with pytest.raises(ValueError, match="max_tokens_per_pass"):
            SB.check_recipe(dict(S.PUBLIC_RECIPE, max_tokens_per_pass=bad))
    for bad in (0, True, "18"):
        with pytest.raises(ValueError, match="micro_batch"):
            SB.check_recipe(dict(S.PUBLIC_RECIPE, micro_batch=bad))
    with pytest.raises(ValueError, match="extra"):
        SB.check_recipe(dict(S.PUBLIC_RECIPE, max_tokens_per_passs=1620))
    missing = dict(S.PUBLIC_RECIPE)
    del missing["micro_batch"]
    with pytest.raises(ValueError, match="missing"):
        SB.check_recipe(missing)
    SB.check_recipe(dict(S.PUBLIC_RECIPE, max_tokens_per_pass=1296))        # positive control: another valid cap


class _B:
    def __init__(self, recipe):
        self.manifest = {"recipe": recipe, "t": 0, "h_steps": 2, "r": 1, "seat": 1, "role": "contributor",
                         "miner": "0x" + "a" * 40}


def _argv(recipe):
    cfg = dict(S.seat_config({}), config_dir="C", pack_dir="P")
    return S.runner_argv(cfg, _B(recipe), data="d", data_sha="s", n_rows=10, out_dir="o")


def test_runner_argv_carries_the_campaigns_cap_and_old_campaigns_have_none(R):
    new, old = _argv(dict(S.PUBLIC_RECIPE)), _argv(dict(OLD_RECIPE))
    assert new[new.index("--max-tokens-per-pass") + 1] == "1620" and new[new.index("--micro-batch") + 1] == "18"
    assert "--max-tokens-per-pass" not in old and old[old.index("--micro-batch") + 1] == "2"
    # every other flag is the same; the real runner parses both
    strip = lambda a: [x for i, x in enumerate(a) if x != "--max-tokens-per-pass"
                       and a[i - 1] not in ("--max-tokens-per-pass", "--micro-batch")]
    assert strip(new) == strip(old)
    pn, po = R.build_parser().parse_args(new), R.build_parser().parse_args(old)
    assert (pn.micro_batch, pn.max_tokens_per_pass) == (18, 1620)
    assert (po.micro_batch, po.max_tokens_per_pass) == (2, None)
    # the cap comes from the campaign's recipe, not from this PC: a residency override leaves it alone
    over = S.runner_argv(dict(S.seat_config({}), config_dir="C", pack_dir="P"), _B(dict(S.PUBLIC_RECIPE)), data="d",
                         data_sha="s", n_rows=10, out_dir="o", pin_layers=10, vram_cap_gb=18.0)
    assert over[over.index("--max-tokens-per-pass") + 1] == "1620"


def test_a_bundle_pins_the_campaigns_recipe_both_old_and_new(tmp_path):
    theta = {"p0000": np.zeros((4, 8), np.float32), "p0001": np.zeros((4,), np.float32)}
    from neura_l1 import shared_round as SR
    spec = SR.param_spec_of(theta)
    fp = F.fingerprint("RTX 4060")
    for name, rc in (("new", dict(S.PUBLIC_RECIPE)), ("old", dict(OLD_RECIPE))):
        b = SB.make_bundle(r=1, seat=0, role="contributor", miner="0x" + "cd" * 20, holder="0x" + "cd" * 20,
                           theta=theta, state=SR.fresh_state(spec), rows=list(range(3, 3 + 2 * rc["rows_per_step"])),
                           h_steps=2, rows_per_step=rc["rows_per_step"], recipe=rc, det_fingerprint=fp)
        d = str(tmp_path / name)
        bid = SB.write_bundle(d, b)
        got = SB.read_bundle(d, expect_id=bid)
        assert got.manifest["recipe"] == rc
        assert SB.max_tokens_per_pass_of(got.manifest["recipe"]) == (1620 if name == "new" else None)
    # the cap is part of the bundle's identity: changing it changes the bundle id
    b1 = SB.make_bundle(r=1, seat=0, role="contributor", miner="0x" + "cd" * 20, holder="0x" + "cd" * 20, theta=theta,
                        state=SR.fresh_state(spec), rows=list(range(3, 39)), h_steps=2, rows_per_step=18,
                        recipe=dict(S.PUBLIC_RECIPE), det_fingerprint=fp)
    b2 = SB.make_bundle(r=1, seat=0, role="contributor", miner="0x" + "cd" * 20, holder="0x" + "cd" * 20, theta=theta,
                        state=SR.fresh_state(spec), rows=list(range(3, 39)), h_steps=2, rows_per_step=18,
                        recipe=dict(S.PUBLIC_RECIPE, max_tokens_per_pass=1296), det_fingerprint=fp)
    assert b1.bundle_id != b2.bundle_id


def test_residency_base_peak_follows_the_recipes_micro_batch():
    # measured 2026-12-08: mb18 / cap 1620 base ~6.36 GiB reserved; 5090 pin 10 at cap 18 = 17.61 GiB
    assert S.seat_base_peak_gib(S.PUBLIC_RECIPE) == 6.4 and S.seat_base_peak_gib(OLD_RECIPE) == 6.0
    five = S.seat_config({"NEURAHASH_SEAT_PIN_LAYERS": "10", "NEURAHASH_SEAT_VRAM_CAP_GB": "18"})
    assert S.residency(five, dict(S.PUBLIC_RECIPE), 31.84)["why"] is None       # the 3.10.2 5090 class still fits
    tight = S.seat_config({"NEURAHASH_SEAT_PIN_LAYERS": "10", "NEURAHASH_SEAT_VRAM_CAP_GB": "17.4"})
    assert "17.65" in S.residency(tight, dict(S.PUBLIC_RECIPE), 31.84)["why"]    # under the measured 17.61 peak
    assert S.residency(tight, dict(OLD_RECIPE), 31.84)["why"] is None             # an old mb2 campaign: unchanged
    small = S.residency(S.seat_config({}), dict(S.PUBLIC_RECIPE), 7.996)          # the 8 GB class: recipe cap 6.5
    assert (small["pin_layers"], small["vram_cap_gb"], small["override"], small["why"]) == (0, 6.5, False, None)
