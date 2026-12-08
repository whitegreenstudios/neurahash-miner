"""3.11.1 (owner 2026-12-08): option-2 read-ahead in glm-node/tools/glm_arc_eval.py.

With NEURAHASH_ST_PREFETCH=1 the expert streamer's read-ahead keeps up to TWO predicted layers in flight (one worker
thread, in order) and, at a sweep turnaround, serves the consumer's own buffer again instead of re-reading the same
file. Scheduling only: the delivered bytes are the file's bytes. NEURAHASH_ST_RA2=0 (or any value other than unset /
"1") restores the 3.11.0 read-ahead (`_SlabReadAhead` + `_read_ra`) unchanged.

CPU only: tiny mock packs (bf16 safetensors) and the REAL ExpertStreamer / read-ahead classes on device "cpu"; no CUDA
call is made. The 22 checks of the private repo's T0 test (STREAMING_OPT2_2026-12-08) are kept one-to-one, including
the negative control (a corrupted kept buffer must be caught by the bit check)."""
import importlib.util
import os
import random
import sys
import time

import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
nn = torch.nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GN = os.path.join(ROOT, "glm-node")
AE_PATH = os.path.join(GN, "tools", "glm_arc_eval.py")
LAYERS = list(range(1, 7))
STEPS = 3
ON = {"NEURAHASH_ST_PREFETCH": "1"}
OLD = {"NEURAHASH_ST_PREFETCH": "1", "NEURAHASH_ST_RA2": "0"}


@pytest.fixture(scope="module")
def env():
    """glm_arc_eval loaded from this tree, read counters wrapped around its module-level readers, mock packs."""
    saved_env = {k: v for k, v in os.environ.items() if k.startswith("NEURAHASH_ST_") or k == "NEURAHASH_SD_RAM_TIER"}
    for k in saved_env:
        os.environ.pop(k)
    path0, mods0 = list(sys.path), set(sys.modules)
    sys.path.insert(0, os.path.join(GN, "lib"))
    sys.path.insert(0, os.path.join(GN, "tools"))
    spec = importlib.util.spec_from_file_location("glm_arc_eval_opt2_under_test", AE_PATH)
    AE = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(AE)

    import tempfile
    tmp = tempfile.mkdtemp(prefix="opt2_packs_")
    g = torch.Generator().manual_seed(1)
    for L in LAYERS:
        safetensors_torch.save_file(
            {"gate_up": torch.randn(64, 96, 48, generator=g).to(torch.bfloat16),
             "down": torch.randn(64, 48, 40, generator=g).to(torch.bfloat16),
             "other": torch.randn(7, generator=g)},
            os.path.join(tmp, "layer_%d.safetensors" % L))

    cnt = {"sync": 0, "ra": 0}
    o_st, o_into = AE._st_read, AE._st_read_into

    def st_read(*a, **k):
        cnt["sync"] += 1
        return o_st(*a, **k)

    def st_into(*a, **k):
        cnt["ra"] += 1
        return o_into(*a, **k)

    AE._st_read, AE._st_read_into = st_read, st_into
    ns = type("NS", (), {})()
    ns.AE, ns.pack, ns.cnt, ns.o_st = AE, tmp, cnt, o_st
    try:
        yield ns
    finally:
        AE._st_read, AE._st_read_into = o_st, o_into
        for k in [k for k in os.environ if k.startswith("NEURAHASH_ST_")]:
            os.environ.pop(k)
        os.environ.update(saved_env)
        sys.path[:] = path0
        for k in set(sys.modules) - mods0:
            del sys.modules[k]
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)


class _Exp(nn.Module):
    def __init__(self):
        super().__init__()
        self.config = object()
        self.gate_up_proj = nn.Parameter(torch.zeros(1))
        self.down_proj = nn.Parameter(torch.zeros(1))


class _Mlp(nn.Module):
    def __init__(self):
        super().__init__()
        self.experts = _Exp()


class _Lay(nn.Module):
    def __init__(self):
        super().__init__()
        self.mlp = _Mlp()


class _Inner(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([_Lay() for _ in range(7)])


class _Model(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = _Inner()


def _streamer(E, envd):
    for k in ("NEURAHASH_ST_PREFETCH", "NEURAHASH_ST_RA2"):
        os.environ.pop(k, None)
    os.environ.update(envd)
    return E.AE.ExpertStreamer(_Model(), None, E.pack, [], "cpu", layers=LAYERS)


def _ref(E, L):
    s = E.o_st(E.AE._pack_path(E.pack, L), ("gate_up", "down"), "cpu")      # unwrapped: not counted
    return s["gate_up"], s["down"]


def _same(a, b):
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def _drive(E, s, seq, slow=0.0):
    bad = 0
    for L in seq:
        s.hold(L)
        gu, dn = s.cache[L]
        r = _ref(E, L)
        bad += int(not (_same(gu, r[0]) and _same(dn, r[1])))
        if slow:
            time.sleep(slow)
        s.release(L)
    return bad


def _sweeps(steps):
    seq = []
    for _ in range(steps):
        seq += LAYERS + LAYERS[::-1]
    return seq


# 1. the switch (5 checks): unset / "1" -> opt2; "0" / garbage -> the 3.11.0 read-ahead; prefetch off -> none
@pytest.mark.parametrize("envd,want", [
    (ON, ("_SlabReadAheadQ", "_read_ra2")),
    ({"NEURAHASH_ST_PREFETCH": "1", "NEURAHASH_ST_RA2": "1"}, ("_SlabReadAheadQ", "_read_ra2")),
    (OLD, ("_SlabReadAhead", "_read_ra")),
    ({"NEURAHASH_ST_PREFETCH": "1", "NEURAHASH_ST_RA2": "x"}, ("_SlabReadAhead", "_read_ra")),
    ({}, ("None", "_read")),
], ids=["default-on", "ra2=1", "ra2=0-old-path", "ra2=garbage-old-path", "prefetch-off"])
def test_switch_selects_read_path(env, envd, want):
    s = _streamer(env, envd)
    try:
        t = type(s._prefetch).__name__ if s._prefetch is not None else "None"
        rd = getattr(s._read, "__func__", s._read).__name__
        assert (t, rd) == want
    finally:
        s.close()


@pytest.fixture(scope="module")
def runs(env):
    """The same 3-step sweep sequence through the 3.11.0 read-ahead (RA2=0) and through opt2."""
    seq = _sweeps(STEPS)
    res = {}
    for tag, envd in (("old", OLD), ("opt2", ON)):
        s = _streamer(env, envd)
        try:
            env.cnt["sync"] = env.cnt["ra"] = 0
            bad = _drive(env, s, seq, slow=0.01)
            ra = s._prefetch
            res[tag] = {"bad": bad, "sync": env.cnt["sync"], "ra_reads": env.cnt["ra"], "hits": ra.hits,
                        "misses": ra.misses, "reused": getattr(ra, "reused", 0),
                        "max_ahead": getattr(ra, "max_ahead", 1), "bytes": s.bytes_streamed}
        finally:
            s.close()
    return res


# 2. bytes + read counts (7 checks)
@pytest.mark.parametrize("tag", ["old", "opt2"])
def test_every_delivered_tensor_bit_equal(runs, tag):
    assert runs[tag]["bad"] == 0, runs[tag]


def test_bytes_streamed_equal(runs):
    assert runs["old"]["bytes"] == runs["opt2"]["bytes"]


def test_opt2_reuses_turnaround_slab(runs):
    assert runs["opt2"]["reused"] == 2 * STEPS - 1, runs["opt2"]


def test_opt2_reads_files_fewer_times(runs):
    o, n = runs["old"], runs["opt2"]
    assert (o["sync"] + o["ra_reads"]) - (n["sync"] + n["ra_reads"]) >= 2 * STEPS - 1, (o, n)


def test_opt2_queues_two_reads_ahead(runs):
    assert runs["opt2"]["max_ahead"] == 2, runs["opt2"]


def test_opt2_misses_not_more_than_old(runs):
    assert runs["opt2"]["misses"] <= runs["old"]["misses"], runs


# 3. a slow consumer: the reader runs 2 ahead (2 checks)
def test_two_layers_read_ahead_while_consumer_busy(env):
    s = _streamer(env, ON)
    try:
        s.hold(1)
        s.release(1)                       # first read is sync (miss); plans 2, 3
        st = []
        deadline = time.time() + 5
        while time.time() < deadline:
            with s._prefetch._cv:
                st = [(j.L, j.state) for j in s._prefetch._q]
            if st and all(x[1] == "done" for x in st):
                break
            time.sleep(0.01)
        assert st == [(2, "done"), (3, "done")]
        assert len(s._prefetch._free) == 1 and len(s._prefetch._bufs) == 3
    finally:
        s.close()


# 4. negative control (2 checks): corrupt the KEPT buffer -> the bit check must see a mismatch on the repeat
def test_negative_control_corrupted_kept_buffer_is_detected(env):
    s = _streamer(env, ON)
    try:
        for L in LAYERS[:-1]:
            s.hold(L)
            s.release(L)
        s.hold(6)                          # turnaround layer: kept after give_back
        s.release(6)
        k = s._prefetch._kept
        assert k is not None and k.L == 6
        k.buf.t[k.layout[0][3]] ^= 0xFF    # flip one byte of the kept gate_up
        s.hold(6)
        gu, dn = s.cache[6]
        r = _ref(env, 6)
        assert not (_same(gu, r[0]) and _same(dn, r[1]))
        s.release(6)
    finally:
        s.close()


# 5. stale (2 checks): the turnaround file changes between keep and reuse -> refused, read again, right bytes
def test_stale_kept_slab_is_refused(env):
    s = _streamer(env, ON)
    p6 = env.AE._pack_path(env.pack, 6)
    st0 = os.stat(p6)
    try:
        for L in LAYERS:
            s.hold(L)
            s.release(L)
        os.utime(p6, ns=(st0.st_atime_ns, st0.st_mtime_ns + 10 ** 9))
        s.hold(6)
        gu, dn = s.cache[6]
        r = _ref(env, 6)
        assert s._prefetch.stale == 1 and s._prefetch.reused == 0
        assert _same(gu, r[0]) and _same(dn, r[1])
        s.release(6)
    finally:
        s.close()
        os.utime(p6, ns=(st0.st_atime_ns, st0.st_mtime_ns))


# 6. wrong predictions (2 checks): random order, 200 reads, every byte right, no buffer leaked
def test_random_order_bit_equal_and_no_leak(env):
    s = _streamer(env, ON)
    try:
        rnd = random.Random(7)
        seq = [rnd.choice(LAYERS) for _ in range(200)]
        assert _drive(env, s, seq) == 0
        ra = s._prefetch
        s.release_all()
        assert ra._kept is None and not ra._q and len(ra._free) == 3
    finally:
        s.close()


# 7. exception in the consumer's copies (2 checks): propagated, and the buffer comes back
def test_copy_exception_propagates_and_frees_buffers(env, monkeypatch):
    s = _streamer(env, ON)
    try:
        s.hold(1)
        s.release(1)
        time.sleep(0.2)

        def boom(t, d):
            raise RuntimeError("boom")

        monkeypatch.setattr(env.AE, "_slab_to_device", boom)
        with pytest.raises(RuntimeError):
            s.hold(2)
        monkeypatch.undo()
        ra = s._prefetch
        s.release_all()
        assert len(ra._free) == 3
    finally:
        s.close()
