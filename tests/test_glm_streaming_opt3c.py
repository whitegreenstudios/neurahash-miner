"""3.11.2 (owner 2026-12-08): option 3 -- compressed (nibble-4, lossless) expert packs decoded on the GPU.

glm-node/tools/nb4_codec.py writes a compressed copy of each expert pack (layer_<n>.nb4 + nb4_set.json, every file
bound to its raw pack); glm-node/tools/glm_arc_eval.py reads it only with NEURAHASH_ST_GPU4=1, a CUDA target and a
matching set, decodes it on the GPU and checks every decoded slab; anything else is the 3.11.1 path, unchanged.
glm-node/tools/nb4_convert.py is the user-facing converter (space check first, full verify at the end); tools/sr_seat.py
passes the opt-in and the set's location to the runner.

CPU only: tiny mock packs and the REAL ExpertStreamer / read-ahead / build-check classes on device "cpu"; torch's CUDA
is never initialised (the compile-failure test fakes torch.cuda.is_available and torch.cuda._compile_kernel). The GPU
decode itself is certified in the private repo (STREAMING_OPT3C_2026-12-08: RTX 4060, bit-identical) and in the 3.11.2
release notes. Every refusal test carries a positive control so it cannot pass vacuously."""
import importlib.util
import json
import os
import shutil
import sys
import tempfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")
safetensors_torch = pytest.importorskip("safetensors.torch")
nn = torch.nn

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GN = os.path.join(ROOT, "glm-node")
TOOLS = os.path.join(GN, "tools")
AE_PATH = os.path.join(TOOLS, "glm_arc_eval.py")
LAYERS = list(range(1, 7))
BIG_DISK = type("DU", (), {"free": 10 ** 15})()


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.fixture(scope="module")
def env():
    """glm_arc_eval + nb4_codec + nb4_convert from this tree, 6 mock packs, their compressed set (made by the CLI)."""
    saved_env = {k: v for k, v in os.environ.items() if k.startswith("NEURAHASH_ST_") or k == "NEURAHASH_SD_RAM_TIER"}
    for k in saved_env:
        os.environ.pop(k)
    path0, mods0 = list(sys.path), set(sys.modules)
    sys.path.insert(0, os.path.join(GN, "lib"))
    sys.path.insert(0, TOOLS)
    import nb4_codec as NB                                                # the module glm_arc_eval imports too
    AE = _load("glm_arc_eval_opt3c_under_test", AE_PATH)
    CV = _load("nb4_convert_under_test", os.path.join(TOOLS, "nb4_convert.py"))
    log = []
    o_log = AE._log

    def cap(msg):
        log.append(msg)
    AE._log = cap
    o_def = AE._gpu4_attach.__defaults__
    AE._gpu4_attach.__defaults__ = (cap,)                                 # its default was bound at def time

    tmp = tempfile.mkdtemp(prefix="opt3c_packs_")
    pack, c4 = os.path.join(tmp, "packs"), os.path.join(tmp, "packs_c4")
    os.makedirs(pack)
    for L in LAYERS:
        gu = torch.from_numpy(NB.synth_bf16(64 * 96 * 48, 10 + L).view(np.int16).copy()).view(torch.bfloat16)
        dn = torch.from_numpy(NB.synth_bf16(64 * 48 * 40, 20 + L).view(np.int16).copy()).view(torch.bfloat16)
        safetensors_torch.save_file({"gate_up": gu.reshape(64, 96, 48), "down": dn.reshape(64, 48, 40)},
                                    os.path.join(pack, "layer_%d.safetensors" % L))
    # the mock tensors are smaller than the default 1 Mi group, so convert with a 4096 group through the codec CLI
    # (the user CLI always uses the default group; its own tests below use it on the same packs)
    pack_shas = _pack_shas_of(pack)
    rc = NB.main(["convert", "--src", pack, "--dst", c4, "--group", "4096"])
    ns = type("NS", (), {})()
    ns.AE, ns.NB, ns.CV, ns.pack, ns.c4, ns.tmp, ns.log, ns.rc = AE, NB, CV, pack, c4, tmp, log, rc
    ns.pack_shas = pack_shas
    ns.ref = dict((L, AE._st_read(AE._pack_path(pack, L), ("gate_up", "down"), "cpu")) for L in LAYERS)
    try:
        yield ns
    finally:
        AE._log = o_log
        AE._gpu4_attach.__defaults__ = o_def
        for k in [k for k in os.environ if k.startswith("NEURAHASH_ST_")]:
            os.environ.pop(k)
        os.environ.update(saved_env)
        sys.path[:] = path0
        for k in set(sys.modules) - mods0:
            del sys.modules[k]
        shutil.rmtree(tmp, ignore_errors=True)


def _pack_shas_of(pack):
    import hashlib
    return dict((fn, hashlib.sha256(open(os.path.join(pack, fn), "rb").read()).hexdigest())
                for fn in sorted(os.listdir(pack)) if fn.endswith(".safetensors"))


def _pack_shas(e):
    return _pack_shas_of(e.pack)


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


def _streamer(e, envd, device="cpu"):
    for k in [k for k in os.environ if k.startswith("NEURAHASH_ST_")]:
        os.environ.pop(k)
    os.environ.update(envd)
    return e.AE.ExpertStreamer(_Model(), None, e.pack, [], device, layers=LAYERS)


def _same(a, b):
    a = a.detach().cpu()
    return a.dtype == b.dtype and a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def _drive(e, s, sweeps=2):
    bad = n = 0
    for _ in range(sweeps):
        for L in LAYERS + LAYERS[::-1]:
            s.hold(L)
            gu, dn = s.cache[L]
            n += 1
            if not (_same(gu, e.ref[L]["gate_up"]) and _same(dn, e.ref[L]["down"])):
                bad += 1
            s.release(L)
    return bad, n


def _wiring(s):
    ra = type(s._prefetch).__name__ if s._prefetch is not None else None
    return ra, getattr(s._read, "__name__", "?")


# ------------------------------------------------------------------------------------------------ converter round trip
def test_converter_converts_and_verifies_every_mock_pack(env):
    assert env.rc == 0
    assert sorted(env.NB.load_set(env.c4)["layers"]) == sorted("layer_%d.nb4" % L for L in LAYERS)
    assert env.NB.main(["verify", "--src", env.pack, "--dst", env.c4]) == 0


def test_codec_selftest_passes(env):
    assert env.NB.cmd_selftest(None) == 0


def test_numpy_emulation_of_the_cuda_kernel_decodes_every_tensor_to_the_raw_bytes(env):
    NB, AE = env.NB, env.AE
    n_t = 0
    for L in LAYERS:
        p = os.path.join(env.c4, "layer_%d.nb4" % L)
        h = NB.read_header(p)
        buf = np.frombuffer(open(p, "rb").read(), np.uint8)
        raw = np.frombuffer(open(AE._pack_path(env.pack, L), "rb").read(), np.uint8)
        for t in h.tensors:
            cs, ln = t["codes"], t["lo"]
            d = NB.decode_like_kernel_np(buf[cs[0]:cs[0] + cs[1]], buf[ln[0]:ln[0] + ln[1]])
            pos = buf[t["pos"][0]:t["pos"][0] + t["pos"][1]].view(np.int32).astype(np.int64)
            no_esc = d.copy()
            d[2 * pos + 1] = buf[t["val"][0]:t["val"][0] + t["val"][1]]
            want = raw[t["src_off"]:t["src_off"] + 2 * t["n"]]
            assert np.array_equal(d, want)
            assert t["n_esc"] > 0 and not np.array_equal(no_esc, want)   # positive control: escapes are needed
            n_t += 1
    assert n_t == 2 * len(LAYERS)


def test_a_flipped_byte_is_caught_by_verify(env):
    NB = env.NB
    d = os.path.join(env.tmp, "bad_verify")
    shutil.copytree(env.c4, d)
    p = os.path.join(d, "layer_2.nb4")
    NB.verify_file(p)                                                     # positive control: intact copy passes
    h = NB.read_header(p)
    off = h.tensors[0]["lo"][0] + 123
    with open(p, "r+b") as f:
        f.seek(off)
        b = f.read(1)
        f.seek(off)
        f.write(bytes([b[0] ^ 1]))
    with pytest.raises(NB.Nb4Error, match="checksum|sha256"):
        NB.verify_file(p)


# ------------------------------------------------------------------------------------------------ switch wiring
@pytest.mark.parametrize("extra,want", [
    ({}, (None, "_read")),
    ({"NEURAHASH_ST_PREFETCH": "1"}, ("_SlabReadAheadQ", "_read_ra2")),
    ({"NEURAHASH_ST_GPU4": "0", "NEURAHASH_ST_PREFETCH": "1"}, ("_SlabReadAheadQ", "_read_ra2")),
    ({"NEURAHASH_ST_GPU4": "yes", "NEURAHASH_ST_PREFETCH": "1"}, ("_SlabReadAheadQ", "_read_ra2")),
    ({"NEURAHASH_ST_GPU4": "1", "NEURAHASH_ST_PREFETCH": "1"}, ("_SlabReadAheadQ", "_read_ra2")),
    ({"NEURAHASH_ST_GPU4": "1"}, (None, "_read")),
])
def test_without_a_cuda_target_the_reads_are_3_11_1_and_bit_equal(env, extra, want):
    envd = dict(extra)
    if envd.get("NEURAHASH_ST_GPU4") == "1":
        envd["NEURAHASH_ST_GPU4_DIR"] = env.c4
    n0 = len(env.log)
    s = _streamer(env, envd)
    w = _wiring(s)
    bad, n = _drive(env, s)
    s.close()
    assert w == want and getattr(s, "_g4", None) is None and bad == 0 and n == 24
    if envd.get("NEURAHASH_ST_GPU4") == "1":
        assert any("[arc/gpu4] NOT started" in m and "not a CUDA device" in m for m in env.log[n0:])
    if envd.get("NEURAHASH_ST_GPU4") == "yes":
        assert any("[arc/gpu4] ignoring" in m for m in env.log[n0:])
    if "NEURAHASH_ST_GPU4" not in envd:
        assert not any("[arc/gpu4]" in m for m in env.log[n0:])             # unset: gpu4 code never runs


# ------------------------------------------------------------------------------------------------ build check
def _g4check(e, cdir):
    g = e.AE._G4Codec(e.NB, cdir, e.AE._ST_SLAB_NAMES, "cpu", 4 << 20, "cksum", False)
    return g.check(LAYERS, e.pack)


def _edit_set(d, fn, key, val, NB):
    sp = os.path.join(d, NB.SET_NAME)
    js = json.load(open(sp))
    if isinstance(key, tuple):
        js["layers"][fn][key[0]][key[1]] = val
    else:
        js["layers"][fn][key] = val
    json.dump(js, open(sp, "w"))


def test_build_check_accepts_the_matching_set(env):
    ok, why = _g4check(env, env.c4)
    assert ok and why is None


@pytest.mark.parametrize("name", ["manifest header sha", "manifest size", "manifest raw stamp", "missing layer file",
                                  "no manifest"])
def test_build_check_refuses_a_mismatched_set(env, name):
    NB = env.NB
    d = os.path.join(env.tmp, "mm_" + name.replace(" ", "_"))
    shutil.copytree(env.c4, d)
    assert _g4check(env, d)[0]                                            # positive control: the copy matches
    if name == "manifest header sha":
        _edit_set(d, "layer_3.nb4", "header_sha256", "0" * 64, NB)
    elif name == "manifest size":
        _edit_set(d, "layer_3.nb4", "size", 1, NB)
    elif name == "manifest raw stamp":
        _edit_set(d, "layer_3.nb4", ("source", "stamp"), [1, 2], NB)
    elif name == "missing layer file":
        os.remove(os.path.join(d, "layer_4.nb4"))
    else:
        os.remove(os.path.join(d, NB.SET_NAME))
    ok, why = _g4check(env, d)
    assert not ok and why


def test_build_check_refuses_a_raw_pack_changed_since_conversion_and_accepts_it_restored(env):
    rp = env.AE._pack_path(env.pack, 5)
    st = os.stat(rp)
    os.utime(rp, ns=(st.st_atime_ns, st.st_mtime_ns + 10 ** 9))
    try:
        ok, why = _g4check(env, env.c4)
        assert not ok and "stamp" in (why or "")
    finally:
        os.utime(rp, ns=(st.st_atime_ns, st.st_mtime_ns))
    assert _g4check(env, env.c4)[0]


# ------------------------------------------------------------------------------------------------ compile failure
def test_a_kernel_compile_failure_falls_back_to_the_3_11_1_path(env, monkeypatch):
    """The decoder relies on torch's private torch.cuda._compile_kernel. If it fails, gpu4 declines loudly and the
    streamer keeps today's wiring. CUDA is faked only up to the compile call (which raises first)."""
    s = _streamer(env, {"NEURAHASH_ST_PREFETCH": "1"})
    before = _wiring(s)
    calls = []

    def boom(*a, **k):
        calls.append(a[1] if len(a) > 1 else "?")
        raise RuntimeError("simulated NVRTC failure")
    monkeypatch.setenv("NEURAHASH_ST_GPU4", "1")
    monkeypatch.setenv("NEURAHASH_ST_GPU4_DIR", env.c4)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "_compile_kernel", boom, raising=False)
    n0 = len(env.log)
    s.device = "cuda"
    try:
        took = env.AE._gpu4_attach(s, log=env.log.append)
    finally:
        s.device = "cpu"
        monkeypatch.undo()
    assert took is False and calls == ["nb4_dec"]                          # positive control: it reached the compile
    assert any("FALLING BACK" in m for m in env.log[n0:])
    assert getattr(s, "_g4", None) is None and _wiring(s) == before == ("_SlabReadAheadQ", "_read_ra2")
    bad, n = _drive(env, s, 1)
    s.close()
    assert bad == 0 and n == 12


def test_the_kernel_source_hash_matches_the_recorded_one(env):
    import hashlib
    assert hashlib.sha256(env.NB.KSRC.encode("utf-8")).hexdigest() == env.NB.KSRC_SHA


def test_defaults_are_checksum_verify_and_a_4_mi_chunk(env):
    src = open(AE_PATH, encoding="utf-8").read()
    assert 'or "cksum").strip().lower()' in src and 'or "4").strip())' in src


# ------------------------------------------------------------------------------------------------ user CLI
def _du(free):
    return lambda p: type("DU", (), {"free": free})()


def test_converter_cli_refuses_when_less_than_20_gb_would_be_left(env, capsys):
    out = os.path.join(env.tmp, "cli_low")
    raw = sum(os.path.getsize(os.path.join(env.pack, "layer_%d.safetensors" % L)) for L in LAYERS)
    need = int(raw * env.CV.SIZE_FRACTION)
    rc = env.CV.main(["--packs", env.pack, "--out", out], disk_usage=_du(need + int(19.9e9)))
    o = capsys.readouterr().out
    assert rc == 3 and "REFUSED" in o and "SPACE" in o
    assert not os.path.exists(out) or not [f for f in os.listdir(out) if f.endswith(".nb4")]
    # positive control: the same packs with 20.1 GB left are accepted and reach the conversion step
    # (the mock tensors are smaller than the CLI's 1 Mi group, so the codec reports per-layer errors there: rc 2)
    rc2 = env.CV.main(["--packs", env.pack, "--out", out], disk_usage=_du(need + int(20.1e9)))
    o2 = capsys.readouterr().out
    assert rc2 != 3 and "CONVERT" in o2 and "REFUSED" not in o2


def test_converter_cli_converts_and_verifies_with_room(env, capsys, monkeypatch):
    out = os.path.join(env.tmp, "cli_ok")
    monkeypatch.setattr(env.NB, "G_DEFAULT", 4096)                        # mock-sized group (production: 1 Mi)
    rc = env.CV.main(["--packs", env.pack, "--out", out], disk_usage=lambda p: BIG_DISK)
    o = capsys.readouterr().out
    assert rc == 0 and "VERIFY_SUMMARY layers 6 bad 0" in o and "DONE" in o
    assert o.count("equal_raw_bytes True") == 6
    assert _pack_shas(env) == env.pack_shas                               # the packs were only read


def test_converter_cli_refuses_an_output_inside_the_packs(env, capsys):
    rc = env.CV.main(["--packs", env.pack, "--out", os.path.join(env.pack, "c4")], disk_usage=lambda p: BIG_DISK)
    assert rc == 3 and "outside" in capsys.readouterr().out
    assert not os.path.exists(os.path.join(env.pack, "c4"))
