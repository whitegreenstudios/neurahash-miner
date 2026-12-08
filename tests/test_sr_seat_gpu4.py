"""3.11.2: tools/sr_seat.py passes the compressed-pack opt-in (NEURAHASH_ST_GPU4=1) and the set's location to the
runner, and uses 8 read threads only when the opt-in is on and a converted set is present. Off, the runner's argv and
environment are exactly 3.11.1's. CPU only, no runner start."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("NEURAHASH_SHARED_ROUND", "shadow")

import sr_seat as S  # noqa: E402

BASE = {"PATH": "z", "NEURAHASH_CONTENT_TOKEN": "x", "PYTHONPATH": "p"}


def _cfg(tmp_path, environ=None):
    environ = dict(environ or {})
    pk = tmp_path / "packs"
    pk.mkdir(exist_ok=True)
    environ.setdefault("NEURAHASH_SEAT_PACK_DIR", str(pk))
    environ.setdefault("NEURAHASH_SEAT_CONFIG_DIR", "CFG")
    return S.seat_config(environ), environ


def _env(cfg, environ):
    return S.child_env(cfg, S.PUBLIC_RECIPE, dict(BASE, **environ))


def _set(d):
    d.mkdir(parents=True, exist_ok=True)
    (d / S.NB4_SET_NAME).write_text("{}")
    return d


def _expected_3_11_1(cfg, extra_st=None):
    """What the 3.11.1 child_env produced: NEURAHASH_* and PYTHONPATH dropped, these keys set, NEURAHASH_ST_* kept."""
    e = {"PATH": "z", "PYTHONIOENCODING": "utf-8", "PYTHONUNBUFFERED": "1", "USE_TF": "0", "USE_TORCH": "1",
         "TRANSFORMERS_NO_TF": "1", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
         "NEURAHASH_SD_SHARD_DIR": cfg["shard_dir"], "NEURAHASH_SD_CONFIG_DIR": cfg["config_dir"],
         "NEURAHASH_SD_LAYER_PACK_DIR": cfg["pack_dir"], "NEURAHASH_ST_READ_THREADS": "4",
         "NEURAHASH_ST_PREFETCH": "1", "NEURAHASH_VRAM_CAP_GB": repr(float(S.PUBLIC_RECIPE["vram_cap_gb"]))}
    e.update(extra_st or {})
    return e


def test_off_is_3_11_1_exactly_even_with_a_set_and_a_c4_setting_present(tmp_path):
    _set(tmp_path / "packs_c4")
    cfg, environ = _cfg(tmp_path, {"NEURAHASH_SEAT_PACK_C4_DIR": str(tmp_path / "packs_c4")})
    assert _env(cfg, environ) == _expected_3_11_1(cfg)
    cfg0, environ0 = _cfg(tmp_path)
    assert _env(cfg0, environ0) == _expected_3_11_1(cfg0)
    for off in ("0", "", "yes"):                                          # anything but "1" stays off
        env = _env(cfg, dict(environ, NEURAHASH_ST_GPU4=off))
        assert env == _expected_3_11_1(cfg, {"NEURAHASH_ST_GPU4": off})
    # the runner argv never depends on the compressed-set setting (placement only)
    rc = dict(S.PUBLIC_RECIPE)

    class B:
        manifest = {"recipe": rc, "t": 0, "h_steps": 2, "r": 1, "seat": 1, "role": "contributor",
                    "miner": "0x" + "a" * 40}
    argv = lambda c: S.runner_argv(c, B, data="d", data_sha="s", n_rows=10, out_dir="o")
    assert argv(cfg) == argv(cfg0) == argv(dict(cfg0, pack_c4_dir="X"))
    assert argv(dict(cfg0, pack_dir="OTHER")) != argv(cfg0)               # positive control: argv does read cfg
    # positive control: the same inputs with the opt-in on DO change the environment
    assert _env(cfg, dict(environ, NEURAHASH_ST_GPU4="1")) != _expected_3_11_1(cfg, {"NEURAHASH_ST_GPU4": "1"})


def test_on_with_a_converted_set_passes_the_location_and_uses_8_read_threads(tmp_path):
    c4 = _set(tmp_path / "packs_c4")
    cfg, environ = _cfg(tmp_path)
    env = _env(cfg, dict(environ, NEURAHASH_ST_GPU4="1"))
    assert env["NEURAHASH_ST_GPU4"] == "1" and env["NEURAHASH_ST_GPU4_DIR"] == os.path.normpath(str(c4))
    assert env["NEURAHASH_ST_READ_THREADS"] == "8" and env["NEURAHASH_ST_PREFETCH"] == "1"
    assert env == _expected_3_11_1(cfg, {"NEURAHASH_ST_GPU4": "1", "NEURAHASH_ST_GPU4_DIR": os.path.normpath(str(c4)),
                                         "NEURAHASH_ST_READ_THREADS": "8"})


def test_the_seat_setting_names_the_set_and_is_not_leaked_as_itself(tmp_path):
    other = _set(tmp_path / "elsewhere" / "c4")
    cfg, environ = _cfg(tmp_path, {"NEURAHASH_SEAT_PACK_C4_DIR": str(other)})
    assert cfg["pack_c4_dir"] == str(other)
    env = _env(cfg, dict(environ, NEURAHASH_ST_GPU4="1"))
    assert env["NEURAHASH_ST_GPU4_DIR"] == str(other) and env["NEURAHASH_ST_READ_THREADS"] == "8"
    assert "NEURAHASH_SEAT_PACK_C4_DIR" not in env and "NEURAHASH_SEAT_PACK_DIR" not in env


def test_the_profile_file_can_name_the_set(tmp_path):
    other = _set(tmp_path / "prof_c4")
    prof = tmp_path / "prof.json"
    prof.write_text('{"pack_c4_dir": "%s"}' % str(other).replace("\\", "/"))
    cfg, _ = _cfg(tmp_path, {"NEURAHASH_SEAT_PROFILE": str(prof)})
    assert os.path.normpath(cfg["pack_c4_dir"]) == os.path.normpath(str(other))


def test_on_without_a_converted_set_keeps_4_read_threads(tmp_path):
    cfg, environ = _cfg(tmp_path)
    env = _env(cfg, dict(environ, NEURAHASH_ST_GPU4="1"))
    assert env["NEURAHASH_ST_READ_THREADS"] == "4"                       # the runner reads raw; 3.11.1's measured 4
    assert env["NEURAHASH_ST_GPU4_DIR"] == os.path.normpath(cfg["pack_dir"]) + "_c4"
    # positive control: creating the set flips it to 8
    _set(tmp_path / "packs_c4")
    assert _env(cfg, dict(environ, NEURAHASH_ST_GPU4="1"))["NEURAHASH_ST_READ_THREADS"] == "8"


def test_explicit_reader_knobs_still_win(tmp_path):
    c4 = _set(tmp_path / "packs_c4")
    other = _set(tmp_path / "st_dir")
    cfg, environ = _cfg(tmp_path, {"NEURAHASH_SEAT_PACK_C4_DIR": str(c4)})
    env = _env(cfg, dict(environ, NEURAHASH_ST_GPU4="1", NEURAHASH_ST_READ_THREADS="6",
                         NEURAHASH_ST_GPU4_DIR=str(other)))
    assert env["NEURAHASH_ST_READ_THREADS"] == "6" and env["NEURAHASH_ST_GPU4_DIR"] == str(other)


@pytest.mark.parametrize("key", ["NEURAHASH_ST_GPU4", "NEURAHASH_ST_GPU4_DIR", "NEURAHASH_SEAT_PACK_C4_DIR"])
def test_the_new_settings_are_documented_in_the_seat_help(key):
    assert key in S.__doc__
