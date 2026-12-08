"""3.11.0 (owner 2026-12-08): the glm-node runner's pre-start VRAM-cap margin is 1.0 GiB (was 1.25).

A cloud RTX 3070 reports 7.656 GiB total to torch, so the old margin allowed at most 6.41 GiB and refused the 8 GB
recipe's cap 6.5; at cap 6.5 that card ran the recipe cleanly (peak reserved 6.36-6.40 GiB, 0 OOM;
docs/research/CLOUD_8GB_TEST_PLAN_2026-12-08.md in the private repo). Only the pre-start check changed, not the cap.
CPU only: vram_cap_problems is pure arithmetic over a given total; no CUDA call."""
import importlib.util
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(ROOT, "glm-node", "lib", "runner", "glm47_h1x_chain.py")
GIB = 1 << 30
RTX3070 = int(7.656 * GIB)        # what torch reported on the cloud RTX 3070
SMALLER = int(7.4 * GIB)          # positive control: 7.4 - 1.0 = 6.4 < 6.5
RTX4060 = 8188 * (1 << 20)        # 7.996 GiB


@pytest.fixture(scope="module")
def R():
    path0, mods0 = list(sys.path), set(sys.modules)
    spec = importlib.util.spec_from_file_location("vram_margin_runner_under_test", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    sys.path[:] = path0
    for k in set(sys.modules) - mods0:
        del sys.modules[k]


def test_default_margin_is_1_0(R):
    assert R.VRAM_CAP_MARGIN_GIB == 1.0


def test_rtx3070_runs_the_recipe_cap(R):
    assert R.vram_cap_problems(6.5, RTX3070) == []


def test_smaller_card_still_refused(R):
    p = R.vram_cap_problems(6.5, SMALLER)
    assert p and "max 6.40" in p[0]
    assert "e.g. 6.5" not in p[0]          # the refusal never suggests the very cap it just refused


def test_old_margin_would_have_refused_the_3070(R):
    p = R.vram_cap_problems(6.5, RTX3070, 1.25)
    assert p and "max 6.41" in p[0]


def test_8gb_card_limits_and_message(R):
    assert R.vram_cap_problems(6.5, RTX4060) == []
    p = R.vram_cap_problems(23.0, RTX4060)
    assert p and "max 7.00" in p[0] and "e.g. 6.5" in p[0]
    assert R.vram_cap_problems(7.2, RTX4060)


def test_preflight_uses_the_default(R):
    from types import SimpleNamespace
    logs = []
    R.vram_cap_preflight(SimpleNamespace(mode="arm", vram_cap=6.5, vram_cap_margin=None), logs.append,
                              total_fn=lambda: RTX3070)
    assert any("-- ok" in m for m in logs)
    with pytest.raises(R.SetupAbort):
        R.vram_cap_preflight(SimpleNamespace(mode="arm", vram_cap=6.5, vram_cap_margin=1.25), lambda m: None,
                             total_fn=lambda: RTX3070)
