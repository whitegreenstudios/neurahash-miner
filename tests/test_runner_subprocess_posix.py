"""3.11.0: the glm-node runner's subprocess calls must work on Linux / macOS, not only on Windows.

Found 2026-12-08: the runner CPU selftest failed on an Ubuntu pod at (gc-a) -- 71 checks passed, then rc 1 -- while
Windows passed all 226. Cause: run_anchor_gc() and anchor_free_gb() passed creationflags=0x08000000 (Windows
CREATE_NO_WINDOW) unconditionally, and on POSIX subprocess.Popen raises ValueError("creationflags is only supported
on Windows platforms") for any non-zero value. Both functions swallow the error, so on Linux node A of a two-PC arm
never ran a relay GC pass (the relay fills) and its anchor preflight read "free space unreadable" and refused to start.

The test runs the REAL functions under a POSIX stand-in: os.name = "posix" and a subprocess.run that applies POSIX's
rule (non-zero creationflags -> ValueError). On real Linux both stand-ins are what the platform already does. The old
runner FAILS both functional tests here, on Windows too (positive control). CPU only; no CUDA call."""
import importlib.util
import os
import re
import subprocess
import sys
import tempfile

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(ROOT, "glm-node", "lib", "runner", "glm47_h1x_chain.py")


@pytest.fixture(scope="module")
def R():
    """The real runner module; sys.path / sys.modules are restored afterwards (the runner adds glm-node dirs)."""
    path0, mods0 = list(sys.path), set(sys.modules)
    spec = importlib.util.spec_from_file_location("posix_subprocess_runner_under_test", RUNNER)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    yield mod
    sys.path[:] = path0
    for k in set(sys.modules) - mods0:
        del sys.modules[k]


@pytest.fixture
def posix(monkeypatch):
    """os.name = 'posix' and subprocess.run with POSIX's creationflags rule (CPython Popen: non-zero -> ValueError)."""
    real_run = subprocess.run
    seen = []

    def run(*args, **kw):
        seen.append(kw.get("creationflags", 0))
        if kw.get("creationflags", 0) != 0:
            raise ValueError("creationflags is only supported on Windows platforms")
        return real_run(*args, **kw)

    monkeypatch.setattr(subprocess, "run", run)
    monkeypatch.setattr(os, "name", "posix")
    return seen


def test_anchor_gc_pass_runs_on_posix(R, posix):
    root = tempfile.mkdtemp(prefix="gc_posix_")
    st = R._DirAnchor(root)
    for s in range(1, 8):
        st.put(("slice:A:%d" % s).encode(), "ns/gcrun/A/s%04d" % s)
    out = R.run_anchor_gc("ns/gcrun", 5, lambda m: None, cmd=[sys.executable, "-"], root=root)
    assert not out.get("error"), out.get("error")
    assert out.get("names_dropped") == 4 and out.get("deleted") == 4
    assert sorted(st.manifest()) == ["ns/gcrun/A/s%04d" % s for s in (5, 6, 7)]
    assert posix and all(f == 0 for f in posix)


def test_anchor_free_gb_reads_df_on_posix(R, posix, monkeypatch):
    # a stand-in "ssh" that prints what `df --output=avail -B1 /` would (the df command arrives as an extra argv word)
    monkeypatch.setitem(R.ANCHOR_GC, "ssh", [sys.executable, "-c", "print(123456789000)"])
    assert R.anchor_free_gb() == pytest.approx(123.456789)
    assert posix and all(f == 0 for f in posix)


def test_every_runner_creationflags_is_windows_only():
    """Static guard: each creationflags= in the runner is conditional on Windows (os.name / CREATE_NO_WINDOW)."""
    with open(RUNNER, encoding="utf-8") as fh:
        lines = fh.read().splitlines()
    bad = [(i + 1, ln.strip()) for i, ln in enumerate(lines)
           if re.search(r"creationflags\s*=", ln) and 'os.name == "nt"' not in ln
           and "CREATE_NO_WINDOW" not in ln]
    assert not bad, bad
