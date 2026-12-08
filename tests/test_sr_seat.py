"""tools/sr_seat.py, the PUBLIC shared-round GPU seat (release 3.10.0). CPU only: nvidia-smi is faked through
sr_seat.TEST_SMI_ENV (which also hides any real GPU from the seat), and the GLM runner is replaced by
tests/fixtures/sr_seat_fake_runner.py, which has the runner's argv, its AST-extracted row functions and an AdamW loop.

The REAL runner (glm-node/lib/runner/glm47_h1x_chain.py) is checked statically here: the four functions the seat
extracts exist, and its argument parser accepts the exact argv the seat builds. Training on it needs a GPU and the GLM
packs: that run is described in the 3.10.0 release notes, not done by this suite."""
import hashlib
import json
import os
import subprocess
import sys
import time

import numpy as np
import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for p in (ROOT, os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("NEURAHASH_SHARED_ROUND", "shadow")

import sr_seat as S  # noqa: E402
import sr_seat_child as CH  # noqa: E402
from neura_l1 import shared_round as SR  # noqa: E402
from shared_round_shadow import seat_adapter as SA  # noqa: E402
from shared_round_shadow import start_bundle as SB  # noqa: E402

PY = sys.executable
FAKE_RUNNER = os.path.join(ROOT, "tests", "fixtures", "sr_seat_fake_runner.py")
SMI_5090 = "NVIDIA GeForce RTX 5090|581.57|31.84"
SMI_4060 = "NVIDIA GeForce RTX 4060|581.57|7.996"
SEAT_KEYS = tuple(S.ENV_KEYS.values()) + ("NEURAHASH_SEAT_PROFILE", S.TEST_SMI_ENV)


def _corpus(path, n=80):
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        for i in range(n):
            f.write(json.dumps({"id": "q%03d" % i, "prompt": "Question %d: what is %d + %d?" % (i, i, 2 * i),
                                "completion": " %d" % (3 * i)}) + "\n")
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def _setup(tmp):
    """A configured seat on this PC: config / pack dirs, a base corpus, the fake runner, a matching recipe."""
    tmp = str(tmp)
    for d in ("cfg", "packs"):
        os.makedirs(os.path.join(tmp, d), exist_ok=True)
    base = os.path.join(tmp, "corpus.jsonl")
    sha = _corpus(base)
    recipe = dict(S.PUBLIC_RECIPE, base_corpus="corpus.jsonl", base_corpus_sha=sha, n_rows_universe=64,
                  rows_per_step=4, warmup=2, lr=1e-2)
    env = {"NEURAHASH_SEAT_RUNNER": FAKE_RUNNER, "NEURAHASH_SEAT_CONFIG_DIR": os.path.join(tmp, "cfg"),
           "NEURAHASH_SEAT_PACK_DIR": os.path.join(tmp, "packs"), "NEURAHASH_SEAT_BASE_DATA": base,
           "NEURAHASH_SEAT_MIN_START_RAM_GIB": "0.1", "NEURAHASH_SEAT_KILL_RAM_GIB": "0.05"}
    return recipe, env


def _env(extra, smi=SMI_5090):
    env = {k: v for k, v in os.environ.items() if k not in SEAT_KEYS}
    env.update(extra, NEURAHASH_SHARED_ROUND="shadow", CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8",
               OMP_NUM_THREADS="1")
    env[S.TEST_SMI_ENV] = smi
    return env


def _seat(args, env, timeout=300):
    return subprocess.run([PY, os.path.join(ROOT, "tools", "sr_seat.py")] + args, env=env, capture_output=True,
                          encoding="utf-8", errors="replace", timeout=timeout)


def _theta0(tmp, recipe, env):
    rj = os.path.join(str(tmp), "recipe.json")
    with open(rj, "w", encoding="utf-8") as f:
        json.dump(recipe, f)
    out = os.path.join(str(tmp), "theta0.npz")
    r = _seat(["theta0", "--out", out, "--recipe-json", rj], env)
    assert r.returncode == 0 and "THETA0 " in r.stdout, r.stdout + r.stderr
    with np.load(out, allow_pickle=False) as z:
        return {k: z[k] for k in sorted(z.files)}, rj, out


def _fp(box_smi, env):
    """The raw fingerprint the seat computes on a box (same runner file, faked nvidia-smi)."""
    r = _seat(["fingerprint", "--box", "5090"], dict(env, **{S.TEST_SMI_ENV: box_smi}))
    assert r.returncode == 0, r.stdout + r.stderr
    return json.loads(r.stdout)["raw"]


# ------------------------------------------------------------------------------------------------ unit
def test_default_off_and_the_public_recipe():
    env = _env({})
    env.pop("NEURAHASH_SHARED_ROUND")
    r = _seat(["recipe"], env)
    assert r.returncode == 2 and "DEFAULT OFF" in r.stdout
    SB.check_recipe(S.PUBLIC_RECIPE)
    man = json.load(open(os.path.join(ROOT, "glm-node", "manifests", "corpus_manifest.json"), encoding="utf-8"))
    assert S.PUBLIC_RECIPE["base_corpus_sha"] == man["corpus"]["sha256"] == S.PUBLIC_CORPUS["sha256"]
    assert S.PUBLIC_RECIPE["n_rows_universe"] <= man["corpus"]["rows"]
    assert json.loads(_seat(["recipe"], _env({})).stdout) == S.PUBLIC_RECIPE


def test_config_comes_from_env_then_profile_with_no_machine_paths(tmp_path):
    cfg = S.seat_config({})
    assert cfg["runner"] == S.DEFAULT_RUNNER and os.path.isfile(cfg["runner"])
    assert cfg["config_dir"] == cfg["pack_dir"] == cfg["base_data"] == ""
    assert (cfg["min_start_ram_gib"], cfg["kill_ram_gib"]) == (16.0, 10.0)
    assert (S.seat_config({}, small_card=True)["min_start_ram_gib"], S.seat_config({}, small_card=True)["kill_ram_gib"]) \
        == (10.0, 6.0)
    probs = S.config_problems(cfg)
    assert len(probs) == 3 and all("not set" in p for p in probs)
    prof = tmp_path / "p.json"
    prof.write_text(json.dumps({"config_dir": str(tmp_path), "pack_dir": "from-profile", "kill_ram_gib": 3}))
    c2 = S.seat_config({"NEURAHASH_SEAT_PROFILE": str(prof), "NEURAHASH_SEAT_PACK_DIR": str(tmp_path)})
    assert c2["config_dir"] == str(tmp_path) and c2["pack_dir"] == str(tmp_path) and c2["kill_ram_gib"] == 3.0
    assert S.config_problems(c2) == ["base corpus not set (NEURAHASH_SEAT_BASE_DATA)"]


def test_vram_rule_is_vram_policy():
    assert S.vram_refusal(7.996, 6.5) is None                         # 8 GB class: the standing cap
    assert "standing cap" in S.vram_refusal(7.996, 7.0)
    assert S.vram_refusal(31.84, 6.5) is None                         # 5090: card - cap >= the owner's 8 GiB
    assert "owner share" in S.vram_refusal(12.0, 6.5)                 # 12 - 6.5 < 8
    assert S.vram_refusal(0.0, 6.5) == "no NVIDIA GPU answered nvidia-smi"
    assert S.card_total_gib({S.TEST_SMI_ENV: SMI_4060}) == pytest.approx(7.996)
    assert S.smi("name,driver_version", {S.TEST_SMI_ENV: SMI_5090}) == ["NVIDIA GeForce RTX 5090", "581.57"]


def test_derived_layout_puts_the_rows_at_the_step_window():
    lay = S.derived_layout(10, [7, 3, 9, 1], t=2, rows_per_step=2)
    assert lay[4:8] == [7, 3, 9, 1] and len(lay) == 10 and lay[:4] == [0, 1, 2, 3]
    assert len(S.derived_layout(10, [1, 2, 3, 4], t=5, rows_per_step=2)) == 14     # grows past the universe


def test_the_public_runner_has_the_seat_interface_and_accepts_its_argv(tmp_path):
    """The REAL public runner: the four AST-extracted functions exist and behave, and its own parser takes the
    seat's argv (twin, one node, no runner checkpoints, the seat header as --resume-from)."""
    fn = S.runner_functions(S.DEFAULT_RUNNER)
    assert fn["lr_at"](1, 1e-5, 20) == pytest.approx(5e-7) and fn["lr_at"](25, 1e-5, 20) == 1e-5
    base = tmp_path / "c.jsonl"
    _corpus(str(base), 40)
    rows, info = fn["load_rows_file_order"](str(base), 40, shuffle_seed=None)
    assert info["row_order"] == "file" and len(fn["rows_for_step"](rows, 3, S._TwinPlan(), 4)) == 4
    b = SB.Bundle(manifest={"recipe": S.PUBLIC_RECIPE, "t": 7, "h_steps": 25, "r": 3, "seat": 1,
                            "role": "contributor", "miner": "0x" + "ab" * 20}, theta={}, state={})
    cfg = dict(S.seat_config({}), config_dir="CFG", pack_dir="PACKS")
    argv = S.runner_argv(cfg, b, data="D.jsonl", data_sha="ab" * 32, n_rows=8100, out_dir="OUT", resume_from="H.pt")
    path0, mods0 = list(sys.path), set(sys.modules)     # the runner puts glm-node dirs on sys.path: undo it after
    try:
        import importlib.util
        spec = importlib.util.spec_from_file_location("sr_seat_runner_parse_check", S.DEFAULT_RUNNER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        a = mod.build_parser().parse_args(argv)
        assert (a.mode, a.expert_targets, a.steps_limit, a.ckpt_every, a.resume_from) == ("twin", "none", 32, 0,
                                                                                           "H.pt")
        assert (a.nodes, a.row_order, a.rows_per_step, a.vram_cap, a.config_dir) == (2, "file", 18, 6.5, "CFG")
        assert callable(mod.load_step_ckpt) and callable(mod.main)    # the seat replaces / calls these
    finally:
        sys.path[:] = path0
        for k in set(sys.modules) - mods0:
            del sys.modules[k]


# ------------------------------------------------------------------------------------------------ one seat
def _bundle(tmp, recipe, theta, raw_fp, t=0, state=None, rows=None):
    spec = SR.param_spec_of(theta)
    st = state or SR.fresh_state(spec)
    rows = rows if rows is not None else list(range(3, 3 + 2 * recipe["rows_per_step"]))
    b = SB.make_bundle(r=1, seat=0, role="contributor", miner="0x" + "cd" * 20, holder="0x" + "cd" * 20,
                       theta=theta, state=st, rows=rows, h_steps=2, rows_per_step=recipe["rows_per_step"],
                       recipe=recipe, det_fingerprint=raw_fp)
    bd = os.path.join(str(tmp), "bundle_t%d" % t)
    SB.write_bundle(bd, b)
    return b, bd


def test_one_seat_on_the_fake_runner_writes_the_artefact_and_refuses_what_it_must(tmp_path):
    recipe, cfg_env = _setup(tmp_path)
    env = _env(cfg_env)
    theta, _rj, _ = _theta0(tmp_path, recipe, env)
    assert sorted(theta) == ["p0000", "p0001"] and theta["p0000"].shape == (4, 8)
    raw = _fp(SMI_5090, env)
    b, bd = _bundle(tmp_path, recipe, theta, raw)
    od = str(tmp_path / "seat")
    r = _seat(["run", "--box", "5090", "--bundle", bd, "--out-dir", od], env)
    assert r.returncode == 0, r.stdout + r.stderr
    out = SA.load_seat_output(S.output_path(od, b))
    assert out.meta["bundle_id"] == b.bundle_id and out.meta["leaf_sha"] == SR.leaf_sha(out.leaf)
    assert int(out.state_after["t"]) == 2 and out.meta["binding"]["ok"] is True
    rec = json.load(open(os.path.join(od, "SEAT_RUN.json"), encoding="utf-8"))
    assert rec["result"] == "OK" and rec["optimizer_calls"] == 2
    # a continuing seat (t = 2, its own kept state): the start snapshot must be the bundle's, lr of step 3
    b2, bd2 = _bundle(tmp_path, recipe, {k: SR.bf16_to_fp32(SR.fp32_to_bf16(v)) for k, v in theta.items()}, raw,
                      t=2, state=out.state_after)
    r2 = _seat(["run", "--box", "5090", "--bundle", bd2, "--out-dir", str(tmp_path / "seat2")], env)
    assert r2.returncode == 0, r2.stdout + r2.stderr
    out2 = SA.load_seat_output(S.output_path(str(tmp_path / "seat2"), b2))
    assert int(out2.state_after["t"]) == 4
    # the same seat twice is bit-identical (what a replica re-derives)
    r3 = _seat(["run", "--box", "5090", "--bundle", bd, "--out-dir", str(tmp_path / "seat3")], env)
    assert r3.returncode == 0
    assert SA.load_seat_output(S.output_path(str(tmp_path / "seat3"), b)).meta["leaf_sha"] == out.meta["leaf_sha"]
    # refusals: another box class, a card below the budget, a wrong base corpus, no configuration
    r = _seat(["run", "--box", "4060", "--bundle", bd, "--out-dir", str(tmp_path / "x1")], dict(env, **{S.TEST_SMI_ENV:
                                                                                                         "NVIDIA GeForce RTX 4060|581.57|31.84"}))
    assert r.returncode == S.EXIT_REFUSED and "fingerprint_differs" in r.stdout
    r = _seat(["run", "--box", "5090", "--bundle", bd, "--out-dir", str(tmp_path / "x2")],
              dict(env, **{S.TEST_SMI_ENV: "NVIDIA GeForce RTX 5090|581.57|12.0"}))
    assert r.returncode != 0 and "REFUSED: VRAM" in r.stdout + r.stderr
    with open(cfg_env["NEURAHASH_SEAT_BASE_DATA"], "a", encoding="utf-8") as f:
        f.write("\n")
    r = _seat(["run", "--box", "5090", "--bundle", bd, "--out-dir", str(tmp_path / "x3")], env)
    assert r.returncode != 0 and "base_corpus_sha" in r.stdout + r.stderr
    r = _seat(["run", "--box", "5090", "--bundle", bd, "--out-dir", str(tmp_path / "x4")],
              _env({"NEURAHASH_SEAT_RUNNER": FAKE_RUNNER}))
    assert r.returncode != 0 and "seat not configured" in r.stdout + r.stderr
    for d in ("x1", "x2", "x3", "x4"):
        assert not os.path.exists(S.output_path(str(tmp_path / d), b))


def test_the_resume_loader_installs_through_the_optimizer_and_checks_the_header(tmp_path):
    import torch
    theta = {"p0000": np.arange(6, dtype=np.float32).reshape(2, 3) / 8}
    m = {"p0000": np.full((2, 3), 0.5, np.float32)}
    v = {"p0000": np.full((2, 3), 0.25, np.float32)}
    job = {"mode": "run", "names": ["p0000"], "fresh": False, "t": 4, "h_steps": 1, "rows_per_step": 2,
           "expert_targets": "none", "bundle_id": "ab" * 32}
    hdr = str(tmp_path / "h.pt")
    CH.write_header(hdr, job, torch)
    p = torch.nn.Parameter(torch.zeros(2, 3))
    opt = torch.optim.AdamW([p], lr=1e-3)
    hooks = CH.SeatHooks(job, theta, {"m": m, "v": v}, torch, log=lambda msg: None)
    hooks.install()
    try:
        got = CH.resume_loader(job, torch)(hdr, {}, opt, lambda msg: None, expert_targets="none")
        assert got == (4, 8, 8, {}) and hooks.installed == {"installed": 1, "state": "kept", "t": 4}
        assert np.array_equal(p.detach().numpy(), theta["p0000"])
        st = opt.state[p]
        assert float(st["step"]) == 4.0 and np.array_equal(st["exp_avg"].numpy(), m["p0000"])
        p.grad = torch.ones(2, 3)
        opt.step()                                                    # the hook snapshots before call 1 and after H
        assert set(hooks.snaps) == {"start", "end"} and hooks.snaps["start"]["step"] == [4.0]
        assert hooks.snaps["end"]["step"] == [5.0]
        with pytest.raises(RuntimeError):
            CH.resume_loader(job, torch)(hdr, {}, opt, lambda msg: None, expert_targets="gate_up")
    finally:
        hooks.restore()
    assert torch.optim.AdamW.step is not None and torch.optim.AdamW.load_state_dict.__name__ == "load_state_dict"
    torch.save({"step": 4, "expert_targets": "none"}, hdr)            # not a seat header
    with pytest.raises(RuntimeError):
        CH.resume_loader(job, torch)(hdr, {}, opt, lambda msg: None)
    snaps = {"start": CH.snapshot(opt), "end": CH.snapshot(opt)}
    CH.save_snaps(str(tmp_path / "s"), snaps, {"x": 1})
    back, meta = CH.load_snaps(str(tmp_path / "s"))
    assert meta == {"x": 1} and np.array_equal(back["end"]["v"][0], snaps["end"]["v"][0])


def test_the_runner_process_is_laid_out_like_glm_node(tmp_path):
    env = S.child_env(dict(S.seat_config({}), config_dir="CFG", shard_dir="SH", pack_dir="PK"), S.PUBLIC_RECIPE,
                      {"NEURAHASH_CONTENT_TOKEN": "x", "NEURAHASH_ST_READ_THREADS": "8", "PYTHONPATH": "p",
                       "NEURAHASH_SEAT_PACK_DIR": "y", "PATH": "z"})
    assert "NEURAHASH_CONTENT_TOKEN" not in env and "PYTHONPATH" not in env and "NEURAHASH_SEAT_PACK_DIR" not in env
    assert (env["NEURAHASH_SD_CONFIG_DIR"], env["NEURAHASH_SD_SHARD_DIR"], env["NEURAHASH_SD_LAYER_PACK_DIR"]) ==         ("CFG", "SH", "PK")
    assert env["NEURAHASH_ST_READ_THREADS"] == "8" and env["NEURAHASH_VRAM_CAP_GB"] == "6.5" and env["PATH"] == "z"
    assert S.seat_config({"NEURAHASH_SEAT_CONFIG_DIR": "C"})["shard_dir"] == "C"


# ------------------------------------------------------------------------------------------------ end to end
def test_two_seat_miners_and_three_validators_reach_a_good_verdict_through_the_public_seat(tmp_path):
    """genesis (non-fixture: theta0 + setup + recipe from the seat itself), then 2 miners (--trainer gpu, i.e.
    sr_net.gpu_seat launching tools/sr_seat.py on the fake runner) + 3 validators as OS processes on a dir: relay.
    The validators accept the seats' leaves, every node holds the same 2 records, and `verdict` says GOOD."""
    recipe, cfg_env = _setup(tmp_path)
    env = _env(cfg_env)
    _theta, rj, th0 = _theta0(tmp_path, recipe, env)
    setup = str(tmp_path / "setup.json")
    for box, smi in (("5090", SMI_5090), ("4060", SMI_4060)):
        r = _seat(["setup", "--box", box, "--out", setup], dict(env, **{S.TEST_SMI_ENV: smi}))
        assert r.returncode == 0, r.stdout + r.stderr
    cli = os.path.join(ROOT, "tools", "sr_miner.py")
    man = str(tmp_path / "manifest.json")
    g = subprocess.run([PY, cli, "genesis", "--out", man, "--campaign", "seat-e2e", "--run-tag", "seat-e2e-1",
                        "--miners", "miner-5090=5090,miner-4060=4060", "--theta0", th0, "--setup-json", setup,
                        "--recipe-json", rj, "--h-steps", "2", "--d-commit", "300", "--d-close", "600",
                        "--grace", "5", "--close-wait", "20"],
                       env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=300)
    assert g.returncode == 0, g.stdout + g.stderr
    sha = [ln.split()[1] for ln in g.stdout.split("\n") if ln.startswith("MANIFEST_SHA ")][0]
    relay = "dir:" + str(tmp_path / "relay")
    common = ["--manifest", man, "--manifest-sha", sha, "--relay", relay, "--theta0", th0, "--poll", "0.3",
              "--max-round", "2"]
    jobs = [("miner", "miner-5090", ["--trainer", "gpu", "--box", "5090"], SMI_5090),
            ("miner", "miner-4060", ["--trainer", "gpu", "--box", "4060"], SMI_4060)] + \
           [("validator", "validator-%d" % i, [], SMI_5090) for i in range(3)]
    procs, dirs, logs = [], [], []
    try:
        for role, label, extra, smi in jobs:
            wd = str(tmp_path / label)
            lf = open(str(tmp_path / (label + ".out")), "w", encoding="utf-8")
            logs.append(lf)
            dirs.append(wd)
            procs.append(subprocess.Popen([PY, cli, role, "--test-key", label, "--workdir", wd] + common + extra,
                                          env=dict(env, **{S.TEST_SMI_ENV: smi}), stdout=lf,
                                          stderr=subprocess.STDOUT))
        for p in procs:
            p.wait(600)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()                                    # only processes this test started
        for lf in logs:
            lf.close()
    outs = [open(str(tmp_path / (label + ".out")), encoding="utf-8").read() for _r, label, _e, _s in jobs]
    assert all(p.returncode == 0 for p in procs), outs
    seats = [os.path.join(dp, f) for d in dirs[:2] for dp, _dn, fs in os.walk(d) for f in fs if f == "SEAT_RUN.json"]
    assert len(seats) >= 2 and all(json.load(open(s, encoding="utf-8"))["result"] == "OK" for s in seats)
    v = subprocess.run([PY, cli, "verdict", "--rounds", "2", "--min-commits", "1"] + dirs, env=env,
                       capture_output=True, encoding="utf-8", errors="replace", timeout=120)
    assert v.returncode == 0 and "SR_NET_VERDICT GOOD 5 nodes, 2 identical records" in v.stdout, v.stdout


# ---------------------------------------------------------------- the runner never outlives the seat (12-06 GPU check)
# Found on the 5090: the RAM-floor guard's os._exit(86) ended only the seat wrapper; the runner (a separate process)
# kept training with ~10 GiB of RAM and its VRAM, and the miner's retry then refused on RAM. A miner's timeout kill of
# the wrapper orphaned it the same way.

_PARENT_SRC = r'''
import os, subprocess, sys, time
sys.path.insert(0, sys.argv[1])
import sr_seat as S
child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"],
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
mode = sys.argv[2]
if mode == "bind":
    S._LIVE_CHILDREN.append(child)
    print("BOUND", S._bind_child_to_this_process(child), flush=True)
    print("CHILD", child.pid, flush=True)
    os._exit(7)
elif mode == "floor":
    S._LIVE_CHILDREN.append(child)
    print("CHILD", child.pid, flush=True)
    S.start_ram_watchdog(1.0, sys.argv[3], ram_fn=lambda: 0.5, period=0.1)
    time.sleep(60)
'''


def _pid_alive(pid):
    if os.name == "nt":
        out = subprocess.run(["tasklist", "/FI", "PID eq %d" % pid, "/NH"], capture_output=True, encoding="utf-8",
                             errors="replace", creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0)).stdout
        return str(pid) in out
    try:
        os.kill(pid, 0)
        return True
    except OSError:
        return False


def _run_parent(tmp_path, mode):
    src = tmp_path / "parent.py"
    src.write_text(_PARENT_SRC, encoding="utf-8")
    tools = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
    r = subprocess.run([sys.executable, str(src), tools, mode, str(tmp_path / "floors.log")], capture_output=True,
                       encoding="utf-8", errors="replace", timeout=120)
    pid = int([ln.split()[1] for ln in r.stdout.splitlines() if ln.startswith("CHILD ")][0])
    return r, pid


def _wait_dead(pid, s=15.0):
    t = time.time()
    while time.time() - t < s:
        if not _pid_alive(pid):
            return True
        time.sleep(0.25)
    return False


@pytest.mark.skipif(os.name != "nt", reason="job objects are Windows")
def test_runner_dies_when_the_seat_process_exits_abruptly(tmp_path):
    r, pid = _run_parent(tmp_path, "bind")
    try:
        assert "BOUND True" in r.stdout, r.stdout + r.stderr
        assert r.returncode == 7
        assert _wait_dead(pid), "runner outlived its seat process"
    finally:
        if _pid_alive(pid):
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)


def test_floor_breach_kills_the_runner_then_exits_86(tmp_path):
    r, pid = _run_parent(tmp_path, "floor")
    try:
        assert r.returncode == 86, r.stdout + r.stderr
        assert "FLOOR KILL" in (tmp_path / "floors.log").read_text(encoding="utf-8")
        assert _wait_dead(pid), "floor kill left the runner alive"
    finally:
        if _pid_alive(pid):
            if os.name == "nt":
                subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
            else:
                os.kill(pid, 9)


def test_run_child_registers_binds_and_unregisters(tmp_path):
    import sr_seat as S
    seen = {}

    class P:
        pid, returncode = 4242, 0

        def wait(self, timeout=None):
            seen["registered"] = self in S._LIVE_CHILDREN
            return 0

    def popen(argv, **kw):
        seen["argv"] = argv
        return P()

    job = {"snaps_out": str(tmp_path / "none")}
    code, snaps, meta = S.run_child(job, str(tmp_path / "j.json"), str(tmp_path / "l.out"), {}, popen=popen,
                                    bind=lambda p: seen.setdefault("bound", p.pid))
    assert (code, snaps, meta) == (0, {}, {})
    assert seen["registered"] and seen["bound"] == 4242
    assert not S._LIVE_CHILDREN


def test_genesis_without_recipe_json_uses_the_public_recipe(tmp_path):
    """3.10.1: `sr_miner genesis` with no --recipe-json writes the PUBLIC recipe (the public corpus a fresh glm-node
    install has), byte-for-byte what `sr_seat.py recipe` writes. 3.10.0 defaulted to the private E0 replay corpus,
    so a public campaign made without --recipe-json named a corpus no public miner has."""
    recipe, cfg_env = _setup(tmp_path)
    env = _env(cfg_env)
    _theta, _rj, th0 = _theta0(tmp_path, recipe, env)
    setup = str(tmp_path / "setup.json")
    for box, smi in (("5090", SMI_5090), ("4060", SMI_4060)):
        r = _seat(["setup", "--box", box, "--out", setup], dict(env, **{S.TEST_SMI_ENV: smi}))
        assert r.returncode == 0, r.stdout + r.stderr
    pub = str(tmp_path / "public_recipe.json")
    r = _seat(["recipe", "--out", pub], env)
    assert r.returncode == 0, r.stdout + r.stderr
    man = str(tmp_path / "manifest.json")
    g = subprocess.run([PY, os.path.join(ROOT, "tools", "sr_miner.py"), "genesis", "--out", man, "--campaign", "dflt",
                        "--run-tag", "dflt-1", "--miners", "a=5090,b=5090,c=5090,d=4060,e=4060,f=4060",
                        "--theta0", th0, "--setup-json", setup, "--h-steps", "2"],
                       env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=300)
    assert g.returncode == 0, g.stdout + g.stderr
    got = json.load(open(man, encoding="ascii"))["recipe"]
    assert got == S.PUBLIC_RECIPE == json.load(open(pub, encoding="utf-8"))
    assert got["base_corpus"] == S.PUBLIC_CORPUS["name"] and got["base_corpus_sha"] == S.PUBLIC_CORPUS["sha256"]
    assert got["base_corpus"] != SB.E0_RECIPE["base_corpus"]
    assert (got["micro_batch"], got["max_tokens_per_pass"]) == (18, 1620)      # 3.11.0: the new campaign recipe


# ------------------------------------------------------------------------------------------------ 3.10.2: miner -> seat
_MINER_SRC = r'''
import os, subprocess, sys
sys.path.insert(0, sys.argv[1])
from sr_net import gpu_seat as GS, procbind as PB
mode, pidfile = sys.argv[2], sys.argv[3]
child = [sys.executable, "-c", "import os, time; open(%r, 'w').write(str(os.getpid())); time.sleep(300)" % pidfile]
if mode == "bound":                               # what the miner does since 3.10.2 (SeatRunnerTrainer's default spawn)
    PB.run_bound(child, timeout=600, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
else:                                              # 3.10.1 and earlier: subprocess.run, nothing ties the child to us
    subprocess.run(child, timeout=600, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
'''


def _miner_then_kill(tmp_path, mode):
    src = tmp_path / ("miner_%s.py" % mode)
    src.write_text(_MINER_SRC, encoding="utf-8")
    pidfile = tmp_path / ("seat_%s.pid" % mode)
    tools = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools")
    m = subprocess.Popen([sys.executable, str(src), tools, mode, str(pidfile)],
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    t = time.time()
    while not (pidfile.exists() and pidfile.read_text().strip()) and time.time() - t < 60:
        time.sleep(0.2)
    pid = int(pidfile.read_text().strip())
    subprocess.run(["taskkill", "/PID", str(m.pid), "/F"], capture_output=True)   # the miner is stopped from outside
    m.wait(timeout=30)
    return pid


@pytest.mark.skipif(os.name != "nt", reason="job objects are Windows")
def test_a_stopped_miner_takes_its_seat_with_it(tmp_path):
    """3.10.2 regression (12-07, campaign F): stopping a miner left its tools/sr_seat.py child and that seat's GLM
    runner running (~17 GB of VRAM on the 5090). The miner now launches the seat through procbind.run_bound."""
    pid = _miner_then_kill(tmp_path, "bound")
    try:
        assert _wait_dead(pid), "the seat outlived its stopped miner"
    finally:
        if _pid_alive(pid):
            subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)


@pytest.mark.skipif(os.name != "nt", reason="job objects are Windows")
def test_positive_control_the_old_unbound_launch_leaves_the_seat_running(tmp_path):
    """The control: the 3.10.1 launch (plain subprocess.run) DOES leave the child alive, so the test above can fail."""
    pid = _miner_then_kill(tmp_path, "unbound")
    try:
        assert not _wait_dead(pid, s=3.0), "control broken: an unbound child died with its parent"
    finally:
        subprocess.run(["taskkill", "/PID", str(pid), "/F"], capture_output=True)
        assert _wait_dead(pid)


def test_the_miner_launches_its_seat_bound():
    from sr_net import gpu_seat as GS, procbind as PB
    t = GS.SeatRunnerTrainer("5090", dict(SB.E0_RECIPE), "fp", "wd")
    assert t.spawn is PB.run_bound
    assert S._bind_child_to_this_process.__module__ == "sr_seat"          # the seat still binds its runner, via PB


def test_run_bound_timeout_kills_the_child_and_raises(tmp_path):
    from sr_net import procbind as PB
    pidfile = tmp_path / "t.pid"
    child = [sys.executable, "-c", "import os, time; open(%r, 'w').write(str(os.getpid())); time.sleep(300)"
             % str(pidfile)]
    with pytest.raises(subprocess.TimeoutExpired):
        PB.run_bound(child, timeout=5, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    assert _wait_dead(int(pidfile.read_text().strip()))
    assert PB.run_bound([sys.executable, "-c", "raise SystemExit(3)"]).returncode == 3


# ------------------------------------------------------------------------------------------------ 3.10.2: residency
def test_residency_unset_is_the_recipe_and_unchanged():
    rc = dict(S.PUBLIC_RECIPE)
    r = S.residency(S.seat_config({}), rc, 31.84)
    assert r == {"pin_layers": rc["pin_layers"], "vram_cap_gb": float(rc["vram_cap_gb"]), "override": False,
                 "why": None}


def test_residency_override_on_a_big_card_and_its_refusals():
    rc = dict(S.PUBLIC_RECIPE)
    cfg = S.seat_config({"NEURAHASH_SEAT_PIN_LAYERS": "8", "NEURAHASH_SEAT_VRAM_CAP_GB": "16"})
    assert (cfg["pin_layers"], cfg["vram_cap_gb"]) == (8, 16.0)
    ok = S.residency(cfg, rc, 31.84)                                     # 5090: 31.84 - 16 >= the owner's 8 GiB
    assert ok == {"pin_layers": 8, "vram_cap_gb": 16.0, "override": True, "why": None}
    tight = S.residency(S.seat_config({"NEURAHASH_SEAT_PIN_LAYERS": "8", "NEURAHASH_SEAT_VRAM_CAP_GB": "12"}), rc,
                        31.84)
    assert tight["why"] and "needs a VRAM cap of at least 15.40" in tight["why"]   # 3.11.0: mb18 base 6.4 GiB
    owner = S.residency(S.seat_config({"NEURAHASH_SEAT_PIN_LAYERS": "12", "NEURAHASH_SEAT_VRAM_CAP_GB": "26"}), rc,
                        31.84)
    assert owner["why"] and owner["why"] == S.vram_refusal(31.84, 26.0)   # would breach the owner's VRAM share
    small = S.residency(S.seat_config({"NEURAHASH_SEAT_PIN_LAYERS": "1", "NEURAHASH_SEAT_VRAM_CAP_GB": "7.2"}), rc,
                        7.996)
    assert small["why"]                                                  # 8 GB class: above its standing cap
    assert S.residency(S.seat_config({"NEURAHASH_SEAT_PIN_LAYERS": "47"}), rc, 31.84)["why"]


def test_runner_argv_carries_this_pcs_residency_and_nothing_else_changes(tmp_path):
    rc = dict(S.PUBLIC_RECIPE)
    man = {"recipe": rc, "t": 0, "h_steps": 2, "r": 1, "seat": 1, "role": "contributor", "miner": "0x" + "a" * 40}

    class B:
        manifest = man
    cfg = dict(S.seat_config({}), config_dir="C", pack_dir="P")
    base = S.runner_argv(cfg, B, data="d", data_sha="s", n_rows=10, out_dir="o")
    over = S.runner_argv(cfg, B, data="d", data_sha="s", n_rows=10, out_dir="o", pin_layers=8, vram_cap_gb=16.0)
    assert base[base.index("--pin-layers") + 1] == str(rc["pin_layers"])
    assert over[over.index("--pin-layers") + 1] == "8" and over[over.index("--vram-cap") + 1] == "16.0"
    strip = lambda a: [x for i, x in enumerate(a) if a[i - 1] not in ("--pin-layers", "--vram-cap")]
    assert strip(base) == strip(over)                                    # every other flag is the recipe's
    env = S.child_env(cfg, dict(rc, vram_cap_gb=16.0, pin_layers=8), {})
    assert env["NEURAHASH_VRAM_CAP_GB"] == "16.0"
