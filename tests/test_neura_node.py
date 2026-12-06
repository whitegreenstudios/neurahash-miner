"""All-in-one node (tools/neura_node.py + the sr_net rotating closer / self-vote exclusion): CPU only, fakes.

Covers: the plan (GPU primary, CPU full fallback, light on small PCs; Intel strict-scalar gate; agreement gate);
GPU time-slicing (scheduler, lease, supervisor preemption); N in-process all-in-one nodes with NO fixed closer; the
closer killed mid-round (hand-over, deterministic outcome) and before the header (closer-absent VOID); a node never
votes on a round its own miner contributes to; flag-off byte identity against the f23ee97 sr_net; the KAT GO line;
and N separate OS processes of neura_node.py reaching identical chains.
"""
import importlib.util
import json
import os
import subprocess
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE, os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("NEURAHASH_SHARED_ROUND", "shadow")

from neura_l1 import shared_round as SR  # noqa: E402
import _shared_round_fixture as F  # noqa: E402
import neura_node as NN  # noqa: E402
from sr_net import core as C  # noqa: E402
from sr_net.gpu_lease import GpuLease  # noqa: E402
from sr_net.miner import MinerNode  # noqa: E402
from sr_net.relay import FakeRelay, RelayError  # noqa: E402
from sr_net.validator import ValidatorNode  # noqa: E402
from test_sr_net import GPU_4060, GPU_5090, Clock, FixtureTrainer  # noqa: E402

GOOD_AGREE = {"gpu_class": "rtx5090", "events": [1030, 1049], "report": {"variants": {"node": {"summary": {
    "verdict": "GPU_AGREES", "flips": [], "compared": 20}}}}}


def prof(**kw):
    d = dict(ram_total_gib=64.0, ram_avail_gib=40.0, cores=24, cpu_vendor="intel", gpu_name="NVIDIA GeForce RTX 5090",
             gpu_total_gib=31.84)
    d.update(kw)
    return NN.Profile(**d)


# ============================================================================================ plan
def test_plan_5090_gpu_concurrent_leaves_the_owner_8_gib():
    pl = NN.plan(prof(), agreement=GOOD_AGREE, gpu_selfcheck_ok=True, cpu_repro_ok=True)
    m, v = pl["miner"], pl["validator"]
    assert m == {"device": "cuda", "vram_cap_gib": 6.4, "gpu_class": "rtx5090"}
    assert v["mode"] == "gpu-concurrent" and v["device"] == "cuda"
    assert 31.84 - (m["vram_cap_gib"] + v["vram_cap_gib"]) - NN.CUDA_CONTEXT_GIB >= NN.OWNER_VRAM_GIB - 1e-9


def test_plan_8gb_card_time_slices_at_the_standing_cap():
    rec = dict(GOOD_AGREE, gpu_class="rtx4060")
    pl = NN.plan(prof(gpu_name="NVIDIA GeForce RTX 4060", gpu_total_gib=8.0, ram_total_gib=32.0), agreement=rec,
                 gpu_selfcheck_ok=True, cpu_repro_ok=True)
    assert pl["miner"]["vram_cap_gib"] == 6.5
    assert pl["validator"]["mode"] == "gpu-timeslice" and pl["validator"]["vram_cap_gib"] == 6.5


def test_plan_falls_back_cpu_full_then_light_with_reasons():
    pl = NN.plan(prof(), agreement=None, cpu_repro_ok=True)                       # no agreement record -> CPU full
    assert pl["validator"]["mode"] == "cpu-full" and pl["validator"]["cpu_repro"] == "strict-scalar"
    assert any("no agreement record" in r for r in pl["reasons"])
    amd = NN.plan(prof(cpu_vendor="amd"), agreement=None, cpu_repro_ok=None)      # AMD: tolerance rule, no gate
    assert amd["validator"]["mode"] == "cpu-full" and amd["validator"]["cpu_repro"] == "off"
    small = NN.plan(prof(ram_total_gib=8.0, ram_avail_gib=3.0), agreement=None, cpu_repro_ok=True)
    assert small["validator"]["mode"] == "light" and small["validator"]["device"] == "cpu"
    light = NN.plan(prof(), agreement=GOOD_AGREE, gpu_selfcheck_ok=True, cpu_repro_ok=True, want="light")
    assert light["validator"]["mode"] == "light"
    nogpu = NN.plan(prof(gpu_name="", gpu_total_gib=0.0), cpu_repro_ok=True)
    assert nogpu["miner"] is None and nogpu["validator"]["mode"] == "cpu-full"


def test_intel_self_check_mismatch_refuses_full_cpu():
    pl = NN.plan(prof(), agreement=None, cpu_repro_ok=False)
    assert pl["validator"]["mode"] == "light"
    assert any("strict-scalar self-check FAILED" in r for r in pl["reasons"])
    pl2 = NN.plan(prof(), agreement=None, cpu_repro_ok=None)                      # never run = not passed
    assert pl2["validator"]["mode"] == "light"


def test_gpu_validator_is_gated_on_the_agreement_record_and_the_gpu_self_check():
    bad = json.loads(json.dumps(GOOD_AGREE))
    bad["report"]["variants"]["node"]["summary"].update(verdict="GPU_DISAGREES", flips=[1033])
    for rec, sc in ((bad, True), (dict(GOOD_AGREE, gpu_class="rtx4060"), True), (dict(GOOD_AGREE, revoked="x"), True),
                    (GOOD_AGREE, False), (GOOD_AGREE, None)):
        pl = NN.plan(prof(), agreement=rec, gpu_selfcheck_ok=sc, cpu_repro_ok=True)
        assert pl["validator"]["mode"] == "cpu-full", (rec, sc, pl["reasons"])
    assert NN.agreement_ok(GOOD_AGREE, "rtx5090")[0]
    assert NN.gpu_class_of("NVIDIA GeForce RTX 4060 Laptop GPU") == "rtx4060laptopgpu"
    assert NN.parse_smi("NVIDIA GeForce RTX 5090, 32607\r\n") == ("NVIDIA GeForce RTX 5090", 32607 / 1024.0)


def test_revoking_a_gpu_class_sends_its_nodes_back_to_cpu(tmp_path):
    d = str(tmp_path)
    with open(os.path.join(d, "rtx5090.json"), "w", encoding="utf-8") as f:
        json.dump(GOOD_AGREE, f)
    assert NN.agreement_ok(NN.load_agreement(d, "rtx5090"), "rtx5090")[0]
    NN.revoke_agreement(d, "rtx5090", "event 1041: GPU commit vs CPU reject")
    ok, why = NN.agreement_ok(NN.load_agreement(d, "rtx5090"), "rtx5090")
    assert not ok and "revoked" in why


# ============================================================================================ GPU sharing
def test_gpu_scheduler_table():
    s = NN.GpuScheduler("gpu-timeslice", min_window_s=60)
    assert s.decide(miner_stage="train", miner_wants=False, running=True) == "stop"
    assert s.decide(miner_stage="start", miner_wants=False, running=False) == "wait"
    assert s.decide(miner_stage="reveal", miner_wants=True, running=True) == "stop"
    assert s.decide(miner_stage="done", miner_wants=False, running=False) == "start"
    assert s.decide(miner_stage="done", miner_wants=False, running=False, next_seat_in_s=10) == "wait"
    assert s.decide(miner_stage=None, miner_wants=False, running=True) == "keep"
    for mode in ("gpu-concurrent", "cpu-full", "light"):
        assert NN.GpuScheduler(mode).decide(miner_stage="train", miner_wants=True, running=True) == "keep"
    with pytest.raises(ValueError):
        NN.GpuScheduler("both")


def test_gpu_lease_miner_always_wins(tmp_path):
    t = [0.0]
    alive = {111}
    lease = GpuLease(str(tmp_path), clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s),
                     pid_alive=lambda pid: pid in alive)
    assert lease.validator_take(pid=111) and lease.validator_holds()
    released = []

    def sleep(s):                                       # the supervisor releases while the miner waits
        t[0] += s
        if t[0] >= 10 and not released:
            lease.validator_release()
            released.append(t[0])
    lease.sleep = sleep
    lease.miner_enter(wait_s=100, poll_s=2, log=lambda m: None)
    assert released and lease.miner_wants() and not lease.validator_holds()
    assert not lease.validator_take(pid=111)            # never while the miner holds the card
    lease.miner_exit()
    assert lease.validator_take(pid=111)
    alive.clear()                                       # the validator died without releasing
    t[0] += 10_000                                      # ... and its lease went stale
    assert not lease.validator_holds()
    lease.validator_take(pid=222)
    with pytest.raises(RuntimeError):
        GpuLease(str(tmp_path), clock=lambda: t[0], sleep=lambda s: t.__setitem__(0, t[0] + s),
                 pid_alive=lambda pid: True).miner_enter(wait_s=5, poll_s=1, log=lambda m: None)


class FakeProc:
    n = 0

    def __init__(self, sp, rc_after=None):
        FakeProc.n += 1
        self.pid, self.sp, self.rc, self.terminated = 1000 + FakeProc.n, sp, None, False
        self.left = rc_after

    def poll(self):
        if self.left is not None:
            self.left -= 1
            if self.left <= 0 and self.rc is None:
                self.rc = 0
        return self.rc

    def terminate(self):
        self.terminated, self.rc = True, 1

    def kill(self):
        self.rc = -9

    def wait(self, t=None):
        return self.rc


def test_supervisor_preempts_the_gpu_validator_for_the_miner_and_restarts_crashes(tmp_path):
    lease = GpuLease(str(tmp_path / "lease"), pid_alive=lambda pid: True)
    specs = [NN.ChildSpec("round", ["r"], {}), NN.ChildSpec("miner", ["m"], {}, gpu=True, below_normal=False),
             NN.ChildSpec("attester", ["a"], {}, gpu=True, required=False)]
    stage = {"s": "done"}
    procs = []

    def spawn(sp):
        procs.append(FakeProc(sp))
        return procs[-1]
    t = [0.0]
    sup = NN.Supervisor(specs, mode="gpu-timeslice", spawn=spawn, miner_stage=lambda: stage["s"], lease=lease,
                        clock=lambda: t[0], log=lambda m: None, backoff_s=5)
    assert sup.tick() and set(sup.procs) == {"round", "miner", "attester"} and lease.validator_holds()
    stage["s"] = "train"                                # the miner's seat starts: the validator must leave at once
    assert sup.tick() and "attester" not in sup.procs and sup.preempted == 1 and not lease.validator_holds()
    assert sup.tick() and "attester" not in sup.procs   # stays out while the miner trains
    stage["s"] = "reveal"
    assert sup.tick() and "attester" in sup.procs
    sup.procs["round"].rc = 3                           # a crash -> restart after the backoff, never before
    sup.tick()
    assert "round" not in sup.procs
    t[0] += 6
    sup.tick()
    assert "round" in sup.procs and sup.restarts["round"] == 1
    for n in ("round", "miner"):                        # the required children finish -> the node ends
        sup.procs[n].rc = 0
    assert sup.tick() is False and "attester" not in sup.procs


def test_build_children_cpu_children_never_see_the_gpu_and_the_s1_child_never_publishes(tmp_path):
    args = tmp_path / "att.json"
    args.write_text(json.dumps(["--campaign", "ab" * 8, "--key-file", "k", "--out", "o", "--probe-full-pool"]))
    a = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--workdir",
                       str(tmp_path / "w"), "--index", "2", "--attester-args", str(args)])
    gpu = NN.plan(prof(), agreement=GOOD_AGREE, gpu_selfcheck_ok=True, cpu_repro_ok=True)
    sp = {s.name: s for s in NN.build_children(gpu, a, base_env={"CUDA_VISIBLE_DEVICES": "0"})}
    assert sp["round"].env["CUDA_VISIBLE_DEVICES"] == "-1" and "validator-2" in sp["round"].argv
    assert "CUDA_VISIBLE_DEVICES" not in sp["miner"].env and "node-2" in sp["miner"].argv
    att = sp["attester"].argv
    assert "gpu-validator-child" in att and "--no-publish" in att and att[att.index("--vram-cap-gib") + 1] == \
        str(gpu["validator"]["vram_cap_gib"])
    cpu = NN.plan(prof(), agreement=None, cpu_repro_ok=True)
    att = {s.name: s for s in NN.build_children(cpu, a, base_env={})}["attester"]
    assert att.env["CUDA_VISIBLE_DEVICES"] == "-1" and att.below_normal and "--no-publish" in att.argv
    assert att.argv[att.argv.index("--cpu-repro") + 1] == "strict-scalar"
    ts = NN.plan(prof(gpu_name="RTX 4060", gpu_total_gib=8.0), agreement=dict(GOOD_AGREE, gpu_class="rtx4060"),
                 gpu_selfcheck_ok=True, cpu_repro_ok=True)
    m = {s.name: s for s in NN.build_children(ts, a, base_env={})}["miner"].argv
    assert m[m.index("--gpu-lease") + 1] == os.path.join(str(tmp_path / "w"), "lease")


def test_cmd_run_refuses_on_kat_nogo_and_plans_light_on_an_intel_mismatch(tmp_path, capsys):
    a = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--workdir",
                       str(tmp_path / "w"), "--index", "0", "--tick", "0", "--allow-temp-workdir"])
    assert NN.cmd_run(a, spawn=lambda sp: FakeProc(sp, 1), profile=prof(),
                      selftests={"kat": lambda: (False, "SHARED_ROUND_SELFTEST NO-GO x")}) == 3
    rc = NN.cmd_run(a, spawn=lambda sp: FakeProc(sp, 1), profile=prof(),
                    selftests={"kat": lambda: (True, "SHARED_ROUND_SELFTEST GO x"),
                               "cpu": lambda m, t: (False, "[cpu-repro] SELFCHECK FAIL")})
    assert rc == 0
    pl = json.load(open(str(tmp_path / "w" / "plan.json"), encoding="utf-8"))
    assert pl["validator"]["mode"] == "light"


# ============================================================================================ in-process network
class AioNet:
    """N all-in-one nodes: node i = miner key i + validator key i, bound in the manifest (self-vote exclusion), with
    the rotating closer hand-over ON. The test only steps nodes and moves a fake clock."""

    def __init__(self, tmp, n=6, handover=(40, 300), bind=True, seed="aio-lane", campaign="aio-t",
                 revote=None, close_wait=30):
        self.tmp, self.clock, self.relay = str(tmp), Clock(), FakeRelay()
        self.theta0, _ = F.task().warm_start()
        self.maccts = [F.key(i) for i in range(n)]
        self.vaccts = [F.key(500 + i) for i in range(n)]
        self.ms = [a.address.lower() for a in self.maccts]
        self.vs = [a.address.lower() for a in self.vaccts]
        self.device = {m: (GPU_5090 if i % 2 == 0 else GPU_4060) for i, m in enumerate(self.ms)}
        classes = {m: F.gpu_class(g) for m, g in self.device.items()}
        fps = {F.gpu_class(g): F.fingerprint(g) for g in set(self.device.values())}
        prm = SR.make_params(param_spec=SR.param_spec_of(self.theta0), validators=[v.address for v in self.vaccts],
                             k=1, n_agg=0, d_commit=100, d_close=200, receipt_grace=10, h_steps=5, rows_per_step=8,
                             epoch_beacon="cd" * 32, band=dict(SR.KEPT_STATE_SCREEN_BAND), max_screen_seats=1)
        cfg = SR.make_config(campaign, SR.theta_root(self.theta0), self.ms, prm)
        self.manifest = C.make_manifest(
            campaign=campaign, run_tag="t-" + campaign, config=cfg, genesis_ref=F.FINAL_REF, anchor_seed=seed,
            classes=classes, fingerprints=fps, n_rows=len(F.task().rows), min_final_validators=3, close_wait_s=close_wait,
            closer_handover=({"handover_s": handover[0], "open_timeout_s": handover[1]} if handover else None),
            node_bindings=({v: [m] for v, m in zip(self.vs, self.ms)} if bind else None),
            revote=({"view_s": revote} if revote else None))
        self.pin = C.manifest_sha(self.manifest)
        self.trainers = {m: FixtureTrainer() for m in self.ms}
        self.miners, self.validators, self.dead = {}, {}, set()
        for i in range(n):
            self.start(i)

    def camp(self):
        return C.Campaign(self.manifest, self.pin)

    def start(self, i):
        m, v = self.ms[i], self.vs[i]
        self.miners[m] = MinerNode(self.camp(), self.maccts[i], self.relay, os.path.join(self.tmp, "m%d" % i),
                                   self.trainers[m], device=self.device[m], clock=self.clock, selftest=False,
                                   theta0=self.theta0)
        self.validators[v] = ValidatorNode(self.camp(), self.vaccts[i], self.relay, os.path.join(self.tmp, "v%d" % i),
                                           clock=self.clock, selftest=False, theta0=self.theta0)

    def node_of(self, addr):
        return self.vs.index(addr) if addr in self.vs else self.ms.index(addr)

    def kill(self, i):
        self.dead.add(i)

    def live(self):
        return [n for i in range(len(self.ms)) if i not in self.dead
                for n in (self.miners[self.ms[i]], self.validators[self.vs[i]])]

    def pass_once(self):
        for n in self.live():
            try:
                n.step()
            except RelayError:
                pass

    def run_to(self, r, max_passes=800, dt=7.0):
        for _ in range(max_passes):
            live = self.live()
            if all(n.tip["r"] >= r for n in live):
                return
            before = (self.relay.puts, tuple(n.tip["r"] for n in live))
            self.pass_once()
            if before == (self.relay.puts, tuple(n.tip["r"] for n in live)):
                self.clock.t += dt
        raise AssertionError("round %d not reached: %s" % (r, [n.status() for n in self.live()]))

    def same_chain(self):
        ns = self.live()
        assert len({tuple(SR.record_sha(x) for x in n.chain) for n in ns}) == 1, "nodes disagree"
        assert len({SR.theta_root(n.theta) for n in ns}) == 1
        return ns[0].chain

    def header(self, r):
        n = self.live()[0]
        return n.c.round(n.chain[r - 1])[1]

    def final_vote_signers(self, r):
        return {v for v in self.vs if self.relay_doc(v, "final", r) is not None}

    def relay_doc(self, who, kind, r):
        return self.live()[0].store.get_doc(who, kind, r)


def test_six_all_in_one_nodes_identical_records_with_a_rotating_closer_and_no_self_votes(tmp_path):
    net = AioNet(tmp_path / "a", n=6)
    net.run_to(6)
    chain = net.same_chain()
    closers = [net.camp().round(chain[r - 1])[1]["closer"] for r in range(1, 7)]
    assert len(set(closers)) >= 2, closers                         # no fixed closer: it moves with the beacon
    assert sum(1 for x in chain[1:] if x["status"] == "commit") >= 3
    for r in range(1, 7):
        excl = net.camp().excluded(chain[r - 1])
        roles = net.camp().round(chain[r - 1])[2]
        contrib = {m for m, (ro, _s) in roles.items() if ro == "contributor"}
        assert excl == {net.vs[net.ms.index(m)] for m in contrib} and len(excl) == 1
        for v in excl:                                             # SELF-VOTE EXCLUSION: never a vote by the node
            assert net.relay_doc(v, "final", r) is None, (r, v)
        assert len(net.final_vote_signers(r)) >= 3
    logs = "".join(open(os.path.join(net.tmp, "v%d" % i, "node.log"), encoding="ascii").read() for i in range(6))
    assert "ABSTAIN" in logs                                       # (with 5 eligible a round is often final before
                                                                   # the excluded validator reaches its vote)


def test_finality_rule_with_exclusion_counts_only_eligible_validators(tmp_path):
    net = AioNet(tmp_path / "f", n=6)
    camp, prev = net.camp(), net.camp().genesis
    excl = camp.excluded(prev)
    (bad,) = excl
    import hashlib
    sha = hashlib.sha256(b"x").hexdigest()
    votes = {v: C.sign_body(a, {"v": C.FINAL_TAG, "campaign": camp.name, "r": 1, "record_sha": sha,
                                "validator": v}, C.FINAL_DOMAIN) for v, a in zip(net.vs, net.vaccts)}
    others = [v for v in net.vs if v != bad]
    assert camp.is_final(sha, 1, [votes[v] for v in others[:3]], excluded=excl)        # 3 of 5 eligible
    assert not camp.is_final(sha, 1, [votes[bad]] + [votes[v] for v in others[:2]], excluded=excl)  # bad's vote void
    assert camp.is_final(sha, 1, [votes[bad]] + [votes[v] for v in others[:3]])         # (flag-off rule would count)
    assert not camp.is_final(sha, 1, [votes[bad]] + [votes[v] for v in others[:2]])     # 3 of 6: no strict majority


def _kill_closer_mid_round(tmp):
    """Run round 1 with 6 nodes; the moment round 2's closer of record has published its header (round open), the
    whole node (its validator AND its miner) dies. Returns (net, record of round 2, closer index)."""
    net = AioNet(tmp, n=6)
    net.run_to(1)
    hd = net.header(2)
    ci = net.node_of(hd["closer"])
    for _ in range(50):
        if net.relay_doc(hd["closer"], "header", 2) is not None:
            break
        net.pass_once()
    assert net.relay_doc(hd["closer"], "header", 2) is not None
    net.kill(ci)
    net.run_to(2)
    chain = net.same_chain()
    return net, chain[2], ci


def test_closer_killed_mid_round_the_next_closer_takes_over_deterministically(tmp_path):
    net, rec, ci = _kill_closer_mid_round(tmp_path / "k1")
    assert rec["status"] in ("commit", "void")
    hd = net.header(2)
    ranks = C.closer_ranks(hd)
    assert ranks[0] == net.vs[ci] and net.relay_doc(net.vs[ci], "close", 2) is None   # the dead closer never closed
    actors = [v for v in ranks[1:] if net.relay_doc(v, "close", 2) is not None]
    assert actors == [ranks[1]], actors                           # exactly the rank-1 validator took over
    body = net.relay_doc(ranks[1], "close", 2)["body"]
    assert SR._sha(SR.canonical(body)) == rec["close_sha"]
    net2, rec2, _ = _kill_closer_mid_round(tmp_path / "k2")       # the same scenario again: the same record bytes
    assert SR.record_sha(rec2) == SR.record_sha(rec)
    net.run_to(3)                                                 # and the campaign goes on without that node
    assert net.same_chain()[3]["r"] == 3


def test_closer_absent_before_the_header_voids_the_round_and_the_next_round_proceeds(tmp_path):
    net = AioNet(tmp_path / "abs", n=6)
    camp = net.camp()
    closer2 = SR.derive_closer(SR.derive_beacon(camp.name, 2, camp.anchor(2)), camp.validators)
    ci = net.vs.index(closer2)                                    # known from the anchor alone (beacon of round 2)
    v = net.validators[closer2]
    for _ in range(800):                                          # round 1, but the node dies the moment its
        if all(n.tip["r"] >= 1 for n in net.live()):              # validator adopted round 1 (before it can sign
            break                                                 # round 2's header)
        before = (net.relay.puts, tuple(n.tip["r"] for n in net.live()))
        for n in net.live():
            n.step()
            if ci not in net.dead and v.tip["r"] >= 1:
                net.kill(ci)
        if before == (net.relay.puts, tuple(n.tip["r"] for n in net.live())):
            net.clock.t += 7.0
    assert ci in net.dead and net.relay_doc(closer2, "header", 2) is None
    net.run_to(2)
    rec = net.same_chain()[2]
    hd = net.header(2)
    assert rec["status"] == "void" and rec["close_sha"] == SR._sha(SR.canonical(net.camp().absent_body(hd)))
    assert rec["theta_next_root"] == net.same_chain()[1]["theta_next_root"]
    assert net.relay_doc(C.closer_ranks(hd)[1], "absent", 2) is not None
    net.run_to(3)
    assert net.same_chain()[3]["r"] == 3


def test_handover_and_binding_manifest_rules(tmp_path):
    net = AioNet(tmp_path / "m", n=6)
    m = json.loads(json.dumps(net.manifest))
    m["closer_handover"]["handover_s"] = 0
    with pytest.raises(ValueError):
        C.check_manifest(m)
    m = json.loads(json.dumps(net.manifest))
    m["node_bindings"][net.vs[0]] = [net.ms[1]]                   # one miner bound to two validators
    with pytest.raises(ValueError):
        C.check_manifest(m)
    m = json.loads(json.dumps(net.manifest))
    m["min_final_validators"] = 6                                  # 6 validators - K 1 < 6: never final
    with pytest.raises(ValueError, match="never finalize"):
        C.check_manifest(m)
    hd = net.header(1)
    r = C.closer_ranks(hd)
    assert r[0] == hd["closer"] and sorted(r) == sorted(hd["validators"])


# ============================================================================================ flag-off identity
SCENARIO = r'''
import json, os, sys
sys.path[:0] = [sys.argv[1], sys.argv[2], sys.argv[3], os.path.join(sys.argv[3], "tools")]
os.environ["NEURAHASH_SHARED_ROUND"] = "shadow"
import sr_net                       # FIRST: the package under test is the one at sys.argv[1]
import sr_net.core, sr_net.miner, sr_net.validator, sr_net.relay, sr_net.tau, sr_net.gpu_seat
from test_sr_net import Net
from neura_l1 import shared_round as SR
assert os.path.dirname(sr_net.validator.__file__) == os.path.dirname(sr_net.__file__)
net = Net(sys.argv[4], n_miners=3)
net.run_to(3)
chain = net.same_chain()
names = {k: v["sha256"] for k, v in sorted(net.relay.names.items())}
print("SCENARIO " + json.dumps({"src": os.path.dirname(sr_net.__file__), "records": [SR.record_sha(x) for x in chain],
                                "manifest": net.pin, "names": names, "puts": net.relay.puts}, sort_keys=True))
'''


def test_flag_off_is_byte_identical_to_the_f23ee97_sr_net(tmp_path):
    old = tmp_path / "old_tools"
    old.mkdir()
    ls = subprocess.run(["git", "-C", ROOT, "ls-tree", "--name-only", "f23ee97", "tools/sr_net/"],
                        capture_output=True, encoding="utf-8")
    if ls.returncode != 0 or not ls.stdout.strip():
        pytest.skip("f23ee97 is not in this checkout")
    (old / "sr_net").mkdir()
    for path in ls.stdout.split():
        blob = subprocess.run(["git", "-C", ROOT, "show", "f23ee97:" + path], capture_output=True).stdout
        (old / "sr_net" / os.path.basename(path)).write_bytes(blob)
    script = tmp_path / "scenario.py"
    script.write_text(SCENARIO, encoding="utf-8")
    env = dict(os.environ, NEURAHASH_SHARED_ROUND="shadow", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
               PYTHONIOENCODING="utf-8")
    outs = {}
    for tag, tools in (("old", str(old)), ("new", os.path.join(ROOT, "tools"))):
        r = subprocess.run([sys.executable, str(script), tools, HERE, ROOT, str(tmp_path / ("run_" + tag))], env=env,
                           capture_output=True, encoding="utf-8", errors="replace", timeout=600)
        line = [ln for ln in r.stdout.split("\n") if ln.startswith("SCENARIO ")]
        assert r.returncode == 0 and line, r.stdout[-2000:] + r.stderr[-2000:]
        outs[tag] = json.loads(line[0][9:])
    assert outs["old"]["src"] != outs["new"]["src"]                # really two different code trees
    for k in ("records", "manifest", "names", "puts"):
        assert outs["old"][k] == outs["new"][k], k
    plain = C.make_manifest(**_mk_kwargs())                        # no new keys appear when the flags are absent
    assert sorted(plain) == sorted(C.MANIFEST_KEYS)


def _mk_kwargs():
    theta0, _ = F.task().warm_start()
    vs = [a.address for a in F.validators()]
    ms = [F.key(i).address.lower() for i in range(2)]
    prm = SR.make_params(param_spec=SR.param_spec_of(theta0), validators=vs, k=1, n_agg=0, d_commit=100, d_close=200,
                         receipt_grace=10, h_steps=5, rows_per_step=8, epoch_beacon="cd" * 32,
                         band=dict(SR.KEPT_STATE_SCREEN_BAND), max_screen_seats=1)
    cfg = SR.make_config("plain", SR.theta_root(theta0), ms, prm)
    return dict(campaign="plain", run_tag="t-plain", config=cfg, genesis_ref=F.FINAL_REF, anchor_seed="s",
                n_rows=len(F.task().rows))


def test_kat_go_line_unchanged():
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", PYTHONIOENCODING="utf-8")
    r = subprocess.run([sys.executable, "-m", "neura_l1.shared_round_selftest"], cwd=ROOT, env=env,
                       capture_output=True, encoding="utf-8", errors="replace", timeout=600)
    assert r.returncode == 0 and any(ln.startswith("SHARED_ROUND_SELFTEST GO") for ln in r.stdout.split("\n"))
    ok, line = NN.kat_selftest()
    assert ok and line.startswith("SHARED_ROUND_SELFTEST GO")


# ============================================================================================ OS processes
def test_six_neura_node_processes_reach_identical_chains(tmp_path):
    """6 all-in-one nodes as 6 OS processes of tools/neura_node.py (each starts its own miner + round-validator
    children); they share only a relay directory. No central process: the test starts them and waits."""
    cli = os.path.join(ROOT, "tools", "neura_node.py")
    env = dict(os.environ, NEURAHASH_SHARED_ROUND="shadow", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
               PYTHONIOENCODING="utf-8")
    man = str(tmp_path / "manifest.json")
    g = subprocess.run([sys.executable, cli, "genesis", "--fixture", "--out", man, "--campaign", "aio-proc",
                        "--run-tag", "aio-1", "--miners",
                        "node-0=5090,node-1=4060,node-2=5090,node-3=4060,node-4=5090,node-5=4060", "--validators", "6", "--h-steps", "3", "--d-commit", "120", "--d-close", "240", "--grace",
                        "5", "--close-wait", "20", "--closer-handover", "60,400", "--bind-nodes"],
                       env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=300)
    assert g.returncode == 0, g.stdout + g.stderr
    sha = [ln.split()[1] for ln in g.stdout.split("\n") if ln.startswith("MANIFEST_SHA ")][0]
    mj = json.load(open(man, encoding="ascii"))
    assert "closer_handover" in mj and len(mj["node_bindings"]) == 6
    assert mj["revote"] == {"view_s": 180}                          # the all-in-one template: re-vote ON
    prof_file = tmp_path / "profile.json"
    prof_file.write_text(json.dumps(dict(ram_total_gib=8.0, ram_avail_gib=4.0, cores=4, cpu_vendor="amd")))
    relay = "dir:" + str(tmp_path / "relay")
    procs, logs = [], []
    try:
        for i in range(6):
            lf = open(str(tmp_path / ("node%d.out" % i)), "w", encoding="utf-8")
            logs.append(lf)
            procs.append(subprocess.Popen(
                [sys.executable, cli, "run", "--manifest", man, "--manifest-sha", sha, "--relay", relay, "--workdir",
                 str(tmp_path / ("node%d" % i)), "--index", str(i), "--box", "5090" if i % 2 == 0 else "4060",
                 "--fixture", "--profile-json", str(prof_file), "--poll", "0.2", "--tick", "0.3", "--max-round", "2",
                 "--allow-temp-workdir"],
                env=env, stdout=lf, stderr=subprocess.STDOUT))
        for p in procs:
            p.wait(420)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()                                    # only processes this test started
        for lf in logs:
            lf.close()
    outs = [open(str(tmp_path / ("node%d.out" % i)), encoding="utf-8").read() for i in range(6)]
    assert all(p.returncode == 0 for p in procs), outs
    assert all("SHARED_ROUND_SELFTEST GO" in o and "validator light" in o for o in outs), outs
    dirs = [str(tmp_path / ("node%d" % i) / sub) for i in range(6) for sub in ("miner", "round")]
    v = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "sr_miner.py"), "verdict", "--rounds", "2"] + dirs,
                       env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=120)
    assert v.returncode == 0 and "SR_NET_VERDICT GOOD 12 nodes, 2 identical records" in v.stdout, v.stdout
    off = subprocess.run([sys.executable, cli, "run", "--manifest", man, "--manifest-sha", sha, "--relay", relay,
                          "--workdir", str(tmp_path / "x"), "--index", "0"], env=dict(env, NEURAHASH_SHARED_ROUND="off"),
                         capture_output=True, encoding="utf-8", errors="replace", timeout=120)
    assert off.returncode == 2 and "REFUSED" in off.stdout


# ============================================================================================ review fixes
def test_a_bad_close_of_the_closer_of_record_does_not_block_the_hand_over(tmp_path):
    """Review 2026-12-03 finding 1: the closer of record publishes a close nobody can re-derive (a censoring or
    buggy closer). Every validator refuses it; after its deadline rank 1 closes, and the round finalizes."""
    import types
    net = AioNet(tmp_path / "bad", n=6)
    net.run_to(1)
    hd = net.header(2)
    v0 = net.validators[hd["closer"]]
    orig = ValidatorNode._close

    def bad(self, h, anc):
        st = orig(self, h, anc)
        if st is None and h["r"] == 2 and self.ctx["body"] is not None:
            b = dict(self.ctx["body"])
            b["censored"] = 1                           # header_sha kept, body no longer re-derivable
            self.ctx["body"] = b
            self.save_ctx()
            self.store.put_doc("close", 2, {"body": b})
        return st
    v0._close = types.MethodType(bad, v0)
    net.run_to(2, dt=20.0)
    rec = net.same_chain()[2]
    ranks = C.closer_ranks(hd)
    body = net.relay_doc(ranks[1], "close", 2)["body"]
    assert SR._sha(SR.canonical(body)) == rec["close_sha"] and "censored" not in body
    assert net.relay_doc(ranks[0], "final", 2) is None or \
        net.relay_doc(ranks[0], "final", 2)["record"]["close_sha"] == rec["close_sha"]


def test_release_below_takes_the_kinds_and_hand_over_cleanup_never_fails(tmp_path):
    relay = FakeRelay()
    acct = F.key(900)
    from sr_net.relay import Store, doc_name
    st = Store(relay, acct, "t-rel")
    for kind in ("final", "absent"):
        st.put_doc(kind, 1, {"x": kind})
    gone = st.release_below(33, kinds=("final", "absent"))  # round 1 falls out of the 30-round window
    me = acct.address.lower()
    assert sorted(gone) == sorted(doc_name(me, "t-rel", k, 1) for k in ("final", "absent"))
    net = AioNet(tmp_path / "rel", n=6)
    net.run_to(3)
    for i in range(4):
        for sub in ("m%d" % i, "v%d" % i):
            log = open(os.path.join(net.tmp, sub, "node.log"), encoding="ascii").read()
            assert "after-adoption step failed" not in log, (sub, log[-800:])


def test_paid_scope_excludes_every_paid_role_and_the_manifest_bound_follows(tmp_path):
    net = AioNet(tmp_path / "paid", n=6)
    m = json.loads(json.dumps(net.manifest))
    m["exclusion_scope"] = "paid"
    with pytest.raises(ValueError):                     # 6 validators - 4 paid roles x K=1 < 3
        C.check_manifest(m)
    m.pop("node_bindings")
    with pytest.raises(ValueError):                     # the scope needs bindings
        C.check_manifest(m)
    camp = net.camp()
    prev = camp.genesis
    _anc, hd, roles = camp.round(prev)
    paid = {x for ch in SR.seat_checkers(hd, roles).values() for x in ch.values() if x}
    camp.exclusion_scope = "paid"
    assert camp.excluded_seats(prev) == {net.vs[net.ms.index(x)] for x in paid}
    assert len(camp.excluded_seats(prev)) >= 2          # contributor AND its checker(s)


def test_supervisor_keeps_the_gpu_lease_while_a_stopped_child_is_still_alive(tmp_path):
    lease = GpuLease(str(tmp_path / "lease"), pid_alive=lambda pid: True)

    class Stubborn(FakeProc):
        def terminate(self):
            self.terminated = True                      # ignores terminate

        def kill(self):
            pass                                        # ... and kill (a wedged child)

    specs = [NN.ChildSpec("miner", ["m"], {}, gpu=True), NN.ChildSpec("attester", ["a"], {}, gpu=True,
                                                                        required=False)]
    stage = {"s": "done"}
    sup = NN.Supervisor(specs, mode="gpu-timeslice", spawn=lambda sp: Stubborn(sp), miner_stage=lambda: stage["s"],
                        lease=lease, log=lambda m: None)
    sup.tick()
    pid = sup.procs["attester"].pid
    assert json.load(open(str(tmp_path / "lease" / "validator.busy")))["pid"] == pid    # the CHILD's pid
    stage["s"] = "train"
    sup.tick()
    assert lease.validator_holds()                      # never released while the child may still use the card


# ============================================================================================ fix (a): late-header split
def test_handover_needs_two_m_minus_one_eligible_validators_and_flag_off_does_not(tmp_path):
    """Owner fix (a), 2026-12-04: a closer hand-over campaign needs >= 2 x min_final_validators - 1 (= 5) ELIGIBLE
    validators in every round. Bound all-in-one nodes (K=1 contributor seat) therefore need 6; unbound, 5."""
    with pytest.raises(ValueError, match="eligible validators"):
        AioNet(tmp_path / "b5", n=5)                              # 5 bound nodes: only 4 eligible in a round
    with pytest.raises(ValueError, match="eligible validators"):
        AioNet(tmp_path / "u4", n=4, bind=False)                  # 4 unbound validators: 4 eligible
    net = AioNet(tmp_path / "u5", n=5, bind=False)                # 5 unbound: accepted
    assert C.min_eligible_validators(net.manifest) == 5 == C.handover_quorum_need(net.manifest)
    net6 = AioNet(tmp_path / "b6", n=6)                           # 6 bound: 5 eligible, accepted
    assert C.min_eligible_validators(net6.manifest) == 5
    off = AioNet(tmp_path / "off", n=4, handover=None)            # flag off: the 4-node campaign is unchanged
    assert "closer_handover" not in off.manifest and C.check_manifest(off.manifest)
    m = json.loads(json.dumps(net6.manifest))
    m["min_final_validators"] = 4                                 # needs 7 eligible, has 5
    with pytest.raises(ValueError, match=">= 7 eligible validators"):
        C.check_manifest(m)
    one = {"validator_stakes": {"v%d" % i: 1 for i in range(6)}, "node_bindings": {"v0": ["m0"]},
           "exclusion_scope": "paid", "config": {"params": {"k": 1}}}
    assert C.min_eligible_validators(one) == 5                    # only a BOUND validator can be excluded: 6 - 1,
    one["node_bindings"] = {"v%d" % i: ["m%d" % i] for i in range(6)}   # not 6 - 4 x K
    assert C.min_eligible_validators(one) == 2


def test_neura_node_refuses_to_start_a_handover_campaign_with_too_few_validators(tmp_path, capsys):
    bad = tmp_path / "bad.json"                                   # 4 validators + hand-over: refused, no child
    small = json.loads(json.dumps(AioNet(tmp_path / "off4", n=4, handover=None).manifest))
    small["closer_handover"] = {"handover_s": 40, "open_timeout_s": 300}
    bad.write_text(json.dumps(small), encoding="ascii")
    assert "eligible validators" in NN.manifest_refusal(str(bad))
    a = NN.parse_args(["run", "--manifest", str(bad), "--manifest-sha", "s", "--relay", "dir:x", "--workdir",
                       str(tmp_path / "w"), "--index", "0", "--allow-temp-workdir"])
    spawned = []
    rc = NN.cmd_run(a, spawn=lambda sp: spawned.append(sp) or FakeProc(sp, 1), profile=prof(),
                    selftests={"kat": lambda: (True, "SHARED_ROUND_SELFTEST GO (test)")})
    assert rc == 5 and spawned == [] and "NO-START manifest refused" in capsys.readouterr().out
    assert NN.manifest_refusal(str(tmp_path / "missing.json")) is None   # unreadable: left to the children
    off = tmp_path / "off.json"
    off.write_text(json.dumps(AioNet(tmp_path / "off4b", n=4, handover=None).manifest), encoding="ascii")
    assert NN.manifest_refusal(str(off)) is None


def _late_header_split(tmp, mode, n=6):
    """Review repro R3 (2026-12-03) at 6 bound nodes (5 eligible). Round 2's closer of record pauses before it signs
    the header; after open_timeout_s some ELIGIBLE validators vote the closer-absent VOID record; the closer comes back
    and publishes its header; the rest take the header path. mode:
      "1", "2"    -- 1 or 2 absent votes before the header (the header-path record must win, 3 or 4 votes);
      "3-before"  -- 3 absent votes before the closer returns (absent is final; the closer adopts it, no header);
      "3-after-b" -- 2 absent votes, the header, 2 header-path votes, THEN a 3rd validator whose relay view lags
                     (the header reads as absent to it) votes absent: the absent record wins 3 : 2."""
    from sr_net.relay import doc_name
    net = AioNet(tmp, n=n)
    camp = net.camp()
    closer2 = SR.derive_closer(SR.derive_beacon(camp.name, 2, camp.anchor(2)), camp.validators)
    ci = net.vs.index(closer2)
    v = net.validators[closer2]
    for _ in range(800):
        if all(x.tip["r"] >= 1 for x in net.live()):
            break
        before = (net.relay.puts, tuple(x.tip["r"] for x in net.live()))
        for x in net.live():
            x.step()
            if ci not in net.dead and v.tip["r"] >= 1:
                net.kill(ci)                                      # paused, not dead: it resumes below
        if before == (net.relay.puts, tuple(x.tip["r"] for x in net.live())):
            net.clock.t += 7.0
    assert ci in net.dead and net.relay_doc(closer2, "header", 2) is None
    tip1 = next(x for x in net.validators.values() if x.me != closer2).tip
    hd = camp.round(tip1)[1]
    excl = camp.excluded(tip1)
    ranks = C.closer_ranks(hd)
    eligible = [w for w in camp.validators if w not in excl]
    assert len(eligible) == n - 1
    absent_sha = SR._sha(SR.canonical(camp.absent_body(hd)))

    def voted(w, absent):
        d = net.relay_doc(w, "final", 2)
        return d is not None and (d["record"]["close_sha"] == absent_sha) == absent
    net.pass_once()                                               # every live validator starts its wait clock
    net.clock.t += net.manifest["closer_handover"]["open_timeout_s"] + 1
    net.validators[ranks[1]].step()                               # rank 1 publishes the ABSENT claim
    pool = [w for w in ranks[1:] if w in eligible and w != closer2]  # (rank 1, if eligible, comes first: it voted)
    n_first = {"1": 1, "2": 2, "3-before": 3, "3-after-b": 2}[mode]
    for w in pool[:n_first]:
        net.validators[w].step()
    assert sum(voted(w, True) for w in eligible) == n_first
    net.dead.discard(ci)                                          # the closer comes back
    net.validators[closer2].step()
    if mode == "3-before":
        assert net.relay_doc(closer2, "header", 2) is None        # it adopted the final absent record instead
        return net, camp, excl, absent_sha
    assert net.relay_doc(closer2, "header", 2) is not None
    if mode == "3-after-b":
        lag = pool[n_first]                                       # an eligible validator that has not voted
        lag_v = net.validators[lag]
        for _ in range(800):                                      # everyone but `lag` runs the header path
            if sum(voted(w, False) for w in eligible) >= 2:
                break
            before = (net.relay.puts, tuple(n.tip["r"] for n in net.live()))
            for n in net.live():
                if n is not lag_v:
                    try:
                        n.step()
                    except RelayError:
                        pass
            if before == (net.relay.puts, tuple(n.tip["r"] for n in net.live())):
                net.clock.t += 7.0
        assert sum(voted(w, False) for w in eligible) == 2 and all(n.tip["r"] == 1 for n in net.live())
        hname = doc_name(closer2, camp.run_tag, "header", 2)
        net.relay.hidden.add(hname)                               # its relay view lags: no header yet
        lag_v.step()
        net.relay.hidden.discard(hname)
        assert voted(lag, True)
    return net, camp, excl, absent_sha


@pytest.mark.parametrize("mode", ["1", "2", "3-before", "3-after-b"])
def test_late_closer_header_split_no_longer_stalls_with_five_eligible_validators(tmp_path, mode):
    """REGRESSION of review repro R3 (its 4-node campaign stalled forever: 1 absent vote, 2 header-path votes, 3
    eligible, nothing final). With 5 eligible validators (equal stakes) any two-way split leaves one side with >= 3
    votes and a strict stake majority: the round finalizes, every node adopts the SAME record, and no second record of
    the round is final (safety), whichever side wins."""
    net, camp, excl, absent_sha = _late_header_split(tmp_path / ("s" + mode.replace("-", "")), mode)
    net.run_to(2, dt=20.0)                                        # raises if round 2 never finalizes
    rec = net.same_chain()[2]
    votes = {}
    for w in camp.validators:
        d = net.relay_doc(w, "final", 2)
        if d:
            votes.setdefault(SR.record_sha(d["record"]), []).append(d["vote"])
    assert len(votes) == (1 if mode == "3-before" else 2), sorted(votes)   # the split really happened
    finals = [s for s in votes if camp.is_final(s, 2, votes[s], excluded=excl)]
    assert finals == [SR.record_sha(rec)]                         # exactly one final record: the adopted one
    assert (rec["close_sha"] == absent_sha) == mode.startswith("3"), (mode, rec["status"])
    net.run_to(3, dt=20.0)                                        # and the campaign goes on
    assert net.same_chain()[3]["r"] == 3


def test_control_the_same_split_with_three_eligible_validators_still_stalls(tmp_path, monkeypatch):
    """Positive control: the regression above differs from the review's stalling repro ONLY in the validator count.
    With the fix (a) refusal bypassed, the 4-bound-node campaign (3 eligible) still stalls forever on 1 : 2."""
    monkeypatch.setattr(C, "check_handover_quorum", lambda m: True)
    net, camp, excl, absent_sha = _late_header_split(tmp_path / "ctl", "1", n=4)
    with pytest.raises(AssertionError, match="round 2 not reached"):
        net.run_to(2, max_passes=300, dt=20.0)
    counts = {}
    for w in camp.validators:
        d = net.relay_doc(w, "final", 2)
        if d and w not in excl:
            k = "absent" if d["record"]["close_sha"] == absent_sha else "header"
            counts[k] = counts.get(k, 0) + 1
    assert counts == {"absent": 1, "header": 2}                    # the stall IS the 1 : 2 split, nothing else


def test_the_gaps_fix_a_does_not_close_are_real():
    """Documents (pure finality arithmetic, no network) what fix (a) alone does NOT guarantee: with UNEQUAL stakes,
    or an EVEN number of eligible validators, a two-way split can leave both sides short of the finality rule. P1
    (2026-12-04) refuses both configurations for every hand-over manifest (test_p1_*); the arithmetic stays true."""
    accts = [F.key(700 + i) for i in range(6)]
    vs = [a.address.lower() for a in accts]
    import hashlib
    sa, sb = hashlib.sha256(b"A").hexdigest(), hashlib.sha256(b"B").hexdigest()

    def camp(stakes):
        c = C.Campaign.__new__(C.Campaign)
        c.name, c.tau_hist = "gap", None
        c.m = {"validator_stakes": dict(zip(vs, stakes)), "min_final_validators": 3}
        return c

    def vote(c, i, sha):
        return C.sign_body(accts[i], {"v": C.FINAL_TAG, "campaign": c.name, "r": 2, "record_sha": sha,
                                       "validator": vs[i]}, C.FINAL_DOMAIN)
    c = camp([3, 1, 1, 1, 1, 1])                                  # 6 stakes, validator 5 excluded -> 5 eligible
    ex = frozenset([vs[5]])
    A, B = [vote(c, i, sa) for i in (0, 1)], [vote(c, i, sb) for i in (2, 3, 4)]
    assert not c.is_final(sa, 2, A, excluded=ex) and not c.is_final(sb, 2, B, excluded=ex)   # 4/7 x2 ; 3/7 x3
    c = camp([1] * 6)                                             # 6 eligible equal stakes, 3 : 3
    A, B = [vote(c, i, sa) for i in (0, 1, 2)], [vote(c, i, sb) for i in (3, 4, 5)]
    assert not c.is_final(sa, 2, A) and not c.is_final(sb, 2, B)


# ============================================================================================ P1: equal stakes, odd constant e
def _p1_manifest(n, bind=True, stakes=None, bound=None, handover=True, scope=None):
    """The AioNet manifest alone (no nodes): n validators / n miners; `bound` = how many miners are bound 1:1."""
    theta0, _ = F.task().warm_start()
    ms = [F.key(i).address.lower() for i in range(n)]
    vaccts = [F.key(500 + i) for i in range(n)]
    vs = [a.address.lower() for a in vaccts]
    prm = SR.make_params(param_spec=SR.param_spec_of(theta0), validators=[a.address for a in vaccts], k=1, n_agg=0,
                         d_commit=100, d_close=200, receipt_grace=10, h_steps=5, rows_per_step=8,
                         epoch_beacon="cd" * 32, band=dict(SR.KEPT_STATE_SCREEN_BAND), max_screen_seats=1)
    cfg = SR.make_config("p1-t", SR.theta_root(theta0), ms, prm)
    nb = bound if bound is not None else n
    return C.make_manifest(
        campaign="p1-t", run_tag="t-p1", config=cfg, genesis_ref=F.FINAL_REF, anchor_seed="p1-lane",
        classes={m: F.gpu_class(GPU_5090) for m in ms}, fingerprints={F.gpu_class(GPU_5090): F.fingerprint(GPU_5090)},
        n_rows=len(F.task().rows), min_final_validators=3, close_wait_s=30,
        validator_stakes=(dict(zip(vs, stakes)) if stakes else None),
        closer_handover=({"handover_s": 40, "open_timeout_s": 300} if handover else None),
        node_bindings=({v: [m] for v, m in list(zip(vs, ms))[:nb]} if bind else None), exclusion_scope=scope)


def test_p1_refuses_unequal_stakes_with_handover_and_accepts_equal_ones():
    with pytest.raises(ValueError, match="EQUAL validator stakes"):
        _p1_manifest(6, stakes=[3, 1, 1, 1, 1, 1])
    with pytest.raises(ValueError, match="EQUAL validator stakes"):
        _p1_manifest(5, bind=False, stakes=[2, 1, 1, 1, 1])
    assert C.check_manifest(_p1_manifest(6, stakes=[7] * 6))      # equal, not unit: accepted
    m = _p1_manifest(6, handover=False, stakes=[3, 1, 1, 1, 1, 1])  # flag off: unequal stakes stay legal
    assert "closer_handover" not in m and C.check_manifest(m)


def test_p1_refuses_an_even_eligible_count_and_accepts_odd_ones():
    with pytest.raises(ValueError, match="ODD constant eligible count"):
        _p1_manifest(7)                                           # 7 bound, K=1: e = 6
    with pytest.raises(ValueError, match="ODD constant eligible count"):
        _p1_manifest(6, bind=False)                               # 6 unbound: e = 6
    with pytest.raises(ValueError, match="ODD constant eligible count"):
        _p1_manifest(7, bound=2)                                  # partial binding: X = 1, e = 6
    with pytest.raises(ValueError, match="ODD constant eligible count"):
        _p1_manifest(10, scope="paid")                            # paid scope: X = 4, e = 6


def test_p1_accepted_configurations():
    for kw, e in (({"n": 6}, 5), ({"n": 8}, 7), ({"n": 5, "bind": False}, 5), ({"n": 7, "bind": False}, 7),
                  ({"n": 6, "bound": 1}, 5), ({"n": 9, "scope": "paid"}, 5)):
        m = _p1_manifest(**kw)
        assert len(m["validator_stakes"]) - C.handover_excluded_count(m) == e, kw
    m = _p1_manifest(8, handover=False)                           # flag off: an even count stays legal
    assert C.check_manifest(m)


def test_p1_padding_makes_the_eligible_count_constant_in_every_round():
    """6 validators but only ONE miner bound: the contributor seat is mostly an unbound miner's (raw exclusion empty)
    -> padded to exactly 1 validator, chosen by the round's beacon; a round whose seat IS the bound miner's excludes
    that validator. e = 5 in every round, including no-round rounds; the choice is a pure function of the round."""
    os.environ.setdefault("NEURAHASH_SHARED_ROUND", "shadow")
    m = _p1_manifest(6, bound=1)
    camp, camp2 = C.Campaign(m), C.Campaign(m)
    prev, raw_sizes, picked = camp.genesis, set(), set()
    for _ in range(40):
        anc, hd, _roles = camp.round(prev)
        ex = camp.excluded(prev)
        assert len(ex) == 1 and ex == camp2.excluded(prev)          # constant e = 5, same on every node
        raw = camp.excluded_seats(prev)
        raw_sizes.add(len(raw))
        assert raw <= ex
        picked |= ex
        prev = SR.noround_record(prev, camp.params, anc) if hd is None else camp.absent_record(prev, hd, anc)
    assert 0 in raw_sizes                                          # padding really happened
    assert len(picked) >= 2                                        # and it moves with the beacon
    off = C.Campaign(_p1_manifest(6, bound=1, handover=False))     # flag off: no padding (raw only)
    assert off.excluded(off.genesis) == off.excluded_seats(off.genesis)


# ============================================================================================ item 2 (owner 2026-12-04)
_GEN = ["--fixture", "--campaign", "aio-tpl", "--run-tag", "aio-tpl-1", "--miners",
        "node-0=5090,node-1=4060,node-2=5090,node-3=4060,node-4=5090,node-5=4060", "--validators", "6",
        "--h-steps", "3", "--d-commit", "120", "--d-close", "240", "--grace", "5"]


def _genesis(tmp_path, monkeypatch, extra, name="m.json"):
    monkeypatch.setenv("NEURAHASH_SHARED_ROUND", "shadow")
    out = str(tmp_path / name)
    rc = NN.main(["genesis", "--out", out] + _GEN + list(extra))
    return rc, (json.load(open(out, encoding="ascii")) if rc == 0 else None)


def test_aio_genesis_template_turns_revote_on_with_view_180(tmp_path, monkeypatch):
    rc, m = _genesis(tmp_path, monkeypatch, [])
    assert rc == 0
    assert m["revote"] == {"view_s": 180} and m["close_wait_s"] == 60
    assert m["closer_handover"] == {"handover_s": 60, "open_timeout_s": 600} and len(m["node_bindings"]) == 6
    assert C.revote_view_floor(m) == 120 < m["revote"]["view_s"]          # view_s >= close_wait_s + handover_s
    assert C.check_manifest(m) and len(set(m["validator_stakes"].values())) == 1   # P1: equal stakes
    # the caller's own values win; --revote-view 0 = re-vote off (the old finality rule, key absent)
    rc, off = _genesis(tmp_path, monkeypatch, ["--revote-view", "0"], "off.json")
    assert rc == 0 and "revote" not in off and off["closer_handover"] == m["closer_handover"]
    rc, own = _genesis(tmp_path, monkeypatch, ["--close-wait", "30", "--closer-handover", "40,300"], "own.json")
    assert rc == 0 and own["close_wait_s"] == 30 and own["revote"] == {"view_s": 180}
    with pytest.raises(SystemExit, match=r"close_wait_s \+ handover_s"):     # 600 + 60 > 180: refused at genesis
        _genesis(tmp_path, monkeypatch, ["--close-wait", "600"], "bad.json")


def test_aio_genesis_args_fill_only_what_is_missing():
    assert NN.aio_genesis_args([]) == ["--close-wait", "60", "--closer-handover", "60,600", "--revote-view", "180",
                                       "--bind-nodes"]
    got = NN.aio_genesis_args(["--close-wait=10", "--bind-nodes", "--revote-view", "200"])
    assert got.count("--bind-nodes") == 1 and "--close-wait" not in got and got[-2:] == ["--closer-handover", "60,600"]


def test_sr_miner_genesis_without_revote_view_is_unchanged(tmp_path):
    import sr_miner
    out = str(tmp_path / "plain.json")
    assert sr_miner.main(["genesis", "--out", out] + _GEN + ["--close-wait", "20", "--closer-handover", "60,400",
                                                             "--bind-nodes"]) == 0
    assert "revote" not in json.load(open(out, encoding="ascii"))


def test_work_dir_in_a_temp_folder_is_refused(tmp_path):
    import tempfile
    assert "temp folder" in NN.workdir_refusal(os.path.join(tempfile.gettempdir(), "nn", "x"))
    assert "temp folder" in NN.workdir_refusal(str(tmp_path / "w"))            # pytest's tmp_path is under %TEMP%
    assert NN.workdir_refusal(r"D:\neura_node\aio-1" if os.name == "nt" else "/srv/neura_node/aio-1") is None
    env = {"TEMP": str(tmp_path / "t2")}
    assert "temp folder" in NN.workdir_refusal(str(tmp_path / "t2" / "node"), env=env)


def test_default_work_dir_is_under_d_neura_node(tmp_path):
    man = tmp_path / "m.json"
    man.write_text(json.dumps({"run_tag": "aio-1:x"}), encoding="ascii")
    path, why = NN.default_workdir(str(man))
    if os.path.isdir("D:\\"):
        assert why is None and path == os.path.join(r"D:\neura_node", "aio-1_x")
    else:
        assert path is None and "missing" in why
    assert NN.default_workdir(str(tmp_path / "nope.json"))[0] is None
    assert NN.DEFAULT_WORK_ROOT == r"D:\neura_node"


def test_cmd_run_refuses_a_temp_work_dir_before_anything_starts(tmp_path, capsys, monkeypatch):
    spawned = []
    a = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--workdir",
                       str(tmp_path / "w"), "--index", "0", "--tick", "0"])
    rc = NN.cmd_run(a, spawn=lambda sp: spawned.append(sp) or FakeProc(sp, 1), profile=prof(),
                    selftests={"kat": lambda: (True, "SHARED_ROUND_SELFTEST GO (test)")})
    assert rc == 6 and spawned == [] and not (tmp_path / "w").exists()
    assert "NO-START work dir" in capsys.readouterr().out
    # no --workdir: the default under D:/neura_node is used (here redirected to a temp path: refused the same way)
    monkeypatch.setattr(NN, "default_workdir", lambda m: (str(tmp_path / "dflt"), None))
    a = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--index", "0"])
    assert NN.cmd_run(a, spawn=lambda sp: spawned.append(sp) or FakeProc(sp, 1), profile=prof()) == 6
    assert a.workdir == str(tmp_path / "dflt") and spawned == []
    monkeypatch.setattr(NN, "default_workdir", lambda m: (None, "drive D: is missing: pass --workdir"))
    a = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--index", "0"])
    assert NN.cmd_run(a, spawn=lambda sp: spawned.append(sp) or FakeProc(sp, 1), profile=prof()) == 6
    assert "pass --workdir" in capsys.readouterr().out


# ============================================================================================ fix 5 (2026-12-05): view_s 180
def test_aio_genesis_view_must_stay_at_or_above_the_floor(tmp_path, monkeypatch):
    rc, m = _genesis(tmp_path, monkeypatch, ["--revote-view", "120"], "floor.json")      # the floor itself is legal
    assert rc == 0 and m["revote"] == {"view_s": 120} and C.revote_view_floor(m) == 120
    with pytest.raises(SystemExit, match=r"close_wait_s \+ handover_s"):                 # below the floor: refused
        _genesis(tmp_path, monkeypatch, ["--revote-view", "119"], "below.json")
    assert NN.AIO_REVOTE_VIEW_S == 180


def _revote_drill(tmp, view_s):
    """The 2026-12-04 drill in-process: hand-over 60 s, close wait 60 s, re-vote view_s; round 2's closer of record
    dies once its header is on the relay. Returns round 2's record."""
    net = AioNet(tmp, n=6, handover=(60, 600), close_wait=60, revote=view_s)
    net.run_to(1)
    hd = net.header(2)
    ci = net.node_of(hd["closer"])
    for _ in range(50):
        if net.relay_doc(hd["closer"], "header", 2) is not None:
            break
        net.pass_once()
    assert net.relay_doc(hd["closer"], "header", 2) is not None
    net.kill(ci)
    net.run_to(2, dt=3.0)
    rec = net.same_chain()[2]
    net.run_to(3, dt=3.0)
    assert net.same_chain()[3]["r"] == 3                          # the campaign goes on either way
    return rec, net


def test_revote_view_180_lets_the_hand_over_commit_win_after_a_closer_failure(tmp_path):
    rec, net = _revote_drill(tmp_path / "v180", 180)
    assert rec["status"] == "commit", rec["status"]
    ranks = C.closer_ranks(net.header(2))
    assert net.relay_doc(ranks[1], "close", 2) is not None        # the rank-1 hand-over close is the one recorded
    assert SR._sha(SR.canonical(net.relay_doc(ranks[1], "close", 2)["body"])) == rec["close_sha"]


def test_control_at_the_floor_view_120_the_same_drill_voids(tmp_path):
    rec, _net = _revote_drill(tmp_path / "v120", 120)             # reproduces the 2026-12-04 two-PC drill (VOID)
    assert rec["status"] == "void"


# ============================================================================================ fix 4 (2026-12-05)
_GEN2 = ["--fixture", "--campaign", "aio-vo", "--run-tag", "aio-vo-1", "--miners", "node-0=5090,node-1=4060",
         "--validators", "6", "--h-steps", "3", "--d-commit", "120", "--d-close", "240", "--grace", "5"]


def _genesis2(tmp_path, monkeypatch, extra, name):
    monkeypatch.setenv("NEURAHASH_SHARED_ROUND", "shadow")
    out = str(tmp_path / name)
    rc = NN.main(["genesis", "--out", out] + _GEN2 + list(extra))
    return rc, (json.load(open(out, encoding="ascii")) if rc == 0 else None)


def test_neura_node_genesis_makes_validator_only_nodes_natively(tmp_path, monkeypatch, capsys):
    import sr_miner
    rc, m = _genesis2(tmp_path, monkeypatch, [], "vo.json")
    assert rc == 0
    acc = lambda lab: sr_miner.test_account("aio-vo-1", lab).address.lower()   # noqa: E731
    assert m["node_bindings"] == {acc("validator-0"): [acc("node-0")], acc("validator-1"): [acc("node-1")]}
    assert m["revote"] == {"view_s": 180} and C.check_manifest(m)                # P1: X = 1, eligible 5 (odd)
    out = capsys.readouterr().out
    assert "validator-only nodes: ['validator-2', 'validator-3', 'validator-4', 'validator-5']" in out
    # the 2026-12-04 hand-written script's manifest is the same (same template, same bindings)
    assert NN.aio_genesis_args(["--miners", "a=5090,b=4060", "--validators", "6"])[-2:] == ["--bind", "0=a,1=b"]
    assert NN.aio_genesis_args(["--miners=a=5090,b=4060", "--validators=2"])[-1] == "--bind-nodes"
    # an explicit --bind wins: validator-3 runs node-1
    rc, m2 = _genesis2(tmp_path, monkeypatch, ["--bind", "3=node-1"], "own.json")
    assert rc == 0 and m2["node_bindings"] == {acc("validator-3"): [acc("node-1")]}


def test_sr_miner_bind_refusals(tmp_path, monkeypatch):
    for bad, why in ((["--bind", "6=node-0"], "validator index"), (["--bind", "0=nobody"], "not a --miners label"),
                     (["--bind", "0=node-0,0=node-1"], "bound twice"), (["--bind", "0=node-0,1=node-0"], "bound twice"),
                     (["--bind", "0=node-0", "--bind-nodes"], "exclusive")):
        with pytest.raises(SystemExit, match=why):
            _genesis2(tmp_path, monkeypatch, bad, "bad.json")


def test_run_passes_theta0_and_keep_free_to_the_sr_miner_children_only(tmp_path):
    args = tmp_path / "att.json"
    args.write_text(json.dumps(["--campaign", "ab" * 8, "--out", "o"]))
    a = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--workdir",
                       str(tmp_path / "w"), "--index", "0", "--attester-args", str(args), "--theta0", "T0.npz",
                       "--keep-free-gib", "4.5"])
    sp = {s.name: s for s in NN.build_children(NN.plan(prof(), agreement=None, cpu_repro_ok=True), a, base_env={})}
    for n in ("round", "miner"):
        av = sp[n].argv
        assert av[av.index("--theta0") + 1] == "T0.npz" and av[av.index("--keep-free-gib") + 1] == "4.5", n
    assert "--theta0" not in sp["attester"].argv and "--keep-free-gib" not in sp["attester"].argv
    a0 = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--workdir",
                        str(tmp_path / "w"), "--index", "0"])
    sp0 = {s.name: s for s in NN.build_children(NN.plan(prof(), agreement=None, cpu_repro_ok=True), a0, base_env={})}
    assert "--theta0" not in sp0["round"].argv and "--keep-free-gib" not in sp0["round"].argv   # absent: unchanged


# ============================================================================================ fix 3 (2026-12-05)
class FakeTree:
    """A fake process table: pid -> (parent, create_time); kill() removes a process unless it is stubborn."""
    ps = "fake"

    def __init__(self):
        self.procs, self.stubborn, self.queries, self.kills = {}, set(), 0, []

    def add(self, pid, parent, ctime=1.0):
        self.procs[pid] = (parent, ctime)

    def descendants(self, pid):
        self.queries += 1
        out, todo = [], [pid]
        while todo:
            p = todo.pop()
            for c, (par, ct) in self.procs.items():
                if par == p:
                    out.append((c, ct))
                    todo.append(c)
        return sorted(out)

    def alive(self, pid, ctime):
        self.queries += 1
        return pid in self.procs and self.procs[pid][1] == ctime

    def kill(self, pid, ctime):
        self.kills.append(pid)
        if pid in self.procs and self.procs[pid][1] == ctime and pid not in self.stubborn:
            del self.procs[pid]

    def kill_tree_fallback(self, pid):
        raise AssertionError("not used with an enumerating tree")


class TreeProc(FakeProc):
    """A FakeProc that lives in a FakeTree (terminate removes only itself: children are orphaned, as on Windows)."""

    def __init__(self, sp, tree):
        super().__init__(sp)
        self.tree = tree
        tree.add(self.pid, 1)

    def terminate(self):
        super().terminate()
        self.tree.procs.pop(self.pid, None)


def _tree_sup(tmp_path, tree, mode="cpu-full", lease=None):
    specs = [NN.ChildSpec("round", ["r"], {}), NN.ChildSpec("miner", ["m"], {}, gpu=True, below_normal=False),
             NN.ChildSpec("attester", ["a"], {}, gpu=(mode != "cpu-full"), required=False)]
    procs, logs = {}, []

    def spawn(sp):
        procs[sp.name] = TreeProc(sp, tree)
        return procs[sp.name]
    stop = str(tmp_path / "STOP")
    sup = NN.Supervisor(specs, mode=mode, spawn=spawn, lease=lease, clock=lambda: 0.0, log=logs.append,
                        stop_file=stop, tree=tree, sleep=lambda s: None)
    return sup, procs, logs, stop


def test_stop_file_stops_the_miners_gpu_seat_grandchild_and_verifies_it(tmp_path):
    tree = FakeTree()
    sup, procs, logs, stop = _tree_sup(tmp_path, tree)
    assert sup.tick()
    tree.add(57500, procs["miner"].pid, ctime=7.5)                 # the miner launches its GPU seat (12-04: pid 57500)
    tree.add(57501, 57500, ctime=7.6)                              # ... which has a helper of its own
    open(stop, "w").close()
    assert sup.tick() is False
    assert 57500 not in tree.procs and 57501 not in tree.procs    # the whole tree is gone
    assert sorted(set(tree.kills)) == [57500, 57501] and sup.leftover == []
    assert any("stopped miner: stop file (+2 descendant(s): verified gone)" in m for m in logs), logs


def test_stop_reports_a_survivor_and_never_kills_a_reused_pid(tmp_path):
    tree = FakeTree()
    sup, procs, logs, stop = _tree_sup(tmp_path, tree)
    assert sup.tick()
    tree.add(57500, procs["miner"].pid, ctime=7.5)
    tree.stubborn.add(57500)                                       # a seat that will not die
    open(stop, "w").close()
    assert sup.tick() is False
    assert [x[0] for x in sup.leftover] == [57500] and tree.kills.count(57500) == 2   # killed, re-queried, retried
    assert any("STILL ALIVE" in m for m in logs) and any("still alive after kill" in m for m in logs)
    # a pid reused by an unrelated process (other create time) is never killed
    tree2 = FakeTree()
    os.makedirs(tmp_path / "b")
    sup2, procs2, _l, stop2 = _tree_sup(tmp_path / "b", tree2)
    assert sup2.tick()
    tree2.add(4242, procs2["miner"].pid, ctime=1.0)
    sup2._snapshot("miner", procs2["miner"], force=True)
    del tree2.procs[4242]
    tree2.add(4242, 999, ctime=2.0)                                # same pid, another process
    open(stop2, "w").close()
    assert sup2.tick() is False and 4242 in tree2.procs and 4242 not in tree2.kills


def test_a_crashed_miners_orphaned_seat_is_killed_before_the_restart(tmp_path):
    tree = FakeTree()
    sup, procs, logs, _stop = _tree_sup(tmp_path, tree)
    assert sup.tick()
    first = procs["miner"]
    tree.add(57500, first.pid, ctime=7.5)
    sup._snapshot("miner", first, force=True)                      # the periodic snapshot saw the seat
    first.rc = 3                                                   # the miner crashes; the seat is orphaned
    tree.procs.pop(first.pid)
    assert sup.tick()
    assert 57500 not in tree.procs and any("orphan(s) [57500]" in m for m in logs)


def test_preempted_gpu_validator_tree_is_gone_before_the_lease_is_released(tmp_path):
    lease = GpuLease(str(tmp_path / "lease"), pid_alive=lambda pid: True)
    tree = FakeTree()
    stage = {"s": "done"}
    sup, procs, logs, _stop = _tree_sup(tmp_path, tree, mode="gpu-timeslice", lease=lease)
    sup.miner_stage = lambda: stage["s"]
    assert sup.tick() and lease.validator_holds()
    tree.add(777, procs["attester"].pid, ctime=3.0)
    tree.stubborn.add(777)
    stage["s"] = "train"
    sup.tick()
    assert lease.validator_holds() and 777 in tree.procs          # a live grandchild may hold the card: lease stays
    assert any("GPU lease stays" in m for m in logs)
    tree2 = FakeTree()                                             # control: a tree that dies releases the lease
    stage["s"] = "done"
    os.makedirs(tmp_path / "c")
    lease2 = GpuLease(str(tmp_path / "lease2"), pid_alive=lambda pid: True)
    sup2, procs2, _l2, _s2 = _tree_sup(tmp_path / "c", tree2, mode="gpu-timeslice", lease=lease2)
    sup2.miner_stage = lambda: stage["s"]
    assert sup2.tick() and lease2.validator_holds()
    tree2.add(778, procs2["attester"].pid, ctime=3.0)
    stage["s"] = "train"
    sup2.tick()
    assert not lease2.validator_holds() and 778 not in tree2.procs


def test_real_proc_tree_on_a_real_child_tree():
    """ProcTree against the real OS: python child -> python grandchild; stop via the supervisor kills both."""
    pytest.importorskip("psutil")
    code = ("import subprocess,sys,time;"
            "subprocess.Popen([sys.executable,'-c','import time;time.sleep(120)']);time.sleep(120)")
    sp = NN.ChildSpec("miner", [sys.executable, "-c", code], dict(os.environ), required=True)
    t = NN.ProcTree()
    sup = NN.Supervisor([sp], mode="cpu-full", spawn=lambda s: subprocess.Popen(s.argv, env=s.env),
                        log=lambda m: None, tree=t)
    sup._start("miner")
    h = sup.procs["miner"]
    import time as _t
    for _ in range(100):
        if t.descendants(h.pid):
            break
        _t.sleep(0.1)
    kids = t.descendants(h.pid)
    assert len(kids) == 1
    sup._stop("miner", "test")
    assert h.poll() is not None and not t.alive(*kids[0]) and sup.leftover == []


# ============================================================================================ fix 1 (2026-12-05): VRAM
T5090 = 32607 / 1024.0                                             # 31.84 GiB, as nvidia-smi reports the 5090


def test_12_04_case_refuses_gpu_concurrent_and_keeps_the_owner_share():
    """2026-12-04: foreign pid 4316 ~4.6 GiB + miner seat 6.4 + GPU validator 12.5 (measured) on the 5090. The old
    planner (4.0 GiB estimate, others ignored) chose gpu-concurrent and the owner share fell to 7.82 GiB."""
    for others in (4.6, 5.0):                                      # pid 4316 alone / + desktop (measured 4.98-5.08)
        p = prof(gpu_total_gib=T5090, gpu_used_gib=others)
        pl = NN.plan(p, agreement=GOOD_AGREE, gpu_selfcheck_ok=True, cpu_repro_ok=True,
                     validator_gpu_gib=NN.validator_gpu_footprint(["--probe-full-pool", "--layer-major"], False))
        v, m = pl["validator"], pl["miner"]
        assert v["mode"] != "gpu-concurrent", (others, pl["reasons"])
        # what concurrent would have left the owner: < 8 GiB
        assert T5090 - others - (6.4 + NN.MINER_SEAT_CTX_GIB) - NN.VALIDATOR_GPU_FULL_GIB < NN.OWNER_VRAM_GIB
        assert any("no gpu-concurrent" in r for r in pl["reasons"]), pl["reasons"]
        # the fallback (time-slice: never beside the seat) leaves the owner >= 8 GiB at both caps
        assert v["mode"] == "gpu-timeslice" and m["vram_cap_gib"] == 6.4
        assert T5090 - others - (v["vram_cap_gib"] + NN.CUDA_CONTEXT_GIB) >= NN.OWNER_VRAM_GIB
        assert T5090 - others - (m["vram_cap_gib"] + NN.MINER_SEAT_CTX_GIB) >= NN.OWNER_VRAM_GIB
        assert pl["vram"]["others_gib"] == others
    # the same box with nothing else on the card may run both (the old test's case)
    pl = NN.plan(prof(gpu_total_gib=T5090, gpu_used_gib=0.3), agreement=GOOD_AGREE, gpu_selfcheck_ok=True,
                 cpu_repro_ok=True)
    v = pl["validator"]
    assert v["mode"] == "gpu-concurrent"
    assert T5090 - 0.3 - (6.4 + 0.6) - (v["vram_cap_gib"] + 0.6) >= NN.OWNER_VRAM_GIB


def test_planner_falls_back_to_cpu_and_drops_the_seat_when_others_hold_the_card():
    pl = NN.plan(prof(gpu_total_gib=T5090, gpu_used_gib=12.0), agreement=GOOD_AGREE, gpu_selfcheck_ok=True,
                 cpu_repro_ok=True)
    assert pl["validator"]["mode"] == "cpu-full" and pl["miner"] is not None       # 31.84-12-8 = 11.84 < 13.0
    assert any("GPU validator off: card" in r for r in pl["reasons"])
    pl = NN.plan(prof(gpu_total_gib=T5090, gpu_used_gib=17.0), agreement=GOOD_AGREE, gpu_selfcheck_ok=True,
                 cpu_repro_ok=True)
    assert pl["miner"] is None and any("no miner seat" in r for r in pl["reasons"])  # 6.84 < 7.0 + 0.5
    # the 8 GB class: a foreign compute job on the card turns the GPU validator off; full flags never fit
    rec = dict(GOOD_AGREE, gpu_class="rtx4060")
    p4 = dict(gpu_name="NVIDIA GeForce RTX 4060", gpu_total_gib=8.0, ram_total_gib=32.0)
    lm = NN.validator_gpu_footprint(["--expert-major", "--stream-experts", "--lean-build"], True)
    assert lm == NN.VALIDATOR_GPU_LOWMEM_GIB
    assert NN.plan(prof(gpu_used_gib=0.4, **p4), agreement=rec, gpu_selfcheck_ok=True, cpu_repro_ok=True,
                   validator_gpu_gib=lm)["validator"]["mode"] == "gpu-timeslice"
    assert NN.plan(prof(gpu_used_gib=6.4, **p4), agreement=rec, gpu_selfcheck_ok=True, cpu_repro_ok=True,
                   validator_gpu_gib=lm)["validator"]["mode"] == "cpu-full"
    assert NN.plan(prof(gpu_used_gib=0.4, **p4), agreement=rec, gpu_selfcheck_ok=True, cpu_repro_ok=True,
                   validator_gpu_gib=NN.VALIDATOR_GPU_FULL_GIB)["validator"]["mode"] == "cpu-full"


def test_parse_smi_mem_and_profile_measures_used():
    assert NN.parse_smi_mem("5203, 32607\r\n") == (5203 / 1024.0, 32607 / 1024.0)
    assert NN.parse_smi_mem("[N/A], 32607") is None and NN.parse_smi_mem("") is None

    class R:
        def __init__(self, out):
            self.returncode, self.stdout = 0, out

    def run(cmd, **kw):
        q = [x for x in cmd if x.startswith("--query-gpu=")][0]
        return R("NVIDIA GeForce RTX 5090, 32607\n" if "name" in q else "5203, 32607\n")
    p = NN.probe_profile(run=run)
    assert p.gpu_name.endswith("5090") and p.gpu_used_gib == round(5203 / 1024.0, 2)

    def run_bad(cmd, **kw):
        q = [x for x in cmd if x.startswith("--query-gpu=")][0]
        return R("NVIDIA GeForce RTX 5090, 32607\n" if "name" in q else "garbage")
    assert NN.probe_profile(run=run_bad).gpu_used_gib == round(32607 / 1024.0, 2)   # unknown = full: no GPU work


def test_vram_guard_start_check_counts_what_is_on_the_card_now():
    rd = {"m": (5.0, T5090)}
    g = NN.VramGuard(lambda: rd["m"], small=False, mode="gpu-timeslice", validator_gib=12.5, seat_gib=7.0)
    assert g.start_refusal(False) is None                          # 31.84 - 5 - 12.5 = 14.3 >= 8.5
    rd["m"] = (12.0, T5090)                                        # the seat (or anything else) is up
    assert "owner share" in g.start_refusal(False)
    gc = NN.VramGuard(lambda: (5.0, T5090), small=False, mode="gpu-concurrent", validator_gib=12.5, seat_gib=7.0)
    assert "owner share" in gc.start_refusal(miner_in_gpu=False)   # reserves the seat that is not up yet
    rd["m"] = None
    assert "query failed" in g.start_refusal(False)
    s = NN.VramGuard(lambda: (0.5, 8.0), small=True, mode="gpu-timeslice", validator_gib=2.5, seat_gib=7.0)
    assert s.start_refusal(False) is None and s.check() is None
    s2 = NN.VramGuard(lambda: (6.9, 8.0), small=True, mode="gpu-timeslice", validator_gib=2.5, seat_gib=7.0)
    assert "desktop allowance" in s2.start_refusal(False)


def test_runtime_guard_stops_only_the_gpu_validator_when_the_owner_share_drops(tmp_path):
    """The 12-04 trace: card used 17.6 GiB with the S1 child, then the seat starts: 24.69 GiB used (owner 7.15)."""
    rd = {"m": (5.08, T5090)}
    specs = [NN.ChildSpec("round", ["r"], {}), NN.ChildSpec("miner", ["m"], {}, gpu=True, below_normal=False),
             NN.ChildSpec("attester", ["a"], {}, gpu=True, required=False)]
    procs, logs, t = {}, [], [0.0]

    def spawn(sp):
        procs[sp.name] = FakeProc(sp)
        return procs[sp.name]
    guard = NN.VramGuard(lambda: rd["m"], small=False, mode="gpu-concurrent", validator_gib=12.5, seat_gib=7.0,
                         every_s=5.0, backoff_s=300.0)
    guard.margin_gib = -100.0                                      # force the start through (the planner would not)
    sup = NN.Supervisor(specs, mode="gpu-concurrent", spawn=spawn, clock=lambda: t[0], log=logs.append, vram=guard)
    assert sup.tick() and "attester" in sup.procs
    rd["m"] = (17.6, T5090)
    t[0] += 6
    assert sup.tick() and "attester" in sup.procs                  # owner 14.24: keep
    rd["m"] = (24.69, T5090)
    t[0] += 6
    assert sup.tick()
    assert "attester" not in sup.procs and procs["attester"].terminated
    assert not procs["miner"].terminated and not procs["round"].terminated
    assert any("VRAM GUARD: owner share 7.15" in m for m in logs), logs
    assert guard.guard_stops == 1 and round(guard.min_share, 2) == 7.15
    t[0] += 60
    sup.tick()
    assert "attester" not in sup.procs                             # backoff, then the start check decides
    guard.margin_gib = NN.VRAM_MARGIN_GIB
    t[0] += 300
    sup.tick()
    assert "attester" not in sup.procs and any("GPU validator NOT started" in m for m in logs)
    # two failed nvidia-smi queries in a row stop it too
    rd["m"] = (5.0, T5090)
    g2 = NN.VramGuard(lambda: rd["m"], small=False, mode="gpu-timeslice", validator_gib=12.5, seat_gib=7.0)
    assert g2.check() is None
    rd["m"] = None
    assert g2.check() is None and "failed twice" in g2.check()


def test_cmd_run_plans_the_12_04_box_without_concurrency_and_arms_the_guard(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(NN, "full_validator_available", lambda: True)   # PUBLIC 3.10.0: simulate a tree WITH the
    # private coordinator (the GPU validator path stays in the code; the public build plans light, see
    # test_public_build_plans_light_validator_and_no_gpu_seat)
    agr = tmp_path / "agr"
    agr.mkdir()
    (agr / "rtx5090.json").write_text(json.dumps(GOOD_AGREE), encoding="utf-8")
    att = tmp_path / "att.json"
    att.write_text(json.dumps(["--campaign", "ab" * 8, "--out", "o", "--probe-full-pool"]))
    a = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--workdir",
                       str(tmp_path / "w"), "--index", "0", "--tick", "0", "--allow-temp-workdir", "--agreement-dir",
                       str(agr), "--attester-args", str(att)])
    rc = NN.cmd_run(a, spawn=lambda sp: FakeProc(sp, 1), profile=prof(gpu_total_gib=T5090, gpu_used_gib=5.0),
                    selftests={"kat": lambda: (True, "SHARED_ROUND_SELFTEST GO x"), "gpu": lambda cap: (True, "ok"),
                               "cpu": lambda m, t: (True, "PASS")}, vram_reader=lambda: (5.0, T5090))
    assert rc == 0
    pl = json.load(open(str(tmp_path / "w" / "plan.json"), encoding="utf-8"))
    assert pl["validator"]["mode"] == "gpu-timeslice" and pl["vram"]["validator_gib"] == 12.5
    out = capsys.readouterr().out
    assert "held by others 5.00 GiB" in out and "vram_samples=" in out


# ============================================================================================ fix 2 (2026-12-05): GPU votes shadow
def _rows(path, rows):
    with open(path, "w", encoding="utf-8") as f:
        for ev, gain, z, dec in rows:
            f.write(json.dumps({"event": ev, "class": "agree", "verifier": {"gain": gain, "z": z, "decision": dec,
                                                                           "base_val": 8.0}}) + "\n")


@pytest.mark.skipif(importlib.util.find_spec("glm_s1_gpu_agreement") is None,
                    reason="PUBLIC 3.10.0: GpuShadow compares rows with glm_s1_gpu_agreement (the private GPU "
                    "agreement tool, not shipped); the GPU validator it shadows never starts in the public build")
def test_gpu_verdict_outside_tolerance_changes_nothing(tmp_path):
    """2026-12-04 event 1069: the 5090 GPU row sat |d gain| 3.11e-6 / |d z| 0.105 from the CPU row (tolerance 3e-6 /
    0.1), decision unchanged (z-veto both). In shadow mode that is recorded and changes nothing."""
    agr = tmp_path / "agr"
    agr.mkdir()
    (agr / "rtx5090.json").write_text(json.dumps(GOOD_AGREE, sort_keys=True), encoding="utf-8")
    before = (agr / "rtx5090.json").read_bytes()
    cpu, gpu = str(tmp_path / "cpu.jsonl"), str(tmp_path / "gpu.jsonl")
    _rows(cpu, [(1068, 1.0e-5, 1.2, "commit"), (1069, -2.0e-5, 3.40, "z-veto")])
    _rows(gpu, [(1068, 1.01e-5, 1.21, "commit"), (1069, -2.0e-5 - 3.11e-6, 3.40 + 0.105, "z-veto")])
    logs = []
    sh = NN.GpuShadow(gpu, cpu, str(tmp_path / "w" / "gpu_shadow"), record=GOOD_AGREE, log=logs.append)
    new = sh.update()
    by = {e["event"]: e for e in new}
    assert by[1068]["within"] and not by[1069]["within"] and not by[1069]["flip"]
    assert all(e["weight"] == 0.0 and e["counted"] is False and e["mode"] == "shadow" for e in new)
    assert any("GPU SHADOW event 1069: OUTSIDE tolerance" in m and "no revocation" in m for m in logs)
    assert sh.summary["outside_events"] == [1069] and sh.summary["weight"] == 0.0
    assert (agr / "rtx5090.json").read_bytes() == before            # the agreement record is NOT revoked / touched
    assert NN.agreement_ok(NN.load_agreement(str(agr), "rtx5090"), "rtx5090")[0]
    pl = NN.plan(prof(gpu_total_gib=31.84, gpu_used_gib=0.3), agreement=NN.load_agreement(str(agr), "rtx5090"),
                 gpu_selfcheck_ok=True, cpu_repro_ok=True)
    assert pl["validator"]["device"] == "cuda"                      # the next plan is the same: no re-plan
    assert sh.update() == []                                        # never re-recorded
    sh2 = NN.GpuShadow(gpu, cpu, str(tmp_path / "w" / "gpu_shadow"), record=GOOD_AGREE, log=logs.append)
    assert sh2.update() == [] and sh2.summary["compared"] == 2      # resumed from its own file
    assert NN.gpu_verdict_weight("shadow", GOOD_AGREE) == 0.0


# ============================================================================== 2026-12-06: the rtx5090 GPU tolerance
def test_registered_rtx5090_tolerance_is_3x_the_measured_max():
    """gain 9e-6 / z 0.3 = ~3x the max observed over 48 events (3.11e-6, 0.105 at event 1069), the CPU rule's method."""
    reg = NN.REGISTERED_GPU_TOLERANCES["rtx5090"]
    assert (reg["gain"], reg["z"]) == (9e-6, 0.3)
    assert 2.5 < reg["gain"] / 3.11e-6 < 3.0 and 2.5 < reg["z"] / 0.105 < 3.0
    assert NN.gpu_tolerance_refusal(reg) is None
    assert "rtx4060" not in NN.REGISTERED_GPU_TOLERANCES                # the 4060 keeps the CPU rule (12/12 within)


@pytest.mark.parametrize("tol, why", [
    ({"gain": 1e-6, "z": 0.3}, "tighter than the CPU rule"),
    ({"gain": 9e-6, "z": 0.05}, "tighter than the CPU rule"),
    ({"gain": 0.0, "z": 0.3}, "must be > 0"),
    ({"gain": float("nan"), "z": 0.3}, "must be > 0"),
    ({"gain": 9e-6}, "numeric 'gain' and 'z'"),
    ("9e-6", "not a dict"),
])
def test_gpu_tolerance_refusals(tol, why):
    assert why in NN.gpu_tolerance_refusal(tol)


def test_gpu_shadow_tau_order_record_then_registered_then_cpu_rule():
    assert NN.gpu_shadow_tau(None, "rtx5090")[0] == (9e-6, 0.3)
    assert "registered rtx5090" in NN.gpu_shadow_tau(GOOD_AGREE, "rtx5090")[1]
    rec = dict(GOOD_AGREE, gpu_tolerance={"gain": 5e-6, "z": 0.2})
    assert NN.gpu_shadow_tau(rec, "rtx5090") == ((5e-6, 0.2), "rtx5090 agreement record")
    bad = dict(GOOD_AGREE, gpu_tolerance={"gain": 1e-7, "z": 0.2})     # unusable: never WIDER, falls to the CPU rule
    tau, src = NN.gpu_shadow_tau(bad, "rtx5090")
    assert tau == NN.GPU_SHADOW_TAU and "unusable" in src
    assert NN.gpu_shadow_tau(None, "rtx4060") == (NN.GPU_SHADOW_TAU, "CPU rule")
    assert NN.gpu_shadow_tau(None, "") == (NN.GPU_SHADOW_TAU, "CPU rule")


@pytest.mark.skipif(importlib.util.find_spec("glm_s1_gpu_agreement") is None,
                    reason="PUBLIC 3.10.0: GpuShadow compares rows with glm_s1_gpu_agreement (the private GPU "
                    "agreement tool, not shipped); the GPU validator it shadows never starts in the public build")
def test_event_1069_is_within_the_rtx5090_tolerance_but_still_reported_against_the_cpu_rule(tmp_path):
    cpu, gpu = str(tmp_path / "cpu.jsonl"), str(tmp_path / "gpu.jsonl")
    _rows(cpu, [(1068, 1.0e-5, 1.2, "commit"), (1069, -2.0e-5, 3.40, "z-veto"), (1070, 1.0e-5, 1.0, "commit")])
    _rows(gpu, [(1068, 1.01e-5, 1.21, "commit"), (1069, -2.0e-5 - 3.11e-6, 3.40 + 0.105, "z-veto"),
                (1070, 1.0e-5 + 9.5e-6, 1.0, "commit")])                 # 1070: beyond even the 5090 tolerance
    tau, src = NN.gpu_shadow_tau(GOOD_AGREE, "rtx5090")
    logs = []
    sh = NN.GpuShadow(gpu, cpu, str(tmp_path / "gpu_shadow"), record=GOOD_AGREE, tau=tau, tau_source=src,
                      log=logs.append)
    by = {e["event"]: e for e in sh.update()}
    assert by[1069]["within"] and not by[1069]["within_cpu_rule"] and not by[1069]["flip"]
    assert not by[1070]["within"] and not by[1070]["within_cpu_rule"]
    assert by[1068]["within"] and by[1068]["within_cpu_rule"]
    s = sh.summary
    assert s["outside_events"] == [1070] and s["outside_cpu_rule_events"] == [1069, 1070]
    assert s["tau"] == [9e-6, 0.3] and s["tau_cpu_rule"] == [3e-6, 0.1] and "registered rtx5090" in s["tau_source"]
    assert all(e["weight"] == 0.0 and e["counted"] is False for e in by.values())     # still shadow: no weight
    assert "2/3 within (gain 9e-06 / z 0.3" in sh.line() and "1/3 within the CPU rule" in sh.line()
    sh2 = NN.GpuShadow(gpu, cpu, str(tmp_path / "gpu_shadow"), record=GOOD_AGREE, tau=tau, tau_source=src)
    assert sh2.update() == [] and sh2.summary["outside_cpu_rule_events"] == [1069, 1070]   # resume keeps both


@pytest.mark.skipif(importlib.util.find_spec("glm_s1_gpu_agreement") is None,
                    reason="PUBLIC 3.10.0: GpuShadow compares rows with glm_s1_gpu_agreement (the private GPU "
                    "agreement tool, not shipped); the GPU validator it shadows never starts in the public build")
def test_a_tolerance_never_hides_a_decision_flip(tmp_path):
    cpu, gpu = str(tmp_path / "cpu.jsonl"), str(tmp_path / "gpu.jsonl")
    _rows(cpu, [(1069, -2.0e-5, 3.40, "z-veto")])
    _rows(gpu, [(1069, -2.0e-5, 3.40, "commit")])                         # identical numbers, different decision
    sh = NN.GpuShadow(gpu, cpu, str(tmp_path / "s"), record=GOOD_AGREE, tau=(9e-6, 0.3), log=lambda m: None)
    (e,) = sh.update()
    assert e["flip"] and sh.summary["flips"] == 1 and sh.summary["flip_events"] == [1069]


def test_record_agreement_attaches_the_registered_tolerance(tmp_path, capsys):
    rep = tmp_path / "rep.json"
    rep.write_text(json.dumps(GOOD_AGREE["report"] | {"events": [1030, 1049]}), encoding="utf-8")
    out = tmp_path / "agr"
    base = ["record-agreement", "--report", str(rep), "--out-dir", str(out)]
    assert NN.main(base + ["--gpu-name", "NVIDIA GeForce RTX 5090"]) == 0
    rec = NN.load_agreement(str(out), "rtx5090")
    assert rec["gpu_tolerance"]["gain"] == 9e-6 and rec["gpu_tolerance"]["z"] == 0.3
    assert "GPU tolerance gain 9e-06 / z 0.3" in capsys.readouterr().out
    assert NN.gpu_shadow_tau(rec, "rtx5090") == ((9e-6, 0.3), "rtx5090 agreement record")
    assert NN.main(base + ["--gpu-name", "NVIDIA GeForce RTX 4060"]) == 0
    assert "gpu_tolerance" not in NN.load_agreement(str(out), "rtx4060")
    assert "none (the CPU rule applies)" in capsys.readouterr().out
    assert NN.main(base + ["--gpu-name", "NVIDIA GeForce RTX 5090", "--gpu-tolerance-gain", "5e-6",
                           "--gpu-tolerance-z", "0.2"]) == 0
    assert NN.load_agreement(str(out), "rtx5090")["gpu_tolerance"]["gain"] == 5e-6
    capsys.readouterr()
    assert NN.main(base + ["--gpu-name", "NVIDIA GeForce RTX 5090", "--gpu-tolerance-gain", "5e-6"]) == 2
    assert NN.main(base + ["--gpu-name", "NVIDIA GeForce RTX 5090", "--gpu-tolerance-gain", "1e-6",
                           "--gpu-tolerance-z", "0.2"]) == 2
    assert "tighter than the CPU rule" in capsys.readouterr().out
    assert NN.load_agreement(str(out), "rtx5090")["gpu_tolerance"]["gain"] == 5e-6    # refusals wrote nothing


def test_gpu_votes_count_refuses_to_start_and_shadow_is_the_default(tmp_path, capsys):
    assert NN.gpu_votes_refusal("shadow", None) is None
    assert "no GPU-specific tolerance" in NN.gpu_votes_refusal("count", GOOD_AGREE)
    with_tol = dict(GOOD_AGREE, gpu_tolerance={"gain": 4e-6, "z": 0.12})
    assert "not built" in NN.gpu_votes_refusal("count", with_tol)
    assert NN.gpu_verdict_weight("count", with_tol) == 0.0
    a = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--workdir",
                       str(tmp_path / "w"), "--index", "0", "--tick", "0", "--allow-temp-workdir"])
    assert a.gpu_votes == "shadow"
    spawned = []
    a.gpu_votes = "count"
    rc = NN.cmd_run(a, spawn=lambda sp: spawned.append(sp) or FakeProc(sp, 1), profile=prof(),
                    selftests={"kat": lambda: (True, "SHARED_ROUND_SELFTEST GO x")})
    assert rc == 7 and spawned == [] and "NO-START --gpu-votes count" in capsys.readouterr().out


@pytest.mark.skipif(importlib.util.find_spec("glm_s1_gpu_agreement") is None,
                    reason="PUBLIC 3.10.0: GpuShadow compares rows with glm_s1_gpu_agreement (the private GPU "
                    "agreement tool, not shipped); the GPU validator it shadows never starts in the public build")
def test_cmd_run_records_gpu_shadow_evidence_without_touching_the_child(tmp_path, capsys, monkeypatch):
    monkeypatch.setattr(NN, "full_validator_available", lambda: True)   # PUBLIC 3.10.0: simulate a tree WITH the
    # private coordinator (the GPU validator path stays in the code; the public build plans light, see
    # test_public_build_plans_light_validator_and_no_gpu_seat)
    agr = tmp_path / "agr"
    agr.mkdir()
    (agr / "rtx5090.json").write_text(json.dumps(GOOD_AGREE), encoding="utf-8")
    cpu, gpu = str(tmp_path / "cpu.jsonl"), str(tmp_path / "gpu.jsonl")
    _rows(cpu, [(1069, -2.0e-5, 3.40, "z-veto")])
    _rows(gpu, [(1069, -2.0e-5 - 3.11e-6, 3.505, "z-veto")])
    att = tmp_path / "att.json"
    att.write_text(json.dumps(["--campaign", "ab" * 8, "--out", gpu, "--probe-full-pool"]))
    a = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--workdir",
                       str(tmp_path / "w"), "--index", "0", "--tick", "0", "--allow-temp-workdir", "--agreement-dir",
                       str(agr), "--attester-args", str(att), "--gpu-shadow-cpu-rows", cpu])
    procs = []
    rc = NN.cmd_run(a, spawn=lambda sp: procs.append(FakeProc(sp, 2)) or procs[-1],
                    profile=prof(gpu_total_gib=31.84, gpu_used_gib=0.3),
                    selftests={"kat": lambda: (True, "SHARED_ROUND_SELFTEST GO x"), "gpu": lambda cap: (True, "ok"),
                               "cpu": lambda m, t: (True, "PASS")}, vram_reader=lambda: (0.3, 31.84))
    assert rc == 0
    out = capsys.readouterr().out
    assert "GPU votes: shadow (weight 0.0)" in out
    # 2026-12-06: the run path uses the registered rtx5090 tolerance (9e-6 / 0.3), so 1069 is within it, and is still
    # reported as outside the CPU rule (it was "gpu_shadow=0/1 within" at the CPU rule before)
    assert "at gain 9e-06 / z 0.3 (registered rtx5090 tolerance" in out
    assert "gpu_shadow=1/1 within (gain 9e-06 / z 0.3" in out and "0/1 within the CPU rule" in out
    lines = open(str(tmp_path / "w" / "gpu_shadow" / "agreement.jsonl"), encoding="utf-8").read().splitlines()
    assert len(lines) == 1 and json.loads(lines[0])["event"] == 1069
    e = json.loads(lines[0])
    assert e["within"] and not e["within_cpu_rule"] and e["weight"] == 0.0
    att_procs = [p for p in procs if p.sp.name == "attester"]
    assert att_procs and not any(p.terminated for p in att_procs)    # the GPU child was not stopped by the shadow
    assert all("--no-publish" in p.sp.argv for p in att_procs)
    pl = json.load(open(str(tmp_path / "w" / "plan.json"), encoding="utf-8"))
    assert pl["validator"]["gpu_votes"] == "shadow"


# ============================================================================================ review fixes (2026-12-05)
class _FakePsProc:
    def __init__(self, ps, pid):
        if pid not in ps.table:
            raise ps.Error()
        self.ps, self.pid = ps, pid

    def create_time(self):
        return self.ps.table[self.pid][1]

    def status(self):
        return "running"

    def children(self, recursive=False):
        assert not recursive                                         # the walk must not use psutil's recursion
        return [_FakePsProc(self.ps, c) for c, (par, _ct) in self.ps.table.items() if par == self.pid]

    def kill(self):
        self.ps.killed.append(self.pid)
        self.ps.table.pop(self.pid, None)


class _FakePs:
    STATUS_ZOMBIE = "zombie"

    class Error(Exception):
        pass

    def __init__(self, table):
        self.table, self.killed = dict(table), []

    def Process(self, pid):
        return _FakePsProc(self, pid)


def test_proc_tree_never_adopts_a_process_whose_dead_parent_pid_was_reused():
    """pid 300 (the owner's app V, started at t=50 by a launcher that has exited) keeps parent pid 200. Later our
    miner (pid 100, t=10) starts a seat that REUSES pid 200 (t=90): V must not count as the seat's child."""
    ps = _FakePs({100: (1, 10.0), 200: (100, 90.0), 300: (200, 50.0), 201: (200, 95.0)})
    t = NN.ProcTree()
    t.ps = ps
    assert t.descendants(100) == [(200, 90.0), (201, 95.0)]

    sup = NN.Supervisor([NN.ChildSpec("miner", ["m"], {})], mode="cpu-full", spawn=lambda sp: None,
                        log=lambda m: None, tree=t, sleep=lambda s: None)
    sup._reap_tree("miner", t.descendants(100))
    assert 300 in ps.table and sorted(ps.killed) == [200, 201]


def test_concurrent_start_check_reserves_a_seat_that_is_still_loading_and_guard_reacts_early():
    rd = {"m": (10.5, T5090)}
    g = NN.VramGuard(lambda: rd["m"], small=False, mode="gpu-concurrent", validator_gib=6.0, seat_gib=7.1,
                     others_gib=10.0)
    assert "owner share" in g.start_refusal(miner_in_gpu=True)      # stage says train, card says the seat is not up
    rd["m"] = (17.1, T5090)                                          # the seat is on the card now
    assert g.start_refusal(miner_in_gpu=True) is None
    rd["m"] = (T5090 - 8.1, T5090)                                   # owner share 8.1: inside the 0.25 guard band
    assert "guard band" in g.check()
    rd["m"] = (T5090 - 8.3, T5090)
    assert g.check() is None


def test_supervisor_failure_never_leaves_children_running(tmp_path, monkeypatch):
    procs = []
    calls = {"n": 0}
    orig = NN.Supervisor.tick

    def boom(self):
        calls["n"] += 1
        if calls["n"] >= 2:
            raise OSError("lease file vanished")
        return orig(self)
    monkeypatch.setattr(NN.Supervisor, "tick", boom)
    a = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--workdir",
                       str(tmp_path / "w"), "--index", "0", "--tick", "0", "--allow-temp-workdir"])
    with pytest.raises(OSError):
        NN.cmd_run(a, spawn=lambda sp: procs.append(FakeProc(sp)) or procs[-1], profile=prof(),
                   selftests={"kat": lambda: (True, "SHARED_ROUND_SELFTEST GO x"), "cpu": lambda m, t: (True, "P")})
    assert procs and all(p.terminated for p in procs)


def test_gpu_selfcheck_runs_in_a_subprocess_and_miner_seats_get_the_owner_share_wait(tmp_path):
    class R:
        def __init__(self, rc, out):
            self.returncode, self.stdout = rc, out
    seen = {}

    def run(cmd, **kw):
        seen["cmd"], seen["env"] = cmd, kw["env"]
        return R(0, "noise\nGPU_SELFCHECK PASS bit-identical twice\n")
    ok, why = NN.gpu_selfcheck_subprocess(2.0, run=run)
    assert ok and why == "PASS bit-identical twice" and "gpu-selfcheck-child" in seen["cmd"]
    assert "CUDA_VISIBLE_DEVICES" not in seen["env"]
    assert NN.gpu_selfcheck_subprocess(2.0, run=lambda c, **k: R(0, "GPU_SELFCHECK FAIL two runs differ"))[0] is False
    assert NN.gpu_selfcheck_subprocess(2.0, run=lambda c, **k: R(1, ""))[0] is False
    a = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--workdir",
                       str(tmp_path / "w"), "--index", "0"])
    big = NN.build_children(NN.plan(prof(gpu_total_gib=T5090, gpu_used_gib=4.0), agreement=None, cpu_repro_ok=True),
                            a, base_env={})
    m = {s.name: s for s in big}["miner"].argv
    assert m[m.index("--owner-share-seat-gib") + 1] == "7.10"
    small = NN.build_children(NN.plan(prof(gpu_name="RTX 4060", gpu_total_gib=8.0), agreement=None, cpu_repro_ok=True),
                              a, base_env={})
    assert "--owner-share-seat-gib" not in {s.name: s for s in small}["miner"].argv


def test_seat_waits_for_the_owner_share_and_never_launches_without_it(tmp_path):
    from sr_net import gpu_seat as GS
    rd = {"m": (26.0, T5090)}
    chk = GS.owner_share_check(7.1, 0.5, mem_fn=lambda: rd["m"])
    assert "owner share" in chk()
    rd["m"] = (5.0, T5090)
    assert chk() is None
    rd["m"] = None
    assert "query failed" in chk()
    assert GS.owner_share_check(7.1, 0.5, mem_fn=lambda: (7.0, 8.0))() is None     # 8 GB class: no owner share
    import _shared_round_fixture  # noqa: F401  (tests path)
    from shared_round_shadow import start_bundle as SB
    sleeps = []
    t = GS.SeatRunnerTrainer("5090", dict(SB.E0_RECIPE, g1_max_mean=400.0, max_hours=5.0), "fp", str(tmp_path),
                             busy_wait_s=0, sleep=sleeps.append, log=lambda m: None,
                             vram_check=lambda: "owner share 7.0 < 8")
    with pytest.raises(RuntimeError, match="owner VRAM share would be breached"):
        t._wait_vram()
    state = {"n": 0}

    def later():
        state["n"] += 1
        return None if state["n"] >= 3 else "not yet"
    t2 = GS.SeatRunnerTrainer("5090", dict(SB.E0_RECIPE, g1_max_mean=400.0, max_hours=5.0), "fp", str(tmp_path),
                              busy_wait_s=3600, sleep=sleeps.append, log=lambda m: None, vram_check=later)
    t2._wait_vram()
    assert state["n"] == 3


def test_validator_only_node_gets_no_miner_even_with_a_gpu():
    """Owner 2026-12-05: on the 12-05 re-run validator-only nodes 2-5 (5090, GPU visible) each started a miner that
    crashed 5x (KeyError on an unbound key). A validator absent from node_bindings must plan NO miner child."""
    import types
    nn = NN
    run_tag = "aio1205-t0"
    addrs = [nn.validator_address(types.SimpleNamespace(validator_key="", index=i), run_tag) for i in range(6)]
    man = {"run_tag": run_tag, "node_bindings": {addrs[0]: ["0xminer0"], addrs[1]: ["0xminer1"]}}
    assert nn.bound_miner_role(man, addrs[0])[0] and nn.bound_miner_role(man, addrs[1])[0]
    for i in range(2, 6):
        ok, why = nn.bound_miner_role(man, addrs[i])
        assert not ok and "validator-only" in why
    assert nn.bound_miner_role({"run_tag": run_tag}, addrs[3]) == (True, None)     # no bindings: unchanged
    # the live 12-05 manifest's two bound validators are exactly validator-0 and validator-1
    import json, os
    p = "D:/neura_node/aio1205-t0/manifest.json"
    if os.path.exists(p):
        with open(p, encoding="ascii") as f:
            assert sorted(json.load(f)["node_bindings"]) == sorted(addrs[:2])


# ============================================================================== PUBLIC 3.10.0: the public build's plan
SEAT_ENV = ("NEURAHASH_SEAT_RUNNER", "NEURAHASH_SEAT_CONFIG_DIR", "NEURAHASH_SEAT_PACK_DIR", "NEURAHASH_SEAT_BASE_DATA",
            "NEURAHASH_SEAT_PROFILE")


def _seat_env(tmp_path, monkeypatch):
    for k in SEAT_ENV:
        monkeypatch.delenv(k, raising=False)
    (tmp_path / "cfg").mkdir()
    (tmp_path / "packs").mkdir()
    (tmp_path / "corpus.jsonl").write_text("{}\n", encoding="utf-8")
    monkeypatch.setenv("NEURAHASH_SEAT_CONFIG_DIR", str(tmp_path / "cfg"))
    monkeypatch.setenv("NEURAHASH_SEAT_PACK_DIR", str(tmp_path / "packs"))
    monkeypatch.setenv("NEURAHASH_SEAT_BASE_DATA", str(tmp_path / "corpus.jsonl"))


def test_public_build_has_light_validator_and_the_public_seat(tmp_path, monkeypatch):
    """This tree is the PUBLIC miner: no private coordinator (full S1 validator); the GPU seat entry is the public
    tools/sr_seat.py, which the plan uses only once its paths are configured on this PC."""
    assert NN.full_validator_available() is False
    assert os.path.basename(NN.gpu_seat_entry("5090")) == "sr_seat.py" == os.path.basename(NN.gpu_seat_entry("4060"))
    for k in SEAT_ENV:
        monkeypatch.delenv(k, raising=False)
    why = NN.gpu_seat_status("5090")
    assert isinstance(why, str) and why.startswith("GPU miner seat not configured") and "NEURAHASH_SEAT_PACK_DIR" in why
    _seat_env(tmp_path, monkeypatch)
    assert NN.gpu_seat_status("5090") is True and NN.gpu_seat_status("4060") is True
    pl = NN.plan(prof(gpu_total_gib=T5090, gpu_used_gib=0.3), agreement=GOOD_AGREE, gpu_selfcheck_ok=True,
                 cpu_repro_ok=True, full_validator=False, gpu_seat=why)
    assert pl["miner"] is None and pl["validator"]["mode"] == "light" and pl["validator"]["device"] == "cpu"
    assert NN.PUBLIC_LIGHT_ONLY in pl["reasons"] and why in pl["reasons"]
    gone = NN.plan(prof(gpu_total_gib=T5090, gpu_used_gib=0.3), full_validator=False, gpu_seat=False)
    assert gone["miner"] is None and any("not in this tree" in r for r in gone["reasons"])
    # positive control: the same box with both parts present plans the GPU validator (the planner is unchanged)
    full = NN.plan(prof(gpu_total_gib=T5090, gpu_used_gib=0.3), agreement=GOOD_AGREE, gpu_selfcheck_ok=True,
                   cpu_repro_ok=True)
    assert full["miner"] is not None and full["validator"]["device"] == "cuda"


def test_public_plan_starts_the_miner_seat_when_the_card_allows_and_refuses_below_the_budget():
    pub = dict(full_validator=False, gpu_seat=True)
    big = NN.plan(prof(gpu_total_gib=T5090, gpu_used_gib=0.3), **pub)
    assert big["miner"] == {"device": "cuda", "vram_cap_gib": NN.MINER_SEAT_GIB, "gpu_class": "rtx5090"}
    assert big["validator"]["mode"] == "light"
    small = NN.plan(prof(gpu_name="NVIDIA GeForce RTX 4060", gpu_total_gib=8.0, gpu_used_gib=0.4), **pub)
    assert small["miner"]["vram_cap_gib"] == NN.SMALL_CARD_CAP_GIB and small["validator"]["mode"] == "light"
    mid = NN.plan(prof(gpu_name="NVIDIA GeForce RTX 3060", gpu_total_gib=12.0, gpu_used_gib=0.5), **pub)
    assert mid["miner"] is None and any(r.startswith("owner share") for r in mid["reasons"])   # 12 - 8 - 0.5 < seat
    busy = NN.plan(prof(gpu_total_gib=T5090, gpu_used_gib=17.0), **pub)
    assert busy["miner"] is None                                    # others hold too much: the owner's 8 GiB wins


def test_public_build_run_starts_light_attester_and_runs_no_gpu_or_cpu_full_selfcheck(tmp_path, capsys, monkeypatch):
    for k in SEAT_ENV:
        monkeypatch.delenv(k, raising=False)                       # the seat is not configured on this PC
    agr = tmp_path / "agr"
    agr.mkdir()
    (agr / "rtx5090.json").write_text(json.dumps(GOOD_AGREE), encoding="utf-8")
    att = tmp_path / "att.json"
    att.write_text(json.dumps(["--campaign", "ab" * 8]))

    def never(*_a):
        raise AssertionError("a full-validator self-check ran in the public build")
    a = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--workdir",
                       str(tmp_path / "w"), "--index", "0", "--tick", "0", "--allow-temp-workdir", "--agreement-dir",
                       str(agr), "--attester-args", str(att)])
    procs = []
    rc = NN.cmd_run(a, spawn=lambda sp: procs.append(FakeProc(sp, 1)) or procs[-1],
                    profile=prof(gpu_total_gib=T5090, gpu_used_gib=0.3, cpu_vendor="intel"),
                    selftests={"kat": lambda: (True, "SHARED_ROUND_SELFTEST GO x"), "gpu": never, "cpu": never})
    assert rc == 0
    pl = json.load(open(str(tmp_path / "w" / "plan.json"), encoding="utf-8"))
    assert pl["validator"]["mode"] == "light" and pl["miner"] is None
    names = sorted(p.sp.name for p in procs)
    assert names == ["attester", "round"]                          # no miner child: the seat is not configured
    assert any(r.startswith("GPU miner seat not configured") for r in pl["reasons"])
    (att_p,) = [p for p in procs if p.sp.name == "attester"]
    assert att_p.sp.argv[1].endswith("glm_s1_attester.py") and att_p.sp.argv[2:5] == ["--mode", "light", "--no-publish"]
    assert NN.PUBLIC_LIGHT_ONLY in capsys.readouterr().out


def test_public_build_gpu_validator_child_refuses(monkeypatch, capsys):
    monkeypatch.setenv("NEURAHASH_SHARED_ROUND", "shadow")
    assert NN.main(["gpu-validator-child", "--", "--mode", "full"]) == 2
    assert "REFUSED: public build" in capsys.readouterr().out


def test_public_build_run_starts_the_gpu_miner_seat_child_when_configured(tmp_path, capsys, monkeypatch):
    (tmp_path / "seat").mkdir()
    _seat_env(tmp_path / "seat", monkeypatch)
    a = NN.parse_args(["run", "--manifest", "m.json", "--manifest-sha", "s", "--relay", "dir:x", "--workdir",
                       str(tmp_path / "w"), "--index", "0", "--tick", "0", "--allow-temp-workdir"])
    procs = []
    rc = NN.cmd_run(a, spawn=lambda sp: procs.append(FakeProc(sp, 1)) or procs[-1],
                    profile=prof(gpu_total_gib=T5090, gpu_used_gib=0.3),
                    selftests={"kat": lambda: (True, "SHARED_ROUND_SELFTEST GO x")})
    assert rc == 0
    (m,) = [p for p in procs if p.sp.name == "miner"]
    assert "--trainer" in m.sp.argv and m.sp.argv[m.sp.argv.index("--trainer") + 1] == "gpu" and m.sp.gpu
    assert "--owner-share-seat-gib" in m.sp.argv                   # >= 9 GiB card: the owner's 8 GiB is checked per seat
    pl = json.load(open(str(tmp_path / "w" / "plan.json"), encoding="utf-8"))
    assert pl["miner"]["device"] == "cuda" and pl["validator"]["mode"] == "light"
