"""Coordinator-free shared round (tools/sr_net): CPU only, numpy fixture trainer, an in-process FAKE relay.

There is NO central process in these tests: every node (2-3 miners, 3 validators) is its own object with its own
directory and key; the only thing they share is the relay. The test "scheduler" just calls each node's step() in turn
and moves a fake clock when nobody can make progress; it passes nothing between nodes.

Covers: identical finalized records + theta root on every node (and the same model as the central shadow harness);
a spare; a missing replica -> VOID and the next round proceeds; a x3 forged leaf is dropped by the screen; restart of
every node mid-round; a late joiner; the finality rule; relay ownership; the GPU seat launcher's pure parts; KAT GO.
"""
import json
import os
import subprocess
import sys

import numpy as np
import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE, os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("NEURAHASH_SHARED_ROUND", "shadow")

from neura_l1 import shared_round as SR  # noqa: E402
import _shared_round_fixture as F  # noqa: E402
from shared_round_shadow import anchor as AN  # noqa: E402
from shared_round_shadow import round_driver as RD  # noqa: E402
from shared_round_shadow import seat_adapter as SA  # noqa: E402
from shared_round_shadow import start_bundle as SB  # noqa: E402
from sr_net import core as C  # noqa: E402
from sr_net import gpu_seat as G  # noqa: E402
from sr_net.miner import MinerNode  # noqa: E402
from sr_net import tau as TAU  # noqa: E402
from sr_net.relay import FakeRelay, Refused, RelayError, Store, doc_name  # noqa: E402
from sr_net.validator import ValidatorNode  # noqa: E402

GPU_5090, GPU_4060 = "RTX 5090", "RTX 4060"
D1, D3, GRACE = 100, 200, 10


class Clock:
    def __init__(self):
        self.t = 1_000_000.0

    def __call__(self):
        return self.t


class FixtureTrainer:
    """The harness tests' fixture seat: a 5090 computes in fp32, any other device with bf16 matmul inputs."""

    def __init__(self):
        self.calls = 0

    def __call__(self, job):
        self.calls += 1
        d, st_after, _ = F.inner_train(F.task(), job.theta, job.rows, job.h_steps, rows_per_step=job.rows_per_step,
                                       state=job.start_state, bf16_inputs=job.device != GPU_5090)
        return SA.SeatOutput(leaf=d, state_after=st_after, n_rows=len(job.rows), fingerprint=F.fingerprint(job.device),
                             meta={"device": job.device})


class Net:
    """Builds the nodes. It holds them only so the test can step them and re-create them (a restart)."""

    def __init__(self, tmp, n_miners=2, campaign="srnet-t", seed="stub-lane", min_final=3, k=1, tau_hist=None):
        self.tmp, self.clock, self.relay = str(tmp), Clock(), FakeRelay()
        self.theta0, _ = F.task().warm_start()
        self.maccts = [F.key(i) for i in range(n_miners)]
        self.ms = [a.address.lower() for a in self.maccts]
        self.vaccts = F.validators()
        n50 = 1 if n_miners <= 3 else n_miners // 2
        self.device = {m: (GPU_5090 if i < n50 else GPU_4060) for i, m in enumerate(self.ms)}
        classes = {m: F.gpu_class(g) for m, g in self.device.items()}
        fps = {F.gpu_class(g): F.fingerprint(g) for g in set(self.device.values())}
        prm = SR.make_params(param_spec=SR.param_spec_of(self.theta0), validators=[v.address for v in self.vaccts],
                             k=k, n_agg=0, d_commit=D1, d_close=D3, receipt_grace=GRACE, h_steps=5, rows_per_step=8,
                             epoch_beacon="cd" * 32, band=dict(SR.KEPT_STATE_SCREEN_BAND), max_screen_seats=1)
        self.params = prm
        cfg = SR.make_config(campaign, SR.theta_root(self.theta0), self.ms, prm)
        self.manifest = C.make_manifest(campaign=campaign, run_tag="t-" + campaign, config=cfg,
                                        genesis_ref=F.FINAL_REF, anchor_seed=seed, classes=classes, fingerprints=fps,
                                        n_rows=len(F.task().rows), min_final_validators=min_final, close_wait_s=30,
                                        tau_hist=tau_hist)
        self.pin = C.manifest_sha(self.manifest)
        self.trainers = {m: FixtureTrainer() for m in self.ms}
        self.tamper = {}
        self.miners, self.validators = {}, {}
        for a in self.maccts:
            self.start_miner(a.address.lower())
        for v in self.vaccts:
            self.start_validator(v.address.lower())

    def camp(self):
        return C.Campaign(self.manifest, self.pin)

    def start_miner(self, m, sub="m"):
        acct = [a for a in self.maccts if a.address.lower() == m][0]
        self.miners[m] = MinerNode(self.camp(), acct, self.relay, os.path.join(self.tmp, sub + m[2:10]),
                                   self.trainers[m], device=self.device[m], tamper=self.tamper.get(m),
                                   clock=self.clock, selftest=False, theta0=self.theta0)
        return self.miners[m]

    def start_validator(self, v):
        acct = [a for a in self.vaccts if a.address.lower() == v][0]
        self.validators[v] = ValidatorNode(self.camp(), acct, self.relay, os.path.join(self.tmp, "v" + v[2:10]),
                                           clock=self.clock, selftest=False, theta0=self.theta0)
        return self.validators[v]

    def nodes(self, skip=()):
        return [n for k, n in list(self.miners.items()) + list(self.validators.items()) if k not in skip]

    def run_to(self, r, skip=(), max_passes=400, dt=7.0):
        """Step every node in turn until all of them adopted round r. The clock moves only when a whole pass made
        no progress (so deadlines pass exactly when somebody is absent)."""
        for _ in range(max_passes):
            live = self.nodes(skip)
            if all(n.tip["r"] >= r for n in live):
                return
            before = (self.relay.puts, tuple(n.tip["r"] for n in live))
            for n in live:
                try:
                    n.step()
                except RelayError:                          # a node's loop outlives a relay error (sr_miner.run_node)
                    pass
            if before == (self.relay.puts, tuple(n.tip["r"] for n in live)):
                self.clock.t += dt
        raise AssertionError("round %d not reached: %s" % (r, [n.status() for n in self.nodes(skip)]))

    def roles(self, prev):
        return self.camp().round(prev)[2]

    def same_chain(self, skip=()):
        ns = self.nodes(skip)
        shas = {tuple(SR.record_sha(x) for x in n.chain) for n in ns}
        roots = {SR.theta_root(n.theta) for n in ns}
        assert len(shas) == 1 and len(roots) == 1, "nodes disagree"
        assert roots == {ns[0].tip["theta_next_root"]}
        return ns[0].chain

    def close_body(self, r):
        n = next(iter(self.validators.values()))
        _anc, hd, _roles = n.c.round(n.chain[r - 1])
        return n.store.get_doc(hd["closer"], "close", r)["body"], hd


def x3(leaf):
    return {k: SR.fp32_to_bf16(SR.bf16_to_fp32(v) * np.float32(3.0)) for k, v in leaf.items()}


# ------------------------------------------------------------------------------------------------ the main claim
def test_two_miners_three_validators_same_final_records_and_theta_without_any_central_process(tmp_path):
    net = Net(tmp_path)
    net.run_to(4)
    chain = net.same_chain()
    assert [rec["status"] for rec in chain] == ["genesis", "commit", "commit", "commit", "commit"]
    assert all(rec["voids"] == 0 for rec in chain)
    n0 = next(iter(net.miners.values()))
    assert SR.check_chain(chain, n0.c.config, n0.c.pinned, [n0.c.anchor(r) for r in range(1, 5)])
    for r in range(1, 5):                                   # every record carries a full certificate on every node
        for n in net.nodes():
            assert n.c.is_final(SR.record_sha(n.chain[r]), r, n.certs[r]) and len(n.certs[r]) == 3
    assert net.clock.t - 1_000_000.0 < D1                   # nobody waited for a deadline: phases advanced early
    for v in net.validators.values():                       # each validator wrote its OWN reading of every round
        rows = [json.loads(x) for x in open(os.path.join(v.dir, "rounds.jsonl"), encoding="ascii")]
        assert [x["r"] for x in rows] == [1, 2, 3, 4] and all(x["status"] == "commit" for x in rows)
        assert all(len(x["pairs"]) == 1 and x["pairs"][0]["pass"] and x["pairs"][0]["cosine"] > 0.99
                   and not x["pairs"][0]["bit_identical"] for x in rows)
    # the SAME model as the central shadow harness (R18's driver shape) on the same campaign, anchor and trainer
    lane_tr = FixtureTrainer()

    def central(job):                                       # the central lane names devices itself
        return lane_tr(job)
    prm0 = dict(net.params, receipt_grace=0)                # the central lane closes at D3 sharp (its fixed times)
    cfg, prev, pin = RD.genesis("srnet-t", net.theta0, net.ms, prm0, F.FINAL_REF)
    lane = RD.ShadowLane(campaign="srnet-t", accts={a.address.lower(): a for a in net.maccts}, validators=net.vaccts,
                         params=prm0, provider=AN.StubAnchorProvider(
                             "srnet-t", net.ms, classes={m: F.gpu_class(g) for m, g in net.device.items()}),
                         trainer=central, theta=net.theta0, prev=prev, states={}, devices=net.device, config=cfg,
                         pinned_sha=pin)
    lane.n_rows = len(F.task().rows)
    entries = lane.run(4)
    assert [e["lineage"]["theta_next_root"] for e in entries] == [rec["theta_next_root"] for rec in chain[1:]]
    assert [rec["states"] for rec in lane.chain[1:]] == [rec["states"] for rec in chain[1:]]


def test_three_miners_one_is_a_spare_and_everyone_converges(tmp_path):
    net = Net(tmp_path, n_miners=3, campaign="srnet-3")
    roles = net.roles(net.camp().genesis)
    assert sorted(ro for ro, _s in roles.values()) == ["contributor", "replica", "spare"]
    net.run_to(3)
    chain = net.same_chain()
    assert [rec["status"] for rec in chain[1:]] == ["commit"] * 3
    assert sum(t.calls for t in net.trainers.values()) == 9          # every seated miner trained once per round


# ------------------------------------------------------------------------------------------------ faults
def test_missing_replica_makes_the_round_void_and_the_next_round_proceeds(tmp_path):
    net = Net(tmp_path, campaign="srnet-void")
    roles = net.roles(net.camp().genesis)
    replica = [m for m, (ro, _s) in roles.items() if ro == "replica"][0]
    net.run_to(1, skip=(replica,))                          # the replica's PC is off for the whole round
    chain = net.same_chain(skip=(replica,))
    assert chain[1]["status"] == "void" and chain[1]["voids"] == 1
    assert chain[1]["theta_next_root"] == chain[0]["theta_next_root"] and chain[1]["states"] == {}
    body, _hd = net.close_body(1)
    assert body["status"] == "void" and "quorum" in body["reason"]
    assert net.clock.t - 1_000_000.0 > D1                   # this time the deadline did the work
    net.run_to(2)                                           # the replica is back: it syncs the void, then works
    chain = net.same_chain()
    assert chain[2]["status"] == "commit" and chain[2]["voids"] == 0
    assert chain[2]["theta_next_root"] != chain[1]["theta_next_root"]


def test_forged_x3_contribution_is_rejected_by_the_screen_and_all_validators_agree(tmp_path):
    net = Net(tmp_path, campaign="srnet-x3")
    roles = net.roles(net.camp().genesis)
    contrib = [m for m, (ro, _s) in roles.items() if ro == "contributor"][0]
    net.tamper[contrib] = x3
    net.start_miner(contrib)                                # the dishonest miner scales its leaf by 3
    net.run_to(1)
    chain = net.same_chain()
    assert chain[1]["status"] == "void" and chain[1]["theta_next_root"] == chain[0]["theta_next_root"]
    body, hd = net.close_body(1)
    assert [d["reason"] for d in body["dropped"]] == ["band_fail"] and body["faults"] == []
    for v in net.validators.values():                       # each validator voted on its OWN re-derivation
        assert v.certs[1] and not (v.ctx or {}).get("disagree")
        row = json.loads(open(os.path.join(v.dir, "rounds.jsonl"), encoding="ascii").readline())
        assert row["status"] == "void" and not row["pairs"][0]["pass"] and row["pairs"][0]["rel_l2"] > 0.5
        assert row["pairs"][0]["cosine"] > 0.99             # x3 keeps the direction: the rel-L2 clause catches it
    del net.tamper[contrib]
    net.start_miner(contrib)
    net.run_to(2)
    assert net.same_chain()[2]["status"] == "commit"


def test_a_validator_never_votes_for_a_close_it_cannot_rederive(tmp_path):
    net = Net(tmp_path, campaign="srnet-forge")
    hd = net.camp().round(net.camp().genesis)[1]
    closer = net.validators[hd["closer"]]
    others = [v for k, v in net.validators.items() if k != hd["closer"]]
    for _ in range(60):                                     # run until the honest close is published
        for n in net.nodes():
            n.step()
        if closer.store.get_doc(closer.me, "close", 1):
            break
    body = closer.store.get_doc(closer.me, "close", 1)["body"]
    assert body["status"] == "commit"
    forged = dict(body, theta_next_root="11" * 32)          # the closer of record turns dishonest
    closer.store._last.clear()
    closer.store.put_doc("close", 1, {"body": forged})
    for v in others:
        v.blobs, v._last_try = dict(v.blobs), None
        v.store._doc_cache.clear()
        assert v.step() == "disagree" and v.ctx["voted"] is None
    assert all(n.tip["r"] == 0 for n in others)             # no certificate can form: the round stalls, never forks


# ------------------------------------------------------------------------------------------------ restart / join
def test_restart_of_every_node_mid_round_resumes_without_retraining_or_equivocation(tmp_path):
    net = Net(tmp_path, campaign="srnet-rs")
    roles = net.roles(net.camp().genesis)
    net.validators[net.camp().round(net.camp().genesis)[1]["closer"]].step()     # the closer opens round 1
    for _ in range(40):                                     # stop when every miner has committed, nobody revealed
        for n in net.miners.values():
            n.step()
        if all((n.ctx or {}).get("stage") == "reveal" for n in net.miners.values()):
            break
    assert all((n.ctx or {}).get("stage") == "reveal" for n in net.miners.values())
    for v in net.validators.values():
        v.step()                                            # validators are mid-round too (header / commit phase)
    calls = {m: t.calls for m, t in net.trainers.items()}
    commits = {m: n.ctx["commit"] for m, n in net.miners.items()}
    for m in list(net.miners):                              # every process dies and starts again from its directory
        net.start_miner(m)
    for v in list(net.validators):
        net.start_validator(v)
    assert all(n.ctx and n.ctx["stage"] == "reveal" for n in net.miners.values())
    net.run_to(1)
    chain = net.same_chain()
    assert chain[1]["status"] == "commit" and chain[1]["faults"] == []
    assert {m: t.calls for m, t in net.trainers.items()} == calls          # nobody retrained
    body, _hd = net.close_body(1)
    assert body["refused"] == [] and len(body["included"]) == 1
    assert {m: n.store.get_doc(m, "commit", 1)["commit"] for m, n in net.miners.items()} == commits
    # a second restart AFTER finality: the stored chain, certificates and theta are re-checked and accepted
    m0 = net.start_miner(net.ms[0])
    assert m0.tip["r"] == 1 and SR.theta_root(m0.theta) == chain[1]["theta_next_root"]
    net.run_to(2)
    assert net.same_chain()[2]["status"] == "commit"
    assert len(roles) == 2


def test_late_joiner_with_an_empty_directory_reaches_the_same_chain_and_theta(tmp_path):
    net = Net(tmp_path, campaign="srnet-join")
    net.run_to(3)
    chain = net.same_chain()
    late = net.start_miner(net.ms[1], sub="late")           # same key, a wiped disk
    assert late.tip["r"] == 0
    late.step()
    assert [SR.record_sha(x) for x in late.chain] == [SR.record_sha(x) for x in chain]
    assert SR.theta_root(late.theta) == chain[3]["theta_next_root"]
    # its kept optimizer state is gone: it rejoins from the fresh init, as the protocol allows, and rounds go on
    net.run_to(5)
    chain = net.same_chain()
    assert [rec["status"] for rec in chain[4:]] == ["commit", "commit"]


def test_theta_checkpoint_serves_a_joiner_when_the_leaves_are_gone(tmp_path):
    net = Net(tmp_path, campaign="srnet-ck")
    net.run_to(2)
    chain = net.same_chain()
    for m in net.ms:                                        # the miners' reveal documents were reaped
        for r in (1, 2):
            net.relay.hidden.add(doc_name(m, net.manifest["run_tag"], "reveal", r))
    late = net.start_miner(net.ms[0], sub="late")
    late.blobs = {}
    late.step()
    assert late.tip["r"] == 2 and SR.theta_root(late.theta) == chain[2]["theta_next_root"]


# ------------------------------------------------------------------------------------------------ finality / relay
def test_finality_rule_strict_stake_majority_and_at_least_three_validators(tmp_path):
    net = Net(tmp_path, campaign="srnet-fin")
    c = net.camp()
    rec = c.genesis
    sha = SR.record_sha(rec)
    votes = [c.vote(v, rec) for v in net.vaccts]
    assert c.is_final(sha, 0, votes)
    assert not c.is_final(sha, 0, votes[:2])                # 2 of 3 is a stake majority but fewer than 3 validators
    assert not c.is_final(sha, 0, votes[:2] + [votes[0]])   # a repeated vote is one validator
    assert not c.is_final(sha, 0, votes[:2] + [c.vote(F.key(0), rec)])       # a miner's signature is not a vote
    assert not c.is_final("22" * 32, 0, votes) and not c.is_final(sha, 1, votes)
    bad = dict(votes[2], body=dict(votes[2]["body"], validator=votes[0]["body"]["validator"]))
    assert not c.is_final(sha, 0, votes[:2] + [bad])
    # stake weights: one validator with most of the stake is NOT enough (min 3), and 3 small ones below half fail
    m5 = dict(net.manifest, validator_stakes=dict(zip(sorted(net.manifest["validator_stakes"]), (10, 1, 1))))
    c5 = C.Campaign(m5)
    big = sorted(net.manifest["validator_stakes"])[0]
    v5 = [c5.vote(v, rec) for v in net.vaccts]
    assert c5.is_final(sha, 0, v5)
    assert not c5.is_final(sha, 0, [x for x in v5 if x["body"]["validator"] != big])
    with pytest.raises(ValueError):
        C.Campaign(net.manifest, expect_sha="00" * 32)      # a node pins the manifest it was given


def test_relay_namespace_is_owned_and_foreign_or_unsigned_documents_are_ignored(tmp_path):
    net = Net(tmp_path, campaign="srnet-own")
    c = net.camp()
    val, miner = net.vaccts[0], net.maccts[0]
    tag = net.manifest["run_tag"]
    s, sv = Store(net.relay, miner, tag), Store(net.relay, val, tag)
    # THE RELAY'S NAME TIER (measured live 2026-12-03): a signer may name only under pub/, cg/, miners/
    assert doc_name(miner.address, tag, "commit", 7) == "miners/%s/srnet/%s/commit_r0007" % (miner.address.lower(), tag)
    for bad in ("eph/%s/%s/commit_r0001" % (miner.address.lower(), tag), "srnet/x", "tracker/x", "miners/" + "x" * 300):
        with pytest.raises(Refused):
            net.relay.put(miner, b"{}", name=bad)
    for good in ("pub/x", "cg/x", doc_name(miner.address, tag, "probe", 1)):
        net.relay.put(miner, b"{}", name=good)
    # first-writer ownership: the owner rebinds, nobody else can
    sv.put_doc("final", 1, {"a": 1})
    with pytest.raises(Refused):
        net.relay.put(miner, b"{}", name=doc_name(val.address, tag, "final", 1))
    assert s.get_doc(val.address.lower(), "final", 1) == {"a": 1}
    # an UNCLAIMED name under the validator's prefix can be squatted on a first-writer-only relay: readers ignore the
    # squatter's document (wrong owner); the validator's own write is then refused (liveness, never a forgery)
    net.relay.put(miner, b'{"forged":1}', name=doc_name(val.address, tag, "final", 2))
    assert s.get_doc(val.address.lower(), "final", 2) is None
    with pytest.raises(Refused):
        sv.put_doc("final", 2, {"a": 2})
    strict = FakeRelay(self_prefix=True)                    # a relay with a self-prefix policy refuses the squat itself
    with pytest.raises(Refused):
        strict.put(miner, b"{}", name=doc_name(val.address, tag, "final", 2))
    strict.put(val, b"{}", name=doc_name(val.address, tag, "final", 2))
    # a relay that LIES about a binding (wrong owner) is ignored too
    net.relay.names[doc_name(val.address, tag, "final", 3)] = {"sha256": net.relay.put(miner, b"{}"), "size": 2,
                                                             "owner": miner.address.lower()}
    assert s.get_doc(val.address.lower(), "final", 3) is None
    # blobs are checked against the PROTOCOL hash: corrupted bytes read as unavailable
    sha, parts = s.put_blob(b"abc" * 10)
    net.relay.objects[sha] = b"xyz" * 10
    assert s.get_blob(sha, parts) is None
    # multi-part blobs reassemble and verify
    s2 = Store(net.relay, miner, tag, part_bytes=7)
    sha2, parts2 = s2.put_blob(b"0123456789abcdefghij")
    assert len(parts2) == 3 and s2.get_blob(sha2, parts2) == b"0123456789abcdefghij" and s2.get_blob(sha2) is None
    # tensor packing is the protocol's own hash stream
    th = net.theta0
    assert SR._sha(C.pack_tensors(th, np.float32)) == SR.theta_root(th)
    back = C.unpack_tensors(C.pack_tensors(th, np.float32), c.params["param_spec"], np.float32)
    assert SR.theta_root(back) == SR.theta_root(th) and C.unpack_tensors(b"junk", c.params["param_spec"], np.float32) is None
    # GC: a node deletes its OWN documents that fell out of the newest 30 rounds, nothing else
    for r in range(1, 41):
        s.put_doc("commit", r, {"r": r})
        sv.put_doc("receipts", r, {"r": r})
        gone = s.release_below(r)
        assert all(n.startswith("miners/%s/" % miner.address.lower()) for n in gone)
    assert s.get_doc(miner.address.lower(), "commit", 9) is None and s.get_doc(miner.address.lower(), "commit", 7) is None
    assert s.get_doc(miner.address.lower(), "commit", 10) == {"r": 10}
    assert s.get_doc(miner.address.lower(), "commit", 40) == {"r": 40}
    assert sv.get_doc(val.address.lower(), "receipts", 1) == {"r": 1}       # another writer's documents are untouched
    with pytest.raises(Refused):
        net.relay.delete(miner, doc_name(val.address, tag, "receipts", 1))


def test_phase_notes_are_signed_and_bound_to_the_header(tmp_path):
    net = Net(tmp_path, campaign="srnet-note")
    c = net.camp()
    hd = c.round(c.genesis)[1]
    v = net.vaccts[0]
    n = c.note(v, hd, "reveal")
    assert c.note_phase(n, hd, v.address.lower()) == "reveal"
    assert c.note_phase(n, hd, net.vaccts[1].address.lower()) is None
    assert c.note_phase(dict(n, body=dict(n["body"], phase="close")), hd, v.address.lower()) is None
    hd2 = dict(hd, r=hd["r"] + 1)
    assert c.note_phase(n, hd2, v.address.lower()) is None
    # a miner does not reveal on fewer than a quorum of notes
    roles = net.roles(c.genesis)
    for _ in range(10):
        for m in net.miners.values():
            m.step()
    assert all(m.ctx is None for m in net.miners.values())  # no signed header yet: nobody even trains
    hd_closer = net.validators[hd["closer"]]
    hd_closer.step()                                        # the closer opens the round; ONE validator is live
    for _ in range(10):
        for m in net.miners.values():
            m.step()
        hd_closer.step()
    assert all(m.ctx["stage"] == "reveal" for m in net.miners.values())
    assert c.note_phase(hd_closer.ctx["notes"][0], hd, hd_closer.me) == "reveal"
    assert not any(net.relay.name(doc_name(m, net.manifest["run_tag"], "reveal", 1)) for m in roles)


# ------------------------------------------------------------------------------------------------ GPU seat launcher
def test_gpu_seat_launcher_pure_parts_and_artefact_check(tmp_path):
    assert G.gpu_busy(None, ("srbminer",)) is True                           # a failed query is never "free"
    assert G.gpu_busy(["1234, C:\\x\\SRBMiner-MULTI.exe"], ("srbminer",)) is True
    assert G.gpu_busy(["77, C:\\Python313\\python.exe"], ("srbminer",)) is False
    assert G.gpu_busy([], ("srbminer",)) is False

    class P:
        returncode, stdout = 0, "12, C:\\a\\SRBMiner-MULTI.exe\r\n34, python.exe\r\n"
    assert G.gpu_process_names(run=lambda *a, **k: P()) == ["12, C:\\a\\SRBMiner-MULTI.exe", "34, python.exe"]
    P.returncode = 9
    assert G.gpu_process_names(run=lambda *a, **k: P()) is None

    theta = {"p0000": np.arange(6, dtype=np.float32).reshape(2, 3) / 8}
    spec = SR.param_spec_of(theta)
    recipe = dict(SB.E0_RECIPE)
    fp = F.fingerprint("RTX 4060")
    job = SA.SeatJob(r=3, miner=F.addr(0), role="contributor", seat=1, device="4060", holder_device=F.addr(0),
                     theta=theta, start_state=SR.fresh_state(spec), start_state_sha=SR.init_state_id(spec),
                     rows=list(range(18 * 2)), h_steps=2, rows_per_step=18)
    seen = {}

    def spawn(cmd, **kw):                                   # stands for the real seat: writes the output npz
        seen["cmd"], seen["env"] = cmd, kw["env"]
        b = SB.read_bundle(cmd[cmd.index("--bundle") + 1])
        leaf = {"p0000": SR.fp32_to_bf16(np.full((2, 3), 0.25, np.float32))}
        st = {"t": 2, "m": {"p0000": np.ones((2, 3), np.float32)}, "v": {"p0000": np.ones((2, 3), np.float32)}}
        out = SA.SeatOutput(leaf=leaf, state_after=st, n_rows=36, fingerprint=None,
                            meta={"bundle_id": seen.get("bid", b.bundle_id), "leaf_sha": SR.leaf_sha(leaf),
                                  "start_state_sha": b.manifest["start_state_sha"]})
        od = cmd[cmd.index("--out-dir") + 1]
        SA.save_seat_output(os.path.join(od, SA.seat_file_name(3, 1, "contributor", F.addr(0))), out)

        class R:
            returncode = 0
        return R()

    waits = []
    names = iter([None, ["1, SRBMiner-MULTI.exe"], ["2, python.exe"]])
    tr = G.SeatRunnerTrainer("4060", recipe, fp, str(tmp_path), python="PY", spawn=spawn,
                             busy_patterns=("srbminer",), names_fn=lambda: next(names), sleep=waits.append,
                             log=lambda m: None)
    out = tr(job)
    assert len(waits) == 2                                  # waited through the failed query and the busy GPU
    assert seen["cmd"][:5] == ["PY", G.ENTRY["4060"], "run", "--box", "4060"]
    assert seen["env"]["NEURAHASH_SHARED_ROUND"] == "shadow" and "CUDA_VISIBLE_DEVICES" not in seen["env"]
    assert out.meta["leaf_sha"] == SR.leaf_sha(out.leaf)
    seen["bid"] = "00" * 32                                 # an output made from another bundle is refused
    tr2 = G.SeatRunnerTrainer("4060", recipe, fp, str(tmp_path / "b"), python="PY", spawn=spawn, log=lambda m: None)
    with pytest.raises(RuntimeError):
        tr2(job)


# ------------------------------------------------------------------------------------------------ self-test gate
def test_kat_selftest_prints_go_and_a_node_runs_it_at_start(tmp_path):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1")
    env.pop("NEURAHASH_SHARED_ROUND", None)
    p = subprocess.run([sys.executable, "-m", "neura_l1.shared_round_selftest"], cwd=ROOT, env=env,
                       capture_output=True, encoding="utf-8", errors="replace", timeout=300)
    assert p.returncode == 0 and "SHARED_ROUND_SELFTEST GO" in p.stdout
    net = Net(tmp_path, campaign="srnet-kat")
    v = net.vaccts[0]
    node = ValidatorNode(net.camp(), v, net.relay, str(tmp_path / "vkat"), clock=net.clock, theta0=net.theta0)
    assert node.tip["r"] == 0                               # selftest=True (the default) passed inside the node
    os.environ["NEURAHASH_SHARED_ROUND"] = "off"
    try:
        with pytest.raises(RuntimeError):
            C.Campaign(net.manifest)                        # default OFF: nothing runs without the shadow flag
    finally:
        os.environ["NEURAHASH_SHARED_ROUND"] = "shadow"


# ------------------------------------------------------------------------------------------------ really independent
def test_five_threads_on_the_real_clock_converge(tmp_path):
    """Each node loops in its own thread on wall-clock time: no shared scheduler, no fake clock."""
    import threading
    import time as _time
    net = Net(tmp_path, campaign="srnet-thr")
    for n in net.nodes():
        n.clock = _time.time
    stop, errs = threading.Event(), []

    def loop(n):
        try:
            while not stop.is_set() and n.tip["r"] < 3:
                n.step()
                _time.sleep(0.01)
        except Exception as e:                              # noqa: BLE001
            errs.append(repr(e))

    ths = [threading.Thread(target=loop, args=(n,), daemon=True) for n in net.nodes()]
    for t in ths:
        t.start()
    for t in ths:
        t.join(120)
    stop.set()
    assert not errs and all(n.tip["r"] >= 3 for n in net.nodes()), (errs, [n.status() for n in net.nodes()])
    chain = [n.chain[:4] for n in net.nodes()]
    assert len({tuple(SR.record_sha(x) for x in c) for c in chain}) == 1
    assert [rec["status"] for rec in chain[0][1:]] == ["commit"] * 3


def test_five_separate_os_processes_no_central_driver_identical_chains(tmp_path):
    """2 miners + 3 validators as FIVE OS PROCESSES of tools/sr_miner.py sharing only a relay directory. The test
    starts them and waits; it sends them nothing. Then `verdict` over their five local chains must print GOOD."""
    cli = os.path.join(ROOT, "tools", "sr_miner.py")
    env = dict(os.environ, NEURAHASH_SHARED_ROUND="shadow", CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1",
               PYTHONIOENCODING="utf-8")
    man = str(tmp_path / "manifest.json")
    g = subprocess.run([sys.executable, cli, "genesis", "--fixture", "--out", man, "--campaign", "srnet-proc",
                        "--run-tag", "proc-1", "--miners", "miner-5090=5090,miner-4060=4060", "--h-steps", "3",
                        "--d-commit", "120", "--d-close", "240", "--grace", "5", "--close-wait", "20"],
                       env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=300)
    assert g.returncode == 0, g.stdout + g.stderr
    sha = [ln.split()[1] for ln in g.stdout.split("\n") if ln.startswith("MANIFEST_SHA ")][0]
    relay = "dir:" + str(tmp_path / "relay")
    common = ["--manifest", man, "--manifest-sha", sha, "--relay", relay, "--fixture-theta", "--poll", "0.2",
              "--max-round", "2"]
    jobs = [("miner", "miner-5090", ["--trainer", "fixture", "--box", "5090"]),
            ("miner", "miner-4060", ["--trainer", "fixture", "--box", "4060"])] + \
           [("validator", "validator-%d" % i, []) for i in range(3)]
    procs, dirs, logs = [], [], []
    try:
        for role, label, extra in jobs:
            wd = str(tmp_path / label)
            lf = open(str(tmp_path / (label + ".out")), "w", encoding="utf-8")
            logs.append(lf)
            dirs.append(wd)
            procs.append(subprocess.Popen([sys.executable, cli, role, "--test-key", label, "--workdir", wd] + common
                                          + extra, env=env, stdout=lf, stderr=subprocess.STDOUT))
        for p in procs:
            p.wait(240)
    finally:
        for p in procs:
            if p.poll() is None:
                p.kill()                                    # only processes this test started
        for lf in logs:
            lf.close()
    outs = [open(str(tmp_path / (label + ".out")), encoding="utf-8").read() for _r, label, _e in jobs]
    assert all(p.returncode == 0 for p in procs), outs
    exits = [[ln for ln in o.split("\n") if ln.startswith("SR_NODE_EXIT ")] for o in outs]
    assert all(len(e) == 1 and " tip=2 " in e[0] for e in exits), exits
    assert len({e[0].split("record=")[1] for e in exits}) == 1          # same record AND theta on all five
    v = subprocess.run([sys.executable, cli, "verdict", "--rounds", "2"] + dirs, env=env, capture_output=True,
                       encoding="utf-8", errors="replace", timeout=120)
    assert v.returncode == 0 and "SR_NET_VERDICT GOOD 5 nodes, 2 identical records, 2 commits" in v.stdout, v.stdout
    off = subprocess.run([sys.executable, cli, "validator", "--test-key", "validator-0", "--workdir", dirs[2]]
                         + common, env=dict(env, NEURAHASH_SHARED_ROUND="off"), capture_output=True,
                         encoding="utf-8", errors="replace", timeout=120)
    assert off.returncode == 2 and "REFUSED" in off.stdout              # default OFF
    lan = subprocess.run([sys.executable, cli, "validator", "--test-key", "validator-0", "--workdir", dirs[2],
                          "--manifest", man, "--manifest-sha", sha, "--relay", "http://192.168.23.38:8710"],
                         env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=120)
    assert lan.returncode != 0 and "WAN-only" in (lan.stdout + lan.stderr)


def test_verdict_rule_reads_good_bad_incomplete():
    sys.path.insert(0, os.path.join(ROOT, "tools"))
    import sr_miner as CLI
    a = [{"r": 1, "status": "commit", "theta_next_root": "aa" * 32}, {"r": 2, "status": "void",
                                                                     "theta_next_root": "aa" * 32}]
    assert CLI.verdict([a, list(a)], 2, 1)[0] == "GOOD"
    assert CLI.verdict([a, list(a)], 2, 2)[0] == "INCOMPLETE"           # a void is not a committed round
    assert CLI.verdict([a, a[:1]], 2, 1)[0] == "INCOMPLETE"             # one node is behind
    b = [dict(a[0], theta_next_root="bb" * 32), a[1]]
    assert CLI.verdict([a, b], 2, 1)[0] == "BAD"                        # a fork is BAD however many rounds ran
    assert CLI.verdict([a, b[:1]], 2, 1)[0] == "BAD"


# ------------------------------------------------------------------------------------------------ review fixes
def test_one_failed_relay_write_never_stalls_the_campaign(tmp_path):
    """Review 2026-12-03, blockers 1 and 2: the closer's close PUT fails once, then its theta-checkpoint blob PUT fails
    once. Both used to stall the chain for good."""
    net = Net(tmp_path, campaign="srnet-fail")
    net.relay.fail_names = ["close_r0001", "final_r0001", "receipts_r0001", "header_r0002"]
    net.run_to(1)
    assert net.same_chain()[1]["status"] == "commit" and net.relay.fail_names == ["header_r0002"]
    for v in net.validators.values():                       # an after-adoption upload fails on every validator
        orig = v.store.put_blob
        v.store.put_blob = lambda data, _o=orig, _v=v: (_ for _ in ()).throw(RelayError("injected")) \
            if not getattr(_v, "_failed", False) and not setattr(_v, "_failed", True) else _o(data)
    net.run_to(3)
    chain = net.same_chain()
    assert [rec["status"] for rec in chain[1:]] == ["commit"] * 3
    assert net.relay.fail_names == []
    for n in net.nodes():                                   # no node is left with a model that is not its tip's
        assert SR.theta_root(n.theta) == n.tip["theta_next_root"]


def test_validator_that_lost_its_round_file_takes_its_published_state_back(tmp_path):
    """Review finding 4: without round.json a validator re-reads its OWN documents: the clock is not restarted behind
    a phase it announced, the closer does not build a second close, nobody votes twice."""
    net = Net(tmp_path, campaign="srnet-lost")
    hd = net.camp().round(net.camp().genesis)[1]
    closer = net.validators[hd["closer"]]
    other = [v for k, v in net.validators.items() if k != hd["closer"]][0]
    for _ in range(80):
        for n in net.nodes():
            if n is not other or (other.ctx or {}).get("stage") != "close":
                n.step()                                    # `other` stops right after it noted "close"
        if closer.ctx and closer.ctx.get("body") is not None:
            break
    body, notes = closer.ctx["body"], list(other.ctx["notes"])
    assert body["status"] == "commit" and other.ctx["stage"] == "close" and other.ctx["voted"] is None
    for v in (closer, other):
        os.remove(os.path.join(v.dir, "round.json"))
    c2, o2 = net.start_validator(closer.me), net.start_validator(other.me)
    assert c2.ctx is None and o2.ctx is None
    net.clock.t -= 5000.0                                   # and the PC's clock was set back
    got = o2._open(1, hd, o2.header_open(hd))               # what it takes back from its OWN published documents
    assert got["notes"] == notes and got["stage"] == "close" and got["t_max"] > D3 + GRACE
    assert len(got["receipts"]) == len(other.ctx["receipts"]) > 0
    o2.ctx = got
    assert o2.now_t() > D3 + GRACE                          # never back before a phase it announced
    o2.ctx = None
    c2.step()
    o2.step()
    assert c2.store.get_doc(c2.me, "close", 1)["body"] == body              # the SAME close, not a second one
    net.run_to(1)
    assert net.same_chain()[1]["status"] == "commit" and net.same_chain()[1]["faults"] == []
    assert SR._sha(SR.canonical(body)) == net.same_chain()[1]["close_sha"]


def test_round_clock_never_goes_backwards(tmp_path):
    net = Net(tmp_path, campaign="srnet-clk")
    hd = net.camp().round(net.camp().genesis)[1]
    v = net.validators[hd["closer"]]
    for _ in range(20):
        for n in list(net.miners.values()) + [v]:
            n.step()
        if v.ctx and v.ctx["stage"] == "reveal":
            break
    assert v.ctx["stage"] == "reveal" and v.now_t() == D1 + 1
    net.clock.t -= 3600.0                                   # a wall-clock correction on that PC
    assert v.now_t() == D1 + 1
    v2 = net.start_validator(v.me)                          # and a restart: t_max was saved with the note
    assert v2.ctx["t_max"] >= D1 + 1 and v2.now_t() >= D1 + 1


def test_a_validator_votes_once_and_sync_refuses_an_unlinked_certified_record(tmp_path):
    net = Net(tmp_path, campaign="srnet-once")
    net.run_to(1)
    chain = net.same_chain()
    c = net.camp()
    # all three validator keys certify a record that does NOT extend the chain (wrong prev): no node adopts it
    bad = dict(chain[1], r=2, prev="33" * 32)
    for acct in net.vaccts:
        Store(net.relay, acct, net.manifest["run_tag"]).put_doc("final", 2, {"record": bad, "vote": c.vote(acct, bad)})
    late = net.start_miner(net.ms[0], sub="late")
    late.step()
    assert late.tip["r"] == 1 and all(n.sync() == 0 and n.tip["r"] == 1 for n in net.nodes())
    # a validator that voted never signs a second, different record for that round
    v = next(iter(net.validators.values()))
    v.ctx = {"r": 2, "stage": "voted", "voted": SR.record_sha(bad), "final": {"record": bad, "vote": c.vote(v.acct, bad)}}
    other = dict(bad, prev="44" * 32)
    assert v._vote_record(2, other, "x") == "voted-other"
    assert v.store.get_doc(v.me, "final", 2)["record"] == bad


# ------------------------------------------------------------------------------------------------ tau floor (flag)
def shrink(leaf):
    return {k: SR.fp32_to_bf16(SR.bf16_to_fp32(v) / np.float32(64.0)) for k, v in leaf.items()}


def _throttle_round2(tmp, tau_hist, sub):
    """K = 2, four miners. Round 1 honest; in round 2 one seat's contributor AND its (colluding) replica submit a
    leaf 64x too small: it passes the screen and halves the lower-median norm (the throttle)."""
    net = Net(tmp / sub, n_miners=4, campaign="srnet-tau", k=2, tau_hist=tau_hist)
    net.run_to(1)
    n0 = next(iter(net.validators.values()))
    hd2, roles = n0.c.round(n0.tip)[1:]
    pair = [m for m, (ro, s) in roles.items() if s == 1 and ro in ("contributor", "replica")]
    assert len(pair) == 2
    for m in pair:
        net.tamper[m] = shrink
        net.start_miner(m)
    net.run_to(2)
    return net, hd2


def test_tau_floor_flag_on_all_nodes_agree_and_the_throttle_is_bounded(tmp_path):
    on, hd2 = _throttle_round2(tmp_path, [3, 4], "on")
    off, _ = _throttle_round2(tmp_path, None, "off")
    c_on, c_off = on.same_chain(), off.same_chain()
    assert [r["status"] for r in c_on[1:]] == ["commit", "commit"] == [r["status"] for r in c_off[1:]]
    # round 1 has no history: the rule IS today's rule, so both campaigns hold the same model after round 1
    assert c_on[1]["theta_next_root"] == c_off[1]["theta_next_root"]
    b_on, b_off = on.close_body(2)[0], off.close_body(2)[0]
    assert len(b_on["included"]) == 2 == len(b_off["included"]) and b_on["included"] == b_off["included"]
    v = next(iter(on.validators.values()))
    row1, row2 = [json.loads(x) for x in open(os.path.join(v.dir, "rounds.jsonl"), encoding="ascii")]
    lo, hi, prev = int(row2["tau_lo"]), int(row2["tau_hi"]), int(row1["tau"])
    assert row1["tau"] == row1["tau_lo"] and row1["tau_prev"] == "" and row2["tau_prev"] == row1["tau"]
    assert int(b_off["tau"]) == lo and lo * 30 < hi                      # today: the tiny seat sets tau (throttle)
    assert int(b_on["tau"]) == max(lo, min(prev * 3 // 4, hi)) > 10 * lo  # the rule: anchored on the last committed tau
    assert c_on[2]["theta_next_root"] != c_off[2]["theta_next_root"]
    # tau_mem travels in every certificate and every node holds the same memory
    for n in on.nodes():
        assert n.mems == ["", row1["tau"], b_on["tau"]]
        assert all(x["body"]["tau_mem"] == b_on["tau"] for x in n.certs[2]) and len(n.certs[2]) == 3
        assert json.load(open(os.path.join(n.dir, "chain.json"), encoding="ascii"))["tau_mem"] == n.mems[1:]
    # a joiner with an empty directory re-derives the rule from the leaves and ends with the same memory and model
    late = on.start_miner(on.ms[0], sub="late")
    late.step()
    assert late.tip["r"] == 2 and late.mems == v.mems and SR.theta_root(late.theta) == c_on[2]["theta_next_root"]
    v2 = on.start_validator(v.me)                           # restart: the stored memory is re-checked with the certs
    assert v2.mems == v.mems and v2.tip["r"] == 2
    # FLAG OFF is byte-identical to before the rule existed: no key anywhere
    assert "tau_hist" not in off.manifest and "tau_hist" in on.manifest
    for n in off.nodes():
        assert n.mems == ["", "", ""] and all(sorted(x["body"]) == ["campaign", "r", "record_sha", "v", "validator"]
                                              for x in n.certs[2])
        assert "tau_mem" not in json.load(open(os.path.join(n.dir, "chain.json"), encoding="ascii"))
    assert off.validators[sorted(off.validators)[0]].store.get_doc(hd2["closer"], "final", 2).keys() == {"record", "vote"}
    assert TAU.apply_rule(hd2, b_off, {}, None, None, "") is b_off and TAU.native_of(hd2, b_off, {}, None, None) is b_off


def test_tau_floor_closer_using_todays_rule_gets_no_votes(tmp_path):
    net = Net(tmp_path, n_miners=4, campaign="srnet-tau", k=2, tau_hist=[3, 4])
    net.run_to(1)
    n0 = next(iter(net.validators.values()))
    hd2, roles = n0.c.round(n0.tip)[1:]
    for m in [m for m, (ro, s) in roles.items() if s == 1 and ro in ("contributor", "replica")]:
        net.tamper[m] = shrink
        net.start_miner(m)
    closer = net.validators[hd2["closer"]]
    orig = TAU.apply_rule
    try:
        for _ in range(120):
            for n in net.nodes():
                TAU.apply_rule = (lambda hd, body, *a, **k: body) if n is closer else orig   # a closer without the rule
                try:
                    n.step()
                except RelayError:
                    pass
            if closer.ctx and closer.ctx.get("body") is not None and all(
                    (v.ctx or {}).get("disagree") for k, v in net.validators.items() if k != closer.me):
                break
    finally:
        TAU.apply_rule = orig
    others = [v for k, v in net.validators.items() if k != closer.me]
    assert all(v.ctx["disagree"]["field"] == "tau_rule" and v.ctx["voted"] is None for v in others)
    assert all(n.tip["r"] == 1 for n in net.nodes())        # no certificate: the round waits, nothing forks


def test_tau_floor_vote_and_manifest_rules(tmp_path):
    net = Net(tmp_path, campaign="srnet-tv", tau_hist=[3, 4])
    c = net.camp()
    rec, sha = c.genesis, SR.record_sha(c.genesis)
    votes = [c.vote(v, rec, "123") for v in net.vaccts]
    assert c.is_final(sha, 0, votes, "123") and not c.is_final(sha, 0, votes, "124") and not c.is_final(sha, 0, votes)
    mixed = votes[:2] + [c.vote(net.vaccts[2], rec, "999")]
    assert not c.is_final(sha, 0, mixed, "123")             # the three validators must sign the SAME memory
    for bad in ([4, 3], [0, 4], None, "3/4"):
        with pytest.raises(ValueError):
            C.check_manifest(dict(net.manifest, tau_hist=bad))
    assert TAU.mem_next("", {"status": "void"}) == "" and TAU.mem_next("77", "noround") == "77"
    assert TAU.mem_next("77", {"status": "commit", "tau": "5", "count": 2}) == "5"


def test_theta0_reaches_a_miner_without_a_local_copy_and_the_relay_probe_runs(tmp_path):
    net = Net(tmp_path, campaign="srnet-t0")
    acct = net.maccts[1]
    with pytest.raises(RuntimeError):                       # nothing on the relay yet: the miner refuses to start
        MinerNode(net.camp(), acct, net.relay, str(tmp_path / "bare"), net.trainers[net.ms[1]], clock=net.clock,
                  selftest=False)
    hd = net.camp().round(net.camp().genesis)[1]
    net.validators[hd["closer"]].step()                     # the closer of round 1 publishes theta_0
    bare = MinerNode(net.camp(), acct, net.relay, str(tmp_path / "bare"), net.trainers[net.ms[1]],
                     device=GPU_4060, clock=net.clock, selftest=False)
    assert SR.theta_root(bare.theta) == net.manifest["config"]["theta0_root"]
    net.miners[net.ms[1]] = bare
    net.run_to(2)
    assert [r["status"] for r in net.same_chain()[1:]] == ["commit", "commit"]
    cli = os.path.join(ROOT, "tools", "sr_miner.py")
    env = dict(os.environ, NEURAHASH_SHARED_ROUND="shadow", CUDA_VISIBLE_DEVICES="-1")
    p = subprocess.run([sys.executable, cli, "probe", "--relay", "dir:" + str(tmp_path / "pr"), "--run-tag", "p-1"],
                       env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=120)
    assert p.returncode == 0 and "SR_NET_PROBE GO" in p.stdout and "FAIL" not in p.stdout
    env.pop("SR_NET_OPERATOR_TOKEN", None)
    d = subprocess.run([sys.executable, cli, "declare", "--relay", "dir:x", "--run-tag", "p-1", "miner-5090"],
                       env=env, capture_output=True, encoding="utf-8", errors="replace", timeout=120)
    assert d.returncode == 2 and "REFUSED" in d.stdout      # no owner token in the environment: nothing is sent


def test_rounds_run_on_a_relay_that_also_binds_the_miners_prefix_to_its_key(tmp_path):
    """Whichever of the two name rules the live relay applies under miners/ (first writer only, or prefix = signer),
    the nodes only ever write under their OWN address, so both work."""
    net = Net(tmp_path, campaign="srnet-strict")
    net.relay.self_prefix = True
    net.run_to(2)
    assert [r["status"] for r in net.same_chain()[1:]] == ["commit", "commit"]
    owners = {n.split("/")[1]: e["owner"] for n, e in net.relay.names.items()}
    assert owners and all(n.startswith("miners/") for n in net.relay.names) and all(a == o for a, o in owners.items())
