"""Re-vote rule (b) (tools/sr_net/revote.py): the pure state machine, CPU only, no relay.

Randomized adversarial schedules (seeded): a 2 : 2 view-0 split between the header-path record and the closer-absent
VOID record, a Byzantine closer (eligible) that prevotes / precommits / proposes / fakes view changes at random
times, one SILENT eligible validator, a relay that delays every message arbitrarily (and withholds forever) before
GST, and per-message reordering. Checked in every run:
  * SAFETY: over the UNION of every message ever published (withheld ones included) at most one value has a valid
    finality certificate (no-violation mode);
  * ACCOUNTABILITY: when the Byzantine validators may also equivocate / break locks, two final values always come
    with a V1/V2/V3 proof found INSIDE the two certificates;
  * LIVENESS: every honest validator finalizes after GST.
The design and proofs: docs/research/REVOTE_RULE_DESIGN_2026-12-04.md.
"""
import hashlib
import math
import os
import random
import sys

import pytest

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for p in (ROOT, HERE, os.path.join(ROOT, "tools")):
    if p not in sys.path:
        sys.path.insert(0, p)
os.environ.setdefault("NEURAHASH_SHARED_ROUND", "shadow")

from neura_l1 import shared_round as SR  # noqa: E402
from sr_net import revote as RV  # noqa: E402


def H(s):
    return hashlib.sha256(s.encode()).hexdigest()


A, B, C = (H("A"), ""), (H("B"), ""), (H("C"), "")
DEFAULT = A                                  # the round's VOID record = the closer-absent record


class Fast:
    """A fast stand-in for secp256k1 (sign / recover) so thousands of messages run in seconds."""

    def __init__(self, addrs):
        self.addrs = set(addrs)

    @staticmethod
    def _mac(addr, body):
        return hashlib.sha256(b"k:" + addr.encode() + SR.canonical(body)).hexdigest()

    def sign_for(self, addr):
        return lambda body: {"body": body, "sig": self._mac(addr, body)}

    def signer(self, env):
        try:
            a = env["body"]["validator"]
            return a if a in self.addrs and env["sig"] == self._mac(a, env["body"]) else None
        except (KeyError, TypeError):
            return None


def rules(e=5, stakes=None, leaders=None, view_s=4.0, m=3):
    vs = ["v%d" % i for i in range(e)]
    fs = Fast(vs)
    return RV.Rules("fz", 2, stakes or {v: 1 for v in vs}, m, leaders or vs, view_s, fs.signer), fs, vs


class Sim:
    def __init__(self, seed, e=5, n_byz=1, n_silent=1, equivocate=False, stakes=None, delta=2.0, view_s=None):
        rng = self.rng = random.Random(seed)
        vs = ["v%d" % i for i in range(e)]
        rng.shuffle(vs)
        self.byz, self.silent, self.honest = vs[:n_byz], vs[n_byz:n_byz + n_silent], vs[n_byz + n_silent:]
        order = list(vs)
        rng.shuffle(order)
        if stakes is None:
            stakes = {v: 1 for v in vs}
        view_s = view_s or rng.choice([4.0, 12.0, 40.0, 120.0])     # short and long view-0 windows
        self.R, self.fs, _ = rules(e, stakes, order, view_s, m=3)
        self.R.stakes = dict(stakes)
        self.R.total = sum(stakes.values())
        self.eq, self.delta = equivocate, delta
        self.gst = rng.uniform(0, 300)
        self.eng = {v: RV.Engine(self.R, v, self.fs.sign_for(v), DEFAULT) for v in self.honest}
        vals = [A, B]                           # the 2 : 2 split (honest side): header path vs absent
        self.v0 = {v: (rng.choice(vals) if rng.random() > 0.15 else None) for v in self.honest}
        self.start = {v: rng.uniform(0, 20) for v in self.honest}
        self.inbox = []                          # (arrival, seq, reader, [envs])
        self.seq = 0
        self.all = RV.Pool(self.R)               # every message ever published (the global view)
        self.byz_msgs = {b: [] for b in self.byz}
        self.byz_next = {b: rng.uniform(0, 5) for b in self.byz}
        self.byz_cap = 120                       # messages per Byzantine validator (bounds the run time)
        self.finals = {}

    # ------------------------------------------------------------------------------------------------ relay
    def _arrival(self, t, honest_pub):
        r = self.rng
        if not honest_pub:                        # a Byzantine writer shows its documents when it likes
            return math.inf if r.random() < 0.3 else t + r.uniform(0, 400)
        d = math.inf if r.random() < 0.2 else r.expovariate(1 / 15.0)
        return min(t + d, max(t, self.gst) + r.uniform(0, self.delta))

    def publish(self, who, envs, pool, t):
        ids = [RV.env_id(e) for e in envs]
        carried = list(envs) + [pool.envs[i] for i in pool.closure(ids) if i in pool.envs]
        for e in envs:
            self.all.add(e)
        for rd in self.honest:
            if rd != who:
                self.seq += 1
                self.inbox.append((self._arrival(t, who in self.honest), self.seq, rd, carried))

    # ------------------------------------------------------------------------------------------------ Byzantine
    def byz_act(self, b, t):
        r, P = self.rng, self.all
        mine = self.byz_msgs[b]
        maxv = max([x["view"] for x in P.bodies.values()] + [0])
        sign = self.fs.sign_for(b)
        base = {"v": RV.REVOTE_TAG, "campaign": "fz", "r": 2, "validator": b}
        polkas = sorted(P.polkas().items())
        act = r.choice(["prevote", "prevote", "precommit", "precommit", "proposal", "newview"])
        body = None
        if not mine:                              # opening: a view-0 prevote on one side (or BOTH, equivocating)
            for val in ([A, B] if self.eq else [r.choice([A, B])]):
                env = sign(dict(base, type="prevote", view=0, record_sha=val[0], tau_mem=val[1], just_view=-1,
                                just=[]))
                mine.append(env)
                self.publish(b, [env], self.all, t)
            return
        if act == "precommit" and polkas and r.random() < 0.7:   # prefer the newest polka (both values if any)
            top = max(k[0] for k, _ids in polkas)
            polkas = [x for x in polkas if x[0][0] == top]
        if act == "prevote":
            w = r.randint(0, maxv + 1)
            low = [(k, ids) for k, ids in polkas if k[0] < w]
            if low and r.random() < 0.6:
                (jv, val), ids = r.choice(low)
                body = dict(base, type="prevote", view=w, record_sha=val[0], tau_mem=val[1], just_view=jv, just=ids)
            else:
                val = r.choice([A, B, C])
                body = dict(base, type="prevote", view=w, record_sha=val[0], tau_mem=val[1], just_view=-1, just=[])
        elif act == "precommit" and polkas:
            (w, val), ids = r.choice(polkas)
            body = dict(base, type="precommit", view=w, record_sha=val[0], tau_mem=val[1], polka=ids)
        elif act == "proposal":
            ws = [w for w in range(1, maxv + 3) if self.R.leader(w) == b]
            if ws:
                w = r.choice(ws)
                low = [(k, ids) for k, ids in polkas if k[0] < w]
                if low and r.random() < 0.7:
                    (jv, val), ids = r.choice(low)
                    body = dict(base, type="proposal", view=w, record_sha=val[0], tau_mem=val[1], just_view=jv,
                                just=ids)
                else:
                    val = r.choice([A, B, C])
                    body = dict(base, type="proposal", view=w, record_sha=val[0], tau_mem=val[1], just_view=-1,
                                just=[])
        elif act == "newview":
            body = dict(base, type="newview", view=r.randint(1, maxv + 3))
        if body is None or body["view"] > RV.MAX_VIEW:
            return
        env = sign(body)
        if not self.eq:                           # no-violation mode: never sign a provable conflict
            same = [x for x in mine if x["body"]["type"] == body["type"] and x["body"]["view"] == body["view"]]
            if same or RV.find_violations(self.R, mine + [env]):
                return
        mine.append(env)
        self.publish(b, [env], self.all, t)

    # ------------------------------------------------------------------------------------------------ run
    def run(self, t_max=None):
        t_max = t_max or self.gst + 200000.0
        t = 0.0
        while t <= t_max:
            for (at, s, rd, envs) in sorted(x for x in self.inbox if x[0] <= t):
                self.eng[rd].ingest(envs)
            self.inbox = [x for x in self.inbox if x[0] > t]
            for b in self.byz:
                while self.byz_next[b] <= t and len(self.byz_msgs[b]) < self.byz_cap:
                    self.byz_act(b, t)
                    self.byz_next[b] += self.rng.uniform(0.5, 12)
            order = list(self.honest)
            self.rng.shuffle(order)
            for v in order:
                en = self.eng[v]
                n0 = len(en.state["mine"])
                if t >= self.start[v] and en.start(t) and self.v0[v] is not None:
                    en.set_v0(self.v0[v])         # (before its start time it is passive: it may still jump)
                f = en.run(t)
                if len(en.state["mine"]) > n0:
                    self.publish(v, en.state["mine"][n0:], en.pool, t)
                if f and v not in self.finals:
                    self.finals[v] = f[1]         # it publishes the certificate (the sr_net `final` document)
                    self.publish(v, [en.pool.envs[i] for i in f[2]], en.pool, t)
            if len(self.finals) == len(self.honest):
                return t
            nxt = [x[0] for x in self.inbox if x[0] > t] +                   [self.byz_next[b] for b in self.byz if len(self.byz_msgs[b]) < self.byz_cap] + \
                  [self.start[v] for v in self.honest if self.start[v] > t] + \
                  [d for d in (self.eng[v].next_deadline() for v in self.honest) if d is not None and d > t]
            nxt = [x for x in nxt if x < math.inf]
            t = min(nxt) if nxt else t_max + 1
        return None

    def global_finals(self):
        return {val: ids for _v, val, ids in self.all.finals()}


def _two_cert_violations(sim):
    fin = sim.all.finals()
    vals = {}
    for _v, val, ids in fin:
        vals.setdefault(val, ids)
    if len(vals) < 2:
        return None
    (va, ia), (vb, ib) = sorted(vals.items())[:2]
    ca, cb = sim.all.cert(ia), sim.all.cert(ib)
    assert RV.cert_final(sim.R, ca, va) and RV.cert_final(sim.R, cb, vb)
    return RV.find_violations(sim.R, ca["precommits"] + ca["pool"] + cb["precommits"] + cb["pool"])


@pytest.mark.parametrize("e,n_byz,n_silent", [(5, 1, 1), (7, 2, 1), (5, 2, 0)])
def test_fuzz_no_two_records_final_and_every_honest_validator_finalizes(e, n_byz, n_silent):
    seeds = range(300 if (e, n_byz) == (5, 1) else 150)
    for seed in seeds:
        sim = Sim(1000 * e + seed, e=e, n_byz=n_byz, n_silent=n_silent)
        done = sim.run()
        g = sim.global_finals()
        assert len(g) <= 1, (seed, sorted(g))                            # SAFETY over every published message
        assert done is not None, (seed, {v: sim.eng[v].state["view"] for v in sim.honest})   # LIVENESS
        assert len(set(sim.finals.values())) == 1 and set(sim.finals.values()) <= set(g), seed


def test_fuzz_unequal_stakes_safety_and_liveness():
    for seed in range(120):
        rng = random.Random(seed)
        stakes = {"v%d" % i: rng.randint(1, 5) for i in range(5)}
        sim = Sim(7000 + seed, e=5, n_byz=1, n_silent=1, stakes=stakes)
        hs = sum(stakes[v] for v in sim.honest)
        done = sim.run()
        assert len(sim.global_finals()) <= 1, seed
        if 2 * hs > sum(stakes.values()) and len(sim.honest) >= 3:       # the liveness assumption holds
            assert done is not None, seed


def test_fuzz_equivocating_byzantines_are_always_caught_by_the_two_certificates():
    """Accountable safety: Byzantine validators that DO double-vote / break locks can (with 2 of 5) finalize a
    second value; whenever that happens the two certificates themselves carry a V1/V2/V3 proof naming a
    Byzantine validator, never an honest one."""
    seen_double = 0
    for seed in range(300):
        sim = Sim(9000 + seed, e=5, n_byz=2, n_silent=0, equivocate=True, view_s=120.0)
        sim.run(t_max=sim.gst + 50000.0)
        v = _two_cert_violations(sim)
        if v is not None:
            seen_double += 1
            assert v, seed
            assert {w for _k, w, _a, _b in v} <= set(sim.byz), (seed, v)
        assert not RV.find_violations(sim.R, [e for x in sim.honest for e in sim.eng[x].state["mine"]]), seed
    assert seen_double >= 3, seen_double            # the property was really exercised (fixed seeds)


def test_a_double_prevote_in_one_view_is_detected_and_ignored():
    R, fs, vs = rules(5)
    en = RV.Engine(R, vs[0], fs.sign_for(vs[0]), DEFAULT)
    en.start(0.0)

    def pv(v, w, val):
        return fs.sign_for(v)({"v": RV.REVOTE_TAG, "campaign": "fz", "r": 2, "type": "prevote", "validator": v,
                               "view": w, "record_sha": val[0], "tau_mem": val[1], "just_view": -1, "just": []})
    en.ingest([pv(vs[1], 0, B), pv(vs[2], 0, B), pv(vs[3], 0, A), pv(vs[3], 0, B)])   # vs[3] votes A AND B
    assert en.state["evidence"] and (vs[3], "prevote", 0) in en.conflicted
    en.set_v0(A)
    en.run(1.0)
    assert en.mine("precommit", 0) is None          # B has 3 prevotes, but one is vs[3]'s double: no polka counted
    ev = RV.find_violations(R, list(en.pool.envs.values()))
    assert [(k, w) for k, w, _a, _b in ev] == [("V1", vs[3])]


def test_a_lock_violation_is_a_v3_proof_and_honest_locks_follow_the_rule():
    R, fs, vs = rules(5)
    sign = fs.sign_for(vs[0])
    en = RV.Engine(R, vs[0], sign, DEFAULT)
    en.start(0.0)
    pv = [fs.sign_for(v)({"v": RV.REVOTE_TAG, "campaign": "fz", "r": 2, "type": "prevote", "validator": v,
                          "view": 0, "record_sha": B[0], "tau_mem": "", "just_view": -1, "just": []})
          for v in vs[1:4]]
    en.ingest(pv)
    en.set_v0(B)
    en.run(1.0)
    assert en.lock() == (0, B)                      # polka B at view 0 -> precommit B, locked
    assert not en.may_prevote(A, -1) and en.may_prevote(B, -1) and en.may_prevote(A, 1)
    bad = sign({"v": RV.REVOTE_TAG, "campaign": "fz", "r": 2, "type": "prevote", "validator": vs[0], "view": 3,
                "record_sha": A[0], "tau_mem": "", "just_view": -1, "just": []})
    ev = RV.find_violations(R, en.state["mine"] + [bad])
    assert [k for k, *_ in ev] == ["V3"]


def test_the_view0_happy_path_finalizes_in_view_0_and_the_cert_is_self_contained():
    R, fs, vs = rules(5)
    engs = [RV.Engine(R, v, fs.sign_for(v), DEFAULT) for v in vs]
    for en in engs:
        en.start(0.0)
        en.set_v0(B)
    for _ in range(3):
        allm = [m for en in engs for m in en.state["mine"]]
        for en in engs:
            en.ingest(allm)
            en.run(1.0)
    f = engs[0].final()
    assert f and f[0] == 0 and f[1] == B
    cert = engs[0].pool.cert(f[2])
    assert RV.cert_final(R, cert, B) and not RV.cert_final(R, cert, A)
    cert2 = {"precommits": cert["precommits"], "pool": cert["pool"][:-1]}
    assert not RV.cert_final(R, cert2, B)           # a prevote missing: the polka no longer verifies


def test_the_malicious_closer_two_two_split_voids_after_the_timeout():
    """The 2026-12-04 review's stall: 5 eligible, 2 prevote the absent VOID record A, 2 the header record B, the
    closer (eligible) never votes. Old rule: stuck forever. Re-vote: after view 0 times out a leader proposes and the
    round finalizes (here A = the round's VOID value, since no polka exists to justify B)."""
    R, fs, vs = rules(5, leaders=["v1", "v2", "v3", "v4", "v0"])
    honest = vs[1:]                                  # v0 = the malicious closer: silent from here on
    engs = {v: RV.Engine(R, v, fs.sign_for(v), DEFAULT) for v in honest}
    for i, v in enumerate(honest):
        engs[v].start(0.0)
        engs[v].set_v0(A if i < 2 else B)
    t = 0.0
    for _ in range(200):
        allm = [m for en in engs.values() for m in en.state["mine"]]
        for en in engs.values():
            en.ingest(allm)
            en.run(t)
        if all(en.final() for en in engs.values()):
            break
        t += 1.0
    fs_ = {en.final()[1] for en in engs.values()}
    assert fs_ == {A}, fs_
    assert all(en.final()[0] >= 1 for en in engs.values())   # decided by a re-vote view, not view 0


# ============================================================================================ sr_net integration
def _aio():
    import test_neura_node as TN
    return TN


def test_flag_off_manifest_has_no_revote_key_and_bad_revote_values_are_refused(tmp_path):
    TN = _aio()
    from sr_net import core as C
    off = TN.AioNet(tmp_path / "off", n=6)
    assert "revote" not in off.manifest and off.camp().revote is None
    on = TN.AioNet(tmp_path / "on", n=6, revote=80)
    assert on.manifest["revote"] == {"view_s": 80}
    m = dict(on.manifest)
    for bad in ({"view_s": 0}, {"view_s": True}, {"view_s": 5, "x": 1}, [60]):
        m["revote"] = bad
        with pytest.raises(ValueError, match="revote"):
            C.check_manifest(m)


def test_six_nodes_with_revote_on_reach_identical_certified_chains(tmp_path):
    TN = _aio()
    net = TN.AioNet(tmp_path / "rv", n=6, revote=80)
    net.run_to(4)
    chain = net.same_chain()
    camp = net.camp()
    for r in range(1, 5):
        d = [net.relay_doc(v, "final", r) for v in net.vs]
        d = [x for x in d if x]
        assert d and all("cert" in x and "vote" not in x for x in d)
        excl = camp.excluded(chain[r - 1])
        assert camp.is_final(SR.record_sha(chain[r]), r, [d[0]["cert"]], excluded=excl)
        assert not camp.is_final(SR.record_sha(chain[r - 1]), r, [d[0]["cert"]], excluded=excl)
    v = net.validators[net.vs[0]]                     # a restart re-verifies every stored certificate
    from sr_net.validator import ValidatorNode
    v2 = ValidatorNode(net.camp(), net.vaccts[0], net.relay, v.dir, clock=net.clock, selftest=False,
                       theta0=net.theta0)
    assert [SR.record_sha(x) for x in v2.chain] == [SR.record_sha(x) for x in chain[:len(v2.chain)]]


def _malicious_closer_split(tmp, revote):
    """Round 2's closer of record withholds its header until 2 eligible validators prevoted / voted the closer-absent
    VOID record, then publishes it, lets the others take the header path, and goes SILENT (it never votes). If the
    closer happens to be excluded from round 2, one more eligible header-path validator is silenced instead, so the
    eligible voters split 2 : 2 with one silent eligible validator either way."""
    TN = _aio()
    from sr_net import core as C
    net = TN.AioNet(tmp, n=6, revote=revote)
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
                net.kill(ci)
        if before == (net.relay.puts, tuple(x.tip["r"] for x in net.live())):
            net.clock.t += 7.0
    tip1 = next(x for x in net.validators.values() if x.me != closer2).tip
    hd = camp.round(tip1)[1]
    excl = camp.excluded(tip1)
    ranks = C.closer_ranks(hd)
    eligible = [w for w in camp.validators if w not in excl]
    net.pass_once()
    net.clock.t += net.manifest["closer_handover"]["open_timeout_s"] + 1
    net.validators[ranks[1]].step()                   # rank 1 publishes the ABSENT claim
    pool = [w for w in ranks[1:] if w in eligible and w != closer2]
    for w in pool[:2]:
        net.validators[w].step()                      # 2 eligible validators take the absent side
    net.dead.discard(ci)
    net.validators[closer2].step()                    # the closer publishes its header ...
    assert net.relay_doc(closer2, "header", 2) is not None
    net.kill(ci)                                      # ... and goes silent
    if closer2 not in eligible:
        net.kill(net.vs.index(pool[2]))               # silence one more eligible validator instead
    return net, camp, excl


def test_control_without_revote_the_malicious_closer_split_stalls_forever(tmp_path):
    net, camp, excl = _malicious_closer_split(tmp_path / "ctl", revote=None)
    with pytest.raises(AssertionError, match="round 2 not reached"):
        net.run_to(2, max_passes=300, dt=20.0)
    sides = {}
    for w in camp.validators:
        d = net.relay_doc(w, "final", 2)
        if d and w not in excl:
            sides[SR.record_sha(d["record"])] = sides.get(SR.record_sha(d["record"]), 0) + 1
    assert sorted(sides.values()) == [2, 2], sides     # the review's 2 : 2 stall, reproduced


def test_with_revote_the_malicious_closer_split_finalizes_one_record_and_the_campaign_goes_on(tmp_path):
    net, camp, excl = _malicious_closer_split(tmp_path / "rv", revote=80)
    net.run_to(2, max_passes=3000, dt=20.0)
    rec = net.same_chain()[2]
    certs = [net.relay_doc(w, "final", 2) for w in camp.validators]
    certs = [d for d in certs if d]
    shas = {SR.record_sha(d["record"]) for d in certs}
    assert shas == {SR.record_sha(rec)}                # every published certificate names the SAME record
    for d in certs:
        assert camp.is_final(SR.record_sha(rec), 2, [d["cert"]], excluded=excl)
    logs = "".join(open(os.path.join(net.tmp, "v%d" % i, "node.log"), encoding="ascii").read()
                   for i in range(6) if os.path.exists(os.path.join(net.tmp, "v%d" % i, "node.log")))
    assert "RE-VOTE view 1" in logs                    # decided by a re-vote view, after view 0 timed out
    net.run_to(3, max_passes=3000, dt=20.0)
    assert net.same_chain()[3]["r"] == 3


def test_revote_needs_handover_and_a_view0_window_covering_close_wait_plus_one_handover(tmp_path):
    TN = _aio()
    from sr_net import core as C
    m = TN.AioNet(tmp_path / "on", n=6, revote=80).manifest
    assert C.revote_view_floor(m) == 30 + 40
    bad = dict(m, revote={"view_s": 69})
    with pytest.raises(ValueError, match=r"close_wait_s \+ handover_s"):
        C.check_manifest(bad)
    assert C.check_manifest(dict(m, revote={"view_s": 70}))
    nh = dict(m)
    nh.pop("closer_handover")
    with pytest.raises(ValueError, match="revote needs closer_handover"):
        C.check_manifest(nh)


def test_one_silent_validator_does_not_void_rounds_the_old_rule_commits(tmp_path):
    """Review finding 1 (2026-12-04): with view_s shorter than the closer's wait for a silent validator, every round
    VOIDed. At the manifest floor (view_s >= close_wait_s + handover_s) the silent validator costs nothing."""
    TN = _aio()
    from sr_net.relay import RelayError

    def run(revote):
        net = TN.AioNet(tmp_path / ("s%s" % revote), n=6, revote=revote)
        silent = net.vs[1]
        for _ in range(6000):
            ns = [n for n in net.live() if getattr(n, "me", None) != silent]
            if all(n.tip["r"] >= 3 for n in ns):
                break
            before = (net.relay.puts, tuple(n.tip["r"] for n in ns))
            for n in ns:
                try:
                    n.step()
                except RelayError:
                    pass
            if before == (net.relay.puts, tuple(n.tip["r"] for n in ns)):
                net.clock.t += 7.0
        v = net.validators[net.vs[0]]
        return [x["status"] for x in v.chain[1:4]]
    old, new = run(None), run(70)
    assert len(new) == 3 and new == old, (old, new)


def test_a_prevote_whose_justification_arrives_later_becomes_valid_and_views_are_not_capped_at_64():
    """Fuzz finding (2026-12-04): caching 'invalid' for a prevote whose justification polka had not arrived yet
    blocked a certificate forever. And review finding 2: views beyond 64 must keep rotating leaders."""
    R, fs, vs = rules(5)
    sg = {v: fs.sign_for(v) for v in vs}
    base = {"v": RV.REVOTE_TAG, "campaign": "fz", "r": 2, "type": "prevote", "tau_mem": "", "record_sha": B[0]}
    p0 = [sg[v](dict(base, validator=v, view=0, just_view=-1, just=[])) for v in vs[:3]]
    ids = sorted(RV.env_id(e) for e in p0)
    late = sg[vs[3]](dict(base, validator=vs[3], view=5, just_view=0, just=ids))
    pool = RV.Pool(R)
    lid = pool.add(late)
    assert not pool.prevote_valid(lid)              # its justification is not here yet
    for e in p0:
        pool.add(e)
    assert pool.prevote_valid(lid)                  # ... and now it is
    hi = sg[vs[0]]({"v": RV.REVOTE_TAG, "campaign": "fz", "r": 2, "type": "newview", "validator": vs[0],
                    "view": 100})
    assert R.body_ok(hi) and R.leader(100) == vs[(100 - 1) % 5] and R.timer(100) == R.timer(RV.MAX_EXP)
