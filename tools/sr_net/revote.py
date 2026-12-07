"""Re-vote rule (b) for the coordinator-free shared round: views, locks and justified prevotes, so a round whose
first votes split (a malicious closer timing its header, a withheld header, a silent validator) still finalizes a
record or the round's deterministic VOID record. Manifest key `revote = {"view_s": seconds}`; absent = this file is
never used and every campaign is byte-identical to before. Design, proofs and fault model:
docs/research/REVOTE_RULE_DESIGN_2026-12-04.md (the section numbers below refer to it).

Pure logic: no relay, no files. `Pool` verifies signed messages (domain "sr-net-revote") and derives polkas,
finality certificates and violation proofs; `Engine` is one validator's state machine (it signs at most one prevote,
one precommit, one proposal and one new-view message per view). The signing scheme is injected (`signer(env)` ->
address or None, `sign(body)` -> env), so the same code runs under the real secp256k1 keys in sr_net and under a fast
stand-in in the randomized tests.

A VALUE is the pair (record_sha, tau_mem) a finality vote binds (tau_mem = "" with the tau-floor rule off).
"""
from __future__ import annotations

import hashlib

from neura_l1 import shared_round as SR

REVOTE_TAG = "nrh-sr-net-revote/1"
REVOTE_DOMAIN = "sr-net-revote"
COMMON = ("campaign", "r", "type", "v", "validator", "view")
FIELDS = {"prevote": ("just", "just_view", "record_sha", "tau_mem"),
          "precommit": ("polka", "record_sha", "tau_mem"),
          "proposal": ("just", "just_view", "record_sha", "tau_mem"),
          "newview": ()}
MAX_VIEW = 1_000_000                           # views keep rotating leaders (the timer stops doubling at MAX_EXP)
MAX_EXP = 16
MAX_LIST = 4096


def env_id(env):
    return hashlib.sha256(SR.canonical(env)).hexdigest()


def _hex64(x):
    return isinstance(x, str) and len(x) == 64 and all(c in "0123456789abcdef" for c in x)


def _int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def value_of(b):
    return (b["record_sha"], b["tau_mem"])


class Rules:
    """The fixed inputs of round r: the ELIGIBLE validators' stakes (manifest stakes minus the round's excluded set),
    min_final_validators, the leader order of views >= 1 and the view timer base. Everything else is derived."""

    def __init__(self, campaign, r, stakes, min_final, leaders=(), view_s=60, signer=None):
        self.campaign, self.r = str(campaign), int(r)
        self.stakes = {str(k): int(v) for k, v in stakes.items()}
        self.total = sum(self.stakes.values())
        self.m = int(min_final)
        self.leaders = list(leaders)
        self.view_s = view_s
        self.signer = signer

    def quorum(self, signers):
        """The finality threshold (unchanged rule): a STRICT majority of the eligible stake AND >= min_final signers."""
        s = sum(self.stakes[w] for w in signers)
        return 2 * s > self.total and len(signers) >= self.m

    def jump_need(self):
        """J = total - Q + 1 with Q = the smallest strict-majority stake: any set holding >= J stake contains an honest
        validator whenever the honest validators hold a strict majority (sec. 5, view synchronisation)."""
        return self.total - (self.total // 2 + 1) + 1

    def leader(self, w):
        return self.leaders[(w - 1) % len(self.leaders)] if w >= 1 and self.leaders else None

    def timer(self, w):
        return self.view_s * (2 ** min(int(w), MAX_EXP))

    def body_ok(self, env):
        """The body of a well-formed, correctly signed message of round r from an eligible validator, else None.
        (Validity of the JUSTIFICATION is Pool's job: it needs the other messages.)"""
        if not isinstance(env, dict) or sorted(env) != ["body", "sig"] or not isinstance(env["body"], dict):
            return None
        b = env["body"]
        t = b.get("type")
        if t not in FIELDS or sorted(b) != sorted(COMMON + FIELDS[t]):
            return None
        if b["v"] != REVOTE_TAG or b["campaign"] != self.campaign or b["r"] != self.r or b["validator"] not in \
                self.stakes or not _int(b["view"]) or not 0 <= b["view"] <= MAX_VIEW:
            return None
        if t != "newview" and (not _hex64(b["record_sha"]) or not isinstance(b["tau_mem"], str)
                               or len(b["tau_mem"]) > 200):
            return None
        if t in ("prevote", "proposal"):
            j, jv = b["just"], b["just_view"]
            if not _int(jv) or not -1 <= jv < b["view"] or not isinstance(j, list) or len(j) > MAX_LIST \
                    or j != sorted(set(j)) or not all(_hex64(x) for x in j) or (jv == -1) != (j == []):
                return None
        if t == "precommit":
            p = b["polka"]
            if not isinstance(p, list) or not p or len(p) > MAX_LIST or p != sorted(set(p)) \
                    or not all(_hex64(x) for x in p):
                return None
        if t == "proposal" and (b["view"] < 1 or b["validator"] != self.leader(b["view"])):
            return None
        if self.signer is None or self.signer(env) != b["validator"]:
            return None
        return b


class Pool:
    """Every message seen for one round, verified. Validity (sec. 3.2):
      prevote   valid iff signed, and either unjustified (just_view = -1) or its `just` is a VALID POLKA at
                just_view < view for the same value;
      polka     a set of valid prevotes, one per signer, same view and value, holding the quorum;
      precommit valid iff its `polka` is a valid polka at its own view for its value;
      proposal  valid iff from the view's leader, and justified like a prevote, or unjustified for the DEFAULT value.
    Validity is recursive on the view (just_view < view), memoised by message id."""

    def __init__(self, rules):
        self.R = rules
        self.envs, self.bodies = {}, {}
        self._pv = {}
        self._bad = set()                              # rejected ids (a junk flood costs one check per envelope)

    def add(self, env):
        try:
            eid = env_id(env)
        except (TypeError, ValueError):
            return None
        if eid in self.envs:
            return eid
        if eid in self._bad:
            return None
        b = self.R.body_ok(env)
        if b is None:
            if len(self._bad) < 100_000:
                self._bad.add(eid)
            return None
        self.envs[eid], self.bodies[eid] = env, b
        return eid

    def of(self, t, view=None, validator=None):
        return [i for i, b in self.bodies.items() if b["type"] == t and (view is None or b["view"] == view)
                and (validator is None or b["validator"] == validator)]

    def polka_valid(self, ids, view, value):
        signers = set()
        for i in ids:
            b = self.bodies.get(i)
            if b is None or b["type"] != "prevote" or b["view"] != view or value_of(b) != value \
                    or b["validator"] in signers or not self.prevote_valid(i):
                return False
            signers.add(b["validator"])
        return self.R.quorum(signers)

    def prevote_valid(self, eid):
        """Memoised only when TRUE: the pool grows, and a prevote whose justification is not complete yet may become
        valid later (caching False was a liveness bug the fuzz found)."""
        if eid in self._pv:
            return True
        b = self.bodies.get(eid)
        ok = b is not None and b["type"] == "prevote" and (
            b["just_view"] == -1 or self.polka_valid(b["just"], b["just_view"], value_of(b)))
        if ok:
            self._pv[eid] = True
        return ok

    def precommit_valid(self, eid):
        b = self.bodies.get(eid)
        return b is not None and b["type"] == "precommit" and self.polka_valid(b["polka"], b["view"], value_of(b))

    def proposal_valid(self, eid, default):
        b = self.bodies.get(eid)
        if b is None or b["type"] != "proposal":
            return False
        if b["just_view"] == -1:
            return value_of(b) == tuple(default)
        return self.polka_valid(b["just"], b["just_view"], value_of(b))

    def polkas(self, ignore=frozenset()):
        """{(view, value): sorted ids} of every polka formed by the valid prevotes seen (the first prevote of each
        signer per view; signers in `ignore` = {(validator, view)} with a detected double prevote are left out)."""
        groups = {}
        for i in sorted(self.bodies):
            b = self.bodies[i]
            if b["type"] != "prevote" or (b["validator"], b["view"]) in ignore or not self.prevote_valid(i):
                continue
            g = groups.setdefault((b["view"], value_of(b)), {})
            g.setdefault(b["validator"], i)
        return {k: sorted(g.values()) for k, g in groups.items() if self.R.quorum(set(g))}

    def finals(self):
        """[(view, value, sorted precommit ids)] of every (view, value) whose valid precommits hold the quorum."""
        groups = {}
        for i in sorted(self.bodies):
            b = self.bodies[i]
            if b["type"] == "precommit" and self.precommit_valid(i):
                groups.setdefault((b["view"], value_of(b)), {}).setdefault(b["validator"], i)
        return sorted((v, val, sorted(g.values())) for (v, val), g in groups.items() if self.R.quorum(set(g)))

    def closure(self, ids):
        """Every prevote id the messages `ids` reference, transitively (polkas and justifications)."""
        out, todo = set(), list(ids)
        while todo:
            b = self.bodies.get(todo.pop())
            if b is None:
                continue
            for j in (b.get("polka") or []) + (b.get("just") or []):
                if j not in out and j in self.bodies:
                    out.add(j)
                    todo.append(j)
        return out

    def cert(self, pc_ids):
        """A self-contained finality certificate: the deciding precommits + every prevote they reference."""
        return {"precommits": [self.envs[i] for i in sorted(pc_ids)],
                "pool": [self.envs[i] for i in sorted(self.closure(pc_ids))]}


def cert_final(rules, cert, value):
    """True iff `cert` alone proves `value` final in round r: its precommits for value at one view are valid
    (recursively justified) and hold the quorum. The certificate is self-contained (no relay read)."""
    if not isinstance(cert, dict) or sorted(cert) != ["pool", "precommits"]:
        return False
    pcs, pool = cert["precommits"], cert["pool"]
    if not isinstance(pcs, list) or not isinstance(pool, list) or len(pcs) + len(pool) > MAX_LIST:
        return False
    p = Pool(rules)
    for e in pool + pcs:
        p.add(e)
    return any(val == tuple(value) for _v, val, _ids in p.finals())


def find_violations(rules, envs):
    """Proofs of misconduct among signed messages (signature + shape checked; justification validity NOT needed):
      V1  two different prevotes of one validator in one view;
      V2  two different precommits of one validator in one view;
      V3  a precommit (Z, lv) and a prevote (X, w) of one validator with lv < w, X != Z and the prevote's just_view
          <= lv (it left its lock without a newer polka).
    Returns [(kind, validator, id_a, id_b)]. Sec. 4: if two values are final for one round, the union of their two
    certificates contains at least one of these (accountable safety)."""
    p = Pool(rules)
    for e in envs:
        p.add(e)
    out = []
    by = {}
    for i, b in p.bodies.items():
        by.setdefault((b["validator"], b["type"], b["view"]), []).append(i)
    for (w, t, _v), ids in sorted(by.items()):
        if t in ("prevote", "precommit") and len(ids) > 1:
            ids = sorted(ids)
            out.append(("V1" if t == "prevote" else "V2", w, ids[0], ids[1]))
    for pc in p.of("precommit"):
        z = p.bodies[pc]
        for pv in p.of("prevote", validator=z["validator"]):
            x = p.bodies[pv]
            if z["view"] < x["view"] and value_of(x) != value_of(z) and x["just_view"] <= z["view"]:
                out.append(("V3", z["validator"], pc, pv))
    return sorted(out)


class Engine:
    """One validator's re-vote state for one round (sec. 3.3). `state` is a JSON-able dict the caller persists
    BEFORE publishing anything the engine signed (so a restart never signs a second message for one view)."""

    def __init__(self, rules, me, sign, default, state=None):
        self.R, self.me, self.sign = rules, me, sign
        self.default = tuple(default)                  # the round's deterministic VOID value
        self.pool = Pool(rules)
        self.state = state if isinstance(state, dict) and state.get("r") == rules.r else {
            "r": rules.r, "view": 0, "t_view": None, "started": False, "mine": [], "evidence": []}
        self._first = {}                               # (validator, type, view) -> first id seen
        self.conflicted = set()                        # (validator, type, view) with two different messages
        for e in list(self.state["mine"]):
            self.ingest([e])

    # ---------------------------------------------------------------------------------------------- inputs
    def ingest(self, envs):
        for env in envs:
            eid = self.pool.add(env)
            if eid is None:
                continue
            b = self.pool.bodies[eid]
            k = (b["validator"], b["type"], b["view"])
            first = self._first.setdefault(k, eid)
            if first != eid and k not in self.conflicted:
                self.conflicted.add(k)
                ev = sorted([first, eid])
                if ev not in self.state["evidence"]:
                    self.state["evidence"].append(ev)

    def start(self, now):
        if not self.state["started"]:
            self.state["started"], self.state["t_view"] = True, now
            return True
        return False

    # ---------------------------------------------------------------------------------------------- my messages
    def mine(self, t, view):
        for e in self.state["mine"]:
            b = e["body"]
            if b["type"] == t and b["view"] == view:
                return b
        return None

    def _send(self, t, view, **f):
        body = {"v": REVOTE_TAG, "campaign": self.R.campaign, "r": self.R.r, "type": t, "validator": self.me,
                "view": view}
        body.update(f)
        env = self.sign(body)
        self.state["mine"].append(env)
        self.ingest([env])
        return env

    def my_precommits(self):
        return [e["body"] for e in self.state["mine"] if e["body"]["type"] == "precommit"]

    def lock(self):
        pcs = self.my_precommits()
        return max(((b["view"], value_of(b)) for b in pcs), default=None)

    def may_prevote(self, value, just_view):
        """The lock rule (sec. 3.3 / violation V3): for EVERY own precommit (Z, lv): Z == value or just_view > lv."""
        return all(value_of(b) == tuple(value) or just_view > b["view"] for b in self.my_precommits())

    def set_v0(self, value):
        """The view-0 prevote: the record this validator derived itself (as the old single vote). Only in view 0, once."""
        if self.state["started"] and self.state["view"] == 0 and self.mine("prevote", 0) is None:
            self._send("prevote", 0, record_sha=value[0], tau_mem=value[1], just_view=-1, just=[])
            return True
        return False

    # ---------------------------------------------------------------------------------------------- the step
    def final(self):
        f = self.pool.finals()
        return f[0] if f else None

    def _maxviews(self):
        mv = {}
        for b in self.pool.bodies.values():
            mv[b["validator"]] = max(mv.get(b["validator"], -1), b["view"])
        return mv

    def _jump_target(self):
        mv, need = self._maxviews(), self.R.jump_need()
        best = -1
        for w in sorted(set(mv.values())):
            if sum(self.R.stakes[v] for v, x in mv.items() if x >= w) >= need:
                best = w
        return best

    def _enter(self, w, now):
        self.state["view"], self.state["t_view"], self.state["started"] = w, now, True
        if w >= 1 and self.mine("newview", w) is None:
            self._send("newview", w)

    def best_polka(self, below):
        ps = [(v, val, ids) for (v, val), ids in self.pool.polkas().items() if v < below]
        return max(ps) if ps else None

    def tick(self, now):
        """One pass. Returns the final (view, value, precommit ids) once a quorum of valid precommits exists."""
        f = self.final()
        if f:
            return f
        st = self.state
        jt = self._jump_target()
        if jt > st["view"] and jt >= 1:
            self._enter(min(jt, MAX_VIEW), now)
        elif st["started"] and now - st["t_view"] >= self.R.timer(st["view"]) and st["view"] < MAX_VIEW:
            self._enter(st["view"] + 1, now)
        if not st["started"]:
            return None
        w = st["view"]
        if w >= 1:
            if self.R.leader(w) == self.me and self.mine("proposal", w) is None:
                mv = self._maxviews()
                if now - st["t_view"] >= self.R.timer(w) / 4.0 or all(mv.get(v, -1) >= w for v in self.R.stakes):
                    bp = self.best_polka(w)
                    if bp:
                        self._send("proposal", w, record_sha=bp[1][0], tau_mem=bp[1][1], just_view=bp[0], just=bp[2])
                    else:
                        self._send("proposal", w, record_sha=self.default[0], tau_mem=self.default[1], just_view=-1,
                                   just=[])
            if self.mine("prevote", w) is None and (self.R.leader(w), "proposal", w) not in self.conflicted:
                for pid in self.pool.of("proposal", view=w, validator=self.R.leader(w)):
                    if not self.pool.proposal_valid(pid, self.default):
                        continue
                    b = self.pool.bodies[pid]
                    if self.may_prevote(value_of(b), b["just_view"]):
                        self._send("prevote", w, record_sha=b["record_sha"], tau_mem=b["tau_mem"],
                                   just_view=b["just_view"], just=b["just"])
                    break
        if self.mine("precommit", w) is None:
            ignore = {(v, x) for (v, t, x) in self.conflicted if t == "prevote"}
            for (pv, val), ids in sorted(self.pool.polkas(ignore).items()):
                if pv == w:
                    self._send("precommit", w, record_sha=val[0], tau_mem=val[1], polka=ids)
                    break
        return self.final()

    def run(self, now, passes=6):
        """tick() until this validator signs nothing new (entering a view may enable a proposal, a prevote, a
        precommit in the same pass of the caller)."""
        f = None
        for _ in range(passes):
            n = len(self.state["mine"])
            f = self.tick(now)
            if f or len(self.state["mine"]) == n:
                break
        return f

    def next_deadline(self):
        """The next local time at which tick() acts with no new input (view timer, leader's proposal time)."""
        st = self.state
        if not st["started"]:
            return None
        w, t0 = st["view"], st["t_view"]
        out = t0 + self.R.timer(w)
        if w >= 1 and self.R.leader(w) == self.me and self.mine("proposal", w) is None:
            out = min(out, t0 + self.R.timer(w) / 4.0)
        return out

    def doc(self):
        """The validator's revote document: its own messages + every prevote they reference (self-contained)."""
        ids = [env_id(e) for e in self.state["mine"]]
        return {"msgs": list(self.state["mine"]),
                "pool": [self.pool.envs[i] for i in sorted(self.pool.closure(ids)) if i not in ids]}
