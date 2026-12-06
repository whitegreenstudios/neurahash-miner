"""Fixture for the shared-round tests: a REAL (small) inner loop, numpy only (no torch in this slice, per the brief).

A frozen 2-layer net y = W2 tanh((W1 + B A) x) with a trainable LoRA pair (A, B), MSE against a frozen teacher, trained
with a real AdamW (decoupled weight decay, bias correction) for H steps of 8 rows. Rows come from the repo's real corpus
file corpus_data/english.txt, read by ITERATING the file object (never .splitlines()), featurized by hashed character
trigrams. Delta = theta_r - theta_H is encoded as real bf16 (round-to-nearest-even), so leaves carry real optimizer
statistics. `dtype` picks the compute precision (float32 / float64) and `bf16_inputs=True` rounds every matmul input
to bf16 with fp32 accumulation (a bf16 tensor-core GPU): that is how a replica differs from the contributor without
being bit-identical, like the cross-GPU recompute the band must tolerate.

Inner AdamW state (m, v, t) is KEPT per miner across rounds (the measured recipe). The previous round's RECORD binds
each miner to its state (ledger [state_sha, t]); a holder trains from exactly that state (or the fresh init on first
appearance), PUBLISHES its blob (SR.state_blob, content-addressed) and the seat's replica starts from it. Validators (3
throwaway keys, strict majority 2) sign RECEIPTS for every commit, reveal, leaf's bytes and published state blob; the
default times are commit/blob t=10 (D1 = 100) and reveal/leaf t=150 (D3 = 200). The shared-round flag is enabled here.
"""
from __future__ import annotations

import hashlib
import os

import numpy as np

os.environ.setdefault("NEURAHASH_SHARED_ROUND", "shadow")      # the module refuses to run with the flag off

from neura_l1 import shared_round as SR  # noqa: E402

D_IN, HID, D_OUT, RANK = 64, 32, 8, 8
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# PUBLIC MINER (3.10.0): the public repo has no corpus_data/. tests/fixtures/shared_round_english.txt is the exact
# prefix of corpus_data/english.txt this fixture reads (through its 4000th row), so every row is byte-identical.
CORPUS = os.path.join(ROOT, "tests", "fixtures", "shared_round_english.txt")
FINAL_REF = "ab" * 32            # stands for an already finalized lane-step hash


def load_rows(limit=4000):
    rows = []
    with open(CORPUS, "r", encoding="utf-8", errors="replace") as f:
        for line in f:                                   # iterate the file object (split on "\n" only)
            line = line.rstrip("\n")
            if len(line.strip()) >= 20:
                rows.append(line)
            if len(rows) >= limit:
                break
    return rows


def featurize(text):
    v = np.zeros(D_IN, np.float64)
    t = text.lower()
    for i in range(len(t) - 2):
        h = int.from_bytes(hashlib.blake2s(t[i:i + 3].encode("utf-8", "replace"), digest_size=4).digest(), "little")
        v[h % D_IN] += 1.0
    n = np.linalg.norm(v)
    return v / n if n else v


class Task:
    def __init__(self, seed=7, n_rows=4000):
        rng = np.random.default_rng(seed)
        self.rows = load_rows(n_rows)
        self.X = np.stack([featurize(r) for r in self.rows]).astype(np.float64)
        self.W1 = rng.standard_normal((HID, D_IN)) / np.sqrt(D_IN)
        self.W2 = rng.standard_normal((D_OUT, HID)) / np.sqrt(HID)
        wt = rng.standard_normal((HID, D_IN)) / np.sqrt(D_IN)
        self.Y = np.tanh(self.X @ (self.W1 + 0.5 * wt).T) @ self.W2.T

    def theta0(self, seed=11):
        rng = np.random.default_rng(seed)
        return {"lora_A": (rng.standard_normal((RANK, D_IN)) * 0.05).astype(np.float32),
                "lora_B": np.zeros((HID, RANK), np.float32)}

    def warm_start(self, steps=10):
        """theta_r and the inner AdamW state after `steps` real steps from theta0 on rows 3000.. (a round r > 0:
        B != 0 and warm moments, as in the measured recipe, which KEEPS inner state across rounds)."""
        if getattr(self, "_warm", None) is None:
            rows = list(range(3000, 3000 + 8 * steps))
            _, st, th = inner_train(self, self.theta0(), rows, steps)
            self._warm = (th, st)
        return self._warm

    def grads(self, theta, idx, dtype, bf16_inputs=False):
        def q(z):
            if not bf16_inputs:
                return z
            return SR.bf16_to_fp32(SR.fp32_to_bf16(z.astype(np.float32))).astype(dtype)
        A = theta["lora_A"].astype(dtype)
        B = theta["lora_B"].astype(dtype)
        X = self.X[idx].astype(dtype)
        Yt = self.Y[idx].astype(dtype)
        W1, W2 = self.W1.astype(dtype), self.W2.astype(dtype)
        weff = W1 + B @ A
        Hh = q(X) @ q(weff).T
        T = np.tanh(Hh)
        Yp = q(T) @ q(W2).T
        n = dtype(len(idx))
        dY = (Yp - Yt) / n
        dH = (dY @ W2) * (1 - T * T)
        dW = dH.T @ X
        loss = float(0.5 * np.sum((Yp - Yt) ** 2) / n)
        return {"lora_A": B.T @ dW, "lora_B": dW @ A.T}, loss


def inner_train(task, theta, rows_idx, h_steps, rows_per_step=8, dtype=np.float32, state=None, bf16_inputs=False,
                lr=1e-2, b1=0.9, b2=0.999, eps=1e-8, wd=0.01):
    """H real AdamW steps from theta on rows_idx (len == h_steps * rows_per_step). Returns (delta_u16, state, theta_H).
    The input `state` is never mutated."""
    dt = np.dtype(dtype).type
    p = {k: np.asarray(v, np.float32).astype(dt) for k, v in theta.items()}
    st = state or {"t": 0, "m": {k: np.zeros_like(v) for k, v in p.items()}, "v": {k: np.zeros_like(v) for k, v in p.items()}}
    st = {"t": st["t"], "m": {k: np.asarray(v).astype(dt) for k, v in st["m"].items()},
          "v": {k: np.asarray(v).astype(dt) for k, v in st["v"].items()}}
    for s in range(h_steps):
        idx = rows_idx[s * rows_per_step:(s + 1) * rows_per_step]
        g, _ = task.grads(p, idx, dt, bf16_inputs)
        st["t"] += 1
        t = st["t"]
        for k in sorted(p):
            p[k] = p[k] - dt(lr * wd) * p[k]
            st["m"][k] = dt(b1) * st["m"][k] + dt(1 - b1) * g[k]
            st["v"][k] = dt(b2) * st["v"][k] + dt(1 - b2) * g[k] * g[k]
            mh = st["m"][k] / dt(1 - b1 ** t)
            vh = st["v"][k] / dt(1 - b2 ** t)
            p[k] = p[k] - dt(lr) * mh / (np.sqrt(vh) + dt(eps))
    theta_h = {k: v.astype(np.float32) for k, v in p.items()}
    delta = {k: SR.fp32_to_bf16(np.asarray(theta[k], np.float32) - theta_h[k]) for k in sorted(theta)}
    return delta, st, theta_h


def key(i, tag="shared-round-test"):
    from eth_account import Account
    return Account.from_key(hashlib.sha256(("%s|%d" % (tag, i)).encode()).digest())


def addr(i, tag="shared-round-test"):
    """The CANONICAL (lower-case 0x) address of throwaway test key i: the only form the protocol accepts."""
    return key(i, tag).address.lower()


def validators(n=3):
    return [key(i, tag="shared-round-validator") for i in range(n)]


_TASK = None


def task():
    global _TASK
    if _TASK is None:
        _TASK = Task()
    return _TASK




def salt_for(hd, seat, addr):
    return hashlib.sha256(("salt|%s|%d|%d|%s" % (hd["campaign"], hd["r"], seat, addr)).encode()).hexdigest()


def state_id(st):
    return SR.state_sha(SR.state_blob(st))


def receipts_for(hd, vals, kind, obj, t):
    """One receipt per validator in `vals` for `obj` (a signed object for kinds commit/reveal, else a sha)."""
    oid = SR.obj_id(obj) if kind in ("commit", "reveal") else obj
    return [SR.make_receipt(v, hd, kind, oid, t) for v in vals]


def record(rnd, commits=None, reveals=None, ct=None, rt=None, states=None, st_t=10, vals=None, lt=None,
           leaves=None, afters=None, at_t=150):
    """Receipts for a round record: every commit at ct(c) (default 10), every reveal at rt(rv) (default 150), the
    LEAF BYTES of every revealed leaf at lt(rv) (default 150; `leaves` = the leaf shas to receipt, default all revealed
    ones), every published START state blob sha in `states` at st_t (default: the round's published start blobs) and
    every published AFTER-state blob sha in `afters` at at_t (default: all published after-states, t = 150 <= D3).
    `vals` = the validators that sign (default all three)."""
    hd, vals = rnd["header"], rnd["vals"] if vals is None else vals
    commits = rnd["commits"] if commits is None else commits
    reveals = rnd["reveals"] if reveals is None else reveals
    states = rnd["start_blobs"] if states is None else states
    afters = rnd["after_blobs"] if afters is None else afters
    out = []
    for c in commits:
        out += receipts_for(hd, vals, "commit", c, 10 if ct is None else ct(c))
    lt_of = {}
    for rv in reveals:
        out += receipts_for(hd, vals, "reveal", rv, 150 if rt is None else rt(rv))
        lt_of.setdefault(rv["body"]["leaf_sha"], 150 if lt is None else lt(rv))
    for sha in sorted(lt_of):
        if leaves is None or sha in leaves:
            out += receipts_for(hd, vals, "leaf", sha, lt_of[sha])
    for s in sorted(states):
        out += receipts_for(hd, vals, "blob", s, st_t)
    for s in sorted(set(afters)):
        out += receipts_for(hd, vals, "blob", s, at_t)
    return out


def close(rnd, commits=None, reveals=None, receipts=None, leaves=None, blobs=None, now=200, header_sig=None):
    return SR.close_round(rnd["header"], rnd["prev"], rnd["commits"] if commits is None else commits,
                          rnd["reveals"] if reveals is None else reveals,
                          rnd["receipts"] if receipts is None else receipts,
                          rnd["leaves"] if leaves is None else leaves,
                          rnd["blobs"] if blobs is None else blobs, now, rnd["theta"],
                          header_sig=rnd["header_sig"] if header_sig is None else header_sig, anchor=rnd["anchor"])


def rederive(rnd, body, **kw):
    from neura_l1 import shared_round_verify as V
    args = dict(header_sig=rnd["header_sig"], prev_record=rnd["prev"], anchor=rnd["anchor"],
                validators=[v.address for v in rnd["vals"]],
                commits=rnd["commits"], reveals=rnd["reveals"], receipts=rnd["receipts"], leaves=rnd["leaves"],
                blobs=rnd["blobs"], theta=rnd["theta"])
    args.update(kw)
    return V.rederive(body, rnd["header"], **args)


def verified(rnd, body, **kw):
    ok, v = rederive(rnd, body, **kw)
    assert ok, v
    return v


# The SCREEN band of this numpy fixture (fp32 holder vs bf16-input replica on a tiny 2-layer model): the pre-E0
# placeholder values, which this fixture passes honestly. SR.DEFAULT_BAND is now E0's GLM-measured band (H = 25),
# whose far-element test (2^-13, 507 ppm) is stricter than this fixture's honest cross-"GPU" noise (2026-11-30).
FIXTURE_BAND = {"c_min_ppm": 999_000, "l_max_ppm": 50_000, "ppm_max": 100, "elem_atol_exp": 10}


def params(th, k=4, h_steps=5, epoch_beacon="cd" * 32, vals=None, **hkw):
    """The round parameter set of the fixture (fixed in the campaign's genesis config). Fixture default
    max_screen_seats = K_MAX (2026-11-30): the fixture's miners are undeclared (singleton determinism classes, every
    seat screen tier) unless a test passes `classes`, so the pre-class tests keep all K seats; class tests pass the
    protocol default (1) or their own value explicitly."""
    vals = validators() if vals is None else vals
    hkw.setdefault("max_screen_seats", SR.K_MAX)
    hkw.setdefault("band", dict(FIXTURE_BAND))
    return SR.make_params(param_spec=SR.param_spec_of(th), validators=[v.address for v in vals], k=k, d_commit=100,
                          d_close=200, h_steps=h_steps, rows_per_step=8, epoch_beacon=epoch_beacon, **hkw)


def warm_record(campaign, r, miners, states, prm, theta_root_hex, prev=FINAL_REF):
    """A previous-round record whose ledger binds each miner to its given kept state (models finalized history of a
    chain with parameters `prm` whose last close produced theta_root_hex)."""
    return SR.make_record(campaign, r, prev, miners, {m: [state_id(s), int(s["t"])] for m, s in states.items()},
                          "ab" * 32, params_sha=SR.params_sha(campaign, prm), theta_next_root=theta_root_hex,
                          status="genesis" if r == 0 else "commit")


def genesis(campaign, th, miners, prm):
    """(config, genesis record, pinned genesis hash) of a campaign starting at theta `th`."""
    cfg = SR.make_config(campaign, SR.theta_root(th), miners, prm)
    rec = SR.genesis_record(cfg, FINAL_REF)
    return cfg, rec, SR.record_sha(rec)


def closer_acct(hd, vals):
    return [v for v in vals if v.address.lower() == hd["closer"]][0]


def fingerprint(gpu, **kw):
    """A throwaway determinism fingerprint for GPU model `gpu` (2026-11-30 class tests)."""
    base = dict(gpu_model=str(gpu), framework_build="2.9.1+cu130", toolkit_build="13.0", dnn_build="9.13",
                driver_major="581", runner_sha="ab" * 20,
                determinism_flags={"bf16_reduced_precision_reduction": "0", "deterministic_algorithms": "1"})
    base.update(kw)
    return SR.det_fingerprint(**base)


def gpu_class(gpu):
    return SR.det_class(fingerprint(gpu))


def miner_addrs(n_miners=12):
    return [key(i).address.lower() for i in range(n_miners)]


def build_round(k=4, n_miners=12, h_steps=5, r=1, prev=None, epoch_beacon="cd" * 32, theta=None,
                miner_states=None, campaign="sr-test", replica_from=None, after_override=None, replica_for=None,
                start_override=None, anchor=None, classes=None, true_gpu=None, perturb=None, no_commit=None,
                vals=None, **hkw):
    """One full round on the fixture from theta_r (default: the warm start).

    `prev` is the previous round's record (default: a record of round r-1 whose ledger binds every miner to its kept
    state: `miner_states` {addr: state}, default the warm state for everyone). Holders (contributors, spares) train
    from their BOUND state (the ledger's, or the fresh init on first appearance; `start_override[addr] = "init"` makes a
    holder declare the fresh init instead, e.g. a miner that lost its state; its replica still uses the ledger); the replica of seat s starts from the
    bound state of `replica_from[s]` (default: the seat contributor) with bf16 matmul inputs (= another GPU) and names
    `replica_for[s]` (default replica_from[s]) as the holder it recomputed for.
    `anchor` is the round's external anchor (default: StubAnchor(campaign, all miners, classes=classes).anchor(r), a
    simulated finalized lane source; roles come from its registry minus the validators). 2026-11-30: `classes`
    {addr: det_class} is the registered class map (default: every miner undeclared = its own class). A recompute
    (replica, auditor) whose TRUE GPU equals the holder's computes in fp32 like the holder (bit-identical); a
    different true GPU computes with bf16 matmul inputs. `true_gpu` {addr: gpu} is each miner's REAL device (default:
    its registered class, i.e. honest declarations; undeclared miners are all different devices); `perturb` = miners
    that flip the low bit of one element of their leaf (one differing byte); `no_commit` = miners that do not commit.
    Auditors commit by default (their optional third in-class recompute). `vals` = the validator accounts (default
    validators(), 3; slice 2 passes the lane's 4 staked validators).
    Every trainer commits (state_after_sha = its post-round state, or `after_override[addr]`: a sha (not published)
    or a state dict (published)) and reveals and publishes its after-state; validators receipt commits, reveals, leaf
    bytes, non-init start-state blobs (t = 10) and after-state blobs (t = 150) at the default times. The header is
    signed by its closer of record. Returns header, header_sig, prev, roles, accts, vals, miners, commits, reveals,
    receipts, leaves {sha: delta}, blobs {sha: bytes} (alias states_pub), start_blobs, after_blobs, theta, state (warm),
    by_role[role][seat] = [(m, delta, commit, reveal, salt, state_after, start_state)]."""
    tk = task()
    th, st = tk.warm_start()
    if theta is not None:
        th = theta
    accts = {}
    for i in range(n_miners):
        a = key(i)
        accts[a.address.lower()] = a
    vals = validators() if vals is None else list(vals)
    prm = params(th, k=k, h_steps=h_steps, epoch_beacon=epoch_beacon, vals=vals, **hkw)
    if prev is None:
        local = {m: (st if miner_states is None else miner_states[m]) for m in accts}
        prev = warm_record(campaign, r - 1, list(accts), local, prm, SR.theta_root(th))
    else:
        local = dict(miner_states or {})
    anc = SR.StubAnchor(campaign, list(accts), classes=classes).anchor(r) if anchor is None else anchor
    hd = SR.make_header(prev, prm, anc)
    roles = SR.assign_roles(hd["beacon"], hd, SR.round_miners(anc, prm["validators"]))
    start_override = start_override or {}

    def start_of(m, holder=True):
        if holder and start_override.get(m) == "init":
            return SR.fresh_state(hd["param_spec"]), hd["init_state_sha"]
        sha, t = SR.bound_state(hd, prev, m)
        if sha == hd["init_state_sha"]:
            return SR.fresh_state(hd["param_spec"]), sha
        assert state_id(local[m]) == sha, "fixture: local state != ledger"    # (t is the protocol's check)
        return local[m], sha

    contrib_of = {seat: m for m, (role, seat) in roles.items() if role == "contributor"}
    src = dict(contrib_of)
    src.update(replica_from or {})
    names = dict(src)
    names.update(replica_for or {})
    commits, reveals, leaves, blobs, by_role, start_blobs, after_blobs = [], [], {}, {}, {}, set(), []
    gpu = {m: ("undeclared", m) for m in accts}
    gpu.update({m: ("class", c) for m, c in (classes or {}).items()})
    gpu.update({m: ("gpu", g) for m, g in (true_gpu or {}).items()})
    holder_of = {}
    for m, (role, seat) in roles.items():
        if role == "contributor":
            holder_of[seat] = m
    for m, (role, seat) in sorted(roles.items()):
        if role == "aggregator" or m in (no_commit or ()):
            continue
        recompute = role in ("replica", "auditor")
        start, ssha = start_of(src[seat], holder=False) if recompute else start_of(m)
        if ssha != hd["init_state_sha"]:
            blobs[ssha] = SR.state_blob(start)
            start_blobs.add(ssha)
        rows = SR.seat_rows(epoch_beacon, len(tk.rows), hd, seat)
        other_gpu = recompute and gpu[m] != gpu[holder_of.get(seat, src[seat])]
        d, st_after, _ = inner_train(tk, th, rows, h_steps, state=start, bf16_inputs=bool(other_gpu))
        if m in (perturb or ()):
            d = {n: v.copy() for n, v in d.items()}
            first = sorted(d)[0]
            d[first].reshape(-1)[0] ^= np.uint16(1)
        salt = salt_for(hd, seat, m)
        ov = (after_override or {}).get(m)
        if isinstance(ov, dict):
            after = state_id(ov)
            blobs[after] = SR.state_blob(ov)
            after_blobs.append(after)
        elif ov is not None:
            after = ov
        else:
            after = state_id(st_after)
            blobs[after] = SR.state_blob(st_after)
            after_blobs.append(after)
        c = SR.make_commit(accts[m], hd, seat, role, d, len(rows), ssha, salt, after,
                           names[seat] if recompute else "")
        rv = SR.make_reveal(accts[m], hd, c, d, salt)
        commits.append(c)
        reveals.append(rv)
        leaves[SR.leaf_sha(d)] = d
        by_role.setdefault(role, {}).setdefault(seat, []).append((m, d, c, rv, salt, st_after, start))
    rnd = {"header": hd, "header_sig": SR.sign_header(closer_acct(hd, vals), hd)["sig"], "prev": prev,
           "roles": roles, "accts": accts, "vals": vals, "miners": SR.round_miners(anc, prm["validators"]),
           "anchor": anc, "commits": commits,
           "reveals": reveals, "leaves": leaves, "blobs": blobs, "states_pub": blobs,
           "start_blobs": sorted(start_blobs), "after_blobs": sorted(set(after_blobs)), "theta": th, "state": st,
           "by_role": by_role, "epoch_beacon": epoch_beacon, "local": local, "params": prm}
    rnd["receipts"] = record(rnd)
    return rnd


def per_miner_states(n_miners=12, steps=2):
    """Each miner's OWN warm inner state: the shared warm start plus `steps` real steps on miner-specific rows."""
    tk = task()
    th, st = tk.warm_start()
    out = {}
    for i in range(n_miners):
        rows = list(range(100 + 16 * steps * i, 100 + 16 * steps * i + 8 * steps))
        _, s_i, _ = inner_train(tk, th, rows, steps, state=st)
        out[addr(i)] = s_i
    return out


def advance(rnd, body, ver, states, th):
    """Apply one verified close: (next record, the miners' kept states, theta_{r+1}). A commit moves every updated
    holder to its committed after-state (or back to the fresh init) and the model by the aggregate; a void moves
    neither."""
    hd = rnd["header"]
    rec = SR.next_record(rnd["prev"], hd, ver, rnd["anchor"])
    if body["status"] != "commit":
        assert rec["states"] == rnd["prev"]["states"] and rec["theta_next_root"] == hd["theta_root"]
        return rec, states, th
    after = {}
    for role in ("contributor", "spare"):
        for seat, lst in rnd["by_role"].get(role, {}).items():
            for (m, d, c, rv, salt, st_after, start) in lst:
                after[m] = st_after
    states = dict(states)
    for m, sha, t in body["state_updates"]:
        if sha == hd["init_state_sha"]:
            states[m] = SR.fresh_state(hd["param_spec"])
            assert t == 0
            continue
        assert state_id(after[m]) == sha and int(after[m]["t"]) == t
        states[m] = after[m]
    lv = rnd["leaves"]
    fx = [SR.clip_fixed(SR.to_fixed(lv[e["leaf_sha"]]), int(body["tau"]))[0] for e in body["included"]]
    tree = SR.aggregate_tree(fx, hd["fanin"])
    th = SR.apply_aggregate(th, tree["root_sum"], tree["count"])
    assert SR.theta_root(th) == body["theta_next_root"] == rec["theta_next_root"]
    return rec, states, th


def run_rounds(n_rounds=3, k=4, n_miners=12, h_steps=5, genesis=False, campaign="sr-test", **hkw):
    """>= 3 consecutive CHAINED rounds with per-miner kept inner state and rotating seats. Round 1's previous record
    is either a record binding each miner to its own warm state (default) or the campaign's GENESIS record (empty
    ledger: every miner starts from the fresh init). Each round's record is next_record(prev, header, Verified), so
    its hash is the next header's beacon_ref, its theta_next_root the next header's theta_root and its ledger binds
    every holder to the state_after it committed. `hkw` go to the parameter set (fixed for the whole chain; e.g. a
    band: from the FRESH init AdamW's first steps are sign-like, so the bf16-input replica flips more elements than
    the warm-start placeholder band allows; the GLM band is unmeasured, E0).
    Returns a list of (rnd, status, body, verified)."""
    tk = task()
    th, _ = tk.warm_start()
    miners = [addr(i) for i in range(n_miners)]
    prm = params(th, k=k, h_steps=h_steps, **hkw)
    if genesis:
        states = {}
        _, prev, _ = globals()["genesis"](campaign, th, miners, prm)
    else:
        states = per_miner_states(n_miners)
        prev = warm_record(campaign, 0, miners, states, prm, SR.theta_root(th))
    out = []
    for r in range(1, n_rounds + 1):
        rnd = build_round(k=k, n_miners=n_miners, h_steps=h_steps, r=r, prev=prev, theta=th, miner_states=states,
                          campaign=campaign, **hkw)
        st, body = close(rnd)
        ver = verified(rnd, body)
        out.append((rnd, st, body, ver))
        prev, states, th = advance(rnd, body, ver, states, th)
    return out
