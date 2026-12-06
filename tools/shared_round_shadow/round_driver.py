"""Round driver of the shadow harness: one ShadowLane runs chained shared-update rounds end to end.

Per round r (public step-1 API only):
  anchor = provider.anchor(r); header = SR.make_header(prev, params, anchor); roles = SR.assign_roles(...)
  every trainer (contributor, spare, replica/screener, auditor; aggregators do not train) gets a SeatJob with its
  protocol-fixed start state (holders: the ledger-bound state; recomputes: the seat holder's) and rows (SR.seat_rows);
  the trainer returns a SeatOutput; the seat adapter makes its commit, reveal, leaf and state blobs;
  every simulated validator receipts every object at fixed times inside the deadlines;
  the closer of record signs the header and closes (SR.close_round);
  EVERY validator re-derives the close independently (V.rederive, each with its own aggregation fan-in);
  band metrics (cosine, rel L2, far ppm) are computed for every contributor-vs-checker pair;
  the record chain advances (SR.next_record) and theta moves by the verified aggregate (SHADOW: theta stays inside
  the harness; nothing is merged into a live model, nothing is paid).
"""
from __future__ import annotations

import copy
import hashlib

import numpy as np

from neura_l1 import shared_round as SR
from neura_l1 import shared_round_verify as V

from . import seat_adapter as SA


def require_shadow():
    if SR.mode() != "shadow":
        raise RuntimeError("the shadow harness needs NEURAHASH_SHARED_ROUND=shadow (the protocol refuses otherwise)")


def _salt(hd, seat, miner, secret):
    return hashlib.sha256(("shadow-salt|%s|%s|%d|%d|%s" % (secret, hd["campaign"], hd["r"], seat, miner)).encode()
                          ).hexdigest()


def _outcome_digest(body):
    return hashlib.sha256(V.close_outcome(body)).hexdigest()


class ShadowLane:
    """Chained shadow rounds.

    accts       {canonical address: signing account} of every miner the anchor may register
    validators  list of validator accounts (they sign receipts; the closer of record is drawn among them)
    params      SR.make_params(...) (fixed for the chain)
    provider    an anchor.AnchorProvider (StubAnchorProvider now; LaneAnchorProvider after step 2)
    trainer     callable(SeatJob) -> SeatOutput (fixture trainer in tests; ReplayTrainer for the GPU run)
    devices     {miner: true device id} (shadow bookkeeping: which box really ran it)
    prev        the previous record (genesis record or a record binding warm states)
    states      {miner: kept inner state} matching prev's ledger (empty for a genesis start)
    theta       theta_r as {name: fp32}
    tamper      {miner: fn(leaf) -> leaf} applied to that miner's output before commit (adversary test hook)
    check_env   verify each output's fingerprint against the header class (environment mismatch -> VOID reading)
    """

    def __init__(self, *, campaign, accts, validators, params, provider, trainer, theta, prev, states=None,
                 devices=None, tamper=None, check_env=True, salt_secret="shadow", config=None, pinned_sha=None,
                 t_commit=None, t_reveal=None):
        require_shadow()
        self.campaign, self.accts, self.vals, self.params = campaign, dict(accts), list(validators), params
        self.provider, self.trainer, self.theta, self.prev = provider, trainer, theta, prev
        self.states = dict(states or {})
        self.devices = dict(devices or {})
        self.tamper = dict(tamper or {})
        self.check_env, self.salt_secret = check_env, salt_secret
        self.config, self.pinned_sha = config, pinned_sha
        self.chain, self.anchors = [prev], []
        d1, d3 = params["d_commit"], params["d_close"]
        self.t_commit = max(1, d1 // 10) if t_commit is None else int(t_commit)
        self.t_reveal = d1 + (d3 - d1) // 2 if t_reveal is None else int(t_reveal)

    # -------------------------------------------------------------------------------------------- helpers
    def _start_of(self, hd, m):
        sha, t = SR.bound_state(hd, self.prev, m)
        if sha == hd["init_state_sha"]:
            return SR.fresh_state(hd["param_spec"]), sha
        st = self.states.get(m)
        if st is None or SR.state_sha(SR.state_blob(st)) != sha:
            raise RuntimeError("harness: local kept state of %s does not match its ledger binding" % m)
        return st, sha

    def _receipts(self, hd, commits, reveals, blobs_start, blobs_after):
        out = []
        for v in self.vals:
            for c in commits:
                out.append(SR.make_receipt(v, hd, "commit", SR.obj_id(c), self.t_commit))
            for rv in reveals:
                out.append(SR.make_receipt(v, hd, "reveal", SR.obj_id(rv), self.t_reveal))
            for sha in sorted({rv["body"]["leaf_sha"] for rv in reveals}):
                out.append(SR.make_receipt(v, hd, "leaf", sha, self.t_reveal))
            for sha in sorted(blobs_start):
                out.append(SR.make_receipt(v, hd, "blob", sha, self.t_commit))
            for sha in sorted(set(blobs_after) - set(blobs_start)):
                out.append(SR.make_receipt(v, hd, "blob", sha, self.t_reveal))
        return out

    def _band(self, hd, a, b):
        ok, st = V.band_check(a, b, scale_exp=hd["scale_exp"], elem_clip_exp=hd["elem_clip_exp"],
                              param_spec=hd["param_spec"], **hd["band"])
        return {"pass": bool(ok), "cosine": st.get("cosine"), "rel_l2": st.get("rel_l2"),
                "far_ppm": st.get("far_ppm"), "reason": st.get("reason", "")}

    # -------------------------------------------------------------------------------------------- one round
    def run_round(self, r, forge=None):
        """Run round r. `forge` = fn(close_body) -> body: a dishonest closer publishes a modified body (validators
        must reject it). Returns the round entry for the report."""
        anc = self.provider.anchor(r)
        hd = SR.make_header(self.prev, self.params, anc)
        miners = SR.round_miners(anc, self.params["validators"])
        roles = SR.assign_roles(hd["beacon"], hd, miners)
        holder = {s: m for m, (ro, s) in roles.items() if ro == "contributor"}
        env_problems, commits, reveals, leaves, blobs, start_b, after_b = [], [], [], {}, {}, set(), []
        outs, by_seat = {}, {}
        for m, (role, seat) in sorted(roles.items()):
            if role == "aggregator":
                continue
            recompute = role in ("replica", "auditor")
            src = holder.get(seat, m) if recompute else m
            start, ssha = self._start_of(hd, src)
            rows = SR.seat_rows(hd["epoch_beacon"], self.n_rows, hd, seat)
            job = SA.SeatJob(r=r, miner=m, role=role, seat=seat, device=self.devices.get(m, m),
                             holder_device=self.devices.get(src, src), theta=self.theta,
                             start_state=copy.deepcopy(start), start_state_sha=ssha, rows=rows,
                             h_steps=hd["h_steps"], rows_per_step=hd["rows_per_step"])
            out = self.trainer(job)
            if self.check_env:
                ok, why = SA.check_environment(hd, m, out.fingerprint)
                if not ok:
                    env_problems.append({"miner": m, "role": role, "seat": seat, "why": why})
            if m in self.tamper:
                out = SA.SeatOutput(leaf=self.tamper[m](out.leaf), state_after=out.state_after, n_rows=out.n_rows,
                                    fingerprint=out.fingerprint, meta=dict(out.meta, tampered=True))
            c, rv, lf, bl = SA.seat_objects(self.accts[m], hd, job, out, _salt(hd, seat, m, self.salt_secret),
                                            src if recompute else "")
            commits.append(c)
            reveals.append(rv)
            leaves[SR.leaf_sha(lf)] = lf
            blobs.update(bl)
            if ssha != hd["init_state_sha"]:
                start_b.add(ssha)
            after_b.append(c["body"]["state_after_sha"])
            outs[m] = out
            by_seat.setdefault(seat, []).append((m, role, lf))
        receipts = self._receipts(hd, commits, reveals, start_b, after_b)
        closer = [v for v in self.vals if v.address.lower() == hd["closer"]][0]
        hsig = SR.sign_header(closer, hd)["sig"]
        status, body = SR.close_round(hd, self.prev, commits, reveals, receipts, leaves, blobs, self.params["d_close"],
                                      self.theta, header_sig=hsig, anchor=anc)
        published = forge(copy.deepcopy(body)) if forge else body
        verdicts, vers = [], []
        for i, v in enumerate(self.vals):
            fanin = None if i == 0 else 2 + i          # each validator its own tree shape (aggregate is invariant)
            ok, res = V.rederive(published, hd, header_sig=hsig, prev_record=self.prev, anchor=anc,
                                 validators=[x.address for x in self.vals], commits=commits, reveals=reveals,
                                 receipts=receipts, leaves=leaves, blobs=blobs, theta=self.theta, fanin=fanin)
            if ok:
                verdicts.append({"validator": v.address.lower(), "ok": True, "outcome": _outcome_digest(res.body),
                                 "status": res.body["status"]})
                vers.append(res)
            else:
                verdicts.append({"validator": v.address.lower(), "ok": False, "mismatch": res})
        oks = [x["ok"] for x in verdicts]
        digests = {x.get("outcome") for x in verdicts if x["ok"]}
        agree = (all(oks) and len(digests) == 1) or (not any(oks))
        entry = {"r": r, "closer": hd["closer"], "header_sha": SR.header_sha(hd), "status": published["status"],
                 "honest_status": status, "forged": forge is not None, "validators": verdicts,
                 "accepted_by": sum(oks), "agreement": bool(agree),
                 "seats": self._seat_metrics(hd, roles, by_seat),
                 "included": [{k: e[k] for k in ("seat", "leaf_signer", "tier", "band", "screen_band", "verified")}
                              for e in published.get("included", [])],
                 "dropped": published.get("dropped", []),
                 "faults": [{"kind": f.get("kind"), "seat": f.get("seat")} for f in published.get("faults", [])],
                 "env_problems": env_problems, "tampered": sorted(m for m in self.tamper if m in outs)}
        if vers and all(oks):
            ver = vers[0]
            rec = SR.next_record(self.prev, hd, ver, anc)
            self._leaves_seen = leaves
            self._advance(hd, ver.body, outs, roles)
            self.prev = rec
            self.chain.append(rec)
            self.anchors.append(anc)
            entry["lineage"] = {"record_sha": SR.record_sha(rec), "unverified": list(rec["unverified"]),
                                "theta_next_root": rec["theta_next_root"]}
        else:
            entry["lineage"] = {"record_sha": None, "unverified": list(self.prev["unverified"]),
                                "theta_next_root": None, "note": "no verified close: chain not advanced"}
        return entry

    n_rows = 4000          # row-universe size handed to SR.seat_rows (the runner's --n-rows)

    def _seat_metrics(self, hd, roles, by_seat):
        cls = hd["det_classes"]
        out = []
        for seat, lst in sorted(by_seat.items()):
            hold = [x for x in lst if x[1] == "contributor"]
            if not hold:
                continue
            hm, _, hleaf = hold[0]
            for m, role, lf in lst:
                if m == hm or role not in ("replica", "auditor"):
                    continue
                kind = "in_class" if cls.get(m) == cls.get(hm) else "cross_class"
                rec = {"seat": seat, "holder": hm, "checker": m, "role": role, "kind": kind,
                       "bit_identical": SR.leaf_sha(lf) == SR.leaf_sha(hleaf),
                       "honest": hm not in self.tamper and m not in self.tamper}
                rec.update(self._band(hd, hleaf, lf))
                out.append(rec)
        return out

    def _advance(self, hd, body, outs, roles):
        if body["status"] != "commit":
            return
        for m, sha, t in body["state_updates"]:
            if sha == hd["init_state_sha"]:
                self.states[m] = SR.fresh_state(hd["param_spec"])
            else:
                st = outs[m].state_after
                assert SR.state_sha(SR.state_blob(st)) == sha and int(st["t"]) == t
                self.states[m] = st
        fx = [SR.clip_fixed(SR.to_fixed(self._leaf_of(body, e), hd["scale_exp"], hd["elem_clip_exp"]),
                            int(body["tau"]))[0] for e in body["included"]]
        tree = SR.aggregate_tree(fx, hd["fanin"])
        th = SR.apply_aggregate(self.theta, tree["root_sum"], tree["count"], scale_exp=hd["scale_exp"],
                                outer_lr=tuple(hd["outer_lr"]))
        if SR.theta_root(th) != body["theta_next_root"]:
            raise RuntimeError("harness: theta_next_root does not reproduce")
        self.theta = th

    def _leaf_of(self, body, e):
        return self._leaves_seen[e["leaf_sha"]]

    def run(self, rounds, start_r=1, forge_at=None, report=None):
        """Run `rounds` rounds from start_r; forge_at {r: forge fn}. Appends entries to `report` (ShadowReport)."""
        entries = []
        for r in range(start_r, start_r + rounds):
            entry = self.run_round(r, (forge_at or {}).get(r))
            entries.append(entry)
            if report is not None:
                report.add(entry)
        return entries

    def chain_ok(self):
        """SR.check_chain over the records so far (needs a genesis config + pinned hash)."""
        if self.config is None:
            return None
        return bool(SR.check_chain(self.chain, self.config, self.pinned_sha, self.anchors))


def warm_prev(campaign, r, miners, states, params, theta_root_hex, prev_ref):
    """A record of round r binding every miner to its kept state (models finalized history before the shadow)."""
    return SR.make_record(campaign, r, prev_ref, miners,
                          {m: [SR.state_sha(SR.state_blob(s)), int(s["t"])] for m, s in states.items()},
                          "ab" * 32, params_sha=SR.params_sha(campaign, params), theta_next_root=theta_root_hex,
                          status="genesis" if r == 0 else "commit")


def genesis(campaign, theta, miners, params, genesis_ref):
    """(config, genesis record, pinned hash) for a chain starting at theta."""
    cfg = SR.make_config(campaign, SR.theta_root(theta), miners, params)
    rec = SR.genesis_record(cfg, genesis_ref)
    return cfg, rec, SR.record_sha(rec)
