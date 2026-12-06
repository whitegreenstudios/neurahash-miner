"""MinerNode: one miner's independent loop (no central driver).

Per round r = tip + 1 the miner derives the anchor, header and roles itself and sees its own role:
  idle        no training role this round (or the round is a no-round): it only follows finality
  start       a HOLDER (contributor / spare) publishes which start state it uses: its ledger-bound kept state (bytes
              re-published if the relay lost them) or the fresh init (a miner that lost its state rejoins from t = 0).
              A RECOMPUTE seat (replica / auditor) waits for its holder's start document and fetches those bytes.
  train       H steps from theta_r on SR.seat_rows (the injected trainer: the numpy fixture in tests, the unchanged
              seat_runner path on a GPU box). The output is saved locally first, so a restart never retrains.
  commit      seat_adapter.seat_objects -> signed commit, published under its own name
  reveal      ONLY after a validator quorum signed the phase note "reveal" (every expected commit is fixed, or D1
              passed): leaf bytes + after-state bytes, then the signed reveal
  done        waits for the round's FINAL record (commit or void), adopts it, keeps its after-state iff the ledger
              took it, releases its consumed round documents, and moves to round r + 1.
A miner never waits on another miner directly and never trusts the relay: a missing peer only makes the round VOID.
"""
from __future__ import annotations

import hashlib
import os

from neura_l1 import shared_round as SR
from shared_round_shadow import seat_adapter as SA

from .core import NodeBase, jdump, jload
from .validator import TRAIN_ROLES

RECOMPUTE = ("replica", "auditor")


class MinerNode(NodeBase):
    role_name = "miner"

    def __init__(self, campaign, acct, relay, workdir, trainer, *, device=None, tamper=None, **kw):
        super().__init__(campaign, acct, relay, workdir, **kw)
        if self.me not in campaign.config["registry"]:
            raise ValueError("this key is not in the manifest's miner registry")
        self.trainer = trainer
        self.device = device or self.me
        self.tamper = tamper            # test hook: fn(leaf) -> leaf applied before the commit (a dishonest miner)
        self.max_train_tries = 2        # same approach twice, then sit the round out (it closes VOID without us)

    # ------------------------------------------------------------------------------------------- kept state
    def _kept(self, sha):
        k = jload(self._p("kept.json"))
        if not k or k.get("sha") != sha:
            return None
        try:
            with open(self._p("kept.bin"), "rb") as f:
                blob = f.read()
        except OSError:
            return None
        if SR.state_sha(blob) != sha:
            return None
        return blob

    def _keep(self, blob, t):
        with open(self._p("kept.bin.tmp"), "wb") as f:
            f.write(blob)
        os.replace(self._p("kept.bin.tmp"), self._p("kept.bin"))
        jdump(self._p("kept.json"), {"sha": SR.state_sha(blob), "t": int(t)})

    def _salt(self, hd, seat):
        return hashlib.sha256(b"sr-net-salt|" + bytes(self.acct.key)
                              + SR.canonical([hd["campaign"], hd["r"], seat, self.me])).hexdigest()

    def _out_path(self, r):
        return self._p("seat_r%04d.npz" % r)

    def _start_path(self, r):
        return self._p("start_r%04d.bin" % r)

    def _job(self, hd, role, seat, holder):
        ctx = self.ctx
        if ctx["start_sha"] == hd["init_state_sha"]:
            start = SR.fresh_state(self.spec)
        else:
            with open(self._start_path(hd["r"]), "rb") as f:
                start, _why = SR.parse_state_blob(f.read(), self.spec)
        rows = SR.seat_rows(hd["epoch_beacon"], self.c.m["n_rows"], hd, seat)
        return SA.SeatJob(r=hd["r"], miner=self.me, role=role, seat=seat, device=self.device, holder_device=holder,
                          theta=self.theta, start_state=start, start_state_sha=ctx["start_sha"], rows=rows,
                          h_steps=hd["h_steps"], rows_per_step=hd["rows_per_step"])

    def _job_id(self, hd, job):
        return SR._sha(SR.canonical(["sr-net-job/1", hd["r"], job.role, job.seat, self.me, hd["theta_root"],
                                     job.start_state_sha, SR.header_sha(hd)]))

    # ------------------------------------------------------------------------------------------- the loop body
    def step(self):
        """One pass (blocking only inside the trainer). Returns a short status word."""
        if self.sync():
            return "adopted"
        tip = self.tip
        r = tip["r"] + 1
        _anc, hd, roles = self.c.round(tip)
        if hd is None:
            return "noround"
        if self.header_open(hd) is None:
            return "wait-header"
        role, seat = roles.get(self.me, (None, 0))
        if role not in TRAIN_ROLES:
            return "idle"
        holder = {s: m for m, (ro, s) in roles.items() if ro == "contributor"}.get(seat, self.me)
        recompute = role in RECOMPUTE
        if self.ctx is None:
            self.ctx = {"r": r, "stage": "start", "role": role, "seat": seat}
            self.save_ctx()
            self.log("r%d ROLE %s seat %d (%s)" % (r, role, seat, "recomputes for %s" % holder[:10] if recompute
                                                   else "holder"))
        ctx = self.ctx
        init = hd["init_state_sha"]

        if ctx["stage"] == "start":
            if not recompute:
                sha, t = SR.bound_state(hd, tip, self.me)
                blob, parts = None, []
                if sha != init:
                    blob = self._kept(sha)
                    if blob is None:
                        self.log("r%d kept state %s is not on this box: rejoining from the fresh init" % (r, sha[:12]))
                        sha = init
                if blob is not None:
                    _s, parts = self.store.put_blob(blob)
                ctx["start_doc"] = {"state_sha": sha, "parts": parts}
                self.store.put_doc("start", r, ctx["start_doc"])
            else:
                d = self.store.get_doc(holder, "start", r)
                if not isinstance(d, dict):
                    return "wait-start"
                sha, blob = d.get("state_sha"), None
                bsha, t = SR.bound_state(hd, tip, holder)
                if sha not in (init, bsha):
                    return "wait-start"
                if sha != init:
                    blob = self.store.get_blob(sha, d.get("parts"))
                    if blob is None or not SR.check_state_blob(blob, self.spec, t)[0]:
                        return "wait-start"
            if blob is not None:
                with open(self._start_path(r), "wb") as f:
                    f.write(blob)
            ctx["start_sha"], ctx["stage"] = sha, "train"
            self.save_ctx()

        if ctx.get("start_doc"):                                # every pass: a document the relay lost is rewritten
            self.store.put_doc("start", r, ctx["start_doc"])
        if ctx["stage"] == "done":
            self.store.put_doc("commit", r, {"commit": ctx["commit"]})
            self.store.put_doc("reveal", r, ctx["reveal_doc"])
        if ctx["stage"] in ("failed", "refused", "done"):
            return ctx["stage"]
        job = self._job(hd, role, seat, holder)
        jid = self._job_id(hd, job)
        if ctx["stage"] == "train":
            out = None
            if os.path.exists(self._out_path(r)):
                try:
                    out = SA.load_seat_output(self._out_path(r))
                except (OSError, ValueError, KeyError):
                    out = None
                if out is not None and out.meta.get("sr_net_job") != jid:
                    out = None
            if out is None:
                self.log("r%d TRAIN %s seat %d t=%d rows %d" % (r, role, seat, int(job.start_state["t"]),
                                                               len(job.rows)))
                try:
                    out = self.trainer(job)
                except Exception as e:                          # noqa: BLE001  (a failed seat must not kill the node)
                    ctx["fails"] = ctx.get("fails", 0) + 1
                    if ctx["fails"] >= self.max_train_tries:
                        ctx["stage"], ctx["why"] = "failed", repr(e)[:300]
                    self.save_ctx()
                    self.log("r%d TRAIN FAILED (%d of %d): %r" % (r, ctx["fails"], self.max_train_tries, e))
                    return "train-failed"
                out.meta = dict(out.meta or {}, sr_net_job=jid)
                SA.save_seat_output(self._out_path(r), out)
            if out.fingerprint is not None:
                ok, why = SA.check_environment(hd, self.me, out.fingerprint)
                if not ok:
                    ctx["stage"], ctx["why"] = "refused", why
                    self.save_ctx()
                    self.log("r%d REFUSED: this box is not in its registered determinism class (%s)" % (r, why))
                    return "refused"
            ctx["stage"] = "commit"
            self.save_ctx()
            if self.sync():                     # the round may have been finalized while this box trained
                return "adopted"

        if ctx["stage"] == "commit":
            out = SA.load_seat_output(self._out_path(r))
            if self.tamper is not None:
                out = SA.SeatOutput(leaf=self.tamper(out.leaf), state_after=out.state_after, n_rows=out.n_rows,
                                    fingerprint=out.fingerprint, meta=dict(out.meta, tampered=True))
            c, rv, _leaf, _blobs = SA.seat_objects(self.acct, hd, job, out, self._salt(hd, seat),
                                                   holder if recompute else "")
            ctx["commit"], ctx["reveal"], ctx["stage"] = c, rv, "reveal"
            self.save_ctx()
            self.store.put_doc("commit", r, {"commit": c})
            self.log("r%d COMMIT %s leaf %s" % (r, SR.obj_id(c)[:12], rv["body"]["leaf_sha"][:12]))

        if ctx["stage"] == "reveal":
            self.store.put_doc("commit", r, {"commit": ctx["commit"]})        # idempotent (restart safety)
            n = 0
            for v in self.c.validators:
                d = self.store.get_doc(v, "receipts", r)
                notes = d.get("notes") if isinstance(d, dict) else None
                if isinstance(notes, list) and any(self.c.note_phase(x, hd, v) in ("reveal", "close")
                                                   for x in notes[:16]):
                    n += 1
            if n < hd["receipt_min"]:
                return "wait-reveal-phase"
            out = SA.load_seat_output(self._out_path(r))
            leaf = self.tamper(out.leaf) if self.tamper is not None else out.leaf
            lsha, lparts = self.store.put_blob(SR.leaf_bytes(leaf))
            if lsha != ctx["reveal"]["body"]["leaf_sha"]:
                raise RuntimeError("local seat output no longer matches the committed leaf")
            _a, aparts = self.store.put_blob(SR.state_blob(out.state_after))
            ctx["reveal_doc"] = {"reveal": ctx["reveal"], "leaf_parts": lparts, "after_parts": aparts}
            self.store.put_doc("reveal", r, ctx["reveal_doc"])
            ctx["stage"] = "done"
            self.save_ctx()
            self.log("r%d REVEAL published" % r)
        return ctx["stage"]

    def on_adopt(self, rec, body, prev):
        """Keep this round's after-state iff the FINAL ledger took it; release consumed round documents."""
        r = rec["r"]
        led, old = rec["states"].get(self.me), prev["states"].get(self.me)
        if led and led != old and os.path.exists(self._out_path(r)):
            try:
                out = SA.load_seat_output(self._out_path(r))
                blob = SR.state_blob(out.state_after)
                if SR.state_sha(blob) == led[0]:
                    self._keep(blob, led[1])
            except (OSError, ValueError, KeyError):
                pass
        for p in (self._out_path(r - 1), self._start_path(r - 1)):
            try:
                os.remove(p)
            except OSError:
                pass
        self.store.release_below(r)
