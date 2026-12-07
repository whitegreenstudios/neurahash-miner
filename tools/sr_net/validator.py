"""ValidatorNode: one validator's independent loop (no central driver).

Per round r = tip + 1 it derives the anchor, header and roles itself, then:
  open     the CLOSER OF RECORD (drawn by the beacon) signs the header and publishes it; every other validator starts
           its own round clock when it first sees that signed header (t = whole seconds since then, plus jumps)
  commit   receipts every trainer's commit and every non-init start-state blob it could fetch and hash
  reveal   after its clock passes D1 -- or EARLY, as soon as it holds every expected commit and start blob (the clock
           then jumps to D1 + 1) -- it signs a phase note "reveal" and receipts reveals, leaf bytes, after-states
  close    after D3 + grace -- or early, once every committed trainer's reveal, leaf and after-state is receipted --
           it signs a phase note "close" and stops receipting. The closer of record waits until every validator
           has noted "close" (or close_wait_s), freezes the union of receipts and publishes SR.close_round's body.
  vote     EVERY validator re-derives the published close from the objects IT fetched (V.rederive); on success it
           computes SR.next_record and signs a finality vote. The record is final by Campaign.is_final.
The early jumps are a clock POLICY of the validator; receipt windows and every close rule are SR's, unchanged.
A validator never votes for a close it cannot re-derive; it never publishes two different closes (the body is
persisted before it is published).
"""
from __future__ import annotations

import numpy as np

from neura_l1 import shared_round as SR
from neura_l1 import shared_round_verify as V

from . import revote as RV
from . import tau as TAU
from .core import ABSENT_DOMAIN, NodeBase, body_signer, closer_ranks, jdump, jload, pack_tensors, sign_body, \
    unpack_tensors
from .relay import DOC_KINDS

TRAIN_ROLES = ("contributor", "replica", "auditor", "spare")
MAX_RECEIPTS_PER_DOC = 100_000


class ValidatorNode(NodeBase):
    role_name = "validator"

    def __init__(self, campaign, acct, relay, workdir, **kw):
        super().__init__(campaign, acct, relay, workdir, **kw)
        if self.me not in campaign.validators:
            raise ValueError("this key is not in the manifest's validator set")
        self._reset_cache()

    def _reset_cache(self):
        self.commits, self.reveals, self.leaves = {}, {}, {}
        self._dirty = True
        self._last_try = None

    # ------------------------------------------------------------------------------------------- clock
    def now_t(self):
        """The round clock. It NEVER goes backwards: a wall-clock correction (or a restart) cannot make this validator
        stamp `t <= D1` again after it noted the reveal phase (t_max is persisted with every note)."""
        t = max(int(self.clock() - self.ctx["t0"]) + self.ctx["jump"], int(self.ctx.get("t_max", 0)))
        self.ctx["t_max"] = t
        return t

    def _receipt(self, hd, kind, obj):
        key = "%s|%s" % (kind, obj)
        if key in self.ctx["receipts"]:
            return
        t = self.now_t()
        if t > hd["d_close"] + hd["receipt_grace"]:
            return
        self.ctx["receipts"][key] = SR.make_receipt(self.acct, hd, kind, obj, t)
        self._dirty = True

    def _note(self, hd, phase):
        self.ctx["notes"].append(self.c.note(self.acct, hd, phase))
        self._dirty = True

    def _publish(self, r):
        if self._dirty:
            self.save_ctx()
            self.store.put_doc("receipts", r, {"receipts": list(self.ctx["receipts"].values()),
                                               "notes": self.ctx["notes"]})
            self._dirty = False

    # ------------------------------------------------------------------------------------------- scanning
    def _trainers(self, roles):
        return sorted((m, ro, s) for m, (ro, s) in roles.items() if ro in TRAIN_ROLES)

    def _scan_commits(self, hd, roles):
        hsha, init = SR.header_sha(hd), hd["init_state_sha"]
        holder = {s: m for m, (ro, s) in roles.items() if ro == "contributor"}
        done = True
        for m, role, seat in self._trainers(roles):
            d = self.store.get_doc(m, "commit", hd["r"])
            c = d.get("commit") if isinstance(d, dict) else None
            if SR.object_problem(c, "commit") is not None or c["body"]["signer"] != m \
                    or c["body"]["header_sha"] != hsha:
                done = False
                continue
            cid = SR.obj_id(c)
            self.commits[cid] = c
            self._receipt(hd, "commit", cid)
            ssha = c["body"]["start_state_sha"]
            if ssha == init:
                continue
            if ssha not in self.blobs:
                for a in dict.fromkeys((holder.get(seat, m), m)):
                    sd = self.store.get_doc(a, "start", hd["r"])
                    if isinstance(sd, dict) and sd.get("state_sha") == ssha:
                        b = self.store.get_blob(ssha, sd.get("parts"))
                        if b is not None:
                            self.blobs[ssha] = b
                            break
            if ssha in self.blobs:
                self._receipt(hd, "blob", ssha)
            else:
                done = False
        return done

    def _scan_reveals(self, hd, roles):
        hsha, init = SR.header_sha(hd), hd["init_state_sha"]
        revealed = set()
        for m, _role, _seat in self._trainers(roles):
            d = self.store.get_doc(m, "reveal", hd["r"])
            rv = d.get("reveal") if isinstance(d, dict) else None
            if SR.object_problem(rv, "reveal") is not None or rv["body"]["signer"] != m \
                    or rv["body"]["header_sha"] != hsha:
                continue
            rid = SR.obj_id(rv)
            self.reveals[rid] = rv
            self._receipt(hd, "reveal", rid)
            lsha = rv["body"]["leaf_sha"]
            if lsha not in self.leaves:
                b = self.store.get_blob(lsha, d.get("leaf_parts"))
                lf = unpack_tensors(b, self.spec, np.uint16) if b is not None else None
                if lf is not None and SR.leaf_sha(lf) == lsha:
                    self.leaves[lsha] = lf
                    self.blobs[lsha] = b
            c = self.commits.get(rv["body"]["commit_id"])
            asha = c["body"]["state_after_sha"] if c else None
            if asha and asha != init and asha not in self.blobs:
                b = self.store.get_blob(asha, d.get("after_parts"))
                if b is not None:
                    self.blobs[asha] = b
            if lsha in self.leaves:
                self._receipt(hd, "leaf", lsha)
            if asha and asha in self.blobs:
                self._receipt(hd, "blob", asha)
            if c and lsha in self.leaves and asha in self.blobs:
                revealed.add(rv["body"]["commit_id"])
        return all(cid in revealed for cid in self.commits)

    def _all_receipts(self, hd):
        out = list(self.ctx["receipts"].values())
        for v in self.c.validators:
            if v == self.me:
                continue
            d = self.store.get_doc(v, "receipts", hd["r"])
            rs = d.get("receipts") if isinstance(d, dict) else None
            if isinstance(rs, list) and len(rs) <= MAX_RECEIPTS_PER_DOC:
                out.extend(x for x in rs if isinstance(x, dict))
        return out

    def _others_closed(self, hd):
        for v in self.c.validators:
            if v == self.me:
                continue
            d = self.store.get_doc(v, "receipts", hd["r"])
            notes = d.get("notes") if isinstance(d, dict) else None
            if not isinstance(notes, list) or not any(self.c.note_phase(n, hd, v) == "close" for n in notes[:16]):
                return False
        return True

    # ------------------------------------------------------------------------------------------- the loop body
    def _open(self, r, hd, sig):
        """A fresh round context. If this validator already PUBLISHED receipts, notes, a close or a vote for the round
        (it lost round.json), they are taken back from its own documents: the clock is never restarted behind a phase
        it announced, the closer never builds a second close, nobody votes twice."""
        d1, d3, grace = hd["d_commit"], hd["d_close"], hd["receipt_grace"]
        ctx = {"r": r, "stage": "commit", "t0": self.clock(), "jump": 0, "t_max": 0, "hsig": sig, "receipts": {},
               "notes": [], "t_close": None, "body": None, "voted": None, "final": None, "disagree": None}
        d = self.store.get_doc(self.me, "receipts", r)
        if isinstance(d, dict):
            for rc in (d.get("receipts") or [])[:MAX_RECEIPTS_PER_DOC]:
                if SR.receipt_problem(hd, rc) is None and rc["body"]["validator"] == self.me:
                    ctx["receipts"]["%s|%s" % (rc["body"]["kind"], rc["body"]["obj"])] = rc
                    ctx["t_max"] = max(ctx["t_max"], rc["body"]["t"])
            phases = set()
            for n in (d.get("notes") or [])[:16]:
                ph = self.c.note_phase(n, hd, self.me)
                if ph:
                    ctx["notes"].append(n)
                    phases.add(ph)
            if "close" in phases:
                ctx["stage"], ctx["t_close"], ctx["t_max"] = "close", self.clock(), max(ctx["t_max"], d3 + grace + 1)
            elif "reveal" in phases:
                ctx["stage"], ctx["t_max"] = "reveal", max(ctx["t_max"], d1 + 1)
        if hd["closer"] == self.me or self.c.handover:         # hand-over ON: any validator may have closed
            d = self.store.get_doc(self.me, "close", r)
            b = d.get("body") if isinstance(d, dict) else None
            if isinstance(b, dict) and b.get("header_sha") == SR.header_sha(hd):
                ctx["body"] = b
        d = self.store.get_doc(self.me, "final", r) if self.c.revote is None else None
        if isinstance(d, dict) and isinstance(d.get("record"), dict):
            ctx["final"], ctx["voted"], ctx["stage"] = d, SR.record_sha(d["record"]), "voted"
        return ctx

    def step(self):
        """One non-blocking pass. Returns a short status word (tests and logs). With the re-vote rule ON the round's
        re-vote state machine runs after the ordinary pass (sr_net/revote.py); flag off: the old pass verbatim."""
        st = self._step_pass()
        if self.c.revote is None or st == "adopted":
            return st
        r = self.tip["r"] + 1
        ctx = self.ctx
        started = bool(ctx) and ctx.get("r") == r and ctx.get("stage") in ("close", "voted")
        st2 = self._rv_tick(r, start=started)
        return "adopted" if st2 == "adopted" else st

    def _step_pass(self):
        if self.sync():
            self._reset_cache()
            return "adopted"
        tip = self.tip
        r = tip["r"] + 1
        anc, hd, roles = self.c.round(tip)
        if hd is None:
            return self._vote_record(r, SR.noround_record(tip, self.c.params, anc), "noround", self.mems[-1])
        if self.c.handover and self.ctx is not None and self.ctx.get("absent"):
            self.store.put_doc("final", r, self.ctx["final"])  # voted closer-absent: nothing else to do this round
            return "voted"
        if r == 1 and hd["closer"] == self.me and not getattr(self, "_theta0_done", False):
            self._theta0_done = True                           # theta_0 for miners that have no local copy
            try:
                sha, parts = self.store.put_blob(pack_tensors(self.theta, np.float32))
                self.store.put_doc("theta", 0, {"theta_root": sha, "parts": parts})
            except Exception as e:                             # noqa: BLE001  (best effort)
                self._theta0_done = False
                self.log("theta_0 checkpoint not published yet: %r" % (e,))
        if hd["closer"] == self.me:                            # every pass: a header the relay lost is written again
            sig = (self.ctx or {}).get("hsig") or SR.sign_header(self.acct, hd)["sig"]
            self.store.put_doc("header", r, {"header": hd, "sig": sig})
        elif self.ctx is None:
            sig = self.header_open(hd)
            if sig is None:
                return self._absent(r, tip, hd, anc) if self.c.handover else "wait-header"
        if self.ctx is None:
            self.ctx = self._open(r, hd, sig)
            self._reset_cache()
            self.save_ctx()
            self.log("r%d OPEN closer %s%s stage %s" % (r, hd["closer"][:10], " (me)" if hd["closer"] == self.me
                                                       else "", self.ctx["stage"]))
        ctx = self.ctx
        d1, d3, grace = hd["d_commit"], hd["d_close"], hd["receipt_grace"]
        commits_done = self._scan_commits(hd, roles)
        if ctx["stage"] == "commit" and (commits_done or self.now_t() > d1):
            early = self.now_t() <= d1
            ctx["jump"] += max(0, d1 + 1 - self.now_t())
            ctx["stage"] = "reveal"
            self.now_t()
            self._note(hd, "reveal")
            self.log("r%d REVEAL phase (%s; %d commit(s) held)" % (r, "all commits in" if early else "D1 passed",
                                                                  len(self.commits)))
        if ctx["stage"] in ("reveal", "close", "voted"):
            reveals_done = self._scan_reveals(hd, roles)
            if ctx["stage"] == "reveal" and (reveals_done or self.now_t() > d3 + grace):
                early = self.now_t() <= d3 + grace
                self._publish(r)                               # receipts first: nothing is stamped after the note
                ctx["jump"] += max(0, d3 + grace + 1 - self.now_t())
                ctx["stage"], ctx["t_close"] = "close", self.clock()
                self.now_t()
                self._note(hd, "close")
                self.log("r%d CLOSE phase (%s)" % (r, "all reveals in" if early else "D3 passed"))
        self._publish(r)
        if ctx["stage"] in ("close", "voted") and (hd["closer"] == self.me or self.c.handover) \
                and ctx["body"] is not None:                   # (ctx body is only ever a close THIS node built)
            self.store.put_doc("close", r, {"body": ctx["body"]})          # every pass (identical rewrites are free)
        if ctx["stage"] == "voted":
            self.store.put_doc("final", r, ctx["final"])
            return "voted"
        if ctx["stage"] == "close":
            if ctx["body"] is None and self._my_turn_to_close(hd):
                st = self._close(hd, anc)
                if st:
                    return st
            return self._vote_close(hd, anc)
        return ctx["stage"]

    def _close(self, hd, anc):
        ctx, r = self.ctx, hd["r"]
        if not self._others_closed(hd) and self.clock() - ctx["t_close"] < self.c.m["close_wait_s"]:
            return "close-wait-validators"
        try:
            status, body = SR.close_round(hd, self.tip, list(self.commits.values()), list(self.reveals.values()),
                                          self._all_receipts(hd), self.leaves, self.blobs,
                                          hd["d_close"] + hd["receipt_grace"], self.theta, header_sig=ctx["hsig"],
                                          anchor=anc)
        except SR.MissingObject as e:
            self.log("r%d close waits for bytes: %s" % (r, e))
            return "close-wait-bytes"
        body = TAU.apply_rule(hd, body, self.leaves, self.theta, self.c.tau_hist, self.mems[-1])
        ctx["body"] = body
        self.save_ctx()                                        # persisted BEFORE publication: never two closes
        self.log("r%d CLOSE built: %s%s" % (r, status, (" (%s)" % body.get("reason")) if status == "void" else ""))
        self.store.put_doc("close", r, {"body": body})         # a failure here is retried on every later pass
        return None

    def _vote_close(self, hd, anc):
        ctx, r = self.ctx, hd["r"]
        if self.c.handover:
            return self._vote_close_handover(hd, anc)
        body = ctx["body"]
        if body is None:
            d = self.store.get_doc(hd["closer"], "close", r)
            body = d.get("body") if isinstance(d, dict) else None
            if not isinstance(body, dict):
                return "wait-close"
        rcpts = self._all_receipts(hd)
        sig = (SR._sha(SR.canonical(body)),
               SR._sha("".join(SR.receipt_id(x) for x in SR.receipt_set(hd, rcpts)).encode()),
               tuple(sorted(self.commits)), tuple(sorted(self.reveals)), tuple(sorted(self.leaves)),
               tuple(sorted(self.blobs)))
        if sig == self._last_try:
            return "disagree" if ctx["disagree"] else "wait-close"
        self._last_try = sig
        try:
            cand = TAU.native_of(hd, body, self.leaves, self.theta, self.c.tau_hist)
        except (KeyError, ValueError, TypeError) as e:
            ok, res = False, {"field": "tau_rule_inputs", "why": repr(e)[:120]}
        else:
            ok, res = V.rederive(cand, hd, header_sig=ctx["hsig"], prev_record=self.tip, anchor=anc,
                                 validators=self.c.validators, commits=list(self.commits.values()),
                                 reveals=list(self.reveals.values()), receipts=rcpts, leaves=self.leaves,
                                 blobs=self.blobs, theta=self.theta)
            if ok and self.c.tau_hist is not None:
                if TAU.apply_rule(hd, res.body, self.leaves, self.theta, self.c.tau_hist, self.mems[-1]) != body:
                    ok, res = False, {"field": "tau_rule", "got": body.get("tau")}
                else:
                    res = SR._seal(body)            # the re-derived close UNDER THE RULE (see sr_net/tau.py)
        if not ok:
            if ctx["disagree"] != res:
                ctx["disagree"] = res
                self.save_ctx()
                self.log("r%d DISAGREE with the published close (no vote): %s" % (r, str(res)[:300]))
            return "disagree"
        ctx["disagree"] = None
        mem = TAU.mem_next(self.mems[-1], body) if self.c.tau_hist is not None else ""
        self._report(hd, body)
        return self._vote_record(r, SR.next_record(self.tip, hd, res, anc), body["status"], mem)

    def _report(self, hd, body):
        """Append this validator's own reading of the round to rounds.jsonl: status, included / dropped seats, the
        screen metrics (cosine, rel L2) of every contributor-vs-checker pair it holds both leaves of, and tau."""
        import json
        _anc, _hd, roles = self.c.round(self.tip)
        by = {}
        for rv in self.reveals.values():
            by[rv["body"]["signer"]] = rv["body"]["leaf_sha"]
        pairs = []
        for seat, ch in sorted(SR.seat_checkers(hd, roles).items()):
            a = self.leaves.get(by.get(ch["contributor"]))
            for kind in ("replica", "screen"):
                b = self.leaves.get(by.get(ch[kind])) if ch[kind] else None
                if a is None or b is None:
                    continue
                ok, st = V.band_check(a, b, scale_exp=hd["scale_exp"], elem_clip_exp=hd["elem_clip_exp"],
                                      param_spec=hd["param_spec"], **hd["band"])
                pairs.append({"seat": seat, "kind": kind, "pass": bool(ok), "cosine": st.get("cosine"),
                              "rel_l2": st.get("rel_l2"), "bit_identical": by[ch["contributor"]] == by[ch[kind]]})
        row = {"r": hd["r"], "status": body["status"], "reason": body.get("reason", ""),
               "included": [[e["seat"], e["leaf_signer"], e["tier"]] for e in body.get("included", [])],
               "dropped": body.get("dropped", []), "faults": [f.get("kind") for f in body.get("faults", [])],
               "pairs": pairs, "t_close": self.now_t()}
        if body["status"] == "commit":
            lo, hi = TAU.window(hd, body, self.leaves)
            row.update({"tau": body["tau"], "tau_lo": str(lo), "tau_hi": str(hi), "tau_prev": self.mems[-1],
                        "tau_rule": "hist %s" % self.c.tau_hist if self.c.tau_hist else "today",
                        "clipped": body["clipped"]})
        with open(self._p("rounds.jsonl"), "a", encoding="ascii") as f:
            f.write(json.dumps(row, sort_keys=True) + "\n")
        self.log("r%d READING %s tau %s pairs %s" % (hd["r"], body["status"], row.get("tau", "-"), [
            (x["seat"], x["kind"], x["pass"], round(x["cosine"], 4) if x["cosine"] is not None else None,
             round(x["rel_l2"], 4) if x["rel_l2"] is not None else None) for x in pairs]))

    def _vote_record(self, r, rec, what, mem=""):
        """Sign ONE finality vote per round, saved before it is published; never a second, different one. Re-vote
        ON: the record becomes this validator's VIEW-0 PREVOTE instead (sr_net/revote.py)."""
        if (self.c.bindings or self.c.revote is not None) and self.me in self.c.excluded(self.tip):
            if getattr(self, "_abstain_logged", None) != r:     # SELF-VOTE EXCLUSION (node_bindings ON only)
                self._abstain_logged = r
                self.log("r%d ABSTAIN: %s" % (r, "my own miner holds a contributor seat of this round"
                                              if self.me in self.c.excluded_seats(self.tip) else
                                              "padded out of this round (P1 constant eligible count)"))
            if self.sync():
                self._reset_cache()
                return "adopted"
            return "abstain-self"
        if self.c.revote is not None:
            if getattr(self, "_rv_v0_logged", None) != r:
                self._rv_v0_logged = r
                self.log("r%d VIEW-0 PREVOTE %s record %s" % (r, what, SR.record_sha(rec)[:16]))
            return self._rv_tick(r, start=True, v0=(rec, mem))
        if self.ctx is None:
            self.ctx = {"r": r, "stage": "voted", "voted": None, "final": None}
            d = self.store.get_doc(self.me, "final", r)
            if isinstance(d, dict) and isinstance(d.get("record"), dict):
                self.ctx["final"], self.ctx["voted"] = d, SR.record_sha(d["record"])
        sha = SR.record_sha(rec)
        if self.ctx.get("voted") is None:
            doc = {"record": rec, "vote": self.c.vote(self.acct, rec, mem)}
            if self.c.tau_hist is not None:
                doc["tau_mem"] = mem
            self.ctx["final"], self.ctx["voted"], self.ctx["stage"] = doc, sha, "voted"
            self.save_ctx()
            self.log("r%d VOTE %s record %s%s" % (r, what, sha[:16], (" tau_mem %s" % (mem or "-"))
                                                  if self.c.tau_hist is not None else ""))
        elif self.ctx["voted"] != sha:
            self.log("r%d this validator already voted for %s; it does NOT vote for %s" % (r, self.ctx["voted"][:16],
                                                                                          sha[:16]))
            return "voted-other"
        self.store.put_doc("final", r, self.ctx["final"])
        if self.sync():
            self._reset_cache()
            return "adopted"
        return "voted"

    def on_adopt(self, rec, body, prev):
        """Best effort, after the adoption is saved: the closer of record of a committed round publishes the new model
        (a self-authenticating checkpoint for late joiners); every validator releases its old round documents."""
        if rec["status"] == "commit":
            _anc, hd, _roles = self.c.round(prev)
            if hd is not None and (hd["closer"] == self.me or (self.c.handover and self._i_closed(rec))):
                blob = pack_tensors(self.theta, np.float32)
                sha, parts = self.store.put_blob(blob)
                if sha == rec["theta_next_root"]:
                    self.store.put_doc("theta", rec["r"], {"theta_root": sha, "parts": parts})
        if self.c.handover or self.c.revote is not None:
            self.store.release_below(rec["r"], kinds=DOC_KINDS + ("absent", "revote"))
        else:
            self.store.release_below(rec["r"])

    # ------------------------------------------------------------------------------------------- closer hand-over
    # All of this runs only with the manifest key closer_handover (the all-in-one node). Flag off: never called.
    def _rank(self, hd):
        return closer_ranks(hd).index(self.me)

    def _i_closed(self, rec):
        d = self.store.get_doc(self.me, "close", rec["r"])
        b = d.get("body") if isinstance(d, dict) else None
        return isinstance(b, dict) and SR._sha(SR.canonical(b)) == rec["close_sha"]

    def _candidates(self, hd):
        """[(validator, body)] of every close published for this header, in hand-over rank order (own body from ctx)."""
        out = []
        for who in closer_ranks(hd):
            if who == self.me and self.ctx.get("body") is not None:
                b = self.ctx["body"]
            else:
                d = self.store.get_doc(who, "close", hd["r"])
                b = d.get("body") if isinstance(d, dict) else None
            if isinstance(b, dict) and b.get("header_sha") == SR.header_sha(hd):
                out.append((who, b))
        return out

    def _rederive_body(self, hd, anc, body, rcpts):
        try:
            cand = TAU.native_of(hd, body, self.leaves, self.theta, self.c.tau_hist)
        except (KeyError, ValueError, TypeError) as e:
            return False, {"field": "tau_rule_inputs", "why": repr(e)[:120]}
        ok, res = V.rederive(cand, hd, header_sig=self.ctx["hsig"], prev_record=self.tip, anchor=anc,
                             validators=self.c.validators, commits=list(self.commits.values()),
                             reveals=list(self.reveals.values()), receipts=rcpts, leaves=self.leaves, blobs=self.blobs,
                             theta=self.theta)
        if ok and self.c.tau_hist is not None:
            if TAU.apply_rule(hd, res.body, self.leaves, self.theta, self.c.tau_hist, self.mems[-1]) != body:
                return False, {"field": "tau_rule", "got": body.get("tau")}
            res = SR._seal(body)
        return ok, res

    def _vote_close_handover(self, hd, anc):
        """Hand-over ON: try every published close in rank order and vote the FIRST one this validator can
        re-derive (one vote per round, as always). A close it cannot re-derive is remembered as bad, so a later rank
        may close in its place (_my_turn_to_close)."""
        ctx, r = self.ctx, hd["r"]
        cands = self._candidates(hd)
        if not cands:
            return "wait-close"
        rcpts = self._all_receipts(hd)
        key = (tuple(SR._sha(SR.canonical(b)) for _w, b in cands),
               SR._sha("".join(SR.receipt_id(x) for x in SR.receipt_set(hd, rcpts)).encode()),
               tuple(sorted(self.commits)), tuple(sorted(self.reveals)), tuple(sorted(self.leaves)),
               tuple(sorted(self.blobs)))
        if key == self._last_try:
            return "disagree" if ctx["disagree"] else "wait-close"
        self._last_try = key
        bad = self.__dict__.setdefault("_bad_close", {})
        last = None
        for who, body in cands:
            ok, res = self._rederive_body(hd, anc, body, rcpts)
            if ok:
                ctx["disagree"] = None
                mem = TAU.mem_next(self.mems[-1], body) if self.c.tau_hist is not None else ""
                self._report(hd, body)
                return self._vote_record(r, SR.next_record(self.tip, hd, res, anc), body["status"], mem)
            bad[(r, who, SR._sha(SR.canonical(body)))] = res
            last = (who, res)
        if ctx["disagree"] != last[1]:
            ctx["disagree"] = last[1]
            self.save_ctx()
            self.log("r%d DISAGREE with every published close (%d; no vote): %s" % (r, len(cands), str(last)[:300]))
        return "disagree"

    def _my_turn_to_close(self, hd):
        """Flag off: only the closer of record. ON: a validator builds a close only while every close OTHER ranks
        published is one it could not re-derive (or none exists): rank 0 at once, rank k >= 1 only after
        close_wait_s + k * handover_s of its own close phase. So the closer of record never competes with a good
        hand-over close, and a bad / censoring close of a lower rank does not block the hand-over."""
        if not self.c.handover:
            return hd["closer"] == self.me
        k = closer_ranks(hd).index(self.me)
        if k > 0 and self.clock() - self.ctx["t_close"] < self.c.m["close_wait_s"] + k * self.c.handover["handover_s"]:
            return False
        bad = getattr(self, "_bad_close", {})
        for who, b in self._candidates(hd):
            if who != self.me and (hd["r"], who, SR._sha(SR.canonical(b))) not in bad:
                return False                                   # a close I have not refuted exists: vote it instead
        if k > 0 and getattr(self, "_handover_logged", None) != hd["r"]:
            self._handover_logged = hd["r"]
            self.log("r%d HAND-OVER: no re-derivable close from a lower rank; rank %d (me) closes" % (hd["r"], k))
        return True

    def _absent_ok(self, claim, hd, who):
        return isinstance(claim, dict) and isinstance(claim.get("body"), dict) \
            and claim["body"] == self.c.absent_body(hd) and body_signer(claim, ABSENT_DOMAIN) == who

    def _absent(self, r, tip, hd, anc):
        """The closer of record never signed round r's header. After open_timeout_s on THIS validator's clock, the
        rank-1 validator (rank k after a further (k-1) * handover_s) publishes a signed ABSENT claim; a validator votes
        the deterministic closer-absent VOID record only when (a) its own wait passed open_timeout_s, (b) a valid claim
        from a rank >= 1 exists and (c) it still sees no signed header. A validator that opened the round never takes
        this path (its context exists), so it never votes absent after it receipted anything."""
        w = jload(self._p("wait.json"))
        if not isinstance(w, dict) or w.get("r") != r or not isinstance(w.get("t0"), (int, float)):
            w = {"r": r, "t0": self.clock()}
            jdump(self._p("wait.json"), w)
        waited = self.clock() - w["t0"]
        h = self.c.handover
        if self.store.get_doc(self.me, "receipts", r) is not None:
            return "wait-header"                               # it receipted this round once: never vote absent
        if waited < h["open_timeout_s"]:
            return "wait-header"
        ranks = closer_ranks(hd)
        k = ranks.index(self.me)
        claims = {}
        for who in ranks[1:]:
            d = self.store.get_doc(who, "absent", r)
            if self._absent_ok(d, hd, who):
                claims[who] = d
        if not claims and k >= 1 and waited >= h["open_timeout_s"] + (k - 1) * h["handover_s"]:
            claim = sign_body(self.acct, self.c.absent_body(hd), ABSENT_DOMAIN)
            self.store.put_doc("absent", r, claim)
            claims[self.me] = claim
            self.log("r%d CLOSER ABSENT: %s signed no header in %ds; rank %d (me) claims the hand-over"
                     % (r, hd["closer"][:10], int(waited), k))
        if not claims:
            return "wait-header"
        if self.header_open(hd) is not None:                   # it came after all: open the round normally
            return "wait-header"
        st = self._vote_record(r, self.c.absent_record(tip, hd, anc), "closer-absent", self.mems[-1])
        if self.ctx is not None and self.ctx.get("r") == r and self.ctx.get("stage") == "voted":
            self.ctx["absent"] = True
            self.save_ctx()
        return st

    # ------------------------------------------------------------------------------------------- re-vote rule (b)
    # Runs only with the manifest key `revote` (docs/research/REVOTE_RULE_DESIGN_2026-12-04.md). Flag off: never called.
    def _rv_default(self):
        """The round's deterministic VOID value: the closer-absent VOID record (a no-round round: its no-round
        record). Every validator computes the same bytes without any object of the round."""
        anc, hd, _roles = self.c.round(self.tip)
        rec = SR.noround_record(self.tip, self.c.params, anc) if hd is None else self.c.absent_record(self.tip, hd,
                                                                                                    anc)
        return rec, self.mems[-1]

    def _rv_engine(self, r):
        eng = getattr(self, "_rv", None)
        if eng is not None and eng.R.r == r and self._rv_tip == SR.record_sha(self.tip):
            return eng
        excl = self.c.excluded(self.tip)
        if self.me in excl:
            return None
        drec, dmem = self._rv_default()
        self._rv_records = {SR.record_sha(drec): drec}
        st = jload(self._p("revote.json"))
        st = st if isinstance(st, dict) and st.get("r") == r and st.get("tip") == SR.record_sha(self.tip) else None
        eng = RV.Engine(self.c.revote_rules(self.tip, r, excl), self.me,
                        lambda b: sign_body(self.acct, b, RV.REVOTE_DOMAIN), (SR.record_sha(drec), dmem),
                        state=(st or {}).get("engine"))
        if st is None:                               # lost revote.json: take back what this key already published
            d = self.store.get_doc(self.me, "revote", r)
            mine = [e for e in (d.get("msgs") or [])[:RV.MAX_LIST] if eng.R.body_ok(e) and
                    e["body"]["validator"] == self.me] if isinstance(d, dict) else []
            if mine:
                eng.state.update(mine=mine, started=True, t_view=self.clock(),
                                 view=max(e["body"]["view"] for e in mine))
                eng.ingest(mine)
        self._rv, self._rv_tip = eng, SR.record_sha(self.tip)
        return eng

    def _rv_save(self, eng, r):
        jdump(self._p("revote.json"), {"r": r, "tip": SR.record_sha(self.tip), "engine": eng.state})

    def _rv_collect(self, eng, r):
        for v in eng.R.stakes:
            if v == self.me:
                continue
            d = self.store.get_doc(v, "revote", r)
            if not isinstance(d, dict):
                continue
            msgs, pool = d.get("msgs"), d.get("pool")
            envs = [e for e in ((msgs if isinstance(msgs, list) else []) + (pool if isinstance(pool, list) else []))
                    [:RV.MAX_LIST]]
            eng.ingest(envs)
            recs = d.get("records")
            if isinstance(recs, dict):
                for sha, rec in list(recs.items())[:64]:
                    if sha in self._rv_records or not isinstance(rec, dict):
                        continue
                    try:
                        SR.check_record(rec)
                    except (ValueError, KeyError, TypeError):
                        continue
                    if SR.record_sha(rec) == sha and rec.get("r") == r:
                        self._rv_records[sha] = rec

    def _rv_tick(self, r, start=False, v0=None):
        """One pass of the re-vote state machine for round r: read every eligible validator's revote document, start
        (vote stage reached) / set the view-0 prevote, run, persist BEFORE publishing, publish; on a finality
        certificate publish the `final` document (record + certificate) and adopt."""
        eng = self._rv_engine(r)
        if eng is None:
            return "abstain-self"
        self._rv_collect(eng, r)
        now = self.clock()
        before = (len(eng.state["mine"]), eng.state["view"], eng.state["started"], len(eng.state["evidence"]))
        if start:
            eng.start(now)
        if v0 is not None:
            rec, mem = v0
            self._rv_records[SR.record_sha(rec)] = rec
            eng.set_v0((SR.record_sha(rec), mem))
        f = eng.run(now)
        if (len(eng.state["mine"]), eng.state["view"], eng.state["started"], len(eng.state["evidence"])) != before:
            self._rv_save(eng, r)                    # persisted BEFORE publication: never two messages for one view
            if eng.state["view"] != before[1]:
                self.log("r%d RE-VOTE view %d" % (r, eng.state["view"]))
            if len(eng.state["evidence"]) != before[3]:
                self.log("r%d RE-VOTE EVIDENCE (double message, ignored): %s" % (r, eng.state["evidence"][-1]))
        if eng.state["mine"]:
            doc = eng.doc()
            vals = {e["body"]["record_sha"] for e in eng.state["mine"] if "record_sha" in e["body"]}
            doc["records"] = {s: self._rv_records[s] for s in sorted(vals) if s in self._rv_records}
            self.store.put_doc("revote", r, doc)
        if f:
            rec = self._rv_records.get(f[1][0])
            if rec is not None:
                fd = {"record": rec, "cert": eng.pool.cert(f[2])}
                if self.c.tau_hist is not None:
                    fd["tau_mem"] = f[1][1]
                self.store.put_doc("final", r, fd)
            if self.sync():
                self._reset_cache()
                return "adopted"
            return "rv-final"
        return "rv-view%d" % eng.state["view"]
