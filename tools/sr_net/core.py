"""Shared pieces of the coordinator-free shared round: the pinned campaign MANIFEST, the derivations every node
repeats by itself (anchor, header, roles), signed notes / finality votes and the FINALITY RULE, and NodeBase (a node's
local chain + model + kept states, persisted, and its sync from the relay).

Nothing here changes a round rule: headers, roles, closes and records are neura_l1.shared_round's, called through its
public functions. What this file ADDS on top (documented in the design doc, sec. 3):
  * a finality certificate: a record is FINAL when validators holding a strict majority of the validator stake, and at
    least `min_final_validators` (owner decision: 3) distinct validators, signed its hash (domain "sr-net-final");
  * signed phase notes (domain "sr-net-note"): liveness hints only, never an input of a close.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from neura_l1 import shared_round as SR

from . import tau as TAU
from .relay import Store

MANIFEST_TAG = "nrh-sr-net-manifest/1"
NOTE_TAG = "nrh-sr-net-note/1"
FINAL_TAG = "nrh-sr-net-final/1"
NOTE_DOMAIN = "sr-net-note"
FINAL_DOMAIN = "sr-net-final"
PHASES = ("commit", "reveal", "close")
MANIFEST_KEYS = ("tag", "campaign", "run_tag", "config", "genesis_ref", "anchor", "validator_stakes",
                 "min_final_validators", "n_rows", "recipe", "theta0_parts", "close_wait_s")
OPTIONAL_MANIFEST_KEYS = ("tau_hist",          # absent = the current clip rule and bytes (flag off)
                          "closer_handover",   # absent = the closer of record alone closes (no hand-over, flag off)
                          "node_bindings",     # absent = no self-vote exclusion (flag off)
                          "exclusion_scope",   # absent = "contributor" (with node_bindings); "paid" = every paid role
                          "revote")            # absent = one finality vote per round (flag off); see sr_net/revote.py
HANDOVER_KEYS = ("handover_s", "open_timeout_s")
REVOTE_KEYS = ("view_s",)
EXCLUSION_SCOPES = ("contributor", "paid")     # paid = contributor + in-class replica + screen replica + auditor
PAID_ROLES_PER_SEAT = 4
ABSENT_TAG = "nrh-sr-net-closer-absent/1"
ABSENT_DOMAIN = "sr-net-absent"
ANCHOR_KEYS = ("seed", "classes", "fingerprints", "operators", "stakes")


def require_shadow():
    if SR.mode() != "shadow":
        raise RuntimeError("sr_net is test-only: set NEURAHASH_SHARED_ROUND=shadow (the protocol refuses otherwise)")


def jdump(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="ascii") as f:
        json.dump(obj, f, sort_keys=True, separators=(",", ":"))
    os.replace(tmp, path)


def jload(path, default=None):
    try:
        with open(path, encoding="ascii") as f:
            return json.load(f)
    except (OSError, ValueError):
        return default


# ---------------------------------------------------------------------------------------------- signed bodies
def sign_body(acct, body, domain):
    from neura_l1.signing import sign_bytes
    s = str(sign_bytes(acct, SR.canonical(body), domain=domain)).lower()
    s = s[2:] if s.startswith("0x") else s
    if not SR.sig_canonical(s):
        raise ValueError("signer produced a non-canonical signature")
    return {"body": body, "sig": s}


def body_signer(env, domain):
    """The lower-case address that signed env = {"body", "sig"} in `domain`, or None."""
    from neura_l1.signing import recover_bytes
    try:
        if sorted(env) != ["body", "sig"] or not SR.sig_canonical(env["sig"]):
            return None
        return str(recover_bytes(SR.canonical(env["body"]), env["sig"], domain=domain)).lower()
    except Exception:                                           # noqa: BLE001  (any malformed input = no signer)
        return None


# ---------------------------------------------------------------------------------------------- tensor bytes
def pack_tensors(d, dtype):
    """'name:shape:' + little-endian bytes per tensor, names sorted: EXACTLY the stream SR.leaf_sha (uint16) and
    SR.theta_root (float32) hash, so sha256(pack) is the protocol address."""
    out = []
    for k in sorted(d):
        v = np.ascontiguousarray(np.asarray(d[k], dtype=dtype)).astype(np.dtype(dtype).newbyteorder("<"), copy=False)
        out.append(("%s:%s:" % (k, tuple(v.shape))).encode())
        out.append(v.tobytes())
    return b"".join(out)


def unpack_tensors(blob, spec, dtype):
    """Inverse of pack_tensors for a known param_spec; None if the bytes are not exactly that layout."""
    dt = np.dtype(dtype).newbyteorder("<")
    pos, out = 0, {}
    for name, shape in sorted((str(n), tuple(int(x) for x in s)) for n, s in spec):
        pre = ("%s:%s:" % (name, shape)).encode()
        n = int(np.prod(shape, dtype=np.int64)) * dt.itemsize
        if blob[pos:pos + len(pre)] != pre or len(blob) < pos + len(pre) + n:
            return None
        pos += len(pre)
        out[name] = np.frombuffer(blob, dtype=dt, count=n // dt.itemsize, offset=pos).reshape(shape).astype(dtype)
        pos += n
    return out if pos == len(blob) else None


# ---------------------------------------------------------------------------------------------- manifest
def make_manifest(*, campaign, run_tag, config, genesis_ref, anchor_seed, classes=None, fingerprints=None,
                  operators=None, stakes=None, validator_stakes=None, min_final_validators=3, n_rows, recipe=None,
                  theta0_parts=None, close_wait_s=120, tau_hist=None, closer_handover=None, node_bindings=None,
                  exclusion_scope=None, revote=None):
    vals = config["params"]["validators"]
    m = {"tag": MANIFEST_TAG, "campaign": str(campaign), "run_tag": str(run_tag), "config": config,
         "genesis_ref": str(genesis_ref),
         "anchor": {"seed": str(anchor_seed), "classes": dict(classes or {}), "fingerprints": dict(fingerprints or {}),
                    "operators": dict(operators or {}), "stakes": dict(stakes or {})},
         "validator_stakes": {v: int((validator_stakes or {}).get(v, 1)) for v in vals},
         "min_final_validators": int(min_final_validators), "n_rows": int(n_rows), "recipe": recipe,
         "theta0_parts": list(theta0_parts or []), "close_wait_s": int(close_wait_s)}
    if tau_hist is not None:                    # the tau-floor rule (sr_net/tau.py); the key exists only when ON
        m["tau_hist"] = [int(tau_hist[0]), int(tau_hist[1])]
    if closer_handover is not None:             # all-in-one node: rotating closer with timeout hand-over (ON only)
        m["closer_handover"] = {k: int(closer_handover[k]) for k in HANDOVER_KEYS}
    if node_bindings is not None:               # all-in-one node: validator -> its own miners (self-vote exclusion)
        m["node_bindings"] = {str(v).lower(): sorted(str(x).lower() for x in ms) for v, ms in node_bindings.items()}
    if exclusion_scope is not None:
        m["exclusion_scope"] = str(exclusion_scope)
    if revote is not None:                      # re-vote rule (b): views + locks (ON only)
        m["revote"] = {k: int(revote[k]) for k in REVOTE_KEYS}
    check_manifest(m)
    return m


def check_manifest(m):
    if not isinstance(m, dict) or sorted(set(m) - set(OPTIONAL_MANIFEST_KEYS)) != sorted(MANIFEST_KEYS) \
            or m["tag"] != MANIFEST_TAG:
        raise ValueError("not an sr_net campaign manifest")
    if "tau_hist" in m:
        if m["tau_hist"] is None or not isinstance(m["tau_hist"], list):
            raise ValueError("tau_hist, when present, must be [an, ad]")
        TAU.TH.check_tau_hist(m["tau_hist"])
    SR.check_config(m["config"])
    if m["config"]["campaign"] != m["campaign"]:
        raise ValueError("manifest campaign differs from its config")
    if sorted(m["anchor"]) != sorted(ANCHOR_KEYS):
        raise ValueError("bad manifest anchor section")
    vs = m["validator_stakes"]
    if sorted(vs) != sorted(m["config"]["params"]["validators"]) or any(
            isinstance(s, bool) or not isinstance(s, int) or s <= 0 for s in vs.values()):
        raise ValueError("validator_stakes must give a positive integer stake to exactly the validator set")
    if not 1 <= m["min_final_validators"] <= len(vs):
        raise ValueError("min_final_validators must be within 1..number of validators")
    if not all(c.isalnum() or c in "._:-" for c in m["run_tag"]) or not 1 <= len(m["run_tag"]) <= 64:
        raise ValueError("run_tag must be a short [A-Za-z0-9._:-] token (it is a relay namespace segment)")
    if "closer_handover" in m:
        h = m["closer_handover"]
        if not isinstance(h, dict) or sorted(h) != sorted(HANDOVER_KEYS) or any(
                isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in h.values()):
            raise ValueError("closer_handover must be {handover_s, open_timeout_s} positive integer seconds")
    if "exclusion_scope" in m and ("node_bindings" not in m or m["exclusion_scope"] not in EXCLUSION_SCOPES):
        raise ValueError("exclusion_scope must be one of %s and needs node_bindings" % (EXCLUSION_SCOPES,))
    if "node_bindings" in m:
        check_bindings(m)
    if "revote" in m:
        rv = m["revote"]
        if not isinstance(rv, dict) or sorted(rv) != sorted(REVOTE_KEYS) or any(
                isinstance(x, bool) or not isinstance(x, int) or x <= 0 for x in rv.values()):
            raise ValueError("revote must be {view_s} positive integer seconds")
        if "closer_handover" not in m:
            raise ValueError("revote needs closer_handover (its default value is the closer-absent VOID record and "
                             "a withheld header must still reach the vote stage)")
        need = revote_view_floor(m)
        if rv["view_s"] < need:
            raise ValueError("revote view_s %d < close_wait_s + handover_s = %d: view 0 would time out before one "
                             "silent validator's close wait and one hand-over, VOIDing rounds the old rule commits"
                             % (rv["view_s"], need))
    if "closer_handover" in m:
        check_handover_quorum(m)
        check_handover_p1(m)
    return True


def revote_view_floor(m):
    """The shortest view-0 window a re-vote campaign may use: the closer's wait for a silent validator's close note
    (close_wait_s) plus one hand-over step (handover_s). Shorter: one silent validator VOIDs every round (2026-12-04
    review finding 1)."""
    return int(m["close_wait_s"]) + int(m["closer_handover"]["handover_s"])


def min_eligible_validators(m):
    """The fewest validators that can be ELIGIBLE to vote in any round: all of them without node_bindings; with
    bindings, minus the most a round can exclude: K contributor seats (x PAID_ROLES_PER_SEAT with scope "paid"), and
    never more than the number of bound validators (only a bound validator can be excluded)."""
    if "node_bindings" not in m:
        return len(m["validator_stakes"])
    per_seat = PAID_ROLES_PER_SEAT if m.get("exclusion_scope") == "paid" else 1
    return len(m["validator_stakes"]) - min(per_seat * int(m["config"]["params"]["k"]), len(m["node_bindings"]))


def handover_quorum_need(m):
    """Eligible validators a hand-over campaign needs: 2 x min_final_validators - 1 (= 5 for the owner's 3)."""
    return 2 * int(m["min_final_validators"]) - 1


def check_handover_quorum(m):
    """Closer hand-over ON (owner fix (a), 2026-12-04): a round whose closer's header arrives late can split its
    eligible validators into closer-absent voters and header-path voters, and each votes only once. With at least
    2 x min_final_validators - 1 eligible validators in EVERY round one side of any such two-way split holds
    min_final_validators votes. That alone is NOT stall-freedom: the stake majority must fall on the same side
    (equal stakes, an odd eligible count) and every eligible validator must vote -- design doc sec. 4.4 states the
    exact conditions and the gaps left open (unequal stakes, even counts, a silent or Byzantine eligible validator).
    Fewer: refused."""
    have, need = min_eligible_validators(m), handover_quorum_need(m)
    if have < need:
        raise ValueError("closer_handover needs >= %d eligible validators in every round (2 x min_final_validators "
                         "- 1; a late closer header can otherwise split the votes and stall a round forever); this "
                         "manifest guarantees only %d" % (need, have))
    return True


def handover_excluded_count(m, scope=None):
    """P1 (owner 2026-12-04): with closer_handover ON, EXACTLY this many validators are excluded from voting in EVERY
    round: X = min(per_seat x K, number of bound validators) with node_bindings (per_seat = 4 for scope "paid", else
    1), 0 without. Rounds whose seat-holders exclude fewer (a contributor seat held by an unbound miner, a round
    with no contributor seat, a no-round round) are PADDED to X by `pad_excluded`, so the eligible count is the
    constant e = validators - X."""
    if "node_bindings" not in m:
        return 0
    scope = scope or m.get("exclusion_scope", "contributor")
    per_seat = PAID_ROLES_PER_SEAT if scope == "paid" else 1
    return min(per_seat * int(m["config"]["params"]["k"]), len(m["node_bindings"]))


def check_handover_p1(m):
    """P1 (owner "yes go ahead with both", 2026-12-04; design doc sec. 4.4): a hand-over campaign must have (i) EQUAL
    validator stakes and (ii) a CONSTANT, ODD number of eligible validators in every round. (ii) holds by rule: the
    excluded set is padded to exactly handover_excluded_count(m) validators (`pad_excluded`), so e = validators - X in
    every round; e must be odd. Together with fix (a) (e >= 2 x min_final - 1) any two-way split of a complete vote
    set leaves one side with a strict stake majority and >= min_final votes. Refused otherwise."""
    stakes = set(m["validator_stakes"].values())
    if len(stakes) != 1:
        raise ValueError("closer_handover needs EQUAL validator stakes (P1): stakes %s can split a complete vote set "
                         "with neither side holding both a stake majority and a vote majority" % sorted(stakes))
    e = len(m["validator_stakes"]) - handover_excluded_count(m)
    if e % 2 == 0:
        raise ValueError("closer_handover needs an ODD constant eligible count (P1): validators - excluded = %d - %d "
                         "= %d is even (an even count can split %d : %d with no strict majority)"
                         % (len(m["validator_stakes"]), handover_excluded_count(m), e, e // 2, e // 2))
    return True


def pad_excluded(raw, validators, x, seed):
    """`raw` (the seat-holders' validators) padded to exactly `x` validators: the extra ones are the non-excluded
    validators with the lowest sha256(seed ":" address), a pure function of the round (seed = the header's beacon, or
    the previous record's sha for a no-round round). Never more than x raw validators can exist (asserted)."""
    import hashlib
    raw = frozenset(raw)
    if len(raw) > x:
        raise AssertionError("P1: %d validators excluded, more than the manifest's bound %d" % (len(raw), x))
    rest = sorted((v for v in validators if v not in raw),
                  key=lambda v: hashlib.sha256(("%s:%s" % (seed, v)).encode()).hexdigest())
    return raw | frozenset(rest[:x - len(raw)])


def check_bindings(m):
    """node_bindings = {validator: [miner, ...]}: the miners a node runs beside its validator key. Disjoint, every
    key a manifest validator, every miner a registry miner. Each contributor seat is held by a distinct operator, so at
    most K validators sit out a round; finality must still be reachable: validators - K >= min_final_validators."""
    b = m["node_bindings"]
    vals = set(m["config"]["params"]["validators"])
    reg = set(m["config"]["registry"])
    if not isinstance(b, dict) or not b:
        raise ValueError("node_bindings must be a non-empty {validator: [miners]} map")
    seen = set()
    for v, ms in b.items():
        if v not in vals or not isinstance(ms, list) or not ms or ms != sorted(set(ms)):
            raise ValueError("node_bindings: %r is not a validator with a sorted unique miner list" % (v,))
        for x in ms:
            if x not in reg or x in seen:
                raise ValueError("node_bindings: miner %r is not in the registry or is bound twice" % (x,))
            seen.add(x)
    per_seat = PAID_ROLES_PER_SEAT if m.get("exclusion_scope") == "paid" else 1
    if len(vals) - per_seat * int(m["config"]["params"]["k"]) < m["min_final_validators"]:
        raise ValueError("node_bindings: validators - %d x K < min_final_validators: a round could never finalize"
                         % per_seat)
    return True


def closer_ranks(hd):
    """The hand-over order of round hd: rank 0 is the closer of record (SR.derive_closer over the header's validators,
    the only key that can sign the header); rank k is SR.derive_closer over the validators not yet ranked -- exactly
    the fallback the pinned close_round docstring names. Pure function of the header."""
    rest, out = list(hd["validators"]), []
    while rest:
        c = SR.derive_closer(hd["beacon"], rest)
        out.append(c)
        rest.remove(c)
    assert out[0] == hd["closer"]
    return out


def manifest_sha(m):
    check_manifest(m)
    return SR._sha(SR.canonical(m))


class Campaign:
    """Everything a node derives from the pinned manifest, with no input from any other node."""

    def __init__(self, manifest, expect_sha=None):
        require_shadow()
        check_manifest(manifest)
        self.m = manifest
        self.sha = manifest_sha(manifest)
        if expect_sha is not None and self.sha != expect_sha:
            raise ValueError("manifest sha %s is not the pinned %s" % (self.sha[:16], str(expect_sha)[:16]))
        self.config = manifest["config"]
        self.params = self.config["params"]
        self.name = manifest["campaign"]
        self.run_tag = manifest["run_tag"]
        self.validators = list(self.params["validators"])
        self.tau_hist = manifest.get("tau_hist")            # None = flag off
        self.handover = manifest.get("closer_handover")     # None = flag off (closer of record alone)
        self.bindings = manifest.get("node_bindings")       # None = flag off (no self-vote exclusion)
        self.exclusion_scope = manifest.get("exclusion_scope", "contributor")
        self.revote = manifest.get("revote")              # None = flag off (one finality vote per round)
        self.genesis = SR.genesis_record(self.config, manifest["genesis_ref"])
        self.pinned = SR.record_sha(self.genesis)
        SR.check_genesis(self.genesis, self.config, self.pinned)
        a = manifest["anchor"]
        self._stub = SR.StubAnchor(self.name, self.config["registry"], seed=a["seed"], classes=a["classes"],
                                   operators=a["operators"], stakes=a["stakes"], fingerprints=a["fingerprints"])
        self._anc = {}

    def anchor(self, r):
        """Round r's anchor. INTERNAL-TEST SOURCE: slice 1's StubAnchor seeded by the manifest (the same for every
        node, predictable, fixed registry). The real source is a finalized neura_l1 lane step (design sec. 6)."""
        if r not in self._anc:
            self._anc[r] = self._stub.anchor(r)
        return self._anc[r]

    def round(self, prev):
        """(anchor, header, roles) of round prev.r + 1; header None = the anchor's registry is too small (no-round)."""
        anc = self.anchor(prev["r"] + 1)
        try:
            hd = SR.make_header(prev, self.params, anc)
        except SR.NoRound:
            return anc, None, {}
        return anc, hd, SR.assign_roles(hd["beacon"], hd, SR.round_miners(anc, self.params["validators"]))

    # finality ---------------------------------------------------------------------------------------------
    def vote(self, acct, rec, tau_mem=""):
        """A finality vote. With the tau-floor rule ON the vote ALSO signs tau_mem (the last committed tau after this
        record), so the certificate binds it; with the rule off the body is exactly the 5-key body it always was."""
        body = {"v": FINAL_TAG, "campaign": self.name, "r": rec["r"], "record_sha": SR.record_sha(rec),
                "validator": acct.address.lower()}
        if self.tau_hist is not None:
            body["tau_mem"] = str(tau_mem)
        return sign_body(acct, body, FINAL_DOMAIN)

    def vote_ok(self, vote, rec_sha, r, tau_mem=""):
        b = vote.get("body") if isinstance(vote, dict) else None
        keys = ["campaign", "r", "record_sha", "v", "validator"] + (["tau_mem"] if self.tau_hist is not None else [])
        if not isinstance(b, dict) or sorted(b) != sorted(keys):
            return None
        if b["v"] != FINAL_TAG or b["campaign"] != self.name or b["r"] != r or b["record_sha"] != rec_sha:
            return None
        if self.tau_hist is not None and b["tau_mem"] != str(tau_mem):
            return None
        who = body_signer(vote, FINAL_DOMAIN)
        return who if who == b["validator"] and who in self.m["validator_stakes"] else None

    def is_final(self, rec_sha, r, votes, tau_mem="", excluded=frozenset()):
        """THE FINALITY RULE: distinct validators with a valid vote on (r, rec_sha[, tau_mem]) hold a STRICT majority
        of the validator stake AND number at least min_final_validators. With node_bindings (self-vote exclusion) the
        validators in `excluded` (their own miner holds a contributor seat of round r) neither count nor are counted:
        a strict majority of the ELIGIBLE stake. Flag off: excluded is empty and the rule is unchanged."""
        if getattr(self, "revote", None) is not None:      # re-vote rule (b): `votes` = finality CERTIFICATES
            return any(self._cert_ok(c, rec_sha, r, tau_mem, excluded) for c in votes if isinstance(c, dict))
        signers = {w for w in (self.vote_ok(v, rec_sha, r, tau_mem) for v in votes) if w and w not in excluded}
        st = {v: s for v, s in self.m["validator_stakes"].items() if v not in excluded}
        return 2 * sum(st[w] for w in signers) > sum(st.values()) and len(signers) >= self.m["min_final_validators"]

    def _cert_ok(self, cert, rec_sha, r, tau_mem, excluded):
        """revote.cert_final, cached by (certificate hash, value, round, eligible set): a certificate is self-contained,
        so its verdict never changes (sync re-checks every validator's final document every pass)."""
        from . import revote as RV
        try:
            key = (SR._sha(SR.canonical(cert)), rec_sha, str(tau_mem), int(r), tuple(sorted(excluded)))
        except (TypeError, ValueError):
            return False
        cache = self.__dict__.setdefault("_cert_cache", {})
        if key not in cache:
            if len(cache) > 512:
                cache.clear()
            cache[key] = RV.cert_final(self.revote_rules(None, r, excluded), cert, (rec_sha, str(tau_mem)))
        return cache[key]

    def revote_rules(self, prev, r, excluded):
        """The re-vote rule's fixed inputs of round r (sr_net/revote.py): eligible stakes (manifest stakes minus
        `excluded`), min_final_validators, the view leaders (eligible validators ordered by sha256(prev record sha :
        address); prev None = certificate checking only, which needs no leader) and the signature check."""
        from . import revote as RV
        import hashlib
        st = {v: s for v, s in self.m["validator_stakes"].items() if v not in excluded}
        leaders = []
        if prev is not None:
            ps = SR.record_sha(prev)
            leaders = sorted(st, key=lambda v: hashlib.sha256(("%s:%s" % (ps, v)).encode()).hexdigest())
        return RV.Rules(self.name, r, st, self.m["min_final_validators"], leaders,
                        (self.revote or {}).get("view_s", 60), lambda env: body_signer(env, RV.REVOTE_DOMAIN))

    def excluded_seats(self, prev):
        """Validators whose bound miner holds a CONTRIBUTOR seat of round prev.r + 1 (a leaf the record would pay; with
        scope "paid" every paid role). A pure function of the header. Flag off: empty."""
        if not self.bindings:
            return frozenset()
        _anc, hd, roles = self.round(prev)
        if hd is None:
            return frozenset()
        if self.exclusion_scope == "paid":                 # every role share_lines can pay for this round
            contrib = {x for ch in SR.seat_checkers(hd, roles).values() for x in ch.values() if x}
        else:
            contrib = {m for m, (ro, _s) in roles.items() if ro == "contributor"}
        return frozenset(v for v, ms in self.bindings.items() if contrib.intersection(ms))

    def excluded(self, prev):
        """Validators that must not vote on round prev.r + 1: excluded_seats (self-vote exclusion). With closer_handover
        ON (P1) the set is padded to EXACTLY handover_excluded_count validators in every round (`pad_excluded`, seed =
        the header beacon, or the previous record's sha for a no-round round), so the eligible count is constant and
        odd. Pure function of prev (everyone computes the same set). Flag off: unchanged."""
        raw = self.excluded_seats(prev)
        if not self.handover:
            return raw
        x = handover_excluded_count(self.m, self.exclusion_scope)
        if x == 0:
            return raw
        _anc, hd, _roles = self.round(prev)
        seed = hd["beacon"] if hd is not None else SR.record_sha(prev)
        return pad_excluded(raw, self.validators, x, seed)

    def absent_body(self, hd):
        """The canonical claim body of an ABSENT closer of record (the header of round hd.r was never signed)."""
        return {"v": ABSENT_TAG, "campaign": self.name, "r": hd["r"], "header_sha": SR.header_sha(hd),
                "closer": hd["closer"]}

    def absent_record(self, prev, hd, anc):
        """The deterministic VOID record of a round whose closer of record never signed its header (hand-over ON):
        ledger, model and states unchanged, void counter + 1, close_sha = hash of the canonical absent body. Every
        validator computes the same bytes; it is final only through the ordinary certificate."""
        return SR.make_record(self.name, hd["r"], SR.record_sha(prev), SR.round_miners(anc, hd["validators"]),
                              prev["states"], SR._sha(SR.canonical(self.absent_body(hd))),
                              params_sha=prev["params_sha"], theta_next_root=prev["theta_next_root"], status="void",
                              voids=prev["voids"] + 1, faults=(), anchor_sha=SR.anchor_sha(anc),
                              unverified=prev["unverified"])

    def closers(self, hd):
        """Who may publish round hd's close: [closer of record] (flag off) or the full hand-over order."""
        return closer_ranks(hd) if self.handover else [hd["closer"]]

    def note(self, acct, hd, phase):
        return sign_body(acct, {"v": NOTE_TAG, "campaign": self.name, "r": hd["r"],
                                "header_sha": SR.header_sha(hd), "phase": phase,
                                "validator": acct.address.lower()}, NOTE_DOMAIN)

    def note_phase(self, note, hd, validator):
        """The phase a validator's signed note states for this header, or None."""
        b = note.get("body") if isinstance(note, dict) else None
        if not isinstance(b, dict) or sorted(b) != ["campaign", "header_sha", "phase", "r", "v", "validator"]:
            return None
        if b["v"] != NOTE_TAG or b["campaign"] != self.name or b["header_sha"] != SR.header_sha(hd) \
                or b["validator"] != validator or b["phase"] not in PHASES:
            return None
        return b["phase"] if body_signer(note, NOTE_DOMAIN) == validator else None


# ---------------------------------------------------------------------------------------------- node base
class NodeBase:
    """A node's durable local view: the finalized record chain (with its certificates), theta at the tip, and a
    per-round context file. Everything is re-checked on load; a node that lost its directory re-syncs from the relay
    (records + certificates from the validators' documents, theta from the leaves or a theta checkpoint)."""

    role_name = "node"

    def __init__(self, campaign, acct, relay, workdir, *, clock=time.time, log=None, selftest=True, theta0=None):
        require_shadow()
        self.c, self.acct, self.me = campaign, acct, acct.address.lower()
        self.store = Store(relay, acct, campaign.run_tag)
        self.dir = workdir
        os.makedirs(workdir, exist_ok=True)
        self.clock = clock
        self._log = log
        if selftest:
            from neura_l1.shared_round_selftest import run_selftest
            ok, rep = run_selftest()
            if not ok:
                raise RuntimeError("shared-round integer self-test NO-GO: this node refuses to start (%s)"
                                   % str(rep)[:200])
        self.spec = campaign.params["param_spec"]
        self.chain = [campaign.genesis]
        self.certs = {}                     # r -> [votes]
        self.mems = [""]                    # tau_mem after each record of self.chain (all "" with the rule off)
        self.theta = None
        self.ctx = None                     # the open round's context (subclass-defined dict), persisted
        self.blobs = {}                     # sha -> bytes held for the open round
        self._theta0_local = theta0         # optional local copy of theta_0 (checked against the manifest root)
        self._load()

    # logging ----------------------------------------------------------------------------------------------
    def log(self, msg):
        line = "[%s %s %s] %s" % (time.strftime("%m-%d %H:%M:%S"), self.role_name, self.me[:10], msg)
        if self._log:
            self._log(line)
        try:
            with open(os.path.join(self.dir, "node.log"), "a", encoding="ascii", errors="replace") as f:
                f.write(line + "\n")
        except OSError:
            pass

    # persistence ------------------------------------------------------------------------------------------
    @property
    def tip(self):
        return self.chain[-1]

    def _p(self, name):
        return os.path.join(self.dir, name)

    def _save_theta(self):
        tmp = self._p("theta.npz.tmp")
        with open(tmp, "wb") as f:
            np.savez(f, **{k: self.theta[k] for k in sorted(self.theta)})
        os.replace(tmp, self._p("theta.npz"))

    def _save_chain(self):
        st = {"manifest_sha": self.c.sha, "records": self.chain[1:],
              "certs": {str(r): v for r, v in self.certs.items()}}
        if self.c.tau_hist is not None:
            st["tau_mem"] = self.mems[1:]
        jdump(self._p("chain.json"), st)

    def _load(self):
        st = jload(self._p("chain.json"))
        theta = None
        try:
            with np.load(self._p("theta.npz"), allow_pickle=False) as z:
                theta = {k: z[k].astype(np.float32) for k in z.files}
        except (OSError, ValueError):
            pass
        if st and st.get("manifest_sha") == self.c.sha and theta is not None:
            chain, certs, mems = [self.c.genesis], {}, [""]
            try:
                for i, rec in enumerate(st["records"]):
                    self._check_link(chain[-1], rec)
                    votes = st["certs"].get(str(rec["r"]), [])
                    mem = st["tau_mem"][i] if self.c.tau_hist is not None else ""
                    if not self.c.is_final(SR.record_sha(rec), rec["r"], votes, mem, self.c.excluded(chain[-1])):
                        raise ValueError("stored record %d has no finality certificate" % rec["r"])
                    if rec["status"] != "commit" and mem != mems[-1]:
                        raise ValueError("stored tau_mem changed on a void / no-round record")
                    chain.append(rec)
                    certs[rec["r"]] = votes
                    mems.append(mem)
                if SR.theta_root(theta) != chain[-1]["theta_next_root"]:
                    raise ValueError("stored theta is not the tip's model")
                self.chain, self.certs, self.theta, self.mems = chain, certs, theta, mems
                self.ctx = jload(self._p("round.json"))
                if self.ctx and self.ctx.get("r") != self.tip["r"] + 1:
                    self.ctx = None
                return
            except (ValueError, KeyError, TypeError) as e:
                self.log("local state refused (%s): re-syncing from genesis" % e)
        self.chain, self.certs, self.ctx, self.mems = [self.c.genesis], {}, None, [""]
        self.theta = self._fetch_theta(self.c.config["theta0_root"], self.c.m["theta0_parts"])
        if self.theta is None:
            raise RuntimeError("theta_0 is not available (give --theta0 or publish it: design sec. 4.1)")
        self._save_theta()
        self._save_chain()

    def install_theta0(self, theta):
        """Local theta_0 (e.g. a file the owner copied): accepted only if it hashes to the config's theta0_root."""
        if SR.theta_root(theta) != self.c.config["theta0_root"]:
            raise ValueError("theta_0 does not hash to the manifest's theta0_root")
        return {k: np.asarray(v, np.float32) for k, v in theta.items()}

    def _fetch_theta(self, root, parts=None):
        local = getattr(self, "_theta0_local", None)
        if local is not None and root == self.c.config["theta0_root"]:
            return self.install_theta0(local)
        cands = [parts or None]
        if root == self.c.config["theta0_root"]:            # theta_0: a validator's round-0 checkpoint document
            for v in self.c.validators:
                d = self.store.get_doc(v, "theta", 0)
                if isinstance(d, dict) and d.get("theta_root") == root:
                    cands.append(d.get("parts"))
        for ps in cands:
            b = self.store.get_blob(root, ps)
            th = unpack_tensors(b, self.spec, np.float32) if b is not None else None
            if th is not None and SR.theta_root(th) == root:
                return th
        return None

    def save_ctx(self):
        if self.ctx is None:
            try:
                os.remove(self._p("round.json"))
            except OSError:
                pass
        else:
            jdump(self._p("round.json"), self.ctx)

    # chain ------------------------------------------------------------------------------------------------
    def _check_link(self, prev, rec):
        SR.check_record(rec)
        if rec["campaign"] != self.c.name or rec["r"] != prev["r"] + 1 or rec["prev"] != SR.record_sha(prev) \
                or rec["params_sha"] != prev["params_sha"] or rec["status"] not in ("commit", "void", "noround"):
            raise ValueError("record %s does not extend the local chain" % rec.get("r"))
        if rec["anchor_sha"] != SR.anchor_sha(self.c.anchor(rec["r"])):
            raise ValueError("record %d is not bound to this campaign's anchor" % rec["r"])
        if rec["status"] != "commit" and rec["theta_next_root"] != prev["theta_next_root"]:
            raise ValueError("a void / no-round record changed the model")

    def final_docs(self, r):
        """{(record_sha, tau_mem): (record, [votes])} from every validator's `final` document of round r."""
        out = {}
        for v in self.c.validators:
            d = self.store.get_doc(v, "final", r)
            if not isinstance(d, dict) or not isinstance(d.get("record"), dict):
                continue
            try:
                SR.check_record(d["record"])
            except (ValueError, KeyError, TypeError):
                continue
            sha = SR.record_sha(d["record"])
            mem = d.get("tau_mem", "") if self.c.tau_hist is not None else ""
            if self.c.revote is not None:                   # re-vote ON: the document carries a certificate
                if isinstance(mem, str) and isinstance(d.get("cert"), dict):
                    out.setdefault((sha, mem), (d["record"], []))[1].append(d["cert"])
                continue
            if isinstance(mem, str) and self.c.vote_ok(d.get("vote"), sha, r, mem) == v:
                out.setdefault((sha, mem), (d["record"], []))[1].append(d["vote"])
        return out

    def _theta_after(self, rec, hd):
        """theta after a COMMIT record: re-applied from the close body's included leaves (every hash checked), else
        a published theta checkpoint (self-authenticating: it must hash to the record's theta_next_root)."""
        root = rec["theta_next_root"]
        body = self._close_body(hd, rec["close_sha"])
        if body is not None and body.get("status") == "commit":
            leaves = {}
            for e in body["included"]:
                lf = self.fetch_leaf(e["leaf_signer"], hd["r"], e["leaf_sha"])
                if lf is None:
                    leaves = None
                    break
                leaves[e["leaf_sha"]] = lf
            if leaves is not None and self.c.tau_hist is not None:
                try:                            # a full check of the clip rule by THIS node (miners too)
                    if TAU.apply_rule(hd, TAU.native_of(hd, body, leaves, self.theta, self.c.tau_hist), leaves,
                                      self.theta, self.c.tau_hist, self.mems[-1]) != body:
                        self.log("r%d close body does not follow the tau-floor rule: not used" % hd["r"])
                        leaves = None
                except (KeyError, ValueError, TypeError):
                    leaves = None
            if leaves is not None:
                fx = [SR.clip_fixed(SR.to_fixed(leaves[e["leaf_sha"]], hd["scale_exp"], hd["elem_clip_exp"]),
                                    int(body["tau"]))[0] for e in body["included"]]
                tree = SR.aggregate_tree(fx, hd["fanin"])
                th = SR.apply_aggregate(self.theta, tree["root_sum"], tree["count"], scale_exp=hd["scale_exp"],
                                        outer_lr=tuple(hd["outer_lr"]))
                if SR.theta_root(th) == root:
                    return th, body
        for v in self.c.validators:
            d = self.store.get_doc(v, "theta", rec["r"])
            if isinstance(d, dict) and d.get("theta_root") == root:
                th = self._fetch_theta(root, d.get("parts"))
                if th is not None:
                    return th, body
        return None, body

    def _close_body(self, hd, close_sha):
        for who in self.c.closers(hd):              # flag off: the closer of record only (unchanged)
            d = self.store.get_doc(who, "close", hd["r"])
            body = d.get("body") if isinstance(d, dict) else None
            if isinstance(body, dict) and SR._sha(SR.canonical(body)) == close_sha:
                return body
        return None

    def fetch_leaf(self, signer, r, leaf_sha):
        """The leaf {name: uint16} whose SR.leaf_sha is `leaf_sha`, from the signer's reveal document."""
        b = self.blobs.get(leaf_sha)
        if b is None:
            d = self.store.get_doc(signer, "reveal", r)
            b = self.store.get_blob(leaf_sha, d.get("leaf_parts") if isinstance(d, dict) else None)
        lf = unpack_tensors(b, self.spec, np.uint16) if b is not None else None
        if lf is None or SR.leaf_sha(lf) != leaf_sha:
            return None
        self.blobs[leaf_sha] = b
        return lf

    def sync(self):
        """Adopt every finalized record the relay shows beyond the local tip. Returns the number adopted."""
        n = 0
        while True:
            r = self.tip["r"] + 1
            got = None
            excl = self.c.excluded(self.tip)
            for (sha, mem), (rec, votes) in sorted(self.final_docs(r).items()):
                if self.c.is_final(sha, r, votes, mem, excl):
                    got = (rec, votes, mem)
                    break
            if got is None:
                return n
            rec, votes, mem = got
            if self.c.revote is not None:                   # keep ONE valid certificate (they are self-contained)
                votes = [next(c for c in votes if self.c.is_final(SR.record_sha(rec), r, [c], mem, excl))]
            prev = self.tip
            try:
                self._check_link(prev, rec)
            except (ValueError, KeyError, TypeError) as e:
                self.log("FINAL record r%d refused: %s" % (r, e))
                return n
            body, th = None, self.theta
            if rec["status"] == "commit":
                _anc, hd, _roles = self.c.round(prev)
                if rec["theta_next_root"] != prev["theta_next_root"]:
                    th, body = self._theta_after(rec, hd)
                    if th is None:
                        self.log("r%d is final but its model bytes are not available yet" % r)
                        return n
                else:
                    body = self._close_body(hd, rec["close_sha"])
            if self.c.tau_hist is not None:
                want = TAU.mem_next(self.mems[-1], body) if body is not None else (
                    self.mems[-1] if rec["status"] != "commit" else mem)      # no body: the certificate decides
                if mem != want:
                    self.log("FINAL record r%d refused: tau_mem %r is not the rule's %r" % (r, mem, want))
                    return n
            self.theta = th                     # local state changes only here, after every check and every fetch
            self.chain.append(rec)
            self.certs[r] = votes
            self.mems.append(mem)
            self._save_theta()
            self._save_chain()
            self.ctx = None
            self.save_ctx()
            self.log("ADOPTED r%d %s record %s theta %s%s" % (r, rec["status"], SR.record_sha(rec)[:16],
                                                             rec["theta_next_root"][:16],
                                                             (" tau_mem %s" % (mem or "-")) if self.c.tau_hist else ""))
            try:                                # best effort: a failed upload / release never undoes an adoption
                self.on_adopt(rec, body, prev)
            except Exception as e:              # noqa: BLE001
                self.log("r%d after-adoption step failed (not retried): %r" % (r, e))
            self.blobs = {}
            n += 1

    def on_adopt(self, rec, body, prev):
        """Subclass hook, called AFTER the record was appended and saved (`prev` = the record before it)."""

    def header_open(self, hd):
        """The closer of record's signature on `hd` from its `header` document, or None (the round is not open)."""
        d = self.store.get_doc(hd["closer"], "header", hd["r"])
        if not isinstance(d, dict) or d.get("header") != hd:
            return None
        try:
            SR.check_header_sig(hd, d.get("sig"))
        except (ValueError, KeyError, TypeError):
            return None
        return d["sig"]

    def status(self):
        return {"node": self.role_name, "me": self.me, "tip": self.tip["r"], "tip_status": self.tip["status"],
                "record_sha": SR.record_sha(self.tip), "theta_root": self.tip["theta_next_root"],
                "voids": self.tip["voids"], "stage": (self.ctx or {}).get("stage")}
