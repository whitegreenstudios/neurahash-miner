"""Relay access for the coordinator-free shared round.

The relay is UNTRUSTED STORAGE: every byte a node reads is checked against a hash or a signature it already trusts
(protocol object signatures, leaf_sha / state_sha / theta_root, the pinned manifest). The relay can delay, drop or
serve garbage (liveness), never change an outcome.

Layout. The relay's CAPPED TIER lets an ordinary signer NAME objects only under pub/, cg/ and miners/ (measured on the
live relay 2026-12-03: a signed PUT named eph/<own address>/... is refused 403 "name outside the public namespace";
ops/relay/content_store.py _name_refusal). So:
    miners/<writer address>/srnet/<run tag>/<kind>_r<round>
                                         one small JSON document per (writer, round, kind). A name belongs to the key
                                         that FIRST wrote it (the store's first-writer rule) and readers accept a
                                         document only if the store reports the expected address as its owner.
    blobs                                UNNAMED content addressed PUT /o/<sha256>, attributed with X-Eph-Ns to the
                                         writer's own eph/<address>/<run tag> namespace, so the big bytes expire with
                                         that namespace's TTL (48 h, or what the owner declares). A blob larger than
                                         one part is split and the document that references it lists its parts.
Old round documents (a few KB each) are deleted by their owner (DELETE /n/<name>, needs the store id); without the
store id they stay (they are tiny; the store caps a signer at 4096 names).

FakeRelay    in-process store with the same ownership rule and fault switches (tests, CPU).
HttpRelay    the real store (ops/relay/content_store.py API): signed nh-store-put/1 PUTs with X-Name, GET /n/<name>,
             GET /o/<sha>, HEAD /o/<sha>, GET /health free-space gate, owner DELETE /n/<name> (needs the store id).
"""
from __future__ import annotations

import hashlib
import json
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

PART_BYTES = 16 * 1024 * 1024
KEEP_FREE_DEFAULT = 8 * 1024 ** 3
KEEP_ROUNDS = 30                        # a node keeps the documents of its newest 30 rounds on the relay
SIGNER_NAME_PREFIXES = ("pub/", "cg/", "miners/")      # where the relay's capped tier lets a signed writer name
RESERVED_NAME_PREFIXES = ("tracker",)
NAME_MAX = 256                          # the relay's bound on a signed writer's name
OWNER_NAMES_MAX = 4096                  # ... and on how many names one signer may hold
DOC_KINDS = ("header", "start", "commit", "reveal", "receipts", "close", "final", "theta", "probe")


def sha256_hex(b):
    return hashlib.sha256(b).hexdigest()


def ns_of(addr, run_tag):
    """The writer's EPHEMERAL namespace: only UNNAMED blob parts are attributed to it (X-Eph-Ns)."""
    return "eph/%s/%s" % (str(addr).lower(), run_tag)


def doc_prefix(addr, run_tag):
    return "miners/%s/srnet/%s/" % (str(addr).lower(), run_tag)


def doc_name(addr, run_tag, kind, r):
    """miners/<addr>/srnet/<run>/<kind>_r<r> (letters-only kind, <= 14)."""
    if not kind.isalpha() or len(kind) > 14:
        raise ValueError("document kind must be <= 14 letters")
    name = "%s%s_r%04d" % (doc_prefix(addr, run_tag), kind, int(r))
    if len(name) > NAME_MAX:
        raise ValueError("document name longer than the relay allows")
    return name


def tier_refusal(name, who, names, self_prefix=False):
    """The relay's rules for a SIGNED writer's named PUT, as the fakes enforce them (ops/relay/content_store.py
    _name_refusal + first-writer ownership + the per-signer name cap). Returns a refusal text or None."""
    if len(name) > NAME_MAX or not all(32 <= ord(c) < 127 for c in name):
        return "400 bad X-Name"
    if any(name.startswith(p) for p in RESERVED_NAME_PREFIXES):
        return "403 reserved name"
    if not any(name.startswith(p) for p in SIGNER_NAME_PREFIXES):
        return "403 name outside the public namespace (pub/): %s" % name
    if self_prefix and name.startswith("miners/") and not name.startswith("miners/%s/" % who):
        return "403 miners/<address>/ is another writer's prefix"       # only if the relay runs a self-prefix policy
    cur = names.get(name)
    if cur is not None and str(cur.get("owner", "")).lower() != who:
        return "403 name is owned by another writer"
    if cur is None and sum(1 for e in names.values() if str(e.get("owner", "")).lower() == who) >= OWNER_NAMES_MAX:
        return "507 too many names for this writer"
    return None


class RelayError(IOError):
    pass


class NotFound(RelayError):
    pass


class Refused(RelayError):
    """The store refused the write for good (bad signature, foreign namespace, no space): do not retry blindly."""


# ---------------------------------------------------------------------------------------------- fake relay
class FakeRelay:
    """In-process relay with the real store's ownership rule. Fault switches for tests:
    offline (set of addresses whose reads AND writes fail), hidden (set of names that read as absent)."""

    def __init__(self, free_bytes=64 * 1024 ** 3, self_prefix=False):
        self._lock = threading.Lock()
        self.self_prefix = bool(self_prefix)    # True = the relay also refuses names under another address's prefix
        self.objects = {}
        self.names = {}
        self.free_bytes = int(free_bytes)
        self.offline = set()
        self.hidden = set()
        self.puts = 0
        self.released = []
        self.fail_names = []        # test switch: a PUT whose name contains one of these fails ONCE (then it is removed)
        self.fail_blobs = 0         # test switch: this many UNNAMED PUTs fail

    def _check(self, who):
        if who is not None and str(who).lower() in self.offline:
            raise RelayError("relay unreachable for %s (test switch)" % who)

    def put(self, acct, data, name=None, reader=None):
        who = acct.address.lower()
        self._check(who)
        data = bytes(data)
        sha = sha256_hex(data)
        with self._lock:
            if name is None and self.fail_blobs > 0:
                self.fail_blobs -= 1
                raise RelayError("injected blob PUT failure")
            for f in list(self.fail_names):
                if name is not None and f in name:
                    self.fail_names.remove(f)
                    raise RelayError("injected PUT failure for %s" % name)
            if name is not None:
                why = tier_refusal(name, who, self.names, self.self_prefix)
                if why:
                    raise Refused(why)
                self.names[name] = {"sha256": sha, "size": len(data), "owner": who}
            if sha not in self.objects:
                if self.free_bytes < len(data):
                    raise Refused("507 no space")
                self.free_bytes -= len(data)
                self.objects[sha] = data
            self.puts += 1
        return sha

    def get(self, sha, reader=None):
        self._check(reader)
        with self._lock:
            b = self.objects.get(sha)
        if b is None:
            raise NotFound(sha)
        return b

    def has(self, sha):
        with self._lock:
            return sha in self.objects

    def name(self, name, reader=None):
        self._check(reader)
        with self._lock:
            if name in self.hidden:
                return None
            e = self.names.get(name)
            return dict(e, name=name) if e else None

    def health(self):
        return {"ok": True, "free_bytes": self.free_bytes, "admission": "open"}

    def delete(self, acct, name):
        """Owner DELETE of one name (absent = fine). True when the name is gone afterwards."""
        who = acct.address.lower()
        with self._lock:
            e = self.names.get(name)
            if e is None:
                return True
            if str(e.get("owner", "")).lower() != who:
                raise Refused("403 name is owned by another writer")
            del self.names[name]
            self.released.append(name)
        return True


class DirRelay:
    """A directory used as the relay by SEPARATE PROCESSES on one PC (the CPU dry run of the test plan, and the
    multi-process test). Same interface and ownership rule as FakeRelay; writes are atomic (tmp + replace). It is a
    local test tool: the ownership rule is checked by the writing client, as nothing here is adversarial."""

    def __init__(self, root):
        import os
        self._os = os
        self.root = root
        os.makedirs(os.path.join(root, "o"), exist_ok=True)
        os.makedirs(os.path.join(root, "n"), exist_ok=True)

    def _np(self, name):
        return self._os.path.join(self.root, "n", urllib.parse.quote(name, safe="") + ".json")

    def _write(self, path, data):
        tmp = "%s.%d.%d.tmp" % (path, self._os.getpid(), threading.get_ident())
        with open(tmp, "wb") as f:
            f.write(data)
        for i in range(50):                     # Windows: a reader may hold the old file open for an instant
            try:
                self._os.replace(tmp, path)
                return
            except PermissionError:
                time.sleep(0.02)
        raise RelayError("could not write %s" % path)

    def put(self, acct, data, name=None, reader=None):
        who = acct.address.lower()
        data = bytes(data)
        sha = sha256_hex(data)
        op = self._os.path.join(self.root, "o", sha)
        if not self._os.path.exists(op):
            self._write(op, data)
        if name is not None:
            cur = self.name(name)
            why = tier_refusal(name, who, {name: cur} if cur else {})
            if why:
                raise Refused(why)
            self._write(self._np(name), json.dumps({"sha256": sha, "size": len(data), "owner": who}).encode())
        return sha

    def get(self, sha, reader=None):
        try:
            with open(self._os.path.join(self.root, "o", sha), "rb") as f:
                return f.read()
        except OSError:
            raise NotFound(sha)

    def has(self, sha):
        return self._os.path.exists(self._os.path.join(self.root, "o", sha))

    def name(self, name, reader=None):
        for _ in range(5):
            try:
                with open(self._np(name), "rb") as f:
                    return dict(json.loads(f.read().decode()), name=name)
            except FileNotFoundError:
                return None
            except (OSError, ValueError):
                time.sleep(0.02)
        return None

    def health(self):
        return {"ok": True, "free_bytes": 1 << 40, "admission": "open"}

    def delete(self, acct, name):
        cur = self.name(name)
        if cur is None:
            return True
        if str(cur.get("owner", "")).lower() != acct.address.lower():
            raise Refused("403 name is owned by another writer")
        try:
            self._os.remove(self._np(name))
        except OSError:
            return False
        return True


# ---------------------------------------------------------------------------------------------- real relay
class HttpRelay:
    """The real content store. Signed PUTs only (the node's own key); GETs are public. No operator token is ever
    read here. `keep_free` is the free-space gate of sr18_wan (upload only if free - bytes >= keep_free)."""

    def __init__(self, base, *, store_id=None, keep_free=KEEP_FREE_DEFAULT, tries=5, timeout=600, log=None):
        self.base = base.rstrip("/")
        self.store_id = store_id
        self.keep_free = int(keep_free)
        self.tries = int(tries)
        self.timeout = timeout
        self.log = log or (lambda m: None)

    def _retry(self, fn, what):
        err = None
        for i in range(self.tries):
            try:
                return fn()
            except urllib.error.HTTPError as e:
                body = e.read()[:200]
                if e.code == 404:
                    raise NotFound(what)
                if e.code in (400, 401, 403, 413, 507):
                    raise Refused("%s refused %d: %r" % (what, e.code, body))
                err = "HTTP %d %r" % (e.code, body)
            except (urllib.error.URLError, OSError, ValueError) as e:
                err = repr(e)
            time.sleep(min(60, 3 * 2 ** i))
        raise RelayError("%s failed after %d tries: %s" % (what, self.tries, err))

    def health(self):
        def go():
            with urllib.request.urlopen(self.base + "/health", timeout=60) as r:
                return json.loads(r.read().decode())
        return self._retry(go, "health")

    def put(self, acct, data, name=None, reader=None):
        from neurahash import store_auth
        data = bytes(data)
        sha = sha256_hex(data)
        h = self.health()
        if h.get("admission") != "open" or int(h.get("free_bytes", 0)) - len(data) < self.keep_free:
            raise Refused("relay space gate: free %s, admission %s, keep_free %d"
                          % (h.get("free_bytes"), h.get("admission"), self.keep_free))

        def go():
            req = urllib.request.Request(self.base + "/o/" + sha, data=data, method="PUT")
            req.add_header("Content-Type", "application/octet-stream")
            if name is None:
                req.add_header("X-Eph-Ns", self._ns_hint)
            for k, v in store_auth.sign_put(acct, sha, name=name, store_id=self.store_id or None).items():
                req.add_header(k, v)
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                r.read()
                if r.status not in (200, 201):
                    raise RelayError("PUT status %s" % r.status)
            return sha
        return self._retry(go, "PUT %s" % (name or sha[:12]))

    _ns_hint = ""               # set by the node: unnamed parts are attributed to its namespace (TTL reaped)

    def get(self, sha, reader=None):
        def go():
            with urllib.request.urlopen(self.base + "/o/" + sha, timeout=self.timeout) as r:
                return r.read()
        b = self._retry(go, "GET %s" % sha[:12])
        if sha256_hex(b) != sha:
            raise RelayError("object %s: sha mismatch" % sha[:12])
        return b

    def has(self, sha):
        """True iff HEAD /o/<sha> answers 200 (any error reads as absent: the caller then uploads)."""
        try:
            req = urllib.request.Request(self.base + "/o/" + sha, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as r:
                return r.status == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def name(self, name, reader=None):
        def go():
            with urllib.request.urlopen(self.base + "/n/" + urllib.parse.quote(name, safe=""), timeout=60) as r:
                return json.loads(r.read().decode())
        try:
            return self._retry(go, "name %s" % name)
        except NotFound:
            return None

    def delete(self, acct, name):
        """Owner DELETE /n/<name> (nh-store-release/1, verb "delete"). Needs the store's id; without it nothing is
        deleted (returns False) and the small documents simply stay."""
        if not self.store_id:
            return False
        from neura_l1 import signing as sg
        ts = int(time.time())
        data = ("nh-store-release/1\n%s\ndelete\n%s\n\n%d\n" % (self.store_id, name, ts)).encode("ascii")

        def go():
            req = urllib.request.Request(self.base + "/n/" + urllib.parse.quote(name, safe=""), method="DELETE")
            for k, v in {"X-Sig-Alg": "nh-store-release/1", "X-Sig-Addr": acct.address, "X-Sig-Ts": str(ts),
                         "X-Sig": sg.sign_bytes(acct, data, domain="nh-store-release"),
                         "X-Sig-Store": self.store_id}.items():
                req.add_header(k, v)
            with urllib.request.urlopen(req, timeout=120) as r:
                r.read()
                return r.status in (200, 204)
        try:
            return bool(self._retry(go, "delete %s" % name))
        except NotFound:
            return True
        except RelayError as e:
            self.log("delete skipped: %r" % (e,))
            return False


# ---------------------------------------------------------------------------------------------- node-side store
class Store:
    """One node's view of the relay: JSON documents under its own names, blobs by protocol hash."""

    def __init__(self, relay, acct, run_tag, part_bytes=PART_BYTES):
        self.relay, self.acct, self.run_tag = relay, acct, str(run_tag)
        self.me = acct.address.lower()
        self.part_bytes = int(part_bytes)
        if isinstance(relay, HttpRelay):
            relay._ns_hint = ns_of(self.me, self.run_tag)
        self._doc_cache = {}        # name -> (sha, obj): a document is re-fetched only when its binding changes
        self._last = {}             # my name -> sha last written (skip identical rewrites)
        self._seen = {}             # my name -> monotonic time the relay last showed that binding
        self.recheck_s = 60.0

    # documents ------------------------------------------------------------------------------------------
    def put_doc(self, kind, r, obj):
        name = doc_name(self.me, self.run_tag, kind, r)
        data = json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()
        sha = sha256_hex(data)
        if self._last.get(name) == sha:
            now = time.monotonic()
            if now - self._seen.get(name, 0.0) < self.recheck_s:
                return sha
            try:                                # a name the relay lost (reaped, raced) is written again
                e = self.relay.name(name, reader=self.me)
            except RelayError:
                e = None
            if e and e.get("sha256") == sha:
                self._seen[name] = now
                return sha
        self.relay.put(self.acct, data, name=name)
        self._last[name] = sha
        self._seen[name] = time.monotonic()
        return sha

    def get_doc(self, addr, kind, r):
        """The JSON document `addr` published for (kind, r), or None. Only a binding OWNED by `addr` counts."""
        name = doc_name(addr, self.run_tag, kind, r)
        try:
            e = self.relay.name(name, reader=self.me)
        except RelayError:
            return None
        if not e or str(e.get("owner", "")).lower() != str(addr).lower():
            return None
        c = self._doc_cache.get(name)
        if c and c[0] == e["sha256"]:
            return c[1]
        try:
            obj = json.loads(self.relay.get(e["sha256"], reader=self.me).decode("ascii"))
        except (RelayError, ValueError, UnicodeDecodeError):
            return None
        self._doc_cache[name] = (e["sha256"], obj)
        return obj

    # blobs ----------------------------------------------------------------------------------------------
    def put_blob(self, data):
        """Upload bytes; returns (sha, parts). One part: the object IS /o/<sha>. Several: parts in order."""
        data = bytes(data)
        sha = sha256_hex(data)
        chunks = [data] if len(data) <= self.part_bytes else [data[i:i + self.part_bytes]
                                                             for i in range(0, len(data), self.part_bytes)]
        parts = []
        for ch in chunks:
            psha = sha256_hex(ch)
            if not self.relay.has(psha):            # bytes the relay still holds are never uploaded twice
                self.relay.put(self.acct, ch)
            parts.append(psha)
        return sha, parts

    def get_blob(self, sha, parts=None):
        """Bytes whose sha256 is `sha` (from its parts, default the object itself); None if unavailable / wrong."""
        parts = list(parts) if parts else [sha]
        if len(parts) > 4096 or not all(isinstance(p, str) and len(p) == 64 for p in parts):
            return None
        try:
            data = b"".join(self.relay.get(p, reader=self.me) for p in parts)
        except RelayError:
            return None
        return data if sha256_hex(data) == sha else None

    def release_below(self, r, keep=KEEP_ROUNDS, kinds=DOC_KINDS):
        """Delete this node's OWN documents of rounds older than the newest `keep` (below round r - keep). Only a few
        rounds are tried per call (the ones that just fell out of the window), so it is cheap; names it never wrote
        are simply absent. Returns the names deleted. Blob parts are not touched: they expire with the eph TTL."""
        out = []
        if isinstance(self.relay, HttpRelay) and not self.relay.store_id:
            return out                              # no store id: an owner DELETE cannot be signed
        for rr in range(max(1, int(r) - int(keep) - 2), int(r) - int(keep)):
            for kind in kinds:
                name = doc_name(self.me, self.run_tag, kind, rr)
                try:
                    e = self.relay.name(name, reader=self.me)
                    if e and str(e.get("owner", "")).lower() == self.me and self.relay.delete(self.acct, name):
                        self._last.pop(name, None)
                        out.append(name)
                except RelayError:
                    pass
        return out
