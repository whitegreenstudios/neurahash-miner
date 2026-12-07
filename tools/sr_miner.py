"""sr_miner: the COORDINATOR-FREE shared-round node (miner or validator). One process per role per PC; no central
driver. Design: docs/research/COORDINATOR_FREE_MINER_DESIGN_2026-12-03.md; first two-PC run:
docs/research/COORDINATOR_FREE_TWO_PC_TEST_PLAN_2026-12-03.md.

TEST-ONLY, DEFAULT OFF: every command needs NEURAHASH_SHARED_ROUND=shadow in the environment (the protocol refuses
otherwise), its own campaign and its own relay run tag. Nothing here touches the live GLM lane or its coordinator.

  selftest                      the shared round's integer known-answer self-test (prints the GO line)
  genesis   ...                 write a campaign manifest (theta_0, registry, classes, validators, parameters) and
                                print its sha: every node is started with that sha pinned
  miner     --manifest M --manifest-sha S --test-key L --workdir D --relay R --trainer gpu --box 5090|4060
  validator --manifest M --manifest-sha S --test-key L --workdir D --relay R
  precheck  --manifest M --relay R --rounds N      relay free space vs this run's bytes (GO / NO-GO, no write)
  probe     --relay R --run-tag T [--store-id S]   the relay calls this run needs, ~300 bytes, throwaway key
  declare   --relay R --run-tag T LABEL...         owner only (operator token in the environment): shorter TTL
  status    --workdir D                            the node's local tip (no network)
  verdict   --rounds N D1 D2 ...                   compare several nodes' local chains: GOOD / BAD / INCOMPLETE

--relay is the store URL (http://host:port) or dir:PATH (a local directory, for the CPU dry run on one PC).
Keys: --test-key LABEL derives a THROWAWAY key from the run tag and the label (internal tests only: anyone who knows
the label knows the key, exactly like R18's keys); --key-file reads a hex private key from a file (never printed).
Every long-running command ends with a line starting SR_NODE_EXIT; a missing line is never a success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)

GIB = 1024 ** 3


def _say(msg):
    print(msg, flush=True)


def test_account(run_tag, label):
    from eth_account import Account
    return Account.from_key(hashlib.sha256(("sr-net-test-key|%s|%s" % (run_tag, label)).encode()).digest())


def load_account(a, run_tag):
    if a.key_file:
        from eth_account import Account
        with open(a.key_file, encoding="ascii") as f:
            return Account.from_key(f.read().strip())
    if not a.test_key:
        raise SystemExit("give --test-key LABEL (internal tests) or --key-file FILE")
    return test_account(run_tag, a.test_key)


def load_theta(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k].astype(np.float32) for k in sorted(z.files)}


def make_relay(spec, a):
    from sr_net import relay as R
    if spec.startswith("dir:"):
        return R.DirRelay(spec[4:])
    if not spec.startswith("http://") and not spec.startswith("https://"):
        raise SystemExit("--relay must be http(s)://host:port or dir:PATH")
    host = spec.split("//", 1)[1].split("/", 1)[0].split(":", 1)[0]
    if host.startswith(("192.168.", "10.", "127.")) or host == "localhost":
        raise SystemExit("REFUSED: the data plane is WAN-only; a LAN / loopback relay address is not accepted")
    return R.HttpRelay(spec, store_id=a.store_id or None, keep_free=int(float(a.keep_free_gib) * GIB), log=_say)


def read_manifest(a):
    from sr_net import core as C
    with open(a.manifest, encoding="ascii") as f:
        man = json.load(f)
    return C.Campaign(man, getattr(a, "manifest_sha", None) or None)


# ---------------------------------------------------------------------------------------------- genesis
def cmd_genesis(a):
    import numpy as np
    from neura_l1 import shared_round as SR
    from sr_net import core as C
    labels = [x for x in a.miners.split(",") if x]                  # label=box
    boxes = dict(x.split("=", 1) for x in labels)
    accts = {lab: test_account(a.run_tag, lab) for lab in boxes}
    vals = [test_account(a.run_tag, "validator-%d" % i) for i in range(a.validators)]
    recipe = None
    if a.fixture:
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        import _shared_round_fixture as F
        theta, _ = F.task().warm_start()
        raw = {b: F.fingerprint("RTX " + b) for b in set(boxes.values())}
        n_rows, rps = len(F.task().rows), 8
    else:
        from shared_round_shadow import start_bundle as SB
        theta = load_theta(a.theta0)
        with open(a.setup_json, encoding="utf-8") as f:
            setup = json.load(f)
        raw = {b: setup["fingerprints"][b]["raw"] for b in set(boxes.values())}
        # 3.10.1: the default is the PUBLIC recipe (the public corpus a fresh glm-node install has), the same one
        # `sr_seat.py recipe` writes. 3.10.0 defaulted to the private E0 replay corpus, which no public miner has.
        import sr_seat
        recipe = dict(sr_seat.PUBLIC_RECIPE)
        if a.recipe_json:
            with open(a.recipe_json, encoding="utf-8") as f:
                recipe = json.load(f)
        SB.check_recipe(recipe)
        n_rows, rps = int(recipe["n_rows_universe"]), int(recipe["rows_per_step"])
    fps = {b: SR.canonical_fingerprint(r) for b, r in raw.items()}
    cls = {b: SR.det_class(fp) for b, fp in fps.items()}
    if len(set(cls.values())) != len(cls):
        raise SystemExit("two boxes hash to one determinism class: give distinct boxes")
    ms = {lab: accts[lab].address.lower() for lab in boxes}
    band = dict(SR.KEPT_STATE_SCREEN_BAND)                          # the R18-B screen: cos >= 0.90, rel L2 <= 0.50
    prm = SR.make_params(param_spec=SR.param_spec_of(theta), validators=[v.address for v in vals], k=a.k, n_agg=0,
                         d_commit=a.d_commit, d_close=a.d_close, receipt_grace=a.grace, h_steps=a.h_steps,
                         rows_per_step=rps, band=band, max_screen_seats=1,
                         epoch_beacon=hashlib.sha256(("%s|epoch-beacon" % a.run_tag).encode()).hexdigest())
    cfg = SR.make_config(a.campaign, SR.theta_root(theta), sorted(ms.values()), prm)
    tau_hist = None
    if a.tau_hist:                                                  # the tau-floor rule (sr_net/tau.py), e.g. 3/4
        an, ad = a.tau_hist.split("/", 1)
        tau_hist = [int(an), int(ad)]
    handover, bindings = None, None
    if getattr(a, "closer_handover", ""):                           # all-in-one node: rotating closer hand-over
        hs, ot = a.closer_handover.split(",", 1)
        handover = {"handover_s": int(hs), "open_timeout_s": int(ot)}
    if getattr(a, "bind_nodes", False) and getattr(a, "bind", ""):
        raise SystemExit("--bind-nodes and --bind are exclusive")
    if getattr(a, "bind_nodes", False):                             # all-in-one node: validator-i runs miner i
        order = [x.split("=", 1)[0] for x in labels]
        if len(order) != len(vals):
            raise SystemExit("--bind-nodes needs exactly one miner label per validator")
        bindings = {v.address.lower(): [ms[lab]] for v, lab in zip(vals, order)}
    if getattr(a, "bind", ""):                                     # explicit pairs: the rest are validator-only nodes
        bindings, seen = {}, set()
        for pair in [x for x in a.bind.split(",") if x]:
            vi, _eq, lab = pair.partition("=")
            if not vi.isdigit() or not 0 <= int(vi) < len(vals):
                raise SystemExit("--bind %r: validator index must be 0..%d" % (pair, len(vals) - 1))
            if lab not in ms:
                raise SystemExit("--bind %r: %r is not a --miners label" % (pair, lab))
            if int(vi) in seen:
                raise SystemExit("--bind %r: validator-%s bound twice" % (pair, vi))
            if ms[lab] in [m for ml in bindings.values() for m in ml]:
                raise SystemExit("--bind %r: miner %s bound twice" % (pair, lab))
            seen.add(int(vi))
            bindings[vals[int(vi)].address.lower()] = [ms[lab]]
        if not bindings:
            raise SystemExit("--bind needs at least one VALIDATOR_INDEX=LABEL pair")
    revote = None
    if int(getattr(a, "revote_view", 0) or 0) > 0:                  # re-vote rule (b): views + locks (sr_net/revote.py)
        revote = {"view_s": int(a.revote_view)}
    try:
        man = C.make_manifest(campaign=a.campaign, run_tag=a.run_tag, config=cfg,
                              genesis_ref=hashlib.sha256(("%s|genesis-ref" % a.run_tag).encode()).hexdigest(),
                              anchor_seed="sr-net|" + a.run_tag, classes={ms[lab]: cls[b] for lab, b in boxes.items()},
                              fingerprints={cls[b]: fps[b] for b in cls}, n_rows=n_rows, recipe=recipe,
                              min_final_validators=a.min_final, close_wait_s=a.close_wait, tau_hist=tau_hist,
                              closer_handover=handover, node_bindings=bindings, revote=revote)
        camp = C.Campaign(man)
    except ValueError as e:                                         # e.g. too few validators for the hand-over
        raise SystemExit("genesis refused: %s" % e)
    fz = SR.seat_feasibility(prm, camp.anchor(1))
    if not fz["ok"]:
        raise SystemExit("genesis refused: %s" % fz["warnings"])
    with open(a.out, "w", encoding="ascii", newline="\n") as f:
        json.dump(man, f, sort_keys=True, indent=1)
    n_par = int(sum(int(np.prod(s)) for _n, s in prm["param_spec"]))
    _say("campaign %s run_tag %s | miners %s | validators %s" % (a.campaign, a.run_tag, ms,
                                                              [v.address.lower() for v in vals]))
    _say("theta_0 root %s | %d parameters | K %d H %d rows/step %d | D1 %d s D3 %d s grace %d s"
         % (cfg["theta0_root"], n_par, a.k, a.h_steps, rps, a.d_commit, a.d_close, a.grace))
    _say("genesis record %s" % camp.pinned)
    if bindings is not None:
        bound = {v.address.lower() for v in vals} & set(bindings)
        _say("node bindings: %s | validator-only nodes: %s" % (
            ["validator-%d" % i for i, v in enumerate(vals) if v.address.lower() in bound],
            ["validator-%d" % i for i, v in enumerate(vals) if v.address.lower() not in bound]))
    _say("clip rule: %s" % ("TAU FLOOR ON, tau_hist %d/%d (first committed round: no history, the current rule)"
                           % tuple(tau_hist) if tau_hist else "the current rule (tau floor OFF)"))
    if revote is not None:
        _say("finality: RE-VOTE ON, view_s %d (floor close_wait_s + handover_s = %d)"
             % (revote["view_s"], C.revote_view_floor(man)))
    _say("MANIFEST_SHA %s" % camp.sha)
    return 0


# ---------------------------------------------------------------------------------------------- node loops
def run_node(node, a):
    stop = a.stop_file or os.path.join(a.workdir, "STOP")
    last, t_beat, code = None, 0.0, 0
    _say("[%s] %s start: tip r%d, manifest %s, stop file %s" % (node.role_name, node.me, node.tip["r"],
                                                              node.c.sha[:16], stop))
    try:
        while True:
            if os.path.exists(stop):
                _say("[%s] stop file present: leaving" % node.role_name)
                break
            if a.max_round and node.tip["r"] >= a.max_round:
                _say("[%s] reached round %d" % (node.role_name, a.max_round))
                break
            try:
                st = node.step()
            except Exception as e:                                  # noqa: BLE001  (the loop must outlive one error)
                st = "error"
                node.log("step error %r\n%s" % (e, traceback.format_exc()[-1500:]))
            if st != last or time.time() - t_beat > 600:
                _say("[%s %s] r%d %s | %s" % (node.role_name, time.strftime("%m-%d %H:%M:%S"), node.tip["r"] + 1, st,
                                              json.dumps(node.status(), sort_keys=True)))
                last, t_beat = st, time.time()
            time.sleep(0.05 if st in ("adopted", "commit", "reveal", "close", "train") else float(a.poll))
    except KeyboardInterrupt:
        code = 130
    s = node.status()
    _say("SR_NODE_EXIT %s tip=%d status=%s record=%s theta=%s" % (node.role_name, s["tip"], s["tip_status"],
                                                                 s["record_sha"], s["theta_root"]))
    return code


def _common_node(a):
    camp = read_manifest(a)
    acct = load_account(a, camp.run_tag)
    relay = make_relay(a.relay, a)
    theta0 = load_theta(a.theta0) if a.theta0 else None
    if theta0 is None and a.fixture_theta:
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        import _shared_round_fixture as F
        theta0, _ = F.task().warm_start()
    return camp, acct, relay, theta0


def cmd_miner(a):
    from sr_net.miner import MinerNode
    camp, acct, relay, theta0 = _common_node(a)
    me = acct.address.lower()
    if a.trainer == "fixture":
        sys.path.insert(0, os.path.join(ROOT, "tests"))
        import _shared_round_fixture as F
        from shared_round_shadow import seat_adapter as SA

        def trainer(job):
            d, st, _ = F.inner_train(F.task(), job.theta, job.rows, job.h_steps, rows_per_step=job.rows_per_step,
                                     state=job.start_state, bf16_inputs=(a.box != "5090"))
            return SA.SeatOutput(leaf=d, state_after=st, n_rows=len(job.rows), fingerprint=None, meta={"box": a.box})
    else:
        from sr_net.gpu_seat import SeatRunnerTrainer
        if camp.m["recipe"] is None:
            raise SystemExit("this manifest has no GPU recipe (it was made with --fixture)")
        fp = camp.m["anchor"]["fingerprints"][camp.m["anchor"]["classes"][me]]
        trainer = SeatRunnerTrainer(a.box, camp.m["recipe"], fp, os.path.join(a.workdir, "seats"),
                                    python=a.python or sys.executable, entry=a.seat_entry or None,
                                    busy_patterns=tuple(a.busy_pattern or ()), busy_wait_s=a.busy_wait, log=_say,
                                    lease=_lease(a), vram_check=_owner_share(a))
    node = None
    for i in range(40):                                             # theta_0 may not be on the relay yet
        try:
            node = MinerNode(camp, acct, relay, a.workdir, trainer, device=a.box, theta0=theta0, log=_say)
            break
        except RuntimeError as e:
            if "theta_0" not in str(e):
                raise
            _say("[miner] waiting for theta_0 on the relay (%d): %s" % (i + 1, e))
            time.sleep(max(1.0, float(a.poll)))
    if node is None:
        _say("SR_NODE_EXIT miner NO-START theta_0 never became available")
        return 3
    return run_node(node, a)


def _lease(a):
    """--gpu-lease DIR (all-in-one node, tools/neura_node.py): time-slice the GPU with the node's GPU validator."""
    if not getattr(a, "gpu_lease", None):
        return None
    from sr_net.gpu_lease import GpuLease
    return GpuLease(a.gpu_lease)


def _owner_share(a):
    """--owner-share-seat-gib G (all-in-one node, >= 9 GiB card): the seat waits until the card keeps the owner's 8 GiB
    after adding G GiB (fix 1, owner 2026-12-05). 0 = off (unchanged)."""
    g = float(getattr(a, "owner_share_seat_gib", 0.0) or 0.0)
    if g <= 0:
        return None
    from sr_net.gpu_seat import owner_share_check
    import vram_policy as VP
    return owner_share_check(g, VP.VRAM_MARGIN_GIB)


def cmd_validator(a):
    from sr_net.validator import ValidatorNode
    camp, acct, relay, theta0 = _common_node(a)
    return run_node(ValidatorNode(camp, acct, relay, a.workdir, theta0=theta0, log=_say), a)


# ---------------------------------------------------------------------------------------------- read-only helpers
def round_bytes(manifest):
    """Bytes ONE round puts on the relay: per training seat a bf16 leaf (2 B / parameter) and an fp32 after-state
    (8 B / parameter); K contributors + K replicas. A closer's theta checkpoint adds 4 B / parameter on a commit."""
    import numpy as np
    p = manifest["config"]["params"]
    n = int(sum(int(np.prod(s)) for _n, s in p["param_spec"]))
    return 2 * p["k"] * (2 * n + 8 * n) + 4 * n, n


def cmd_precheck(a):
    camp = read_manifest(a)
    relay = make_relay(a.relay, a)
    per, n = round_bytes(camp.m)
    need = per * a.rounds + 8 * n + 4 * n                           # + first start states + theta_0 once
    h = relay.health()
    free, adm = int(h.get("free_bytes", -1)), h.get("admission")
    keep = int(float(a.keep_free_gib) * GIB)
    ok_disk = adm == "open" and free - need >= keep
    _say("relay free %.2f GiB, admission %s | this run: %d rounds x %.2f GiB = %.2f GiB (%d parameters) | keep-free "
         "%.2f GiB" % (free / GIB, adm, a.rounds, per / GIB, need / GIB, n, keep / GIB))
    # The relay refuses PUTs with 507 once its STORED bytes + the upload pass CONTENT_DISK_CEILING_GB (GiB units,
    # content_store.py), however much disk is free (seen 2026-12-05: refusals at 6.3 GiB free). /health reports the
    # stored bytes but not the ceiling, so the ceiling is an option (0 = skip this check).
    ceil = int(float(a.store_ceiling_gib) * GIB)
    stored = h.get("bytes")
    if ceil <= 0:
        ok_ceil = True
    elif stored is None:
        ok_ceil = False
        _say("relay /health has no 'bytes' field: cannot check the store ceiling (pass --store-ceiling-gib 0 to skip)")
    else:
        ok_ceil = int(stored) + need <= ceil
        _say("relay stored %.2f GiB of a %.2f GiB store ceiling | headroom after this run %.2f GiB"
             % (int(stored) / GIB, ceil / GIB, (ceil - int(stored) - need) / GIB))
    ok = ok_disk and ok_ceil
    _say("PRECHECK %s (free - need = %.2f GiB, must stay >= %.2f GiB; store ceiling %s)" % (
        "GO" if ok else "NO-GO", (free - need) / GIB, keep / GIB,
        "off" if ceil <= 0 else ("ok" if ok_ceil else "EXCEEDED")))
    return 0 if ok else 1


def _local_chain(workdir):
    with open(os.path.join(workdir, "chain.json"), encoding="ascii") as f:
        return json.load(f)


def cmd_status(a):
    st = _local_chain(a.workdir)
    recs = st["records"]
    _say(json.dumps({"manifest_sha": st["manifest_sha"], "tip": recs[-1]["r"] if recs else 0,
                     "statuses": [r["status"] for r in recs],
                     "theta_root": recs[-1]["theta_next_root"] if recs else None,
                     "round": (json.load(open(os.path.join(a.workdir, "round.json"), encoding="ascii"))
                               if os.path.exists(os.path.join(a.workdir, "round.json")) else {}).get("stage")},
                    sort_keys=True))
    return 0


def verdict(chains, rounds, min_commits):
    """The test plan's reading over several nodes' local chains ([records] each, genesis excluded).
    BAD         two nodes hold different records for one round (a fork), or different models at one round
    INCOMPLETE  no fork, but some node has fewer than `rounds` records, or fewer than min_commits committed rounds
    GOOD        every node holds the same `rounds` records and at least min_commits of them are commits"""
    n = min(len(c) for c in chains)
    for i in range(n):
        if len({json.dumps(c[i], sort_keys=True) for c in chains}) != 1:
            return "BAD", "nodes disagree on the record of round %d" % (i + 1)
    if n < rounds:
        return "INCOMPLETE", "the shortest chain has %d of %d rounds" % (n, rounds)
    commits = sum(1 for r in chains[0][:rounds] if r["status"] == "commit")
    if commits < min_commits:
        return "INCOMPLETE", "%d committed rounds < %d (voids: %d)" % (commits, min_commits, rounds - commits)
    return "GOOD", "%d nodes, %d identical records, %d commits, theta %s" % (
        len(chains), rounds, commits, chains[0][rounds - 1]["theta_next_root"][:16])


def cmd_verdict(a):
    sts = [_local_chain(d) for d in a.workdirs]
    if len({s["manifest_sha"] for s in sts}) != 1:
        _say("SR_NET_VERDICT BAD nodes were started from different manifests")
        return 1
    v, why = verdict([s["records"] for s in sts], a.rounds, a.min_commits or a.rounds)
    if v != "BAD" and len({json.dumps(s.get("tau_mem", [])[:a.rounds]) for s in sts}) != 1:
        v, why = "BAD", "nodes disagree on tau_mem (the last committed clip threshold)"
    _say("SR_NET_VERDICT %s %s" % (v, why))
    return 0 if v == "GOOD" else 1


def cmd_probe(a):
    """The relay calls this run depends on, with a throwaway key and about 300 bytes: a signed NAMED PUT under
    miners/<own address>/srnet/<run>/, the binding read back with its owner, a rebind (the 409 path), a blob PUT (unnamed,
    attributed to the key's eph/ namespace) / HEAD / GET with a hash check, a refusal of ANOTHER key's write to the
    owned name, and (with --store-id) an owner delete. One informational step: can another key take an UNCLAIMED name
    under this key's prefix (squatting: liveness only, readers check the owner)? Prints one line per step."""
    from sr_net import relay as R
    acct = test_account(a.run_tag, a.test_key or "probe")
    relay = make_relay(a.relay, a)
    st = R.Store(relay, acct, a.run_tag)
    st.recheck_s = 0.0
    ok = True

    def step(name, fn):
        nonlocal ok
        try:
            res = fn()
            good = bool(res)
        except Exception as e:                                      # noqa: BLE001
            res, good = repr(e)[:160], False
        ok = ok and good
        _say("PROBE %-26s %s %s" % (name, "ok" if good else "FAIL", "" if good is True or res is True else res))

    step("health", lambda: relay.health().get("admission") == "open" and relay.health())
    step("named put", lambda: st.put_doc("probe", 1, {"n": 1, "t": int(time.time())}))
    step("name read back + owner", lambda: (st.get_doc(st.me, "probe", 1) or {}).get("n") == 1)
    step("rebind", lambda: st.put_doc("probe", 1, {"n": 2}) and (st.get_doc(st.me, "probe", 1) or {}).get("n") == 2)
    blob = ("sr-net probe %d" % int(time.time())).encode()
    sha_parts = {}
    step("blob put", lambda: sha_parts.setdefault("x", st.put_blob(blob)))
    step("blob head", lambda: relay.has(sha_parts["x"][0]))
    step("blob get + hash", lambda: st.get_blob(*sha_parts["x"]) == blob)
    other = test_account(a.run_tag, "probe-other")

    def foreign(r):
        try:
            relay.put(other, b'{"n":0}', name=R.doc_name(st.me, a.run_tag, "probe", r))
        except R.Refused:
            return True
        return False
    step("other key on owned name refused", lambda: foreign(1) and (st.get_doc(st.me, "probe", 1) or {}).get("n") == 2)
    try:                                                            # informational, never part of GO / NO-GO
        sq = foreign(2)
        _say("PROBE %-26s %s" % ("unclaimed name, other key", "refused (the relay binds miners/<address>/ to its key)"
                                 if sq else "ACCEPTED (first-writer rule only: a third party could squat a name; "
                                            "readers ignore it, the owner's write would be refused)"))
    except Exception as e:                                          # noqa: BLE001
        _say("PROBE %-26s unknown %r" % ("unclaimed name, other key", repr(e)[:120]))
    if a.store_id:
        step("owner delete", lambda: relay.delete(acct, R.doc_name(st.me, a.run_tag, "probe", 1))
             and st.get_doc(st.me, "probe", 1) is None)
    _say("SR_NET_PROBE %s names %s blobs %s" % ("GO" if ok else "NO-GO", R.doc_prefix(st.me, a.run_tag),
                                                R.ns_of(st.me, a.run_tag)))
    return 0 if ok else 1


def cmd_declare(a):
    """ONLY if the owner put a CURRENT operator token into SR_NET_OPERATOR_TOKEN himself: declare a shorter TTL for the
    eph namespaces of the given test-key labels. Those namespaces hold the run's BLOB parts (leaves, states, theta:
    all the big bytes), so they are reaped hours, not 48 h, after their last PUT. The small named documents live under
    miners/<address>/srnet/<run>/ and are not affected (their owner deletes them, or they stay).
    The token is never printed or stored. Without it: refuse (the default 48 h TTL applies)."""
    import urllib.request
    from sr_net import relay as R
    tok = os.environ.get("SR_NET_OPERATOR_TOKEN", "")
    if not tok:
        _say("REFUSED: no owner-provided SR_NET_OPERATOR_TOKEN in the environment")
        return 2
    body = json.dumps({"ttl_s": int(a.ttl_hours * 3600), "keep_steps": 30, "auto_release": False},
                      sort_keys=True).encode("ascii")
    sha = hashlib.sha256(body).hexdigest()
    for lab in a.labels:
        name = R.ns_of(test_account(a.run_tag, lab).address, a.run_tag) + "/.retention"
        req = urllib.request.Request(a.relay.rstrip("/") + "/o/" + sha, data=body, method="PUT")
        req.add_header("Content-Type", "application/octet-stream")
        req.add_header("X-Name", name)
        req.add_header("X-Auth", tok)
        with urllib.request.urlopen(req, timeout=120) as r:
            r.read()
        _say("declared %s ttl %.1f h" % (name, a.ttl_hours))
    _say("SR_NET_DECLARE OK")
    return 0


def cmd_selftest(_a):
    from neura_l1 import shared_round_selftest as ST
    return ST.main([]) if hasattr(ST, "main") else (0 if ST.run_selftest()[0] else 1)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("selftest")
    g = sub.add_parser("genesis")
    g.add_argument("--out", required=True)
    g.add_argument("--campaign", required=True)
    g.add_argument("--run-tag", required=True)
    g.add_argument("--miners", required=True, help="label=box,... e.g. miner-5090=5090,miner-4060=4060")
    g.add_argument("--validators", type=int, default=3)
    g.add_argument("--min-final", type=int, default=3)
    g.add_argument("--theta0", help="theta_0 as an npz of p0000.. fp32 arrays (R18: setup/theta_0001.npz)")
    g.add_argument("--setup-json", help="a file with fingerprints.<box>.raw (R18: setup/SETUP.json)")
    g.add_argument("--recipe-json", help="the training recipe (default: the PUBLIC recipe, sr_seat.PUBLIC_RECIPE, the "
                   "one `sr_seat.py recipe` writes)")
    g.add_argument("--fixture", action="store_true", help="numpy fixture campaign (CPU dry run / tests)")
    g.add_argument("--k", type=int, default=1)
    g.add_argument("--h-steps", type=int, default=25)
    g.add_argument("--d-commit", type=int, default=6 * 3600)
    g.add_argument("--d-close", type=int, default=7 * 3600)
    g.add_argument("--grace", type=int, default=300)
    g.add_argument("--close-wait", type=int, default=600)
    g.add_argument("--tau-hist", default="", help="enable the tau-floor rule with alpha = AN/AD (e.g. 3/4); "
                                                   "absent = off, the manifest is byte-identical to before")
    g.add_argument("--closer-handover", default="", help="HANDOVER_S,OPEN_TIMEOUT_S: rotating closer hand-over "
                                                         "(all-in-one node); absent = off, manifest unchanged")
    g.add_argument("--bind-nodes", action="store_true", help="validator-i and the i-th --miners label are ONE node "
                                                              "(self-vote exclusion); absent = off")
    g.add_argument("--bind", default="", help="VALIDATOR_INDEX=LABEL,...: bind only these validators to a miner (one "
                   "all-in-one node each); every other validator is a validator-only node. Exclusive with --bind-nodes")
    g.add_argument("--revote-view", type=int, default=0, help="VIEW_S: re-vote rule (b) with this view length "
                   "(needs --closer-handover; VIEW_S >= close-wait + handover_s); 0 / absent = off, manifest unchanged")
    for name in ("miner", "validator"):
        n = sub.add_parser(name)
        n.add_argument("--manifest", required=True)
        n.add_argument("--manifest-sha", required=True)
        n.add_argument("--test-key")
        n.add_argument("--key-file")
        n.add_argument("--workdir", required=True)
        n.add_argument("--relay", required=True)
        n.add_argument("--store-id", default="")
        n.add_argument("--keep-free-gib", default="8")
        n.add_argument("--theta0")
        n.add_argument("--fixture-theta", action="store_true")
        n.add_argument("--poll", default="20")
        n.add_argument("--max-round", type=int, default=0)
        n.add_argument("--stop-file")
        if name == "miner":
            n.add_argument("--trainer", choices=("gpu", "fixture"), default="gpu")
            n.add_argument("--box", required=True, choices=("5090", "4060"))
            n.add_argument("--python")
            n.add_argument("--seat-entry")
            n.add_argument("--busy-pattern", action="append")
            n.add_argument("--busy-wait", type=float, default=1800.0)
            n.add_argument("--gpu-lease", default="", help="all-in-one node: lease dir shared with the GPU validator")
            n.add_argument("--owner-share-seat-gib", type=float, default=0.0, help="all-in-one node: before each seat, "
                           "wait until card used + this card-level seat footprint keeps the owner's 8 GiB (>= 9 GiB "
                           "cards); 0 = off")
    p = sub.add_parser("precheck")
    p.add_argument("--manifest", required=True)
    p.add_argument("--relay", required=True)
    p.add_argument("--rounds", type=int, required=True)
    p.add_argument("--keep-free-gib", default="8")
    p.add_argument("--store-ceiling-gib", default="12", help="the relay's CONTENT_DISK_CEILING_GB (stored bytes + "
                   "this run must fit under it); 0 = skip")
    p.add_argument("--store-id", default="")
    pb = sub.add_parser("probe")
    pb.add_argument("--relay", required=True)
    pb.add_argument("--run-tag", required=True)
    pb.add_argument("--test-key", default="probe")
    pb.add_argument("--store-id", default="")
    pb.add_argument("--keep-free-gib", default="8")
    dc = sub.add_parser("declare")
    dc.add_argument("--relay", required=True)
    dc.add_argument("--run-tag", required=True)
    dc.add_argument("--ttl-hours", type=float, default=6.0)
    dc.add_argument("labels", nargs="+")
    s = sub.add_parser("status")
    s.add_argument("--workdir", required=True)
    v = sub.add_parser("verdict")
    v.add_argument("--rounds", type=int, required=True)
    v.add_argument("--min-commits", type=int, default=0)
    v.add_argument("workdirs", nargs="+")
    a = ap.parse_args(argv)
    if a.cmd != "selftest" and os.environ.get("NEURAHASH_SHARED_ROUND", "").strip().lower() != "shadow" \
            and a.cmd not in ("status", "verdict"):
        _say("REFUSED: sr_miner is test-only and DEFAULT OFF: set NEURAHASH_SHARED_ROUND=shadow")
        return 2
    return {"selftest": cmd_selftest, "genesis": cmd_genesis, "miner": cmd_miner, "validator": cmd_validator,
            "precheck": cmd_precheck, "status": cmd_status, "verdict": cmd_verdict, "probe": cmd_probe,
            "declare": cmd_declare}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
