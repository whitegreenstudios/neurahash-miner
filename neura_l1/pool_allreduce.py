"""
neura_l1/pool_allreduce.py — B12-7: hierarchical / gossip TREE all-reduce of the round trunk-average,
audit-first. The increment that lets the pool's aggregation scale past a single coordinator's NIC.

WHY THIS EXISTS
Today one elected proposer collects EVERY worker's trunk delta and averages them centrally
(pool_sequencer.cpu_trunk_average). That star topology is the scaling wall: with N workers the proposer
fans the model out to all N and funnels all N deltas back through one machine each round — a single NIC +
a single-threaded reduce. It caps a pool at tens-to-low-hundreds of workers regardless of how big the box
is. To reach thousands the reduction must be DISTRIBUTED across the fleet: workers form beacon-derived
SEGMENTS, each segment aggregates its own members into a partial, and partials combine up a tree — so no
single node ever sees all the raw deltas, and the per-node fan-in is bounded by the tree `fanout`, not N.

THE TRUST PROBLEM A TREE INTRODUCES (and how this solves it)
A decentralized tree means the final average is assembled by many semi-trusted sub-aggregators, over a
tree whose SHAPE could be adversarially chosen. Two design choices keep it trustless-by-construction:

  1. COUNT-WEIGHTED partials. A tree mean must carry (sum, count) pairs and divide ONCE at the root
     (total_sum / total_count). A naive average-of-averages is WRONG for unequal segments; this is the
     classic hierarchical-reduce bug, so we never form a mean until the root.

  2. SHAPE-INVARIANT INTEGER accumulation (the load-bearing one). Float addition is non-associative, so a
     float tree-sum is NOT bit-identical to the flat sum and DIFFERS with the tree shape — i.e. an
     adversary who picks the grouping could perturb the result, and two honest nodes with different trees
     would disagree. We fix the deltas to int64 at a fixed scale and sum as EXACT integers: integer
     addition is associative, so the integer total is bit-identical for EVERY tree shape and every node.
     The reduction result is then independent of who-aggregated-whom — exactly the property that makes a
     decentralized, adversarially-shaped tree safe to verify. (This is the same float-non-associativity
     that makes the MoE expert GEMM batch-composition-sensitive; integers are the deterministic answer.)

Each sub-aggregator SIGNS its (beacon, segment_id, partial-hash, count) so any auditor can replay the
tree from the leaves, recompute every partial, re-recover every signer, and confirm the root — no node is
trusted, every node reaches the identical verdict (mirrors pool_sequencer.verify_commitment_chain).

AUDIT-FIRST SCOPE (honest): this is the LIBRARY + a standalone auditor + a flat-vs-tree equality shadow.
It does NOT yet drive the live round — the elected proposer still does the central average, and the caller
records whether the tree WOULD have produced the same answer (NEURAHASH_TREE_ALLREDUCE=off|audit|enforce,
default off). Actually routing real deltas over the gossip mesh in segments is the cross-machine-gated
follow-up (rides on B12-5/B12-6 + the #45 soak). Pure: stdlib + numpy + neura_l1.signing/pool_sequencer.
"""
import hashlib
import json

import numpy as np

# PUBLIC MINER (3.10.0): the private copy imports pool_sequencer.cpu_trunk_average here (the flat reference this tree
# must reproduce) but never calls it; the public pool_sequencer imports the private neura_l1.pouw_gate at load, so the
# unused import is left out. Nothing in this module changes.

# Default fixed-point scale: deltas are O(1) or smaller, so 2**20 (~1.05e6) gives ~1e-6 resolution while a
# sum of thousands of terms stays far under int64's ~9.2e18 ceiling. A power of two so x*scale is exact.
DEFAULT_SCALE = 1 << 20
DEFAULT_FANOUT = 8


# ======================================================================================================
# Beacon-derived tree: every node derives the IDENTICAL segmentation from the round beacon, so no
# aggregator can choose its own members and the assignment is unpredictable before the beacon is fixed.
# ======================================================================================================
def _addr_rank(beacon, addr):
    """Ungrindable per-(beacon, addr) sort key. The beacon is fixed before the round runs (prev-commit
    semantics, like the election), so a worker cannot pick an address to land in a chosen segment."""
    return hashlib.sha256(f"{beacon}|{addr}".encode()).hexdigest()


def build_aggregation_tree(addrs, beacon, *, fanout=DEFAULT_FANOUT):
    """Deterministically partition `addrs` into leaf SEGMENTS and the parent levels above them, all derived
    from `beacon`. Returns {"leaves": [[addr,...], ...], "levels": [[seg_id,...], ...], "fanout": k}.
    Leaves are beacon-shuffled then chunked into groups of <= fanout; each higher level groups the level
    below by fanout until a single root remains. Publicly recomputable: any node with the same roster +
    beacon builds the byte-identical tree (segment ids are their leaf index, stable under the sort)."""
    fanout = max(2, int(fanout))
    ordered = sorted({str(a) for a in addrs}, key=lambda a: _addr_rank(beacon, a))
    leaves = [ordered[i:i + fanout] for i in range(0, len(ordered), fanout)] or [[]]
    levels = [list(range(len(leaves)))]                       # level 0 = the leaf segment ids
    while len(levels[-1]) > 1:
        below = levels[-1]
        levels.append([below[i] for i in range(0, len(below), fanout)])  # representative id per group
    return {"leaves": leaves, "levels": levels, "fanout": fanout}


# ======================================================================================================
# Quantization (the shape-invariant integer core) + count-weighted partials.
# ======================================================================================================
def quantize(arr, scale=DEFAULT_SCALE):
    """Fix a float array to int64 at `scale` (round-half-to-even, numpy's deterministic default). The
    inverse of `dequantize`. Integer sums of these are EXACT and associative -> tree-shape-invariant."""
    return np.round(np.asarray(arr, dtype=np.float64) * float(scale)).astype(np.int64)


def dequantize(iarr, count=1, scale=DEFAULT_SCALE):
    """Recover a float array (and optionally divide by `count` to form the mean) from int64 fixed-point."""
    return np.asarray(iarr, dtype=np.float64) / (float(scale) * float(count))


def segment_partial(good_deltas, addrs, trunk_keys, *, scale=DEFAULT_SCALE):
    """One leaf segment's contribution: the EXACT integer sum of its members' quantized trunk deltas, per
    key, plus the member count. Summed in canonical (sorted-address) order; integer addition makes the
    order irrelevant to the result, but a fixed order keeps the partial bytes byte-identical for hashing.
    Returns ({k: int64 ndarray}, count). A member missing a key contributes nothing for that key (its
    absence is reflected only in `count`, which the root divides by — so a sparse key is not over-counted
    here; callers requiring dense keys should pre-validate)."""
    addrs = sorted(str(a) for a in addrs)
    out, count = {}, len(addrs)
    for k in trunk_keys:
        acc = None
        for a in addrs:
            td = good_deltas[a].get("trunk_delta", {})
            if k not in td:
                continue
            iq = quantize(td[k], scale)
            acc = iq if acc is None else acc + iq
        out[k] = acc if acc is not None else np.zeros((), dtype=np.int64)
    return out, count


def combine_partials(partials):
    """Combine an iterable of (int-sum dict, count) partials into one (int-sum dict, total_count). Pure
    integer addition over the union of keys -> associative, so combining in any tree order yields the
    bit-identical total. Canonical key order keeps the combined bytes stable for hashing/signing."""
    partials = list(partials)
    keys = sorted({k for sums, _ in partials for k in sums})
    total = {}
    for k in keys:
        acc = None
        for sums, _ in partials:
            if k not in sums:
                continue
            v = np.asarray(sums[k], dtype=np.int64)
            acc = v if acc is None else acc + v
        total[k] = acc if acc is not None else np.zeros((), dtype=np.int64)
    return total, sum(c for _, c in partials)


def tree_all_reduce(good_deltas, trunk_keys, beacon, *, fanout=DEFAULT_FANOUT, scale=DEFAULT_SCALE):
    """Full hierarchical reduction: build the beacon tree, compute each leaf `segment_partial`, combine all
    partials (integer, shape-invariant), and divide once at the root -> {k: mean float ndarray}. Returns
    (mean, detail) where detail carries the tree, the per-leaf (int-sum, count) partials, total_count, and
    the integer root sum (for committing/auditing). The mean equals the flat count-weighted mean to within
    the quantization step (1/scale); the INTEGER root is exact and identical for any fanout/tree shape."""
    trunk_keys = list(trunk_keys)
    tree = build_aggregation_tree(good_deltas.keys(), beacon, fanout=fanout)
    leaf_partials = [segment_partial(good_deltas, seg, trunk_keys, scale=scale) for seg in tree["leaves"]]
    root_sum, total = combine_partials(leaf_partials)
    mean = {k: dequantize(root_sum.get(k, np.zeros((), dtype=np.int64)), max(1, total), scale)
            for k in trunk_keys}
    return mean, {"tree": tree, "leaf_partials": leaf_partials, "total_count": total,
                  "root_sum": root_sum, "scale": int(scale)}


# ======================================================================================================
# Flat-vs-tree equality (the audit shadow) + int shape-invariance check.
# ======================================================================================================
def tree_matches_flat(tree_mean, flat_mean, *, atol=None, scale=DEFAULT_SCALE):
    """True iff the decentralized tree mean reproduces the central flat average within the quantization
    tolerance. `flat_mean` is pool_sequencer.cpu_trunk_average (float np.mean). Default tolerance is a few
    quantization steps (the only legitimate gap, since the tree sums fixed-point and the flat sums float).
    A larger discrepancy means the tree did NOT faithfully reproduce the average -> do not enforce."""
    atol = (8.0 / float(scale)) if atol is None else float(atol)
    keys = set(tree_mean) & set(flat_mean)
    if set(tree_mean) != set(flat_mean):
        return False
    return all(np.allclose(np.asarray(tree_mean[k]), np.asarray(flat_mean[k]), atol=atol, rtol=0.0)
               for k in keys)


def int_root_is_shape_invariant(good_deltas, trunk_keys, beacon, *, scale=DEFAULT_SCALE,
                                fanouts=(2, 3, 8, 1000)):
    """The trustless guarantee, machine-checked: the INTEGER root sum is bit-identical across every tree
    `fanout` (= every possible aggregation shape, from a deep binary tree to a single flat segment). If
    this holds, a decentralized tree cannot change the result no matter how an adversary groups it. Returns
    True iff all fanouts produce the byte-identical per-key int64 root."""
    roots = []
    for f in fanouts:
        _, detail = tree_all_reduce(good_deltas, trunk_keys, beacon, fanout=f, scale=scale)
        roots.append(detail["root_sum"])
    base = roots[0]
    return all(set(r) == set(base) and all(np.array_equal(r[k], base[k]) for k in base) for r in roots)


# ======================================================================================================
# Signed segment commitments + the standalone trustless tree auditor.
# ======================================================================================================
def _partial_hash(int_sum, trunk_keys):
    """Deterministic hash binding a partial's EXACT integer content: sha256 over sorted
    'key:shape:rawbytes'. Two aggregators that summed the same members get the identical hash; one that
    fudged a value gets a different hash, so the signed commitment pins the real partial."""
    h = hashlib.sha256()
    for k in sorted(trunk_keys):
        v = np.asarray(int_sum.get(k, np.zeros((), dtype=np.int64)), dtype=np.int64)
        h.update(f"{k}:{tuple(v.shape)}:".encode())
        h.update(v.tobytes())
    return h.hexdigest()


def sign_segment_commitment(account, *, beacon, segment_id, int_sum, count, trunk_keys):
    """A sub-aggregator SIGNS its leaf partial: the canonical bytes bind (beacon, segment_id, partial-hash,
    count) so the signature is non-replayable across rounds (fresh beacon) and across segments, and pins
    the exact integer partial. Reuses the chain's secp256k1 sign_bytes. Returns a JSON-safe envelope; the
    self-declared signer is NOT trusted — the auditor re-recovers it."""
    from neura_l1.signing import sign_bytes
    payload = {"beacon": str(beacon), "segment_id": int(segment_id),
               "partial_hash": _partial_hash(int_sum, trunk_keys), "count": int(count)}
    data = json.dumps(payload, sort_keys=True).encode()
    return {"payload": payload, "signer": account.address, "sig": sign_bytes(account, data)}


def aggregation_root(segment_commitments):
    """Deterministic root over the round's committed segment partials = sha256 of the sorted
    'segment_id=partial_hash' entries. Binds EXACTLY which segments (and which partial each committed) the
    round aggregated, so a silently dropped or swapped segment is detectable. Order-independent."""
    items = "|".join(f"{c['payload']['segment_id']}={c['payload']['partial_hash']}"
                     for c in sorted(segment_commitments, key=lambda c: int(c["payload"]["segment_id"])))
    return hashlib.sha256(items.encode()).hexdigest()


def tree_allreduce_record(round_id, mode, beacon, *, n_segments, total_count, root_hash,
                          tree_matches_flat, int_shape_invariant):
    """Governance record for the tree-allreduce shadow: the segmentation size, the committed aggregation
    root, and the two audit verdicts (did the tree reproduce the flat average; is the integer root
    shape-invariant). Audit-only — logged, never enforced, until the cross-machine soak (#45)."""
    return {"type": "tree_allreduce", "round": int(round_id), "mode": str(mode), "beacon": str(beacon),
            "n_segments": int(n_segments), "total_count": int(total_count), "root_hash": str(root_hash),
            "tree_matches_flat": bool(tree_matches_flat), "int_shape_invariant": bool(int_shape_invariant)}


def verify_aggregation_tree(segment_commitments, *, beacon, expected_root=None, good_deltas=None,
                            trunk_keys=None, scale=DEFAULT_SCALE, fanout=DEFAULT_FANOUT,
                            expected_signers=None):
    """STANDALONE TRUSTLESS AUDITOR for one round's tree aggregation. With NO trust in any aggregator:
      (1) every segment commitment's signature re-recovers to a signer (and, if `expected_signers` maps
          segment_id->address, to that registered key) — a tampered payload recovers a different address;
      (2) no two commitments claim the same segment_id (a duplicate segment is a double-count attack);
      (3) if `good_deltas`+`trunk_keys` are supplied (the leaf data, content-addressed via DA), each
          committed `partial_hash` is RECOMPUTED from the real member deltas and must match — this is what
          catches a sub-aggregator that signed a fudged partial; without the leaf data the auditor still
          checks (1),(2),(4) but cannot re-derive the leaves (an honest limit, like verify_commitment_chain);
      (4) the recomputed `aggregation_root` equals `expected_root` (if given) — a dropped/swapped segment
          shifts the root.
    Returns (ok, report). Any node holding the signed commitments reaches the identical verdict.
    `fanout` MUST be the round's published fanout (a protocol parameter): the auditor rebuilds the beacon
    tree with it to derive each segment's membership, so a wrong fanout would mis-map leaves — it is an
    explicit input, never assumed. Membership is only rebuilt when `good_deltas` is supplied."""
    from neura_l1.signing import recover_bytes
    report = {"n": len(segment_commitments), "sig_failures": [], "wrong_signer": [],
              "duplicate_segments": [], "partial_mismatches": [], "root_ok": None}
    seen = set()

    tree = build_aggregation_tree(good_deltas.keys(), beacon, fanout=fanout) \
        if good_deltas is not None else None

    for c in segment_commitments:
        seg = int(c["payload"]["segment_id"])
        data = json.dumps(c["payload"], sort_keys=True).encode()
        try:
            who = recover_bytes(data, c["sig"])
        except Exception:
            report["sig_failures"].append(seg)
            continue
        if expected_signers is not None:
            exp = expected_signers.get(seg)
            if exp is not None and who.lower() != str(exp).lower():
                report["wrong_signer"].append(seg)
        if seg in seen:
            report["duplicate_segments"].append(seg)
            continue
        seen.add(seg)
        if tree is not None and trunk_keys is not None:
            members = tree["leaves"][seg] if 0 <= seg < len(tree["leaves"]) else []
            real_sum, real_count = segment_partial(good_deltas, members, trunk_keys, scale=scale)
            if (_partial_hash(real_sum, trunk_keys) != c["payload"]["partial_hash"]
                    or int(real_count) != int(c["payload"]["count"])):
                report["partial_mismatches"].append(seg)

    if expected_root is not None:
        report["root_ok"] = (aggregation_root(segment_commitments) == expected_root)

    report["ok"] = not (report["sig_failures"] or report["wrong_signer"] or report["duplicate_segments"]
                        or report["partial_mismatches"] or report["root_ok"] is False)
    return report["ok"], report
