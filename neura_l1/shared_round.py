"""neura_l1.shared_round -- the SHARED-UPDATE round protocol, first buildable slice (CPU-only, DEFAULT OFF).

Design: docs/research/SHARED_UPDATE_LANE_DESIGN_2026-11-29.md sec. 1 (round protocol P0-P8), sec. 2 (trust), sec. 4
(rewards), sec. 7 (this slice) and its "Review corrections 2026-11-29" (which override earlier text).

WHAT IT REPLACES. The per-delta lane's trusted coordinator judged one delta per event. Here K <= K_MAX contributors each
train H inner steps from the SAME theta_r and upload one pseudo-gradient Delta_k = theta_r - theta_k (the research
runner's sign: dl_outer "theta_0' = theta_0 - acc", scratchpad/n3c1fo_2026-10-23/glm47_h1x_chain.py ~:11094). The
coordinator's jobs move to code anyone can recompute:
  * combining work  -> a deterministic INTEGER sum (shape-invariant, neura_l1.pool_allreduce), published by a closer;
  * honesty         -> every seat has ONE replica (R = 2) that recomputes it. EXACT tier (holder and replica in the
                       same DETERMINISM CLASS): leaf and after-state must be BIT-IDENTICAL; SCREEN tier (no in-class
                       replica exists): the leaf must sit inside a tolerance band of the replica
                       (neura_l1.shared_round_verify.band_check), a gross-error screen only (see below);
  * quality         -> the full-model ARC canary: no canary PASS = no merge and no vesting (payable(), merge_allowed());
  * payouts         -> integer share lines summing exactly to the round reward, behind one Merkle share_root that a
                       later slice carries in a glm_lane_step finalized by strict stake majority with >= 3 validators
                       (glm_lane_step.LANE_MIN_VALIDATORS).

DETERMINISM. Everything that decides money or the model is integer arithmetic, or IEEE-754 elementwise float64 with
no reductions (bit-identical on every IEEE platform). Reductions (sums, dot products, norms) are exact integers.

FIXED-POINT BOUNDS (design sec. 1.4 + review correction 6). Leaves are fixed to int64 at 2^-scale_exp (default 2^-40)
and clamped per element to 2^-elem_clip_exp (default 2^-3), i.e. |leaf| <= 2^37. With K <= K_MAX = 8 and NO row
weights, |sum| <= 2^40, far below int64 and below 2^53. validate_header refuses any parameter set whose K * clip could
reach 2^53, or whose per-element bound exceeds 2^37 (dot_exact's limit).

TRUST LAYER (security review rounds 1 and 2, 2026-11-29, docs/research/SHARED_ROUND_SLICE1_SECURITY_2026-11-29.md):
  * OBJECT IDS are the hash of the canonical signed BODY only (the body names its signer). A signed object must have
    exactly the protocol's keys and a CANONICAL signature (130 lower-case hex, no 0x, low s, v in {27, 28}); any other
    encoding of the same body is not a different object. Two different bodies from one signer for one seat =
    equivocation; identical bodies are one commit.
  * commits are H(leaf_sha | signer | salt) and reveals are signed objects opening them; a commit is on time iff
    receipted by D1, a reveal iff receipted in (D1, D3] and not by a quorum at or before D1. A replica therefore never
    sees the bytes it recomputes before its own commit is fixed, so a bit-identical replica leaf is a PASS.
  * arrival and AVAILABILITY are proven by signed RECEIPTS of the header's validator set, strict majority
    floor(n/2)+1 (a protocol constant): commits, reveals, LEAF BYTES (kind "leaf") and START-STATE BYTES (kind "blob").
    A reveal whose leaf bytes lack a receipt quorum is refused (leaf_unavailable, a fault on its signer); the round
    never stalls on a participant's missing bytes. The receipt set is FROZEN in the close body (receipt_ids,
    receipt_root): receipts with t > D3 + receipt_grace are refused, rederive re-derives from exactly that set.
  * every leaf must match the header's param_spec (names, shapes, bf16) EXACTLY;
  * START STATE IS BOUND: a seat holder's round-r start state must equal the state_after it committed in its previous
    round (the ledger in the previous round's RECORD); a miner's first state is the header's documented fresh init
    (t = 0, m = v = 0). A non-init state's bytes must be receipted by D1 and must parse, match the param_spec, be finite
    with v >= 0, and carry exactly the ledger's step count t. An unbound or invalid start state drops that candidate
    with a fault.
  * each seat's HOLDER is fixed at D1 from commits: the contributor if its commit is valid and bound, else the
    best-ranked such spare. The holder's leaf is compared ONLY with the seat's assigned replica, which must have
    recomputed from the holder's bound start state; never spare vs spare. A replica that does not deliver such a
    comparable leaf gets a replica_fault and no pay; the seat is dropped without a fault on the holder.
  * the beacon and the miner set come from the round's EXTERNAL ANCHOR (round 4, below); the previous record's hash is
    the header's beacon_ref (the chain link only).
  * payouts take only a sealed `Verified` object that shared_round_verify.rederive returns.

CHAIN LAYER (security review round 3, 2026-11-29): nobody who writes headers or records chooses anything.
  * A GENESIS CONFIG (theta_0, first registry, every round parameter: validators, k, band, clip_beta, outer_lr,
    q_min, deadlines, receipt_grace, epoch_beacon) is pinned by hash; every record carries params_sha and
    theta_next_root. A header is DERIVED from the previous record and the round's anchor (make_header(prev, params,
    anchor)): theta_root = prev.theta_next_root, params must hash to prev.params_sha, beacon from the anchor's
    randomness, closer of record from the beacon; the header must be signed by that closer. Parameters change only
    through a new genesis config.
  * The band has exactly its four keys, each range-checked (c_min >= 0.9: an opposite-direction replica never passes).
  * Addresses have ONE canonical form (lower-case 0x + 40 hex) everywhere: registry, ledger, commit/reveal signers,
    ranks, payouts; invalid or duplicate-after-normalisation entries are refused.
  * A VOID close is a re-derivable body too; it states its reason, its record keeps the ledger and the model and
    counts voids, so withholding cannot freeze a round (the next round's roles come from the next anchor).
  * Each replica commits its OWN after-state; the holder's after-state enters the ledger only if it is published,
    carries t + H and passes the after-state band against the replica's; only seat holders update the ledger.
    A replica names the holder it recomputed for (for_holder): if that miner disqualified itself, the seat is dropped
    as holder_ineligible with no replica fault. A holder may always declare the fresh init (rejoin; ledger reset).
  * Verified re-hashes its bytes in every consumer; it and the flag gate are in-process conveniences, NOT trust
    boundaries (validators re-derive). shared_round_verify.close_omits_receipt is ADVISORY evidence only.

ANCHOR LAYER (security review round 4, 2026-11-29): the round derives NO randomness and NO registry from data its own
participants control.
  * Round r's EXTERNAL ANCHOR {campaign, r, lane_step_sha, randomness, registry_sha, registry} (make_anchor) is, in
    slice 2, a neura_l1 lane step finalized AFTER the lane step that finalized round r-1's record: its randomness
    feeds the beacon (derive_beacon), its finalized registration set is the miner set (round_miners: validator keys
    excluded). The header binds anchor_sha, lane_step_sha and the randomness; close_round, rederive, next_record and
    check_chain check the binding. StubAnchor simulates the lane in tests.
  * An anchor registry below 2K + n_agg is a documented NO-ROUND (noround_record), never a brick.
  * The receipt set is CANONICAL and BOUNDED (canonical_receipts): only receipts for objects the record references,
    one per (validator, kind, obj) at its earliest t, only for objects a validator quorum receipted. Junk receipts are
    inert. canonical_close prefers a larger receipt set only if it changes the OUTCOME (no flag for outcome-equal
    closes); close_wrongly_void refutes a void with quorum receipts (advisory).
  * FAULTS_ARE_SHADOW_ONLY: every fault is evidence; nothing in this slice maps a fault to a penalty.

DETERMINISM CLASSES (2026-11-30, experiment E0: a GLM seat recomputes BIT-EXACTLY on the same GPU, but 5090 vs 4060
drift: leaf cosine 0.994, rel L2 10.9 %, optimizer state unusable per element; docs/research/
RESULTS_E0_CROSS_GPU_RECOMPUTE_BAND_2026-11-29.md):
  * every miner registers a det_class = sha of a canonical fingerprint (DET_FINGERPRINT_KEYS: GPU model, ML framework build,
    GPU compute toolkit and DNN-library builds, driver major, runner sha, determinism flags incl. the bf16 reduced-precision reduction flag),
    carried in the anchor (classes), the header (det_classes) and every commit (det_class: must equal the registry's,
    else refused). A miner without a declared class is its own singleton class (undeclared_class).
  * REVIEW FIXES (2026-11-30, security doc "Determinism classes - review fixes"): det_class is self-declared, so an
    in-class pair alone proves nothing (a Sybil pair certifies itself). Now:
    - registry entries carry {addr, det_class, operator_id, stake} (anchor operators / stakes; header the same);
      a class is EXACT-ELIGIBLE only with >= min_class_operators distinct staked operators in the round;
    - checkers are drawn beacon-UNIFORMLY (never best-ranked) and never share the holder's operator: in-class replica
      (another operator), cross-class SCREENER (another class, another operator), optional in-class AUDITOR (a third
      operator); contributor seats are capped per class (max_seats_per_class) and per operator (1);
    - EXACT seat: included iff the in-class pair is bit-equal (leaf + after-state sha); ANY mismatch drops it with
      seat_mismatch EVIDENCE (the auditor only attributes which of three disagrees; it never includes or faults);
      it is VERIFIED iff the screener ALSO passes the E0 band and the start lineage is verified;
    - SCREEN seat (non-eligible class, or no in-class partner): E0 band vs a cross-class replica; always UNVERIFIED;
    - LINEAGE: unverified is sticky: an update from an unverified start stays unverified (lineage_verified); a miner
      rejoins verified only from the fresh init. share_lines pays an unverified seat's CONTRIBUTOR at
      screen_weight_ppm (replicas, screeners in full, a matching auditor auditor_weight); payable / merge_allowed read
      the lineage (lines and canary verdicts cannot claim verified for an unverified seat);
    - a round with no exact seat fills screen seats up to K (max_screen_seats bounds screen seats only when exact
      seats exist); seat_feasibility / make_config(anchor=...) refuse a fleet that cannot reach the quorum;
    - fingerprints are canonical (closed keys, fixed GPU vocabulary, integer driver major, allowed flags only) and the
      anchor carries each declared class's fingerprint, so class ids are recomputable.
  * the per-element after-state band is RETIRED: an after-state enters the ledger by sha equality (exact tier) or as
    the holder's self-chained state marked UNVERIFIED in the record (screen tier); state_band_ok is kept unused.
  * standing assumptions (security doc): exact checking is only as strong as Sybil resistance, which needs STAKED,
    DISTINCT operators (slice 2, neura_l1 earned NRH-t). The test stub makes every address its own operator, so until
    slice 2 every seat is effectively screen-tier and every fault is shadow evidence. Exactness across DIFFERENT PCs of
    one class is UNPROVEN (X2).

NOT IN THIS SLICE: networking, GPU training, the lane-step transaction, slashing execution, receipt/verdict
signature aggregation on chain, receipt anchoring against validator back-dating (so omitted-receipt evidence is
advisory), the challenge window that adjudicates close equivocation, the real lane anchor (slice 2 replaces
StubAnchor), the closer-timeout fallback (liveness, slice 2: see close_round), class exactness across different PCs (X2).

SHARED_ROUND_MODE = "off" (default) | "shadow", from env NEURAHASH_SHARED_ROUND, read at CALL time: EVERY public
function of this module (and of shared_round_verify) raises SharedRoundOff while the flag is off (enforced by a
wrapper installed at the end of the module). No live coordinator or contributor imports this module.
"""
from __future__ import annotations

import functools
import hashlib
import inspect
import json
import math
import os
import re

import numpy as np

from . import pool_allreduce as PA

MODE_ENV = "NEURAHASH_SHARED_ROUND"
MODES = ("off", "shadow")


def mode(environ=None):
    v = str((os.environ if environ is None else environ).get(MODE_ENV, "")).strip().lower()
    return v if v in MODES else "off"


SHARED_ROUND_MODE = mode()

VERSION_TAG = "nrh-shared-round/7"
RECORD_TAG = "nrh-shared-round-record/4"
CONFIG_TAG = "nrh-shared-round-config/1"
PARAMS_TAG = "nrh-shared-round-params/4"
ANCHOR_TAG = "nrh-shared-round-anchor/3"
DET_CLASS_TAG = "nrh-det-class/2"
UNDECLARED_CLASS_TAG = "nrh-det-class-undeclared/1"
ROLE_TAG = "nrh-shared-round-roles/1"
ROW_TAG = "nrh-shared-round-rows/1"
DRAW_TAG = "nrh-shared-round-draw/1"
HEADER_DOMAIN = "shared-round-header"
COMMIT_DOMAIN = "shared-round-commit"
PARTIAL_DOMAIN = "shared-round-partial"
REVEAL_DOMAIN = "shared-round-reveal"
RECEIPT_DOMAIN = "shared-round-receipt"

K_MAX = 8                       # review correction: max contributor seats per round (grow only on a registered result)
DEFAULT_SCALE_EXP = 40          # fixed point 2^-40 (design sec. 1.4)
DEFAULT_ELEM_CLIP_EXP = 3       # per-element clamp 2^-3
DEFAULT_FANIN = 32
DEFAULT_Q_MIN_PPM = 500_000     # close at the deadline with >= 50% of K seats (design sec. 1.6, "q_min = 0.5 initially")
DEFAULT_CLIP_BETA = (2, 1)      # tau = beta x median committed norm (design sec. 2.3, beta = 2) [I]
# SCREEN-tier band for a CROSS-CLASS replica (2026-11-30). DEFAULTS = experiment E0 Part B, measured on GLM-4.7-Flash
# (twin_s3 recipe, dense LoRA B half, H = 25, fresh init), worst true cross-GPU pair 5090 vs 4060, S = 4
# (docs/research/RESULTS_E0_CROSS_GPU_RECOMPUTE_BAND_2026-11-29.md, "Band derived per prereg sec. 4", Part B). It is
# a GROSS-ERROR SCREEN: it passes a cheater who bends the update ~25 degrees, so a pass never certifies honesty and a
# failure only drops the seat (never a fault). The kept-state cross-GPU cell is unmeasured (could be looser).
DEFAULT_BAND = {"c_min_ppm": 904_986, "l_max_ppm": 436_706, "ppm_max": 507, "elem_atol_exp": 13}
# KEPT-STATE cross-class GROSS-ERROR SCREEN (2026-12-01, prereg PREREG_SR_STEP3_SHADOW_R18B_2026-12-01.md; owner verbatim
# "yes approve the screen change, skip the spike test"). NOT a default: a caller must select it explicitly (the
# SR-STEP3-R18-B driver passes it to make_params(band=...)). Values are BAND_RANGE's limits (c_min 0.90, rel L2 0.50);
# ppm_max 1_000_000 makes the far-element clause inert (n_far <= size always). Acceptance of a seat is meant to rest on
# an in-class bit-equal pair; this screen only drops gross errors (a leaf bent > ~26 degrees or off by > half its norm).
KEPT_STATE_SCREEN_BAND = {"c_min_ppm": 900_000, "l_max_ppm": 500_000, "ppm_max": 1_000_000, "elem_atol_exp": 13}
DEFAULT_MAX_SCREEN_SEATS = 1        # upper bound on screen-tier seats WHEN exact seats exist (genesis param; with no
                                    # exact seat in a round, screen seats fill up to K: review fix 2026-11-30, item 4)
DEFAULT_SCREEN_WEIGHT_PPM = 1_000_000   # pay weight of an UNVERIFIED seat's contributor relative to a verified one
DEFAULT_MIN_CLASS_OPERATORS = 3     # review fix 2026-11-30: a class is exact-eligible only with >= this many distinct
                                    # staked operators in the round (slice 2: neura_l1 earned-NRH-t stake)
DEFAULT_AUDITOR_WEIGHT = 250_000    # an auditor's MATCHING recompute earns this ppm of a replica's weight
DEFAULT_STUB_STAKE = 1              # stake a test-stub registry entry gets when none is given (slice 2: real stake)
# DEPRECATED, UNUSED by the accept path (2026-11-30): the per-element after-state band. E0 Part B found NO valid value
# for a mixed fleet (state band verdict BAD); after-states now enter the ledger by sha equality (exact tier) or as the
# holder's self-chained, UNVERIFIED state (screen tier). Kept only for state_band_ok's unit tests and the E0 tools.
DEFAULT_STATE_BAND = {"m_atol_exp": 60, "m_rtol_ppm": 100_000, "m_vtol_ppm": 250_000, "v_atol_exp": 80,
                      "v_rtol_ppm": 100_000}
FAULTS_ARE_SHADOW_ONLY = True   # round 4: every fault in this slice is EVIDENCE only; nothing maps a fault to a penalty
FLOAT64_EXACT = 1 << 53
MAX_FIXED_EXP = 37             # dot_exact needs |leaf| <= 2^37 (scale_exp - elem_clip_exp <= 37)
ROLES = ("contributor", "replica", "aggregator", "auditor", "spare")
TIERS = ("exact", "screen")
SECP256K1_N = 0xFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFFEBAAEDCE6AF48A03BBFD25E8CD0364141

_HEX64 = re.compile(r"[0-9a-f]{64}")
_ADDR = re.compile(r"0x[0-9a-f]{40}")          # the ONE canonical address form (round 3): lower-case 0x + 40 hex
_ADDR_ANY = re.compile(r"0x[0-9a-fA-F]{40}")
_SIG = re.compile(r"[0-9a-f]{130}")
_DEC = re.compile(r"0|[1-9][0-9]*")


# ------------------------------------------------------------------------------------------------ canonical bytes
def canonical(obj):
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=True).encode()


def _sha(b):
    return hashlib.sha256(b).hexdigest()


def _is_hex64(x):
    return isinstance(x, str) and _HEX64.fullmatch(x) is not None


def _is_int(x):
    return isinstance(x, int) and not isinstance(x, bool)


def leaf_bytes(delta_u16):
    """Canonical bytes of a bf16 leaf {name: uint16 array}: 'name:shape:' + little-endian u16 bytes, names sorted."""
    out = []
    for k in sorted(delta_u16):
        v = np.ascontiguousarray(np.asarray(delta_u16[k], dtype=np.uint16)).astype("<u2", copy=False)
        out.append(("%s:%s:" % (k, tuple(v.shape))).encode())
        out.append(v.tobytes())
    return b"".join(out)


def leaf_sha(delta_u16):
    return _sha(leaf_bytes(delta_u16))


def theta_root(theta_fp32):
    """sha256 over the canonical fp32 bytes of a parameter dict (names sorted)."""
    h = hashlib.sha256()
    for k in sorted(theta_fp32):
        v = np.ascontiguousarray(np.asarray(theta_fp32[k], dtype=np.float32)).astype("<f4", copy=False)
        h.update(("%s:%s:" % (k, tuple(v.shape))).encode())
        h.update(v.tobytes())
    return h.hexdigest()


# ------------------------------------------------------------------------------------------------ bf16 helpers
def fp32_to_bf16(x):
    """fp32 -> bf16 bits (uint16), round-to-nearest-even (the usual hardware rule). NaN stays NaN."""
    u = np.ascontiguousarray(np.asarray(x, dtype=np.float32)).view(np.uint32)
    rounding = ((u >> np.uint32(16)) & np.uint32(1)) + np.uint32(0x7FFF)
    out = ((u + rounding) >> np.uint32(16)).astype(np.uint16)
    nan = np.isnan(np.asarray(x, dtype=np.float32))
    if nan.any():
        out[nan] = np.uint16(0x7FC0)
    return out


def bf16_to_fp32(u16):
    u = np.asarray(u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)
    return u.view(np.float32)


# ------------------------------------------------------------------------------------------------ mode gate
class SharedRoundOff(RuntimeError):
    """Raised by every public function while NEURAHASH_SHARED_ROUND is unset/off (default off is ENFORCED)."""


def require_on(environ=None):
    """Refuse to run unless the flag is set (read at CALL time, so a test or a caller enables it explicitly)."""
    if mode(environ) == "off":
        raise SharedRoundOff("shared round is off: set %s=shadow to run it" % MODE_ENV)


# ------------------------------------------------------------------------------------------------ signatures
def sig_canonical(sig):
    """True iff `sig` is the ONE accepted encoding of a secp256k1 signature: 130 lower-case hex chars (no 0x),
    1 <= r < n, 1 <= s <= n/2 (low s), v in {27, 28}. Every other encoding of a valid signature is refused, so a third
    party cannot re-encode a signed object."""
    if not isinstance(sig, str) or _SIG.fullmatch(sig) is None:
        return False
    b = bytes.fromhex(sig)
    r, s, v = int.from_bytes(b[:32], "big"), int.from_bytes(b[32:64], "big"), b[64]
    return 1 <= r < SECP256K1_N and 1 <= s <= SECP256K1_N // 2 and v in (27, 28)


@functools.lru_cache(maxsize=1 << 16)
def _recover(data, sig, domain):
    from .signing import recover_bytes
    try:
        return str(recover_bytes(data, sig, domain=domain)).lower()
    except Exception:
        return None


def _sign(acct, body, domain):
    from .signing import sign_bytes
    s = str(sign_bytes(acct, canonical(body), domain=domain)).lower()
    s = s[2:] if s.startswith("0x") else s
    if not sig_canonical(s):
        raise ValueError("signer produced a non-canonical signature")
    return s


# ------------------------------------------------------------------------------------------------ parameter spec
def param_spec_of(theta):
    """[[name, [shape...]], ...] sorted by name: the exact names and shapes every leaf must carry (dtype bf16)."""
    return [[str(k), [int(x) for x in np.shape(theta[k])]] for k in sorted(theta)]


def spec_ok(spec, delta_u16):
    """(ok, reason). Exact match: same names, same shapes (no broadcasting, no 0-d stand-ins), dtype uint16 (bf16)."""
    if not isinstance(delta_u16, dict) or sorted(delta_u16) != [n for n, _ in spec]:
        return False, "names_mismatch"
    for name, shape in spec:
        v = delta_u16[name]
        if not isinstance(v, np.ndarray) or v.dtype != np.uint16:
            return False, "dtype_mismatch"
        if tuple(v.shape) != tuple(shape):
            return False, "shape_mismatch"
    return True, "ok"


def canon_addr(x):
    """The ONE accepted form of an address: lower-case 0x + 40 hex. A mixed-case 0x address is normalised to it; any
    other string (no 0x, wrong length, non-hex, whitespace) raises ValueError."""
    if not isinstance(x, str) or _ADDR_ANY.fullmatch(x) is None:
        raise ValueError("not an address: %r" % (x,))
    return x.lower()


def is_canon_addr(x):
    return isinstance(x, str) and _ADDR.fullmatch(x) is not None


def canon_addr_set(miners):
    """Sorted canonical address list. Invalid formats and duplicates AFTER normalisation are refused (one key, one
    slot: a case variant of a registered key is not another miner)."""
    out = [canon_addr(m) for m in miners]
    if len(set(out)) != len(out):
        raise ValueError("duplicate address after normalisation")
    return sorted(out)


def miner_set_sha(miners):
    """sha256 of the canonical registered miner set (canon_addr_set: invalid or duplicate entries raise)."""
    return _sha(canonical(canon_addr_set(miners)))


def check_theta(hd, theta):
    """theta_r must be the header's (root AND exact parameter spec)."""
    if theta_root(theta) != hd["theta_root"]:
        raise ValueError("theta does not match the header's theta_root")
    if param_spec_of(theta) != hd["param_spec"]:
        raise ValueError("theta does not match the header's param_spec")


# ------------------------------------------------------------------------------------------------ start state
STATE_MAGIC = b"NHST2\n"


def init_state_id(param_spec):
    """The documented FRESH INIT of the inner optimizer state (t = 0, m = 0, v = 0 for every parameter of the spec).
    It is a symbolic id: its bytes are fully determined by the spec, so they are never published or receipted."""
    return _sha(canonical(["nrh-shared-round-init-state/1", [[str(n), [int(x) for x in s]] for n, s in param_spec]]))


def fresh_state(param_spec):
    """The fresh-init state the init id stands for."""
    return {"t": 0, "m": {n: np.zeros(tuple(s), np.float32) for n, s in param_spec},
            "v": {n: np.zeros(tuple(s), np.float32) for n, s in param_spec}}


def state_blob(st):
    """Canonical bytes of an inner optimizer state {"t": int, "m": {name: arr}, "v": {name: arr}}: MAGIC, an 8-byte LE
    length, canonical JSON {t, names, shapes}, then every m array and every v array (names sorted, fp32 LE)."""
    names = sorted(st["m"])
    hdr = canonical({"t": int(st["t"]), "names": names, "shapes": [list(np.shape(st["m"][k])) for k in names]})
    out = [STATE_MAGIC, len(hdr).to_bytes(8, "little"), hdr]
    for part in ("m", "v"):
        if sorted(st[part]) != names:
            raise ValueError("state m and v must carry the same names")
        for k in names:
            out.append(np.ascontiguousarray(np.asarray(st[part][k], np.float32)).astype("<f4", copy=False).tobytes())
    return b"".join(out)


def state_sha(blob):
    return _sha(blob)


def parse_state_blob(blob, param_spec):
    """(state, None) | (None, reason). Content validation of a published start state: exact layout, names and shapes
    equal to the param_spec, every value finite, v >= 0."""
    if not isinstance(blob, (bytes, bytearray)) or not bytes(blob[:len(STATE_MAGIC)]) == STATE_MAGIC:
        return None, "bad_magic"
    blob = bytes(blob)
    p = len(STATE_MAGIC)
    if len(blob) < p + 8:
        return None, "truncated"
    n = int.from_bytes(blob[p:p + 8], "little")
    p += 8
    if n > len(blob) - p:
        return None, "truncated"
    try:
        meta = json.loads(blob[p:p + n].decode("ascii"))
    except Exception:
        return None, "bad_header"
    if not isinstance(meta, dict) or canonical(meta) != blob[p:p + n] or sorted(meta) != ["names", "shapes", "t"]:
        return None, "bad_header"
    if not _is_int(meta["t"]) or meta["t"] < 0:
        return None, "bad_t"
    spec = [[str(nm), [int(x) for x in s]] for nm, s in param_spec]
    if not isinstance(meta["names"], list) or not isinstance(meta["shapes"], list)             or len(meta["names"]) != len(spec) or len(meta["shapes"]) != len(spec)             or [[nm, sh] for nm, sh in zip(meta["names"], meta["shapes"])] != spec:
        return None, "spec_mismatch"
    p += n
    sizes = [int(np.prod(s)) if s else 1 for _, s in spec]
    if len(blob) - p != 8 * sum(sizes):
        return None, "size_mismatch"
    st = {"t": meta["t"], "m": {}, "v": {}}
    for part in ("m", "v"):
        for (nm, s), sz in zip(spec, sizes):
            a = np.frombuffer(blob, dtype="<f4", count=sz, offset=p).reshape(tuple(s)).astype(np.float32)
            p += 4 * sz
            if not np.all(np.isfinite(a)):
                return None, "non_finite"
            if part == "v" and np.any(a < 0):
                return None, "negative_v"
            st[part][nm] = a
    return st, None


def check_state_blob(blob, param_spec, expected_t):
    """(ok, reason): parse_state_blob plus t == expected_t (the step count the ledger holds for this miner)."""
    st, why = parse_state_blob(blob, param_spec)
    if st is None:
        return False, why
    if st["t"] != int(expected_t):
        return False, "t_mismatch"
    return True, "ok"


# ------------------------------------------------------------------------------------------------ round parameters
# Round 3 (finding 1): every parameter that decides a round is fixed by a GENESIS CONFIG object whose hash is pinned
# (the analogue of the lane's genesis). Each round record carries params_sha; a header must carry exactly those
# parameters (params_sha(header) == previous record's params_sha). A header author chooses NOTHING: theta_root comes
# from the previous record's theta_next_root, the beacon from the previous record's hash, the closer from the beacon.
# Parameters change only through a new genesis config (a new campaign chain), never through a header.
PARAM_KEYS = ("param_spec", "validators", "k", "n_agg", "d_commit", "d_close", "receipt_grace", "h_steps",
              "rows_per_step", "scale_exp", "elem_clip_exp", "fanin", "q_min_ppm", "clip_beta", "band", "outer_lr",
              "epoch_beacon", "max_screen_seats", "screen_weight_ppm", "min_class_operators", "max_seats_per_class",
              "auditor_weight")
BAND_KEYS = ("c_min_ppm", "elem_atol_exp", "l_max_ppm", "ppm_max")
# DEPRECATED (2026-11-30): the state band is no longer a round parameter; kept for state_band_ok / E0 tools only.
STATE_BAND_KEYS = ("m_atol_exp", "m_rtol_ppm", "m_vtol_ppm", "v_atol_exp", "v_rtol_ppm")
STATE_BAND_RANGE = {"m_atol_exp": (10, 140), "m_rtol_ppm": (0, 1_000_000), "m_vtol_ppm": (0, 1_000_000),
                    "v_atol_exp": (20, 140),
                    "v_rtol_ppm": (0, 999_999)}     # v_rtol < 1: a v zeroed against a v > atol always fails
# Sane ranges for the band (round 3): c_min >= 0.9 means a replica pointing the opposite way (or orthogonally) can
# never pass; rel L2 <= 50%; far-element share <= 100%; atol exponent 1..scale_exp. The values INSIDE the range are
# still placeholders until experiment E0 measures the GLM band.
BAND_RANGE = {"c_min_ppm": (900_000, 1_000_000), "l_max_ppm": (1, 500_000), "ppm_max": (0, 1_000_000),
              "elem_atol_exp": (1, 52)}


def make_params(*, param_spec, validators, k, d_commit, d_close, h_steps, rows_per_step, epoch_beacon,
                receipt_grace=0, n_agg=2, scale_exp=DEFAULT_SCALE_EXP, elem_clip_exp=DEFAULT_ELEM_CLIP_EXP,
                fanin=DEFAULT_FANIN, q_min_ppm=DEFAULT_Q_MIN_PPM, clip_beta=DEFAULT_CLIP_BETA, band=None,
                outer_lr=(1, 1), max_screen_seats=DEFAULT_MAX_SCREEN_SEATS,
                screen_weight_ppm=DEFAULT_SCREEN_WEIGHT_PPM, min_class_operators=DEFAULT_MIN_CLASS_OPERATORS,
                max_seats_per_class=None, auditor_weight=DEFAULT_AUDITOR_WEIGHT):
    """The round parameter set (fixed in a genesis config). `validators` are distinct keys (canonical form);
    deadlines are integer seconds on the round clock (d_commit = D1, d_close = D3, receipts with t > D3 +
    receipt_grace are refused); an object counts iff floor(n/2)+1 validators receipted it (a protocol constant).
    `band` is the SCREEN band (every cross-class replica: a screen seat's replica and an exact seat's screener);
    `max_screen_seats` (0..K_MAX) caps screen-tier seats in a round that has at least one exact seat (a round with
    no exact seat fills screen seats up to K); `screen_weight_ppm` (0..1e6) is an UNVERIFIED seat's CONTRIBUTOR pay
    weight relative to a verified one (replicas and screeners are always paid in full); `min_class_operators`
    (2..1024, default 3) is the number of distinct staked operators a class needs in a round to be exact-eligible;
    `max_seats_per_class` (1..K, default ceil(K/2)) caps contributor seats per det_class per round (and every operator
    holds at most ONE contributor seat); `auditor_weight` (0..1e6) is an auditor's pay, in ppm of a replica's weight,
    for a recompute that MATCHES the holder on an included seat (review fix 2026-11-30)."""
    vals = [canon_addr(v) for v in validators]
    if len(set(vals)) != len(vals):
        raise ValueError("duplicate validator keys")
    p = {"param_spec": [[str(n), [int(x) for x in s]] for n, s in param_spec], "validators": sorted(vals),
         "k": int(k), "n_agg": int(n_agg), "d_commit": int(d_commit), "d_close": int(d_close),
         "receipt_grace": int(receipt_grace), "h_steps": int(h_steps), "rows_per_step": int(rows_per_step),
         "scale_exp": int(scale_exp), "elem_clip_exp": int(elem_clip_exp), "fanin": int(fanin),
         "q_min_ppm": int(q_min_ppm), "clip_beta": [int(clip_beta[0]), int(clip_beta[1])],
         "band": dict(DEFAULT_BAND if band is None else band), "outer_lr": [int(outer_lr[0]), int(outer_lr[1])],
         "epoch_beacon": str(epoch_beacon), "max_screen_seats": int(max_screen_seats),
         "screen_weight_ppm": int(screen_weight_ppm), "min_class_operators": int(min_class_operators),
         "max_seats_per_class": -(-int(k) // 2) if max_seats_per_class is None else int(max_seats_per_class),
         "auditor_weight": int(auditor_weight)}
    check_params(p)
    return p


def check_params(p):
    """Raise ValueError on any parameter set that could break the integer bounds or the protocol rules."""
    if not isinstance(p, dict) or sorted(p) != sorted(PARAM_KEYS):
        raise ValueError("parameter keys differ from the protocol's")
    for key in ("k", "n_agg", "d_commit", "d_close", "receipt_grace", "h_steps", "rows_per_step", "scale_exp",
                "elem_clip_exp", "fanin", "q_min_ppm", "max_screen_seats", "screen_weight_ppm",
                "min_class_operators", "max_seats_per_class", "auditor_weight"):
        if not _is_int(p[key]):
            raise ValueError("%s must be an int" % key)
    k = p["k"]
    if not 1 <= k <= K_MAX:
        raise ValueError("k=%d outside 1..K_MAX=%d" % (k, K_MAX))
    if not 0 <= p["elem_clip_exp"] < p["scale_exp"] <= 52:
        raise ValueError("need 0 <= elem_clip_exp < scale_exp <= 52")
    if p["scale_exp"] - p["elem_clip_exp"] > MAX_FIXED_EXP:
        raise ValueError("scale_exp - elem_clip_exp > %d: dot_exact needs |leaf| <= 2^%d" % (MAX_FIXED_EXP,
                                                                                            MAX_FIXED_EXP))
    if k * (1 << (p["scale_exp"] - p["elem_clip_exp"])) >= FLOAT64_EXACT:   # also implies < 2^63
        raise ValueError("k * per-element clip reaches 2^53: integer sum bound broken")
    if not 0 < p["q_min_ppm"] <= 1_000_000:
        raise ValueError("q_min_ppm out of range")
    if not 0 <= p["d_commit"] < p["d_close"]:
        raise ValueError("need 0 <= d_commit < d_close")
    if p["receipt_grace"] < 0:
        raise ValueError("receipt_grace must be an int >= 0")
    if p["h_steps"] < 1 or p["rows_per_step"] < 1 or p["fanin"] < 2 or p["n_agg"] < 0:
        raise ValueError("bad h_steps / rows_per_step / fanin / n_agg")
    for key in ("clip_beta", "outer_lr"):
        x = p[key]
        if not isinstance(x, list) or len(x) != 2 or not all(_is_int(y) and y > 0 for y in x):
            raise ValueError("%s must be two positive ints" % key)
    band = p["band"]
    if not isinstance(band, dict) or sorted(band) != sorted(BAND_KEYS):
        raise ValueError("band must have exactly the keys %s" % (BAND_KEYS,))
    for key, (lo, hi) in BAND_RANGE.items():
        if not _is_int(band[key]) or not lo <= band[key] <= hi:
            raise ValueError("band.%s must be an int in [%d, %d]" % (key, lo, hi))
    if band["elem_atol_exp"] > p["scale_exp"]:
        raise ValueError("band.elem_atol_exp > scale_exp")
    if not 0 <= p["max_screen_seats"] <= K_MAX:
        raise ValueError("max_screen_seats must be an int in [0, K_MAX]")
    if not 0 <= p["screen_weight_ppm"] <= 1_000_000:
        raise ValueError("screen_weight_ppm must be an int in [0, 1000000]")
    if not 2 <= p["min_class_operators"] <= 1024:
        raise ValueError("min_class_operators must be an int in [2, 1024] (holder and replica need distinct operators)")
    if not 1 <= p["max_seats_per_class"] <= k:
        raise ValueError("max_seats_per_class must be an int in [1, k]")
    if not 0 <= p["auditor_weight"] <= 1_000_000:
        raise ValueError("auditor_weight must be an int in [0, 1000000]")
    spec = p["param_spec"]
    if not isinstance(spec, list) or not spec or any(not isinstance(s, list) or len(s) != 2 for s in spec):
        raise ValueError("param_spec must be a non-empty sorted list of [name, [positive dims]]")
    names = [s[0] for s in spec]
    if not all(isinstance(n, str) for n in names) or names != sorted(set(names)) or any(
            not isinstance(s[1], list) or any(not _is_int(x) or x < 1 for x in s[1]) for s in spec):
        raise ValueError("param_spec must be a non-empty sorted list of [name, [positive dims]]")
    vals = p["validators"]
    if not isinstance(vals, list) or not vals or vals != sorted(set(vals)) or not all(is_canon_addr(v) for v in vals):
        raise ValueError("validators must be a non-empty sorted set of canonical (lower-case 0x) addresses")
    if not _is_hex64(p["epoch_beacon"]):
        raise ValueError("epoch_beacon must be 64 lower-case hex")
    return True


def params_sha(campaign, p):
    check_params(p)
    return _sha(canonical([PARAMS_TAG, str(campaign), p]))


def params_of(hd):
    return {k: hd[k] for k in PARAM_KEYS}


# ------------------------------------------------------------------------------------------------ genesis config
CONFIG_KEYS = ("v", "campaign", "theta0_root", "registry", "params")


def make_config(campaign, theta0_root, registry, params, anchor=None):
    """The campaign's GENESIS CONFIG: theta_0, the first registry and the round parameters. Its hash is pinned by the
    lane genesis; every record of the chain carries params_sha(campaign, params). With `anchor` (the first round's
    anchor), the config is REFUSED if seat_feasibility says its fleet cannot reach the close quorum (item 4)."""
    check_params(params)
    if anchor is not None:
        fz = seat_feasibility(params, anchor)
        if not fz["ok"]:
            raise ValueError("genesis refused: %s" % "; ".join(fz["warnings"]))
    cfg = {"v": CONFIG_TAG, "campaign": str(campaign), "theta0_root": str(theta0_root),
           "registry": canon_addr_set(registry), "params": params}
    check_config(cfg)
    return cfg


def check_config(cfg):
    if not isinstance(cfg, dict) or sorted(cfg) != sorted(CONFIG_KEYS) or cfg["v"] != CONFIG_TAG:
        raise ValueError("not a genesis config")
    check_params(cfg["params"])
    if not _is_hex64(cfg["theta0_root"]) or not isinstance(cfg["campaign"], str):
        raise ValueError("bad config theta0_root / campaign")
    if cfg["registry"] != canon_addr_set(cfg["registry"]):
        raise ValueError("config registry must be a sorted canonical address set")
    if set(cfg["registry"]) & set(cfg["params"]["validators"]):
        raise ValueError("a validator key is also a registered miner")
    return True


def config_sha(cfg):
    check_config(cfg)
    return _sha(canonical(cfg))


# ------------------------------------------------------------------------------------------------ determinism classes
# 2026-11-30 (E0): a seat recomputes BIT-EXACTLY on the same GPU but not across GPU models, so a seat is checked by
# exact recompute inside its DETERMINISM CLASS. The fingerprint schema is defined HERE ONLY. Review fix (2026-11-30,
# item 6): a fingerprint has a CLOSED key set and a CANONICAL form (canonical_fingerprint): lower-case stripped tokens,
# a fixed vocabulary for known GPU models (aliases such as "NVIDIA GeForce RTX 5090" and "rtx 5090" collapse to
# "nvidia-rtx-5090"), an INTEGER driver major, and determinism flags from an ALLOWED set only (unknown flags are
# refused) with normalised values. The anchor carries each declared class's canonical fingerprint, so every class id
# is recomputable (det_class(fp) == id) and never free hex.
DET_FINGERPRINT_KEYS = ("gpu_model", "framework_build", "toolkit_build", "dnn_build", "driver_major", "runner_sha",
                        "determinism_flags")
DET_REQUIRED_FLAGS = ("bf16_reduced_precision_reduction",)    # the flag the box-term study showed matters
DET_BOOL_FLAGS = ("bf16_reduced_precision_reduction", "cudnn_benchmark", "cudnn_deterministic",
                  "deterministic_algorithms", "tf32_matmul")
DET_STR_FLAGS = {"cublas_workspace_config": re.compile(r":[0-9]{1,6}:[0-9]{1,6}")}
DET_ALLOWED_FLAGS = DET_BOOL_FLAGS + tuple(sorted(DET_STR_FLAGS))
KNOWN_GPU_MODELS = ("a100", "h100", "l4", "rtx-3060", "rtx-3070", "rtx-3080", "rtx-3090", "rtx-4060", "rtx-4070",
                    "rtx-4080", "rtx-4090", "rtx-5060", "rtx-5070", "rtx-5080", "rtx-5090", "rtx-a4000", "rtx-a6000", "t4")
_GPU_PREFIXES = ("nvidia-", "geforce-")
_FP_TOKEN = re.compile(r"[a-z0-9][a-z0-9.+_-]{0,63}")
_FLAG_TRUE, _FLAG_FALSE = ("1", "true", "on", "yes"), ("0", "false", "off", "no")
_FP_SEEN = {}                   # class id -> canonical fingerprint seen by det_class in THIS process (StubAnchor only)


def _fp_token(x, what):
    if isinstance(x, bool) or not isinstance(x, (str, int)):
        raise ValueError("fingerprint %s must be a string" % what)
    s = re.sub(r"\s+", "-", str(x).strip().lower())
    if not _FP_TOKEN.fullmatch(s):
        raise ValueError("fingerprint %s %r does not normalise to a token [a-z0-9][a-z0-9.+_-]{0,63}" % (what, x))
    return s


def _fp_gpu(x):
    s = _fp_token(x, "gpu_model").replace("_", "-")
    stripped = True
    while stripped:
        stripped = False
        for p in _GPU_PREFIXES:
            if s.startswith(p) and len(s) > len(p):
                s, stripped = s[len(p):], True
    return "nvidia-" + s if s in KNOWN_GPU_MODELS else s


def _fp_driver(x):
    if isinstance(x, bool):
        raise ValueError("driver_major must be an integer")
    if isinstance(x, int):
        v = x
    elif isinstance(x, str) and re.fullmatch(r"[0-9]{1,6}(\.[0-9]{1,6}){0,3}", x.strip()):
        v = int(x.strip().split(".")[0])
    else:
        raise ValueError("driver_major must be an integer (or a dotted driver version)")
    if not 1 <= v <= 100_000:
        raise ValueError("driver_major out of range")
    return v


def _fp_flags(fl):
    if not isinstance(fl, dict) or not fl:
        raise ValueError("determinism_flags must be a non-empty dict")
    out = {}
    for k, v in fl.items():
        kk = k.strip().lower() if isinstance(k, str) else None
        if kk not in DET_ALLOWED_FLAGS:
            raise ValueError("unknown determinism flag %r (allowed: %s)" % (k, ", ".join(DET_ALLOWED_FLAGS)))
        if kk in out:
            raise ValueError("determinism flag %r given twice" % kk)
        if kk in DET_STR_FLAGS:
            vv = v.strip().lower() if isinstance(v, str) else None
            if vv is None or not DET_STR_FLAGS[kk].fullmatch(vv):
                raise ValueError("determinism flag %s has an invalid value %r" % (kk, v))
        elif isinstance(v, bool):
            vv = "1" if v else "0"
        elif isinstance(v, int) and v in (0, 1):
            vv = str(v)
        elif isinstance(v, str) and v.strip().lower() in _FLAG_TRUE + _FLAG_FALSE:
            vv = "1" if v.strip().lower() in _FLAG_TRUE else "0"
        else:
            raise ValueError("determinism flag %s must be boolean (0/1), got %r" % (kk, v))
        out[kk] = vv
    missing = [f for f in DET_REQUIRED_FLAGS if f not in out]
    if missing:
        raise ValueError("determinism_flags must name %s" % (missing,))
    return {k: out[k] for k in sorted(out)}


def canonical_fingerprint(raw):
    """The CANONICAL fingerprint of a raw one (exact key set DET_FINGERPRINT_KEYS, nothing else): gpu_model through the
    fixed vocabulary, lower-case stripped tokens, integer driver_major, sorted allowed flags with normalised values."""
    if not isinstance(raw, dict) or sorted(raw) != sorted(DET_FINGERPRINT_KEYS):
        raise ValueError("fingerprint keys differ from DET_FINGERPRINT_KEYS")
    return {"gpu_model": _fp_gpu(raw["gpu_model"]), "framework_build": _fp_token(raw["framework_build"], "framework_build"),
            "toolkit_build": _fp_token(raw["toolkit_build"], "toolkit_build"),
            "dnn_build": _fp_token(raw["dnn_build"], "dnn_build"), "driver_major": _fp_driver(raw["driver_major"]),
            "runner_sha": _fp_token(raw["runner_sha"], "runner_sha"),
            "determinism_flags": _fp_flags(raw["determinism_flags"])}


def det_fingerprint(*, gpu_model, framework_build, toolkit_build, dnn_build, driver_major, runner_sha, determinism_flags):
    """The canonical fingerprint dict of the given values (canonical_fingerprint). Raises ValueError otherwise."""
    return canonical_fingerprint({"gpu_model": gpu_model, "framework_build": framework_build,
                                  "toolkit_build": toolkit_build, "dnn_build": dnn_build, "driver_major": driver_major,
                                  "runner_sha": runner_sha,
                                  "determinism_flags": dict(determinism_flags) if isinstance(determinism_flags, dict)
                                  else determinism_flags})


def check_det_fingerprint(fp):
    """Raise ValueError unless `fp` IS a canonical fingerprint (equal to its own canonical form)."""
    if canonical_fingerprint(fp) != fp:
        raise ValueError("fingerprint is not in canonical form (use canonical_fingerprint / det_fingerprint)")
    return True


def det_class(fp):
    """A miner's determinism-class id: sha256 of [DET_CLASS_TAG, the CANONICAL fingerprint]."""
    check_det_fingerprint(fp)
    cid = _sha(canonical([DET_CLASS_TAG, fp]))
    _FP_SEEN[cid] = json.loads(canonical(fp))
    return cid


def undeclared_class(miner):
    """The class of a miner that declared none: its OWN singleton class (never exact-paired with anyone)."""
    return _sha(canonical([UNDECLARED_CLASS_TAG, canon_addr(miner)]))


def _check_class_map(cm, miners, what):
    if not isinstance(cm, dict) or sorted(cm) != list(miners) or not all(_is_hex64(v) for v in cm.values()):
        raise ValueError("%s must map exactly the registry's miners to 64-hex det_class ids" % what)


# ------------------------------------------------------------------------------------------------ external anchor
# Round 4 (findings 1 and 2): the round no longer derives its own RANDOMNESS or its own MINER REGISTRY from data its
# participants control (record hash -> receipt set -> closer/validator choice; closer-chosen next registry). Both come
# from an EXTERNAL ANCHOR: in slice 2, a lane step of the neura_l1 lane chain finalized strictly AFTER the lane step
# that finalized round r-1's record, carrying (a) randomness nobody in round r-1 could choose and (b) the lane-
# finalized registration set. Slice 1 defines and validates the interface and tests with StubAnchor.
ANCHOR_KEYS = ("v", "campaign", "r", "lane_step_sha", "randomness", "registry_sha", "registry", "classes", "operators",
               "stakes", "fingerprints")
_OPERATOR = re.compile(r"[0-9a-z][0-9a-z:._-]{0,95}")
STAKE_MAX = 1 << 62


def default_operator(miner):
    """The operator id of a registry entry that names none: the miner's own address (each address its own operator).
    This is SYBIL-NAIVE (an attacker registering N addresses is N operators); slice 2 fills operator ids and stake from
    the neura_l1 lane (earned-NRH-t stake), and exact checking is only as strong as that Sybil resistance."""
    return canon_addr(miner)


def _check_operator_map(om, miners, what):
    if not isinstance(om, dict) or sorted(om) != list(miners) or not all(
            isinstance(v, str) and _OPERATOR.fullmatch(v) for v in om.values()):
        raise ValueError("%s must map exactly the registry's miners to operator ids [0-9a-z][0-9a-z:._-]{0,95}" % what)


def _check_stake_map(sm, miners, what):
    if not isinstance(sm, dict) or sorted(sm) != list(miners) or not all(
            _is_int(v) and 0 <= v < STAKE_MAX for v in sm.values()):
        raise ValueError("%s must map exactly the registry's miners to integer stakes >= 0" % what)


def _declared_classes(cm):
    return sorted({c for m, c in cm.items() if c != undeclared_class(m)})


class NoRound(ValueError):
    """The anchor's finalized registry is too small for a round (< 2K + n_agg distinct miners after excluding the
    validator keys): the round is a documented NO-ROUND (noround_record), never a brick."""


def make_anchor(campaign, r, lane_step_sha, randomness, registry, classes=None, operators=None, stakes=None,
                fingerprints=None):
    """The EXTERNAL ANCHOR of round r: {campaign, r, lane_step_sha (the finalized lane step that comes AFTER round r-1's
    close is finalized), randomness (64 hex derived from that finalized step), registry_sha, registry (the
    lane-finalized registration set, sorted canonical addresses; invalid formats or duplicates refused), classes
    ({miner: det_class} for EVERY registry entry, as registered on the lane; a miner missing from `classes` gets its
    undeclared singleton class), operators ({miner: operator id}; default: default_operator, the miner's own address),
    stakes ({miner: int >= 0}; default DEFAULT_STUB_STAKE) and fingerprints ({det_class: canonical fingerprint} for
    EVERY declared class: class ids are recomputable, never free hex; when not given, a fingerprint det_class saw in
    this process is used, the test-stub path)}. Registry ENTRIES are {addr, det_class, operator_id, stake}
    (registry_entries); slice 2 fills them from the neura_l1 lane (stake = earned NRH-t)."""
    reg = canon_addr_set(registry)
    given = {canon_addr(m): str(c) for m, c in (classes or {}).items()}
    ops = {canon_addr(m): o for m, o in (operators or {}).items()}
    stk = {canon_addr(m): s for m, s in (stakes or {}).items()}
    for what, mp in (("classes", given), ("operators", ops), ("stakes", stk)):
        if set(mp) - set(reg):
            raise ValueError("%s names a miner outside the registry" % what)
    cm = {m: given.get(m, undeclared_class(m)) for m in reg}
    fps = dict(fingerprints or {})
    for c in _declared_classes(cm):
        if c not in fps:
            if c not in _FP_SEEN:
                raise ValueError("det_class %s has no fingerprint: a class id must be recomputable (det_class(fp))" % c)
            fps[c] = _FP_SEEN[c]
    a = {"v": ANCHOR_TAG, "campaign": str(campaign), "r": int(r), "lane_step_sha": str(lane_step_sha),
         "randomness": str(randomness), "registry_sha": miner_set_sha(reg), "registry": reg, "classes": cm,
         "operators": {m: ops.get(m, default_operator(m)) for m in reg},
         "stakes": {m: stk.get(m, DEFAULT_STUB_STAKE) for m in reg}, "fingerprints": fps}
    check_anchor(a)
    return a


def registry_entries(anchor):
    """The anchor's registry entries [{addr, det_class, operator_id, stake}], sorted by address."""
    check_anchor(anchor)
    return [{"addr": m, "det_class": anchor["classes"][m], "operator_id": anchor["operators"][m],
             "stake": anchor["stakes"][m]} for m in anchor["registry"]]


def check_anchor(a, campaign=None, r=None):
    """Raise ValueError unless `a` is a well-formed anchor (exact keys, 64-hex lane step and randomness, a sorted
    canonical registry hashing to registry_sha), and, if given, for this campaign and round."""
    if not isinstance(a, dict) or sorted(a) != sorted(ANCHOR_KEYS) or a.get("v") != ANCHOR_TAG:
        raise ValueError("not a round anchor")
    if not isinstance(a["campaign"], str) or not _is_int(a["r"]) or a["r"] < 1:
        raise ValueError("bad anchor campaign / r")
    if not _is_hex64(a["lane_step_sha"]) or not _is_hex64(a["randomness"]):
        raise ValueError("anchor lane_step_sha / randomness must be 64 lower-case hex")
    reg = a["registry"]
    if not isinstance(reg, list) or not all(isinstance(m, str) for m in reg) or reg != canon_addr_set(reg):
        raise ValueError("anchor registry must be a sorted canonical address set")
    if a["registry_sha"] != miner_set_sha(reg):
        raise ValueError("anchor registry does not hash to its registry_sha")
    _check_class_map(a["classes"], reg, "anchor classes")
    _check_operator_map(a["operators"], reg, "anchor operators")
    _check_stake_map(a["stakes"], reg, "anchor stakes")
    fps = a["fingerprints"]
    if not isinstance(fps, dict) or sorted(fps) != _declared_classes(a["classes"]):
        raise ValueError("anchor fingerprints must cover exactly the declared classes")
    for c, fp in fps.items():
        if det_class(fp) != c:
            raise ValueError("anchor fingerprint does not hash to its class id %s" % c)
    if campaign is not None and a["campaign"] != str(campaign):
        raise ValueError("anchor is for another campaign")
    if r is not None and a["r"] != int(r):
        raise ValueError("anchor is for another round")
    return True


def anchor_sha(a):
    check_anchor(a)
    return _sha(canonical(a))


def min_miners(params):
    """2K + n_agg: one contributor and one replica per seat plus the aggregators."""
    return 2 * params["k"] + params["n_agg"]


def round_miners(anchor, validators):
    """The miners round r draws roles from: the anchor's finalized registry minus every validator key (a validator
    never also holds a miner role; a validator registering as a miner cannot brick the round, it is just excluded)."""
    vs = set(canon_addr_set(validators))
    return [m for m in anchor["registry"] if m not in vs]


def round_classes(anchor, validators):
    """{miner: det_class} for round_miners(anchor, validators): the classes the header carries (det_classes)."""
    return {m: anchor["classes"][m] for m in round_miners(anchor, validators)}


def round_operators(anchor, validators):
    """{miner: operator id} for round_miners(anchor, validators) (header operators)."""
    return {m: anchor["operators"][m] for m in round_miners(anchor, validators)}


def round_stakes(anchor, validators):
    """{miner: stake} for round_miners(anchor, validators) (header stakes)."""
    return {m: anchor["stakes"][m] for m in round_miners(anchor, validators)}


class StubAnchor:
    """TEST STUB of a finalized lane source. SLICE 2 REPLACES IT with the neura_l1 lane: anchor(r) = the lane step
    finalized after the lane step that finalized round r-1's record; randomness = a value derived from that finalized
    step; registry = the lane-finalized registration set at that step. The stub derives lane_step_sha and randomness
    from (seed, campaign, r) ONLY: nothing a round participant publishes (records, closes, receipts) enters it, which
    is the property the real anchor must keep. `registries` {r: miners} overrides the default registry per round;
    `classes` {miner: det_class} is the registered class map (missing miners: undeclared singleton classes; a declared
    class id must be one det_class computed in this process, or be given in `fingerprints`), `operators` {miner:
    operator id} (default: each miner its own operator, Sybil-naive) and `stakes` {miner: int} (default 1)."""

    def __init__(self, campaign, registry, seed="stub-lane", registries=None, classes=None, operators=None,
                 stakes=None, fingerprints=None):
        self.campaign = str(campaign)
        self.registry = list(registry)
        self.seed = str(seed)
        self.registries = dict(registries or {})
        self.classes = dict(classes or {})
        self.operators = dict(operators or {})
        self.stakes = dict(stakes or {})
        self.fingerprints = dict(fingerprints or {})

    def set_registry(self, r, miners):
        self.registries[int(r)] = list(miners)

    def anchor(self, r):
        h = lambda tag: _sha(canonical([tag, self.seed, self.campaign, int(r)]))   # noqa: E731
        reg = self.registries.get(int(r), self.registry)
        regc = set(canon_addr_set(reg))
        pick = lambda d: {m: v for m, v in d.items() if canon_addr(m) in regc}       # noqa: E731
        cm = pick(self.classes)
        used = set(cm.values())
        return make_anchor(self.campaign, r, h("stub-lane-step/1"), h("stub-lane-randomness/1"), reg, cm,
                           pick(self.operators), pick(self.stakes),
                           {c: fp for c, fp in self.fingerprints.items() if c in used} or None)


# ------------------------------------------------------------------------------------------------ round records
RECORD_KEYS = ("v", "campaign", "r", "prev", "registry", "anchor_sha", "states", "close_sha", "status", "voids",
               "params_sha", "theta_next_root", "faults", "unverified")
RECORD_STATUS = ("genesis", "commit", "void", "noround")


def make_record(campaign, r, prev, registry, states=None, close_sha="", *, params_sha, theta_next_root,
                status="commit", voids=0, faults=(), anchor_sha="", unverified=()):
    """A finalized round RECORD. `prev` is the previous record's hash (round 0: the genesis reference), `registry` the
    canonical miner set THIS round drew its roles from (round_miners of its anchor; genesis: the config's documented
    initial registry, informational only), `anchor_sha` the hash of the round's external anchor ("" for genesis),
    `states` the ledger {miner: [state_sha, t]}, params_sha the campaign's pinned parameter hash, theta_next_root the
    model the next round starts from (void / no-round: unchanged), status genesis|commit|void|noround, voids the
    consecutive void count, faults the blamed [kind, signer] pairs (shadow-only EVIDENCE: FAULTS_ARE_SHADOW_ONLY),
    unverified the sorted miners whose CURRENT ledger state is a self-chained screen-tier after-state that no
    in-class recompute confirmed (2026-11-30; cleared when the miner's next update is exact or a reset).
    Its hash is the next header's chain link (beacon_ref); it does NOT feed the next beacon (round 4). A record is
    trusted only through its chain back to the pinned genesis and its anchors (check_chain)."""
    rec = {"v": RECORD_TAG, "campaign": str(campaign), "r": int(r), "prev": str(prev),
           "registry": canon_addr_set(registry), "anchor_sha": str(anchor_sha),
           "states": {canon_addr(m): [str(s), int(t)] for m, (s, t) in sorted((states or {}).items())},
           "close_sha": str(close_sha), "status": str(status), "voids": int(voids), "params_sha": str(params_sha),
           "theta_next_root": str(theta_next_root),
           "faults": sorted({(str(k), str(s)) for k, s in faults}),
           "unverified": sorted({canon_addr(m) for m in unverified})}
    rec["faults"] = [list(x) for x in rec["faults"]]
    check_record(rec)
    return rec


def genesis_record(config, genesis_ref):
    """Round 0's record, fully determined by the genesis config: its (informational) registry, an empty ledger (every
    miner starts fresh), theta_0 as the first round's model and the pinned params_sha."""
    check_config(config)
    return make_record(config["campaign"], 0, genesis_ref, config["registry"], {}, config_sha(config),
                       params_sha=params_sha(config["campaign"], config["params"]),
                       theta_next_root=config["theta0_root"], status="genesis")


def check_record(rec):
    if not isinstance(rec, dict) or sorted(rec) != sorted(RECORD_KEYS) or rec.get("v") != RECORD_TAG:
        raise ValueError("not a round record")
    if not _is_int(rec["r"]) or rec["r"] < 0 or not isinstance(rec["prev"], str) or not isinstance(rec["campaign"], str):
        raise ValueError("bad record r / prev / campaign")
    reg = rec["registry"]
    if not isinstance(reg, list) or not all(isinstance(m, str) for m in reg) or reg != canon_addr_set(reg):
        raise ValueError("record registry must be a sorted canonical address set")
    if not isinstance(rec["anchor_sha"], str) or not (rec["anchor_sha"] == "" or _is_hex64(rec["anchor_sha"])):
        raise ValueError("record anchor_sha must be '' or 64 lower-case hex")
    st = rec["states"]
    if not isinstance(st, dict) or any(not is_canon_addr(k) or not isinstance(v, list) or len(v) != 2
                                       or not _is_hex64(v[0]) or not _is_int(v[1]) or v[1] < 0 for k, v in st.items()):
        raise ValueError("record states must map canonical miners to [state_sha, t >= 0]")
    if rec["status"] not in RECORD_STATUS or (rec["status"] == "genesis") != (rec["r"] == 0):
        raise ValueError("bad record status")
    if not _is_int(rec["voids"]) or rec["voids"] < 0:
        raise ValueError("bad record voids")
    if not _is_hex64(rec["params_sha"]) or not _is_hex64(rec["theta_next_root"]):
        raise ValueError("record params_sha / theta_next_root must be 64 lower-case hex")
    f = rec["faults"]
    if not isinstance(f, list) or any(not isinstance(x, list) or len(x) != 2 or not all(isinstance(y, str) for y in x)
                                      for x in f) or f != sorted(f) or len({tuple(x) for x in f}) != len(f):
        raise ValueError("record faults must be a sorted unique list of [kind, signer]")
    u = rec["unverified"]
    if not isinstance(u, list) or u != sorted(set(u)) or any(m not in st for m in u):
        raise ValueError("record unverified must be a sorted unique subset of the ledger's miners")
    return True


def record_sha(rec):
    return _sha(canonical(rec))


def check_genesis(rec, config, pinned_sha):
    """True iff `rec` is the genesis record of `config` and hashes to the pinned genesis hash."""
    if rec != genesis_record(config, rec.get("prev", "") if isinstance(rec, dict) else ""):
        raise ValueError("record is not the genesis record of this config")
    if record_sha(rec) != str(pinned_sha):
        raise ValueError("genesis record does not hash to the pinned genesis")
    return True


def _anchor_for(anchors, r):
    try:
        return anchors[r] if isinstance(anchors, dict) else anchors[r - 1]
    except (KeyError, IndexError):
        raise ValueError("no anchor supplied for round %d" % r)


def check_chain(records, config, pinned_sha, anchors):
    """Walk a chain of records from the pinned genesis: each links to the previous one's hash, is round r+1 of the
    same campaign, carries the SAME params_sha (parameters never change inside a chain) and names the hash of round
    r's EXTERNAL ANCHOR (`anchors`: {r: anchor} or a list whose item r-1 is round r's); its registry is that anchor's
    round_miners. A NO-ROUND record must be justified by its anchor (registry < 2K + n_agg); void and no-round records
    leave the model and the ledger unchanged."""
    records = list(records)
    if not records:
        raise ValueError("empty chain")
    check_genesis(records[0], config, pinned_sha)
    for a, b in zip(records, records[1:]):
        _check_link(a, b, config, lambda b=b: _anchor_for(anchors, b["r"]))
    return True


def check_link(a, b, config, anchor):
    """One link of check_chain (slice 2, 2026-11-30: extracted unchanged so the neura_l1 lane can check a single new
    record against the previous one it stores): `b` is round a.r + 1 of the same campaign, chains to `a`, keeps the
    params_sha, names `anchor` (round b.r's external anchor) and its round_miners, and a void / no-round record leaves
    the model and the ledger unchanged. Raises ValueError, returns True."""
    return _check_link(a, b, config, lambda: anchor)


def _check_link(a, b, config, get_anchor):
    """check_link with the anchor fetched lazily, after the chain checks (check_chain's original check order)."""
    prm = config["params"]
    check_record(b)
    if b["prev"] != record_sha(a) or b["r"] != a["r"] + 1 or b["campaign"] != a["campaign"]:
        raise ValueError("record %d does not chain to record %d" % (b["r"], a["r"]))
    if b["params_sha"] != a["params_sha"]:
        raise ValueError("record %d changes the parameters (only a new genesis config may)" % b["r"])
    anchor = get_anchor()
    check_anchor(anchor, b["campaign"], b["r"])
    if b["anchor_sha"] != anchor_sha(anchor):
        raise ValueError("record %d does not name its round's anchor" % b["r"])
    miners = round_miners(anchor, prm["validators"])
    if b["registry"] != miners:
        raise ValueError("record %d registry is not its anchor's round miners" % b["r"])
    if (b["status"] == "noround") != (len(miners) < min_miners(prm)):
        raise ValueError("record %d: a no-round iff the anchor registry is too small" % b["r"])
    if b["status"] in ("void", "noround") and (b["theta_next_root"] != a["theta_next_root"]
                                               or b["states"] != a["states"]
                                               or b["unverified"] != a["unverified"]):
        raise ValueError("%s record %d changes the model or the ledger" % (b["status"], b["r"]))
    if b["status"] == "void" and b["voids"] != a["voids"] + 1:
        raise ValueError("void record %d does not count the void" % b["r"])
    if b["status"] == "noround" and (b["voids"] != a["voids"] or b["close_sha"] != "" or b["faults"]):
        raise ValueError("no-round record %d is not the documented no-round" % b["r"])
    return True


def check_prev(hd, prev):
    """The previous round's record is fixed by rule: its hash is the header's beacon_ref (the chain link; it no longer
    feeds the beacon), it is round r-1 of the same campaign, its theta_next_root is the header's theta_root and its
    params_sha is the header's parameter hash (validators, band, deadlines, ... all fixed by the genesis config)."""
    check_record(prev)
    if record_sha(prev) != hd["beacon_ref"]:
        raise ValueError("previous record does not hash to the header's beacon_ref")
    if prev["r"] != hd["r"] - 1 or prev["campaign"] != hd["campaign"]:
        raise ValueError("previous record is not round r-1 of this campaign")
    if hd["theta_root"] != prev["theta_next_root"]:
        raise ValueError("header theta_root is not the previous record's theta_next_root")
    if hd["params_sha"] != prev["params_sha"]:
        raise ValueError("header parameters are not the previous record's (change only via a new genesis config)")
    return True


def _beacon(campaign, r, randomness):
    return _sha(canonical(["nrh-shared-round-beacon/3", str(campaign), int(r), str(randomness)]))


def derive_beacon(campaign, r, anchor):
    """beacon_r = H(tag | campaign | r | the EXTERNAL ANCHOR's randomness). Nothing a round participant publishes
    (records, closes, receipt sets) enters it (round 4, finding 1)."""
    check_anchor(anchor, campaign, r)
    return _beacon(campaign, r, anchor["randomness"])


def derive_closer(beacon, validators):
    """The closer of record for a round: a validator chosen by the beacon (rotating, never chosen by anyone)."""
    vals = list(validators)
    return vals[int(_sha(canonical(["nrh-shared-round-closer/1", str(beacon)]))[:16], 16) % len(vals)]


def noround_record(prev_record, params, anchor):
    """The documented NO-ROUND record of round prev.r + 1: the anchor's finalized registry is too small for a round
    (round_miners < 2K + n_agg). Ledger, model and void counter unchanged, no close; the campaign continues with the
    next anchor (finding 2: a too-small or empty registry never bricks the chain). Refused if a round was possible."""
    check_record(prev_record)
    check_params(params)
    camp, r = prev_record["campaign"], prev_record["r"] + 1
    if params_sha(camp, params) != prev_record["params_sha"]:
        raise ValueError("params are not the previous record's")
    check_anchor(anchor, camp, r)
    miners = round_miners(anchor, params["validators"])
    if len(miners) >= min_miners(params):
        raise ValueError("the anchor registry is large enough: this round is not a no-round")
    return make_record(camp, r, record_sha(prev_record), miners, prev_record["states"], "",
                       params_sha=prev_record["params_sha"], theta_next_root=prev_record["theta_next_root"],
                       status="noround", voids=prev_record["voids"], anchor_sha=anchor_sha(anchor),
                       unverified=prev_record["unverified"])


# ------------------------------------------------------------------------------------------------ header
def make_header(prev_record, params, anchor):
    """Round header R_r (design P0) for round prev_record.r + 1, DERIVED from the previous record and the round's
    EXTERNAL ANCHOR: theta_root = prev.theta_next_root, the miner set = round_miners(anchor), the beacon from the
    anchor's randomness, the closer from the beacon. `params` must hash to prev's params_sha. Raises NoRound if the
    anchor's registry is too small (then the round's record is noround_record)."""
    check_record(prev_record)
    check_params(params)
    camp = prev_record["campaign"]
    if params_sha(camp, params) != prev_record["params_sha"]:
        raise ValueError("params are not the previous record's (they change only via a new genesis config)")
    r = prev_record["r"] + 1
    check_anchor(anchor, camp, r)
    miners = round_miners(anchor, params["validators"])
    if len(miners) < min_miners(params):
        raise NoRound("anchor registry has %d miners < 2K + n_agg = %d: no-round" % (len(miners), min_miners(params)))
    spec = params["param_spec"]
    hd = {"v": VERSION_TAG, "campaign": camp, "r": r, "theta_root": prev_record["theta_next_root"],
          "beacon_ref": record_sha(prev_record), "miner_set_sha": miner_set_sha(miners),
          "anchor_sha": anchor_sha(anchor), "lane_step_sha": anchor["lane_step_sha"],
          "anchor_randomness": anchor["randomness"], "beacon": "", "init_state_sha": init_state_id(spec),
          "receipt_min": len(params["validators"]) // 2 + 1, "params_sha": prev_record["params_sha"], "closer": "",
          "det_classes": round_classes(anchor, params["validators"]),
          "operators": round_operators(anchor, params["validators"]),
          "stakes": round_stakes(anchor, params["validators"])}
    hd.update({k: params[k] for k in PARAM_KEYS})
    hd["beacon"] = derive_beacon(camp, r, anchor)
    hd["closer"] = derive_closer(hd["beacon"], hd["validators"])
    validate_header(hd, anchor)
    return hd


def elem_clip_int(hd):
    return 1 << (hd["scale_exp"] - hd["elem_clip_exp"])


HEADER_KEYS = ("v", "campaign", "r", "theta_root", "beacon_ref", "miner_set_sha", "anchor_sha", "lane_step_sha",
               "anchor_randomness", "beacon", "init_state_sha", "receipt_min", "params_sha", "closer",
               "det_classes", "operators", "stakes") + PARAM_KEYS


def check_anchor_binding(hd, anchor):
    """The header is bound to `anchor`: same campaign and round, anchor_sha, lane step, randomness, and the header's
    miner set is the anchor's round_miners."""
    check_anchor(anchor, hd["campaign"], hd["r"])
    if hd["anchor_sha"] != anchor_sha(anchor) or hd["lane_step_sha"] != anchor["lane_step_sha"] \
            or hd["anchor_randomness"] != anchor["randomness"]:
        raise ValueError("header is not bound to this anchor")
    if hd["miner_set_sha"] != miner_set_sha(round_miners(anchor, hd["validators"])):
        raise ValueError("header miner set is not the anchor's round miners")
    if hd["det_classes"] != round_classes(anchor, hd["validators"]):
        raise ValueError("header det_classes are not the anchor's registered classes")
    if hd["operators"] != round_operators(anchor, hd["validators"]) \
            or hd["stakes"] != round_stakes(anchor, hd["validators"]):
        raise ValueError("header operators / stakes are not the anchor's registry entries")
    return True


def validate_header(hd, anchor=None):
    """Raise ValueError on any header that could break the integer bounds or the protocol rules: exact keys, a valid
    parameter set hashing to params_sha, every derived field (beacon from the anchor randomness, closer, init id,
    receipt_min) re-derived. With `anchor` (the round's external anchor), also check the header is bound to it."""
    if not isinstance(hd, dict) or hd.get("v") != VERSION_TAG:
        raise ValueError("unknown header version")
    if sorted(hd) != sorted(HEADER_KEYS):
        raise ValueError("header keys differ from the protocol's (unknown or missing field)")
    p = params_of(hd)
    check_params(p)
    if not isinstance(hd["campaign"], str) or not _is_int(hd["r"]) or hd["r"] < 1:
        raise ValueError("bad header campaign / r")
    if hd["params_sha"] != params_sha(hd["campaign"], p):
        raise ValueError("header parameters do not hash to its params_sha")
    for f in ("theta_root", "anchor_sha", "lane_step_sha", "anchor_randomness", "miner_set_sha"):
        if not _is_hex64(hd[f]):
            raise ValueError("header %s must be 64 lower-case hex" % f)
    if hd["init_state_sha"] != init_state_id(hd["param_spec"]):
        raise ValueError("init_state_sha is not the documented fresh init of the param_spec")
    if hd["receipt_min"] != len(hd["validators"]) // 2 + 1:
        raise ValueError("receipt_min is the protocol constant floor(n/2)+1")
    if hd["beacon"] != _beacon(hd["campaign"], hd["r"], hd["anchor_randomness"]):
        raise ValueError("beacon is not derived from (campaign, r, anchor randomness)")
    if hd["closer"] != derive_closer(hd["beacon"], hd["validators"]):
        raise ValueError("closer is not derived from the beacon")
    dc = hd["det_classes"]
    if not isinstance(dc, dict) or not all(isinstance(m, str) for m in dc) \
            or miner_set_sha(sorted(dc)) != hd["miner_set_sha"]:
        raise ValueError("header det_classes must map exactly the round's miners")
    _check_class_map(dc, sorted(dc), "header det_classes")
    _check_operator_map(hd["operators"], sorted(dc), "header operators")
    _check_stake_map(hd["stakes"], sorted(dc), "header stakes")
    if anchor is not None:
        check_anchor_binding(hd, anchor)
    return True


def header_sha(hd):
    return _sha(canonical(hd))


def sign_header(acct, hd):
    return {"header": hd, "signer": acct.address.lower(), "sig": _sign(acct, hd, HEADER_DOMAIN)}


def header_signer(env):
    return _recover(canonical(env["header"]), env["sig"], HEADER_DOMAIN)


def check_header_sig(hd, sig):
    """The header must be signed (canonical signature) by its closer of record (derived from the beacon)."""
    if not sig_canonical(sig) or _recover(canonical(hd), sig, HEADER_DOMAIN) != hd["closer"]:
        raise ValueError("header is not signed by its closer of record")
    return True


# ------------------------------------------------------------------------------------------------ P1 assignment
def _rank(hd, miner):
    return hashlib.sha256(("%s|%s|%d|%s|%s" % (ROLE_TAG, hd["campaign"], hd["r"], hd["beacon"], canon_addr(miner)))
                          .encode()).hexdigest()


def _draw(hd, tag, key, cands):
    """A beacon-UNIFORM draw among `cands` (review fix 2026-11-30, items 1 and 5): the candidate with the lowest
    H(DRAW_TAG | campaign | r | beacon | tag | key | miner). Independent of the contributor ranking, so no candidate is
    'best-ranked' for a seat; the beacon comes from the external anchor, so nobody chooses the draw."""
    return min(cands, key=lambda m: _sha(canonical([DRAW_TAG, hd["campaign"], int(hd["r"]), hd["beacon"], str(tag),
                                                    str(key), m])))


def exact_classes(hd, miners):
    """The det_classes that are EXACT-ELIGIBLE this round: at least min_class_operators DISTINCT operators (header
    operators) with a positive stake among `miners`. A class below that bar (a private Sybil class, a singleton GPU)
    gets only screen-tier seats (review fix 2026-11-30, item 1: exact is only as strong as operator distinctness)."""
    cls, op, stk = hd["det_classes"], hd["operators"], hd["stakes"]
    ops = {}
    for m in miners:
        if stk[m] > 0:
            ops.setdefault(cls[m], set()).add(op[m])
    return {c for c, s in ops.items() if len(s) >= hd["min_class_operators"]}


def _assign(hd, ms, screen_cap):
    """One assignment pass (see assign_roles). Returns (roles, number of exact seats)."""
    k, cls, op = hd["k"], hd["det_classes"], hd["operators"]
    rank = {m: i for i, m in enumerate(ms)}
    ex = exact_classes(hd, ms)
    free = list(ms)
    seats, used_ops, per_cls, n_screen = [], set(), {}, 0
    for m in ms:
        if len(seats) >= k:
            break
        if m not in free or op[m] in used_ops or per_cls.get(cls[m], 0) >= hd["max_seats_per_class"]:
            continue
        st = None
        if cls[m] in ex:
            cands = [x for x in free if cls[x] == cls[m] and op[x] != op[m]]
            if cands:
                rep = _draw(hd, "replica", m, cands)
                free.remove(rep)
                st = {"c": m, "rep": rep, "tier": "exact"}
        if st is None and n_screen < screen_cap and any(cls[x] != cls[m] and op[x] != op[m] for x in free):
            st = {"c": m, "rep": None, "tier": "screen"}
            n_screen += 1
        if st is not None:
            free.remove(m)
            seats.append(st)
            used_ops.add(op[m])
            per_cls[cls[m]] = per_cls.get(cls[m], 0) + 1
    for st in seats:                                     # a screen seat's (necessary) cross-class replica
        if st["tier"] == "screen":
            cands = [x for x in free if cls[x] != cls[st["c"]] and op[x] != op[st["c"]]]
            if cands:
                st["rep"] = _draw(hd, "screen-replica", st["c"], cands)
                free.remove(st["rep"])
    for st in seats:
        if st["rep"] is None:                            # no cross-class miner left: the seat cannot be checked
            free.append(st["c"])
    seats = [st for st in seats if st["rep"] is not None]
    free.sort(key=lambda m: rank[m])
    out = {}
    for i, st in enumerate(seats):
        out[st["c"]] = ("contributor", i + 1)
        out[st["rep"]] = ("replica", i + 1)
    for _ in range(hd["n_agg"]):
        out[free.pop(0)] = ("aggregator", 0)
    for i, st in enumerate(seats):                       # an exact seat's cross-class SCREENER (role "replica")
        if st["tier"] == "exact":
            cands = [x for x in free if cls[x] != cls[st["c"]] and op[x] not in (op[st["c"]], op[st["rep"]])]
            if cands:
                st["scr"] = _draw(hd, "screener", st["c"], cands)
                free.remove(st["scr"])
                out[st["scr"]] = ("replica", i + 1)
    for i, st in enumerate(seats):                       # an exact seat's optional in-class AUDITOR (third operator)
        if st["tier"] == "exact":
            bad = {op[st["c"]], op[st["rep"]]} | ({op[st["scr"]]} if st.get("scr") else set())
            cands = [x for x in free if cls[x] == cls[st["c"]] and op[x] not in bad]
            if cands:
                aud = _draw(hd, "auditor", st["c"], cands)
                free.remove(aud)
                out[aud] = ("auditor", i + 1)
    backed = list(range(1, len(seats) + 1)) or list(range(1, k + 1))
    for j, m in enumerate(free):
        out[m] = ("spare", backed[j % len(backed)])
    return out, sum(1 for st in seats if st["tier"] == "exact")


def assign_roles(beacon, round_header, miners):
    """{miner: (role, seat)}. Deterministic in the beacon over the registered set (design P1), the header's
    det_classes, operators and stakes. Review fix 2026-11-30 (items 1, 4, 5): no checker is ever "best-ranked" and no
    operator ever checks itself.
      1. CONTRIBUTOR SEATS: walking the miners in H(beacon || miner) rank order, a miner m becomes the contributor of the
         next seat (up to K) unless its OPERATOR already holds a contributor seat this round (max 1 per operator) or
         its class already holds max_seats_per_class seats. Its seat is tier "exact" if m's class is EXACT-ELIGIBLE
         (exact_classes: >= min_class_operators distinct staked operators) and an unplaced class-mate of ANOTHER
         operator exists: that seat's in-class REPLICA is drawn beacon-uniformly (_draw) among them. Otherwise the
         seat is tier "screen" if fewer than the screen cap screen seats exist and a cross-class miner of another
         operator is unplaced; else m stays available for the roles below.
         SCREEN CAP: max_screen_seats when the round has at least one exact seat; K when it has none (a fleet of
         singleton classes, like a 5090 + a 4060, still fills its seats, as screen seats).
      2. SCREEN REPLICAS: each screen seat's replica is drawn beacon-uniformly among unplaced miners of ANOTHER class
         and ANOTHER operator (never best-ranked); a screen seat with none left is removed (its miner stays free).
      3. AGGREGATORS: the next n_agg unplaced miners in rank order (seat 0).
      4. SCREENERS: each exact seat also gets a cross-class SCREENER (role "replica" of that seat, identified by its
         class differing from the contributor's), drawn among unplaced miners of another class and of an operator
         that is neither the holder's nor the in-class replica's. With none left, the seat has no screener and can
         only be included UNVERIFIED.
      5. AUDITORS: each exact seat may get an in-class AUDITOR of a THIRD distinct operator (beacon-uniform draw). It
         only attributes evidence on a mismatch (which of three disagrees); it never includes a seat or faults anyone.
      6. SPARES: the rest; spare j backs the j-th filled seat (mod their number; all K seats if none is filled).
    `beacon` must equal the header's beacon and `miners` must hash to the header's frozen miner_set_sha (round_miners
    of the round's anchor). Needs >= 2K + n_agg distinct miners (a smaller anchor registry is a no-round)."""
    hd = round_header
    if str(beacon) != hd["beacon"]:
        raise ValueError("beacon does not match the round header")
    if miner_set_sha(miners) != hd["miner_set_sha"]:
        raise ValueError("miner set does not match the header's frozen miner_set_sha")
    ms = sorted(canon_addr_set(miners), key=lambda m: _rank(hd, m))     # ranks over canonical addresses only
    k = hd["k"]
    if len(ms) < 2 * k + hd["n_agg"]:
        raise ValueError("need >= 2K + n_agg = %d miners, have %d" % (2 * k + hd["n_agg"], len(ms)))
    out, n_exact = _assign(hd, ms, min(hd["max_screen_seats"], k))
    if n_exact == 0:
        out, _ = _assign(hd, ms, k)                      # item 4: no exact seat -> screen seats up to K
    return out


def seat_checkers(hd, roles):
    """{seat: {"contributor", "replica" (in-class, or None), "screen" (cross-class replica / screener, or None),
    "auditor" (or None)}} for every seat with a contributor. A seat's replicas are told apart by class: a replica in
    the contributor's det_class is its in-class replica, one in another class its screen replica."""
    cls = hd["det_classes"]
    out = {s: {"contributor": m, "replica": None, "screen": None, "auditor": None}
           for m, (role, s) in roles.items() if role == "contributor"}
    for m, (role, s) in roles.items():
        if s in out and role == "replica":
            out[s]["replica" if cls.get(m) == cls.get(out[s]["contributor"]) else "screen"] = m
        elif s in out and role == "auditor":
            out[s]["auditor"] = m
    return out


def seat_tiers(hd, roles):
    """{seat: "exact" | "screen"} for every seat with a contributor: "exact" iff the seat has an in-class replica
    (seat_checkers). Empty seats are absent."""
    return {s: ("exact" if c["replica"] else "screen") for s, c in sorted(seat_checkers(hd, roles).items())}


def seat_feasibility(params, anchor, trials=16):
    """Genesis check (review fix 2026-11-30, item 4): can rounds of this fleet reach the close quorum under `params`?
    Runs the role assignment over `trials` synthetic beacons on the anchor's registry and returns {"need", "min_seats",
    "max_seats", "exact_classes", "ok", "warnings"}; ok iff every trial fills >= need = ceil(q_min x K) seats.
    make_config(..., anchor=...) REFUSES a config whose fleet is infeasible."""
    check_params(params)
    check_anchor(anchor)
    miners = round_miners(anchor, params["validators"])
    need = -(-params["q_min_ppm"] * params["k"] // 1_000_000)
    warn = []
    if len(miners) < min_miners(params):
        return {"need": need, "min_seats": 0, "max_seats": 0, "exact_classes": 0, "ok": False,
                "warnings": ["registry below 2K + n_agg: every round is a no-round"]}
    hd = dict(params, campaign=anchor["campaign"], r=anchor["r"], det_classes=round_classes(anchor, params["validators"]),
              operators=round_operators(anchor, params["validators"]),
              stakes=round_stakes(anchor, params["validators"]))
    counts, n_ex = [], 0
    for t in range(int(trials)):
        hd["beacon"] = _sha(canonical(["nrh-shared-round-feasibility/1", anchor["randomness"], t]))
        ms = sorted(miners, key=lambda m: _rank(hd, m))
        roles, ne = _assign(hd, ms, min(params["max_screen_seats"], params["k"]))
        if ne == 0:
            roles, ne = _assign(hd, ms, params["k"])
        counts.append(sum(1 for ro, _ in roles.values() if ro == "contributor"))
        n_ex = max(n_ex, ne)
    ex = len(exact_classes(hd, miners))
    if ex == 0:
        warn.append("no exact-eligible class (< min_class_operators staked operators): every seat is screen-only "
                    "and every lineage unverified")
    if ex and need > params["max_seats_per_class"] * ex + params["max_screen_seats"]:
        warn.append("quorum may need screen seats beyond max_screen_seats when exact seats exist")
    if min(counts) < need:
        warn.append("some rounds cannot reach the quorum (%d < %d seats)" % (min(counts), need))
    return {"need": need, "min_seats": min(counts), "max_seats": max(counts), "exact_classes": ex,
            "ok": min(counts) >= need, "warnings": warn}


def seat_rows(epoch_beacon, n_rows, hd, seat):
    """Row indices for (round, seat): rows [off, off + H*rps) of the epoch's beacon-permuted row order, wrapping.
    `epoch_beacon` must be the header's (bound field). off = ((r * K) + seat - 1) * H * rps."""
    if str(epoch_beacon) != hd["epoch_beacon"]:
        raise ValueError("epoch_beacon is not the header's")
    order = sorted(range(int(n_rows)),
                   key=lambda i: hashlib.sha256(("%s|%s|%d" % (ROW_TAG, epoch_beacon, i)).encode()).digest())
    span = hd["h_steps"] * hd["rows_per_step"]
    off = ((hd["r"] * hd["k"]) + int(seat) - 1) * span
    return [order[(off + j) % int(n_rows)] for j in range(span)]


# ------------------------------------------------------------------------------------------------ fixed point
def to_fixed(delta_bf16_u16, scale_exp=DEFAULT_SCALE_EXP, elem_clip_exp=DEFAULT_ELEM_CLIP_EXP):
    """bf16 leaf {name: uint16} -> {name: int64} at 2^-scale_exp, round-half-even, clamped per element to
    +-2^(scale_exp - elem_clip_exp). NaN / inf (exponent all ones) -> ValueError (invalid leaf)."""
    lim = float(1 << (scale_exp - elem_clip_exp))
    out = {}
    for k in sorted(delta_bf16_u16):
        u = np.asarray(delta_bf16_u16[k], dtype=np.uint16)
        if np.any((u & np.uint16(0x7F80)) == np.uint16(0x7F80)):
            raise ValueError("leaf %r holds NaN/inf" % k)
        x = bf16_to_fp32(u).astype(np.float64) * float(1 << scale_exp)   # exact (power-of-two scale)
        np.clip(x, -lim, lim, out=x)
        out[k] = np.round(x).astype(np.int64)
    return out


def _flat(fx):
    return np.concatenate([np.asarray(fx[k], dtype=np.int64).ravel() for k in sorted(fx)]) if fx \
        else np.zeros(0, np.int64)


_CHUNK = 1 << 20


def dot_exact(a, b):
    """Exact integer dot product of two int64 vectors with |x| <= 2^37 (checked). Split x = hi*2^20 + lo; every
    partial sum over a 2^20 chunk fits int64. Returns a Python int. Order-independent by construction."""
    a = np.asarray(a, np.int64).ravel()
    b = np.asarray(b, np.int64).ravel()
    if a.shape != b.shape:
        raise ValueError("shape mismatch")
    if a.size and (int(np.abs(a).max()) > (1 << 37) or int(np.abs(b).max()) > (1 << 37)):
        raise ValueError("dot_exact needs |x| <= 2^37")
    tot = 0
    for s in range(0, a.size, _CHUNK):
        x, y = a[s:s + _CHUNK], b[s:s + _CHUNK]
        xh, xl = x >> 20, x & ((1 << 20) - 1)
        yh, yl = y >> 20, y & ((1 << 20) - 1)
        tot += (int(np.sum(xh * yh)) << 40) + ((int(np.sum(xh * yl)) + int(np.sum(xl * yh))) << 20) \
            + int(np.sum(xl * yl))
    return tot


def norm2_fixed(fx):
    """Exact squared L2 norm (Python int) of a fixed-point leaf dict."""
    v = _flat(fx)
    return dot_exact(v, v)


def clip_fixed(fx, tau_int):
    """Norm clip in fixed point: if ||x|| > tau, x' = trunc(x * (tau / ||x||)) elementwise (truncation toward zero, so
    ||x'|| <= tau exactly). Returns (x', clipped)."""
    n2 = norm2_fixed(fx)
    tau = int(tau_int)
    if tau < 0:
        raise ValueError("tau < 0")
    if n2 <= tau * tau:
        return {k: np.asarray(v, np.int64).copy() for k, v in fx.items()}, False
    nrm = math.isqrt(n2)
    while nrm * nrm < n2:            # ceil sqrt, so the factor never exceeds tau/||x||
        nrm += 1
    f = tau / nrm if nrm else 0.0
    out = {k: np.trunc(np.asarray(v, np.int64).astype(np.float64) * f).astype(np.int64) for k, v in fx.items()}
    return out, True


def round_tau(hd, committed_norm2s):
    """tau_int = floor(beta * sqrt(lower median of the committed squared norms)). Deterministic integer rule."""
    ns = sorted(int(x) for x in committed_norm2s)
    if not ns:
        return 0
    med = ns[(len(ns) - 1) // 2]
    bn, bd = hd["clip_beta"]
    return (math.isqrt(med) * bn) // bd


# ------------------------------------------------------------------------------------------------ signed objects
COMMIT_KEYS = ("v", "campaign", "r", "header_sha", "seat", "role", "signer", "commit_hash", "norm2", "rows",
               "start_state_sha", "state_after_sha", "for_holder", "det_class")
REVEAL_KEYS = ("v", "header_sha", "r", "seat", "role", "signer", "commit_id", "leaf_sha", "salt")
_OBJ = {"commit": (COMMIT_KEYS, COMMIT_DOMAIN, ("header_sha", "commit_hash", "start_state_sha", "state_after_sha",
                                                 "det_class"),
                   ("r", "seat", "rows"), ("v", "campaign", "role", "norm2", "for_holder")),
        "reveal": (REVEAL_KEYS, REVEAL_DOMAIN, ("header_sha", "commit_id", "leaf_sha"), ("r", "seat"),
                   ("v", "role", "salt"))}


def obj_id(obj):
    """Content address of a signed commit or reveal: sha256 of its canonical BODY (which names the signer). The
    signature and any wrapper fields are NOT part of the id, so re-encoding a signed object never makes a new one."""
    return _sha(canonical(["nrh-shared-round-obj/1", obj["body"]]))


def object_problem(obj, kind):
    """None if `obj` is a well-formed signed object of `kind` ("commit" | "reveal"): exactly the protocol's keys and
    types, signer named identically outside and inside the body, a CANONICAL signature that recovers to that signer.
    Otherwise the refusal reason."""
    keys, domain, hexf, intf, strf = _OBJ[kind]
    if not isinstance(obj, dict) or sorted(obj) != ["body", "sig", "signer"]:
        return "malformed"
    b = obj["body"]
    if not isinstance(b, dict) or sorted(b) != sorted(keys):
        return "malformed"
    if not is_canon_addr(b["signer"]) or obj["signer"] != b["signer"]:          # canonical signer only (round 3)
        return "malformed"
    if not all(_is_hex64(b[f]) for f in hexf) or not all(_is_int(b[f]) for f in intf) \
            or not all(isinstance(b[f], str) for f in strf):
        return "malformed"
    if kind == "commit" and _DEC.fullmatch(b["norm2"]) is None:
        return "malformed"
    if not sig_canonical(obj["sig"]):
        return "noncanonical_signature"
    who = _recover(canonical(b), obj["sig"], domain)
    if who is None or who != b["signer"].lower():
        return "bad_signature"
    return None


def _pick(objs, kind):
    """{id: (a well-formed copy or None, reason, signer named in the body)}: every supplied copy grouped under its canonical id; a valid copy
    wins (all valid copies share one body), so a malformed duplicate can never shadow the real object."""
    groups = {}
    for o in objs:
        try:
            oid = obj_id(o)
        except Exception:
            continue                                       # no canonical body: no receipt can name it
        groups.setdefault(oid, []).append(o)
    out = {}
    for oid, lst in groups.items():
        best, reasons = None, []
        for o in lst:
            why = object_problem(o, kind)
            if why is None:
                best = o
                break
            reasons.append(why)
        out[oid] = (best, None if best is not None else sorted(reasons)[0], _body_signer(lst[0]))
    return out


def _body_signer(o):
    try:
        return str(o["body"]["signer"])
    except Exception:
        return ""


# ------------------------------------------------------------------------------------------------ P3 commit / P4 reveal
def commit_hash(leaf_sha_hex, signer, salt):
    """The commitment H(tag | leaf_sha | signer | salt). Binding the signer means nobody can re-sign another miner's
    public commit and later open it; the salt means the leaf hash itself is not public before the reveal."""
    return _sha(canonical(["nrh-shared-round-commit/2", str(leaf_sha_hex), str(signer), str(salt)]))


def commit_body(hd, seat, role, delta_u16, rows, start_state_sha, salt, signer, state_after_sha, for_holder="",
                det_class=None):
    fx = to_fixed(delta_u16, hd["scale_exp"], hd["elem_clip_exp"])
    dc = hd["det_classes"].get(str(signer), "") if det_class is None else det_class
    return {"v": VERSION_TAG, "campaign": hd["campaign"], "r": hd["r"], "header_sha": header_sha(hd),
            "seat": int(seat), "role": str(role), "signer": str(signer),
            "commit_hash": commit_hash(leaf_sha(delta_u16), signer, salt),
            "norm2": str(norm2_fixed(fx)), "rows": int(rows), "start_state_sha": str(start_state_sha),
            "state_after_sha": str(state_after_sha), "for_holder": str(for_holder), "det_class": str(dc)}


def make_commit(acct, hd, seat, role, delta_u16, rows, start_state_sha, salt, state_after_sha, for_holder="",
                det_class=None):
    """Signed COMMIT {r, seat, role, signer, commit_hash = H(leaf_sha|signer|salt), norm2 (exact int as decimal
    string), rows, start_state_sha (the state the leaf was trained from: for a contributor or spare, its BOUND ledger
    state; for a replica, the seat holder's), state_after_sha (the state after the H steps; for a holder it becomes its
    next bound state; for a replica, its OWN after-state, the reference the holder's is checked against),
    for_holder (a replica or auditor: the canonical address of the holder it recomputed for; holders: ""),
    det_class (the signer's determinism class; default: its class in the header's det_classes; a commit whose class
    differs from the registry's is refused)}. Signer is the canonical (lower-case) address. Keep `salt` private
    until the reveal (after D1)."""
    who = acct.address.lower()
    fh = canon_addr(for_holder) if role in ("replica", "auditor") else str(for_holder)
    body = commit_body(hd, seat, role, delta_u16, rows, start_state_sha, salt, who, state_after_sha, fh, det_class)
    return {"body": body, "signer": who, "sig": _sign(acct, body, COMMIT_DOMAIN)}


def _role_of(roles, who):
    if roles is None:
        return None
    low = {str(m).lower(): v for m, v in roles.items()}
    return low.get(str(who).lower())


def verify_commit(c, hd, roles=None):
    """(ok, reason). Well-formed and canonically signed; for this header; the signer holds that (role, seat) under
    assign_roles (if `roles` given; spares only for the seat they back); rows == H x rows_per_step."""
    why = object_problem(c, "commit")
    if why:
        return False, why
    b = c["body"]
    if b["v"] != VERSION_TAG or b["header_sha"] != header_sha(hd) or b["r"] != hd["r"] \
            or b["campaign"] != hd["campaign"]:
        return False, "wrong_round"
    if b["role"] not in ("contributor", "replica", "auditor", "spare") or not 1 <= b["seat"] <= hd["k"]:
        return False, "bad_role_or_seat"
    rec = b["role"] in ("replica", "auditor")
    if (rec and not is_canon_addr(b["for_holder"])) or (not rec and b["for_holder"] != ""):
        return False, "bad_for_holder"
    if roles is not None:
        held = _role_of(roles, b["signer"])
        if held is None or tuple(held) != (b["role"], b["seat"]):
            return False, "not_assigned"
    if b["det_class"] != hd["det_classes"].get(b["signer"]):
        return False, "det_class_mismatch"
    if b["rows"] != hd["h_steps"] * hd["rows_per_step"]:
        return False, "wrong_rows"
    return True, "ok"


def make_reveal(acct, hd, commit, delta_u16, salt):
    """Signed REVEAL {commit_id (the commit's canonical body id), leaf_sha, salt} (design P4)."""
    b = commit["body"]
    body = {"v": VERSION_TAG, "header_sha": header_sha(hd), "r": hd["r"], "seat": b["seat"], "role": b["role"],
            "signer": acct.address.lower(), "commit_id": obj_id(commit), "leaf_sha": leaf_sha(delta_u16),
            "salt": str(salt)}
    return {"body": body, "signer": acct.address.lower(), "sig": _sign(acct, body, REVEAL_DOMAIN)}


def opening_problem(rv, commit, hd):
    """None iff `rv` is a well-formed reveal by the commit's signer that names that commit and opens its commit_hash."""
    why = object_problem(rv, "reveal")
    if why:
        return why
    b, cb = rv["body"], commit["body"]
    if b["signer"].lower() != str(cb["signer"]).lower():
        return "bad_signature"
    if b["v"] != VERSION_TAG or b["header_sha"] != header_sha(hd) or b["r"] != hd["r"] \
            or b["commit_id"] != obj_id(commit) or b["seat"] != cb["seat"] or b["role"] != cb["role"]:
        return "wrong_commit"
    if commit_hash(b["leaf_sha"], cb["signer"], b["salt"]) != cb["commit_hash"]:
        return "commit_hash_mismatch"
    return None


def verify_reveal(rv, commit, hd, delta_u16):
    """(ok, reason). opening_problem, then the leaf bytes hash to leaf_sha, match the header's param_spec EXACTLY, are
    finite, and carry the committed exact norm2."""
    why = opening_problem(rv, commit, hd)
    if why:
        return False, why
    if delta_u16 is None:
        return False, "leaf_missing"
    ok, why = spec_ok(hd["param_spec"], delta_u16)
    if not ok:
        return False, why
    if leaf_sha(delta_u16) != rv["body"]["leaf_sha"]:
        return False, "reveal_sha_mismatch"
    try:
        fx = to_fixed(delta_u16, hd["scale_exp"], hd["elem_clip_exp"])
    except ValueError:
        return False, "invalid_leaf"
    if str(norm2_fixed(fx)) != commit["body"]["norm2"]:
        return False, "norm2_mismatch"
    return True, "ok"


# ------------------------------------------------------------------------------------------------ receipts
RECEIPT_KINDS = ("commit", "reveal", "leaf", "blob")
RECEIPT_KEYS = ("v", "header_sha", "r", "kind", "obj", "t", "validator")


def make_receipt(acct, hd, kind, obj, t):
    """A validator's signed RECEIPT: it held object `obj` at round-clock time t. `obj` is a commit/reveal canonical id
    (obj_id), a leaf_sha (kind "leaf": it holds the leaf BYTES) or a state-blob sha (kind "blob": it holds the
    BYTES). Windows: commit and blob t <= D1; reveal D1 < t <= D3 (refused if a quorum saw it at or before D1); leaf
    t <= D3. Receipts with t > D3 + receipt_grace are never part of the round record."""
    if kind not in RECEIPT_KINDS:
        raise ValueError("unknown receipt kind")
    body = {"v": VERSION_TAG, "header_sha": header_sha(hd), "r": hd["r"], "kind": kind, "obj": str(obj),
            "t": int(t), "validator": acct.address.lower()}
    return {"body": body, "sig": _sign(acct, body, RECEIPT_DOMAIN)}


def receipt_id(rc):
    """Content address of a receipt: sha256 of its canonical BODY (the signature is not part of it)."""
    return _sha(canonical(["nrh-shared-round-receipt/1", rc["body"]]))


def receipt_signer(rc):
    try:
        return _recover(canonical(rc["body"]), rc["sig"], RECEIPT_DOMAIN)
    except Exception:
        return None


def receipt_problem(hd, rc):
    """None iff `rc` is a valid receipt of this round: exact keys, canonical signature by a member of the header's
    validator set, t <= D3 + receipt_grace."""
    if not isinstance(rc, dict) or sorted(rc) != ["body", "sig"] or not isinstance(rc["body"], dict) \
            or sorted(rc["body"]) != sorted(RECEIPT_KEYS):
        return "malformed"
    b = rc["body"]
    if b["v"] != VERSION_TAG or b["header_sha"] != header_sha(hd) or b["r"] != hd["r"] \
            or b["kind"] not in RECEIPT_KINDS or not _is_hex64(b["obj"]) or not _is_int(b["t"]) \
            or not isinstance(b["validator"], str) or b["validator"] not in hd["validators"]:
        return "malformed"
    if b["t"] > hd["d_close"] + hd["receipt_grace"]:
        return "after_cutoff"
    if not sig_canonical(rc["sig"]):
        return "noncanonical_signature"
    if receipt_signer(rc) != b["validator"]:
        return "bad_signature"
    return None


def receipt_set(hd, receipts):
    """The valid receipts of this round, de-duplicated by receipt_id and sorted by it."""
    out = {}
    for rc in receipts:
        if receipt_problem(hd, rc) is None:
            out.setdefault(receipt_id(rc), rc)
    return [out[k] for k in sorted(out)]


def receipt_index(hd, receipts):
    """{(kind, obj): {validator: [earliest t]}} over receipt_set(hd, receipts): a validator's receipt says WHEN it first
    held the object, so only its earliest valid receipt per (kind, obj) counts (round 4)."""
    idx = {}
    for rc in receipt_set(hd, receipts):
        b = rc["body"]
        cur = idx.setdefault((b["kind"], b["obj"]), {})
        cur[b["validator"]] = [min(cur.get(b["validator"], [b["t"]])[0], b["t"])]
    return idx


def referenced_objects(hd, commits, reveals):
    """{(kind, obj)} the round record REFERENCES: the canonical id of every supplied commit and reveal, the leaf_sha
    every supplied reveal names (kind "leaf") and every non-init start / after state sha every supplied commit names
    (kind "blob"). A receipt for anything else is junk."""
    init = hd["init_state_sha"]
    ref = set()
    for kind, objs in (("commit", commits), ("reveal", reveals)):
        for o in objs:
            try:
                oid, b = obj_id(o), o["body"]
            except Exception:
                continue
            ref.add((kind, oid))
            if not isinstance(b, dict):
                continue
            if kind == "reveal" and _is_hex64(b.get("leaf_sha")):
                ref.add(("leaf", b["leaf_sha"]))
            if kind == "commit":
                for f in ("start_state_sha", "state_after_sha"):
                    if _is_hex64(b.get(f)) and b[f] != init:
                        ref.add(("blob", b[f]))
    return ref


def canonical_receipts(hd, receipts, commits, reveals):
    """The CANONICAL BOUNDED receipt set of a round record (round 4, finding 1). From the valid receipts of this round
    (receipt_problem None) keep: only receipts for objects the record REFERENCES (referenced_objects); at most ONE per
    (validator, kind, obj), the EARLIEST t (ties: lowest receipt id); and only for objects receipted by a validator
    QUORUM. Every rule of the round counts >= receipt_min distinct validators, so a minority's receipts never change an
    outcome: dropping them makes junk receipts (one validator, arbitrary objects) inert. Size <= len(validators) x
    len(referenced quorum objects). Sorted by receipt id. Receipt ids feed NO randomness (the beacon is anchored)."""
    ref = referenced_objects(hd, commits, reveals)
    best = {}
    for rc in receipts:
        if receipt_problem(hd, rc) is not None:
            continue
        b = rc["body"]
        if (b["kind"], b["obj"]) not in ref:
            continue
        k = (b["validator"], b["kind"], b["obj"])
        cur = best.get(k)
        if cur is None or (b["t"], receipt_id(rc)) < (cur["body"]["t"], receipt_id(cur)):
            best[k] = rc
    n = {}
    for (_, kind, obj) in best:
        n[(kind, obj)] = n.get((kind, obj), 0) + 1
    out = [rc for (_, kind, obj), rc in best.items() if n[(kind, obj)] >= hd["receipt_min"]]
    if len(out) > len(hd["validators"]) * len(ref):
        raise AssertionError("canonical receipt set exceeds its bound")
    return sorted(out, key=receipt_id)


def _n_in(idx, kind, obj, lo, hi):
    """Distinct validators with a receipt for (kind, obj) at a time t with lo < t <= hi (None = unbounded)."""
    n = 0
    for ts in idx.get((kind, obj), {}).values():
        if any((lo is None or t > lo) and (hi is None or t <= hi) for t in ts):
            n += 1
    return n


# ------------------------------------------------------------------------------------------------ P5 aggregation tree
def _check_sum_bound(leaves):
    m = 0
    for fx in leaves:
        for v in fx.values():
            v = np.asarray(v, np.int64)
            if v.size:
                m = max(m, int(np.abs(v).max()))
    if m * max(1, len(leaves)) >= (1 << 63):
        raise OverflowError("sum of %d leaves with max |x| %d could overflow int64" % (len(leaves), m))


def partial_hash(int_sum):
    return PA._partial_hash(int_sum, sorted(int_sum))


def aggregate_tree(leaves, fanin, *, sign_with=None, round_tag=""):
    """Integer tree sum of fixed-point leaves (list of {name: int64}) with fan-in `fanin` (>= 2). Returns {"root_sum",
    "count", "root_sha", "levels"}. Raises OverflowError if the bound could be broken."""
    if int(fanin) < 2:
        raise ValueError("fanin >= 2")
    leaves = list(leaves)
    _check_sum_bound(leaves)
    nodes = [({k: np.asarray(v, np.int64) for k, v in fx.items()}, 1) for fx in leaves]
    shas = [partial_hash(s) for s, _ in nodes]
    levels = [[{"level": 0, "index": i, "child_shas": [], "count": 1, "sum_sha": shas[i]}
               for i in range(len(nodes))]]
    while len(nodes) > 1:
        nxt, nshas, lvl = [], [], []
        for gi, s in enumerate(range(0, len(nodes), int(fanin))):
            grp = nodes[s:s + int(fanin)]
            tot = PA.combine_partials(grp)
            sha = partial_hash(tot[0])
            p = {"level": len(levels), "index": gi, "child_shas": shas[s:s + int(fanin)], "count": tot[1],
                 "sum_sha": sha}
            if sign_with is not None:
                p = sign_partial(sign_with, p, round_tag)
            nxt.append(tot)
            nshas.append(sha)
            lvl.append(p)
        nodes, shas = nxt, nshas
        levels.append(lvl)
    root_sum, count = nodes[0] if nodes else ({}, 0)
    return {"root_sum": root_sum, "count": count, "root_sha": partial_hash(root_sum) if nodes else _sha(b""),
            "levels": levels}


def partial_body(p, round_tag):
    return {"round": str(round_tag), "level": p["level"], "index": p["index"], "child_shas": list(p["child_shas"]),
            "count": p["count"], "sum_sha": p["sum_sha"]}


def sign_partial(acct, p, round_tag):
    q = dict(p)
    q["round"] = str(round_tag)
    q["signer"] = acct.address
    q["sig"] = _sign(acct, partial_body(p, round_tag), PARTIAL_DOMAIN)
    return q


def partial_signer(p):
    try:
        who = _recover(canonical(partial_body(p, p.get("round", ""))), p["sig"], PARTIAL_DOMAIN)
    except Exception:
        return None
    if who is None:
        return None
    from eth_utils import to_checksum_address
    return to_checksum_address(who)


def merkle_root(hex_leaves):
    """Binary sha256 Merkle root over hex leaf hashes in the given order (odd node promoted). Empty -> sha256(b'')."""
    lvl = [bytes.fromhex(h) for h in hex_leaves]
    if not lvl:
        return _sha(b"")
    while len(lvl) > 1:
        nxt = []
        for i in range(0, len(lvl), 2):
            nxt.append(hashlib.sha256(lvl[i] + lvl[i + 1]).digest() if i + 1 < len(lvl) else lvl[i])
        lvl = nxt
    return lvl[0].hex()


# ------------------------------------------------------------------------------------------------ apply
def mean_float64(agg_int, count, scale_exp=DEFAULT_SCALE_EXP):
    """agg / (count * 2^scale) in float64; |agg| < 2^53 so the numerator is exact; one rounding per element."""
    d = float(int(count) * (1 << scale_exp))
    return {k: np.asarray(v, np.int64).astype(np.float64) / d for k, v in agg_int.items()}


def apply_aggregate(theta_fp32, agg_int, count, *, scale_exp=DEFAULT_SCALE_EXP, outer_lr=(1, 1)):
    """theta' = theta - outer_lr * agg / count (the runner's sign). IEEE float64 elementwise, then ONE cast to fp32.
    count == 0 -> theta unchanged (a void round never applies)."""
    if int(count) <= 0:
        return {k: np.asarray(v, np.float32).copy() for k, v in theta_fp32.items()}
    ln, ld = int(outer_lr[0]), int(outer_lr[1])
    d = float(int(count) * (1 << scale_exp) * ld)
    out = {}
    for k in sorted(theta_fp32):
        t = np.asarray(theta_fp32[k], np.float32).astype(np.float64)
        a = np.asarray(agg_int.get(k, np.zeros(t.shape, np.int64)), np.int64).astype(np.float64)
        if ln != 1:
            a = a * float(ln)        # exact: |agg| * ln < 2^53 is checked below
            if np.abs(a).max(initial=0.0) >= FLOAT64_EXACT:
                raise OverflowError("outer_lr numerator breaks float64 exactness")
        out[k] = (t - a / d).astype(np.float32)
    return out


# ------------------------------------------------------------------------------------------------ P6 close
class MissingObject(ValueError):
    """An object a validator QUORUM receipted (commit, reveal, leaf bytes or state bytes) was not supplied. Those bytes
    are held by the validators, so the round record given to the evaluator is incomplete; neither a closer nor a
    validator may decide the round from a subset. (Bytes WITHOUT a receipt quorum are the participant's fault and are
    refused, never raised.)"""


def _band_ok(hd, leaf_u16, rep_u16):
    from .shared_round_verify import band_check
    ok, _ = band_check(leaf_u16, rep_u16, scale_exp=hd["scale_exp"], elem_clip_exp=hd["elem_clip_exp"],
                       param_spec=hd["param_spec"], **hd["band"])
    return ok


def state_band_ok(hd, sa, sb):
    """DEPRECATED, UNUSED by the accept path since 2026-11-30 (E0 Part B: no valid per-element state band for a mixed
    fleet). Kept for its unit tests and the E0 tools; `hd["state_band"]` if present, else DEFAULT_STATE_BAND.
    The holder's after-state `sa` against the replica's `sb` (both parsed states). Round 4 (finding 4): compared PER
    ELEMENT in fp32 (no bf16 step, no fixed-point clamp, so neither tiny nor huge values can hide): equal step count
    t, the same names and shapes, every value finite, v >= 0 on both sides, and elementwise (IEEE float64, no
    reductions, so bit-identical everywhere) with the header's state_band (E0 placeholders):
        |v_a - v_b| <= 2^-v_atol_exp + v_rtol * max(v_a, v_b)
        |m_a - m_b| <= 2^-m_atol_exp + m_rtol * max(|m_a|, |m_b|) + m_vtol * sqrt(max(v_a, v_b))
    (an m difference small against sqrt(v), the Adam step's denominator, cannot move the step). Since v_rtol < 1,
    a v zeroed or blown up against an honest v above 2^-v_atol_exp always fails (the relative test works in the log sense: a factor > 1 / (1 - v_rtol) fails)."""
    if not _is_int(sa.get("t")) or sa.get("t") != sb.get("t"):
        return False
    band = hd.get("state_band", DEFAULT_STATE_BAND)
    for st in (sa, sb):
        if not isinstance(st.get("m"), dict) or not isinstance(st.get("v"), dict) or sorted(st["m"]) != sorted(st["v"]):
            return False
    if sorted(sa["m"]) != sorted(sb["m"]):
        return False
    f = lambda d, n: np.asarray(d, np.float32).astype(np.float64)     # noqa: E731
    for n in sorted(sb["m"]):
        ma, mb, va, vb = f(sa["m"][n], n), f(sb["m"][n], n), f(sa["v"][n], n), f(sb["v"][n], n)
        if not ma.shape == mb.shape == va.shape == vb.shape:
            return False
        if not all(np.all(np.isfinite(x)) for x in (ma, mb, va, vb)) or np.any(va < 0) or np.any(vb < 0):
            return False
        vmax = np.maximum(va, vb)
        if np.any(np.abs(va - vb) > math.ldexp(1.0, -band["v_atol_exp"]) + band["v_rtol_ppm"] / 1e6 * vmax):
            return False
        mtol = math.ldexp(1.0, -band["m_atol_exp"]) + band["m_rtol_ppm"] / 1e6 * np.maximum(np.abs(ma), np.abs(mb)) \
            + band["m_vtol_ppm"] / 1e6 * np.sqrt(vmax)
        if np.any(np.abs(ma - mb) > mtol):
            return False
    return True


def _refuse(refused, obj, signer, reason):
    refused.append({"obj": str(obj), "signer": str(signer), "reason": str(reason)})


def bound_state(hd, prev, miner):
    """(state_sha, t) the miner must start a holder seat from: its ledger entry in the previous record, or the
    header's fresh init (t = 0) on first appearance (or after its ledger was reset to the init id). A holder may
    ALWAYS declare the init id instead (round 3: a miner that lost its state rejoins from t = 0)."""
    e = prev["states"].get(canon_addr(miner))
    if e is None or e[0] == hd["init_state_sha"]:
        return hd["init_state_sha"], 0
    return e[0], e[1]


def evaluate_seats(hd, roles, prev, commits, reveals, receipts, leaves, blobs):
    """Shared by the closer (close_round) and every validator (shared_round_verify.rederive): a pure function of the
    published round record. commits / reveals: lists of signed objects; receipts: validator receipts; leaves:
    {leaf_sha: delta_u16}; blobs: {state_sha: bytes} (start states AND after-states); prev: the previous round's
    record (holds the state ledger). Returns (seats, faults, refused, updates, rset): seats[s] = {"leaf", "comp",
    "extra", "band", "after", "why", "cands", "tier", "screen", "screen_band", "auditor", "verified"[, "unverified"]},
    updates = [[miner, state_sha, t]] (ONLY seat holders of included seats, or a reset to the init id), rset = the
    frozen receipt set. Tiers (review fix 2026-11-30): EXACT = leaf_sha AND state_after_sha equality with the
    in-class replica (another operator); ANY mismatch DROPS the seat with seat_mismatch EVIDENCE (the auditor only
    attributes which of three disagrees; no fault); a matching pair is then screened by the cross-class SCREENER
    (header band; a failure drops the seat, no fault). SCREEN = the header band against a cross-class replica only.
    A seat is VERIFIED iff exact pair equal AND screener passed AND the start lineage is verified; every other
    included seat's after-state enters the ledger UNVERIFIED, and stays so (lineage) until a verified update from a
    verified start, or a rejoin from the fresh init."""
    need, d1, d3, H = hd["receipt_min"], hd["d_commit"], hd["d_close"], hd["h_steps"]
    init = hd["init_state_sha"]
    refused, faults = [], []
    cobjs, robjs = _pick(commits, "commit"), _pick(reveals, "reveal")
    for (kind, obj), vs in sorted(receipt_index(hd, receipts).items()):
        if len(vs) >= need and ((kind == "commit" and obj not in cobjs) or (kind == "reveal" and obj not in robjs)):
            raise MissingObject("%s %s is receipted by a validator quorum but was not supplied" % (kind, obj))
    rset = canonical_receipts(hd, receipts, commits, reveals)
    idx = {}
    for rc in rset:
        b = rc["body"]
        idx.setdefault((b["kind"], b["obj"]), {})[b["validator"]] = [b["t"]]
    acc = {}
    for cid in sorted(cobjs):
        if _n_in(idx, "commit", cid, None, None) < need:
            continue                                   # never receipted by a quorum: not part of the round record
        c, why, signer = cobjs[cid]
        if c is None:
            _refuse(refused, cid, signer, why)
            continue
        if _n_in(idx, "commit", cid, None, d1) < need:
            _refuse(refused, cid, signer, "commit_after_deadline")
            continue
        ok, why = verify_commit(c, hd, roles)
        if not ok:
            _refuse(refused, cid, signer, why)
            continue
        acc.setdefault((signer, c["body"]["seat"]), []).append((cid, c))
    good = {}
    for key in sorted(acc):
        lst = acc[key]
        if len(lst) > 1:                               # distinct ids = distinct bodies from one signer for one seat
            faults.append({"kind": "commit_equivocation", "signer": lst[0][1]["signer"], "seat": key[1],
                           "commits": sorted(cid for cid, _ in lst)})
            continue
        good[key] = lst[0]
    by_cid = {cid: c for cid, c in good.values()}
    opened = {}
    for rid in sorted(robjs):
        if _n_in(idx, "reveal", rid, None, None) < need:
            continue
        rv, why, signer = robjs[rid]
        if rv is None:
            _refuse(refused, rid, signer, why)
            continue
        if _n_in(idx, "reveal", rid, None, d1) >= need:
            _refuse(refused, rid, signer, "reveal_before_deadline")     # opened before D1: copyable
            continue
        if _n_in(idx, "reveal", rid, None, d3) < need:       # earliest receipts: held by a quorum by D3
            _refuse(refused, rid, signer, "reveal_after_deadline")
            continue
        b = rv["body"]
        c = by_cid.get(b["commit_id"])
        if c is None:
            _refuse(refused, rid, signer, "reveal_without_valid_commit")
            continue
        why = opening_problem(rv, c, hd)
        if why:
            _refuse(refused, rid, signer, why)
            continue
        if _n_in(idx, "leaf", b["leaf_sha"], None, d3) < need:      # bytes never made available by D3
            _refuse(refused, rid, signer, "leaf_unavailable")
            faults.append({"kind": "leaf_unavailable", "signer": b["signer"], "seat": b["seat"],
                           "commits": [b["commit_id"]]})
            continue
        d = leaves.get(b["leaf_sha"])
        if d is None:
            raise MissingObject("leaf %s is receipted by a validator quorum but was not supplied" % b["leaf_sha"])
        ok, why = verify_reveal(rv, c, hd, d)
        if not ok:
            _refuse(refused, rid, signer, why)
            continue
        opened[b["commit_id"]] = (rid, b["leaf_sha"])

    def state_problem(c):
        cb = c["body"]
        if cb["start_state_sha"] == init:
            return None, 0                              # the fresh init is always a valid start (rejoin, finding 8)
        exp, t = bound_state(hd, prev, cb["signer"])
        if cb["start_state_sha"] != exp:
            return "state_unbound", t
        if _n_in(idx, "blob", exp, None, d1) < need:
            return "state_unavailable", t
        blob = blobs.get(exp)
        if blob is None or state_sha(blob) != exp:
            raise MissingObject("state blob %s is receipted by a validator quorum but was not supplied" % exp)
        ok, why = check_state_blob(blob, hd["param_spec"], t)
        return (None if ok else "state_invalid_" + why), t

    def after_state(sha, t_exp):
        """(None, state) | (reason, None): an after-state must be published (receipted by D3), parse, match the spec
        and carry t = start t + H."""
        if sha == init:
            return "after_invalid", None
        if _n_in(idx, "blob", sha, None, d3) < need:
            return "after_unavailable", None
        blob = blobs.get(sha)
        if blob is None or state_sha(blob) != sha:
            raise MissingObject("state blob %s is receipted by a validator quorum but was not supplied" % sha)
        st, why = parse_state_blob(blob, hd["param_spec"])
        if st is None:
            return "after_invalid_" + why, None
        if st["t"] != t_exp:
            return "after_invalid_t_mismatch", None
        return None, st

    def cand(cid, c):
        cb = c["body"]
        return {"role": cb["role"], "signer": cb["signer"], "sha": opened[cid][1], "cid": cid,
                "state": cb["start_state_sha"], "after": cb["state_after_sha"]}

    chk = seat_checkers(hd, roles)
    cls, ops = hd["det_classes"], hd["operators"]
    prev_unv = set(prev["unverified"])
    seats, updates = {}, {}
    for s in range(1, hd["k"] + 1):
        mine = sorted(((cid, c) for (sg, seat), (cid, c) in good.items() if seat == s), key=lambda x: x[0])
        ch = chk.get(s, {})
        tier = ("exact" if ch.get("replica") else "screen") if ch else None
        prim_m = ch.get("replica") or ch.get("screen") if ch else None      # the seat's comparison replica
        scr_m = ch.get("screen") if tier == "exact" else None               # an exact seat's cross-class screener
        chk_ops = {ops[x] for x in (ch.get("replica"), ch.get("screen"), ch.get("auditor")) if x}
        contrib = [x for x in mine if x[1]["body"]["role"] == "contributor"]
        spares = sorted((x for x in mine if x[1]["body"]["role"] == "spare"),
                        key=lambda x: _rank(hd, x[1]["body"]["signer"]))
        spares = [x for x in spares if ops.get(x[1]["body"]["signer"]) not in chk_ops]   # never its own checker
        if tier == "exact":                             # only a class-mate of the replica can hold an exact seat
            spares = [x for x in spares if cls.get(x[1]["body"]["signer"]) == cls.get(prim_m)]
        reps = {x[1]["body"]["signer"]: x for x in mine if x[1]["body"]["role"] == "replica"}
        auds = [x for x in mine if x[1]["body"]["role"] == "auditor"]
        holder, eligible = None, []
        for cid, c in contrib + spares:
            why, t = state_problem(c)
            if why:
                faults.append({"kind": "start_state", "reason": why, "signer": c["body"]["signer"], "seat": s,
                               "commits": [cid]})
                continue
            eligible.append((cid, c, t))
            if holder is None:
                holder = (cid, c, t)                    # fixed at D1: the contributor if bound, else the top spare
        elig_signers = {c["body"]["signer"] for _, c, _ in eligible}
        ent = {"leaf": None, "comp": None, "extra": [], "band": "unchecked", "after": "unchecked",
               "why": "no_valid_leaf", "cands": [cid for cid, _ in mine], "tier": tier or "screen", "screen": None,
               "screen_band": "none" if scr_m is None else "absent", "auditor": None, "verified": False}
        if holder is not None and holder[0] in opened:
            hcid, hc, ht = holder
            hsigner = hc["body"]["signer"]
            leaf = cand(hcid, hc)
            ent["leaf"] = leaf
            ent["extra"] = [cand(cid, c) for cid, c, _ in eligible
                            if cid != hcid and cid in opened and c["body"]["role"] == "spare"]
            ledger_sha = bound_state(hd, prev, hsigner)[0]
            reset = leaf["state"] == init and ledger_sha != init
            # LINEAGE (item 2): the start state is verified iff it is the fresh init or the holder's ledger state is
            # not marked unverified in the previous record. An update from an unverified start stays unverified.
            start_verified = leaf["state"] == init or hsigner not in prev_unv

            def check_rep(rx):
                """(fault reason | None, drop reason | None) of one recompute commit for this seat's holder."""
                if rx is None:
                    return "no_commit", None
                rb = rx[1]["body"]
                named = rb["for_holder"]
                nrole = _role_of(roles, named)
                if rb["start_state_sha"] != leaf["state"]:
                    # The replica did not recompute from the holder's start state. Its commit names the holder it
                    # recomputed for: if that miner was a candidate of this seat but did not hold it (absent,
                    # equivocated, unbound or unavailable start state), the replica acted on the rule: the seat is
                    # dropped with no replica fault (the disqualified miner carries its own fault, if any).
                    if named != hsigner and nrole is not None and tuple(nrole) in (("contributor", s), ("spare", s)) \
                            and named not in elig_signers:
                        return None, "holder_ineligible"
                    if named == hsigner and reset and rb["start_state_sha"] == ledger_sha:
                        return None, "holder_reset"     # the holder rejoined from init; the replica used its ledger
                    return ("state_mismatch" if named == hsigner else "wrong_holder"), None
                if rx[0] not in opened:
                    return "no_reveal", None
                why_r, _ = after_state(rb["state_after_sha"], ht + H)
                return ("replica_" + why_r if why_r else None), None

            prim = reps.get(prim_m)
            reason, drop = check_rep(prim)
            if reason:
                faults.append({"kind": "replica_fault", "reason": reason, "signer": prim_m or "", "seat": s,
                               "commits": [prim[0]] if prim else []})
                ent["why"] = "replica_fault"
            elif drop:
                ent["why"] = drop
            else:
                comp = cand(*prim)
                ent["comp"] = comp
                passed = False
                if tier == "exact":
                    third = None                        # the seat's in-class auditor's valid recompute, if any
                    for acid, ac in auds:
                        ab = ac["body"]
                        if acid in opened and ab["for_holder"] == hsigner and ab["start_state_sha"] == leaf["state"] \
                                and after_state(ab["state_after_sha"], ht + H)[0] is None:
                            third = cand(acid, ac)
                    hv, rv_ = (leaf["sha"], leaf["after"]), (comp["sha"], comp["after"])
                    av = (third["sha"], third["after"]) if third else None
                    if hv != rv_:
                        # Item 3: ANY in-class mismatch DROPS the seat. The auditor only ATTRIBUTES evidence (which of
                        # the three disagrees); it never re-includes a seat and never produces a fault. Faults need a
                        # later slice's referee (shadow only).
                        agree = "none" if av is None else ("holder" if av == hv else
                                                           "replica" if av == rv_ else "neither")
                        faults.append({"kind": "seat_mismatch", "seat": s, "leaf_signer": hsigner,
                                       "replica_signer": comp["signer"], "leaf_sha": leaf["sha"],
                                       "replica_sha": comp["sha"], "leaf_after_sha": leaf["after"],
                                       "replica_after_sha": comp["after"],
                                       "auditor_signer": third["signer"] if third else "",
                                       "auditor_sha": third["sha"] if third else "",
                                       "auditor_after_sha": third["after"] if third else "", "auditor_agrees": agree,
                                       "commits": [hcid, comp["cid"]] + ([third["cid"]] if third else [])})
                        ent["band"], ent["why"] = "mismatch", "seat_mismatch"
                    else:
                        if third is not None and av == hv:
                            ent["auditor"] = third      # a MATCHING auditor recompute (paid auditor_weight)
                        passed = True
                        if scr_m is not None:           # item 1: the exact pair never self-certifies
                            scr = reps.get(scr_m)
                            sreason, sdrop = check_rep(scr)
                            if scr is not None and sreason:
                                faults.append({"kind": "replica_fault", "reason": sreason, "signer": scr_m, "seat": s,
                                               "commits": [scr[0]]})
                            if scr is not None and not sreason and not sdrop:
                                sc = cand(*scr)
                                ent["screen"] = sc
                                if _band_ok(hd, leaves[leaf["sha"]], leaves[sc["sha"]]):
                                    ent["screen_band"] = "pass"
                                else:                   # the cross-class screen FAILS: the seat is dropped, no fault
                                    ent["screen_band"], ent["band"], ent["why"] = "fail", "fail", "screen_fail"
                                    passed = False
                        if passed:
                            ent["band"] = "pass"
                elif not _band_ok(hd, leaves[leaf["sha"]], leaves[comp["sha"]]):
                    # SCREEN tier: the E0 band is a gross-error screen. A failure only drops the seat: NEVER a fault.
                    ent["band"], ent["why"] = "fail", "band_fail"
                else:
                    ent["band"], passed = "pass", True
                if passed:
                    why_h, _ = after_state(leaf["after"], ht + H)
                    if why_h:                           # the holder's OWN after-state is missing / invalid: objective
                        faults.append({"kind": "state_after", "reason": why_h, "signer": hsigner, "seat": s,
                                       "commits": [hcid]})
                        ent["after"], ent["why"] = "fail", "state_after_fail"
                    else:
                        # VERIFIED (items 1, 2) iff the in-class pair is bit-equal (leaf AND after-state sha) AND a
                        # cross-class screener passed AND the start state's lineage is verified. Everything else
                        # (screen tier, no screener, an unverified start) enters the ledger UNVERIFIED.
                        ent["after"], ent["why"] = "pass", "ok"
                        ent["verified"] = tier == "exact" and ent["screen_band"] == "pass" and start_verified
                        ent["unverified"] = not ent["verified"]
                        updates[hsigner] = [leaf["after"], ht + H]
            if reset and hsigner not in updates:
                updates[hsigner] = [init, 0]           # the ledger follows the holder back to the fresh init
        seats[s] = ent
    refused.sort(key=lambda x: (x["obj"], x["reason"], x["signer"]))
    upd = [[m, a, t] for m, (a, t) in sorted(updates.items())]
    return seats, faults, refused, upd, rset


def classify_seats(hd, seats, faults):
    """(included seats, dropped, faults). A seat is included iff its holder's leaf PASSES against the assigned replica
    from the same bound start state, by its tier's rule (exact: leaf and after-state sha equality, then the
    cross-class screener's band if the seat has one; screen: the band), AND the holder's after-state is published and valid. Every other seat is dropped
    with its reason and the commit ids of every candidate (so a seat owner can see its commit was accounted for). A
    SCREEN band failure is NOT a fault (2026-11-30: the screen never accuses anyone; it was seat_dispute before), nor
    is an exact-tier mismatch (review fix 2026-11-30, item 3: two-of-three can neither include nor frame)."""
    incl, dropped, faults = [], [], list(faults)
    for s in sorted(seats):
        e = seats[s]
        if e["band"] == "pass" and e["after"] == "pass":
            incl.append(s)
            continue
        dropped.append({"seat": s, "reason": e["why"], "commits": list(e["cands"])})
    return incl, dropped, faults


def derive_close(hd, prev, commits, reveals, receipts, leaves, blobs, theta, fanin=None, *, anchor):
    """("commit", body) | ("void", body): the close as a pure function of the published round record. Roles come from
    the round's EXTERNAL ANCHOR (round_miners: its finalized registry minus the validator keys). A VOID close is a
    body too (round 3): it states its reason, records the faults, leaves the ledger and the model unchanged, and its
    record moves the chain on (the next beacon comes from the next anchor). A void that a quorum of receipts would
    turn into a commit is refuted by shared_round_verify.close_wrongly_void (advisory evidence)."""
    check_prev(hd, prev)
    check_anchor_binding(hd, anchor)
    roles = assign_roles(hd["beacon"], hd, round_miners(anchor, hd["validators"]))
    seats, faults, refused, upd, rset = evaluate_seats(hd, roles, prev, commits, reveals, receipts, leaves, blobs)
    incl, dropped, faults = classify_seats(hd, seats, faults)
    need = -(-hd["q_min_ppm"] * hd["k"] // 1_000_000)
    if len(incl) < need:
        return "void", build_void_body(hd, "quorum %d < %d at the deadline" % (len(incl), need), dropped, faults,
                                       refused, rset)
    return "commit", build_close_body(hd, seats, incl, dropped, faults, refused, leaves, theta, upd, rset, fanin)


def close_round(header, prev_record, commits, reveals, receipts, leaves, blobs, now, theta, *, header_sig, anchor):
    """Deadline close (design sec. 1.6). Returns ("wait", None) | ("commit", body) | ("void", body). Decided ONLY
    at/after D3 + receipt_grace, from the CANONICAL receipt set (frozen into the body). The header must be signed by
    its closer of record and bound to the round's anchor. LIVENESS (slice 2, not implemented here): if the closer of
    record does not publish a close by D3 + grace + T_close, the next validator in beacon order (derive_closer over the
    remaining set) may close; any validator can always re-derive and publish the canonical close itself."""
    hd = header
    validate_header(hd, anchor)
    check_header_sig(hd, header_sig)
    check_prev(hd, prev_record)
    check_theta(hd, theta)
    if now < hd["d_close"] + hd["receipt_grace"]:
        return "wait", None
    return derive_close(hd, prev_record, commits, reveals, receipts, leaves, blobs, theta, anchor=anchor)


def build_void_body(hd, reason, dropped, faults, refused, rset):
    rids = [receipt_id(rc) for rc in rset]
    return {"v": VERSION_TAG, "status": "void", "header_sha": header_sha(hd), "r": hd["r"], "reason": str(reason),
            "dropped": dropped, "faults": faults, "refused": refused, "state_updates": [], "receipt_ids": rids,
            "receipt_root": merkle_root(rids), "theta_next_root": hd["theta_root"]}


def build_close_body(hd, seats, incl, dropped, faults, refused, leaves, theta, updates, rset, fanin=None):
    fxs = {s: to_fixed(leaves[seats[s]["leaf"]["sha"]], hd["scale_exp"], hd["elem_clip_exp"]) for s in incl}
    norms = {s: norm2_fixed(fxs[s]) for s in incl}
    tau = round_tau(hd, norms.values())
    clipped, cl = [], []
    for s in incl:
        c, was = clip_fixed(fxs[s], tau)
        cl.append(c)
        if was:
            clipped.append(s)
    tree = aggregate_tree(cl, hd["fanin"] if fanin is None else fanin)
    included = []
    for s in incl:
        e = seats[s]
        lf, cp = e["leaf"], e["comp"]
        sc, au = e["screen"] or {}, e["auditor"] or {}
        included.append({"seat": s, "leaf_signer": lf["signer"], "leaf_role": lf["role"], "leaf_sha": lf["sha"],
                         "leaf_commit": lf["cid"], "start_state_sha": lf["state"], "state_after_sha": lf["after"],
                         "replica_signer": cp["signer"], "replica_role": cp["role"], "replica_sha": cp["sha"],
                         "replica_commit": cp["cid"], "replica_after_sha": cp["after"],
                         "extra": [[x["signer"], x["sha"], x["cid"]] for x in e["extra"]], "band": e["band"],
                         "tier": e["tier"], "screen_band": e["screen_band"], "screen_signer": sc.get("signer", ""),
                         "screen_sha": sc.get("sha", ""), "screen_commit": sc.get("cid", ""),
                         "auditor_signer": au.get("signer", ""), "auditor_commit": au.get("cid", ""),
                         "verified": bool(e["verified"]), "seat_commits": list(e["cands"])})
    upd_miners = {u[0] for u in updates}
    unverified = sorted(seats[s]["leaf"]["signer"] for s in incl
                        if seats[s].get("unverified") and seats[s]["leaf"]["signer"] in upd_miners)
    rids = [receipt_id(rc) for rc in rset]
    return {"v": VERSION_TAG, "status": "commit", "header_sha": header_sha(hd), "r": hd["r"], "included": included,
            "dropped": dropped, "faults": faults, "refused": refused, "count": tree["count"], "tau": str(tau),
            "clipped": clipped, "leaf_root": merkle_root([x["leaf_sha"] for x in included]),
            "aggregate_sha": tree["root_sha"], "state_updates": updates, "unverified": unverified,
            "screen_weight_ppm": hd["screen_weight_ppm"], "auditor_weight": hd["auditor_weight"], "receipt_ids": rids,
            "receipt_root": merkle_root(rids),
            "theta_next_root": theta_root(apply_aggregate(theta, tree["root_sum"], tree["count"],
                                                          scale_exp=hd["scale_exp"], outer_lr=tuple(hd["outer_lr"])))}


# ------------------------------------------------------------------------------------------------ sealed verification
_SEAL = object()


class Verified:
    """A close body (commit or void) that shared_round_verify.rederive re-derived exactly. It carries the canonical
    bytes it was sealed with and their hash; EVERY consumer (body, share_lines, next_record, canary, payable)
    re-hashes the bytes and refuses a mismatch, so mutating the bytes in place is detected.

    THIS IS NOT A TRUST BOUNDARY. The seal is an in-process convenience against honest mistakes (passing a raw dict to
    a payout function). Code running in the same Python process can always forge one (SR._seal, SR._SEAL,
    object.__setattr__ on both fields, a gated function's closure). The trust model is that each lane validator
    re-derives every close itself from the published round record."""
    __slots__ = ("_bytes", "body_sha", "header_sha", "r")

    def __init__(self, seal, body):
        if seal is not _SEAL:
            raise TypeError("a Verified close is created only by shared_round_verify.rederive")
        b = canonical(body)
        object.__setattr__(self, "_bytes", b)
        object.__setattr__(self, "body_sha", _sha(b))
        object.__setattr__(self, "header_sha", body["header_sha"])
        object.__setattr__(self, "r", body["r"])

    def __setattr__(self, k, v):
        raise AttributeError("Verified is sealed")

    def _check(self):
        if _sha(self._bytes) != self.body_sha:
            raise TypeError("Verified body bytes do not hash to its body_sha (tampered)")
        b = json.loads(self._bytes)
        if b.get("header_sha") != self.header_sha or b.get("r") != self.r:
            raise TypeError("Verified header_sha / r do not match its body (tampered)")
        return b

    @property
    def body(self):
        return self._check()

    def __repr__(self):
        return "Verified(r=%d, body_sha=%s)" % (self.r, self.body_sha[:16])


def _seal(body):
    return Verified(_SEAL, body)


def _need_verified(v):
    if not isinstance(v, Verified):
        raise TypeError("expected a Verified close (shared_round_verify.rederive), got %s" % type(v).__name__)
    v._check()
    return v


def _fault_pairs(faults):
    out = set()
    for f in faults:
        for key in ("signer", "leaf_signer", "replica_signer"):
            if f.get(key):
                out.add((str(f["kind"]), str(f[key])))
    return sorted(out)


def next_record(prev, hd, verified, anchor):
    """The record of round hd.r, a pure function of (previous record, header, Verified close, the round's anchor):
    a commit close updates the ledger with its state_updates and the model with its theta_next_root; a VOID close
    leaves both unchanged and increments the void counter. The record names the anchor's hash and the miner set the
    round drew roles from; the NEXT round's registry and beacon come from the NEXT anchor (nobody in this round
    chooses them: round 4, findings 1 and 2)."""
    body = _need_verified(verified).body
    if verified.header_sha != header_sha(hd):
        raise ValueError("verified close is not for this header")
    check_prev(hd, prev)
    check_anchor_binding(hd, anchor)
    states = {m: list(v) for m, v in prev["states"].items()}
    unv = set(prev["unverified"])
    status = body.get("status")
    if status == "commit":
        for m, sha, t in body["state_updates"]:
            states[m] = [sha, t]
            unv.discard(m)
        unv |= set(body["unverified"])
        voids = 0
    elif status == "void":
        if body["state_updates"] or body["theta_next_root"] != hd["theta_root"]:
            raise ValueError("a void close must leave the ledger and the model unchanged")
        voids = prev["voids"] + 1
    else:
        raise ValueError("unknown close status")
    return make_record(hd["campaign"], hd["r"], record_sha(prev), round_miners(anchor, hd["validators"]), states,
                       verified.body_sha, params_sha=prev["params_sha"], theta_next_root=body["theta_next_root"],
                       status=status, voids=voids, faults=_fault_pairs(body["faults"]), anchor_sha=anchor_sha(anchor),
                       unverified=sorted(unv))


# ------------------------------------------------------------------------------------------------ sec. 4 payouts
def _strict_int(x, what):
    if isinstance(x, bool) or not isinstance(x, int):
        raise TypeError("%s must be an int (float-free consensus), got %s" % (what, type(x).__name__))
    return x


DEFAULT_SHARE_WEIGHTS = {"seat": 4, "replica": 2}   # OWNER DECISION pending (design sec. 4); placeholders


def _remainder_rank(header_sha_hex, miner):
    return _sha(canonical(["nrh-shared-round-remainder/1", str(header_sha_hex), str(miner)]))


def share_lines(verified, spot_results, reward_nano, weights=None):
    """Integer payout lines for one committed round, from a sealed Verified close ONLY. A seat is ACCEPTED iff it is
    included (band pass) and `spot_results` ({seat: "pass"|"fail"|...}, may only DOWNGRADE) does not mark it otherwise.
    The holder earns weights["seat"]; the seat's comparison replica (role "replica") weights["replica"]; an exact
    seat's screener that PASSED weights["replica"]; an auditor whose recompute MATCHED the holder auditor_weight ppm of
    weights["replica"] (genesis param). Extras earn nothing. Review fix 2026-11-30 (item 7): screen_weight_ppm scales
    ONLY the CONTRIBUTOR of an UNVERIFIED seat (screen tier, no screener, or an unverified start lineage); every
    replica and screener is paid in full. Units stay integer (every weight x its multiplier in ppm, divided by the gcd
    of the multipliers used). Every line carries "tiers" (the sorted tiers it earned on) and "unverified" (True iff
    some of its units are an unverified seat's contributor units). Weights must be ints >= 0. Lines per canonical
    miner, floor division; the remainder (< number of lines) goes to the miner with the lowest H(header_sha | miner),
    a choice fixed by the header (beacon-keyed). They sum to exactly reward_nano. A void close pays nothing."""
    body = _need_verified(verified).body
    _strict_int(reward_nano, "reward_nano")
    w = dict(DEFAULT_SHARE_WEIGHTS if weights is None else weights)
    for k in ("seat", "replica"):
        _strict_int(w.get(k), "weights[%s]" % k)
        if w[k] < 0:
            raise ValueError("weights[%s] must be >= 0" % k)
    if body.get("status") != "commit":
        return []
    ppm = _strict_int(body["screen_weight_ppm"], "screen_weight_ppm")
    aw = _strict_int(body["auditor_weight"], "auditor_weight")
    if not 0 <= ppm <= 1_000_000 or not 0 <= aw <= 1_000_000:
        raise ValueError("screen_weight_ppm / auditor_weight out of range")
    raw, tiers, unv = [], {}, set()
    seen_seats = set()
    for e in body["included"]:
        s = e["seat"]
        if s in seen_seats:
            raise ValueError("seat %d listed twice in the close body" % s)
        seen_seats.add(s)
        if spot_results.get(s, "pass") != "pass" or e.get("band") != "pass" or e.get("tier") not in TIERS:
            continue
        ver = e.get("verified") is True and e["tier"] == "exact" and e.get("screen_band") == "pass"
        ls = canon_addr(e["leaf_signer"])
        raw.append((ls, w["seat"], 1_000_000 if ver else ppm, e["tier"]))
        if not ver:
            unv.add(ls)
        if e.get("replica_signer") and e.get("replica_role") == "replica":
            raw.append((canon_addr(e["replica_signer"]), w["replica"], 1_000_000, e["tier"]))
        if e.get("screen_signer") and e.get("screen_band") == "pass":
            raw.append((canon_addr(e["screen_signer"]), w["replica"], 1_000_000, e["tier"]))
        if e.get("auditor_signer"):
            raw.append((canon_addr(e["auditor_signer"]), w["replica"], aw, e["tier"]))
    g = 0
    for _, wt, mult, _ in raw:
        if wt * mult:
            g = math.gcd(g, mult)
    units = {}
    for m, wt, mult, tier in raw:
        u = wt * mult // g if g else 0
        if u > 0:
            units[m] = units.get(m, 0) + u
            tiers.setdefault(m, set()).add(tier)
    if reward_nano <= 0 or not units:
        return []
    miners = sorted(units)
    tot = sum(units[m] for m in miners)
    amts = {m: reward_nano * units[m] // tot for m in miners}
    lucky = min(miners, key=lambda m: _remainder_rank(body["header_sha"], m))
    amts[lucky] += reward_nano - sum(amts.values())
    return [{"miner": m, "units": units[m], "amount_nano": amts[m], "tiers": sorted(tiers[m]),
             "unverified": m in unv} for m in miners if amts[m] > 0]


def lineage_verified(ledger, miner):
    """True iff `miner`'s CURRENT ledger state in the round record `ledger` has a VERIFIED lineage: it has no state yet,
    sits at the fresh init (t = 0), or is not marked unverified (review fix 2026-11-30, item 2). An after-state is
    verified only if its start was verified AND its update was exact-verified with a passing cross-class screen."""
    check_record(ledger)
    e = ledger["states"].get(canon_addr(miner))
    return e is None or e[1] == 0 or canon_addr(miner) not in ledger["unverified"]


def merge_lineage(verified):
    """"verified" iff every included seat of the Verified commit close is verified (exact pair + screener + verified
    start), "unverified" otherwise; "none" for a void close. merge_allowed requires the canary verdict to name it."""
    body = _need_verified(verified).body
    if body.get("status") != "commit":
        return "none"
    return "verified" if all(e.get("verified") is True for e in body["included"]) else "unverified"


def share_root(lines):
    """Merkle root over the lines sorted by miner (each leaf = sha256 of the canonical line)."""
    for ln in lines:
        _strict_int(ln["amount_nano"], "amount_nano")
    return merkle_root([_sha(canonical(ln)) for ln in sorted(lines, key=lambda x: x["miner"])])


CANARY_TAG = "nrh-shared-round-canary/1"


def canary_verdict(verified, verdict):
    """A canary verdict OBJECT bound to (header_sha, round r, theta_next_root) of a Verified close."""
    body = _need_verified(verified).body
    return {"v": CANARY_TAG, "header_sha": body["header_sha"], "r": body["r"],
            "theta_next_root": body["theta_next_root"], "verdict": str(verdict), "lineage": merge_lineage(verified)}


def merge_allowed(verdict, verified):
    """No canary PASS = no merge: only a PASS verdict object bound to THIS Verified (commit) close's (header_sha, r,
    theta_next_root). A bare "PASS" string, an unverified or tampered body, or a void close is refused. The verdict
    must name the close's merge_lineage: a verdict claiming "verified" for a round with an unverified seat is refused
    (review fix 2026-11-30, item 2: merge READS the lineage)."""
    if not isinstance(verified, Verified):
        return False
    try:
        body = verified.body
    except TypeError:
        return False
    return (isinstance(verdict, dict) and verdict.get("v") == CANARY_TAG and verdict.get("verdict") == "PASS"
            and body.get("status") == "commit" and bool(body.get("theta_next_root"))
            and verdict.get("header_sha") == body.get("header_sha") and verdict.get("r") == body.get("r")
            and verdict.get("theta_next_root") == body.get("theta_next_root")
            and verdict.get("lineage") == merge_lineage(verified))


def payable(lines, verdict, verified):
    """Round lines VEST only once a bound canary PASS covers the Verified round's theta_{r+1}. Lines keep their
    "tiers" (so screen-tier pay can be treated differently later); a screen pass is never proof of honesty. Review
    fix 2026-11-30 (item 2): a line that claims a VERIFIED lineage ("unverified" False or absent) for a miner whose
    included seat in this close is unverified is REFUSED (ValueError): pay never treats an unverified lineage as
    verified."""
    v = _need_verified(verified)
    unv = {canon_addr(e["leaf_signer"]) for e in v.body.get("included", []) if e.get("verified") is not True}
    for ln in lines:
        if canon_addr(ln["miner"]) in unv and ln.get("unverified") is not True:
            raise ValueError("line for %s claims a verified lineage for an unverified seat" % ln["miner"])
    return list(lines) if merge_allowed(verdict, verified) else []


# ------------------------------------------------------------------------------------------------ flag gate
_UNGATED = frozenset({"mode", "require_on"})


def _gate(fn):
    """A wrapper that refuses while the flag is off. It deliberately does NOT use functools.wraps: no __wrapped__
    attribute points at the ungated function (inspect.signature still works through __signature__). Like the
    Verified seal this is a default-off guard, not a trust boundary: same-process code can reach the closure."""
    def gated(*a, **kw):
        require_on()
        return fn(*a, **kw)
    for attr in ("__module__", "__name__", "__qualname__", "__doc__"):
        setattr(gated, attr, getattr(fn, attr))
    gated.__signature__ = inspect.signature(fn)
    gated.__shared_round_gated__ = True
    return gated


def _install_gate(namespace, module_name):
    """Wrap every public function defined in `module_name` so it raises SharedRoundOff while the flag is off."""
    for name, obj in list(namespace.items()):
        if not name.startswith("_") and name not in _UNGATED and inspect.isfunction(obj) \
                and obj.__module__ == module_name and not getattr(obj, "__shared_round_gated__", False):
            namespace[name] = _gate(obj)


_install_gate(globals(), __name__)
