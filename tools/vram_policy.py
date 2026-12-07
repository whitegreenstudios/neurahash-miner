"""One VRAM policy for every tool that puts NeuraHash work on a desktop GPU: the all-in-one node's planner
(tools/neura_node.py), the S1 attester's --device cuda cap (tools/glm_s1_attester.py) and the GPU agreement gate
(tools/glm_s1_gpu_agreement.py). Project rule (.claude/rules/15-hard-won-rules.md sec. 2, owner 2026-10-18):

  * a card of SMALL_CARD_GIB (9 GiB) or more keeps the owner's share, OWNER_VRAM_GIB = 8 GiB, beyond any cap
    (the 5090: unchanged);
  * an 8 GB-class card cannot leave 8 GiB, so it runs ONE tenant at a time under the standing cap
    SMALL_CARD_CAP_GIB = 6.5 GiB, and no owner share is reserved.

Pure functions only (no torch, no nvidia-smi): every caller passes in what it measured.
"""
from __future__ import annotations

import os

OWNER_VRAM_GIB = 8.0            # the owner's share of a desktop card (owner 2026-10-18)
CUDA_CONTEXT_GIB = 0.6          # per-process CUDA context the cap does not cover
SMALL_CARD_GIB = 9.0            # cards below this are the 8 GB class: no owner share possible, one tenant at a time
SMALL_CARD_CAP_GIB = 6.5        # the 8 GB card's standing cap (15-hard-won-rules sec. 2)
DESKTOP_OTHERS_MAX_GIB = 1.0    # 8 GB class: VRAM other (desktop) processes may hold when a GPU job starts. Measured
                                # on the 4060 2026-12-04: explorer, NVIDIA Overlay, TeamViewer and one
                                # [Insufficient Permissions] pid together left 7.4 of 8.0 GiB free (0.6 GiB held); any
                                # compute job (the GLM miner seat alone is 6.4 GiB) is far above it.


# MEASURED GPU-validator footprints (fix 1, owner 2026-12-05), each the card-level VRAM the S1 GPU validator process
# holds INCLUDING its CUDA context. The 2026-12-03 planner used a 4.0 GiB estimate and so let the 5090 run the miner
# seat + the validator beside a foreign process: the owner share fell to 7.82 GiB (ALL_IN_ONE_TWO_PC_RESULT_2026-12-04).
VALIDATOR_GPU_FULL_GIB = 12.5   # 5090, the agreed full flags (--probe-full-pool --lazy-fp32 --layer-major ...):
                                # card used 5.08 -> 17.6 GiB with the S1 child alone (2026-12-04 run); agreement run 11.7
VALIDATOR_GPU_LOWMEM_GIB = 2.5  # 4060, the low-memory set (--expert-major --stream-experts ...): ~1.9 GiB device
                                # (2026-12-04 runs) + one CUDA context
MINER_SEAT_CTX_GIB = 0.7        # the miner seat's own context on top of its 6.4 GiB cap (seat-on: 17.6 -> 23.9-24.4,
                                # peak 24.69 GiB, i.e. ~6.3-7.1 GiB card-level)
VRAM_MARGIN_GIB = 0.5           # headroom for fluctuation of the measured peaks (start check / plan only)


def owner_share_gib(total_gib, used_gib):
    """The owner's share of a card right now: everything nobody holds (card total - card used)."""
    return float(total_gib) - float(used_gib)


def owner_share_refusal(total_gib, used_gib, add_gib, owner_gib=OWNER_VRAM_GIB, margin_gib=0.0):
    """None = adding `add_gib` (card-level, contexts included) to a card with `used_gib` already held keeps the
    owner's share (+ margin); else why not. 8 GB class: no owner share exists (one tenant at a time) -> None."""
    total = float(total_gib)
    if total <= 0:
        return "no card size"
    if is_small_card(total):
        return None
    after = total - float(used_gib) - float(add_gib)
    if after < owner_gib + margin_gib:
        return ("card %.2f GiB, held now %.2f, adding %.2f -> owner share %.2f < %.1f GiB%s"
                % (total, float(used_gib), float(add_gib), after, owner_gib,
                   (" + %.1f margin" % margin_gib) if margin_gib else ""))
    return None


def is_small_card(total_gib):
    """True for the 8 GB class (a card below SMALL_CARD_GIB). A missing / zero size is not a small card."""
    return 0 < float(total_gib) < SMALL_CARD_GIB


def card_budget_gib(total_gib, owner_gib=OWNER_VRAM_GIB):
    """VRAM a NeuraHash process may use on this card: the standing 6.5 cap on the 8 GB class, else card - owner
    share - one CUDA context."""
    if float(total_gib) <= 0:
        return 0.0
    if is_small_card(total_gib):
        return SMALL_CARD_CAP_GIB
    return round(float(total_gib) - owner_gib - CUDA_CONTEXT_GIB, 2)


def cap_refusal(total_gib, cap_gib, owner_gib=OWNER_VRAM_GIB):
    """None = the per-process cap is allowed on this card; else why not. Large card: total - cap >= owner_gib
    (unchanged). 8 GB class: cap <= SMALL_CARD_CAP_GIB."""
    total, cap = float(total_gib), float(cap_gib)
    if is_small_card(total):
        if cap > SMALL_CARD_CAP_GIB:
            return ("cap %.2f GiB is above the %.2f GiB standing cap of a %.2f GiB card (8 GB class: one tenant, "
                    "no owner share)" % (cap, SMALL_CARD_CAP_GIB, total))
        return None
    if total - cap < owner_gib:
        return "cap %.2f GiB leaves %.2f GiB of a %.2f GiB card (< %.1f GiB owner share)" % (cap, total - cap, total,
                                                                                              owner_gib)
    return None


def _basename(name):
    return os.path.basename(str(name).replace("\\", "/")).lower()


def gpu_start_refusal(apps, mem, cap_gib, allow, owner_gib=OWNER_VRAM_GIB):
    """None = a capped GPU job may start now; else the refusal reason.

    apps = [(pid, process_name)] of the card's compute processes, mem = (free_gib, total_gib); None = the nvidia-smi
    query failed (a failed check, never an idle GPU). `allow` = process-name substrings tolerated.
    Large card (unchanged): any compute process not in `allow` refuses; free VRAM must cover cap + owner share.
    8 GB class: processes not in `allow` (desktop apps hold small CUDA contexts) are tolerated while ALL other
    processes together hold <= DESKTOP_OTHERS_MAX_GIB (total - free); more than that = another compute job is on the
    card: refused. Free VRAM must cover cap + one CUDA context."""
    if apps is None or mem is None:
        return "nvidia-smi query failed (a failed check, not an idle GPU)"
    allow_l = [x.lower() for x in allow]
    foreign = ["%s (pid %s)" % (n, p) for p, n in apps if not any(a and a in _basename(n) for a in allow_l)]
    free, total = mem
    if is_small_card(total):
        used = total - free
        if foreign and used > DESKTOP_OTHERS_MAX_GIB:
            return ("GPU in use: %.2f GiB of a %.2f GiB card held (> %.1f GiB desktop allowance) by: %s"
                    % (used, total, DESKTOP_OTHERS_MAX_GIB, ", ".join(foreign)))
        why = cap_refusal(total, cap_gib)
        if why:
            return why
        if free < cap_gib + CUDA_CONTEXT_GIB:
            return "free VRAM %.1f GiB (of %.1f) < cap %.1f + %.1f GiB context" % (free, total, cap_gib,
                                                                                  CUDA_CONTEXT_GIB)
        return None
    if foreign:
        return "GPU in use by: %s" % ", ".join(foreign)
    if free < cap_gib + owner_gib:
        return "free VRAM %.1f GiB (of %.1f) < cap %.1f + %.1f GiB" % (free, total, cap_gib, owner_gib)
    return None                                                   # free >= cap + owner implies total - cap >= owner
