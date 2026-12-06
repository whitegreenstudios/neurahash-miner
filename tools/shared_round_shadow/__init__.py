"""Step-3 SHADOW harness for the shared-update round protocol (neura_l1/shared_round.py, slice 1).

Real (or fixture) training seats are turned into the protocol's objects (commit, reveal, leaf, state blobs), receipted
by simulated validators, closed by the round's closer of record and RE-DERIVED by every validator. Nothing is merged
into a live model and nothing is paid: the harness only writes a shadow report.

Modules (public API of step 1 only; no protocol module is edited):
  seat_adapter   runner seat outputs -> protocol objects; fixed-point round trip; snapshot / npz I/O
  anchor         the Anchor seam: AnchorProvider, StubAnchorProvider (now), LaneAnchorProvider (step 2 plugs in)
  round_driver   ShadowLane: K seats + replicas (+ auditors), receipts, close, per-validator rederive, advance
  report         ShadowReport: per-round JSONL + summary with the plan's GOOD / BAD / VOID reading

The protocol refuses to run unless NEURAHASH_SHARED_ROUND=shadow (checked by round_driver.require_shadow()).
CPU only: nothing here imports torch or touches a GPU.
"""
import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)
