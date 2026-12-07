"""sr_net: the COORDINATOR-FREE shared round (design: docs/research/COORDINATOR_FREE_MINER_DESIGN_2026-12-03.md).

Every PC runs its own loop; the relay content store is the only shared medium; nothing plans or launches a round
centrally. The round RULES are neura_l1/shared_round.py, unchanged (this package only calls its public functions).

  relay      Relay interface: FakeRelay (in-process, tests) and HttpRelay (the real store, signed PUTs in the node's
             own miners/<address>/srnet/<run>/ names). Blobs are content addressed by their PROTOCOL hash.
  core       Manifest (the pinned campaign file), the anchor / header / role derivation every node repeats, signed
             notes and finality votes, the finality rule (strict stake majority and >= min validators), NodeBase
             (local chain + theta + kept states, persisted; sync from the relay).
  miner      MinerNode: discover the round, compute its own role, train, commit, reveal, follow finality.
  validator  ValidatorNode: receipt what it holds, keep the round clock, close (closer of record), re-derive, vote.

TEST-ONLY / DEFAULT OFF: needs NEURAHASH_SHARED_ROUND=shadow, its own campaign and its own relay run tag. It never
reads or writes the live GLM lane's names or the coordinator's chain.
"""
import os
import sys

_TOOLS = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ROOT = os.path.dirname(_TOOLS)
for _p in (_ROOT, _TOOLS):
    if _p not in sys.path:
        sys.path.insert(0, _p)
