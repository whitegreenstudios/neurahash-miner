"""The Anchor seam of the shadow harness.

A round's anchor (registry, det classes, operators, stakes, lane step, randomness) must come from a FINALIZED source
that no round participant controls. Slice 1 ships a test stub (SR.StubAnchor); step 2 adds the neura_l1 lane anchor
(staked registration, LaneAnchor). The harness only ever calls `provider.anchor(r)` and checks the result with
SR.check_anchor, so step 2's object plugs in through LaneAnchorProvider without any harness change.
"""
from __future__ import annotations

from neura_l1 import shared_round as SR


class AnchorProvider:
    """Abstract: anchor(r) -> an anchor dict that SR.check_anchor(a, campaign, r) accepts."""

    name = "abstract"

    def __init__(self, campaign):
        self.campaign = str(campaign)

    def _raw(self, r):
        raise NotImplementedError

    def anchor(self, r):
        a = self._raw(int(r))
        SR.check_anchor(a, self.campaign, int(r))
        return a

    def describe(self):
        return {"provider": self.name, "campaign": self.campaign}


class StubAnchorProvider(AnchorProvider):
    """Slice 1's StubAnchor (derived from (seed, campaign, r) only). Test / shadow use ONLY: it is not finalized."""

    name = "stub"

    def __init__(self, campaign, registry, **kw):
        super().__init__(campaign)
        self.stub = SR.StubAnchor(campaign, list(registry), **kw)

    def _raw(self, r):
        return self.stub.anchor(r)


class LaneAnchorProvider(AnchorProvider):
    """PLACEHOLDER for step 2's neura_l1 LaneAnchor. Pass any object with `.anchor(r)` returning an anchor dict (the
    finalized lane step after the one that finalized round r-1's record). Until step 2 lands, constructing this without
    a lane object raises, so a shadow run can never silently fall back to the stub."""

    name = "lane"

    def __init__(self, campaign, lane_anchor=None):
        super().__init__(campaign)
        if lane_anchor is None or not callable(getattr(lane_anchor, "anchor", None)):
            raise NotImplementedError("LaneAnchorProvider needs step 2's LaneAnchor (an object with .anchor(r)); "
                                      "use StubAnchorProvider for a CPU shadow run")
        self.lane = lane_anchor

    def _raw(self, r):
        return self.lane.anchor(r)
