"""sr_miner precheck: the relay's store ceiling (507 'disk ceiling' refusals at free disk, 2026-12-05)."""
import os
import sys
import types

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "tools"))
import sr_miner as M  # noqa: E402

GIB = 1024 ** 3


class _Camp:
    m = {"config": {"params": {"k": 1, "param_spec": [["w", [1024, 1024]]]}}}   # 1 Mi params


class _Relay:
    def __init__(self, h):
        self.h = h

    def health(self):
        return self.h


def _run(monkeypatch, health, ceiling="12", rounds=3):
    monkeypatch.setattr(M, "read_manifest", lambda a: _Camp())
    monkeypatch.setattr(M, "make_relay", lambda spec, a: _Relay(health))
    a = types.SimpleNamespace(relay="x", rounds=rounds, keep_free_gib="8", store_ceiling_gib=ceiling)
    return M.cmd_precheck(a)


def test_go_when_disk_and_ceiling_have_room(monkeypatch):
    assert _run(monkeypatch, {"free_bytes": 40 * GIB, "admission": "open", "bytes": 5 * GIB}) == 0


def test_nogo_when_stored_bytes_fill_the_ceiling_even_with_free_disk(monkeypatch):
    # the 12-05 state: plenty of free disk, but stored bytes at the ceiling
    assert _run(monkeypatch, {"free_bytes": 40 * GIB, "admission": "open", "bytes": 12 * GIB - 1}) == 1


def test_ceiling_zero_skips_the_check(monkeypatch):
    assert _run(monkeypatch, {"free_bytes": 40 * GIB, "admission": "open", "bytes": 12 * GIB}, ceiling="0") == 0


def test_missing_bytes_field_is_nogo_not_silent_go(monkeypatch):
    assert _run(monkeypatch, {"free_bytes": 40 * GIB, "admission": "open"}) == 1


def test_disk_rule_still_applies(monkeypatch):
    assert _run(monkeypatch, {"free_bytes": 8 * GIB, "admission": "open", "bytes": 1 * GIB}) == 1
