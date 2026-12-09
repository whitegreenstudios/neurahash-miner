#!/usr/bin/env python3
"""Make the compressed (nibble-4, lossless) copy of the GLM-4.7-Flash expert packs for NEURAHASH_ST_GPU4=1 (3.11.2).

    python glm-node/tools/nb4_convert.py --packs <pack dir> --out <pack dir>_c4 [--jobs 3]

What it does, in order:
  1. sizes the job first: prints the space the copy needs, the free space on the output drive, and what would be left;
     REFUSES (exit 3, nothing written) if less than --min-free-gb (default 20) GB would be left;
  2. converts every layer_<n>.safetensors into layer_<n>.nb4 plus the set file nb4_set.json (the packs are opened
     read-only and never changed; each file is written as .tmp, decoded back and checked, then renamed);
  3. checks EVERY converted layer again at the end: decoded with an independent decoder, its sha256 must equal the
     raw pack's and its bytes must equal the raw pack's byte for byte. Exit 0 only if every layer passes.

The originals are kept: the runner reads a layer from the copy only when the copy matches that raw pack (size, stamp,
header bytes and sha256 recorded in nb4_set.json) and reads it raw otherwise. Measured 2026-12-08 on the 46 GLM-4.7-Flash
packs: 55.566 GB -> 41.712 GB (1.332x), 671 s with --jobs 3 on an RTX 4060 PC.
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)

import nb4_codec as NB  # noqa: E402

# The copy's size relative to the raw packs: measured 41.712 / 55.566 = 0.7507 on GLM-4.7-Flash; sized with margin.
SIZE_FRACTION = 0.78
MIN_FREE_GB_DEFAULT = 20.0


def plan_space(src, dst, layers, disk_usage=shutil.disk_usage):
    """(need_bytes, free_bytes, free_after_bytes): the space the copy of `layers` needs (less .nb4 files already in
    `dst` for those layers, which are overwritten) and the free space on `dst`'s drive."""
    raw = sum(os.path.getsize(os.path.join(src, "layer_%d.safetensors" % L)) for L in layers)
    have = 0
    for L in layers:
        p = os.path.join(dst, "layer_%d.nb4" % L)
        if os.path.isfile(p):
            have += os.path.getsize(p)
    need = max(0, int(raw * SIZE_FRACTION) - have)
    probe = dst
    while probe and not os.path.isdir(probe):
        parent = os.path.dirname(probe)
        if parent == probe:
            break
        probe = parent
    free = int(disk_usage(probe or ".").free)
    return need, free, free - need


def main(argv=None, disk_usage=shutil.disk_usage):
    ap = argparse.ArgumentParser(description="Make the compressed expert-pack copy for NEURAHASH_ST_GPU4=1")
    ap.add_argument("--packs", required=True, help="the raw expert pack directory (read-only)")
    ap.add_argument("--out", required=True, help="where to write the compressed set (e.g. <packs>_c4)")
    ap.add_argument("--layers", default="all", help="'all' (default) or a comma list of layer numbers")
    ap.add_argument("--jobs", type=int, default=1, help="parallel conversions (each holds ~3 GB of RAM)")
    ap.add_argument("--min-free-gb", type=float, default=MIN_FREE_GB_DEFAULT,
                    help="refuse if less than this would be left free on the output drive (default 20)")
    a = ap.parse_args(argv)
    src, dst = os.path.abspath(a.packs), os.path.abspath(a.out)
    if not os.path.isdir(src):
        print("REFUSED: --packs %s is not a directory" % src, flush=True)
        return 3
    if os.path.normcase(dst) == os.path.normcase(src) or os.path.normcase(dst).startswith(os.path.normcase(src) + os.sep):
        print("REFUSED: --out must be outside --packs", flush=True)
        return 3
    layers = NB._layers(a.layers, src)
    if not layers:
        print("REFUSED: no layer_<n>.safetensors in %s" % src, flush=True)
        return 3
    need, free, after = plan_space(src, dst, layers, disk_usage)
    print("SPACE layers %d need ~%.1f GB, free %.1f GB on the output drive, left after ~%.1f GB (minimum %.1f GB)"
          % (len(layers), need / 1e9, free / 1e9, after / 1e9, a.min_free_gb), flush=True)
    if after < a.min_free_gb * 1e9:
        print("REFUSED: only ~%.1f GB would be left free (< %.1f GB); free space or choose another --out"
              % (after / 1e9, a.min_free_gb), flush=True)
        return 3
    rc = NB.cmd_convert(argparse.Namespace(src=src, dst=dst, layers=",".join(str(L) for L in layers),
                                           jobs=max(1, a.jobs), group=NB.G_DEFAULT))
    if rc != 0:
        print("FAILED: conversion reported errors (see CONVERT_ERROR); the set file lists only good layers", flush=True)
        return rc
    print("VERIFY every layer against its raw pack (sha256 + byte-equal) ...", flush=True)
    rv = NB.cmd_verify(argparse.Namespace(src=src, dst=dst, layers=",".join(str(L) for L in layers)))
    if rv != 0:
        print("FAILED: verification found bad layers (see VERIFY ... FAIL); do not use this set", flush=True)
        return rv
    print("DONE: %d layers converted and verified in %s. Turn it on with NEURAHASH_ST_GPU4=1 (and "
          "NEURAHASH_SEAT_PACK_C4_DIR=%s if it is not <packs>_c4)." % (len(layers), dst, dst), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
