"""nb4_codec.py -- option 3 (STREAMING_8GB_SCOPE_2026-12-08 sec. 3, Stage 3c): lossless "nibble-4" GPU-decodable
copies of the GLM expert packs. STAGING (opt3c_1208).

THE BYTES CANNOT MOVE. A .nb4 file is a lossless re-coding of the two bf16 slab tensors (`down`, `gate_up`) of
`layer_L.safetensors`; decoding it yields the pack's bytes exactly. The converter proves that for every file it
writes (an INDEPENDENT numpy decoder over the bytes re-read from disk, sha256 of header + decoded tensors == sha256 of
the raw pack) before it lists the file in the set manifest. The streamer (glm_arc_eval.py, NEURAHASH_ST_GPU4=1)
checks a 64-bit position-keyed checksum of every decoded tensor ON THE GPU against the value the converter computed
from the RAW bytes, and the full sha256 of every layer on its first decode in a process; a mismatch refuses the file
(the raw pack is served instead), it is never trained on.

Code (table-free; one rule for every layer; Stage 3b, STREAMING_OPT3_DECODE_2026-12-08.md):
  bf16 word = hi byte (sign + 7 exponent bits) | lo byte (little endian: lo first).
  hi in 55..62   -> code hi-55   (0..7)
  hi in 183..190 -> code hi-175  (8..15)
  decode: hi = ((c & 8) << 4) | (55 + (c & 7))
  any other hi -> code 0 + an ESCAPE (int32 tensor-relative element position, u8 hi), applied after the bulk decode.

File layout (all integers little endian):
  [0:4]  b"NB4G"   [4:8] u32 version (1)   [8:16] u64 json_len   [16:16+json_len] JSON (utf-8)
  sections, each starting at a multiple of 4096: per tensor codes (N/2 B), lo (N B), pos (4*n_esc B, int32),
  val (n_esc B), idx ((ceil(N/G)+1) * 8 B, int64 cumulative escape counts at every G-element boundary).
JSON: {"format":"nb4g","version":1,"G":G,"source":{"name","size","sha256","stamp","header_hex"},
       "tensors":[{"name","dtype","shape","n","src_off","codes":[off,len],"lo":[..],"pos":[..],"val":[..],"idx":[..],
                   "n_esc","cksum"}...] (FILE order of the source), "esc_max_by_chunk":{"<C>": max escapes in any
       C-element window aligned to C, over all tensors}, "file_size"}
Set manifest `nb4_set.json` in the same directory: one entry per layer file with its size, the sha256 of its JSON
header bytes, the source's name/size/sha256/stamp. The streamer uses a set only when it matches.

Checksum (cksum): the tensor's bytes as little-endian uint32 words w_i, i = 0..W-1:
  x = w_i | (i << 32); x ^= x>>33; x *= 0xff51afd7ed558ccd; x ^= x>>33; x *= 0xc4ceb9fe1a85ec53; x ^= x>>33
  cksum = sum(x) mod 2^64.   (murmur3 fmix64; the CUDA kernel nb4_cks computes the same.)

usage:
  python nb4_codec.py convert --src D:/glm_pack --dst D:/glm_pack_c4 [--layers all|1,2] [--jobs 3] [--group 1048576]
  python nb4_codec.py verify  --src D:/glm_pack --dst D:/glm_pack_c4 [--layers ...]   (re-decode every file, sha)
  python nb4_codec.py selftest                                                         (numpy only, no CUDA)
"""
import argparse
import hashlib
import json
import os
import struct
import sys
import time

import numpy as np

MAGIC = b"NB4G"
VERSION = 1
ALIGN = 4096
G_DEFAULT = 1 << 20
SET_NAME = "nb4_set.json"
SLAB_NAMES = ("down", "gate_up")          # the two tensors the streamer reads (`_ST_SLAB_NAMES`, any order)
_C1 = np.uint64(0xff51afd7ed558ccd)
_C2 = np.uint64(0xc4ceb9fe1a85ec53)
_S33 = np.uint64(33)
_S32 = np.uint64(32)
_MASK = (1 << 64) - 1

KSRC = r'''
extern "C" __global__ void nb4_dec(const unsigned int* __restrict__ codes, const uint2* __restrict__ lo,
                                   uint4* __restrict__ out, int n8) {
  int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n8; i += stride) {
    unsigned int c = codes[i];
    uint2 l = lo[i];
    unsigned int w[4];
#pragma unroll
    for (int k = 0; k < 4; k++) {
      unsigned int cb = (c >> (8 * k)) & 255u;
      unsigned int lw = (k < 2) ? l.x : l.y;
      unsigned int lb = (lw >> (16 * (k & 1))) & 0xFFFFu;
      unsigned int c0 = cb & 15u, c1 = cb >> 4;
      unsigned int h0 = ((c0 & 8u) << 4) | (55u + (c0 & 7u));
      unsigned int h1 = ((c1 & 8u) << 4) | (55u + (c1 & 7u));
      w[k] = (h0 << 8) | (lb & 255u) | (((h1 << 8) | (lb >> 8)) << 16);
    }
    out[i] = make_uint4(w[0], w[1], w[2], w[3]);
  }
}
extern "C" __global__ void nb4_esc(unsigned char* out, const int* pos, const unsigned char* val, int n, int base,
                                   int m) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    int p = pos[i] - base;
    if (p >= 0 && p < m) out[2 * (long long)p + 1] = val[i];
  }
}
extern "C" __global__ void nb4_cks(const unsigned int* __restrict__ w, int n, unsigned long long* acc) {
  __shared__ unsigned long long sh[256];
  unsigned long long a = 0ULL;
  int stride = gridDim.x * blockDim.x;
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    unsigned long long x = (unsigned long long)w[i] | ((unsigned long long)(unsigned int)i << 32);
    x ^= x >> 33; x *= 0xff51afd7ed558ccdULL; x ^= x >> 33; x *= 0xc4ceb9fe1a85ec53ULL; x ^= x >> 33;
    a += x;
  }
  sh[threadIdx.x] = a;
  __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (threadIdx.x < s) sh[threadIdx.x] += sh[threadIdx.x + s];
    __syncthreads();
  }
  if (threadIdx.x == 0) atomicAdd(acc, sh[0]);
}
'''
KSRC_SHA = hashlib.sha256(KSRC.encode("utf-8")).hexdigest()


class Nb4Error(Exception):
    """Any defect of a .nb4 file or set: format, version, binding, content."""


# --------------------------------------------------------------------------------------------- helpers
def _align(x, a=ALIGN):
    return -(-int(x) // a) * a


def st_header(raw_head):
    """(n, hdr dict, base) of a safetensors file from its first bytes."""
    n = struct.unpack("<Q", bytes(raw_head[:8]))[0]
    if not 0 < n <= (100 << 20):
        raise Nb4Error("safetensors header length %d out of range" % n)
    if len(raw_head) < 8 + n:
        raise Nb4Error("need %d header bytes, have %d" % (8 + n, len(raw_head)))
    return n, json.loads(bytes(raw_head[8:8 + n]).decode("utf-8")), 8 + n


def slab_plan(hdr, base, size, names=SLAB_NAMES):
    """The pack's slab tensors in FILE order; requires exactly `names`, BF16, contiguous from `base` to EOF, N % 8 == 0
    -- so sha256(header bytes + tensors in file order) is the sha256 of the whole file."""
    keys = sorted(k for k in hdr if k != "__metadata__")
    if keys != sorted(names):
        raise Nb4Error("pack tensors %s != %s" % (keys, sorted(names)))
    ts = sorted(((hdr[k]["data_offsets"][0], hdr[k]["data_offsets"][1], k) for k in keys))
    pos, plan = 0, []
    for a, b, k in ts:
        if hdr[k]["dtype"] != "BF16":
            raise Nb4Error("%s dtype %s (want BF16)" % (k, hdr[k]["dtype"]))
        if a != pos:
            raise Nb4Error("gap before %s (%d != %d)" % (k, a, pos))
        n = (b - a) // 2
        if (b - a) % 2 or n % 8:
            raise Nb4Error("%s: %d bytes is not a multiple of 16" % (k, b - a))
        if int(np.prod(hdr[k]["shape"])) != n:
            raise Nb4Error("%s: shape %s does not match %d elements" % (k, hdr[k]["shape"], n))
        plan.append({"name": k, "dtype": "BF16", "shape": list(hdr[k]["shape"]), "n": n, "src_off": base + a})
        pos = b
    if base + pos != size:
        raise Nb4Error("tensor data ends at %d, file size %d" % (base + pos, size))
    return plan


def cksum_words(u8):
    """The position-keyed 64-bit checksum of a uint8 array (length % 4 == 0); see module docstring."""
    w = np.ascontiguousarray(u8).view("<u4")
    S, CH = 0, 1 << 22
    for s in range(0, w.size, CH):
        x = w[s:s + CH].astype(np.uint64)
        x |= np.arange(s, s + x.size, dtype=np.uint64) << _S32
        x ^= x >> _S33
        x *= _C1
        x ^= x >> _S33
        x *= _C2
        x ^= x >> _S33
        S = (S + int(x.sum(dtype=np.uint64))) & _MASK
    return S


def encode_tensor(raw_u8, G):
    """raw bf16 bytes (uint8, len 2N) -> dict of numpy sections + n_esc. Chunked to bound host memory."""
    u16 = np.ascontiguousarray(raw_u8).view("<u2")
    N = u16.size
    codes = np.empty(N // 2, np.uint8)
    lo = np.empty(N, np.uint8)
    pos_l, val_l = [], []
    S = 1 << 24
    for s in range(0, N, S):
        w = u16[s:s + S]
        hi = (w >> 8).astype(np.uint8)
        lo[s:s + w.size] = (w & 0xFF).astype(np.uint8)
        in_lo = (hi >= 55) & (hi <= 62)
        in_hi = (hi >= 183) & (hi <= 190)
        h16 = hi.astype(np.int16)
        code = np.where(in_lo, h16 - 55, np.where(in_hi, h16 - 175, 0)).astype(np.uint8)
        codes[s // 2:(s + w.size) // 2] = code[0::2] | (code[1::2] << 4)
        e = np.flatnonzero(~(in_lo | in_hi))
        pos_l.append((e + s).astype(np.int64))
        val_l.append(hi[e])
    pos = np.concatenate(pos_l) if pos_l else np.zeros(0, np.int64)
    val = np.concatenate(val_l) if val_l else np.zeros(0, np.uint8)
    if N >= (1 << 31):
        raise Nb4Error("tensor of %d elements: int32 positions do not suffice" % N)
    nG = -(-N // G)
    bounds = np.minimum(np.arange(0, nG + 1, dtype=np.int64) * G, N)
    idx = np.searchsorted(pos, bounds).astype(np.int64)
    return {"codes": codes, "lo": lo, "pos": pos.astype(np.int32), "val": val.astype(np.uint8), "idx": idx,
            "n_esc": int(pos.size)}


def esc_max_by_chunk(idx, G, N):
    """{C: max escapes in any C-aligned window} for C = G * 2^k up to max(16 Mi, N)."""
    out, C = {}, G
    top = max(16 << 20, G)
    while C <= top:
        step = C // G
        b = idx[::step]
        if b[-1] != idx[-1]:
            b = np.concatenate([b, idx[-1:]])
        out[str(C)] = int(np.max(np.diff(b))) if b.size > 1 else 0
        C *= 2
    return out


def decode_tensor_np(codes, lo, pos, val):
    """INDEPENDENT numpy decoder (not an emulation of the kernel): -> uint8 bf16 bytes."""
    N = lo.size
    c = np.empty(N, np.uint8)
    c[0::2] = codes & 15
    c[1::2] = codes >> 4
    hi = ((c & 8) << 4) | (55 + (c & 7))
    hi = hi.astype(np.uint8)
    if pos.size:
        hi[pos.astype(np.int64)] = val
    out = np.empty(2 * N, np.uint8)
    out[0::2] = lo
    out[1::2] = hi
    return out


def decode_like_kernel_np(codes, lo):
    """Bit-for-bit numpy emulation of nb4_dec (same uint32 / uint2 / uint4 views); escapes NOT applied."""
    c = np.ascontiguousarray(codes).view("<u4").astype(np.uint64)
    l = np.ascontiguousarray(lo).view("<u4").reshape(-1, 2).astype(np.uint64)
    out = np.empty((c.size, 4), np.uint64)
    for k in range(4):
        cb = (c >> np.uint64(8 * k)) & np.uint64(255)
        lw = l[:, 0] if k < 2 else l[:, 1]
        lb = (lw >> np.uint64(16 * (k & 1))) & np.uint64(0xFFFF)
        c0, c1 = cb & np.uint64(15), cb >> np.uint64(4)
        h0 = ((c0 & np.uint64(8)) << np.uint64(4)) | (np.uint64(55) + (c0 & np.uint64(7)))
        h1 = ((c1 & np.uint64(8)) << np.uint64(4)) | (np.uint64(55) + (c1 & np.uint64(7)))
        out[:, k] = ((h0 << np.uint64(8)) | (lb & np.uint64(255)) |
                     (((h1 << np.uint64(8)) | (lb >> np.uint64(8))) << np.uint64(16))) & np.uint64(0xFFFFFFFF)
    return out.astype("<u4").reshape(-1).view(np.uint8)


# --------------------------------------------------------------------------------------------- the file
class Header(object):
    """A parsed .nb4 header. `raw` = the JSON bytes (their sha256 is what the set manifest binds)."""

    def __init__(self, raw, path=None):
        self.raw = bytes(raw)
        self.path = path
        try:
            j = json.loads(self.raw.decode("utf-8"))
        except Exception as e:                                                # noqa: BLE001
            raise Nb4Error("%s: header JSON unreadable: %s" % (path, e))
        if j.get("format") != "nb4g" or j.get("version") != VERSION:
            raise Nb4Error("%s: format %r version %r (want nb4g %d)" % (path, j.get("format"), j.get("version"),
                                                                        VERSION))
        self.j = j
        self.G = int(j["G"])
        self.source = j["source"]
        self.tensors = j["tensors"]
        self.file_size = int(j["file_size"])
        self.esc_max = dict((int(k), int(v)) for k, v in j["esc_max_by_chunk"].items())
        self.sha = hashlib.sha256(self.raw).hexdigest()

    def tensor(self, name):
        for t in self.tensors:
            if t["name"] == name:
                return t
        raise Nb4Error("%s: no tensor %r" % (self.path, name))

    def source_header_bytes(self):
        return bytes.fromhex(self.source["header_hex"])


def parse_header_bytes(buf, path=None):
    """Header from the first bytes of a .nb4 (a bytes-like holding at least 16 + json_len bytes)."""
    b = bytes(buf[:16])
    if len(b) < 16 or b[:4] != MAGIC:
        raise Nb4Error("%s: not an nb4 file (magic %r)" % (path, b[:4]))
    ver = struct.unpack("<I", b[4:8])[0]
    if ver != VERSION:
        raise Nb4Error("%s: nb4 version %d (want %d)" % (path, ver, VERSION))
    jl = struct.unpack("<Q", b[8:16])[0]
    if not 0 < jl <= (16 << 20):
        raise Nb4Error("%s: json length %d out of range" % (path, jl))
    if len(buf) < 16 + jl:
        raise Nb4Error("%s: truncated header" % path)
    return Header(bytes(buf[16:16 + jl]), path)


def read_header(path):
    with open(path, "rb") as f:
        head = f.read(16)
        if len(head) < 16:
            raise Nb4Error("%s: truncated" % path)
        jl = struct.unpack("<Q", head[8:16])[0]
        if head[:4] != MAGIC or not 0 < jl <= (16 << 20):
            raise Nb4Error("%s: not an nb4 file" % path)
        rest = f.read(jl)
    return parse_header_bytes(head + rest, path)


def convert_one(src_path, dst_path, G=G_DEFAULT):
    """Convert one pack and VERIFY the written file. Returns the manifest entry. Never modifies `src_path`."""
    t0 = time.time()
    st = os.stat(src_path)
    stamp = [st.st_size, st.st_mtime_ns]
    with open(src_path, "rb") as f:
        raw = np.frombuffer(f.read(), np.uint8)
    if raw.size != st.st_size:
        raise Nb4Error("%s: short read %d of %d" % (src_path, raw.size, st.st_size))
    src_sha = hashlib.sha256(raw.data).hexdigest()
    n, hdr, base = st_header(raw[:min(raw.size, 1 << 20)])
    plan = slab_plan(hdr, base, raw.size)
    t_read = time.time() - t0
    enc, offs, at = [], [], None
    secs = []
    for t in plan:
        e = encode_tensor(raw[t["src_off"]:t["src_off"] + 2 * t["n"]], G)
        t["cksum"] = "%016x" % cksum_words(raw[t["src_off"]:t["src_off"] + 2 * t["n"]])
        t["n_esc"] = e["n_esc"]
        enc.append(e)
    # layout: header placeholder size first (two passes so the JSON size is known)
    def build_json(start):
        at = start
        tl, emax = [], {}
        for t, e in zip(plan, enc):
            d = dict(t)
            for k in ("codes", "lo", "pos", "val", "idx"):
                nb = int(e[k].nbytes)
                d[k] = [at, nb]
                at = _align(at + nb)
            tl.append(d)
            for C, v in esc_max_by_chunk(e["idx"], G, t["n"]).items():
                emax[C] = max(emax.get(C, 0), v)
        j = {"format": "nb4g", "version": VERSION, "G": G,
             "source": {"name": os.path.basename(src_path), "size": int(raw.size), "sha256": src_sha, "stamp": stamp,
                        "header_hex": bytes(raw[:base]).hex()},
             "tensors": tl, "esc_max_by_chunk": emax, "file_size": at, "kernel_src_sha256": KSRC_SHA}
        return j, at
    start = ALIGN
    while True:
        j, end = build_json(start)
        jb = json.dumps(j, sort_keys=True).encode("utf-8")
        need = _align(16 + len(jb))
        if need <= start:
            break
        start = need
    tmp = dst_path + ".tmp"
    with open(tmp, "wb") as f:
        f.write(MAGIC + struct.pack("<I", VERSION) + struct.pack("<Q", len(jb)) + jb)
        for d, e in zip(j["tensors"], enc):
            for k in ("codes", "lo", "pos", "val", "idx"):
                off, nb = d[k]
                f.seek(off)
                f.write(memoryview(np.ascontiguousarray(e[k])).cast("B"))
        f.truncate(end)
    del enc
    t_enc = time.time() - t0 - t_read
    v = verify_file(tmp, expect_sha=src_sha)
    os.replace(tmp, dst_path)
    h = read_header(dst_path)
    return {"layer_file": os.path.basename(dst_path), "size": os.path.getsize(dst_path), "header_sha256": h.sha,
            "source": {"name": os.path.basename(src_path), "size": int(raw.size), "sha256": src_sha, "stamp": stamp},
            "n_esc": sum(t["n_esc"] for t in h.tensors), "ratio": raw.size / float(os.path.getsize(dst_path)),
            "verify": v, "t_read_s": round(t_read, 2), "t_encode_s": round(t_enc, 2),
            "t_total_s": round(time.time() - t0, 2)}


def verify_file(path, expect_sha=None, src_path=None):
    """Re-read `path` from disk, decode it with the INDEPENDENT numpy decoder, and require sha256(source header +
    decoded tensors in file order) == the recorded source sha256 (== expect_sha if given), and each tensor's checksum
    of the decoded bytes == the recorded cksum. Optionally compare against the raw pack bytes too."""
    t0 = time.time()
    h = read_header(path)
    if os.path.getsize(path) != h.file_size:
        raise Nb4Error("%s: size %d != header file_size %d" % (path, os.path.getsize(path), h.file_size))
    with open(path, "rb") as f:
        buf = np.frombuffer(f.read(), np.uint8)
    hs = hashlib.sha256()
    hb = h.source_header_bytes()
    hs.update(hb)
    raw = None
    if src_path is not None:
        with open(src_path, "rb") as f:
            raw = np.frombuffer(f.read(), np.uint8)
    for t in h.tensors:
        sec = {}
        for k, dt in (("codes", np.uint8), ("lo", np.uint8), ("pos", np.int32), ("val", np.uint8), ("idx", np.int64)):
            off, nb = t[k]
            sec[k] = buf[off:off + nb].view(dt)
        idx = sec["idx"]
        if idx[0] != 0 or idx[-1] != t["n_esc"] or np.any(np.diff(idx) < 0) or sec["pos"].size != t["n_esc"]:
            raise Nb4Error("%s: %s escape index inconsistent" % (path, t["name"]))
        if sec["pos"].size and (sec["pos"].min() < 0 or sec["pos"].max() >= t["n"]):
            raise Nb4Error("%s: %s escape position out of range" % (path, t["name"]))
        dec = decode_tensor_np(sec["codes"], sec["lo"], sec["pos"], sec["val"])
        if "%016x" % cksum_words(dec) != t["cksum"]:
            raise Nb4Error("%s: %s checksum of the decoded bytes != recorded" % (path, t["name"]))
        if raw is not None and not np.array_equal(dec, raw[t["src_off"]:t["src_off"] + 2 * t["n"]]):
            raise Nb4Error("%s: %s decoded bytes differ from the raw pack" % (path, t["name"]))
        hs.update(dec.data)
        del dec
    got = hs.hexdigest()
    want = h.source["sha256"]
    if got != want or (expect_sha is not None and got != expect_sha):
        raise Nb4Error("%s: sha256 of the decoded pack %s != recorded %s / expected %s" % (path, got, want, expect_sha))
    return {"sha256_decoded": got, "equal_raw_bytes": raw is not None, "s": round(time.time() - t0, 2)}


def load_set(dst):
    p = os.path.join(dst, SET_NAME)
    with open(p, "r", encoding="utf-8") as f:
        return json.load(f)


def _write_set(dst, entries, G):
    p = os.path.join(dst, SET_NAME)
    s = {"format": "nb4g-set", "version": VERSION, "G": G, "kernel_src_sha256": KSRC_SHA,
         "layers": dict((e["layer_file"], e) for e in sorted(entries, key=lambda e: e["layer_file"])),
         "written": time.strftime("%Y-%m-%d %H:%M:%S")}
    with open(p + ".tmp", "w", encoding="utf-8") as f:
        json.dump(s, f, indent=1, sort_keys=True)
    os.replace(p + ".tmp", p)


def _job(args):
    src, dst, G = args
    try:
        return convert_one(src, dst, G)
    except Exception as e:                                                    # noqa: BLE001
        return {"layer_file": os.path.basename(dst), "error": "%s: %s" % (type(e).__name__, e)}


def _layers(arg, src):
    if arg == "all":
        out = []
        for fn in os.listdir(src):
            if fn.startswith("layer_") and fn.endswith(".safetensors"):
                out.append(int(fn[6:-12]))
        return sorted(out)
    return [int(x) for x in arg.split(",") if x.strip()]


def cmd_convert(a):
    os.makedirs(a.dst, exist_ok=True)
    if os.path.abspath(a.dst) == os.path.abspath(a.src):
        raise SystemExit("REFUSED: --dst must differ from --src")
    layers = _layers(a.layers, a.src)
    jobs = [(os.path.join(a.src, "layer_%d.safetensors" % L), os.path.join(a.dst, "layer_%d.nb4" % L), a.group)
            for L in layers]
    entries, errs = [], []
    try:
        old = load_set(a.dst)["layers"]
    except Exception:                                                         # noqa: BLE001
        old = {}
    t0 = time.time()
    if a.jobs > 1:
        import multiprocessing as mp
        with mp.Pool(a.jobs) as pool:
            for r in pool.imap_unordered(_job, jobs):
                (errs if "error" in r else entries).append(r)
                print("CONVERT %s %s t+%.0fs" % (r["layer_file"], r.get("error") or
                      "ratio %.4f esc %d verify %s %.1fs" % (r["ratio"], r["n_esc"], r["verify"]["sha256_decoded"][:16],
                                                            r["t_total_s"]), time.time() - t0), flush=True)
    else:
        for j in jobs:
            r = _job(j)
            (errs if "error" in r else entries).append(r)
            print("CONVERT %s %s t+%.0fs" % (r["layer_file"], r.get("error") or
                  "ratio %.4f esc %d verify %s %.1fs" % (r["ratio"], r["n_esc"], r["verify"]["sha256_decoded"][:16],
                                                        r["t_total_s"]), time.time() - t0), flush=True)
    for e in entries:
        old[e["layer_file"]] = e
    for e in errs:
        old.pop(e["layer_file"], None)
    _write_set(a.dst, list(old.values()), a.group)
    tot_in = sum(e["source"]["size"] for e in entries)
    tot_out = sum(e["size"] for e in entries)
    print("CONVERT_SUMMARY ok %d errors %d raw %.3f GB -> nb4 %.3f GB ratio %.4f wall %.0fs"
          % (len(entries), len(errs), tot_in / 1e9, tot_out / 1e9, (tot_in / float(tot_out)) if tot_out else 0,
             time.time() - t0), flush=True)
    for e in errs:
        print("CONVERT_ERROR %s %s" % (e["layer_file"], e["error"]), flush=True)
    return 0 if not errs else 2


def cmd_verify(a):
    s = load_set(a.dst)
    layers = _layers(a.layers, a.src)
    bad = 0
    for L in layers:
        fn = "layer_%d.nb4" % L
        e = s["layers"].get(fn)
        p = os.path.join(a.dst, fn)
        try:
            if e is None:
                raise Nb4Error("not in the set manifest")
            h = read_header(p)
            if h.sha != e["header_sha256"] or os.path.getsize(p) != e["size"]:
                raise Nb4Error("does not match the set manifest")
            src = os.path.join(a.src, "layer_%d.safetensors" % L)
            v = verify_file(p, expect_sha=e["source"]["sha256"], src_path=src if os.path.isfile(src) else None)
            print("VERIFY %s OK sha %s equal_raw_bytes %s %.1fs" % (fn, v["sha256_decoded"][:16], v["equal_raw_bytes"],
                                                                    v["s"]), flush=True)
        except Exception as ex:                                               # noqa: BLE001
            bad += 1
            print("VERIFY %s FAIL %s: %s" % (fn, type(ex).__name__, ex), flush=True)
    print("VERIFY_SUMMARY layers %d bad %d" % (len(layers), bad), flush=True)
    return 0 if not bad else 2


def synth_bf16(n, seed):
    """Weight-like bf16 bytes (normal 0.02 + some zeros, large values, tiny values): realistic escape mix."""
    r = np.random.default_rng(seed)
    x = (r.standard_normal(n) * 0.02).astype(np.float32)
    k = max(1, n // 1000)
    x[r.integers(0, n, k)] = 0.0
    x[r.integers(0, n, k)] = r.standard_normal(k).astype(np.float32) * 8
    x[r.integers(0, n, k)] = r.standard_normal(k).astype(np.float32) * 1e-7
    u = x.view(np.uint32)
    return (u >> 16).astype("<u2").view(np.uint8)


def cmd_selftest(_a):
    ok = True
    for n, G in ((1 << 16, 4096), (3 * 8 * 4096, 4096)):
        raw = synth_bf16(n, n)
        e = encode_tensor(raw, G)
        d1 = decode_tensor_np(e["codes"], e["lo"], e["pos"], e["val"])
        d2 = decode_like_kernel_np(e["codes"], e["lo"])
        d2[2 * e["pos"].astype(np.int64) + 1] = e["val"]
        neg = decode_like_kernel_np(e["codes"], e["lo"])
        mis = int(np.count_nonzero(neg != raw))
        a = bool(np.array_equal(d1, raw)) and bool(np.array_equal(d2, raw)) and mis == e["n_esc"] and e["n_esc"] > 0
        a = a and cksum_words(d1) == cksum_words(raw)
        bad = d1.copy()
        bad[7] ^= 1
        a = a and cksum_words(bad) != cksum_words(raw)
        print("SELFTEST n=%d G=%d esc=%d indep_eq=%s kernel_emul_eq=%s mis_without_esc=%d %s"
              % (n, G, e["n_esc"], np.array_equal(d1, raw), np.array_equal(d2, raw), mis, "PASS" if a else "FAIL"))
        ok = ok and a
    print("SELFTEST", "PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["convert", "verify", "selftest"])
    ap.add_argument("--src")
    ap.add_argument("--dst")
    ap.add_argument("--layers", default="all")
    ap.add_argument("--jobs", type=int, default=1)
    ap.add_argument("--group", type=int, default=G_DEFAULT)
    a = ap.parse_args(argv)
    if a.cmd == "selftest":
        return cmd_selftest(a)
    if not a.src or not a.dst:
        raise SystemExit("--src and --dst are required")
    return cmd_convert(a) if a.cmd == "convert" else cmd_verify(a)


if __name__ == "__main__":
    sys.exit(main())
