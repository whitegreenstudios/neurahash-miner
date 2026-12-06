"""The runner process of a shared-round seat (release 3.10.0; started ONLY by tools/sr_seat.py).

tools/sr_seat.py prepares a seat (bundle, derived corpus, row binding, VRAM rule, fingerprint) and starts this file in
a FRESH Python process laid out the way glm-node starts its runner: cwd = the runner's directory, the runner's
directory first on sys.path, this file's directory (the repository's tools/) removed, no PYTHONPATH. So the runner's
own imports (wan_gradient_chain_ckpt, lmbwd_core, glm-node/tools/...) resolve exactly as in the glm-node trial, and
nothing of the repository's tools/ or packages is imported here: stdlib, numpy and torch only.

What it does, from a job file (JSON) the seat wrote:
  * mode "run": installs two torch.optim.AdamW hooks -- load_state_dict puts theta_r and the start state (m, v, t)
    into the optimizer, read back bit for bit; step snapshots the optimizer before call 1 and after call H --,
    imports the runner as a module, replaces its load_step_ckpt with resume_loader (the --resume-from file is the
    seat's header: step t; the runner's own fresh surface is kept, the optimizer's load_state_dict does the install),
    and calls the runner's main(argv);
  * mode "theta0": no install; the step hook snapshots before call 1 and stops the runner (nothing is trained).
Before the runner: bf16 reduced-precision reductions OFF (read back) and CUDA not initialised (the runner's own
--vram-cap must come first). The snapshots and the torch-side fingerprint fields go to the job's out file (npz + json);
the seat checks and turns them into the seat output.
"""
from __future__ import annotations

import importlib.util
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
HEADER_TAG = "nrh-sr-seat-resume-header/1"
EXIT_REFUSED = 3


def _bits(a):
    import numpy as np
    return np.ascontiguousarray(np.asarray(a, np.float32)).view(np.uint32)


def install_start_state(opt, job, theta, state, torch_mod):
    """theta_r and the start state into an AdamW optimizer (optimizer order = the job's names), read back bit for bit
    (torch's layout: exp_avg / exp_avg_sq like the param, step a float32 scalar tensor)."""
    import numpy as np
    t = torch_mod
    names = job["names"]
    ps = [p for g in opt.param_groups for p in g["params"]]
    if len(ps) != len(names):
        raise RuntimeError("optimizer holds %d params, bundle %d" % (len(ps), len(names)))
    opt.state.clear()
    with t.no_grad():
        for n, p in zip(names, ps):
            th = theta[n]
            if tuple(p.shape) != tuple(th.shape):
                raise RuntimeError("param %s shape %s != bundle %s" % (n, tuple(p.shape), th.shape))
            p.copy_(t.from_numpy(np.ascontiguousarray(th)).to(p.device, p.dtype))
            if not np.array_equal(_bits(p.detach().float().cpu().numpy()), _bits(th)):
                raise RuntimeError("theta %s is not representable in the param dtype %s" % (n, p.dtype))
    if job["fresh"]:
        return {"installed": len(ps), "state": "fresh"}
    group_of = [g for g in opt.param_groups for _p in g["params"]]
    for n, p, g in zip(names, ps, group_of):
        dev_step = bool(g.get("capturable")) or bool(g.get("fused"))
        step = (t.tensor(float(job["t"]), dtype=t.float32, device=p.device) if dev_step
                else t.tensor(float(job["t"]), dtype=t.float32))
        m = t.from_numpy(np.ascontiguousarray(state["m"][n])).to(p.device, p.dtype)
        v = t.from_numpy(np.ascontiguousarray(state["v"][n])).to(p.device, p.dtype)
        opt.state[p] = {"step": step, "exp_avg": m, "exp_avg_sq": v}
        if not (np.array_equal(_bits(m.float().cpu().numpy()), _bits(state["m"][n]))
                and np.array_equal(_bits(v.float().cpu().numpy()), _bits(state["v"][n]))):
            raise RuntimeError("state %s is not representable in the param dtype %s" % (n, p.dtype))
    return {"installed": len(ps), "state": "kept", "t": int(job["t"])}


def snapshot(opt):
    """The optimizer (optimizer order) as numpy arrays: params, m, v, step, lr."""
    params, m, v, st, lr = [], [], [], [], []
    for g in opt.param_groups:
        lr.append(float(g["lr"]))
        for p in g["params"]:
            params.append(p.detach().float().cpu().numpy().copy())
            s = opt.state.get(p, {})
            if "exp_avg" in s:
                m.append(s["exp_avg"].detach().float().cpu().numpy().copy())
                v.append(s["exp_avg_sq"].detach().float().cpu().numpy().copy())
                stp = s["step"]
                st.append(float(stp.item() if hasattr(stp, "item") else stp))
            else:
                m.append(None)
                v.append(None)
                st.append(0.0)
    return {"params": params, "m": m, "v": v, "step": st, "lr": lr}


class Captured(Exception):
    """theta0: the start snapshot is taken; nothing is trained."""


class SeatHooks:
    """The two AdamW hooks of one seat. install() patches torch.optim.AdamW; restore() undoes it."""

    def __init__(self, job, theta, state, torch_mod, log=print):
        self.job, self.theta, self.state, self.t, self.log = job, theta, state, torch_mod, log
        self.capture_only = job["mode"] == "theta0"
        self.installed, self.calls, self.snaps, self._orig = None, 0, {}, None

    def install(self):
        A = self.t.optim.AdamW
        self._orig = (A.load_state_dict, A.step)
        hooks = self

        def load_state_dict(opt, _sd):
            if hooks.capture_only:
                raise RuntimeError("seat: a theta0 start must not resume")
            if hooks.installed is not None:
                raise RuntimeError("seat: load_state_dict called twice")
            hooks.installed = install_start_state(opt, hooks.job, hooks.theta, hooks.state, hooks.t)
            hooks.log("[seat] start state installed: %s" % (hooks.installed,))

        def step(opt, *a, **k):
            if hooks.calls == 0:
                if hooks.installed is None and not hooks.capture_only:
                    raise RuntimeError("seat: optimizer stepped before the bundle was installed")
                hooks.snaps["start"] = snapshot(opt)
                if hooks.capture_only:
                    raise Captured()
            out = hooks._orig[1](opt, *a, **k)
            hooks.calls += 1
            if hooks.calls == int(hooks.job["h_steps"]):
                hooks.snaps["end"] = snapshot(opt)
                hooks.log("[seat] end snapshot after call %d" % hooks.calls)
            return out

        A.load_state_dict, A.step = load_state_dict, step

    def restore(self):
        if self._orig:
            self.t.optim.AdamW.load_state_dict, self.t.optim.AdamW.step = self._orig


def resume_loader(job, torch_mod):
    """The runner's load_step_ckpt for a seat: check the header, keep the runner's fresh surface, call the optimizer's
    load_state_dict (the hook installs the bundle). Returns (step, cursor, seen, acc) = (t, t*rps, t*rps, {})."""
    t, rps = int(job["t"]), int(job["rows_per_step"])

    def load_step_ckpt(path, surface, opt, log, expert_targets=None):
        blob = torch_mod.load(path, map_location="cpu", weights_only=False)
        if blob.get("tag") != HEADER_TAG or blob.get("bundle_id") != job["bundle_id"]:
            raise RuntimeError("seat: --resume-from is not this bundle's seat header")
        if int(blob["step"]) != t:
            raise RuntimeError("seat: header step %s != bundle t %d" % (blob["step"], t))
        if expert_targets is not None and expert_targets != blob["expert_targets"]:
            raise RuntimeError("seat: runner --expert-targets %s != recipe %s" % (expert_targets, blob["expert_targets"]))
        opt.load_state_dict({})
        log("  SEAT START at step %d (bundle %s)" % (t, job["bundle_id"][:16]))
        return t, t * rps, t * rps, {}
    return load_step_ckpt


def write_header(path, job, torch_mod):
    rps = int(job["rows_per_step"])
    blob = {"format": 2, "tag": HEADER_TAG, "step": int(job["t"]), "cursor": int(job["t"]) * rps,
            "seen": int(job["t"]) * rps, "acc": {}, "expert_targets": job["expert_targets"],
            "bundle_id": job["bundle_id"]}
    torch_mod.save(blob, path + ".tmp")
    os.replace(path + ".tmp", path)


def torch_fields(torch_mod):
    """The torch-side fields of the determinism fingerprint (the seat adds GPU name and driver from nvidia-smi)."""
    t = torch_mod
    return {"framework_build": "torch-" + str(t.__version__), "toolkit_build": "cuda-" + str(t.version.cuda),
            "dnn_build": "cudnn-" + str(t.backends.cudnn.version()),
            "determinism_flags": {
                "bf16_reduced_precision_reduction": bool(t.backends.cuda.matmul.allow_bf16_reduced_precision_reduction),
                "cudnn_benchmark": bool(t.backends.cudnn.benchmark),
                "cudnn_deterministic": bool(t.backends.cudnn.deterministic),
                "deterministic_algorithms": bool(t.are_deterministic_algorithms_enabled()),
                "tf32_matmul": bool(t.backends.cuda.matmul.allow_tf32)}}


def save_snaps(path, snaps, meta):
    """{"start"|"end": snapshot} -> <path>.npz (arrays) + <path>.json (lists of names / steps / lr / meta)."""
    import numpy as np
    arrays, index = {}, {"meta": meta}
    for tag, s in snaps.items():
        index[tag] = {"n": len(s["params"]), "step": s["step"], "lr": s["lr"],
                      "has_m": [x is not None for x in s["m"]]}
        for i, p in enumerate(s["params"]):
            arrays["%s_p_%04d" % (tag, i)] = p
            if s["m"][i] is not None:
                arrays["%s_m_%04d" % (tag, i)] = s["m"][i]
                arrays["%s_v_%04d" % (tag, i)] = s["v"][i]
    with open(path + ".npz", "wb") as f:
        np.savez(f, **arrays)
    with open(path + ".json", "w", encoding="utf-8") as f:
        json.dump(index, f, sort_keys=True)


def load_snaps(path):
    """save_snaps' files -> ({"start"|"end": snapshot}, meta)."""
    import numpy as np
    with open(path + ".json", encoding="utf-8") as f:
        index = json.load(f)
    out = {}
    with np.load(path + ".npz", allow_pickle=False) as z:
        for tag in ("start", "end"):
            if tag not in index:
                continue
            ix = index[tag]
            out[tag] = {"params": [z["%s_p_%04d" % (tag, i)] for i in range(ix["n"])],
                        "m": [z["%s_m_%04d" % (tag, i)] if ix["has_m"][i] else None for i in range(ix["n"])],
                        "v": [z["%s_v_%04d" % (tag, i)] if ix["has_m"][i] else None for i in range(ix["n"])],
                        "step": ix["step"], "lr": ix["lr"]}
    return out, index["meta"]


def _layout(runner_path):
    """sys.path and cwd as when the runner is started by file name from its own directory (glm-node's launch)."""
    rdir = os.path.dirname(os.path.abspath(runner_path))
    here = os.path.normcase(HERE)
    sys.path[:] = [p for p in sys.path if os.path.normcase(os.path.abspath(p or os.getcwd())) != here]
    sys.path.insert(0, rdir)
    os.chdir(rdir)


def run_job(job):
    import numpy as np
    _layout(job["runner"])
    import torch
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    if torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction is not False:
        print("[seat] REFUSED: bf16 reduced-precision flag did not read back False", flush=True)
        return EXIT_REFUSED
    if torch.cuda.is_initialized():
        print("[seat] REFUSED: CUDA initialised before the runner", flush=True)
        return EXIT_REFUSED
    theta, state = {}, {"m": {}, "v": {}}
    if job["mode"] == "run":
        with np.load(job["start_npz"], allow_pickle=False) as z:
            for n in job["names"]:
                theta[n] = z["theta_" + n]
                if not job["fresh"]:
                    state["m"][n], state["v"][n] = z["m_" + n], z["v_" + n]
        write_header(job["resume_header"], job, torch)
    hooks = SeatHooks(job, theta, state, torch)
    spec = importlib.util.spec_from_file_location("sr_seat_runner", job["runner"])
    mod = importlib.util.module_from_spec(spec)
    sys.modules["sr_seat_runner"] = mod
    spec.loader.exec_module(mod)
    if job["mode"] == "run":
        mod.load_step_ckpt = resume_loader(job, torch)
    hooks.install()
    code = 0
    try:
        code = mod.main(list(job["argv"]))
    except SystemExit as e:
        code = e.code if isinstance(e.code, int) else (0 if e.code is None else 1)
    except Captured:
        code = 0
    finally:
        hooks.restore()
    save_snaps(job["snaps_out"], hooks.snaps, {"runner_exit": code, "optimizer_calls": hooks.calls,
                                               "installed": hooks.installed, "torch": torch_fields(torch)})
    return code if isinstance(code, int) else 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 2 or argv[0] != "--job":
        print("usage: sr_seat_child.py --job JOB.json (started by tools/sr_seat.py)", flush=True)
        return 2
    with open(argv[1], encoding="utf-8") as f:
        job = json.load(f)
    return run_job(job)


if __name__ == "__main__":
    sys.exit(main())
