"""A CPU stand-in for glm-node/lib/runner/glm47_h1x_chain.py, for the tools/sr_seat.py tests (no GPU, no model).

It has the runner's interface where the seat touches it: the same argv (every flag the seat passes is parsed), the
four top-level functions the seat extracts by AST (load_rows_file_order, row_id, rows_for_step, lr_at: copied from the
runner, so the row binding is proven by the same rule), a module-level load_step_ckpt the seat replaces, and a
torch.optim.AdamW loop over --steps-limit steps with the lr of lr_at. The "model" is a tiny linear map trained on
hashed row features (float32, CPU, deterministic). Its parameter shapes come from SR_FAKE_RUNNER_SPEC (a JSON list
of shapes; default [[4, 8], [4]])."""
import argparse
import hashlib
import io
import json
import math
import os
import random


def load_rows_file_order(path, n_rows, shuffle_seed=None):
    all_rows, usable, total = [], 0, 0
    with io.open(path, encoding="utf-8") as fh:
        for line in fh:
            total += 1
            if not line.strip():
                continue
            d = json.loads(line)
            if d.get("completion") and d.get("prompt"):
                usable += 1
                all_rows.append(d)
    if shuffle_seed is None:
        rows = all_rows[:n_rows]
        selection = "first_n_in_file_order"
        row_order = "file"
    else:
        order = list(range(len(all_rows)))
        random.Random(int(shuffle_seed)).shuffle(order)
        rows = [all_rows[i] for i in order[:n_rows]]
        selection = "first_n_after_index_shuffle_seed%d" % int(shuffle_seed)
        row_order = "shuffled"
    ids = [row_id(r) for r in rows]
    info = {"rows_in_file": usable, "lines_in_file": total, "rows_selected": len(rows),
            "n_traces": n_rows, "selection": selection, "row_order": row_order,
            "shuffle_seed": (None if shuffle_seed is None else int(shuffle_seed)),
            "selected_ids_sha256": hashlib.sha256("\n".join(sorted(ids)).encode("utf-8")).hexdigest(),
            "selected_order_sha256": hashlib.sha256("\n".join(ids).encode("utf-8")).hexdigest()}
    return rows, info


def row_id(r):
    return "%s#%s" % (r.get("problem_id", r.get("id", "?")), r.get("sample_idx", ""))


def rows_for_step(rows, step, plan, rows_per_step):
    if plan.mode == "overfit":
        return list(rows)
    lo = (step - 1) * rows_per_step
    block = list(enumerate(rows[lo:lo + rows_per_step], start=lo))
    if plan.mode == "twin":
        return [r for _i, r in block]
    return [r for i, r in block if i % plan.n_nodes == plan.node_index]


def lr_at(step, base_lr, warmup, total_steps=None, schedule="constant"):
    if warmup > 0 and step <= warmup:
        return base_lr * (float(step) / float(warmup))
    if schedule == "cosine":
        progress = min(1.0, max(0.0, float(step - warmup) / float(total_steps - warmup)))
        return base_lr * 0.5 * (1.0 + math.cos(math.pi * progress))
    return base_lr


def load_step_ckpt(path, surface, opt, log, expert_targets=None):
    raise RuntimeError("the fake runner has no checkpoints of its own (the seat replaces this function)")


class _Plan:
    mode, node, n_nodes, node_index = "twin", "A", 1, 0


def build_parser():
    ap = argparse.ArgumentParser()
    for k in ("--mode", "--expert-targets", "--run-id", "--ns", "--row-order", "--lr-schedule", "--config-dir",
              "--pack-dir", "--data", "--expect-corpus-sha", "--out-dir", "--resume-from"):
        ap.add_argument(k, default="")
    for k in ("--steps-limit", "--rows-per-step", "--seq-len", "--micro-batch", "--seed", "--n-rows", "--warmup",
              "--pin-layers", "--ckpt-every"):
        ap.add_argument(k, type=int, default=0)
    for k in ("--lr", "--vram-cap", "--g1-max-mean", "--max-hours"):
        ap.add_argument(k, type=float, default=0.0)
    ap.add_argument("--max-tokens-per-pass", type=int, default=None)    # 3.11.0 (the fake trains one pass anyway)
    return ap


def _features(text, dim):
    h = hashlib.sha256(text.encode("utf-8")).digest()
    return [((h[i % len(h)] / 255.0) - 0.5) for i in range(dim)]


def main(argv=None):
    import torch
    a = build_parser().parse_args(argv)
    for d in (a.config_dir, a.pack_dir):
        if not os.path.isdir(d):
            raise SystemExit("fake runner: %s is not a directory" % d)
    with open(a.data, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != a.expect_corpus_sha:
            raise SystemExit("fake runner: corpus sha differs from --expect-corpus-sha")
    rows, _info = load_rows_file_order(a.data, a.n_rows)
    shapes = json.loads(os.environ.get("SR_FAKE_RUNNER_SPEC", "[[4, 8], [4]]"))
    g = torch.Generator().manual_seed(int(a.seed))
    params = [torch.nn.Parameter((torch.randn(*s, generator=g) * 0.1).float()) for s in shapes]
    opt = torch.optim.AdamW([{"params": params, "lr": a.lr}], lr=a.lr, betas=(0.9, 0.999), weight_decay=0.0)
    step = 0
    if a.resume_from:
        blob = torch.load(a.resume_from, map_location="cpu", weights_only=False)
        if blob.get("expert_targets") != a.expert_targets:
            raise SystemExit("fake runner: --resume-from expert targets differ")
        step, _c, _s, _acc = load_step_ckpt(a.resume_from, {}, opt, print, expert_targets=a.expert_targets)
    W = params[0]
    b = params[1] if len(params) > 1 else None
    while step < a.steps_limit:
        step += 1
        for grp in opt.param_groups:
            grp["lr"] = lr_at(step, a.lr, a.warmup, schedule=a.lr_schedule)
        blk = rows_for_step(rows, step, _Plan(), a.rows_per_step)
        x = torch.tensor([_features(r["prompt"], W.shape[1]) for r in blk], dtype=torch.float32)
        y = torch.tensor([_features(r["completion"], W.shape[0]) for r in blk], dtype=torch.float32)
        pred = x @ W.t() + (b if b is not None else 0.0)
        loss = ((pred - y) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        print("fake step %d loss %.6f" % (step, float(loss)), flush=True)
    return 0
