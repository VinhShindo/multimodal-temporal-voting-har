"""Fair, fast fusion benchmark on cached frozen-backbone features (MMAct untrimmed).

Every method is trained by the SAME loop on the SAME cached features, token
targets, optimiser, schedule, epoch budget and checkpoint rule, so that
differences come from the fusion mechanism (and, separately, from the training
recipe). Window-level metrics match scripts/11 (mean of token logits).

Unbiased selection: validation sessions are split deterministically into
val-A (checkpoint/epoch selection) and val-B (reporting). Robustness conditions
are never used for selection.

Methods
  uni_<m>        single-modality model with the same alignment/temporal block
  early_concat   concat aligned tokens -> projection (no attention)        [C1]
  early_sum      sum of aligned tokens (no attention)                       [C2]
  late_avg       one classifier per modality, average of log-probabilities
                 over observed modalities (score-level fusion)
  c7             FTMT self/self + sum                                       [C7]
  ftmt           proposed: FTMT T3 (causal conv) + M1 (cross) + F2 fixed    [F2/T3/M1/R0]
  ftmt_qg        proposed with quality gate                                 [F5/T3/M1]

Recipe flags
  --loss ce|la       plain CE or logit-adjusted CE (tau*log prior, Menon 2021)
  --modality-dropout p   independent per-modality drop (>=1 kept)
  --mask-aware       pass observed-modality mask (excluded from attention/fusion)
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score
from torch import nn
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.fusion.hierarchical import ReliabilityAwareHierarchicalFusion  # noqa: E402

CACHE = ROOT / "outputs/cache/untrimmed_x_session_features/385a1122b7d8f18421aaeb5e863b390be31b9bbcff0587ff619d5b367f4eab76"
MODS = ("rgb", "skeleton", "imu")
DIMS = {"rgb": 512, "skeleton": 256, "imu": 64}
NUM_CLASSES = 36

METHODS = {
    "uni_rgb": dict(kind="uni", mods=("rgb",)),
    "uni_skeleton": dict(kind="uni", mods=("skeleton",)),
    "uni_imu": dict(kind="uni", mods=("imu",)),
    "early_concat": dict(kind="fusion", cfg=dict(
        fusion_method="concat", temporal_attention=False, modality_attention=False,
        use_modality_embedding=False, use_time_embedding=False)),
    "early_sum": dict(kind="fusion", cfg=dict(
        fusion_method="sum", temporal_attention=False, modality_attention=False,
        use_modality_embedding=False, use_time_embedding=False)),
    "late_avg": dict(kind="late"),
    "c7": dict(kind="fusion", cfg=dict(fusion_method="sum")),
    "ftmt": dict(kind="fusion", cfg=dict(
        fusion_method="fixed", temporal_operator="conv", modality_operator="cross")),
    "ftmt_qg": dict(kind="fusion", cfg=dict(
        fusion_method="quality_gate", temporal_operator="conv", modality_operator="cross")),
}


def build_single(mod: str, boundary: bool) -> ReliabilityAwareHierarchicalFusion:
    return ReliabilityAwareHierarchicalFusion(
        {mod: DIMS[mod]}, num_classes=NUM_CLASSES, d_model=256, tokens=8, heads=4,
        depth=2, quality_dim=2, dropout=0.1, boundary_head=boundary,
        fusion_method="sum", modality_operator="self", use_auxiliary=False,
        modalities=(mod,))


class LateFusion(nn.Module):
    """Independent per-modality classifiers; average log-probs of observed ones."""

    def __init__(self, mods, boundary: bool):
        super().__init__()
        self.mods = tuple(mods)
        self.branches = nn.ModuleDict({m: build_single(m, boundary) for m in mods})

    def forward(self, features, quality, modality_mask=None):
        outs = [self.branches[m]({m: features[m]}, {m: quality[m]}) for m in self.mods]
        logp = torch.stack([F.log_softmax(o["action_logits"], -1) for o in outs], 1)  # B,M,K,C
        if modality_mask is None:
            # Without an explicit mask, a modality is "observed" if not all-zero.
            modality_mask = torch.stack(
                [features[m].abs().flatten(1).sum(1) > 0 for m in self.mods], 1)
        w = modality_mask.float()
        w = w / w.sum(1, keepdim=True).clamp_min(1)
        fused = (logp * w[:, :, None, None]).sum(1)
        res = {"action_logits": fused,
               "branch_logits": [o["action_logits"] for o in outs]}
        if outs[0].get("boundary_logits") is not None:
            b = torch.stack([o["boundary_logits"] for o in outs], 1)
            res["boundary_logits"] = (b * w[:, :, None, None]).sum(1)
        return res


class Wrapped(nn.Module):
    def __init__(self, method: str, boundary: bool):
        super().__init__()
        spec = METHODS[method]
        self.kind = spec["kind"]
        if self.kind == "uni":
            self.mods = spec["mods"]
            self.net = build_single(self.mods[0], boundary)
        elif self.kind == "late":
            self.mods = MODS
            self.net = LateFusion(MODS, boundary)
        else:
            self.mods = MODS
            self.net = ReliabilityAwareHierarchicalFusion(
                DIMS, num_classes=NUM_CLASSES, d_model=256, tokens=8, heads=4,
                depth=2, quality_dim=2, dropout=0.1, boundary_head=boundary,
                modalities=MODS, **spec["cfg"])

    def forward(self, features, quality, modality_mask=None):
        f = {m: features[m] for m in self.mods}
        q = {m: quality[m] for m in self.mods}
        if self.kind == "uni":
            return self.net(f, q)
        return self.net(f, q, modality_mask=modality_mask)


# ----------------------------------------------------------------- data
class Split:
    def __init__(self, split: str):
        d = CACHE / split
        self.f = {m: np.load(d / f"features_{m}.npy", mmap_mode="r") for m in MODS}
        self.q = {m: np.load(d / f"quality_{m}.npy", mmap_mode="r") for m in MODS}
        self.y = np.load(d / "labels.npy")
        self.tok = np.load(d / "token_labels.npy")
        self.bnd = np.load(d / "boundary_targets.npy")
        self.ids = json.loads((d / "clip_ids.json").read_text())
        self.n = len(self.y)

    def batch(self, idx, device):
        idx = np.sort(idx)
        f = {m: torch.from_numpy(np.ascontiguousarray(self.f[m][idx])).to(device, non_blocking=True)
             for m in MODS}
        q = {m: torch.from_numpy(np.ascontiguousarray(self.q[m][idx])).float().to(device)
             for m in MODS}
        return (f, q, torch.from_numpy(self.y[idx]).to(device),
                torch.from_numpy(self.tok[idx]).long().to(device),
                torch.from_numpy(self.bnd[idx]).float().to(device))


def session_halves(ids):
    sess = np.array([c.split("__")[0] for c in ids])
    # Group by subject/scene/session (all cameras together) to avoid leakage
    # between halves through synchronised camera views.
    key = np.array(["_".join(s.split("_")[1:]) for s in sess])
    h = np.array([zlib.crc32(k.encode()) % 2 for k in key])
    return np.where(h == 0)[0], np.where(h == 1)[0], key


# ----------------------------------------------------------------- train
def sample_mask(b, p, device, gen):
    if p <= 0:
        return torch.ones(b, len(MODS), dtype=torch.bool, device=device)
    keep = torch.rand(b, len(MODS), generator=gen, device=device) >= p
    none = ~keep.any(1)
    if none.any():
        keep[none, torch.randint(0, len(MODS), (int(none.sum()),), generator=gen,
                                 device=device)] = True
    return keep


def apply_mask(f, q, keep, mods=MODS):
    for i, m in enumerate(mods):
        k = keep[:, i].view(-1, 1, 1).to(f[m].dtype)
        f[m] = f[m] * k
        q[m] = q[m] * k


def compute_loss(model, out, tok, bnd, prior_log, args):
    logits = out["action_logits"]
    adj = prior_log * args.tau if args.loss == "la" else 0.0
    ce = F.cross_entropy((logits + adj).reshape(-1, NUM_CLASSES) if args.loss == "la"
                         else logits.reshape(-1, NUM_CLASSES),
                         tok.reshape(-1), ignore_index=-100)
    if model.kind == "late":
        # Each branch is an independent classifier (score-level fusion).
        ce = sum(F.cross_entropy((bl + adj).reshape(-1, NUM_CLASSES) if args.loss == "la"
                                 else bl.reshape(-1, NUM_CLASSES),
                                 tok.reshape(-1), ignore_index=-100)
                 for bl in out["branch_logits"]) / len(out["branch_logits"])
    loss = ce
    aux = out.get("auxiliary_logits") or {}
    if aux:
        # Window label = majority token label; use token 4 (99.3% agreement).
        y = tok[:, 4].clamp_min(0)
        loss = loss + 0.2 * sum(F.cross_entropy(v + adj if args.loss == "la" else v, y)
                                for v in aux.values()) / len(aux)
    if out.get("boundary_logits") is not None:
        valid = tok.ne(-100).unsqueeze(-1).expand_as(bnd)
        bl = F.binary_cross_entropy_with_logits(out["boundary_logits"], bnd, reduction="none")
        loss = loss + 1.0 * bl[valid].mean()
    return loss


@torch.no_grad()
def predict(model, data: Split, idx, device, condition=None, mask_aware=False,
            feat_std=None, seed=0, bs=4096):
    model.eval()
    gen = torch.Generator(device=device).manual_seed(seed)
    preds = []
    for i in range(0, len(idx), bs):
        f, q, _, _, _ = data.batch(idx[i:i + bs], device)
        b = f["rgb"].shape[0]
        keep = torch.ones(b, len(MODS), dtype=torch.bool, device=device)
        if condition:
            kind, targets, level = condition
            for m in targets:
                j = MODS.index(m)
                if kind == "missing":
                    keep[:, j] = False
                elif kind == "noise":
                    f[m] = f[m] + torch.randn(f[m].shape, generator=gen, device=device) \
                        * feat_std[m] * level
                elif kind == "temporal_drop":
                    t = (torch.rand(b, f[m].shape[1], 1, generator=gen, device=device)
                         >= level).to(f[m].dtype)
                    f[m] = f[m] * t
                    q[m] = q[m] * t
            if kind == "missing":
                apply_mask(f, q, keep)
        out = model(f, q, modality_mask=keep if mask_aware else None)
        preds.append(out["action_logits"].mean(1).argmax(-1).cpu().numpy())
    return np.concatenate(preds)


def score(y, p):
    return {"accuracy": float(accuracy_score(y, p)),
            "macro_f1": float(f1_score(y, p, average="macro", zero_division=0)),
            "weighted_f1": float(f1_score(y, p, average="weighted", zero_division=0))}


def conditions():
    out = [("clean", None)]
    for m in MODS:
        out.append((f"missing_{m}", ("missing", (m,), 0)))
    for m in MODS:
        keep = m
        out.append((f"only_{keep}", ("missing", tuple(x for x in MODS if x != keep), 0)))
    for lvl in (0.2, 0.5, 1.0, 2.0):
        for m in MODS:
            out.append((f"noise_{m}_{lvl}", ("noise", (m,), lvl)))
        out.append((f"noise_all_{lvl}", ("noise", MODS, lvl)))
    for m in MODS:
        out.append((f"tempdrop50_{m}", ("temporal_drop", (m,), 0.5)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", choices=sorted(METHODS), required=True)
    ap.add_argument("--loss", choices=("ce", "la"), default="ce")
    ap.add_argument("--tau", type=float, default=1.0)
    ap.add_argument("--modality-dropout", type=float, default=0.0)
    ap.add_argument("--mask-aware", action="store_true")
    ap.add_argument("--feature-noise", type=float, default=0.0,
                    help="train-time Gaussian noise, in units of per-modality feature std")
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=6)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--no-boundary", action="store_true")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out-root", default="outputs/runs/fusion_fair_benchmark")
    ap.add_argument("--tag", default=None)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed)
    device = torch.device(args.device)
    name = args.tag or (f"{args.method}_{args.loss}_md{args.modality_dropout:g}"
                        f"{'_mask' if args.mask_aware else ''}"
                        f"{f'_fn{args.feature_noise:g}' if args.feature_noise else ''}_s{args.seed}")
    out_dir = ROOT / args.out_root / name
    out_dir.mkdir(parents=True, exist_ok=True)
    log = open(out_dir / "log.txt", "a")

    def info(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True); log.write(line + "\n"); log.flush()

    train, val = Split("train"), Split("val")
    val_a, val_b, _ = session_halves(val.ids)
    info(f"{name}: train={train.n} valA={len(val_a)} valB={len(val_b)} args={vars(args)}")
    tok_counts = np.bincount(train.tok[train.tok >= 0].ravel(), minlength=NUM_CLASSES)
    prior_log = torch.log(torch.tensor(tok_counts / tok_counts.sum(), dtype=torch.float32,
                                       device=device) + 1e-12)
    # Per-modality feature std from a train subset (for noise in std units).
    sub = np.sort(np.random.default_rng(0).choice(train.n, 20000, replace=False))
    feat_std = {m: float(np.asarray(train.f[m][sub]).std()) for m in MODS}

    model = Wrapped(args.method, boundary=not args.no_boundary).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = math.ceil(train.n / args.batch_size)
    total = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / steps_per_epoch) * 0.5 * (1 + math.cos(math.pi * min(s, total) / total)))
    gen = torch.Generator(device=device).manual_seed(args.seed)
    rng = np.random.default_rng(args.seed)
    best, stale, history = -1.0, 0, []
    for epoch in range(1, args.epochs + 1):
        model.train()
        perm = rng.permutation(train.n)
        tot, t0 = 0.0, time.time()
        for i in range(0, train.n, args.batch_size):
            f, q, _, tok, bnd = train.batch(perm[i:i + args.batch_size], device)
            if args.feature_noise > 0:
                for m in MODS:
                    f[m] = f[m] + torch.randn(f[m].shape, generator=gen, device=device) \
                        * feat_std[m] * args.feature_noise
            keep = sample_mask(tok.shape[0], args.modality_dropout, device, gen)
            if args.modality_dropout > 0:
                apply_mask(f, q, keep)
            out = model(f, q, modality_mask=keep if args.mask_aware else None)
            loss = compute_loss(model, out, tok, bnd, prior_log, args)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step(); sched.step()
            tot += float(loss.detach())
        pa = predict(model, val, val_a, device, mask_aware=args.mask_aware)
        sa = score(val.y[val_a], pa)
        tr_idx = np.sort(rng.choice(train.n, 20000, replace=False))
        st = score(train.y[tr_idx], predict(model, train, tr_idx, device, mask_aware=args.mask_aware))
        history.append({"epoch": epoch, "loss": tot / steps_per_epoch,
                        "train_sub_macro_f1": st["macro_f1"], "valA_macro_f1": sa["macro_f1"],
                        "valA_acc": sa["accuracy"]})
        info(f"E{epoch:02d} loss={tot / steps_per_epoch:.4f} train_mF1={st['macro_f1']:.4f} "
             f"valA_mF1={sa['macro_f1']:.4f} valA_acc={sa['accuracy']:.4f} ({time.time() - t0:.0f}s)")
        if sa["macro_f1"] > best:
            best, stale = sa["macro_f1"], 0
            torch.save({"model": model.state_dict(), "epoch": epoch, "args": vars(args)},
                       out_dir / "best.pt")
        else:
            stale += 1
            if stale >= args.patience:
                break
    ckpt = torch.load(out_dir / "best.pt", map_location=device, weights_only=False)
    model.load_state_dict(ckpt["model"])
    rows = []
    full = np.arange(val.n)
    for cname, cond in conditions():
        if model.kind == "uni" and cond is not None:
            if cond[0] == "missing":
                continue
            if not set(cond[1]) & set(model.mods):
                continue
        p = predict(model, val, full, device, cond, args.mask_aware, feat_std, seed=123)
        sb = score(val.y[val_b], p[np.isin(full, val_b)])
        sf = score(val.y, p)
        rows.append({"condition": cname, **{f"valB_{k}": v for k, v in sb.items()},
                     **{f"full_{k}": v for k, v in sf.items()}})
        info(f"  {cname:<22} valB_mF1={sb['macro_f1']*100:6.2f} full_mF1={sf['macro_f1']*100:6.2f} "
             f"full_acc={sf['accuracy']*100:6.2f}")
    with open(out_dir / "results.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    (out_dir / "summary.json").write_text(json.dumps({
        "name": name, "args": vars(args), "best_epoch": ckpt["epoch"], "valA_best_macro_f1": best,
        "params": sum(p.numel() for p in model.parameters()), "history": history,
        "feat_std": feat_std, "clean": rows[0]}, indent=2))
    info(f"done best_epoch={ckpt['epoch']}")


if __name__ == "__main__":
    main()
