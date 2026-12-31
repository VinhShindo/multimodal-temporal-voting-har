"""Diagnose why feature fusion trails Skeleton-only on window Macro-F1.

Uses only existing artifacts (validation feature cache, unimodal val_probs,
trained fusion checkpoints). No training. Outputs a JSON + CSVs under
outputs/runs/fusion_diagnostics/.

Checks:
  1. Same windows/labels for unimodal and fusion evaluation.
  2. Training-free late fusion of unimodal probabilities.
  3. Fusion window logits and post-hoc logit adjustment (prior correction):
     if subtracting tau*log(prior) recovers Macro-F1, the gap is a decision-
     bias (class-imbalance) problem rather than a representation problem.
  4. Per-class F1 and prediction-rate bias toward background.
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml
from sklearn.metrics import accuracy_score, f1_score, precision_recall_fscore_support

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.fusion.hierarchical import ReliabilityAwareHierarchicalFusion  # noqa: E402

CACHE = ROOT / "outputs/cache/untrimmed_x_session_features/385a1122b7d8f18421aaeb5e863b390be31b9bbcff0587ff619d5b367f4eab76"
UNIMODAL = {
    "rgb": "outputs/runs/rgb/20261227_182559_x_session_untrimmed_seed42_gpu201_b12_6_6_nvdec_mp4_resume_e16_resume_from_e17",
    "skeleton": "outputs/runs/skeleton/20261217_193228_x_session_untrimmed_seed42",
    "imu": "outputs/runs/imu/20261218_051443_x_session_untrimmed_seed42",
}
C7R = "outputs/runs/untrimmed_x_session_C7_results"
FUSION_RUNS = {
    "C7": f"{C7R}/01_C7_original/run",
    "C7-MD": f"{C7R}/02_C7_modality_dropout/run",
    "RS": f"{C7R}/03_C7_pairwise_RGB_Skeleton_RS/run",
    "RI": f"{C7R}/04_C7_pairwise_RGB_IMU_RI/run",
    "SI": f"{C7R}/05_C7_pairwise_Skeleton_IMU_SI/run",
    "F2": "outputs/runs/untrimmed_x_session_fusion_manual_F/hierarchical_fusion/20261229_081515_manual_F2_T3_M1_s42",
    "F5": "outputs/runs/untrimmed_x_session_fusion_manual_F/hierarchical_fusion/20261229_081554_manual_F5_T3_M1_s42",
}


def metrics(y, pred):
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y, pred, average="weighted", zero_division=0)),
        "macro_f1_actions_only": float(f1_score(
            y, pred, labels=list(range(35)), average="macro", zero_division=0)),
        "bg_pred_rate": float((pred == 35).mean()),
    }


def load_fusion(run_dir: Path, device):
    cfg = yaml.safe_load((run_dir / "config.yaml").read_text())
    ckpt = torch.load(run_dir / "best.pt", map_location="cpu", weights_only=False)
    model_cfg = dict(cfg.get("variant_config", {}))
    mods = tuple(cfg.get("modalities", model_cfg.get("modalities", ("rgb", "skeleton", "imu"))))
    model_cfg.pop("modalities", None)
    dims = {m: cfg["feature_dims"][m] for m in mods}
    model = ReliabilityAwareHierarchicalFusion(
        dims, num_classes=int(ckpt["num_classes"]), d_model=int(cfg.get("d_model", 256)),
        tokens=int(cfg.get("tokens", 8)), heads=int(cfg.get("heads", 4)),
        depth=int(cfg.get("depth", 2)), quality_dim=int(cfg.get("quality_dim", 2)),
        dropout=float(cfg.get("dropout", 0.1)), boundary_head=bool(cfg.get("boundary_head", False)),
        modalities=mods, **model_cfg).to(device)
    model.load_state_dict(ckpt["model_state"])
    return model.eval(), mods


@torch.no_grad()
def fusion_logits(model, mods, feats, qual, device, bs=4096):
    out = []
    n = len(next(iter(feats.values())))
    for i in range(0, n, bs):
        f = {m: torch.from_numpy(feats[m][i:i + bs]).to(device) for m in mods}
        q = {m: torch.from_numpy(qual[m][i:i + bs]).to(device) for m in mods}
        out.append(model(f, q)["action_logits"].mean(1).float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--out", default="outputs/runs/fusion_diagnostics")
    args = ap.parse_args()
    out = ROOT / args.out
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    val = CACHE / "val"
    y = np.load(val / "labels.npy")
    train_y = np.load(CACHE / "train" / "labels.npy")
    prior = np.bincount(train_y, minlength=36) / len(train_y)
    report = {"n_val": int(len(y)), "train_prior_background": float(prior[35]),
              "val_prior_background": float((y == 35).mean())}

    # 1-2. Unimodal and training-free late fusion.
    probs = {}
    for m, r in UNIMODAL.items():
        p = np.load(ROOT / r / "val_probs.npy")
        lab = np.load(ROOT / r / "val_labels.npy")
        assert np.array_equal(lab, y), f"{m} labels differ from fusion cache"
        probs[m] = p.astype(np.float64)
    report["same_windows_and_labels"] = True
    rows = []
    for m in probs:
        rows.append({"method": f"{m}-only", **metrics(y, probs[m].argmax(1))})
    eps = 1e-8
    combos = {"RGB+Skel+IMU": ("rgb", "skeleton", "imu"), "RGB+Skel": ("rgb", "skeleton"),
              "Skel+IMU": ("skeleton", "imu"), "RGB+IMU": ("rgb", "imu")}
    for name, ms in combos.items():
        avg = sum(probs[m] for m in ms) / len(ms)
        rows.append({"method": f"Late mean-prob {name}", **metrics(y, avg.argmax(1))})
        logp = sum(np.log(probs[m] + eps) for m in ms)
        rows.append({"method": f"Late product (PoE) {name}", **metrics(y, logp.argmax(1))})

    # 3. Fusion checkpoints + post-hoc prior correction.
    feats = {m: np.load(val / f"features_{m}.npy") for m in ("rgb", "skeleton", "imu")}
    qual = {m: np.load(val / f"quality_{m}.npy") for m in ("rgb", "skeleton", "imu")}
    taus = [0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5]
    la_rows, per_class = [], {}
    for name, r in FUSION_RUNS.items():
        rd = ROOT / r
        if not (rd / "best.pt").is_file():
            continue
        model, mods = load_fusion(rd, device)
        logits = fusion_logits(model, mods, feats, qual, device)
        np.save(out / f"val_logits_{name}.npy", logits.astype(np.float32))
        rows.append({"method": f"Fusion {name} (as trained)", **metrics(y, logits.argmax(1))})
        for tau in taus:
            adj = logits - tau * np.log(prior + 1e-12)
            la_rows.append({"method": name, "tau": tau, **metrics(y, adj.argmax(1))})
        per_class[name] = precision_recall_fscore_support(
            y, logits.argmax(1), labels=list(range(36)), zero_division=0)
        del model
        torch.cuda.empty_cache()
    per_class["skeleton"] = precision_recall_fscore_support(
        y, probs["skeleton"].argmax(1), labels=list(range(36)), zero_division=0)

    # Prior correction for unimodal skeleton (sanity: should not help much,
    # it was trained with a class-balanced sampler).
    for tau in taus:
        adj = np.log(probs["skeleton"] + eps) - tau * np.log(prior + 1e-12)
        la_rows.append({"method": "skeleton", "tau": tau, **metrics(y, adj.argmax(1))})

    def dump(path, rs):
        with open(path, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rs[0]))
            w.writeheader(); w.writerows(rs)
    dump(out / "late_fusion_and_checkpoints.csv", rows)
    dump(out / "logit_adjustment_sweep.csv", la_rows)
    pc_rows = []
    for c in range(36):
        row = {"class_id": c, "val_support": int((y == c).sum()), "train_prior": float(prior[c])}
        for name, (p, r_, f, _) in per_class.items():
            row[f"{name}_P"], row[f"{name}_R"], row[f"{name}_F1"] = float(p[c]), float(r_[c]), float(f[c])
        pc_rows.append(row)
    dump(out / "per_class_precision_recall_f1.csv", pc_rows)
    (out / "diagnostics.json").write_text(json.dumps(report, indent=2))
    for r_ in rows:
        print(f"{r_['method']:<40} acc={r_['accuracy']*100:6.2f} mF1={r_['macro_f1']*100:6.2f} "
              f"bg_rate={r_['bg_pred_rate']*100:5.1f}")
    print("--- logit adjustment ---")
    for r_ in la_rows:
        print(f"{r_['method']:<10} tau={r_['tau']:.2f} acc={r_['accuracy']*100:6.2f} "
              f"mF1={r_['macro_f1']*100:6.2f} bg_rate={r_['bg_pred_rate']*100:5.1f}")


if __name__ == "__main__":
    main()
