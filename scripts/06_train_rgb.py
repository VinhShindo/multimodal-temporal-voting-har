"""
Train video model trên MMAct RGB — full logging + evaluation + RESUME support.

Output: outputs/runs/rgb/{timestamp}/

Usage:
    python scripts/06_train_rgb.py --quick-test
    python scripts/06_train_rgb.py --arch mc3_18 --tag exp01
    python scripts/06_train_rgb.py --resume outputs/runs/rgb/20260927_235612_mc3_18/best.pt
"""
import argparse
import gc
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from sklearn.metrics import f1_score, accuracy_score
import yaml
from tqdm import tqdm

from src.common.run_logger import RunLogger, Timer, load_class_names
from src.common.manifest_paths import (
    SUPPORTED_PROTOCOLS,
    UNTRIMMED_X_SESSION_PROTOCOL,
)
from src.data.rgb.dataset import build_loaders
from src.models.rgb.video_backbone import build_video_model, SUPPORTED_ARCHS
from src.evaluation.isolated_eval import full_evaluation


def shutdown_loader(loader):
    if loader is None:
        return
    shutdown = getattr(loader, "_shutdown_workers", None)
    if shutdown is not None:
        shutdown()


# ============================================================
# Train / eval
# ============================================================
def train_one_epoch(model, loader, optimizer, criterion, device,
                    grad_clip=5.0, amp=False, scaler=None,
                    show_progress=True):
    model.train()
    loss_total = torch.zeros((), device=device, dtype=torch.float64)
    sample_count = 0
    preds_all, labels_all = [], []
    for x, y in tqdm(loader, desc="train", leave=False,
                      disable=not show_progress):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        optimizer.zero_grad()
        dev_type = "cuda" if str(device).startswith("cuda") else "cpu"
        with torch.autocast(device_type=dev_type, dtype=torch.float16,
                            enabled=amp):
            logits = model(x)
        loss = criterion(logits.float(), y)
        if scaler is not None and scaler.is_enabled():
            scaler.scale(loss).backward()
            if grad_clip > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            if grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
        loss_total.add_(loss.detach(), alpha=x.size(0))
        sample_count += x.size(0)
        preds_all.append(logits.argmax(-1).detach())
        labels_all.append(y.detach())
    preds, labels = torch.stack((
        torch.cat(preds_all), torch.cat(labels_all)
    )).cpu().numpy()
    return (loss_total.item() / sample_count,
            accuracy_score(labels, preds),
            f1_score(labels, preds, average="macro", zero_division=0))


@torch.no_grad()
def evaluate(model, loader, criterion, device, amp=False, show_progress=True):
    model.eval()
    loss_total = torch.zeros((), device=device, dtype=torch.float64)
    sample_count = 0
    preds_all, labels_all = [], []
    for x, y in tqdm(loader, desc="val", leave=False,
                      disable=not show_progress):
        x = x.to(device, non_blocking=True)
        y = y.to(device, non_blocking=True)
        dev_type = "cuda" if str(device).startswith("cuda") else "cpu"
        with torch.autocast(device_type=dev_type, dtype=torch.float16,
                            enabled=amp):
            logits = model(x)
        loss = criterion(logits.float(), y)
        loss_total.add_(loss.detach(), alpha=x.size(0))
        sample_count += x.size(0)
        preds_all.append(logits.argmax(-1).detach())
        labels_all.append(y.detach())
    preds, labels = torch.stack((
        torch.cat(preds_all), torch.cat(labels_all)
    )).cpu().numpy()
    return (loss_total.item() / sample_count,
            accuracy_score(labels, preds),
            f1_score(labels, preds, average="macro", zero_division=0))


# ============================================================
# Main
# ============================================================
def main(argv=None, shared_loaders=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train/rgb_mmact.yaml")
    ap.add_argument("--data-cfg", default="configs/data/rgb_mmact.yaml")
    ap.add_argument("--classes-cfg", default="configs/classes_mmact.yaml")
    ap.add_argument("--manifest-dir", default=None,
                    help="Override paths.manifest_dir from the data config")
    ap.add_argument("--protocol", choices=SUPPORTED_PROTOCOLS, default=None)
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--arch", default=None, choices=SUPPORTED_ARCHS)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--lr", type=float, default=None)
    ap.add_argument("--batch-size", type=int, default=None)
    ap.add_argument("--val-batch-size", type=int, default=None)
    ap.add_argument("--train-num-workers", type=int, default=None)
    ap.add_argument("--val-num-workers", type=int, default=None)
    ap.add_argument("--num-workers", type=int, default=None)
    ap.add_argument(
        "--locality-sampler",
        action="store_true",
        help="Group RGB batches by recording to reduce decoder seeks",
    )
    ap.add_argument(
        "--nvdec",
        action="store_true",
        help="Decode and resize RGB frames with NVIDIA NVDEC/CUDA",
    )
    ap.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)
    ap.add_argument("--no-pretrained", action="store_true")
    ap.add_argument("--quick-test", action="store_true",
                    help="100 samples, 1 epoch, batch=2, mc3_18")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--seed", type=int, default=42)
    # ★ NEW
    ap.add_argument("--resume", type=str, default=None,
                    help="Path tới checkpoint best.pt để resume training")
    ap.add_argument("--benchmark-architectures", nargs="+", choices=SUPPORTED_ARCHS,
                    default=None,
                    help="Train architectures sequentially with one shared dataset load")
    ap.add_argument("--benchmark-tag-prefix", default=None)
    ap.add_argument("--benchmark-seeds", nargs="+", type=int, default=None,
                    help="Train seeds sequentially with one shared dataset loader")
    ap.add_argument("--quiet-progress", action="store_true",
                    help="suppress per-batch tqdm output")
    args = ap.parse_args(argv)

    # ── Set seed ──
    import random
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    # ── Quick-test overrides ──
    if args.quick_test:
        args.epochs = 1
        args.batch_size = 2
        args.arch = args.arch or "mc3_18"
        args.num_workers = 0
        args.max_samples = 100
        args.no_pretrained = True
        args.tag = args.tag or "quicktest"

    # ── Load config ──
    with open(args.config, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    with open(args.data_cfg, encoding="utf-8") as f:
        data_cfg = yaml.safe_load(f)
    protocol = args.protocol or data_cfg["paths"].get("protocol", "x_view")
    if protocol == UNTRIMMED_X_SESSION_PROTOCOL and args.locality_sampler:
        print(
            "[Data] Disabling recording-local batches for untrimmed x-session; "
            "using weighted random sampling instead.",
            flush=True,
        )
        args.locality_sampler = False
    cfg["protocol"] = protocol
    cfg["data_cfg"] = str(Path(args.data_cfg).resolve())
    cfg["classes_cfg"] = str(Path(args.classes_cfg).resolve())
    if protocol == UNTRIMMED_X_SESSION_PROTOCOL:
        cfg["model"]["num_classes"] = len(load_class_names(args.classes_cfg))

    arch = args.arch or cfg["model"].get("arch", "mc3_18")
    cfg["model"]["arch"] = arch
    cfg["model"]["pretrained"] = not args.no_pretrained
    cfg["seed"] = args.seed
    cfg["train"]["locality_sampler"] = args.locality_sampler
    cfg["train"]["nvdec"] = args.nvdec
    num_workers = (args.num_workers if args.num_workers is not None
                   else cfg["train"].get("num_workers", 4))
    train_num_workers = (
        args.train_num_workers if args.train_num_workers is not None
        else num_workers
    )
    val_num_workers = (
        args.val_num_workers if args.val_num_workers is not None
        else cfg["train"].get("val_num_workers", min(num_workers, 2))
    )
    cfg["train"]["num_workers"] = num_workers
    cfg["train"]["train_num_workers"] = train_num_workers
    cfg["train"]["val_num_workers"] = val_num_workers
    amp = (cfg["train"].get("amp", False) if args.amp is None else args.amp)
    amp = bool(amp) and str(args.device).startswith("cuda")
    if amp:
        torch.backends.cudnn.benchmark = True
    if args.epochs is not None:
        cfg["train"]["epochs"] = args.epochs
    if args.lr is not None:
        cfg["train"]["lr"] = args.lr
    if args.batch_size is not None:
        cfg["train"]["batch_size"] = args.batch_size
    if args.val_batch_size is not None:
        cfg["train"]["val_batch_size"] = args.val_batch_size

    if args.benchmark_architectures and args.benchmark_seeds:
        ap.error("Choose either --benchmark-architectures or --benchmark-seeds")

    if args.benchmark_architectures:
        if shared_loaders is not None:
            raise ValueError("Benchmark orchestration cannot reuse nested shared loaders")
        if args.resume and len(args.benchmark_architectures) != 1:
            raise ValueError(
                "--resume requires exactly one --benchmark-architectures value"
            )
        benchmark_loaders = build_loaders(
            args.manifest_dir, args.data_cfg, cfg["train"]["batch_size"],
            num_workers=num_workers, max_samples=args.max_samples,
            # Benchmark architectures must share lightweight on-demand
            # loaders; never preload all RGB clips into RAM.
            cache_in_memory=False,
            cache_max_clips=int(cfg["train"].get("cache_max_clips", 4)),
            prefetch_factor=int(cfg["train"].get("prefetch_factor", 1)),
            persistent_workers=bool(cfg["train"].get("persistent_workers", True)),
            protocol=protocol,
            locality_sampler=args.locality_sampler,
            use_nvdec=args.nvdec)
        tag_prefix = args.benchmark_tag_prefix or "rgb_benchmark"
        for benchmark_arch in args.benchmark_architectures:
            benchmark_args = [
                "--config", args.config,
                "--data-cfg", args.data_cfg,
                "--classes-cfg", args.classes_cfg,
                "--device", args.device,
                "--arch", benchmark_arch,
                "--protocol", protocol,
                "--seed", str(args.seed),
                "--tag", f"{tag_prefix}_{benchmark_arch}",
                "--quiet-progress",
            ]
            if args.manifest_dir is not None:
                benchmark_args.extend(["--manifest-dir", args.manifest_dir])
            if args.epochs is not None:
                benchmark_args.extend(["--epochs", str(args.epochs)])
            if args.lr is not None:
                benchmark_args.extend(["--lr", str(args.lr)])
            if args.batch_size is not None:
                benchmark_args.extend(["--batch-size", str(args.batch_size)])
            if args.num_workers is not None:
                benchmark_args.extend(["--num-workers", str(args.num_workers)])
            if args.locality_sampler:
                benchmark_args.append("--locality-sampler")
            if args.nvdec:
                benchmark_args.append("--nvdec")
            if args.amp is not None:
                benchmark_args.append("--amp" if args.amp else "--no-amp")
            if args.no_pretrained:
                benchmark_args.append("--no-pretrained")
            if args.resume:
                benchmark_args.extend(["--resume", args.resume])
            if args.max_samples is not None:
                benchmark_args.extend(["--max-samples", str(args.max_samples)])
            print(f"\n[RGB benchmark] Training {benchmark_arch} with shared loaders")
            try:
                main(benchmark_args, shared_loaders=benchmark_loaders)
            except Exception:
                traceback.print_exc()
            finally:
                # A failed forward (especially CUDA OOM) can leave Python
                # traceback frames holding the model and its CUDA tensors.
                # Release them before starting the next architecture in the
                # same benchmark process.
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
        return

    if args.benchmark_seeds:
        if shared_loaders is not None:
            raise ValueError("Seed benchmarking cannot reuse nested shared loaders")
        if args.resume:
            ap.error("--resume cannot be combined with --benchmark-seeds")
        if any(seed < 0 for seed in args.benchmark_seeds):
            ap.error("--benchmark-seeds values must be nonnegative")
        if len(set(args.benchmark_seeds)) != len(args.benchmark_seeds):
            ap.error("--benchmark-seeds values must be unique")

        benchmark_loaders = build_loaders(
            args.manifest_dir, args.data_cfg, cfg["train"]["batch_size"],
            num_workers=num_workers, max_samples=args.max_samples,
            cache_in_memory=False,
            cache_max_clips=int(cfg["train"].get("cache_max_clips", 4)),
            prefetch_factor=int(cfg["train"].get("prefetch_factor", 1)),
            persistent_workers=bool(cfg["train"].get("persistent_workers", True)),
            protocol=protocol,
            locality_sampler=args.locality_sampler,
            use_nvdec=args.nvdec)
        tag_prefix = args.benchmark_tag_prefix or args.tag or "rgb_benchmark"
        for benchmark_seed in args.benchmark_seeds:
            benchmark_args = [
                "--config", args.config,
                "--data-cfg", args.data_cfg,
                "--classes-cfg", args.classes_cfg,
                "--device", args.device,
                "--protocol", protocol,
                "--seed", str(benchmark_seed),
                "--tag", f"{tag_prefix}_seed{benchmark_seed}",
            ]
            if args.manifest_dir is not None:
                benchmark_args.extend(["--manifest-dir", args.manifest_dir])
            if args.arch is not None:
                benchmark_args.extend(["--arch", args.arch])
            if args.epochs is not None:
                benchmark_args.extend(["--epochs", str(args.epochs)])
            if args.lr is not None:
                benchmark_args.extend(["--lr", str(args.lr)])
            if args.batch_size is not None:
                benchmark_args.extend(["--batch-size", str(args.batch_size)])
            if args.num_workers is not None:
                benchmark_args.extend(["--num-workers", str(args.num_workers)])
            if args.locality_sampler:
                benchmark_args.append("--locality-sampler")
            if args.nvdec:
                benchmark_args.append("--nvdec")
            if args.amp is not None:
                benchmark_args.append("--amp" if args.amp else "--no-amp")
            if args.no_pretrained:
                benchmark_args.append("--no-pretrained")
            if args.max_samples is not None:
                benchmark_args.extend(["--max-samples", str(args.max_samples)])
            print(
                f"\n[RGB benchmark] Training seed={benchmark_seed} "
                "with shared loaders",
                flush=True,
            )
            main(benchmark_args, shared_loaders=benchmark_loaders)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return

    # ── RESUME: load checkpoint info ──
    resume_ckpt = None
    start_epoch = 0
    best_f1_init = 0.0
    if args.resume:
        resume_path = Path(args.resume)
        if not resume_path.exists():
            print(f"✗ Không tìm thấy checkpoint: {resume_path}")
            return
        print(f"[Resume] Loading {resume_path}...")
        resume_ckpt = torch.load(resume_path, map_location=args.device,
                                  weights_only=False)
        # Nếu user không đổi arch → dùng arch trong checkpoint
        if args.arch is None:
            arch = resume_ckpt.get("arch", arch)
        best_f1_init = float(resume_ckpt.get("best_f1", 0.0))
        # Resume từ epoch kế tiếp của best, KHÔNG phải epoch cuối
        # (vì best.pt chỉ lưu khi có F1 mới tốt nhất)
        start_epoch = int(resume_ckpt.get("epoch", 0)) + 1
        print(f"[Resume] best_f1={best_f1_init:.4f}, "
              f"best_epoch={resume_ckpt.get('epoch')}, "
              f"start from epoch {start_epoch}")

    # ── Run logger ──
    tag = args.tag or arch
    if args.resume:
        tag = f"{tag}_resume_from_e{start_epoch}"
    run = RunLogger("rgb", config=cfg, tag=tag)
    run.info("=" * 70)
    run.info(f"  RGB TRAINING — {run.run_name}")
    run.info("=" * 70)
    run.info(f"  Device:      {args.device}")
    run.info(f"  Arch:        {arch}")
    run.info(f"  Pretrained:  {not args.no_pretrained}")
    run.info(f"  Epochs:      {cfg['train']['epochs']}")
    run.info(f"  Train batch: {cfg['train']['batch_size']}")
    run.info(f"  Val batch:   {cfg['train'].get('val_batch_size', cfg['train']['batch_size'])}")
    run.info(f"  Train workers: {train_num_workers}")
    run.info(f"  Val workers:   {val_num_workers}")
    run.info(f"  AMP:         {amp}")
    run.info(f"  Max samples: {args.max_samples or 'all'}")
    run.info(f"  Seed:        {args.seed}")
    if args.resume:
        run.info(f"  ★ Resume from: {args.resume}")
        run.info(f"  ★ Start epoch: {start_epoch}  "
                 f"(init best_f1={best_f1_init:.4f})")
    run.info(f"  Run dir:     {run.path}")
    run.info("")

    # ── Data ──
    run.info("[Data] Loading...")
    if shared_loaders is None:
        train_loader, val_loader = build_loaders(
            args.manifest_dir, args.data_cfg, cfg["train"]["batch_size"],
            num_workers=train_num_workers, max_samples=args.max_samples,
            cache_in_memory=bool(cfg["train"].get("cache_in_memory", False)),
            cache_max_clips=int(cfg["train"].get("cache_max_clips", 4)),
            prefetch_factor=int(cfg["train"].get("prefetch_factor", 1)),
            persistent_workers=bool(cfg["train"].get("persistent_workers", True)),
            protocol=protocol,
            locality_sampler=args.locality_sampler,
            use_nvdec=args.nvdec,
            val_batch_size=int(cfg["train"].get("val_batch_size", cfg["train"]["batch_size"])),
            val_num_workers=val_num_workers)
    else:
        train_loader, val_loader = shared_loaders
    if hasattr(train_loader.dataset, "set_worker_seed"):
        train_loader.dataset.set_worker_seed(args.seed)
    run.info(f"[Data] train={len(train_loader.dataset)} "
             f"val={len(val_loader.dataset)}")

    # ── Model ──
    model = build_video_model(
        arch=arch,
        num_classes=cfg["model"]["num_classes"],
        pretrained=not args.no_pretrained,
        dropout=cfg["model"].get("dropout", 0.3),
    ).to(args.device)

    # ★ Load weights nếu resume
    if resume_ckpt is not None:
        model.load_state_dict(resume_ckpt["model_state"])
        run.info(f"[Model] Loaded weights từ checkpoint")

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    run.info(f"[Model] {arch}  params={n_params / 1e6:.2f}M")

    # ── Optim ──
    label_smooth = cfg["train"].get("label_smoothing", 0.1)
    criterion = nn.CrossEntropyLoss(label_smoothing=label_smooth)

    head_params, backbone_params = [], []
    for name, p in model.named_parameters():
        if any(k in name for k in ("fc", "classifier", "head")):
            head_params.append(p)
        else:
            backbone_params.append(p)

    optimizer = torch.optim.AdamW([
        {"params": backbone_params, "lr": cfg["train"]["lr"]},
        {"params": head_params,     "lr": cfg["train"]["lr"] * 5},
    ], weight_decay=cfg["train"]["weight_decay"])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    if resume_ckpt is not None and "scaler_state" in resume_ckpt:
        scaler.load_state_dict(resume_ckpt["scaler_state"])

    epochs = cfg["train"]["epochs"]
    warmup = min(cfg["train"].get("warmup_epochs", 2), max(1, epochs // 2))

    def lr_lambda(e):
        if e < warmup:
            return (e + 1) / warmup
        prog = (e - warmup) / max(1, epochs - warmup)
        return 0.5 * (1 + np.cos(np.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    if resume_ckpt is not None and "optimizer_state" in resume_ckpt:
        optimizer.load_state_dict(resume_ckpt["optimizer_state"])
        run.info("[Resume] Restored optimizer state")

    if resume_ckpt is not None and "scheduler_state" in resume_ckpt:
        scheduler.load_state_dict(resume_ckpt["scheduler_state"])
        run.info("[Resume] Restored scheduler state")
    elif start_epoch > 0:
        for _ in range(start_epoch):
            scheduler.step()
        run.info(f"[Resume] Scheduler fast-forwarded to epoch {start_epoch}, "
                 f"lr={optimizer.param_groups[0]['lr']:.6f}")

    # ── Training ──
    run.info("")
    run.info("─" * 70)
    run.info("  TRAINING")
    run.info("─" * 70)
    run.info("")

    history = []
    best_f1 = best_f1_init
    best_epoch = start_epoch - 1 if start_epoch > 0 else -1
    patience = 0
    patience_max = cfg["train"]["early_stop_patience"]

    for epoch in range(start_epoch, epochs):
        with Timer() as t:
            if hasattr(train_loader.dataset, "prepare_frame_plan"):
                train_loader.dataset.prepare_frame_plan(args.seed, epoch)
                run.info(
                    f"[Data] Prepared per-window frame plan for epoch {epoch}"
                )

            shutdown_loader(val_loader)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            tr_loss, tr_acc, tr_f1 = train_one_epoch(
                model, train_loader, optimizer, criterion, args.device,
                amp=amp, scaler=scaler,
                show_progress=not args.quiet_progress)

            shutdown_loader(train_loader)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            va_loss, va_acc, va_f1 = evaluate(
                model, val_loader, criterion, args.device, amp=amp,
                show_progress=not args.quiet_progress)
            shutdown_loader(val_loader)
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            scheduler.step()

        lr_now = optimizer.param_groups[0]["lr"]
        row = {
            "epoch": epoch, "lr": round(lr_now, 8),
            "train_loss": round(tr_loss, 6),
            "train_acc":  round(tr_acc, 6),
            "train_f1":   round(tr_f1, 6),
            "val_loss":   round(va_loss, 6),
            "val_acc":    round(va_acc, 6),
            "val_f1":     round(va_f1, 6),
            "time_s":     round(t.elapsed, 2),
        }
        history.append(row)

        run.info(f"[E{epoch:02d}] lr={lr_now:.6f} | "
                 f"tr loss={tr_loss:.4f} acc={tr_acc:.4f} f1={tr_f1:.4f} | "
                 f"va loss={va_loss:.4f} acc={va_acc:.4f} f1={va_f1:.4f} | "
                 f"{t.elapsed_str}")

        if va_f1 > best_f1:
            best_f1, best_epoch = va_f1, epoch
            patience = 0
            if not args.quick_test:
                run.save_best_from_model(
                    model, epoch, best_f1,
                    arch=arch, name="best.pt")
                # ★ Cũng lưu optimizer + scheduler state để resume tốt hơn lần sau
                torch.save({
                    "epoch": epoch,
                    "best_f1": best_f1,
                    "model_state": model.state_dict(),
                    "optimizer_state": optimizer.state_dict(),
                    "scheduler_state": scheduler.state_dict(),
                    "scaler_state": scaler.state_dict(),
                    "arch": arch,
                    "config": cfg,
                }, run.path / "best_full.pt")
                run.info(f"  ✓ Saved best (val_f1={best_f1:.4f})")
        else:
            patience += 1
            if patience >= patience_max:
                run.info(f"[EarlyStopping] Dừng ở epoch {epoch}")
                break

    run.save_history(history)
    run.info("")
    run.info(f"✓ Training done. Best val F1 = {best_f1:.4f} (epoch {best_epoch})")

    # ── Full evaluation ──
    if not args.quick_test:
        run.info("")
        run.info("─" * 70)
        run.info("  FULL EVALUATION")
        run.info("─" * 70)

        best_ckpt_path = run.path / "best.pt"
        if best_ckpt_path.exists():
            best_ckpt = torch.load(best_ckpt_path, map_location=args.device,
                                    weights_only=False)
            model.load_state_dict(best_ckpt["model_state"])
            run.info(f"  Loaded best from epoch {best_ckpt['epoch']}")
        else:
            run.info(f"  Không có best.pt — dùng model cuối")

        # The training loader uses a weighted sampler and random augmentation.
        # Re-evaluate its dataset deterministically in manifest order for
        # comparable train metrics.
        collect_train = protocol != UNTRIMMED_X_SESSION_PROTOCOL
        train_eval_loader = None
        if collect_train:
            train_eval_dataset = train_loader.dataset
            was_augmenting = train_eval_dataset.augment
            train_eval_dataset.augment = False
            try:
                train_eval_loader = DataLoader(
                    train_eval_dataset, batch_size=train_loader.batch_size,
                    shuffle=False, num_workers=num_workers, pin_memory=True,
                    drop_last=False, persistent_workers=num_workers > 0,
                    **({"prefetch_factor": int(cfg["train"].get("prefetch_factor", 1))}
                       if num_workers > 0 else {}))
                class_names = load_class_names(args.classes_cfg)
                val_metrics = full_evaluation(
                    model, train_eval_loader, val_loader, class_names,
                    out_dir=run.path, device=args.device,
                    collect_train=collect_train,
                    log_fn=run.info)
            finally:
                train_eval_dataset.augment = was_augmenting
        else:
            class_names = load_class_names(args.classes_cfg)
            val_metrics = full_evaluation(
                model, train_eval_loader, val_loader, class_names,
                out_dir=run.path, device=args.device,
                collect_train=False,
                log_fn=run.info)

        run.info("")
        run.info("=" * 70)
        run.info("  SUMMARY")
        run.info("=" * 70)
        run.info(f"  Best val F1 (macro): {best_f1:.4f}  @ epoch {best_epoch}")
        run.info(f"  Final val accuracy:  {val_metrics['accuracy']:.4f}")
        run.info(f"  Run dir:             {run.path}")
    else:
        run.info("")
        run.info("✓ QUICK TEST PASSED — Pipeline hoạt động!")
        run.info(f"  Run dir: {run.path}")


if __name__ == "__main__":
    main()
