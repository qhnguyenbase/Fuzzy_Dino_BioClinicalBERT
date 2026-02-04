from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Allow running this file directly via:
#   python E:\computer_vision\Fuzzy_Dino\train_dermmel_phase1.py
# by ensuring the package parent directory is on sys.path.
_THIS_DIR = Path(__file__).resolve().parent
_PKG_PARENT = _THIS_DIR.parent
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))

try:
    from Fuzzy_Dino.attribute_model import DINOAttributeCrossAttentionModel
    from Fuzzy_Dino.data.data_processing import (
        DermMelDataConfig,
        create_dermmel_dataloaders,
        pick_fixed_monitor_image,
    )
    from Fuzzy_Dino.training import (
        AttentionMonitorConfig,
        EarlyStoppingConfig,
        Phase1TrainingConfig,
        build_phase1_optimizer,
        configure_phase1_trainable_modules,
        train_phase1,
        validate_phase1,
    )
except ModuleNotFoundError:
    # Fallback when running inside the package directory.
    from attribute_model import DINOAttributeCrossAttentionModel
    from data.data_processing import DermMelDataConfig, create_dermmel_dataloaders, pick_fixed_monitor_image
    from training import (
        AttentionMonitorConfig,
        EarlyStoppingConfig,
        Phase1TrainingConfig,
        build_phase1_optimizer,
        configure_phase1_trainable_modules,
        train_phase1,
        validate_phase1,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase-1 training on DermMel (Benign vs Melanoma).")
    p.add_argument(
        "--root",
        type=str,
        default=r"E:\\datasets\\Melanoma\\DermMel",
        help="DermMel dataset root containing train/valid/test folders",
    )
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--no-aug", action="store_true", help="Disable train-time augmentation")

    # Training: by default melanoma-only (DermMel usually has no 9-attr labels)
    p.add_argument("--lambda-attr", type=float, default=0.0)
    p.add_argument("--lambda-mel", type=float, default=1.0)

    # Optimizer
    p.add_argument("--lr-main", type=float, default=3e-4)
    p.add_argument("--lr-fuzzy", type=float, default=1e-4)
    p.add_argument("--wd-main", type=float, default=1e-2)
    p.add_argument("--wd-fuzzy", type=float, default=0.0)

    # Monitoring / early stopping
    p.add_argument("--monitor-every", type=int, default=2)
    p.add_argument("--monitor-out", type=str, default="monitor_attention_dermmel")
    p.add_argument("--patience", type=int, default=6)
    p.add_argument("--eval-test", action="store_true", help="Evaluate on root/test after training")
    # Checkpoints
    p.add_argument("--ckpt-dir", type=str, default="checkpoints_dermmel")
    p.add_argument("--ckpt-prefix", type=str, default="dermmel_phase1")

    # Model
    p.add_argument("--backbone", type=str, default="vit_small_dino")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ---------------------------
    # 1) Data
    # ---------------------------
    data_cfg = DermMelDataConfig(
        root_dir=args.root,
        image_size=args.image_size,
        batch_size=args.batch,
        num_workers=args.num_workers,
        pin_memory=True,
        use_dummy_attribute_labels=True,
        num_attributes=9,
        train_aug=not args.no_aug,
    )
    loaders = create_dermmel_dataloaders(cfg=data_cfg, include_test=bool(args.eval_test))
    if bool(args.eval_test):
        train_loader, val_loader, test_loader = loaders  # type: ignore[misc]
    else:
        train_loader, val_loader = loaders  # type: ignore[misc]

    # Basic sanity info
    train_labels = [int(y) for _, y in getattr(train_loader.dataset, "samples", [])]
    val_labels = [int(y) for _, y in getattr(val_loader.dataset, "samples", [])]
    print(
        f"DermMel loaded: train={len(train_loader.dataset)} (mel={sum(train_labels)}, benign={len(train_labels)-sum(train_labels)}), "
        f"valid={len(val_loader.dataset)} (mel={sum(val_labels)}, benign={len(val_labels)-sum(val_labels)})"
    )

    monitor_image = pick_fixed_monitor_image(val_loader)

    # ---------------------------
    # 2) Model
    # ---------------------------
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DINOAttributeCrossAttentionModel(
        backbone=args.backbone,
        freeze_backbone=True,
        freeze_text_encoder=True,
    )
    configure_phase1_trainable_modules(model)

    # ---------------------------
    # 3) Optimizer config (separate LRs)
    # ---------------------------
    opt_cfg = Phase1TrainingConfig(
        optimizer="adamw",
        lr_main=args.lr_main,
        lr_fuzzy=args.lr_fuzzy,
        weight_decay_main=args.wd_main,
        weight_decay_fuzzy=args.wd_fuzzy,
    )
    optimizer = build_phase1_optimizer(model, cfg=opt_cfg)

    # ---------------------------
    # 4) Monitoring + early stopping
    # ---------------------------
    monitor_cfg = AttentionMonitorConfig(
        every_n_epochs=max(1, int(args.monitor_every)),
        out_dir=args.monitor_out,
        max_attributes=9,
    )
    early_cfg = EarlyStoppingConfig(
        monitor="val_melanoma",
        patience=max(1, int(args.patience)),
        min_delta=0.0,
        warmup_epochs=2,
    )

    # ---------------------------
    # 5) Train
    # ---------------------------
    history = train_phase1(
        model=model,
        train_loader=train_loader,
        val_loader=val_loader,
        optimizer=optimizer,
        device=device,
        num_epochs=int(args.epochs),
        lambda_attr=float(args.lambda_attr),
        lambda_mel=float(args.lambda_mel),
        melanoma_from_logits=False,
        log_every=10,
        monitor_cfg=monitor_cfg,
        monitor_image=monitor_image,
        early_stopping=early_cfg,
        checkpoint_dir=args.ckpt_dir,
        checkpoint_prefix=args.ckpt_prefix,
        save_last=True,
        save_best=True,
    )

    print("Done. Last training loss:", history["total"][-1] if history.get("total") else None)

    if bool(args.eval_test):
        test_avg = validate_phase1(
            model=model,
            val_loader=test_loader,
            device=device,
            lambda_attr=float(args.lambda_attr),
            lambda_mel=float(args.lambda_mel),
            melanoma_from_logits=False,
            log_every=0,
        )
        print(
            "test avg loss="
            f"{test_avg['val_total']:.4f} mel="
            f"{test_avg['val_melanoma']:.4f} mel_acc="
            f"{test_avg['val_melanoma_acc']:.3f}"
        )


if __name__ == "__main__":
    main()
