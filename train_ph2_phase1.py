from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Allow running this file directly via:
#   python E:\computer_vision\Fuzzy_Dino\train_ph2_phase1.py
# by ensuring the package parent directory is on sys.path.
_THIS_DIR = Path(__file__).resolve().parent
_PKG_PARENT = _THIS_DIR.parent
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))

try:
    from Fuzzy_Dino.attribute_model import DINOAttributeCrossAttentionModel
    from Fuzzy_Dino.data.data_processing import (
        PH2DataConfig,
        create_ph2_dataloaders,
        pick_fixed_monitor_image,
    )
    from Fuzzy_Dino.training import (
        AttentionMonitorConfig,
        EarlyStoppingConfig,
        Phase1TrainingConfig,
        build_phase1_optimizer,
        configure_phase1_trainable_modules,
        train_phase1,
    )
except ModuleNotFoundError:
    # Fallback when running inside the package directory.
    from attribute_model import DINOAttributeCrossAttentionModel
    from data.data_processing import PH2DataConfig, create_ph2_dataloaders, pick_fixed_monitor_image
    from training import (
        AttentionMonitorConfig,
        EarlyStoppingConfig,
        Phase1TrainingConfig,
        build_phase1_optimizer,
        configure_phase1_trainable_modules,
        train_phase1,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Phase-1 transfer learning on PH2 (Benign vs Melanoma).")
    p.add_argument(
        "--root",
        type=str,
        default=r"E:\\datasets\\Melanoma\\PH2_dataset\\split_data",
        help="PH2 split_data root containing benign/ and melanoma/ folders",
    )
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--val-split", type=float, default=0.2)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-workers", type=int, default=0)
    p.add_argument("--no-aug", action="store_true", help="Disable train-time augmentation")

    # Transfer learning: initialize weights from an existing Phase-1 checkpoint.
    p.add_argument(
        "--init-ckpt",
        type=str,
        default="",
        help="Optional path to a Phase-1 checkpoint (.pt) to initialize model weights (e.g. DermMel best).",
    )

    # Training weights
    # Note: PH2 typically has no 9-attribute labels; keep lambda_attr=0 unless you have attribute supervision.
    p.add_argument("--lambda-attr", type=float, default=0.0)
    p.add_argument("--lambda-mel", type=float, default=1.0)

    # Optimizer
    p.add_argument("--lr-main", type=float, default=1e-4)
    p.add_argument("--lr-fuzzy", type=float, default=5e-5)
    p.add_argument("--wd-main", type=float, default=1e-2)
    p.add_argument("--wd-fuzzy", type=float, default=0.0)

    # Monitoring / early stopping
    p.add_argument("--monitor-every", type=int, default=2)
    p.add_argument("--monitor-out", type=str, default="monitor_attention_ph2_tl")
    p.add_argument("--patience", type=int, default=6)

    # Checkpoints
    p.add_argument("--ckpt-dir", type=str, default="checkpoints_ph2")
    p.add_argument("--ckpt-prefix", type=str, default="ph2_phase1")

    # Model
    p.add_argument("--backbone", type=str, default="vit_small_dino")
    return p.parse_args()


def main() -> None:
    args = parse_args()

    # ---------------------------
    # 1) Data
    # ---------------------------
    data_cfg = PH2DataConfig(
        root_dir=args.root,
        image_size=int(args.image_size),
        batch_size=int(args.batch),
        val_split=float(args.val_split),
        seed=int(args.seed),
        num_workers=int(args.num_workers),
        pin_memory=True,
        # PH2 split_data does not include the 9 attribute labels by default.
        # If you don’t have attribute annotations, set lambda_attr=0 in training.
        use_dummy_attribute_labels=True,
        num_attributes=9,
        train_aug=not bool(args.no_aug),
    )
    train_loader, val_loader = create_ph2_dataloaders(cfg=data_cfg)

    # Pick a fixed image for periodic attention monitoring.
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

    # Optional transfer-learning initialization
    init_ckpt = str(args.init_ckpt).strip()
    if init_ckpt:
        ckpt_path = Path(init_ckpt)
        if not ckpt_path.exists():
            raise FileNotFoundError(f"init checkpoint not found: {ckpt_path}")
        payload = torch.load(str(ckpt_path), map_location="cpu")
        state = payload.get("model_state", payload) if isinstance(payload, dict) else payload
        missing, unexpected = model.load_state_dict(state, strict=False)
        print(
            f"[init] loaded weights from: {ckpt_path} | missing={len(missing)} unexpected={len(unexpected)}"
        )

    # ---------------------------
    # 3) Optimizer config (separate LRs)
    # ---------------------------
    opt_cfg = Phase1TrainingConfig(
        optimizer="adamw",
        lr_main=float(args.lr_main),
        lr_fuzzy=float(args.lr_fuzzy),
        weight_decay_main=float(args.wd_main),
        weight_decay_fuzzy=float(args.wd_fuzzy),
    )
    optimizer = build_phase1_optimizer(model, cfg=opt_cfg)

    # ---------------------------
    # 4) Monitoring + early stopping
    # ---------------------------
    monitor_cfg = AttentionMonitorConfig(
        every_n_epochs=max(1, int(args.monitor_every)),
        out_dir=str(args.monitor_out),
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
    # If you *only* have melanoma labels in PH2, train melanoma-only:
    #   set lambda_attr=0.0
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
        checkpoint_dir=str(args.ckpt_dir),
        checkpoint_prefix=str(args.ckpt_prefix),
        save_last=True,
        save_best=True,
    )

    print("Done. Last training loss:", history["total"][-1] if history["total"] else None)


if __name__ == "__main__":
    main()
