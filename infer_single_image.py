from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

# Allow running this file directly.
_THIS_DIR = Path(__file__).resolve().parent
_PKG_PARENT = _THIS_DIR.parent
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))

try:
    from Fuzzy_Dino.attribute_model import DINOAttributeCrossAttentionModel
    from Fuzzy_Dino.data.data_processing import build_transforms
    from Fuzzy_Dino.training import AttentionMonitorConfig, monitor_attention_on_image
except ModuleNotFoundError:
    from attribute_model import DINOAttributeCrossAttentionModel
    from data.data_processing import build_transforms
    from training import AttentionMonitorConfig, monitor_attention_on_image

try:
    from PIL import Image
except Exception as e:  # pragma: no cover
    raise RuntimeError("PIL is required. Install with `pip install pillow`.") from e


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run single-image inference using a saved Phase-1 checkpoint.")
    p.add_argument("--image", type=str, required=True)
    p.add_argument("--ckpt", type=str, required=True, help="Path to *_best.pt or *_last.pt")
    p.add_argument("--backbone", type=str, default="vit_small_dino")
    p.add_argument("--image-size", type=int, default=224)
    p.add_argument("--out", type=str, default="infer_single_image")
    p.add_argument("--save-attn", action="store_true", help="Save attention heatmaps/overlays")

    p.add_argument(
        "--attr-prob-threshold",
        type=float,
        default=0.7,
        help="When saving attention, visualize attributes with prob >= threshold. If none meet it, falls back to top-K.",
    )
    p.add_argument(
        "--attr-prob-fallback-topk",
        type=int,
        default=3,
        help="Fallback top-K attributes to visualize when no probs exceed the threshold.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    ckpt_path = Path(args.ckpt)
    payload = torch.load(str(ckpt_path), map_location="cpu")
    if not isinstance(payload, dict) or "model_state" not in payload:
        raise RuntimeError(f"Checkpoint does not look like a Phase-1 checkpoint: {ckpt_path}")

    model = DINOAttributeCrossAttentionModel(
        backbone=args.backbone,
        freeze_backbone=True,
        freeze_text_encoder=True,
    ).to(device)
    model.load_state_dict(payload["model_state"], strict=True)
    model.eval()

    tf = build_transforms(image_size=int(args.image_size), train=False, aug=False)
    img = Image.open(args.image).convert("RGB")
    x = tf(img).unsqueeze(0).to(device)

    with torch.no_grad():
        attr_logits, mel_score, explanation, attn_maps, boxes, masks = model(
            x,
            return_explanation=True,
            return_evidence=True,
        )

    score = float(mel_score[0, 0].detach().cpu())
    pred = 1 if score >= 0.5 else 0
    print(f"image={args.image}")
    print(f"melanoma_score={score:.4f} pred={'Melanoma' if pred==1 else 'Benign'}")

    # Lightweight rule summary (if present)
    if isinstance(explanation, dict):
        activated = explanation.get("activated_rules", None)
        if isinstance(activated, list) and len(activated) > 0:
            top = activated[: min(5, len(activated))]
            print("top_rules=")
            for r in top:
                if isinstance(r, dict):
                    name = r.get("name", "?")
                    strength = r.get("strength", None)
                    if strength is None:
                        print(f"  - {name}")
                    else:
                        print(f"  - {name}: {float(strength):.4f}")

    if bool(args.save_attn):
        out_dir = Path(args.out)
        cfg = AttentionMonitorConfig(
            every_n_epochs=1,
            out_dir=str(out_dir),
            max_attributes=9,
            prob_threshold=float(args.attr_prob_threshold),
            prob_fallback_topk=int(args.attr_prob_fallback_topk),
        )
        monitor_attention_on_image(
            model=model,
            image=x.detach().cpu()[0],
            epoch=0,
            cfg=cfg,
            attribute_names=getattr(model, "attribute_prompts", None),
        )
        print(f"saved_visuals={out_dir}")


if __name__ == "__main__":
    main()
