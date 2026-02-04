from __future__ import annotations

import sys
from pathlib import Path

import torch

# Allow running directly.
_THIS_DIR = Path(__file__).resolve().parent
_PKG_PARENT = _THIS_DIR.parent
if str(_PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(_PKG_PARENT))

try:
    from Fuzzy_Dino.attribute_model import DINOAttributeCrossAttentionModel
except ModuleNotFoundError:
    from attribute_model import DINOAttributeCrossAttentionModel


def _short_attr_name(prompt: str) -> str:
    # Prompt format: "Name: description..."
    if ":" in prompt:
        return prompt.split(":", 1)[0].strip()
    return prompt.strip()


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(
        description="Visualize the highest-attention attribute bounding box for a single image."
    )
    parser.add_argument(
        "--image",
        type=str,
        default=r"E:\datasets\Melanoma\isic2020\ISIC_2020_Training_JPEG\all_images\ISIC_0024313.jpg",
        help="Path to an input image (jpg/png/bmp).",
    )
    parser.add_argument(
        "--out",
        type=str,
        default="",
        help="Output PNG path. Default: Fuzzy_Dino/output/<stem>_best_attribute_bbox.png",
    )
    args = parser.parse_args()

    image_path = Path(str(args.image))
    if not image_path.exists():
        raise FileNotFoundError(f"Image not found: {image_path}")

    out_dir = _THIS_DIR / "output"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = Path(args.out) if args.out else (out_dir / f"{image_path.stem}_best_attribute_bbox.png")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Model: uses pretrained DINO + frozen BioClinicalBERT by default.
    model = DINOAttributeCrossAttentionModel(backbone="vit_small_dino")
    model.eval().to(device)

    # --- Preprocess ---
    try:
        from PIL import Image, ImageDraw, ImageFont
    except Exception as e:  # pragma: no cover
        raise RuntimeError("Please install pillow: pip install pillow") from e

    try:
        import torchvision.transforms as T
    except Exception as e:  # pragma: no cover
        raise RuntimeError("Please install torchvision: pip install torchvision") from e

    mean = (0.485, 0.456, 0.406)
    std = (0.229, 0.224, 0.225)

    # Match validation-style geometry.
    geom_tf = T.Compose([
        T.Resize(int(224 * 1.15)),
        T.CenterCrop(224),
    ])
    model_tf = T.Compose([
        geom_tf,
        T.ToTensor(),
        T.Normalize(mean, std),
    ])

    img_pil = Image.open(image_path).convert("RGB")
    img_vis = geom_tf(img_pil)  # PIL, 224x224
    x = model_tf(img_pil).unsqueeze(0).to(device)  # (1,3,224,224)

    # --- Forward (need attention maps + boxes) ---
    with torch.no_grad():
        outs = model(x, return_evidence=True, evidence_topk=1)
        # returns: (attribute_logits, melanoma_score, attention_maps, attribute_boxes, attribute_masks)
        if len(outs) < 5:
            raise RuntimeError("Expected at least 5 outputs when return_evidence=True")
        attribute_logits, melanoma_score, attention_maps, attribute_boxes, _attribute_masks = outs

        # Choose the attribute whose best patch attention is highest.
        # attention_maps: (1,A,N)
        per_attr_peak = attention_maps.max(dim=-1).values.squeeze(0)  # (A,)
        best_attr = int(torch.argmax(per_attr_peak).item())
        best_score = float(per_attr_peak[best_attr].item())

        # Box for that attribute (k=1 => box corresponds to top patch)
        box = attribute_boxes[0, best_attr].detach().cpu().tolist()  # [x_min,y_min,x_max,y_max]

        # Some quick prints
        attr_name = _short_attr_name(model.attribute_prompts[best_attr])
        mel = float(melanoma_score.squeeze().detach().cpu().item())
        print(f"Image: {image_path}")
        print(f"Best attribute: idx={best_attr} name='{attr_name}' peak_attn={best_score:.4f}")
        print(f"Melanoma score: {mel:.4f}")
        print(f"Box (x_min,y_min,x_max,y_max): {box}")

    # --- Draw overlay ---
    draw = ImageDraw.Draw(img_vis)
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    # Clamp to image bounds
    x0 = max(0, min(223, x0))
    y0 = max(0, min(223, y0))
    x1 = max(0, min(224, x1))
    y1 = max(0, min(224, y1))

    draw.rectangle([x0, y0, x1, y1], outline=(255, 0, 0), width=3)

    label = f"{attr_name} | attn={best_score:.3f}"
    try:
        font = ImageFont.load_default()
    except Exception:
        font = None

    # Label background
    text_xy = (max(0, x0), max(0, y0 - 12))
    draw.text(text_xy, label, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))

    img_vis.save(out_path)
    print(f"Saved: {out_path}")


if __name__ == "__main__":
    main()
