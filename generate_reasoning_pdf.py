from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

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
    if ":" in prompt:
        return prompt.split(":", 1)[0].strip()
    return prompt.strip()


@dataclass(frozen=True)
class PdfReportConfig:
    evidence_topk: int = 5
    rule_activation_threshold: float = 0.5
    topk_attributes: int = 5
    attr_prob_threshold: float | None = 0.70
    attr_prob_fallback_topk: int = 3
    max_box_attrs_on_overview: int = 6
    heatmap_alpha: float = 0.45
    fig_dpi: int = 160


def _load_and_preprocess_image(image_path: Path, image_size: int = 224) -> tuple[torch.Tensor, Any]:
    try:
        from PIL import Image
    except Exception as e:  # pragma: no cover
        raise RuntimeError("Please install pillow: pip install pillow") from e

    try:
        import torchvision.transforms as T
    except Exception as e:  # pragma: no cover
        raise RuntimeError("Please install torchvision: pip install torchvision") from e

    # Keep geometry consistent with Fuzzy_Dino.data.data_processing.build_transforms (val/no-aug)
    resize_shorter = int(image_size * 1.15)
    geom_tf = T.Compose(
        [
            T.Resize(resize_shorter),
            T.CenterCrop(image_size),
        ]
    )
    model_tf = T.Compose(
        [
            geom_tf,
            T.ToTensor(),
            T.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225)),
        ]
    )

    img_pil = Image.open(image_path).convert("RGB")
    # Return BOTH the original image (for visualization) and transform metadata for mapping boxes/masks.
    x = model_tf(img_pil)  # (3,H,W)
    meta = {
        "orig_w": int(img_pil.size[0]),
        "orig_h": int(img_pil.size[1]),
        "image_size": int(image_size),
        "resize_shorter": int(resize_shorter),
    }
    return x, (img_pil, meta)


def _compute_resize_dims(*, orig_w: int, orig_h: int, resize_shorter: int) -> tuple[int, int]:
    """Torchvision Resize(int) sets the shorter side to resize_shorter, preserving aspect ratio."""
    if orig_w <= 0 or orig_h <= 0:
        raise ValueError("Invalid original image size")
    if orig_w <= orig_h:
        new_w = int(resize_shorter)
        new_h = int(round(orig_h * (resize_shorter / float(orig_w))))
    else:
        new_h = int(resize_shorter)
        new_w = int(round(orig_w * (resize_shorter / float(orig_h))))
    return new_w, new_h


def _compute_center_crop_offsets(*, resized_w: int, resized_h: int, crop_size: int) -> tuple[float, float]:
    left = (float(resized_w) - float(crop_size)) / 2.0
    top = (float(resized_h) - float(crop_size)) / 2.0
    return left, top


def _map_box_crop_to_original(
    box_xyxy: Sequence[float],
    *,
    orig_w: int,
    orig_h: int,
    resize_shorter: int,
    crop_size: int,
) -> tuple[float, float, float, float]:
    """Map a bbox from crop-space (crop_size x crop_size) back to original image pixel coords."""
    x0, y0, x1, y1 = [float(v) for v in box_xyxy]
    resized_w, resized_h = _compute_resize_dims(orig_w=orig_w, orig_h=orig_h, resize_shorter=resize_shorter)
    left, top = _compute_center_crop_offsets(resized_w=resized_w, resized_h=resized_h, crop_size=crop_size)

    # Crop -> resized
    x0_r = x0 + left
    x1_r = x1 + left
    y0_r = y0 + top
    y1_r = y1 + top

    # Resized -> original
    sx = orig_w / float(resized_w)
    sy = orig_h / float(resized_h)
    x0_o = x0_r * sx
    x1_o = x1_r * sx
    y0_o = y0_r * sy
    y1_o = y1_r * sy

    # Clamp
    x0_o = max(0.0, min(float(orig_w - 1), x0_o))
    x1_o = max(0.0, min(float(orig_w - 1), x1_o))
    y0_o = max(0.0, min(float(orig_h - 1), y0_o))
    y1_o = max(0.0, min(float(orig_h - 1), y1_o))
    return x0_o, y0_o, x1_o, y1_o


def _map_mask_crop_to_original(
    mask_hw: Any,
    *,
    orig_w: int,
    orig_h: int,
    resize_shorter: int,
    crop_size: int,
) -> Any:
    """Map a crop-space mask (crop_size x crop_size) back to original HxW via inverse geom."""
    import numpy as np

    mask = np.asarray(mask_hw, dtype=np.float32)
    resized_w, resized_h = _compute_resize_dims(orig_w=orig_w, orig_h=orig_h, resize_shorter=resize_shorter)
    left, top = _compute_center_crop_offsets(resized_w=resized_w, resized_h=resized_h, crop_size=crop_size)
    left_i = int(round(left))
    top_i = int(round(top))

    canvas = np.zeros((resized_h, resized_w), dtype=np.float32)
    y0 = max(0, top_i)
    x0 = max(0, left_i)
    y1 = min(resized_h, top_i + crop_size)
    x1 = min(resized_w, left_i + crop_size)

    src_y0 = max(0, -top_i)
    src_x0 = max(0, -left_i)
    src_y1 = src_y0 + (y1 - y0)
    src_x1 = src_x0 + (x1 - x0)
    canvas[y0:y1, x0:x1] = mask[src_y0:src_y1, src_x0:src_x1]

    try:
        from PIL import Image

        pil = Image.fromarray(canvas)
        pil = pil.resize((orig_w, orig_h), resample=Image.BILINEAR)
        return np.asarray(pil, dtype=np.float32)
    except Exception:
        # Fallback: nearest neighbor via simple indexing
        yy = (np.linspace(0, resized_h - 1, orig_h)).astype(np.int64)
        xx = (np.linspace(0, resized_w - 1, orig_w)).astype(np.int64)
        return canvas[yy][:, xx]


def _pil_to_np(pil_img: Any):
    import numpy as np

    return np.array(pil_img)


def _plot_text_block(ax, lines: Sequence[str], *, title: str | None = None) -> None:
    ax.axis("off")
    text = "\n".join(lines)
    if title:
        ax.text(0.0, 1.0, title, va="top", ha="left", fontsize=12, fontweight="bold")
        ax.text(0.0, 0.92, text, va="top", ha="left", fontsize=10, family="monospace")
    else:
        ax.text(0.0, 1.0, text, va="top", ha="left", fontsize=10, family="monospace")


def generate_reasoning_pdf(
    *,
    image_path: str,
    ckpt: str | None = None,
    out_pdf: str,
    cfg: PdfReportConfig = PdfReportConfig(),
) -> Path:
    image_path_p = Path(image_path)
    if not image_path_p.exists():
        raise FileNotFoundError(f"Image not found: {image_path_p}")

    out_pdf_p = Path(out_pdf)
    out_pdf_p.parent.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = DINOAttributeCrossAttentionModel(backbone="vit_small_dino")

    if ckpt:
        ckpt_p = Path(ckpt)
        if not ckpt_p.exists():
            raise FileNotFoundError(f"Checkpoint not found: {ckpt_p}")
        payload = torch.load(str(ckpt_p), map_location="cpu")
        state = payload.get("model_state", payload) if isinstance(payload, dict) else payload
        missing, unexpected = model.load_state_dict(state, strict=False)
        if len(missing) > 0 or len(unexpected) > 0:
            print(f"[warn] checkpoint load non-strict | missing={len(missing)} unexpected={len(unexpected)}")

    model.eval().to(device)

    x, (img_orig, meta) = _load_and_preprocess_image(image_path_p, image_size=224)
    xb = x.unsqueeze(0).to(device)

    with torch.no_grad():
        # We request both rule activations and evidence for richer explanation.
        outs = model(
            xb,
            return_rule_activations=True,
            return_explanation=True,
            return_evidence=True,
            evidence_topk=int(cfg.evidence_topk),
        )
        # (attr_logits, melanoma_score, rule_act, explanation, attn_maps, boxes, masks)
        attribute_logits = outs[0]
        melanoma_score = outs[1]
        rule_act = outs[2]
        explanation = outs[3]
        attention_maps = outs[4]
        attribute_boxes = outs[5]
        attribute_masks = outs[6]

        probs = torch.sigmoid(attribute_logits)[0].detach().cpu()  # (A,)
        mel = float(melanoma_score[0, 0].detach().cpu())

        pred_label = "melanoma" if mel >= 0.5 else "benign"

        # Rule names from rule base (use forward again to retrieve names).
        memberships = model.fuzzy_membership(attribute_logits)
        rule_act2, rule_names = model.fuzzy_rules(memberships)
        rule_act_cpu = rule_act2[0].detach().cpu()

        # Use the built explanation, but allow threshold override for PDF.
        explanation_pdf = model.fuzzy_rules.build_explanation(
            memberships=memberships,
            rule_activations=rule_act2,
            rule_names=rule_names,
            attribute_logits=attribute_logits,
            rule_activation_threshold=float(cfg.rule_activation_threshold),
            topk_attributes=int(cfg.topk_attributes),
        )

    # Decide which attributes to visualize based on probability threshold.
    A = int(probs.numel())
    selected_indices: list[int]
    if cfg.attr_prob_threshold is None:
        selected_indices = list(range(min(A, 9)))
    else:
        thr = float(cfg.attr_prob_threshold)
        selected_indices = [i for i in range(A) if float(probs[i]) >= thr]
        if len(selected_indices) == 0:
            k = min(int(cfg.attr_prob_fallback_topk), A)
            topk_idx = torch.topk(probs, k=k).indices.tolist()
            selected_indices = [int(i) for i in topk_idx]

    # Sort by probability, high -> low
    selected_indices = sorted(selected_indices, key=lambda i: float(probs[i]), reverse=True)

    # ----- Build PDF via matplotlib -----
    try:
        import matplotlib.pyplot as plt
        from matplotlib.backends.backend_pdf import PdfPages
        from matplotlib.patches import Rectangle
    except Exception as e:  # pragma: no cover
        raise RuntimeError("matplotlib is required to generate PDFs") from e

    img_np = _pil_to_np(img_orig)
    A = int(probs.numel())

    orig_w = int(meta["orig_w"])
    orig_h = int(meta["orig_h"])
    crop_size = int(meta["image_size"])
    resize_shorter = int(meta["resize_shorter"])

    # Determine top contributing attributes from explanation.
    top_attrs = explanation_pdf["top_contributing_attributes"][0]

    # Page 1: overview + rules
    with PdfPages(str(out_pdf_p)) as pdf:
        fig = plt.figure(figsize=(11, 8.5), dpi=int(cfg.fig_dpi))
        gs = fig.add_gridspec(2, 2, width_ratios=[1.2, 1.0], height_ratios=[1.0, 1.0])

        ax_img = fig.add_subplot(gs[:, 0])
        ax_img.imshow(img_np)
        ax_img.set_title(
            f"Input image: {image_path_p.name}\n"
            f"Prediction: {pred_label.upper()} (score={mel:.4f}, threshold=0.50)"
        )
        ax_img.axis("off")

        # Draw bounding boxes for attributes with prob >= threshold (or fallback top-K).
        colors = [
            (255, 0, 0),
            (255, 165, 0),
            (0, 255, 255),
            (0, 255, 0),
            (255, 0, 255),
            (255, 255, 0),
        ]
        max_boxes = max(1, int(cfg.max_box_attrs_on_overview))
        for k, a_idx in enumerate(selected_indices[:max_boxes]):
            box = attribute_boxes[0, a_idx].detach().cpu().tolist()
            x0, y0, x1, y1 = _map_box_crop_to_original(
                box,
                orig_w=orig_w,
                orig_h=orig_h,
                resize_shorter=resize_shorter,
                crop_size=crop_size,
            )
            ax_img.add_patch(
                Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    fill=False,
                    edgecolor=[c / 255.0 for c in colors[k % len(colors)]],
                    linewidth=2,
                )
            )
            ax_img.text(
                x0,
                max(0.0, y0 - 5),
                f"bbox: {_short_attr_name(model.attribute_prompts[a_idx])} (p={float(probs[a_idx]):.2f})",
                color="white",
                fontsize=9,
                bbox=dict(facecolor="black", alpha=0.6, edgecolor="none"),
            )

        # Rules
        ax_rules = fig.add_subplot(gs[0, 1])
        activated = explanation_pdf.get("activated_rules", [[]])[0]
        # If nothing passes threshold, show the top-3 rules anyway.
        if len(activated) == 0:
            topk = min(3, len(rule_names))
            top_idx = torch.topk(rule_act_cpu, k=topk).indices.tolist()
            activated = [
                {"name": str(rule_names[i]), "activation": float(rule_act_cpu[i])} for i in top_idx
            ]

        rule_lines = [
            f"threshold: {float(cfg.rule_activation_threshold):.2f}",
            "",
            "Activated / top rules:",
        ]
        for r in activated:
            rule_lines.append(f"- {r['name']}: {float(r['activation']):.4f}")
        _plot_text_block(ax_rules, rule_lines, title="Fuzzy rule evidence")

        # Attributes
        ax_attr = fig.add_subplot(gs[1, 1])
        thr_txt = "none" if cfg.attr_prob_threshold is None else f"{float(cfg.attr_prob_threshold):.2f}"
        attr_lines = [
            "Top contributing attributes:",
            "",
            f"visualization selection: prob >= {thr_txt} (fallback_topk={int(cfg.attr_prob_fallback_topk)})",
            "",
        ]
        for item in top_attrs:
            idx = int(item["index"])
            name = _short_attr_name(model.attribute_prompts[idx])
            contrib = float(item.get("contribution", 0.0))
            prob = float(probs[idx])
            attr_lines.append(f"- [{idx}] {name}: prob={prob:.3f} contrib={contrib:.4f}")
        _plot_text_block(ax_attr, attr_lines, title="Attribute evidence")

        fig.suptitle("Model reasoning report", fontsize=16, fontweight="bold")
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        pdf.savefig(fig)
        plt.close(fig)

        # Page 2: 3x3 grid of selected attribute heatmaps + boxes
        fig = plt.figure(figsize=(11, 8.5), dpi=int(cfg.fig_dpi))
        thr_txt = "none" if cfg.attr_prob_threshold is None else f"{float(cfg.attr_prob_threshold):.2f}"
        fig.suptitle(
            f"Selected attribute heatmaps + bboxes (prob >= {thr_txt}, fallback_topk={int(cfg.attr_prob_fallback_topk)})",
            fontsize=14,
            fontweight="bold",
        )

        ncols = 3
        nrows = 3
        max_show = min(len(selected_indices), nrows * ncols)

        for j in range(max_show):
            a = int(selected_indices[j])
            ax = fig.add_subplot(nrows, ncols, j + 1)
            ax.imshow(img_np)
            mask = attribute_masks[0, a].detach().cpu().numpy()
            mask_o = _map_mask_crop_to_original(
                mask,
                orig_w=orig_w,
                orig_h=orig_h,
                resize_shorter=resize_shorter,
                crop_size=crop_size,
            )
            ax.imshow(mask_o, cmap="jet", alpha=float(cfg.heatmap_alpha), vmin=0.0, vmax=1.0)

            box = attribute_boxes[0, a].detach().cpu().tolist()
            x0, y0, x1, y1 = _map_box_crop_to_original(
                box,
                orig_w=orig_w,
                orig_h=orig_h,
                resize_shorter=resize_shorter,
                crop_size=crop_size,
            )
            ax.add_patch(
                Rectangle(
                    (x0, y0),
                    x1 - x0,
                    y1 - y0,
                    fill=False,
                    edgecolor="white",
                    linewidth=1.5,
                )
            )

            name = _short_attr_name(model.attribute_prompts[a])
            ax.set_title(f"[{a}] {name}\nprob={float(probs[a]):.3f}", fontsize=9)
            ax.axis("off")

        fig.tight_layout(rect=[0, 0, 1, 0.95])
        pdf.savefig(fig)
        plt.close(fig)

    return out_pdf_p


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Generate a PDF reasoning report for a single image.")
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
        help="Output PDF path. Default: Fuzzy_Dino/output/<stem>_reasoning_report.pdf",
    )
    parser.add_argument(
        "--ckpt",
        type=str,
        default="",
        help="Optional model checkpoint (.pt) from Phase-1 training (recommended).",
    )
    parser.add_argument("--evidence_topk", type=int, default=5)
    parser.add_argument("--rule_threshold", type=float, default=0.5)
    parser.add_argument("--topk_attributes", type=int, default=5)
    parser.add_argument(
        "--attr_prob_threshold",
        type=float,
        default=0.70,
        help="Only visualize attribute bboxes/heatmaps when prob >= threshold (fallback to top-K if none).",
    )
    parser.add_argument(
        "--attr_prob_fallback_topk",
        type=int,
        default=3,
        help="Fallback top-K attributes to visualize when none exceed threshold.",
    )
    parser.add_argument(
        "--max_box_attrs_on_overview",
        type=int,
        default=6,
        help="Max number of attribute bboxes to draw on the overview page.",
    )
    args = parser.parse_args()

    img = str(args.image)
    img_stem = Path(img).stem
    out = args.out or str((_THIS_DIR / "output" / f"{img_stem}_reasoning_report.pdf").resolve())

    cfg = PdfReportConfig(
        evidence_topk=int(args.evidence_topk),
        rule_activation_threshold=float(args.rule_threshold),
        topk_attributes=int(args.topk_attributes),
        attr_prob_threshold=float(args.attr_prob_threshold),
        attr_prob_fallback_topk=int(args.attr_prob_fallback_topk),
        max_box_attrs_on_overview=int(args.max_box_attrs_on_overview),
    )
    ckpt = str(args.ckpt).strip() or None
    pdf_path = generate_reasoning_pdf(image_path=img, ckpt=ckpt, out_pdf=out, cfg=cfg)
    print(f"Saved PDF report: {pdf_path}")
