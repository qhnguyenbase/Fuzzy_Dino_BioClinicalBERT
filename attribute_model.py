from __future__ import annotations

from typing import Sequence, Tuple

import torch
import torch.nn as nn

try:
	# When imported as a package: `import Fuzzy_Dino...`
	from Fuzzy_Dino.cross_attention import AttributePatchCrossAttention
	from Fuzzy_Dino.models.attribute_head import AttributeMLPHead
	from Fuzzy_Dino.models.dino import build_dino_vit_base, build_dino_vit_small
	from Fuzzy_Dino.models.text_tokenizer import BioClinicalBERTTextEncoder
	from Fuzzy_Dino.models.fuzzy_model import (
		AttributeFuzzyMembership,
		MelanomaFuzzyRuleBase,
		MelanomaRiskAggregator,
	)
except ModuleNotFoundError:
	# When run as a script: `python Fuzzy_Dino/attribute_model.py`
	from cross_attention import AttributePatchCrossAttention
	from models.attribute_head import AttributeMLPHead
	from models.dino import build_dino_vit_base, build_dino_vit_small
	from models.text_tokenizer import BioClinicalBERTTextEncoder
	from models.fuzzy_model import (
		AttributeFuzzyMembership,
		MelanomaFuzzyRuleBase,
		MelanomaRiskAggregator,
	)
	from utils import attention_to_hard_and_soft_localization
else:
	from Fuzzy_Dino.utils import attention_to_hard_and_soft_localization


_DEFAULT_ATTRIBUTE_PROMPTS: Tuple[str, ...] = (
	"Atypical pigmentation network: irregularly meshed network with variable line width/pigmentation and heterogeneous holes; may end abruptly at the periphery.",
	"Irregular blotch: asymmetric blotch with irregular contours, often off-center and with heterogeneous dark hues.",
	"Irregular dots: dots heterogeneous in size, shape, and color; often peripheral or scattered throughout the lesion.",
	"Irregular globules: pigmented globules located eccentrically at the periphery of a raised lesion.",
	"Pseudopods: finger-like dark projections at the periphery with bulbous knobs, connected to central network or blotch.",
	"Angulated lines: geometric zig-zag lines that may coalesce to form polygons.",
	"Negative pigment network: lighter grid-like lines with darker holes (reverse/inverse network appearance).",
	"Eccentric structureless area: off-center zone lacking specific structures such as network, dots, or clods.",
	"Blue-whitish veil: confluent blue pigmentation with an overlying white ground-glass haze, typically focal and ill-defined.",
)


class DINOAttributeCrossAttentionModel(nn.Module):
	"""Single forward pass that produces attribute logits and attribute-to-patch attention maps.

	Pipeline:
		1) Frozen DINO ViT backbone: image -> patch tokens
		2) Frozen BioClinicalBERT encoder (+ trainable projection): 9 prompts -> attribute tokens
		3) Cross-attention: attribute queries attend to patch keys/values
		4) Per-attribute MLP heads: updated attribute tokens -> logits

	Outputs (base):
		- attribute_logits: (B, A)
		- melanoma_score:  (B, 1)

	Optional explainability outputs:
		- rule_activations: (B, R)
		- attention_maps:   (B, A, N)
		- attribute_boxes:  (B, A, 4)
		- attribute_masks:  (B, A, H, W)
	"""

	def __init__(
		self,
		*,
		backbone: str = "vit_small_dino",
		attribute_prompts: Sequence[str] = _DEFAULT_ATTRIBUTE_PROMPTS,
		num_heads: int = 8,
		attn_dropout: float = 0.0,
		attr_head_hidden_dim: int | None = None,
		attr_head_dropout: float = 0.0,
		freeze_backbone: bool = True,
		freeze_text_encoder: bool = True,
		text_max_length: int = 128,
		evidence_topk: int = 5,
		risk_agg: str = "max",
	) -> None:
		super().__init__()

		# ------------------------------
		# Attribute prompts (A strings)
		# ------------------------------
		self.attribute_prompts = tuple(attribute_prompts)
		self.num_attributes = len(self.attribute_prompts)  # A (expected 9)

		# ------------------------------
		# 1) DINO ViT backbone (frozen)
		# ------------------------------
		if backbone == "vit_small_dino":
			self.backbone = build_dino_vit_small(freeze_backbone=freeze_backbone, pretrained=True)
		elif backbone == "vit_base_dino":
			self.backbone = build_dino_vit_base(freeze_backbone=freeze_backbone, pretrained=True)
		else:
			raise ValueError("backbone must be 'vit_small_dino' or 'vit_base_dino'.")

		# ViT patch embedding dimension: D
		d_vision = int(self.backbone.embed_dim)
		self.patch_size = int(getattr(self.backbone, "patch_size", 16))
		self.evidence_topk = int(evidence_topk)
		self.risk_agg = str(risk_agg)

		# ------------------------------
		# 2) Text encoder (frozen encoder + trainable projection)
		# ------------------------------
		self.text_encoder = BioClinicalBERTTextEncoder(
			d_vision=d_vision,
			max_length=text_max_length,
			expected_num_prompts=self.num_attributes,
		)

		# Optionally freeze EVERYTHING in the text encoder module (including projection).
		# Default behavior in BioClinicalBERTTextEncoder: encoder frozen, projection trainable.
		if freeze_text_encoder:
			for param in self.text_encoder.encoder.parameters():
				param.requires_grad = False

		# ------------------------------
		# 3) Attribute-to-patch cross-attention
		# ------------------------------
		self.cross_attn = AttributePatchCrossAttention(
			dim=d_vision,
			num_heads=num_heads,
			dropout=attn_dropout,
		)

		# ------------------------------
		# 4) Attribute prediction heads
		# ------------------------------
		self.attr_head = AttributeMLPHead(
			dim=d_vision,
			num_attributes=self.num_attributes,
			hidden_dim=attr_head_hidden_dim,
			dropout=attr_head_dropout,
		)

		# ------------------------------
		# 5) Fuzzy logic (membership -> rules -> melanoma risk)
		# ------------------------------
		# Membership functions map attribute logits -> (low, medium, high) degrees.
		self.fuzzy_membership = AttributeFuzzyMembership(num_attributes=self.num_attributes)

		# Rule base combines memberships into clinically-inspired risk evidence.
		self.fuzzy_rules = MelanomaFuzzyRuleBase(num_attributes=self.num_attributes)

		# Aggregator merges per-rule evidence into a single [0,1] melanoma score.
		# Default "max" is simple and conservative: any strong rule can dominate.
		self.risk_aggregator = MelanomaRiskAggregator(agg=self.risk_agg)

	def forward(
		self,
		image: torch.Tensor,
		*,
		return_rule_activations: bool = False,
		return_explanation: bool = False,
		return_evidence: bool = False,
		evidence_topk: int | None = None,
	) -> tuple[torch.Tensor, ...]:
		"""Forward pass: image -> attributes -> fuzzy risk.

		Base return (always):
			- attribute_logits: (B, A)
			- melanoma_score:  (B, 1)

		Optional:
			- rule_activations: (B, R) if return_rule_activations=True
			- explanation: dict if return_explanation=True
			- attention_maps, attribute_boxes, attribute_masks if return_evidence=True

		Args:
			image: input image tensor of shape (B, C, H, W)

		Returns:
			Tuple with at least (attribute_logits, melanoma_score).
		"""
		# image: (B, C, H, W)
		if image.dim() != 4:
			raise ValueError("image must be a 4D tensor of shape (B, C, H, W).")
		B = image.size(0)
		H = int(image.size(2))
		W = int(image.size(3))

		# Explainability evidence is opt-in; does not affect training unless requested.
		if evidence_topk is None:
			evidence_topk = self.evidence_topk

		# =====================================================
		# Step 1) Frozen DINO ViT -> patch tokens
		# =====================================================
		# patch_tokens: (B, N, D)
		patch_tokens = self.backbone(image)

		# =====================================================
		# Step 2) Text encoder -> attribute tokens, expand to batch
		# =====================================================
		# attribute_tokens_single: (A, D)
		attribute_tokens_single = self.text_encoder(self.attribute_prompts)
		# attribute_tokens: (B, A, D)
		attribute_tokens = attribute_tokens_single.unsqueeze(0).expand(B, -1, -1)

		# =====================================================
		# Step 3) Cross-attention (attributes attend to patches)
		# =====================================================
		# updated_attribute_tokens: (B, A, D)
		# attention_maps:          (B, A, N)
		updated_attribute_tokens, attention_maps = self.cross_attn(
			attribute_tokens=attribute_tokens,
			patch_tokens=patch_tokens,
			need_weights=True,
		)
		if attention_maps is None:
			raise RuntimeError("Expected attention weights but got None.")

		# =====================================================
		# Step 4) Per-attribute heads -> logits
		# =====================================================
		# attribute_logits: (B, A)
		attribute_logits = self.attr_head(updated_attribute_tokens)

		# =====================================================
		# Step 5) Fuzzy memberships -> fuzzy rules -> melanoma score
		# =====================================================
		# memberships: (B, A, 3) in (low, medium, high)
		memberships = self.fuzzy_membership(attribute_logits)
		# rule_activations: (B, R), each in [0,1]
		rule_activations, rule_names = self.fuzzy_rules(memberships)
		# melanoma_score: (B, 1) in [0,1]
		melanoma_score = self.risk_aggregator(rule_activations)

		# =====================================================
		# Step 5) (Inference-only) evidence extraction for explainability
		# =====================================================
		# Base outputs (always)
		outputs: list[object] = [attribute_logits, melanoma_score]
		if return_rule_activations:
			outputs.append(rule_activations)
		if return_explanation:
			explanation = self.fuzzy_rules.build_explanation(
				memberships=memberships,
				rule_activations=rule_activations,
				rule_names=rule_names,
				attribute_logits=attribute_logits,
				rule_activation_threshold=0.5,
				topk_attributes=3,
			)
			outputs.append(explanation)

		if return_evidence:
			# Hard boxes: (B, A, 4), Soft masks: (B, A, H, W)
			attribute_boxes, attribute_masks = attention_to_hard_and_soft_localization(
				attention_maps,
				k=int(evidence_topk),
				image_h=H,
				image_w=W,
				patch_size=self.patch_size,
			)
			outputs.extend([attention_maps, attribute_boxes, attribute_masks])

		return tuple(outputs)


if __name__ == "__main__":
	# Minimal shape test (may download pretrained weights on first run).
	B, C, H, W = 2, 3, 224, 224
	model = DINOAttributeCrossAttentionModel(backbone="vit_small_dino")
	x = torch.randn(B, C, H, W)  # (B, C, H, W)

	# Run forward pass and request explainability outputs.
	model.eval()
	outputs = model(x, return_rule_activations=True, return_explanation=True, return_evidence=True)
	attr_logits, melanoma_score, rule_act, explanation, attn_maps, attr_boxes, attr_masks = outputs

	# Also print patch tokens and attribute tokens (intermediate shapes).
	patch_tokens = model.backbone(x)  # (B, N, D)
	attribute_tokens_single = model.text_encoder(model.attribute_prompts)  # (A, D)
	attribute_tokens = attribute_tokens_single.unsqueeze(0).expand(B, -1, -1)  # (B, A, D)

	print("patch tokens:", tuple(patch_tokens.shape))           # (B, N, D)
	print("attribute tokens:", tuple(attribute_tokens.shape))   # (B, A, D)
	print("attention maps:", tuple(attn_maps.shape))            # (B, A, N)
	print("attribute logits:", tuple(attr_logits.shape))        # (B, A)
	print("melanoma score:", tuple(melanoma_score.shape))       # (B, 1)
	print("rule activations:", tuple(rule_act.shape))           # (B, R)
	print("explanation keys:", list(explanation.keys()))
	print("attribute boxes:", tuple(attr_boxes.shape))          # (B, A, 4)
	print("attribute masks:", tuple(attr_masks.shape))          # (B, A, H, W)

	# Verify required shapes.
	N = patch_tokens.shape[1]
	assert attn_maps.shape == (B, 9, N)
	assert attr_logits.shape == (B, 9)
	assert melanoma_score.shape == (B, 1)
	assert attr_boxes.shape == (B, 9, 4)
	assert attr_masks.shape == (B, 9, H, W)

	# ---------------------------------------------------------
	# Explainability demo: print boxes + visualize one mask
	# ---------------------------------------------------------
	# Print all attribute boxes for the first image in batch.
	# boxes_0: (A, 4) in (x_min, y_min, x_max, y_max)
	boxes_0 = attr_boxes[0].detach().cpu()
	print("\nAttribute boxes for image[0] (x_min, y_min, x_max, y_max):")
	print(boxes_0)

	# Confirm boxes are within image bounds.
	# Each coordinate tensor is (A,)
	x_min = boxes_0[:, 0]
	y_min = boxes_0[:, 1]
	x_max = boxes_0[:, 2]
	y_max = boxes_0[:, 3]
	assert torch.all(x_min >= 0) and torch.all(y_min >= 0)
	assert torch.all(x_max <= W) and torch.all(y_max <= H)
	assert torch.all(x_max > x_min) and torch.all(y_max > y_min)
	print("Boxes are within image bounds.")

	# Visualize one attribute mask overlayed on the image.
	# Pick attribute index 0 (you can change this).
	attr_idx = 0
	mask_0 = attr_masks[0, attr_idx].detach().cpu()  # (H, W) in [0, 1]

	# Convert dummy image tensor to a displayable RGB image.
	# img_0: (H, W, 3) float in [0, 1]
	img_0 = x[0].detach().cpu()
	img_0 = (img_0 - img_0.min()) / (img_0.max() - img_0.min() + 1e-6)
	img_0 = img_0.permute(1, 2, 0).clamp(0.0, 1.0)  # (H, W, C)

	# Try to display an overlay. If plotting libs are missing, save to disk.
	try:
		import matplotlib.pyplot as plt

		plt.figure(figsize=(6, 6))
		plt.imshow(img_0.numpy())
		plt.imshow(mask_0.numpy(), cmap="jet", alpha=0.45, vmin=0.0, vmax=1.0)
		plt.title(f"Attribute mask overlay (attr_idx={attr_idx})")
		plt.axis("off")
		plt.tight_layout()
		plt.show()
		print("Displayed mask overlay (matplotlib).")
	except Exception:
		# Fallback: save an overlay image if PIL is available.
		try:
			from PIL import Image

			img_uint8 = (img_0.numpy() * 255).astype("uint8")
			mask_uint8 = (mask_0.numpy() * 255).astype("uint8")

			img_pil = Image.fromarray(img_uint8, mode="RGB")
			mask_pil = Image.fromarray(mask_uint8, mode="L").convert("RGBA")

			# Colorize mask (simple red overlay) and alpha blend.
			mask_rgba = Image.new("RGBA", mask_pil.size, (255, 0, 0, 0))
			mask_rgba.putalpha(mask_pil)
			overlay = Image.alpha_composite(img_pil.convert("RGBA"), mask_rgba)
			out_path = "attribute_mask_overlay.png"
			overlay.save(out_path)
			print(f"Saved mask overlay to: {out_path}")
		except Exception:
			print("Could not visualize mask (missing matplotlib/PIL).")

	# Spatial alignment confirmation (sanity): mask shape matches image HxW.
	assert mask_0.shape == (H, W)
	print("Masks are spatially aligned to image resolution.")
