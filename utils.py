from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


_bce_logits = nn.BCEWithLogitsLoss()
_bce = nn.BCELoss()


def compute_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
	"""Compute multi-label attribute loss.

	This is a simple BCE-with-logits loss over 9 independent attributes.

	Args:
		logits: Raw attribute logits of shape (B, 9). Do NOT apply sigmoid.
		targets: Multi-label targets of shape (B, 9). Values should be 0/1 (float or int).

	Returns:
		Scalar loss tensor.
	"""
	if logits.dim() != 2 or logits.size(1) != 9:
		raise ValueError(f"Expected logits of shape (B, 9), got {tuple(logits.shape)}")
	if targets.dim() != 2 or targets.size(1) != 9:
		raise ValueError(f"Expected targets of shape (B, 9), got {tuple(targets.shape)}")
	if logits.size(0) != targets.size(0):
		raise ValueError("Batch size mismatch between logits and targets")

	# BCEWithLogitsLoss expects floating targets.
	targets = targets.to(dtype=logits.dtype)

	# loss: scalar
	loss = _bce_logits(logits, targets)
	return loss


def compute_melanoma_loss(
	pred: torch.Tensor,
	targets: torch.Tensor,
	*,
	from_logits: bool = False,
	eps: float = 1e-6,
) -> torch.Tensor:
	"""Compute melanoma-level binary loss.

	Args:
		pred:
			- If from_logits=False: predicted melanoma probability in [0,1], shape (B, 1)
			- If from_logits=True:  predicted melanoma logit (raw), shape (B, 1)
		targets: ground-truth labels (0/1) of shape (B, 1)
		from_logits: choose BCEWithLogitsLoss (True) or BCE loss (False)
		eps: numerical stability for BCE when pred is a probability

	Returns:
		Scalar loss tensor.
	"""
	if pred.dim() != 2 or pred.size(1) != 1:
		raise ValueError(f"Expected pred of shape (B, 1), got {tuple(pred.shape)}")
	if targets.dim() != 2 or targets.size(1) != 1:
		raise ValueError(f"Expected targets of shape (B, 1), got {tuple(targets.shape)}")
	if pred.size(0) != targets.size(0):
		raise ValueError("Batch size mismatch between pred and targets")

	# Loss functions expect floating targets.
	targets = targets.to(dtype=pred.dtype)

	if from_logits:
		# pred is a raw logit; BCEWithLogitsLoss is numerically stable.
		return _bce_logits(pred, targets)

	# pred is a probability in [0,1]; clamp to avoid log(0).
	pred = pred.clamp(float(eps), 1.0 - float(eps))
	return _bce(pred, targets)


def compute_joint_loss(
	*,
	melanoma_pred: torch.Tensor,
	melanoma_targets: torch.Tensor,
	attribute_logits: torch.Tensor | None = None,
	attribute_targets: torch.Tensor | None = None,
	melanoma_from_logits: bool = False,
	w_melanoma: float = 1.0,
	w_attribute: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
	"""Combine melanoma loss with optional multi-label attribute loss.

	This keeps training flexible:
		- If attribute_logits/attribute_targets are provided, includes attribute BCEWithLogitsLoss.
		- Otherwise, trains melanoma risk only.

	Args:
		melanoma_pred: (B, 1) melanoma probability or logit (controlled by melanoma_from_logits)
		melanoma_targets: (B, 1) ground truth 0/1
		attribute_logits: optional (B, 9) raw logits per attribute
		attribute_targets: optional (B, 9) 0/1 labels per attribute
		melanoma_from_logits: whether melanoma_pred is a raw logit
		w_melanoma: weight for melanoma loss
		w_attribute: weight for attribute loss (if provided)

	Returns:
		total_loss: scalar
		parts: dict with keys 'melanoma' and optionally 'attribute'
	"""
	parts: dict[str, torch.Tensor] = {}

	mel_loss = compute_melanoma_loss(
		melanoma_pred, melanoma_targets, from_logits=melanoma_from_logits
	)
	parts["melanoma"] = mel_loss

	total = float(w_melanoma) * mel_loss

	if (attribute_logits is None) ^ (attribute_targets is None):
		raise ValueError("Provide both attribute_logits and attribute_targets, or neither.")
	if attribute_logits is not None and attribute_targets is not None:
		attr_loss = compute_loss(attribute_logits, attribute_targets)
		parts["attribute"] = attr_loss
		total = total + float(w_attribute) * attr_loss

	return total, parts


def compute_phase1_loss(
	*,
	attribute_logits: torch.Tensor,
	melanoma_pred: torch.Tensor,
	attribute_labels: torch.Tensor,
	melanoma_labels: torch.Tensor,
	melanoma_from_logits: bool = False,
	lambda_attr: float = 1.0,
	lambda_mel: float = 1.0,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
	"""Phase-1 training loss.

	Inputs:
		- attribute_logits: (B, 9) raw logits
		- melanoma_pred: (B, 1) melanoma probability (default) or logit (if melanoma_from_logits=True)
		- attribute_labels: (B, 9) 0/1
		- melanoma_labels: (B, 1) 0/1

	Losses:
		1) Attribute loss: BCEWithLogitsLoss on attribute_logits
		2) Melanoma loss: BCE or BCEWithLogitsLoss depending on melanoma_from_logits

	Total:
		total_loss = lambda_attr * attribute_loss + lambda_mel * melanoma_loss

	Returns:
		(total_loss, parts_dict)
		parts_dict has keys: 'attribute', 'melanoma'
	"""
	# Reuse the shared joint-loss implementation to keep behavior consistent.
	total, parts = compute_joint_loss(
		melanoma_pred=melanoma_pred,
		melanoma_targets=melanoma_labels,
		attribute_logits=attribute_logits,
		attribute_targets=attribute_labels,
		melanoma_from_logits=melanoma_from_logits,
		w_melanoma=float(lambda_mel),
		w_attribute=float(lambda_attr),
	)

	# For Phase-1 we expect both parts to be present.
	if "attribute" not in parts:
		raise RuntimeError("Phase-1 loss expects attribute loss, but it was not computed.")
	return total, parts


def topk_patches_per_attribute(
	attn_maps: torch.Tensor,
	*,
	k: int,
	sorted: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
	"""Select top-K patch indices per attribute from attention maps.

	Args:
		attn_maps: Attention weights of shape (B, A, N)
			B: batch size
			A: number of attributes (e.g., 9)
			N: number of ViT patches
		k: Number of top patches to select per attribute.
		sorted: Whether to return results sorted by score (descending) within top-K.

	Returns:
		topk_indices: Long tensor of shape (B, A, K)
		topk_scores:  Tensor of shape (B, A, K)
	"""
	# attn_maps: (B, A, N)
	if attn_maps.dim() != 3:
		raise ValueError(
			f"Expected attn_maps of shape (B, A, N), got {tuple(attn_maps.shape)}"
		)
	if k <= 0:
		raise ValueError(f"k must be positive, got k={k}")

	B, A, N = attn_maps.shape
	if k > N:
		raise ValueError(f"k={k} cannot be greater than N={N} patches")

	# torch.topk over the patch dimension (last dim) selects top-K patches independently
	# for each (B, A) pair.
	#
	# topk_scores:  (B, A, K)
	# topk_indices: (B, A, K)
	topk_scores, topk_indices = torch.topk(
		attn_maps, k=k, dim=-1, largest=True, sorted=sorted
	)

	# Indices are patch indices in [0, N-1]. Ensure dtype is long.
	topk_indices = topk_indices.to(dtype=torch.long)

	return topk_indices, topk_scores


def patch_indices_to_bboxes(
	patch_indices: torch.Tensor,
	*,
	image_h: int,
	image_w: int,
	patch_size: int,
) -> torch.Tensor:
	"""Convert ViT patch indices into image-space bounding boxes.

	Assumptions:
		- Image size is (H, W)
		- Patch size is (P, P)
		- Patches are ordered row-wise (raster scan):
			idx = row * grid_w + col
			row in [0, grid_h-1], col in [0, grid_w-1]
		- grid_h = H / P, grid_w = W / P (must be integer)

	Args:
		patch_indices: Tensor of shape (B, A, K) containing patch indices in [0, N-1].
		image_h: Image height H in pixels.
		image_w: Image width W in pixels.
		patch_size: Patch size P in pixels.

	Returns:
		bboxes: Tensor of shape (B, A, K, 4) with (x_min, y_min, x_max, y_max)
			in image pixel coordinates.
	"""
	if patch_indices.dim() != 3:
		raise ValueError(
			f"Expected patch_indices of shape (B, A, K), got {tuple(patch_indices.shape)}"
		)
	if patch_size <= 0:
		raise ValueError(f"patch_size must be positive, got patch_size={patch_size}")
	if image_h <= 0 or image_w <= 0:
		raise ValueError(f"image_h and image_w must be positive, got ({image_h}, {image_w})")
	if image_h % patch_size != 0 or image_w % patch_size != 0:
		raise ValueError(
			"image_h and image_w must be divisible by patch_size to form a rectangular patch grid"
		)

	# grid_h, grid_w define the 2D patch grid size.
	# Example: H=W=224, P=16 -> grid_h=grid_w=14, N=196.
	grid_h = image_h // patch_size
	grid_w = image_w // patch_size
	N = grid_h * grid_w

	# Ensure indices are integer type.
	idx = patch_indices.to(dtype=torch.long)
	if int(idx.max().item()) >= N or int(idx.min().item()) < 0:
		raise ValueError(f"patch_indices must be in [0, {N-1}] for grid {grid_h}x{grid_w}")

	# Row-wise mapping:
	#   row = idx // grid_w, col = idx % grid_w
	# idx: (B, A, K)
	row = idx // grid_w  # (B, A, K)
	col = idx % grid_w   # (B, A, K)

	# Convert (row, col) to pixel coordinates.
	# x_min = col * P, y_min = row * P
	# x_max = x_min + P, y_max = y_min + P
	# Each of these is (B, A, K).
	x_min = col * patch_size
	y_min = row * patch_size
	x_max = x_min + patch_size
	y_max = y_min + patch_size

	# Stack into (B, A, K, 4) in (x_min, y_min, x_max, y_max) order.
	bboxes = torch.stack([x_min, y_min, x_max, y_max], dim=-1)
	return bboxes


def merge_patch_boxes_to_attribute_boxes(patch_boxes: torch.Tensor) -> torch.Tensor:
	"""Merge patch-level boxes into a single box per attribute via min enclosing rectangle.

	Given K patch boxes per attribute, this computes the minimal enclosing rectangle:
		- x_min = min over K of x_min
		- y_min = min over K of y_min
		- x_max = max over K of x_max
		- y_max = max over K of y_max

	Args:
		patch_boxes: Tensor of shape (B, A, K, 4) with (x_min, y_min, x_max, y_max).

	Returns:
		attribute_boxes: Tensor of shape (B, A, 4).
	"""
	if patch_boxes.dim() != 4 or patch_boxes.size(-1) != 4:
		raise ValueError(
			f"Expected patch_boxes of shape (B, A, K, 4), got {tuple(patch_boxes.shape)}"
		)

	# patch_boxes: (B, A, K, 4)
	# Split coordinates: each is (B, A, K)
	x_min = patch_boxes[..., 0]
	y_min = patch_boxes[..., 1]
	x_max = patch_boxes[..., 2]
	y_max = patch_boxes[..., 3]

	# Reduce over K to get one box per (B, A)
	# mins/maxs: (B, A)
	merged_x_min = x_min.min(dim=2).values
	merged_y_min = y_min.min(dim=2).values
	merged_x_max = x_max.max(dim=2).values
	merged_y_max = y_max.max(dim=2).values

	# attribute_boxes: (B, A, 4)
	attribute_boxes = torch.stack(
		[merged_x_min, merged_y_min, merged_x_max, merged_y_max], dim=-1
	)
	return attribute_boxes


def attention_to_soft_masks(
	attn_maps: torch.Tensor,
	*,
	image_h: int,
	image_w: int,
	patch_size: int,
	eps: float = 1e-6,
) -> torch.Tensor:
	"""Convert attention maps into soft localization masks at image resolution.

	Steps:
		1) Reshape attention (B, A, N) into a patch grid (B, A, H_patches, W_patches)
		2) Upsample to image resolution (B, A, H, W) using bilinear interpolation
		3) Normalize each (B, A) mask independently to [0, 1]

	Assumptions:
		- Image size is (H, W)
		- Patch size is (P, P)
		- Patches are ordered row-wise, so N = (H/P) * (W/P)

	Args:
		attn_maps: Attention weights of shape (B, A, N) or (A, N).
		image_h: Image height H in pixels.
		image_w: Image width W in pixels.
		patch_size: Patch size P in pixels.
		eps: Small constant for numerical stability in normalization.

	Returns:
		soft_masks: Tensor of shape (B, A, H, W) with values in [0, 1].
	"""
	if patch_size <= 0:
		raise ValueError(f"patch_size must be positive, got patch_size={patch_size}")
	if image_h <= 0 or image_w <= 0:
		raise ValueError(f"image_h and image_w must be positive, got ({image_h}, {image_w})")
	if image_h % patch_size != 0 or image_w % patch_size != 0:
		raise ValueError(
			"image_h and image_w must be divisible by patch_size to form a rectangular patch grid"
		)

	# Accept either (B, A, N) or (A, N) by adding a batch dimension if needed.
	added_batch = False
	if attn_maps.dim() == 2:
		# (A, N) -> (1, A, N)
		attn_maps = attn_maps.unsqueeze(0)
		added_batch = True
	elif attn_maps.dim() != 3:
		raise ValueError(
			f"Expected attn_maps of shape (B, A, N) or (A, N), got {tuple(attn_maps.shape)}"
		)

	B, A, N = attn_maps.shape
	H_patches = image_h // patch_size
	W_patches = image_w // patch_size
	if N != H_patches * W_patches:
		raise ValueError(
			f"N={N} does not match patch grid {H_patches}x{W_patches} (N should be {H_patches*W_patches})."
		)

	# 1) Reshape from sequence to 2D patch grid.
	# attn_grid: (B, A, H_patches, W_patches)
	attn_grid = attn_maps.view(B, A, H_patches, W_patches)

	# 2) Upsample to image resolution.
	# soft_masks: (B, A, H, W)
	soft_masks = F.interpolate(
		attn_grid,
		size=(image_h, image_w),
		mode="bilinear",
		align_corners=False,
	)

	# 3) Normalize each mask independently to [0, 1].
	# min/max over spatial dims -> (B, A, 1, 1)
	min_v = soft_masks.amin(dim=(-2, -1), keepdim=True)
	max_v = soft_masks.amax(dim=(-2, -1), keepdim=True)
	soft_masks = (soft_masks - min_v) / (max_v - min_v + float(eps))
	soft_masks = soft_masks.clamp(0.0, 1.0)

	# If input was (A, N), you can optionally squeeze the batch dim later.
	# We keep the returned shape consistent: (B, A, H, W).
	_ = added_batch
	return soft_masks


def attention_to_hard_and_soft_localization(
	attn_maps: torch.Tensor,
	*,
	k: int,
	image_h: int,
	image_w: int,
	patch_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
	"""Produce both hard bounding boxes and soft masks from attention.

	Hard localization:
		- Select top-K patch indices per attribute from attention (no thresholding)
		- Convert indices to patch boxes (x_min, y_min, x_max, y_max)
		- Merge K patch boxes into one enclosing rectangle per attribute

	Soft localization:
		- Convert full attention maps into upsampled, normalized masks

	Args:
		attn_maps: Attention weights of shape (B, A, N).
		k: Top-K patches per attribute to use for hard boxes.
		image_h/image_w/patch_size: Image and patch geometry.

	Returns:
		attribute_boxes: (B, A, 4)
		soft_masks:      (B, A, H, W)
	"""
	# topk_indices: (B, A, K)
	topk_indices, _ = topk_patches_per_attribute(attn_maps, k=k)
	# patch_boxes: (B, A, K, 4)
	patch_boxes = patch_indices_to_bboxes(
		topk_indices,
		image_h=image_h,
		image_w=image_w,
		patch_size=patch_size,
	)
	# attribute_boxes: (B, A, 4)
	attribute_boxes = merge_patch_boxes_to_attribute_boxes(patch_boxes)

	# soft_masks: (B, A, H, W)
	soft_masks = attention_to_soft_masks(
		attn_maps,
		image_h=image_h,
		image_w=image_w,
		patch_size=patch_size,
	)

	return attribute_boxes, soft_masks


if __name__ == "__main__":
	# Minimal sanity checks.
	B = 4
	logits = torch.randn(B, 9)
	targets = torch.randint(0, 2, (B, 9)).float()
	loss = compute_loss(logits, targets)
	print("loss:", float(loss))

	B, A, N, K = 2, 9, 196, 5
	attn = torch.rand(B, A, N)
	idx, scr = topk_patches_per_attribute(attn, k=K)
	print("topk_indices:", tuple(idx.shape))  # (B, A, K)
	print("topk_scores:", tuple(scr.shape))   # (B, A, K)

	# Patch-index -> bbox sanity check.
	H, W, P = 224, 224, 16
	bboxes = patch_indices_to_bboxes(idx, image_h=H, image_w=W, patch_size=P)
	print("bboxes:", tuple(bboxes.shape))  # (B, A, K, 4)

	attr_boxes = merge_patch_boxes_to_attribute_boxes(bboxes)
	print("attribute_boxes:", tuple(attr_boxes.shape))  # (B, A, 4)

	soft = attention_to_soft_masks(attn, image_h=H, image_w=W, patch_size=P)
	print("soft_masks:", tuple(soft.shape))  # (B, A, H, W)

	boxes2, soft2 = attention_to_hard_and_soft_localization(
		attn, k=K, image_h=H, image_w=W, patch_size=P
	)
	print("hard+soft boxes:", tuple(boxes2.shape), "masks:", tuple(soft2.shape))

	# Melanoma loss sanity check.
	mel_pred = torch.rand(B, 1)  # probability in [0,1]
	mel_tgt = torch.randint(0, 2, (B, 1)).float()
	mel_loss = compute_melanoma_loss(mel_pred, mel_tgt)
	print("melanoma_loss:", float(mel_loss))

	# Joint loss sanity check (melanoma + optional attribute loss).
	attr_logits = torch.randn(B, 9)
	attr_tgt = torch.randint(0, 2, (B, 9)).float()
	total, parts = compute_joint_loss(
		melanoma_pred=mel_pred,
		melanoma_targets=mel_tgt,
		attribute_logits=attr_logits,
		attribute_targets=attr_tgt,
		w_melanoma=1.0,
		w_attribute=0.5,
	)
	print("joint_loss:", float(total), "parts:", {k: float(v) for k, v in parts.items()})

	# Phase-1 loss sanity check (explicit lambdas, same underlying losses).
	phase1_total, phase1_parts = compute_phase1_loss(
		attribute_logits=attr_logits,
		melanoma_pred=mel_pred,
		attribute_labels=attr_tgt,
		melanoma_labels=mel_tgt,
		lambda_attr=0.5,
		lambda_mel=1.0,
	)
	print(
		"phase1_loss:",
		float(phase1_total),
		"parts:",
		{k: float(v) for k, v in phase1_parts.items()},
	)


