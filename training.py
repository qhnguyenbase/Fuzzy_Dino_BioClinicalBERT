
from __future__ import annotations

from dataclasses import dataclass
from typing import Iterable, Literal, Sequence

import os
from pathlib import Path

import torch
from torch.utils.data import DataLoader


def _save_phase1_checkpoint(
	*,
	path: Path,
	model: DINOAttributeCrossAttentionModel,
	optimizer: torch.optim.Optimizer,
	epoch: int,
	metric_key: str,
	metric_value: float,
) -> None:
	path.parent.mkdir(parents=True, exist_ok=True)
	payload = {
		"epoch": int(epoch),
		"metric_key": str(metric_key),
		"metric_value": float(metric_value),
		"model_state": model.state_dict(),
		"optimizer_state": optimizer.state_dict(),
	}
	torch.save(payload, str(path))

try:
	# When imported as a package: `import Fuzzy_Dino...`
	from Fuzzy_Dino.attribute_model import DINOAttributeCrossAttentionModel
	from Fuzzy_Dino.utils import compute_phase1_loss
except ModuleNotFoundError:
	# When run as a script: `python Fuzzy_Dino/training.py`
	from attribute_model import DINOAttributeCrossAttentionModel
	from utils import compute_phase1_loss


OptimizerName = Literal["adam", "adamw"]


@dataclass(frozen=True)
class Phase1TrainingConfig:
	"""Phase-1 training configuration.

	Goal:
		Freeze the DINO ViT backbone and text encoder, and train ONLY:
			- attribute–patch cross-attention
			- attribute prediction heads
			- fuzzy logic decision layer

	We use two optimizer parameter groups with separate learning rates:
		- main group: cross-attention + attribute heads
		- fuzzy group: fuzzy membership params + risk aggregator params
	"""

	optimizer: OptimizerName = "adamw"

	# Main LR for cross-attention + attribute heads
	lr_main: float = 3e-4
	weight_decay_main: float = 1e-2

	# Separate LR for fuzzy decision layer
	lr_fuzzy: float = 1e-4
	weight_decay_fuzzy: float = 0.0

	# Common Adam/AdamW settings
	betas: tuple[float, float] = (0.9, 0.999)
	eps: float = 1e-8


@dataclass(frozen=True)
class AttentionMonitorConfig:
	"""Configuration for periodic attention monitoring during training."""

	# Run monitoring every N epochs (e.g. 1, 2, 5)
	every_n_epochs: int = 1

	# Output directory for saved heatmaps/overlays
	out_dir: str = "monitor_attention"

	# How many attributes to save (<=9)
	max_attributes: int = 9

	# If set, visualize only attributes with sigmoid(logit) >= this threshold.
	# If no attributes meet the threshold, fall back to the top-K by probability.
	prob_threshold: float | None = None
	prob_fallback_topk: int = 3

	# Overlay alpha for heatmaps on the input image
	overlay_alpha: float = 0.45

	# If True, save a raw grayscale heatmap per attribute
	save_raw_heatmap: bool = True

	# If True, save an overlay image per attribute
	save_overlay: bool = True

	# Compute and log attention entropy (lower => sharper)
	log_entropy: bool = True

	# File to append metrics into (CSV)
	metrics_csv: str = "attention_metrics.csv"


@dataclass(frozen=True)
class EarlyStoppingConfig:
	"""Simple early stopping based on a validation loss metric."""

	# Choose which validation metric to monitor.
	#   - 'val_melanoma': melanoma loss only
	#   - 'val_total': combined weighted loss
	monitor: Literal["val_melanoma", "val_total"] = "val_melanoma"

	# Number of epochs without improvement before stopping.
	patience: int = 5

	# Minimum absolute improvement required to reset patience.
	min_delta: float = 0.0

	# Warmup: don't early-stop before this many epochs complete.
	warmup_epochs: int = 0


def _iter_params(modules: Iterable[torch.nn.Module]) -> list[torch.nn.Parameter]:
	params: list[torch.nn.Parameter] = []
	for module in modules:
		for p in module.parameters():
			params.append(p)
	return params


def _count_trainable_params(module: torch.nn.Module) -> tuple[int, int]:
	"""Return (trainable_numel, total_numel) for a module."""
	trainable = 0
	total = 0
	for p in module.parameters():
		n = int(p.numel())
		total += n
		if p.requires_grad:
			trainable += n
	return trainable, total


def assert_phase1_trainability(
	model: DINOAttributeCrossAttentionModel,
	*,
	verbose: bool = True,
	strict: bool = True,
) -> None:
	"""Assert/log Phase-1 freeze/train settings.

	Confirms:
		- DINO backbone params are frozen
		- Text encoder params are frozen
		- Cross-attention, attribute head, and fuzzy decision layer are trainable
		- No other parameters are accidentally left trainable
	"""
	# Freeze expectations
	backbone_frozen = all(not p.requires_grad for p in model.backbone.parameters())
	text_frozen = all(not p.requires_grad for p in model.text_encoder.parameters())

	# Trainable expectations
	cross_trainable = all(p.requires_grad for p in model.cross_attn.parameters())
	head_trainable = all(p.requires_grad for p in model.attr_head.parameters())
	fuzzy_membership_trainable = all(p.requires_grad for p in model.fuzzy_membership.parameters())

	# Risk aggregator may have 0 params (agg='max')
	risk_params = list(model.risk_aggregator.parameters())
	if len(risk_params) == 0:
		risk_trainable = True
	else:
		risk_trainable = all(p.requires_grad for p in risk_params)

	# Detect any unexpected trainable parameters outside the allowed set.
	allowed_prefixes = (
		"cross_attn.",
		"attr_head.",
		"fuzzy_membership.",
		"risk_aggregator.",
	)
	unexpected: list[str] = []
	for name, p in model.named_parameters():
		if not p.requires_grad:
			continue
		if not name.startswith(allowed_prefixes):
			unexpected.append(name)

	if verbose:
		b_tr, b_tot = _count_trainable_params(model.backbone)
		t_tr, t_tot = _count_trainable_params(model.text_encoder)
		c_tr, c_tot = _count_trainable_params(model.cross_attn)
		h_tr, h_tot = _count_trainable_params(model.attr_head)
		fm_tr, fm_tot = _count_trainable_params(model.fuzzy_membership)
		ra_tr, ra_tot = _count_trainable_params(model.risk_aggregator)
		print(
			"[phase1] trainability check | "
			f"backbone {b_tr}/{b_tot} trainable, "
			f"text {t_tr}/{t_tot} trainable, "
			f"cross_attn {c_tr}/{c_tot} trainable, "
			f"attr_head {h_tr}/{h_tot} trainable, "
			f"fuzzy_membership {fm_tr}/{fm_tot} trainable, "
			f"risk_agg {ra_tr}/{ra_tot} trainable"
		)
		if len(risk_params) == 0:
			print("[phase1] note: risk_aggregator has no parameters when agg='max'.")
		if len(unexpected) > 0:
			print(f"[phase1] WARNING unexpected trainable params (showing up to 10): {unexpected[:10]}")

	if strict:
		assert backbone_frozen, "DINO backbone parameters are not fully frozen (requires_grad=True found)."
		assert text_frozen, "Text encoder parameters are not fully frozen (requires_grad=True found)."
		assert cross_trainable, "Cross-attention parameters are not fully trainable (requires_grad=False found)."
		assert head_trainable, "Attribute head parameters are not fully trainable (requires_grad=False found)."
		assert fuzzy_membership_trainable, "Fuzzy membership parameters are not fully trainable."
		assert risk_trainable, "Risk aggregator parameters are not fully trainable."
		assert (
			len(unexpected) == 0
		), f"Unexpected trainable parameters outside Phase-1 modules: {unexpected}"


def configure_phase1_trainable_modules(model: DINOAttributeCrossAttentionModel) -> None:
	"""Freeze/unfreeze parameters to satisfy Phase-1 requirements.

	This function sets `requires_grad=False` for everything, then enables gradients
	ONLY for:
		- model.cross_attn
		- model.attr_head
		- model.fuzzy_membership
		- model.risk_aggregator

	Backbone and text encoder are fully frozen.
	"""
	# Freeze everything first (covers any future additions by default).
	for p in model.parameters():
		p.requires_grad = False

	# Explicitly keep backbone frozen.
	for p in model.backbone.parameters():
		p.requires_grad = False

	# Explicitly keep text encoder frozen (includes the projection layer).
	for p in model.text_encoder.parameters():
		p.requires_grad = False

	# Enable training only where requested.
	for p in model.cross_attn.parameters():
		p.requires_grad = True
	for p in model.attr_head.parameters():
		p.requires_grad = True
	for p in model.fuzzy_membership.parameters():
		p.requires_grad = True
	for p in model.risk_aggregator.parameters():
		p.requires_grad = True

	# Explicit confirmation (logs + assertions) for Phase-1 training.
	assert_phase1_trainability(model, verbose=True, strict=True)


def build_phase1_optimizer(
	model: DINOAttributeCrossAttentionModel,
	*,
	cfg: Phase1TrainingConfig,
) -> torch.optim.Optimizer:
	"""Create Adam/AdamW optimizer with separate LRs for main vs fuzzy params."""
	# Collect param groups (only trainable params).
	main_modules = (model.cross_attn, model.attr_head)
	fuzzy_modules = (model.fuzzy_membership, model.risk_aggregator)

	main_params = [p for p in _iter_params(main_modules) if p.requires_grad]
	fuzzy_params = [p for p in _iter_params(fuzzy_modules) if p.requires_grad]

	if len(main_params) == 0:
		raise RuntimeError("No trainable params found for cross-attention/attribute heads.")
	if len(fuzzy_params) == 0:
		raise RuntimeError(
			"No trainable params found for fuzzy decision layer. "
			"(Note: risk_agg='max' has no weights, but fuzzy_membership should be trainable.)"
		)

	param_groups = [
		{
			"name": "main",
			"params": main_params,
			"lr": float(cfg.lr_main),
			"weight_decay": float(cfg.weight_decay_main),
		},
		{
			"name": "fuzzy",
			"params": fuzzy_params,
			"lr": float(cfg.lr_fuzzy),
			"weight_decay": float(cfg.weight_decay_fuzzy),
		},
	]

	opt_name = cfg.optimizer.lower().strip()
	if opt_name == "adam":
		return torch.optim.Adam(
			param_groups,
			betas=cfg.betas,
			eps=cfg.eps,
		)
	if opt_name == "adamw":
		return torch.optim.AdamW(
			param_groups,
			betas=cfg.betas,
			eps=cfg.eps,
		)

	raise ValueError("cfg.optimizer must be 'adam' or 'adamw'")


def summarize_trainable_parameters(model: torch.nn.Module) -> dict[str, int]:
	"""Return a small summary of trainable vs frozen parameter counts."""
	trainable = 0
	frozen = 0
	for p in model.parameters():
		n = int(p.numel())
		if p.requires_grad:
			trainable += n
		else:
			frozen += n
	return {"trainable": trainable, "frozen": frozen, "total": trainable + frozen}


@torch.no_grad()
def _binary_accuracy(pred: torch.Tensor, target: torch.Tensor, *, from_logits: bool) -> float:
	"""Binary accuracy for (B,1) predictions/targets using threshold 0.5."""
	if pred.dim() != 2 or pred.size(1) != 1:
		raise ValueError(f"Expected pred shape (B,1), got {tuple(pred.shape)}")
	if target.dim() != 2 or target.size(1) != 1:
		raise ValueError(f"Expected target shape (B,1), got {tuple(target.shape)}")
	if from_logits:
		prob = torch.sigmoid(pred)
	else:
		prob = pred
	prob = prob.detach()
	t = target.to(dtype=prob.dtype)
	pred_label = (prob >= 0.5).to(dtype=t.dtype)
	acc = (pred_label == t).to(dtype=torch.float32).mean()
	return float(acc.cpu())


@torch.no_grad()
def _multilabel_accuracy(logits: torch.Tensor, target: torch.Tensor) -> float:
	"""Multi-label micro accuracy over (B,A) using sigmoid+0.5 threshold."""
	if logits.dim() != 2:
		raise ValueError(f"Expected logits shape (B,A), got {tuple(logits.shape)}")
	if target.dim() != 2 or target.shape != logits.shape:
		raise ValueError("Expected target shape (B,A) matching logits")
	prob = torch.sigmoid(logits).detach()
	t = target.to(dtype=prob.dtype)
	pred_label = (prob >= 0.5).to(dtype=t.dtype)
	acc = (pred_label == t).to(dtype=torch.float32).mean()
	return float(acc.cpu())


def _ensure_dir(path: str | Path) -> Path:
	p = Path(path)
	p.mkdir(parents=True, exist_ok=True)
	return p


def _tensor_image_to_uint8_rgb(image: torch.Tensor) -> torch.Tensor:
	"""Convert a tensor image to uint8 RGB tensor (H, W, 3) on CPU.

	Supports input shapes:
		- (C, H, W)
		- (1, C, H, W)
	"""
	if image.dim() == 4:
		image = image[0]
	if image.dim() != 3:
		raise ValueError(f"Expected image of shape (C,H,W) or (1,C,H,W), got {tuple(image.shape)}")
	C, H, W = image.shape
	img = image.detach().float().cpu()
	# Robust min-max to [0,1]
	img = (img - img.amin()) / (img.amax() - img.amin() + 1e-6)
	if C == 1:
		img = img.repeat(3, 1, 1)
	elif C >= 3:
		img = img[:3]
	else:
		# C==2: pad a channel
		pad = torch.zeros(1, H, W)
		img = torch.cat([img, pad], dim=0)[:3]
	img = (img * 255.0).clamp(0.0, 255.0).to(torch.uint8)
	# (H,W,3)
	return img.permute(1, 2, 0).contiguous()


def _save_uint8_rgb(path: Path, rgb: torch.Tensor) -> None:
	"""Save a uint8 RGB tensor (H,W,3) to disk as PNG."""
	try:
		from PIL import Image

		Image.fromarray(rgb.numpy(), mode="RGB").save(str(path))
		return
	except Exception:
		pass

	# Fallback: save as .pt if PIL is unavailable
	torch.save(rgb, str(path.with_suffix(".pt")))


def _save_uint8_gray(path: Path, gray: torch.Tensor) -> None:
	"""Save a uint8 grayscale tensor (H,W) to disk."""
	try:
		from PIL import Image

		Image.fromarray(gray.numpy(), mode="L").save(str(path))
		return
	except Exception:
		pass
	# Fallback
	torch.save(gray, str(path.with_suffix(".pt")))


@torch.no_grad()
def monitor_attention_on_image(
	*,
	model: DINOAttributeCrossAttentionModel,
	image: torch.Tensor,
	epoch: int,
	cfg: AttentionMonitorConfig,
	attribute_names: Sequence[str] | None = None,
) -> dict[str, float]:
	"""Extract attention maps for a fixed image and save heatmaps/overlays.

	This is intended as a qualitative + quantitative check that attention becomes sharper
	(and does not collapse) during training.
	"""
	model.eval()
	# Ensure batch dimension
	if image.dim() == 3:
		image_b = image.unsqueeze(0)
	elif image.dim() == 4:
		image_b = image
	else:
		raise ValueError(f"Expected image of shape (C,H,W) or (B,C,H,W), got {tuple(image.shape)}")

	# Move image to the same device as the model
	try:
		model_device = next(model.parameters()).device
		image_b = image_b.to(device=model_device)
	except StopIteration:
		# Model has no parameters; keep image on its current device.
		pass

	# Forward with evidence to get attention maps + soft masks
	outs = model(image_b, return_evidence=True)
	if len(outs) < 5:
		raise RuntimeError("Expected (attribute_logits, melanoma_score, attention_maps, boxes, masks)")
	attribute_logits = outs[0]
	attention_maps = outs[-3]
	attribute_masks = outs[-1]

	# (1, A, N) and (1, A, H, W)
	A = int(attribute_masks.size(1))

	# Decide which attributes to visualize.
	selected_indices: list[int]
	if cfg.prob_threshold is not None:
		probs = torch.sigmoid(attribute_logits)[0].detach().float().cpu()  # (A,)
		selected_indices = [i for i in range(A) if float(probs[i]) >= float(cfg.prob_threshold)]
		if len(selected_indices) == 0:
			k = max(1, min(int(cfg.prob_fallback_topk), A))
			topk_idx = torch.topk(probs, k=k).indices.tolist()
			selected_indices = [int(i) for i in topk_idx]
	else:
		max_a = max(1, min(int(cfg.max_attributes), A))
		selected_indices = list(range(max_a))

	out_dir = _ensure_dir(cfg.out_dir) / f"epoch_{int(epoch):04d}"
	_ensure_dir(out_dir)

	# Save the base image once
	img_rgb = _tensor_image_to_uint8_rgb(image_b)
	_save_uint8_rgb(out_dir / "image.png", img_rgb)

	# Optional entropy metrics
	metrics: dict[str, float] = {}
	if bool(cfg.log_entropy):
		# Normalize attention over patches for numerical safety
		attn = attention_maps[0, selected_indices].detach().float().cpu()  # (S, N)
		attn = attn.clamp_min(1e-12)
		attn = attn / (attn.sum(dim=1, keepdim=True) + 1e-12)
		N = int(attn.size(1))
		entropy = -(attn * attn.log()).sum(dim=1) / (float(torch.log(torch.tensor(N))) + 1e-12)
		metrics["attn_entropy_mean"] = float(entropy.mean())
		metrics["attn_entropy_min"] = float(entropy.min())
		metrics["attn_entropy_max"] = float(entropy.max())

	# Save per-attribute masks
	alpha = float(cfg.overlay_alpha)
	for a in selected_indices:
		name = f"attr_{a}"
		if attribute_names is not None and a < len(attribute_names):
			# Sanitize for filenames
			name = str(attribute_names[a]).strip().replace(" ", "_").replace(":", "").replace("/", "_")
		mask = attribute_masks[0, a].detach().float().cpu()  # (H,W) in [0,1]
		mask_u8 = (mask.clamp(0.0, 1.0) * 255.0).to(torch.uint8)

		if cfg.save_raw_heatmap:
			_save_uint8_gray(out_dir / f"{a:02d}_{name}_heat.png", mask_u8)

		if cfg.save_overlay:
			# Simple red overlay
			overlay = img_rgb.clone().float()
			heat = mask_u8.float().unsqueeze(-1) / 255.0  # (H,W,1)
			red = torch.zeros_like(overlay)
			red[..., 0] = 255.0
			overlay = (1.0 - alpha * heat) * overlay + (alpha * heat) * red
			overlay_u8 = overlay.clamp(0.0, 255.0).to(torch.uint8)
			_save_uint8_rgb(out_dir / f"{a:02d}_{name}_overlay.png", overlay_u8)

	# Append metrics to CSV (if requested)
	if bool(cfg.log_entropy):
		csv_path = _ensure_dir(cfg.out_dir) / str(cfg.metrics_csv)
		new_file = not csv_path.exists()
		with open(csv_path, "a", encoding="utf-8") as f:
			if new_file:
				f.write("epoch,attn_entropy_mean,attn_entropy_min,attn_entropy_max\n")
			f.write(
				f"{int(epoch)},{metrics['attn_entropy_mean']:.6f},{metrics['attn_entropy_min']:.6f},{metrics['attn_entropy_max']:.6f}\n"
			)

	print(
		f"[monitor] saved attention visualizations to: {out_dir}"
		+ (f" | entropy_mean={metrics.get('attn_entropy_mean', float('nan')):.4f}" if cfg.log_entropy else "")
	)
	return metrics


@torch.no_grad()
def _set_phase1_train_mode(model: DINOAttributeCrossAttentionModel) -> None:
	"""Enable training for trainable heads but keep frozen submodules in eval mode.

	Even if a module is frozen, keeping it in eval mode avoids dropout/BN randomness.
	"""
	model.train()
	model.backbone.eval()
	model.text_encoder.eval()


def train_phase1(
	*,
	model: DINOAttributeCrossAttentionModel,
	train_loader: DataLoader,
	optimizer: torch.optim.Optimizer,
	val_loader: DataLoader | None = None,
	device: torch.device | str,
	num_epochs: int,
	lambda_attr: float = 1.0,
	lambda_mel: float = 1.0,
	melanoma_from_logits: bool = False,
	log_every: int = 10,
	monitor_cfg: AttentionMonitorConfig | None = None,
	monitor_image: torch.Tensor | None = None,
	early_stopping: EarlyStoppingConfig | None = None,
	checkpoint_dir: str | Path | None = None,
	checkpoint_prefix: str = "phase1",
	save_last: bool = True,
	save_best: bool = True,
) -> dict[str, list[float]]:
	"""Standard PyTorch training loop for Phase-1.

	Expected batch format:
		(image, attribute_labels, melanoma_labels)
		- image: (B, C, H, W)
		- attribute_labels: (B, 9)
		- melanoma_labels: (B, 1)

	Returns:
		A history dict with per-step logged losses.
	"""
	device = torch.device(device)
	model.to(device)

	# Ensure only requested modules are trainable.
	# (No-op if already configured.)
	configure_phase1_trainable_modules(model)

	history: dict[str, list[float]] = {
		"total": [],
		"attribute": [],
		"melanoma": [],
		"melanoma_acc": [],
		"attribute_acc": [],
	}
	# Also keep per-epoch validation logs if val_loader is provided.
	val_history: dict[str, list[float]] = {
		"val_total": [],
		"val_attribute": [],
		"val_melanoma": [],
		"val_melanoma_acc": [],
		"val_attribute_acc": [],
	}

	best_metric = float("inf")
	best_epoch = -1
	bad_epochs = 0
	ckpt_dir = Path(checkpoint_dir) if checkpoint_dir is not None else None

	global_step = 0
	for epoch in range(int(num_epochs)):
		_set_phase1_train_mode(model)

		running_total = 0.0
		running_attr = 0.0
		running_mel = 0.0
		running_mel_acc = 0.0
		running_attr_acc = 0.0
		n_batches = 0

		for batch in train_loader:
			# Unpack batch
			if not isinstance(batch, (tuple, list)) or len(batch) < 3:
				raise ValueError(
					"Expected each batch as (image, attribute_labels, melanoma_labels)."
				)
			image, attribute_labels, melanoma_labels = batch[:3]

			image = image.to(device, non_blocking=True)
			attribute_labels = attribute_labels.to(device, non_blocking=True)
			melanoma_labels = melanoma_labels.to(device, non_blocking=True)

			# Forward pass: image -> model -> (attribute_logits, melanoma_pred)
			outs = model(image)
			if not isinstance(outs, (tuple, list)) or len(outs) < 2:
				raise RuntimeError("Model forward must return at least (attribute_logits, melanoma_pred)")
			attribute_logits = outs[0]
			melanoma_pred = outs[1]

			# Compute losses
			total_loss, parts = compute_phase1_loss(
				attribute_logits=attribute_logits,
				melanoma_pred=melanoma_pred,
				attribute_labels=attribute_labels,
				melanoma_labels=melanoma_labels,
				melanoma_from_logits=bool(melanoma_from_logits),
				lambda_attr=float(lambda_attr),
				lambda_mel=float(lambda_mel),
			)
			attr_loss = parts["attribute"]
			mel_loss = parts["melanoma"]

			# Backprop + update
			optimizer.zero_grad(set_to_none=True)
			total_loss.backward()
			optimizer.step()

			# Logging
			global_step += 1
			n_batches += 1
			bt = float(total_loss.detach().cpu())
			ba = float(attr_loss.detach().cpu())
			bm = float(mel_loss.detach().cpu())
			mel_acc = _binary_accuracy(melanoma_pred, melanoma_labels, from_logits=bool(melanoma_from_logits))
			attr_acc = _multilabel_accuracy(attribute_logits, attribute_labels)
			running_total += bt
			running_attr += ba
			running_mel += bm
			running_mel_acc += mel_acc
			running_attr_acc += attr_acc

			history["total"].append(bt)
			history["attribute"].append(ba)
			history["melanoma"].append(bm)
			history["melanoma_acc"].append(mel_acc)
			history["attribute_acc"].append(attr_acc)

			if int(log_every) > 0 and (global_step % int(log_every) == 0):
				print(
					f"epoch {epoch+1}/{num_epochs} step {global_step} "
					f"loss={bt:.4f} attr={ba:.4f} mel={bm:.4f} "
					f"mel_acc={mel_acc:.3f} attr_acc={attr_acc:.3f}"
				)

		# End-of-epoch summary
		if n_batches > 0:
			print(
				f"epoch {epoch+1}/{num_epochs} avg "
				f"loss={running_total/n_batches:.4f} "
				f"attr={running_attr/n_batches:.4f} "
				f"mel={running_mel/n_batches:.4f} "
				f"mel_acc={running_mel_acc/n_batches:.3f} "
				f"attr_acc={running_attr_acc/n_batches:.3f}"
			)

		# Validation (no gradients, no weight updates)
		if val_loader is not None:
			val_avg = validate_phase1(
				model=model,
				val_loader=val_loader,
				device=device,
				lambda_attr=lambda_attr,
				lambda_mel=lambda_mel,
				melanoma_from_logits=melanoma_from_logits,
				log_every=0,
			)
			for k in ("val_total", "val_attribute", "val_melanoma"):
				val_history[k].append(float(val_avg[k]))
			val_history["val_melanoma_acc"].append(float(val_avg["val_melanoma_acc"]))
			val_history["val_attribute_acc"].append(float(val_avg["val_attribute_acc"]))

			# Checkpointing: save best on the monitored metric.
			if ckpt_dir is not None and bool(save_best):
				metric_key = early_stopping.monitor if early_stopping is not None else "val_melanoma"
				current = float(val_avg[metric_key])
				min_delta = float(early_stopping.min_delta) if early_stopping is not None else 0.0
				improved = (best_metric - current) > min_delta
				if improved:
					best_metric = current
					best_epoch = epoch + 1
					_save_phase1_checkpoint(
						path=ckpt_dir / f"{checkpoint_prefix}_best.pt",
						model=model,
						optimizer=optimizer,
						epoch=epoch + 1,
						metric_key=metric_key,
						metric_value=current,
					)
					print(
						f"[ckpt] new best {metric_key}={current:.6f} saved to: {ckpt_dir / f'{checkpoint_prefix}_best.pt'}"
					)

			# Early stopping
			if early_stopping is not None:
				metric_key = early_stopping.monitor
				current = float(val_avg[metric_key])
				improved = (best_metric - current) > float(early_stopping.min_delta)
				if improved:
					best_metric = current
					best_epoch = epoch + 1
					bad_epochs = 0
					print(
						f"[early-stop] new best {metric_key}={best_metric:.6f} at epoch {best_epoch}"
					)
				else:
					# only count patience after warmup
					if (epoch + 1) > int(early_stopping.warmup_epochs):
						bad_epochs += 1
						print(
							f"[early-stop] no improvement in {metric_key} "
							f"(best={best_metric:.6f}, current={current:.6f}) "
							f"bad_epochs={bad_epochs}/{int(early_stopping.patience)}"
						)
						if bad_epochs >= int(early_stopping.patience):
							stop_epoch = epoch + 1
							print(
								f"[early-stop] stopping at epoch {stop_epoch} "
								f"(best epoch {best_epoch} {metric_key}={best_metric:.6f})"
							)
							# Attach validation history into main history for convenience.
							history.update(val_history)
							return history

		# Periodic monitoring on a fixed validation image
		if monitor_cfg is not None and monitor_image is not None:
			every = max(1, int(monitor_cfg.every_n_epochs))
			if ((epoch + 1) % every) == 0:
				monitor_attention_on_image(
					model=model,
					image=monitor_image.to(device),
					epoch=epoch + 1,
					cfg=monitor_cfg,
					attribute_names=getattr(model, "attribute_prompts", None),
				)

	# Attach validation history if used.
	if val_loader is not None:
		history.update(val_history)

	# Save last checkpoint (final model)
	if ckpt_dir is not None and bool(save_last):
		metric_key = early_stopping.monitor if early_stopping is not None else "val_melanoma"
		metric_value = float("nan")
		if val_loader is not None and metric_key in history and len(history[metric_key]) > 0:
			metric_value = float(history[metric_key][-1])
		_save_phase1_checkpoint(
			path=ckpt_dir / f"{checkpoint_prefix}_last.pt",
			model=model,
			optimizer=optimizer,
			epoch=int(num_epochs),
			metric_key=metric_key,
			metric_value=metric_value,
		)
		print(f"[ckpt] saved last checkpoint to: {ckpt_dir / f'{checkpoint_prefix}_last.pt'}")
	return history


@torch.no_grad()
def validate_phase1(
	*,
	model: DINOAttributeCrossAttentionModel,
	val_loader: DataLoader,
	device: torch.device | str,
	lambda_attr: float = 1.0,
	lambda_mel: float = 1.0,
	melanoma_from_logits: bool = False,
	log_every: int = 0,
) -> dict[str, float]:
	"""Validation loop for Phase-1.

	Requirements satisfied:
		- model.eval()
		- gradients disabled
		- computes attribute + melanoma losses
		- logs separately
		- does NOT update weights

	Expected batch format:
		(image, attribute_labels, melanoma_labels)
	"""
	device = torch.device(device)
	model.to(device)
	model.eval()

	running_total = 0.0
	running_attr = 0.0
	running_mel = 0.0
	running_mel_acc = 0.0
	running_attr_acc = 0.0
	n_batches = 0

	for step, batch in enumerate(val_loader, start=1):
		if not isinstance(batch, (tuple, list)) or len(batch) < 3:
			raise ValueError(
				"Expected each batch as (image, attribute_labels, melanoma_labels)."
			)
		image, attribute_labels, melanoma_labels = batch[:3]

		image = image.to(device, non_blocking=True)
		attribute_labels = attribute_labels.to(device, non_blocking=True)
		melanoma_labels = melanoma_labels.to(device, non_blocking=True)

		outs = model(image)
		if not isinstance(outs, (tuple, list)) or len(outs) < 2:
			raise RuntimeError("Model forward must return at least (attribute_logits, melanoma_pred)")
		attribute_logits = outs[0]
		melanoma_pred = outs[1]

		total_loss, parts = compute_phase1_loss(
			attribute_logits=attribute_logits,
			melanoma_pred=melanoma_pred,
			attribute_labels=attribute_labels,
			melanoma_labels=melanoma_labels,
			melanoma_from_logits=bool(melanoma_from_logits),
			lambda_attr=float(lambda_attr),
			lambda_mel=float(lambda_mel),
		)
		attr_loss = parts["attribute"]
		mel_loss = parts["melanoma"]

		bt = float(total_loss.detach().cpu())
		ba = float(attr_loss.detach().cpu())
		bm = float(mel_loss.detach().cpu())
		mel_acc = _binary_accuracy(melanoma_pred, melanoma_labels, from_logits=bool(melanoma_from_logits))
		attr_acc = _multilabel_accuracy(attribute_logits, attribute_labels)
		running_total += bt
		running_attr += ba
		running_mel += bm
		running_mel_acc += mel_acc
		running_attr_acc += attr_acc
		n_batches += 1

		if int(log_every) > 0 and (step % int(log_every) == 0):
			print(
				f"val step {step} loss={bt:.4f} attr={ba:.4f} mel={bm:.4f} "
				f"mel_acc={mel_acc:.3f} attr_acc={attr_acc:.3f}"
			)

	if n_batches == 0:
		raise RuntimeError("Validation loader produced zero batches.")

	avg = {
		"val_total": running_total / n_batches,
		"val_attribute": running_attr / n_batches,
		"val_melanoma": running_mel / n_batches,
		"val_melanoma_acc": running_mel_acc / n_batches,
		"val_attribute_acc": running_attr_acc / n_batches,
	}
	print(
		"val avg "
		f"loss={avg['val_total']:.4f} attr={avg['val_attribute']:.4f} mel={avg['val_melanoma']:.4f} "
		f"mel_acc={avg['val_melanoma_acc']:.3f} attr_acc={avg['val_attribute_acc']:.3f}"
	)
	return avg


if __name__ == "__main__":
	# Minimal Phase-1 setup sanity check.
	model = DINOAttributeCrossAttentionModel(backbone="vit_small_dino", freeze_backbone=True)
	configure_phase1_trainable_modules(model)
	cfg = Phase1TrainingConfig(
		optimizer="adamw",
		lr_main=3e-4,
		lr_fuzzy=1e-4,
		weight_decay_main=1e-2,
		weight_decay_fuzzy=0.0,
	)
	opt = build_phase1_optimizer(model, cfg=cfg)

	print("trainable summary:", summarize_trainable_parameters(model))
	print("optimizer:", type(opt).__name__)
	for i, g in enumerate(opt.param_groups):
		print(f"group[{i}] name={g.get('name')} lr={g['lr']} wd={g.get('weight_decay', 0.0)}")
