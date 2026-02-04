from __future__ import annotations

import torch
import torch.nn as nn


class AttributePatchCrossAttention(nn.Module):
	"""Cross-attention from attribute tokens (queries) to image patch tokens (keys/values).

	Inputs:
		- attribute_tokens (queries): (B, A, D)
			B: batch size
			A: number of attributes (expected 9)
			D: embedding dimension
		- patch_tokens (keys/values): (B, N, D)
			N: number of image patches

	Returns:
		1) updated_attribute_tokens: (B, A, D)
		2) attention_weights: (B, A, N)
			Averaged across heads (i.e., not per-head).
	"""

	def __init__(
		self,
		*,
		dim: int,
		num_heads: int = 8,
		dropout: float = 0.0,
		use_bias: bool = True,
	) -> None:
		super().__init__()

		if dim % num_heads != 0:
			raise ValueError(f"dim={dim} must be divisible by num_heads={num_heads}.")

		# Multi-head attention module.
		# With batch_first=True, inputs/outputs use (B, T, D) instead of (T, B, D).
		self.attn = nn.MultiheadAttention(
			embed_dim=dim,
			num_heads=num_heads,
			dropout=dropout,
			bias=use_bias,
			batch_first=True,
		)

	def forward(
		self,
		attribute_tokens: torch.Tensor,
		patch_tokens: torch.Tensor,
		*,
		patch_key_padding_mask: torch.Tensor | None = None,
		need_weights: bool = True,
	) -> tuple[torch.Tensor, torch.Tensor | None]:
		"""Run cross-attention.

		Args:
			attribute_tokens: (B, A, D) queries.
			patch_tokens: (B, N, D) keys/values.
			patch_key_padding_mask: optional boolean mask (B, N) where True indicates
				positions in patch_tokens that should be ignored (e.g., if N varies).
			need_weights: if True, returns attention weights.

		Returns:
			updated_attribute_tokens: (B, A, D)
			attention_weights: (B, A, N) if need_weights else None
		"""
		# Validate basic shapes.
		# attribute_tokens: (B, A, D)
		# patch_tokens:     (B, N, D)
		if attribute_tokens.dim() != 3 or patch_tokens.dim() != 3:
			raise ValueError(
				"attribute_tokens and patch_tokens must both be 3D tensors: "
				"(B, A, D) and (B, N, D)."
			)
		if attribute_tokens.size(0) != patch_tokens.size(0):
			raise ValueError("Batch size mismatch between attribute_tokens and patch_tokens.")
		if attribute_tokens.size(2) != patch_tokens.size(2):
			raise ValueError("Embedding dim mismatch: attribute_tokens D must equal patch_tokens D.")

		# Queries come from attributes: q = (B, A, D)
		q = attribute_tokens
		# Keys/values come from patches: k = v = (B, N, D)
		k = patch_tokens
		v = patch_tokens

		# IMPORTANT (direction of attention):
		# We compute attention FROM attributes TO patches.
		# Concretely, q=attributes attends over k/v=patches, producing updated attributes.
		assert q is attribute_tokens and k is patch_tokens and v is patch_tokens

		# nn.MultiheadAttention returns:
		# - attn_output: (B, A, D)
		# - attn_weights: (B, A, N) when average_attn_weights=True (default)
		attn_output, attn_weights = self.attn(
			query=q,
			key=k,
			value=v,
			key_padding_mask=patch_key_padding_mask,  # (B, N) or None
			need_weights=need_weights,
			average_attn_weights=True,
		)

		# attn_output: (B, A, D) updated attribute tokens
		# attn_weights: (B, A, N) attention over patches for each attribute
		return attn_output, attn_weights


if __name__ == "__main__":
	# Minimal shape check.
	B, A, N, D = 2, 9, 196, 384
	module = AttributePatchCrossAttention(dim=D, num_heads=8)
	attr = torch.randn(B, A, D)  # (B, A, D)
	patch = torch.randn(B, N, D)  # (B, N, D)
	out, w = module(attr, patch)
	print("updated attributes:", tuple(out.shape))  # (B, A, D)
	print("attn weights:", tuple(w.shape) if w is not None else None)  # (B, A, N)
	assert out.shape == (B, A, D)
	assert w is not None and w.shape == (B, A, N)
