from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn


class AttributeMLPHead(nn.Module):
	"""MLP-based attribute prediction head.

	Design requirements:
		- One independent head per attribute (no parameter sharing across attributes).
		- Each head takes one updated attribute token of shape (D,) and outputs 1 logit.
		- For a batch, takes (B, A, D) and returns logits (B, A).
		- No sigmoid/softmax is applied (use BCEWithLogitsLoss downstream if needed).

	Shapes:
		- input attribute_tokens: (B, A, D)
		- per-attribute token: (B, D)
		- per-attribute logit: (B, 1)
		- output logits: (B, A)
	"""

	def __init__(
		self,
		*,
		dim: int,
		num_attributes: int = 9,
		hidden_dim: Optional[int] = None,
		dropout: float = 0.0,
	) -> None:
		super().__init__()

		self.dim = int(dim)
		self.num_attributes = int(num_attributes)

		# Small MLP per attribute: D -> H -> 1.
		# Keep it lightweight; you can tune hidden_dim as desired.
		if hidden_dim is None:
			hidden_dim = self.dim
		self.hidden_dim = int(hidden_dim)

		self.heads = nn.ModuleList(
			[
				nn.Sequential(
					nn.Linear(self.dim, self.hidden_dim),
					nn.GELU(),
					nn.Dropout(p=float(dropout)),
					nn.Linear(self.hidden_dim, 1),
				)
				for _ in range(self.num_attributes)
			]
		)

	def forward(self, attribute_tokens: torch.Tensor) -> torch.Tensor:
		"""Compute per-attribute logits.

		Args:
			attribute_tokens: Updated attribute tokens of shape (B, A, D).

		Returns:
			logits: Tensor of shape (B, A), raw logits per attribute.
		"""
		# attribute_tokens: (B, A, D)
		if attribute_tokens.dim() != 3:
			raise ValueError("attribute_tokens must be a 3D tensor of shape (B, A, D).")

		B, A, D = attribute_tokens.shape
		if A != self.num_attributes:
			raise ValueError(f"Expected A={self.num_attributes} attributes, got A={A}.")
		if D != self.dim:
			raise ValueError(f"Expected D={self.dim} embedding dim, got D={D}.")

		# Compute logits independently per attribute.
		logits_per_attr = []
		for i in range(self.num_attributes):
			# token_i: (B, D)
			token_i = attribute_tokens[:, i, :]
			# logit_i: (B, 1)
			logit_i = self.heads[i](token_i)
			logits_per_attr.append(logit_i)

		# Stack along attribute dimension.
		# logits: (B, A, 1)
		logits = torch.cat(logits_per_attr, dim=1)
		# logits: (B, A)
		logits = logits.squeeze(-1)

		return logits


if __name__ == "__main__":
	# Minimal shape check.
	B, A, D = 2, 9, 384
	head = AttributeMLPHead(dim=D, num_attributes=A, hidden_dim=256, dropout=0.1)
	x = torch.randn(B, A, D)  # (B, A, D)
	logits = head(x)
	print("logits shape:", tuple(logits.shape))  # (B, A)
	assert logits.shape == (B, A)
