from __future__ import annotations

from typing import Sequence, Optional

import torch
import torch.nn as nn
from transformers import AutoModel, AutoTokenizer


class BioClinicalBERTTextEncoder(nn.Module):
	"""Frozen BioClinicalBERT text encoder for fixed dermoscopic attribute prompts.

	Encodes a small set of short definition-style prompts into a single embedding per prompt
	using mean pooling over token embeddings.

	Notes on shapes (with N prompts):
		- input prompts: list[str] of length N (expected N=9)
		- tokenized input_ids: (N, L)
		- attention_mask: (N, L)
		- last_hidden_state: (N, L, D_text)
		- pooled embeddings (pre-proj): (N, D_text)
		- projected embeddings (returned): (N, D_vision)
	"""

	def __init__(
		self,
		model_name: str = "emilyalsentzer/Bio_ClinicalBERT",
		*,
		d_vision: int,
		max_length: int = 128,
		expected_num_prompts: Optional[int] = 9,
	) -> None:
		super().__init__()

		self.model_name = model_name
		self.d_vision = int(d_vision)
		self.max_length = max_length
		self.expected_num_prompts = expected_num_prompts

		# Tokenizer converts strings -> token IDs with attention masks.
		self.tokenizer = AutoTokenizer.from_pretrained(model_name, use_fast=True)

		# Encoder returns contextual token embeddings (no generation; no classifier head usage).
		self.encoder = AutoModel.from_pretrained(model_name)

		# Freeze all encoder parameters (text is used as fixed semantic queries).
		for param in self.encoder.parameters():
			param.requires_grad = False

		# Keep encoder in eval mode by default (disables dropout, etc.).
		self.encoder.eval()

		# Project text embeddings (D_text) into the vision embedding space (D_vision).
		# This is required because cross-attention typically expects queries/keys/values
		# to share a common feature dimension. ViT patch tokens are (B, N, D_vision),
		# while BioClinicalBERT produces (N, D_text), so we learn a lightweight mapping.
		#
		# NOTE: This layer is trainable even when the encoder is frozen.
		self.proj = nn.Linear(self.dim, self.d_vision, bias=True)

	@property
	def dim(self) -> int:
		"""Text embedding dimension D_text."""
		return int(self.encoder.config.hidden_size)

	def forward(self, prompts: Sequence[str]) -> torch.Tensor:
		"""Encode prompts into a (N, D_vision) tensor.

		The underlying BioClinicalBERT encoder is frozen; only the projection layer is
		trainable.

		Args:
			prompts: Sequence of prompt strings. In your use-case, this should be 9
				dermoscopic attribute definitions.

		Returns:
			Tensor of shape (N, D_vision) where each row is a projected embedding for one prompt.
		"""
		if self.expected_num_prompts is not None and len(prompts) != self.expected_num_prompts:
			raise ValueError(
				f"Expected {self.expected_num_prompts} prompts, got {len(prompts)}."
			)

		# 1) Tokenize with padding + truncation so all prompts share a common sequence length L.
		#    input_ids: (N, L)
		#    attention_mask: (N, L) with 1 for real tokens and 0 for padding.
		encoded = self.tokenizer(
			list(prompts),
			padding=True,
			truncation=True,
			max_length=self.max_length,
			return_tensors="pt",
		)

		# 2) Move tokenized tensors to the same device as the encoder.
		device = next(self.encoder.parameters()).device
		encoded = {k: v.to(device) for k, v in encoded.items()}

		# 3) Forward through the frozen encoder to obtain token embeddings.
		#    last_hidden_state: (N, L, D_text)
		# We do not need gradients through the frozen encoder.
		with torch.no_grad():
			outputs = self.encoder(**encoded)
			token_embeddings = outputs.last_hidden_state

		# 4) Mean pool over the token dimension using the attention mask (ignores padding).
		#    mask: (N, L, 1)
		attention_mask = encoded["attention_mask"]
		mask = attention_mask.unsqueeze(-1).type_as(token_embeddings)

		# Sum token embeddings over valid (non-pad) tokens.
		# summed: (N, D_text)
		summed = (token_embeddings * mask).sum(dim=1)

		# Count valid tokens per prompt.
		# counts: (N, 1)
		counts = mask.sum(dim=1).clamp_min(1e-6)

		# pooled: (N, D_text)
		pooled = summed / counts

		# 5) Project to vision embedding dimension.
		#    projected: (N, D_vision)
		projected = self.proj(pooled)

		return projected


if __name__ == "__main__":
	# Define the 9 dermoscopic attribute prompts (short definition-style strings).
	attribute_prompts = [
		"Atypical pigmentation network: irregularly meshed network with variable line width/pigmentation and heterogeneous holes; may end abruptly at the periphery.",
		"Irregular blotch: asymmetric blotch with irregular contours, often off-center and with heterogeneous dark hues.",
		"Irregular dots: dots heterogeneous in size, shape, and color; often peripheral or scattered throughout the lesion.",
		"Irregular globules: pigmented globules located eccentrically at the periphery of a raised lesion.",
		"Pseudopods: finger-like dark projections at the periphery with bulbous knobs, connected to central network or blotch.",
		"Angulated lines: geometric zig-zag lines that may coalesce to form polygons.",
		"Negative pigment network: lighter grid-like lines with darker holes (reverse/inverse network appearance).",
		"Eccentric structureless area: off-center zone lacking specific structures such as network, dots, or clods.",
		"Blue-whitish veil: confluent blue pigmentation with an overlying white ground-glass haze, typically focal and ill-defined.",
	]

	# Example vision embedding sizes:
	# - ViT-Small (DINO): D_vision=384
	# - ViT-Base  (DINO): D_vision=768
	d_vision = 384

	encoder = BioClinicalBERTTextEncoder(d_vision=d_vision)
	text_tokens = encoder(attribute_prompts)

	print("Output shape:", tuple(text_tokens.shape))
	print("Expected shape:", (len(attribute_prompts), d_vision))
	assert tuple(text_tokens.shape) == (len(attribute_prompts), d_vision)

