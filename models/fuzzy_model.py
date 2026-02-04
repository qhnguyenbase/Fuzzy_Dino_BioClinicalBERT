from __future__ import annotations

from typing import Any, Optional

import torch
import torch.nn as nn


class AttributeFuzzyMembership(nn.Module):
	"""Fuzzy membership functions for 9 dermoscopic attribute logits.

	Given per-attribute logits (raw, unnormalized) of shape (B, 9), this module produces
	three soft membership degrees per attribute:
		- low
		- medium
		- high

	Output memberships are in [0, 1] and have shape (B, 9, 3).

	Intuition (sigmoid / trapezoid-style):
		- "low" should be high when the logit is well below a lower threshold.
		- "high" should be high when the logit is well above an upper threshold.
		- "medium" should be high when the logit lies between the thresholds.

	We implement these as smooth, differentiable functions using sigmoids:
		low(x)    = sigmoid((t_low - x) / s)
		high(x)   = sigmoid((x - t_high) / s)
		medium(x) = sigmoid((x - t_low) / s) * sigmoid((t_high - x) / s)

	Where:
		- t_low and t_high are (optionally) per-attribute thresholds
		- s is a softness/temperature controlling how sharp the transitions are
    """

	def __init__(
		self,
		*,
		num_attributes: int = 9,
		init_t_low: float = -1.0,
		init_t_high: float = 1.0,
		init_softness: float = 1.0,
		learnable: bool = True,
	) -> None:
		super().__init__()

		self.num_attributes = int(num_attributes)

		# Thresholds can be per-attribute to accommodate different attribute prevalence.
		# Shapes:
		#   t_low:  (A,)
		#   t_high: (A,)
		#   softness_raw: (A,) (we map to positive softness via softplus)
		t_low = torch.full((self.num_attributes,), float(init_t_low))
		t_high = torch.full((self.num_attributes,), float(init_t_high))
		softness_raw = torch.full((self.num_attributes,), float(init_softness))

		if learnable:
			self.t_low = nn.Parameter(t_low)
			self.t_high = nn.Parameter(t_high)
			self.softness_raw = nn.Parameter(softness_raw)
		else:
			self.register_buffer("t_low", t_low)
			self.register_buffer("t_high", t_high)
			self.register_buffer("softness_raw", softness_raw)

	def forward(self, logits: torch.Tensor) -> torch.Tensor:
		"""Compute fuzzy memberships.

		Args:
			logits: Tensor of shape (B, 9) containing raw attribute logits.

		Returns:
			memberships: Tensor of shape (B, 9, 3) in (low, medium, high) order.
		"""
		# logits: (B, A)
		if logits.dim() != 2:
			raise ValueError(f"Expected logits of shape (B, A), got {tuple(logits.shape)}")
		B, A = logits.shape
		if A != self.num_attributes:
			raise ValueError(f"Expected A={self.num_attributes} attributes, got A={A}")

		# Expand thresholds to batch dimension for broadcasting.
		# t_low_b:  (1, A)
		# t_high_b: (1, A)
		t_low_b = self.t_low.view(1, A)
		t_high_b = self.t_high.view(1, A)

		# Softness must be positive; softplus ensures > 0.
		# s: (1, A)
		s = torch.nn.functional.softplus(self.softness_raw).view(1, A) + 1e-6

		# low membership: high when x << t_low
		# low: (B, A)
		low = torch.sigmoid((t_low_b - logits) / s)

		# high membership: high when x >> t_high
		# high: (B, A)
		high = torch.sigmoid((logits - t_high_b) / s)

		# medium membership: band-pass between t_low and t_high
		# The product makes it peak in the middle and decay smoothly outside.
		# medium: (B, A)
		medium = torch.sigmoid((logits - t_low_b) / s) * torch.sigmoid((t_high_b - logits) / s)

		# Stack into (B, A, 3)
		memberships = torch.stack([low, medium, high], dim=-1)
		return memberships


class MelanomaFuzzyRuleBase(nn.Module):
	"""Differentiable fuzzy rules to infer melanoma risk evidence from attribute memberships.

	Input:
		memberships: (B, A, 3)
			B: batch size
			A: number of attributes (expected 9)
			3 levels: (low, medium, high)

	Output:
		rule_activations: (B, R)
			R: number of rules
		Each rule activation is in [0, 1] and is computed with differentiable
		fuzzy logic operators (min/max/product).

	Clinical intent:
		Rules are written to capture classic dermoscopic melanoma cues:
		- Blue-whitish veil (often correlates with invasive growth / deep pigmentation)
		- Pseudopods / peripheral streak-like projections (radial streaming)
		- Atypical pigment network / negative network (architectural disorder)
		- Multiple irregular structures (overall structural chaos)

	Note:
		These are *evidence* rules (soft activations), not hard decisions.
		You can aggregate them later (e.g., max/weighted sum) into a final risk score.
	"""

	LOW = 0
	MED = 1
	HIGH = 2

	def __init__(
		self,
		*,
		num_attributes: int = 9,
		and_op: str = "product",
		or_op: str = "max",
		attr_index: dict[str, int] | None = None,
	) -> None:
		super().__init__()
		self.num_attributes = int(num_attributes)
		self.and_op = str(and_op)
		self.or_op = str(or_op)

		# Default attribute ordering matches the prompt order used in attribute_model.py:
		# 0 atypical pigmentation network
		# 1 irregular blotch
		# 2 irregular dots
		# 3 irregular globules
		# 4 pseudopods
		# 5 angulated lines
		# 6 negative pigment network
		# 7 eccentric structureless area
		# 8 blue-whitish veil
		default_index = {
			"atypical_pigment_network": 0,
			"irregular_blotch": 1,
			"irregular_dots": 2,
			"irregular_globules": 3,
			"pseudopods": 4,
			"angulated_lines": 5,
			"negative_pigment_network": 6,
			"eccentric_structureless_area": 7,
			"blue_whitish_veil": 8,
		}
		self.attr_index = default_index if attr_index is None else attr_index

		# Keep an index->name list for explanations.
		attr_names_by_index: list[str] = [f"attr_{i}" for i in range(self.num_attributes)]
		for name, i in self.attr_index.items():
			if 0 <= int(i) < self.num_attributes:
				attr_names_by_index[int(i)] = str(name)
		self.attr_names_by_index = tuple(attr_names_by_index)

		self.level_name_to_index: dict[str, int] = {
			"low": self.LOW,
			"medium": self.MED,
			"med": self.MED,
			"high": self.HIGH,
		}

		# Rule metadata mirrors forward() computations for downstream explanations.
		# Each term is (attribute_key, level_name).
		self.rule_metadata: list[dict[str, Any]] = [
			{
				"name": "veil_high_AND_pseudopods_high",
				"op": "and",
				"terms": [("blue_whitish_veil", "high"), ("pseudopods", "high")],
			},
			{
				"name": "atypical_network_high_AND_negative_network_high",
				"op": "and",
				"terms": [("atypical_pigment_network", "high"), ("negative_pigment_network", "high")],
			},
			{
				"name": "multiple_irregular_structures_medium",
				"op": "mean",
				"terms": [
					("irregular_blotch", "medium"),
					("irregular_dots", "medium"),
					("irregular_globules", "medium"),
					("angulated_lines", "medium"),
				],
			},
			{
				"name": "any_strong_feature_high",
				"op": "or",
				"terms": [
					("blue_whitish_veil", "high"),
					("pseudopods", "high"),
					("atypical_pigment_network", "high"),
				],
			},
		]

	def build_explanation(
		self,
		*,
		memberships: torch.Tensor,
		rule_activations: torch.Tensor,
		rule_names: list[str],
		attribute_logits: Optional[torch.Tensor] = None,
		rule_activation_threshold: float = 0.5,
		topk_attributes: int = 3,
	) -> dict[str, Any]:
		"""Build a JSON-serializable explanation dictionary.

		Reports:
			- which rules are considered "activated"
			- their activation strengths
			- top contributing attributes (estimated from rule activations + memberships)
		"""
		if memberships.dim() != 3 or memberships.size(-1) != 3:
			raise ValueError(
				f"Expected memberships of shape (B, A, 3), got {tuple(memberships.shape)}"
			)
		B, A, _ = memberships.shape
		if rule_activations.dim() != 2 or rule_activations.size(0) != B:
			raise ValueError(
				"rule_activations must have shape (B, R) with same B as memberships"
			)
		if len(rule_names) != int(rule_activations.size(1)):
			raise ValueError("rule_names length must match rule_activations second dimension")
		if attribute_logits is not None and (attribute_logits.dim() != 2 or attribute_logits.shape[:2] != (B, A)):
			raise ValueError("attribute_logits must have shape (B, A) matching memberships")

		threshold = float(rule_activation_threshold)
		topk = max(1, min(int(topk_attributes), A))

		# Attribute contribution proxy: sum over rules of (rule_activation * term_membership)
		contrib = torch.zeros((B, A), device=memberships.device, dtype=memberships.dtype)
		for r, meta in enumerate(self.rule_metadata):
			# Defensive: allow rule_names to be used even if metadata order changes.
			if r >= rule_activations.size(1):
				break
			a_r = rule_activations[:, r]  # (B,)
			for attr_key, level_name in meta.get("terms", []):
				attr_idx = self.attr_index.get(str(attr_key), None)
				if attr_idx is None:
					continue
				attr_i = int(attr_idx)
				if not (0 <= attr_i < A):
					continue
				level_i = self.level_name_to_index.get(str(level_name), None)
				if level_i is None:
					continue
				term_mu = memberships[:, attr_i, int(level_i)]  # (B,)
				contrib[:, attr_i] = contrib[:, attr_i] + a_r * term_mu

		# Top contributing attributes by contrib score.
		contrib_vals, contrib_idx = torch.topk(contrib, k=topk, dim=1)
		if attribute_logits is not None:
			probs = torch.sigmoid(attribute_logits)
			prob_vals, prob_idx = torch.topk(probs, k=topk, dim=1)
		else:
			probs = None
			prob_vals = prob_idx = None

		# Activated rules per sample.
		activated_mask = rule_activations > threshold
		activated_rules_per_sample: list[list[dict[str, Any]]] = []
		top_attrs_per_sample: list[list[dict[str, Any]]] = []

		rule_act_cpu = rule_activations.detach().cpu()
		contrib_vals_cpu = contrib_vals.detach().cpu()
		contrib_idx_cpu = contrib_idx.detach().cpu()
		if probs is not None:
			prob_vals_cpu = prob_vals.detach().cpu()  # type: ignore[union-attr]
			prob_idx_cpu = prob_idx.detach().cpu()  # type: ignore[union-attr]
		else:
			prob_vals_cpu = prob_idx_cpu = None

		for b in range(B):
			# Rules
			act_idxs = torch.nonzero(activated_mask[b]).flatten().tolist()
			act_idxs = sorted(act_idxs, key=lambda i: float(rule_act_cpu[b, i]), reverse=True)
			activated_rules_per_sample.append(
				[
					{
						"name": str(rule_names[i]),
						"activation": float(rule_act_cpu[b, i]),
					}
					for i in act_idxs
				]
			)

			# Attributes
			attr_list: list[dict[str, Any]] = []
			for j in range(topk):
				ai = int(contrib_idx_cpu[b, j])
				item: dict[str, Any] = {
					"index": ai,
					"name": str(self.attr_names_by_index[ai]) if ai < len(self.attr_names_by_index) else f"attr_{ai}",
					"contribution": float(contrib_vals_cpu[b, j]),
				}
				if prob_vals_cpu is not None and prob_idx_cpu is not None:
					# also surface top probability attributes for convenience
					item["probability"] = float(probs.detach().cpu()[b, ai])  # type: ignore[union-attr]
				attr_list.append(item)
			top_attrs_per_sample.append(attr_list)

		return {
			"rule_activation_threshold": threshold,
			"activated_rules": activated_rules_per_sample,
			"top_contributing_attributes": top_attrs_per_sample,
		}

	def _select(self, mu: torch.Tensor, attr: int, level: int) -> torch.Tensor:
		"""Select membership degree for a specific attribute and level.

		mu: (B, A, 3) -> returns (B,)
		"""
		return mu[:, attr, level]

	def _fuzzy_and(self, *terms: torch.Tensor) -> torch.Tensor:
		"""Differentiable fuzzy AND over terms in [0,1] -> [0,1]."""
		if len(terms) == 0:
			raise ValueError("_fuzzy_and requires at least one term")
		out = terms[0]
		if self.and_op == "min":
			for t in terms[1:]:
				out = torch.minimum(out, t)
			return out
		if self.and_op == "product":
			for t in terms[1:]:
				out = out * t
			return out
		raise ValueError("and_op must be 'min' or 'product'")

	def _fuzzy_or(self, *terms: torch.Tensor) -> torch.Tensor:
		"""Differentiable fuzzy OR over terms in [0,1] -> [0,1]."""
		if len(terms) == 0:
			raise ValueError("_fuzzy_or requires at least one term")
		out = terms[0]
		if self.or_op == "max":
			for t in terms[1:]:
				out = torch.maximum(out, t)
			return out
		raise ValueError("or_op must be 'max'")

	def forward(self, memberships: torch.Tensor) -> tuple[torch.Tensor, list[str]]:
		"""Compute per-rule risk activations.

		Args:
			memberships: (B, 9, 3) in (low, medium, high) order.

		Returns:
			rule_activations: (B, R) in [0,1]
			rule_names: list of length R
		"""
		# memberships: (B, A, 3)
		if memberships.dim() != 3 or memberships.size(-1) != 3:
			raise ValueError(
				f"Expected memberships of shape (B, A, 3), got {tuple(memberships.shape)}"
			)
		B, A, L = memberships.shape
		if A != self.num_attributes:
			raise ValueError(f"Expected A={self.num_attributes} attributes, got A={A}")
		_ = (B, L)

		idx = self.attr_index
		mu = memberships

		rules: list[torch.Tensor] = []
		names: list[str] = []

		# -----------------------------------------------------
		# Rule 1 (High risk): blue-whitish veil is high AND pseudopods is high
		# Clinical rationale: veil suggests deep/invasive pigmentation; pseudopods suggest
		# active radial growth at the periphery — together are strong melanoma cues.
		# -----------------------------------------------------
		veil_high = self._select(mu, idx["blue_whitish_veil"], self.HIGH)  # (B,)
		pseudo_high = self._select(mu, idx["pseudopods"], self.HIGH)  # (B,)
		rules.append(self._fuzzy_and(veil_high, pseudo_high))
		names.append("veil_high_AND_pseudopods_high")

		# -----------------------------------------------------
		# Rule 2 (High risk): atypical pigment network is high AND negative network is high
		# Clinical rationale: architectural disorder (atypical network) with inverse/negative
		# network pattern often appears in melanoma.
		# -----------------------------------------------------
		net_high = self._select(mu, idx["atypical_pigment_network"], self.HIGH)
		neg_high = self._select(mu, idx["negative_pigment_network"], self.HIGH)
		rules.append(self._fuzzy_and(net_high, neg_high))
		names.append("atypical_network_high_AND_negative_network_high")

		# -----------------------------------------------------
		# Rule 3 (Medium risk): multiple irregular structures are medium
		# Clinical rationale: a constellation of moderately suspicious structures suggests
		# intermediate risk (not a single dominant feature, but overall irregularity).
		# We compute this as the mean of medium memberships for several irregular features.
		# -----------------------------------------------------
		blotch_med = self._select(mu, idx["irregular_blotch"], self.MED)
		dots_med = self._select(mu, idx["irregular_dots"], self.MED)
		glob_med = self._select(mu, idx["irregular_globules"], self.MED)
		ang_med = self._select(mu, idx["angulated_lines"], self.MED)
		multi_med = (blotch_med + dots_med + glob_med + ang_med) / 4.0
		rules.append(multi_med.clamp(0.0, 1.0))
		names.append("multiple_irregular_structures_medium")

		# -----------------------------------------------------
		# Rule 4 (High risk): veil is high OR pseudopods is high OR atypical network is high
		# Clinical rationale: any one of these strong melanoma-associated cues provides
		# high-risk evidence (soft OR aggregation).
		# -----------------------------------------------------
		rules.append(self._fuzzy_or(veil_high, pseudo_high, net_high))
		names.append("any_strong_feature_high")

		# Stack: (B, R)
		rule_activations = torch.stack(rules, dim=1)
		return rule_activations, names


class MelanomaRiskAggregator(nn.Module):
	"""Aggregate per-rule activations into a single melanoma risk score.

	Input:
		rule_activations: (B, R) with values in [0, 1]

	Output:
		risk: (B, 1) with values in [0, 1]

	Supported aggregations:
		- "max":
			Takes the maximum evidence across rules.
			Clinical intuition: any strongly-activated high-risk rule is sufficient
			to raise concern.
		- "weighted_sum":
			Computes a convex combination of rule activations:
				risk = sum_i w_i * a_i / sum_i w_i
			Weights are constrained to be positive (via softplus), so the output remains
			in [0, 1] because it is a weighted average of values in [0, 1].
			Clinical intuition: different cues contribute with different strengths,
			and the model can learn which rules matter most.
	"""

	def __init__(
		self,
		*,
		agg: str = "max",
		num_rules: int | None = None,
		learnable_weights: bool = True,
		eps: float = 1e-6,
	) -> None:
		super().__init__()
		self.agg = str(agg)
		self.eps = float(eps)

		if self.agg not in {"max", "weighted_sum"}:
			raise ValueError("agg must be 'max' or 'weighted_sum'")

		self.num_rules = None if num_rules is None else int(num_rules)

		# Only used for weighted_sum aggregation.
		if self.agg == "weighted_sum":
			if self.num_rules is None:
				raise ValueError("num_rules must be provided when agg='weighted_sum'")
			init_w = torch.ones(self.num_rules)
			if learnable_weights:
				self.weights_raw = nn.Parameter(init_w)
			else:
				self.register_buffer("weights_raw", init_w)

	def forward(self, rule_activations: torch.Tensor) -> torch.Tensor:
		"""Aggregate rule activations.

		Args:
			rule_activations: (B, R) in [0, 1]

		Returns:
			risk: (B, 1) in [0, 1]
		"""
		if rule_activations.dim() != 2:
			raise ValueError(
				f"Expected rule_activations of shape (B, R), got {tuple(rule_activations.shape)}"
			)
		B, R = rule_activations.shape
		if self.num_rules is not None and R != self.num_rules:
			raise ValueError(f"Expected R={self.num_rules} rules, got R={R}")

		if self.agg == "max":
			# risk: (B,)
			risk = rule_activations.max(dim=1).values
			# (B, 1)
			return risk.unsqueeze(1)

		# weighted_sum aggregation
		# weights: (R,) positive
		weights = torch.nn.functional.softplus(self.weights_raw)
		# Normalize weights to sum to 1 (convex combination).
		weights = weights / (weights.sum() + self.eps)
		# risk: (B,) = (B, R) @ (R,)
		risk = (rule_activations * weights.view(1, R)).sum(dim=1)
		# Ensure numerical bounds.
		risk = risk.clamp(0.0, 1.0)
		return risk.unsqueeze(1)


if __name__ == "__main__":
	# Minimal shape and range sanity check.
	B, A = 4, 9
	logits = torch.randn(B, A)
	membership = AttributeFuzzyMembership(num_attributes=A)
	mu = membership(logits)
	print("memberships:", tuple(mu.shape))  # (B, A, 3)
	mu_det = mu.detach()
	print("min/max:", float(mu_det.min()), float(mu_det.max()))
	assert mu.shape == (B, A, 3)
	assert float(mu_det.min()) >= 0.0 and float(mu_det.max()) <= 1.0

	# Rule base sanity check.
	rule_base = MelanomaFuzzyRuleBase(num_attributes=A)
	rule_act, rule_names = rule_base(mu)
	print("rule_activations:", tuple(rule_act.shape))  # (B, R)
	print("rule_names:", rule_names)
	act_det = rule_act.detach()
	assert rule_act.dim() == 2 and rule_act.size(0) == B
	assert float(act_det.min()) >= 0.0 and float(act_det.max()) <= 1.0

	# Aggregation sanity checks.
	agg_max = MelanomaRiskAggregator(agg="max")
	risk_max = agg_max(rule_act)
	print("risk_max:", tuple(risk_max.shape))  # (B, 1)
	assert risk_max.shape == (B, 1)

	agg_wsum = MelanomaRiskAggregator(agg="weighted_sum", num_rules=rule_act.size(1))
	risk_wsum = agg_wsum(rule_act)
	print("risk_weighted_sum:", tuple(risk_wsum.shape))  # (B, 1)
	assert risk_wsum.shape == (B, 1)
