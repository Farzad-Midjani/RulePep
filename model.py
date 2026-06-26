from __future__ import annotations

import math
from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from .predicates import softplus_inverse_np
from .utils import weighted_mean_tensor

class ESMAdapter(nn.Module):

    def __init__(self, input_dim: int, latent_dim: int, pca_components: np.ndarray, dropout: float):
        super().__init__()
        self.projection = nn.Linear(input_dim, latent_dim, bias=True)
        hidden_dim = max(latent_dim * 2, 64)
        self.refinement = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, latent_dim))
        self.refinement_gate = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, latent_dim))
        self.refinement_2 = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, latent_dim))
        self.refinement_gate_2 = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, latent_dim))
        with torch.no_grad():
            self.projection.weight.copy_(torch.tensor(pca_components, dtype=torch.float32))
            self.projection.bias.zero_()
            for module in (self.refinement[-1], self.refinement_2[-1]):
                nn.init.zeros_(module.weight)
                nn.init.zeros_(module.bias)
            for gate in (self.refinement_gate[-1], self.refinement_gate_2[-1]):
                nn.init.zeros_(gate.weight)
                nn.init.constant_(gate.bias, -2.0)

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        z0 = self.projection(embeddings)
        gate_1 = torch.sigmoid(self.refinement_gate(z0))
        z1 = z0 + gate_1 * self.refinement(z0)
        gate_2 = torch.sigmoid(self.refinement_gate_2(z1))
        z = z1 + gate_2 * self.refinement_2(z1)
        return z

class RulePepModel(nn.Module):

    def __init__(self, input_dim: int, latent_dim: int, pca_components: np.ndarray, prototype_centers: np.ndarray, predicate_thresholds: np.ndarray, predicate_temperatures: np.ndarray, n_pos_predicates: int, n_neg_predicates: int, n_pos_rules: int, n_neg_rules: int, dropout: float, rule_anchor_logit: float=4.0, rule_off_logit: float=-6.0, min_temperature: float=0.001, enable_residual_rule_proof: bool=True, residual_rule_proof_init: float=0.05, enable_existential_rule_proof: bool=True, existential_rule_proof_init: float=0.2, existential_rule_temperature: float=0.2, enable_learnable_tnorm: bool=True, fuzzy_and_beta_init: float=-4.0, enable_rule_exceptions: bool=True, rule_exception_init: float=-6.0, enable_pairwise_rule_interactions: bool=True, rule_interaction_gate_init: float=-6.0, enable_meta_rule_groups: bool=True, n_meta_rule_groups: int=4, meta_rule_gate_init: float=-6.0, symbolic_rule_dropout: float=0.03):
        super().__init__()
        self.input_dim = input_dim
        self.latent_dim = latent_dim
        self.n_pos_predicates = n_pos_predicates
        self.n_neg_predicates = n_neg_predicates
        self.n_predicates = n_pos_predicates + n_neg_predicates
        self.n_pos_rules = n_pos_rules
        self.n_neg_rules = n_neg_rules
        self.min_temperature = min_temperature
        self.adapter = ESMAdapter(input_dim=input_dim, latent_dim=latent_dim, pca_components=pca_components, dropout=dropout)
        self.prototype_vectors = nn.Parameter(torch.tensor(prototype_centers, dtype=torch.float32))
        self.predicate_context_residual = nn.Sequential(nn.LayerNorm(latent_dim), nn.Linear(latent_dim, self.n_predicates))
        with torch.no_grad():
            nn.init.zeros_(self.predicate_context_residual[-1].weight)
            nn.init.zeros_(self.predicate_context_residual[-1].bias)
        residual_init = float(softplus_inverse_np(np.array([0.05]))[0])
        self.predicate_residual_scale_raw = nn.Parameter(torch.tensor(residual_init, dtype=torch.float32))
        self.predicate_thresholds = nn.Parameter(torch.tensor(predicate_thresholds, dtype=torch.float32))
        temperature_raw = softplus_inverse_np(np.maximum(predicate_temperatures - min_temperature, 0.0001))
        self.predicate_temperature_raw = nn.Parameter(torch.tensor(temperature_raw, dtype=torch.float32))
        n_literals = 2 * self.n_predicates
        self.pos_rule_selection_logits = nn.Parameter(torch.full((n_pos_rules, n_literals), rule_off_logit))
        self.neg_rule_selection_logits = nn.Parameter(torch.full((n_neg_rules, n_literals), rule_off_logit))
        self.pos_rule_confidence_logits = nn.Parameter(torch.zeros(n_pos_rules))
        self.neg_rule_confidence_logits = nn.Parameter(torch.zeros(n_neg_rules))
        self.pos_rule_gate_logits = nn.Parameter(torch.full((n_pos_rules,), 2.0))
        self.neg_rule_gate_logits = nn.Parameter(torch.full((n_neg_rules,), 2.0))
        self.register_buffer('positive_rule_active_mask', torch.ones(n_pos_rules, dtype=torch.float32))
        self.register_buffer('negative_rule_active_mask', torch.ones(n_neg_rules, dtype=torch.float32))
        pos_weight_init = 1.0 / math.sqrt(max(float(n_pos_rules), 1.0))
        neg_weight_init = 1.0 / math.sqrt(max(float(n_neg_rules), 1.0))
        self.pos_rule_weight_raw = nn.Parameter(torch.full((n_pos_rules,), float(softplus_inverse_np(np.array([pos_weight_init]))[0])))
        self.neg_rule_weight_raw = nn.Parameter(torch.full((n_neg_rules,), float(softplus_inverse_np(np.array([neg_weight_init]))[0])))
        self.alpha_pos_raw = nn.Parameter(torch.tensor(1.0))
        self.alpha_neg_raw = nn.Parameter(torch.tensor(1.0))
        self.enable_learnable_tnorm = bool(enable_learnable_tnorm)
        beta_abs_init = max(abs(float(fuzzy_and_beta_init)), 0.001)
        beta_abs_raw = float(softplus_inverse_np(np.array([beta_abs_init]))[0])
        self.fuzzy_and_beta_raw = nn.Parameter(torch.tensor(beta_abs_raw, dtype=torch.float32))
        self.enable_rule_exceptions = bool(enable_rule_exceptions)
        self.positive_blocked_by_negative_logits = nn.Parameter(torch.full((n_pos_rules, n_neg_rules), float(rule_exception_init)))
        self.negative_blocked_by_positive_logits = nn.Parameter(torch.full((n_neg_rules, n_pos_rules), float(rule_exception_init)))
        self.enable_pairwise_rule_interactions = bool(enable_pairwise_rule_interactions)
        self.rule_interaction_gate_logits = nn.Parameter(torch.full((n_pos_rules, n_neg_rules), float(rule_interaction_gate_init)))
        self.rule_interaction_weight_raw = nn.Parameter(torch.zeros(n_pos_rules, n_neg_rules, dtype=torch.float32))
        self.n_meta_rule_groups = int(max(n_meta_rule_groups, 0))
        self.enable_meta_rule_groups = bool(enable_meta_rule_groups and self.n_meta_rule_groups > 0)
        self.symbolic_rule_dropout = float(min(max(symbolic_rule_dropout, 0.0), 0.95))
        self.pos_meta_assignment_logits = nn.Parameter(torch.full((n_pos_rules, self.n_meta_rule_groups), -6.0))
        self.neg_meta_assignment_logits = nn.Parameter(torch.full((n_neg_rules, self.n_meta_rule_groups), -6.0))
        self.pos_meta_gate_logits = nn.Parameter(torch.full((self.n_meta_rule_groups,), float(meta_rule_gate_init)))
        self.neg_meta_gate_logits = nn.Parameter(torch.full((self.n_meta_rule_groups,), float(meta_rule_gate_init)))
        meta_weight_init = 0.05
        meta_weight_raw = float(softplus_inverse_np(np.array([meta_weight_init]))[0])
        self.pos_meta_weight_raw = nn.Parameter(torch.full((self.n_meta_rule_groups,), meta_weight_raw))
        self.neg_meta_weight_raw = nn.Parameter(torch.full((self.n_meta_rule_groups,), meta_weight_raw))
        self.enable_residual_rule_proof = bool(enable_residual_rule_proof)
        residual_init_value = float(max(residual_rule_proof_init, 1e-06))
        residual_init_raw = float(softplus_inverse_np(np.array([residual_init_value]))[0])
        self.residual_pos_scale_raw = nn.Parameter(torch.tensor(residual_init_raw, dtype=torch.float32))
        self.residual_neg_scale_raw = nn.Parameter(torch.tensor(residual_init_raw, dtype=torch.float32))
        self.enable_existential_rule_proof = bool(enable_existential_rule_proof)
        self.existential_rule_temperature = float(max(existential_rule_temperature, 0.001))
        existential_init_value = float(max(existential_rule_proof_init, 1e-06))
        existential_init_raw = float(softplus_inverse_np(np.array([existential_init_value]))[0])
        self.existential_pos_scale_raw = nn.Parameter(torch.tensor(existential_init_raw, dtype=torch.float32))
        self.existential_neg_scale_raw = nn.Parameter(torch.tensor(existential_init_raw, dtype=torch.float32))
        self.bias = nn.Parameter(torch.tensor(0.0))
        self.initialize_rule_anchors(rule_anchor_logit=rule_anchor_logit, rule_off_logit=rule_off_logit)

    def initialize_rule_anchors(self, rule_anchor_logit: float, rule_off_logit: float) -> None:

        with torch.no_grad():
            self.pos_rule_selection_logits.fill_(rule_off_logit)
            self.neg_rule_selection_logits.fill_(rule_off_logit)
            for r in range(self.n_pos_rules):
                pos_index = r % self.n_pos_predicates
                neg_index = self.n_pos_predicates + r % self.n_neg_predicates
                true_pos_literal = pos_index
                not_neg_literal = self.n_predicates + neg_index
                self.pos_rule_selection_logits[r, true_pos_literal] = rule_anchor_logit
                self.pos_rule_selection_logits[r, not_neg_literal] = 0.5 * rule_anchor_logit
            for r in range(self.n_neg_rules):
                neg_index = self.n_pos_predicates + r % self.n_neg_predicates
                pos_index = r % self.n_pos_predicates
                true_neg_literal = neg_index
                not_pos_literal = self.n_predicates + pos_index
                self.neg_rule_selection_logits[r, true_neg_literal] = rule_anchor_logit
                self.neg_rule_selection_logits[r, not_pos_literal] = 0.5 * rule_anchor_logit

    def set_rule_active_masks(self, positive_mask: Optional[np.ndarray]=None, negative_mask: Optional[np.ndarray]=None) -> None:

        device = self.positive_rule_active_mask.device
        if positive_mask is not None:
            positive_mask_tensor = torch.tensor(np.asarray(positive_mask, dtype=np.float32), dtype=torch.float32, device=device)
            if positive_mask_tensor.numel() != self.n_pos_rules:
                raise ValueError(f'positive_mask length {positive_mask_tensor.numel()} != n_pos_rules {self.n_pos_rules}')
            self.positive_rule_active_mask.copy_(positive_mask_tensor.reshape_as(self.positive_rule_active_mask))
        if negative_mask is not None:
            negative_mask_tensor = torch.tensor(np.asarray(negative_mask, dtype=np.float32), dtype=torch.float32, device=device)
            if negative_mask_tensor.numel() != self.n_neg_rules:
                raise ValueError(f'negative_mask length {negative_mask_tensor.numel()} != n_neg_rules {self.n_neg_rules}')
            self.negative_rule_active_mask.copy_(negative_mask_tensor.reshape_as(self.negative_rule_active_mask))

    def compute_predicates_from_latent(self, z: torch.Tensor) -> torch.Tensor:
        z_norm = F.normalize(z, p=2, dim=-1)
        prototype_norm = F.normalize(self.prototype_vectors, p=2, dim=1)
        similarity = z_norm @ prototype_norm.T
        temperatures = F.softplus(self.predicate_temperature_raw) + self.min_temperature
        predicate_residual_scale = F.softplus(self.predicate_residual_scale_raw)
        context_residual = torch.tanh(self.predicate_context_residual(z)) * predicate_residual_scale
        predicate_score = similarity + context_residual
        predicates = torch.sigmoid((predicate_score - self.predicate_thresholds.unsqueeze(0)) / temperatures.unsqueeze(0))
        return predicates.clamp(1e-06, 1.0 - 1e-06)

    def compute_predicates(self, embeddings: torch.Tensor) -> torch.Tensor:
        z = self.adapter(embeddings)
        return self.compute_predicates_from_latent(z)

    @staticmethod
    def make_literals(predicates: torch.Tensor) -> torch.Tensor:
        return torch.cat([predicates, 1.0 - predicates], dim=1)

    def fuzzy_and(self, literals: torch.Tensor, rule_selection_logits: torch.Tensor) -> torch.Tensor:

        selection = torch.sigmoid(rule_selection_logits)
        factors = (1.0 - selection.unsqueeze(0) + selection.unsqueeze(0) * literals.unsqueeze(1)).clamp(1e-06, 1.0)
        if not self.enable_learnable_tnorm:
            rule_truths = torch.prod(factors, dim=2)
            return rule_truths.clamp(1e-06, 1.0 - 1e-06)
        beta = -(F.softplus(self.fuzzy_and_beta_raw) + 0.001)
        active_weights = selection.pow(2).unsqueeze(0)
        active_mass = active_weights.sum(dim=2).clamp(1e-06)
        powered = torch.pow(factors, beta)
        weighted_mean = (active_weights * powered).sum(dim=2) / active_mass
        soft_min_truth = torch.pow(weighted_mean.clamp(1e-06), 1.0 / beta)
        neutral = torch.ones_like(soft_min_truth)
        rule_truths = torch.where(active_mass > 1e-05, soft_min_truth, neutral)
        return rule_truths.clamp(1e-06, 1.0 - 1e-06)

    @staticmethod
    def symbolic_rule_score(rule_truths: torch.Tensor, rule_confidence_logits: torch.Tensor, disabled_rule_index: Optional[int]=None, active_rule_mask: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        confidence = torch.sigmoid(rule_confidence_logits)
        if active_rule_mask is not None:
            confidence = confidence * active_rule_mask.to(device=confidence.device, dtype=confidence.dtype)
        if disabled_rule_index is not None:
            confidence = confidence.clone()
            confidence[disabled_rule_index] = 0.0
        contributions = confidence.unsqueeze(0) * rule_truths
        normalizer = math.sqrt(max(float(rule_truths.shape[1]), 1.0))
        score = torch.sum(contributions, dim=1) / normalizer
        evidence = (1.0 - torch.exp(-score)).clamp(1e-06, 1.0 - 1e-06)
        return (score, evidence, contributions)

    @staticmethod
    def existential_rule_score(rule_truths: torch.Tensor, rule_confidence_logits: torch.Tensor, temperature: float=0.2, disabled_rule_index: Optional[int]=None, active_rule_mask: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:

        temperature = float(max(temperature, 0.001))
        eps = 1e-06
        if rule_truths.ndim != 2:
            raise ValueError(f'rule_truths must have shape [batch_size, n_rules], received {tuple(rule_truths.shape)}')
        n_rules = int(rule_truths.shape[1])
        if rule_confidence_logits.numel() != n_rules:
            raise ValueError(f'rule_confidence_logits must contain one value per rule: expected {n_rules}, received {rule_confidence_logits.numel()}')
        if active_rule_mask is None:
            active_mask = torch.ones(n_rules, device=rule_truths.device, dtype=torch.bool)
        else:
            if active_rule_mask.numel() != n_rules:
                raise ValueError(f'active_rule_mask must contain one value per rule: expected {n_rules}, received {active_rule_mask.numel()}')
            active_mask = active_rule_mask.to(device=rule_truths.device, dtype=torch.bool).clone()
        if disabled_rule_index is not None:
            disabled_rule_index = int(disabled_rule_index)
            if disabled_rule_index < 0 or disabled_rule_index >= n_rules:
                raise IndexError(f'disabled_rule_index={disabled_rule_index} is outside the valid range [0, {n_rules - 1}]')
            active_mask[disabled_rule_index] = False
        if not bool(torch.any(active_mask)):
            zero_score = rule_truths.new_zeros(rule_truths.shape[0])
            zero_contributions = torch.zeros_like(rule_truths)
            return (zero_score, zero_score.clone(), zero_contributions)
        confidence = torch.sigmoid(rule_confidence_logits).to(device=rule_truths.device, dtype=rule_truths.dtype)
        support_probability = rule_truths.clamp(eps, 1.0) * confidence.clamp(eps, 1.0).unsqueeze(0)
        log_support_terms = torch.log(support_probability.clamp_min(eps))
        log_support_terms = log_support_terms.masked_fill(~active_mask.unsqueeze(0), float('-inf'))
        active_count = active_mask.sum().to(dtype=rule_truths.dtype)
        normalized_log_support = temperature * (torch.logsumexp(log_support_terms / temperature, dim=1) - torch.log(active_count))
        evidence = torch.exp(normalized_log_support).clamp(min=eps, max=1.0 - eps)
        attention = torch.softmax(log_support_terms / temperature, dim=1)
        contributions = attention * support_probability * active_mask.to(dtype=rule_truths.dtype).unsqueeze(0)
        return (normalized_log_support, evidence, contributions)

    def apply_rule_exceptions(self, positive_rule_truths: torch.Tensor, negative_rule_truths: torch.Tensor, disabled_pos_rule: Optional[int]=None, disabled_neg_rule: Optional[int]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        device = positive_rule_truths.device
        dtype = positive_rule_truths.dtype
        pos_active = self.positive_rule_active_mask.to(device=device, dtype=dtype).clone()
        neg_active = self.negative_rule_active_mask.to(device=device, dtype=dtype).clone()
        if disabled_pos_rule is not None:
            pos_active[int(disabled_pos_rule)] = 0.0
        if disabled_neg_rule is not None:
            neg_active[int(disabled_neg_rule)] = 0.0
        pos_base = positive_rule_truths * pos_active.unsqueeze(0)
        neg_base = negative_rule_truths * neg_active.unsqueeze(0)
        if not self.enable_rule_exceptions:
            pos_survival = torch.ones_like(pos_base)
            neg_survival = torch.ones_like(neg_base)
            empty_pos_block = torch.zeros(self.n_pos_rules, self.n_neg_rules, device=device, dtype=dtype)
            empty_neg_block = torch.zeros(self.n_neg_rules, self.n_pos_rules, device=device, dtype=dtype)
            return (pos_base, neg_base, pos_survival, neg_survival, empty_pos_block, empty_neg_block)
        pos_block_strength = torch.sigmoid(self.positive_blocked_by_negative_logits).to(dtype=dtype)
        pos_block_strength = pos_block_strength * pos_active.unsqueeze(1) * neg_active.unsqueeze(0)
        pos_survival = torch.prod((1.0 - pos_block_strength.unsqueeze(0) * neg_base.unsqueeze(1)).clamp(1e-06, 1.0), dim=2)
        neg_block_strength = torch.sigmoid(self.negative_blocked_by_positive_logits).to(dtype=dtype)
        neg_block_strength = neg_block_strength * neg_active.unsqueeze(1) * pos_active.unsqueeze(0)
        neg_survival = torch.prod((1.0 - neg_block_strength.unsqueeze(0) * pos_base.unsqueeze(1)).clamp(1e-06, 1.0), dim=2)
        positive_effective = (pos_base * pos_survival).clamp(1e-06, 1.0 - 1e-06)
        negative_effective = (neg_base * neg_survival).clamp(1e-06, 1.0 - 1e-06)
        return (positive_effective, negative_effective, pos_survival, neg_survival, pos_block_strength, neg_block_strength)

    def apply_training_rule_dropout(self, positive_rule_truths: torch.Tensor, negative_rule_truths: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:

        p = float(getattr(self, 'symbolic_rule_dropout', 0.0))
        if not self.training or p <= 0.0:
            return (positive_rule_truths, negative_rule_truths)
        keep_probability = max(1.0 - p, 0.001)
        pos_mask = torch.bernoulli(torch.full_like(positive_rule_truths, keep_probability)) / keep_probability
        neg_mask = torch.bernoulli(torch.full_like(negative_rule_truths, keep_probability)) / keep_probability
        positive_dropped = (positive_rule_truths * pos_mask).clamp(1e-06, 1.0 - 1e-06)
        negative_dropped = (negative_rule_truths * neg_mask).clamp(1e-06, 1.0 - 1e-06)
        return (positive_dropped, negative_dropped)

    def pairwise_rule_interaction_score(self, positive_rule_truths: torch.Tensor, negative_rule_truths: torch.Tensor, disabled_pos_rule: Optional[int]=None, disabled_neg_rule: Optional[int]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        device = positive_rule_truths.device
        dtype = positive_rule_truths.dtype
        pos_active = self.positive_rule_active_mask.to(device=device, dtype=dtype).clone()
        neg_active = self.negative_rule_active_mask.to(device=device, dtype=dtype).clone()
        if disabled_pos_rule is not None:
            pos_active[int(disabled_pos_rule)] = 0.0
        if disabled_neg_rule is not None:
            neg_active[int(disabled_neg_rule)] = 0.0
        if not self.enable_pairwise_rule_interactions:
            interactions = torch.zeros(positive_rule_truths.shape[0], self.n_pos_rules, self.n_neg_rules, device=device, dtype=dtype)
            gate = torch.zeros(self.n_pos_rules, self.n_neg_rules, device=device, dtype=dtype)
            signed_weight = torch.zeros_like(gate)
            score = torch.zeros(positive_rule_truths.shape[0], device=device, dtype=dtype)
            return (score, interactions, gate, signed_weight)
        gate = torch.sigmoid(self.rule_interaction_gate_logits).to(dtype=dtype)
        gate = gate * pos_active.unsqueeze(1) * neg_active.unsqueeze(0)
        signed_weight = torch.tanh(self.rule_interaction_weight_raw).to(dtype=dtype)
        interactions = positive_rule_truths.unsqueeze(2) * negative_rule_truths.unsqueeze(1) * gate.unsqueeze(0) * signed_weight.unsqueeze(0)
        normalizer = math.sqrt(max(float(self.n_pos_rules * self.n_neg_rules), 1.0))
        interactions = interactions / normalizer
        score = interactions.sum(dim=(1, 2))
        return (score, interactions, gate, signed_weight)

    def meta_rule_group_contribution(self, rule_truths: torch.Tensor, assignment_logits: torch.Tensor, gate_logits: torch.Tensor, weight_raw: torch.Tensor, active_rule_mask: torch.Tensor, disabled_rule_index: Optional[int]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        device = rule_truths.device
        dtype = rule_truths.dtype
        n_groups = int(weight_raw.numel())
        if not self.enable_meta_rule_groups or n_groups <= 0:
            empty_group_truth = torch.zeros(rule_truths.shape[0], n_groups, device=device, dtype=dtype)
            empty_contrib = torch.zeros_like(empty_group_truth)
            empty_gate = torch.zeros(n_groups, device=device, dtype=dtype)
            empty_weight = torch.zeros(n_groups, device=device, dtype=dtype)
            empty_assignment = torch.zeros(rule_truths.shape[1], n_groups, device=device, dtype=dtype)
            score = torch.zeros(rule_truths.shape[0], device=device, dtype=dtype)
            return (score, empty_contrib, empty_group_truth, empty_gate, empty_weight, empty_assignment)
        active = active_rule_mask.to(device=device, dtype=dtype).clone()
        if disabled_rule_index is not None:
            active[int(disabled_rule_index)] = 0.0
        assignment = torch.sigmoid(assignment_logits).to(dtype=dtype) * active.unsqueeze(1)
        assigned_truth = (assignment.unsqueeze(0) * rule_truths.unsqueeze(2)).clamp(1e-06, 1.0 - 1e-06)
        group_truth = 1.0 - torch.prod(1.0 - assigned_truth, dim=1)
        group_truth = group_truth.clamp(1e-06, 1.0 - 1e-06)
        gate = torch.sigmoid(gate_logits).to(dtype=dtype)
        weight = F.softplus(weight_raw).to(dtype=dtype)
        contributions = group_truth * gate.unsqueeze(0) * weight.unsqueeze(0)
        score = contributions.sum(dim=1)
        return (score, contributions, group_truth, gate, weight, assignment)

    @staticmethod
    def direct_rule_contribution(rule_truths: torch.Tensor, rule_gate_logits: torch.Tensor, rule_confidence_logits: torch.Tensor, rule_weight_raw: torch.Tensor, disabled_rule_index: Optional[int]=None, active_rule_mask: Optional[torch.Tensor]=None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:

        rule_gate = torch.sigmoid(rule_gate_logits)
        rule_confidence = torch.sigmoid(rule_confidence_logits)
        rule_weight = F.softplus(rule_weight_raw)
        if active_rule_mask is not None:
            rule_gate = rule_gate * active_rule_mask.to(device=rule_gate.device, dtype=rule_gate.dtype)
        if disabled_rule_index is not None:
            rule_gate = rule_gate.clone()
            rule_gate[disabled_rule_index] = 0.0
        contributions = rule_truths * rule_gate.unsqueeze(0) * rule_confidence.unsqueeze(0) * rule_weight.unsqueeze(0)
        score = torch.sum(contributions, dim=1)
        return (score, contributions, rule_gate, rule_confidence, rule_weight)

    @staticmethod
    def fuzzy_or(rule_truths: torch.Tensor, rule_confidence_logits: torch.Tensor, disabled_rule_index: Optional[int]=None, active_rule_mask: Optional[torch.Tensor]=None) -> torch.Tensor:

        confidence = torch.sigmoid(rule_confidence_logits).unsqueeze(0)
        if active_rule_mask is not None:
            confidence = confidence * active_rule_mask.to(device=confidence.device, dtype=confidence.dtype).unsqueeze(0)
        if disabled_rule_index is not None:
            confidence = confidence.clone()
            confidence[:, disabled_rule_index] = 0.0
        active_rule_truths = confidence * rule_truths
        active_rule_truths = active_rule_truths.clamp(1e-06, 1.0 - 1e-06)
        evidence = 1.0 - torch.prod(1.0 - active_rule_truths, dim=1)
        return evidence.clamp(1e-06, 1.0 - 1e-06)

    def forward_from_predicates(self, predicates: torch.Tensor, disabled_rule: Optional[Tuple[str, int]]=None) -> Dict[str, torch.Tensor]:
        literals = self.make_literals(predicates)
        positive_rule_truths = self.fuzzy_and(literals=literals, rule_selection_logits=self.pos_rule_selection_logits)
        negative_rule_truths = self.fuzzy_and(literals=literals, rule_selection_logits=self.neg_rule_selection_logits)
        disabled_pos_rule = None
        disabled_neg_rule = None
        if disabled_rule is not None:
            rule_kind, rule_index = disabled_rule
            if rule_kind == 'positive':
                disabled_pos_rule = rule_index
            elif rule_kind == 'negative':
                disabled_neg_rule = rule_index
            else:
                raise ValueError(f'Unknown rule kind: {rule_kind}')
        positive_effective_rule_truths, negative_effective_rule_truths, positive_exception_survival, negative_exception_survival, positive_blocked_by_negative_strength, negative_blocked_by_positive_strength = self.apply_rule_exceptions(positive_rule_truths=positive_rule_truths, negative_rule_truths=negative_rule_truths, disabled_pos_rule=disabled_pos_rule, disabled_neg_rule=disabled_neg_rule)
        positive_effective_rule_truths, negative_effective_rule_truths = self.apply_training_rule_dropout(positive_rule_truths=positive_effective_rule_truths, negative_rule_truths=negative_effective_rule_truths)
        positive_evidence = self.fuzzy_or(rule_truths=positive_effective_rule_truths, rule_confidence_logits=self.pos_rule_confidence_logits, disabled_rule_index=disabled_pos_rule, active_rule_mask=self.positive_rule_active_mask)
        negative_evidence = self.fuzzy_or(rule_truths=negative_effective_rule_truths, rule_confidence_logits=self.neg_rule_confidence_logits, disabled_rule_index=disabled_neg_rule, active_rule_mask=self.negative_rule_active_mask)
        positive_rule_score, positive_residual_evidence, positive_rule_contributions = self.symbolic_rule_score(rule_truths=positive_effective_rule_truths, rule_confidence_logits=self.pos_rule_confidence_logits, disabled_rule_index=disabled_pos_rule, active_rule_mask=self.positive_rule_active_mask)
        negative_rule_score, negative_residual_evidence, negative_rule_contributions = self.symbolic_rule_score(rule_truths=negative_effective_rule_truths, rule_confidence_logits=self.neg_rule_confidence_logits, disabled_rule_index=disabled_neg_rule, active_rule_mask=self.negative_rule_active_mask)
        positive_existential_log_support, positive_existential_evidence, positive_existential_contributions = self.existential_rule_score(rule_truths=positive_effective_rule_truths, rule_confidence_logits=self.pos_rule_confidence_logits, temperature=self.existential_rule_temperature, disabled_rule_index=disabled_pos_rule, active_rule_mask=self.positive_rule_active_mask)
        negative_existential_log_support, negative_existential_evidence, negative_existential_contributions = self.existential_rule_score(rule_truths=negative_effective_rule_truths, rule_confidence_logits=self.neg_rule_confidence_logits, temperature=self.existential_rule_temperature, disabled_rule_index=disabled_neg_rule, active_rule_mask=self.negative_rule_active_mask)
        positive_symbolic_logit, positive_rule_logit_contributions, positive_rule_gates, positive_direct_rule_confidences, positive_rule_weights = self.direct_rule_contribution(rule_truths=positive_effective_rule_truths, rule_gate_logits=self.pos_rule_gate_logits, rule_confidence_logits=self.pos_rule_confidence_logits, rule_weight_raw=self.pos_rule_weight_raw, disabled_rule_index=disabled_pos_rule, active_rule_mask=self.positive_rule_active_mask)
        negative_symbolic_logit, negative_rule_logit_contributions, negative_rule_gates, negative_direct_rule_confidences, negative_rule_weights = self.direct_rule_contribution(rule_truths=negative_effective_rule_truths, rule_gate_logits=self.neg_rule_gate_logits, rule_confidence_logits=self.neg_rule_confidence_logits, rule_weight_raw=self.neg_rule_weight_raw, disabled_rule_index=disabled_neg_rule, active_rule_mask=self.negative_rule_active_mask)
        pairwise_interaction_logit, pairwise_rule_interaction_contributions, pairwise_rule_interaction_gates, pairwise_rule_interaction_signed_weights = self.pairwise_rule_interaction_score(positive_rule_truths=positive_effective_rule_truths, negative_rule_truths=negative_effective_rule_truths, disabled_pos_rule=disabled_pos_rule, disabled_neg_rule=disabled_neg_rule)
        positive_meta_symbolic_logit, positive_meta_rule_logit_contributions, positive_meta_rule_truths, positive_meta_rule_gates, positive_meta_rule_weights, positive_meta_rule_assignments = self.meta_rule_group_contribution(rule_truths=positive_effective_rule_truths, assignment_logits=self.pos_meta_assignment_logits, gate_logits=self.pos_meta_gate_logits, weight_raw=self.pos_meta_weight_raw, active_rule_mask=self.positive_rule_active_mask, disabled_rule_index=disabled_pos_rule)
        negative_meta_symbolic_logit, negative_meta_rule_logit_contributions, negative_meta_rule_truths, negative_meta_rule_gates, negative_meta_rule_weights, negative_meta_rule_assignments = self.meta_rule_group_contribution(rule_truths=negative_effective_rule_truths, assignment_logits=self.neg_meta_assignment_logits, gate_logits=self.neg_meta_gate_logits, weight_raw=self.neg_meta_weight_raw, active_rule_mask=self.negative_rule_active_mask, disabled_rule_index=disabled_neg_rule)
        alpha_pos = F.softplus(self.alpha_pos_raw)
        alpha_neg = F.softplus(self.alpha_neg_raw)
        residual_pos_scale = F.softplus(self.residual_pos_scale_raw)
        residual_neg_scale = F.softplus(self.residual_neg_scale_raw)
        existential_pos_scale = F.softplus(self.existential_pos_scale_raw)
        existential_neg_scale = F.softplus(self.existential_neg_scale_raw)
        positive_main_logit = alpha_pos * positive_evidence
        negative_main_logit = alpha_neg * negative_evidence
        if self.enable_residual_rule_proof:
            positive_residual_logit = residual_pos_scale * positive_rule_score
            negative_residual_logit = residual_neg_scale * negative_rule_score
        else:
            positive_residual_logit = torch.zeros_like(positive_main_logit)
            negative_residual_logit = torch.zeros_like(negative_main_logit)
        if self.enable_existential_rule_proof:
            positive_existential_logit = existential_pos_scale * positive_existential_log_support
            negative_existential_logit = existential_neg_scale * negative_existential_log_support
        else:
            positive_existential_logit = torch.zeros_like(positive_main_logit)
            negative_existential_logit = torch.zeros_like(negative_main_logit)
        symbolic_margin_from_rules = positive_symbolic_logit - negative_symbolic_logit + pairwise_interaction_logit + positive_meta_symbolic_logit - negative_meta_symbolic_logit
        symbolic_proof_margin_logit = positive_residual_logit - negative_residual_logit + positive_existential_logit - negative_existential_logit
        logit = self.bias + symbolic_margin_from_rules + symbolic_proof_margin_logit
        probability = torch.sigmoid(logit)
        return {'logit': logit, 'probability': probability, 'predicates': predicates, 'literals': literals, 'positive_rule_truths': positive_rule_truths, 'negative_rule_truths': negative_rule_truths, 'positive_effective_rule_truths': positive_effective_rule_truths, 'negative_effective_rule_truths': negative_effective_rule_truths, 'positive_exception_survival': positive_exception_survival, 'negative_exception_survival': negative_exception_survival, 'positive_blocked_by_negative_strength': positive_blocked_by_negative_strength, 'negative_blocked_by_positive_strength': negative_blocked_by_positive_strength, 'positive_evidence': positive_evidence, 'negative_evidence': negative_evidence, 'positive_residual_evidence': positive_residual_evidence, 'negative_residual_evidence': negative_residual_evidence, 'positive_rule_score': positive_rule_score, 'negative_rule_score': negative_rule_score, 'positive_rule_contributions': positive_rule_contributions, 'negative_rule_contributions': negative_rule_contributions, 'positive_existential_log_support': positive_existential_log_support, 'negative_existential_log_support': negative_existential_log_support, 'positive_existential_evidence': positive_existential_evidence, 'negative_existential_evidence': negative_existential_evidence, 'positive_existential_contributions': positive_existential_contributions, 'negative_existential_contributions': negative_existential_contributions, 'positive_main_logit': positive_main_logit, 'negative_main_logit': negative_main_logit, 'positive_residual_logit': positive_residual_logit, 'negative_residual_logit': negative_residual_logit, 'positive_existential_logit': positive_existential_logit, 'negative_existential_logit': negative_existential_logit, 'positive_symbolic_logit': positive_symbolic_logit, 'negative_symbolic_logit': negative_symbolic_logit, 'positive_rule_logit_contributions': positive_rule_logit_contributions, 'negative_rule_logit_contributions': negative_rule_logit_contributions, 'pairwise_interaction_logit': pairwise_interaction_logit, 'pairwise_rule_interaction_contributions': pairwise_rule_interaction_contributions, 'pairwise_rule_interaction_gates': pairwise_rule_interaction_gates, 'pairwise_rule_interaction_signed_weights': pairwise_rule_interaction_signed_weights, 'positive_meta_symbolic_logit': positive_meta_symbolic_logit, 'negative_meta_symbolic_logit': negative_meta_symbolic_logit, 'positive_meta_rule_logit_contributions': positive_meta_rule_logit_contributions, 'negative_meta_rule_logit_contributions': negative_meta_rule_logit_contributions, 'positive_meta_rule_truths': positive_meta_rule_truths, 'negative_meta_rule_truths': negative_meta_rule_truths, 'positive_meta_rule_gates': positive_meta_rule_gates, 'negative_meta_rule_gates': negative_meta_rule_gates, 'positive_meta_rule_weights': positive_meta_rule_weights, 'negative_meta_rule_weights': negative_meta_rule_weights, 'positive_meta_rule_assignments': positive_meta_rule_assignments, 'negative_meta_rule_assignments': negative_meta_rule_assignments, 'positive_direct_rule_score': positive_symbolic_logit, 'negative_direct_rule_score': negative_symbolic_logit, 'positive_direct_rule_contributions': positive_rule_logit_contributions, 'negative_direct_rule_contributions': negative_rule_logit_contributions, 'positive_rule_gates': positive_rule_gates, 'negative_rule_gates': negative_rule_gates, 'positive_direct_rule_confidences': positive_direct_rule_confidences, 'negative_direct_rule_confidences': negative_direct_rule_confidences, 'positive_rule_weights': positive_rule_weights, 'negative_rule_weights': negative_rule_weights, 'symbolic_margin_from_rules': symbolic_margin_from_rules, 'symbolic_proof_margin_logit': symbolic_proof_margin_logit, 'learned_fuzzy_and_beta': -(F.softplus(self.fuzzy_and_beta_raw) + 0.001), 'alpha_pos': alpha_pos, 'alpha_neg': alpha_neg, 'residual_pos_scale': residual_pos_scale, 'residual_neg_scale': residual_neg_scale, 'existential_pos_scale': existential_pos_scale, 'existential_neg_scale': existential_neg_scale, 'positive_rule_active_mask': self.positive_rule_active_mask, 'negative_rule_active_mask': self.negative_rule_active_mask}

    def forward(self, embeddings: torch.Tensor, disabled_rule: Optional[Tuple[str, int]]=None, disabled_predicate: Optional[int]=None, predicate_mask_value: float=0.0) -> Dict[str, torch.Tensor]:
        predicates = self.compute_predicates(embeddings)
        if disabled_predicate is not None:
            predicates = predicates.clone()
            predicates[:, int(disabled_predicate)] = float(predicate_mask_value)
        return self.forward_from_predicates(predicates=predicates, disabled_rule=disabled_rule)

    def compute_token_predicates(self, token_embeddings: torch.Tensor, residue_mask: Optional[torch.Tensor]=None) -> torch.Tensor:

        batch_size, n_residues, input_dim = token_embeddings.shape
        flat_tokens = token_embeddings.reshape(batch_size * n_residues, input_dim)
        flat_latent = self.adapter(flat_tokens)
        token_latent = flat_latent.reshape(batch_size, n_residues, self.latent_dim)
        token_predicates = self.compute_predicates_from_latent(token_latent.reshape(batch_size * n_residues, self.latent_dim)).reshape(batch_size, n_residues, self.n_predicates)
        if residue_mask is not None:
            mask = residue_mask.to(device=token_predicates.device, dtype=token_predicates.dtype)
            token_predicates = token_predicates * mask.unsqueeze(-1)
        return token_predicates.clamp(1e-06, 1.0 - 1e-06)

    def forward_from_token_embeddings(self, token_embeddings: torch.Tensor, residue_mask: Optional[torch.Tensor]=None, suppressed_predicate_index: Optional[int]=None, suppression_strength: float=1.0, disabled_rule: Optional[Tuple[str, int]]=None) -> Dict[str, torch.Tensor]:

        batch_size, n_residues, input_dim = token_embeddings.shape
        flat_tokens = token_embeddings.reshape(batch_size * n_residues, input_dim)
        flat_latent = self.adapter(flat_tokens)
        token_latent = flat_latent.reshape(batch_size, n_residues, self.latent_dim)
        if suppressed_predicate_index is not None:
            predicate_index = int(suppressed_predicate_index)
            if predicate_index < 0 or predicate_index >= self.n_predicates:
                raise ValueError(f'suppressed_predicate_index out of range: {predicate_index}')
            direction = F.normalize(self.prototype_vectors[predicate_index], p=2, dim=0)
            projection = torch.sum(token_latent * direction.view(1, 1, -1), dim=-1, keepdim=True)
            token_latent = token_latent - float(suppression_strength) * projection * direction.view(1, 1, -1)
        if residue_mask is None:
            sequence_latent = token_latent.mean(dim=1)
        else:
            mask = residue_mask.to(device=token_latent.device, dtype=token_latent.dtype)
            denominator = mask.sum(dim=1, keepdim=True).clamp_min(1.0)
            sequence_latent = (token_latent * mask.unsqueeze(-1)).sum(dim=1) / denominator
        predicates = self.compute_predicates_from_latent(sequence_latent)
        return self.forward_from_predicates(predicates=predicates, disabled_rule=disabled_rule)

    def logical_regularization_loss(self, outputs: Dict[str, torch.Tensor], labels: torch.Tensor, sample_weights: Optional[torch.Tensor]=None) -> Dict[str, torch.Tensor]:

        positive_evidence = outputs['positive_evidence']
        negative_evidence = outputs['negative_evidence']
        labels = labels.float()
        positive_evidence_loss_values = F.binary_cross_entropy(positive_evidence, labels, reduction='none')
        negative_evidence_loss_values = F.binary_cross_entropy(negative_evidence, 1.0 - labels, reduction='none')
        positive_evidence_loss = weighted_mean_tensor(positive_evidence_loss_values, sample_weights=sample_weights)
        negative_evidence_loss = weighted_mean_tensor(negative_evidence_loss_values, sample_weights=sample_weights)
        contradiction_loss_values = positive_evidence * negative_evidence
        contradiction_loss = weighted_mean_tensor(contradiction_loss_values, sample_weights=sample_weights)
        rule_score_margin = outputs['positive_rule_score'] - outputs['negative_rule_score']
        residual_rule_proof_loss_values = F.binary_cross_entropy_with_logits(rule_score_margin, labels, reduction='none')
        residual_rule_proof_loss = weighted_mean_tensor(residual_rule_proof_loss_values, sample_weights=sample_weights)
        existential_margin = outputs['positive_existential_log_support'] - outputs['negative_existential_log_support']
        existential_rule_proof_loss_values = F.binary_cross_entropy_with_logits(existential_margin, labels, reduction='none')
        existential_rule_proof_loss = weighted_mean_tensor(existential_rule_proof_loss_values, sample_weights=sample_weights)
        predicates = outputs['predicates']
        positive_predicates = predicates[:, :self.n_pos_predicates]
        negative_predicates = predicates[:, self.n_pos_predicates:]
        positive_predicate_evidence = (1.0 - torch.prod(1.0 - positive_predicates.clamp(1e-06, 1.0 - 1e-06), dim=1)).clamp(1e-06, 1.0 - 1e-06)
        negative_predicate_evidence = (1.0 - torch.prod(1.0 - negative_predicates.clamp(1e-06, 1.0 - 1e-06), dim=1)).clamp(1e-06, 1.0 - 1e-06)
        positive_predicate_loss = weighted_mean_tensor(F.binary_cross_entropy(positive_predicate_evidence, labels, reduction='none'), sample_weights=sample_weights)
        negative_predicate_loss = weighted_mean_tensor(F.binary_cross_entropy(negative_predicate_evidence, 1.0 - labels, reduction='none'), sample_weights=sample_weights)
        predicate_group_loss = positive_predicate_loss + negative_predicate_loss
        predicate_contradiction_loss = weighted_mean_tensor(positive_predicate_evidence * negative_predicate_evidence, sample_weights=sample_weights)

        def _predicate_diversity(preds: torch.Tensor) -> torch.Tensor:
            if preds.shape[1] <= 1 or preds.shape[0] <= 1:
                return preds.new_tensor(0.0)
            centered = preds - preds.mean(dim=0, keepdim=True)
            normalized = F.normalize(centered.T, p=2, dim=1, eps=1e-06)
            similarity = normalized @ normalized.T
            eye = torch.eye(similarity.shape[0], device=similarity.device, dtype=similarity.dtype)
            off_diag = similarity * (1.0 - eye)
            return off_diag.pow(2).sum() / max(preds.shape[1] * (preds.shape[1] - 1), 1)
        predicate_diversity_loss = _predicate_diversity(positive_predicates) + _predicate_diversity(negative_predicates)

        def _rule_diversity(rule_truths: torch.Tensor) -> torch.Tensor:
            if rule_truths.shape[1] <= 1 or rule_truths.shape[0] <= 1:
                return rule_truths.new_tensor(0.0)
            centered = rule_truths - rule_truths.mean(dim=0, keepdim=True)
            normalized = F.normalize(centered.T, p=2, dim=1, eps=1e-06)
            similarity = normalized @ normalized.T
            eye = torch.eye(similarity.shape[0], device=similarity.device, dtype=similarity.dtype)
            off_diag = similarity * (1.0 - eye)
            return off_diag.pow(2).sum() / max(rule_truths.shape[1] * (rule_truths.shape[1] - 1), 1)
        rule_diversity_loss = _rule_diversity(outputs['positive_rule_truths']) + _rule_diversity(outputs['negative_rule_truths'])
        pos_selection = torch.sigmoid(self.pos_rule_selection_logits)
        neg_selection = torch.sigmoid(self.neg_rule_selection_logits)
        selection_sparsity_loss = pos_selection.mean() + neg_selection.mean()
        pos_confidence = torch.sigmoid(self.pos_rule_confidence_logits)
        neg_confidence = torch.sigmoid(self.neg_rule_confidence_logits)
        confidence_sparsity_loss = pos_confidence.mean() + neg_confidence.mean()
        binarization_loss = (pos_selection * (1.0 - pos_selection)).mean() + (neg_selection * (1.0 - neg_selection)).mean()
        if self.enable_rule_exceptions:
            exception_sparsity_loss = torch.sigmoid(self.positive_blocked_by_negative_logits).mean() + torch.sigmoid(self.negative_blocked_by_positive_logits).mean()
        else:
            exception_sparsity_loss = outputs['logit'].new_tensor(0.0)
        if self.enable_pairwise_rule_interactions:
            interaction_gate = torch.sigmoid(self.rule_interaction_gate_logits)
            interaction_sparsity_loss = interaction_gate.mean() + (interaction_gate * torch.tanh(self.rule_interaction_weight_raw).abs()).mean()
        else:
            interaction_sparsity_loss = outputs['logit'].new_tensor(0.0)
        if self.enable_meta_rule_groups and self.n_meta_rule_groups > 0:
            meta_rule_sparsity_loss = torch.sigmoid(self.pos_meta_assignment_logits).mean() + torch.sigmoid(self.neg_meta_assignment_logits).mean() + torch.sigmoid(self.pos_meta_gate_logits).mean() + torch.sigmoid(self.neg_meta_gate_logits).mean()
        else:
            meta_rule_sparsity_loss = outputs['logit'].new_tensor(0.0)
        learned_beta = -(F.softplus(self.fuzzy_and_beta_raw) + 0.001)
        tnorm_regularization_loss = (learned_beta + 4.0).pow(2)
        logit_l2_loss = outputs['logit'].pow(2).mean()
        pos_capacity = torch.sigmoid(self.pos_rule_gate_logits) * torch.sigmoid(self.pos_rule_confidence_logits) * F.softplus(self.pos_rule_weight_raw) * self.positive_rule_active_mask.to(device=outputs['logit'].device, dtype=outputs['logit'].dtype)
        neg_capacity = torch.sigmoid(self.neg_rule_gate_logits) * torch.sigmoid(self.neg_rule_confidence_logits) * F.softplus(self.neg_rule_weight_raw) * self.negative_rule_active_mask.to(device=outputs['logit'].device, dtype=outputs['logit'].dtype)
        rule_polarity_balance_loss = (pos_capacity.mean() - neg_capacity.mean()).pow(2)
        predicate_residual_loss = F.softplus(self.predicate_residual_scale_raw).pow(2)
        predicate_mean = predicates.mean(dim=0)
        predicate_usage_loss = F.relu(0.03 - predicate_mean).pow(2).mean() + F.relu(predicate_mean - 0.97).pow(2).mean()
        positive_rule_coverage = outputs['positive_rule_truths'].mean(dim=0)
        negative_rule_coverage = outputs['negative_rule_truths'].mean(dim=0)
        rule_coverage_loss = F.relu(0.04 - positive_rule_coverage).pow(2).mean() + F.relu(0.04 - negative_rule_coverage).pow(2).mean()
        faithfulness_loss = outputs['logit'].new_tensor(0.0)
        return {'positive_evidence_loss': positive_evidence_loss, 'negative_evidence_loss': negative_evidence_loss, 'contradiction_loss': contradiction_loss, 'residual_rule_proof_loss': residual_rule_proof_loss, 'existential_rule_proof_loss': existential_rule_proof_loss, 'predicate_group_loss': predicate_group_loss, 'predicate_contradiction_loss': predicate_contradiction_loss, 'predicate_diversity_loss': predicate_diversity_loss, 'rule_diversity_loss': rule_diversity_loss, 'selection_sparsity_loss': selection_sparsity_loss, 'confidence_sparsity_loss': confidence_sparsity_loss, 'binarization_loss': binarization_loss, 'exception_sparsity_loss': exception_sparsity_loss, 'interaction_sparsity_loss': interaction_sparsity_loss, 'meta_rule_sparsity_loss': meta_rule_sparsity_loss, 'tnorm_regularization_loss': tnorm_regularization_loss, 'logit_l2_loss': logit_l2_loss, 'rule_polarity_balance_loss': rule_polarity_balance_loss, 'predicate_residual_loss': predicate_residual_loss, 'predicate_usage_loss': predicate_usage_loss, 'rule_coverage_loss': rule_coverage_loss, 'faithfulness_loss': faithfulness_loss}
