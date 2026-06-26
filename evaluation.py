

from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from torch.utils.data import DataLoader

from .data import EmbeddingDataset
from .model import RulePepModel
from .utils import set_seed

def find_best_validation_threshold(y_true: np.ndarray, y_prob: np.ndarray, min_threshold: float=0.25, max_threshold: float=0.75, min_recall: float=0.65, min_specificity: float=0.7, stability_band: float=0.01, recall_priority: float=0.12) -> float:

    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    min_threshold = float(min(min_threshold, max_threshold))
    max_threshold = float(max(min_threshold, max_threshold))
    thresholds = np.linspace(min_threshold, max_threshold, 201)
    best_threshold = 0.5
    best_score = -1000000000.0
    fallback_threshold = 0.5
    fallback_score = -1000000000.0
    accepted_candidates = []
    fallback_candidates = []
    for threshold in thresholds:
        metrics = compute_metrics(y_true=y_true, y_prob=y_prob, threshold=float(threshold))
        acc = metrics['accuracy']
        mcc = metrics['mcc']
        f1 = metrics['f1']
        bal = metrics['balanced_accuracy']
        recall = metrics['recall_positive']
        specificity = metrics['specificity_recall_negative']
        score = 0.38 * acc + 0.32 * max(mcc, -1.0) + 0.2 * bal + 0.1 * f1
        fallback_candidates.append((float(score), float(threshold), float(recall), float(specificity), float(acc)))
        if score > fallback_score:
            fallback_score = score
            fallback_threshold = float(threshold)
        if recall < min_recall or specificity < min_specificity:
            continue
        accepted_candidates.append((float(score), float(threshold), float(recall), float(specificity), float(acc)))
        if score > best_score:
            best_score = score
            best_threshold = float(threshold)
    candidates = accepted_candidates if accepted_candidates else fallback_candidates
    if not candidates:
        return 0.5
    top_score = max((item[0] for item in candidates))
    band = max(float(stability_band), 0.0)
    near_best = [item for item in candidates if item[0] >= top_score - band]
    recall_priority = float(max(recall_priority, 0.0))
    near_best.sort(key=lambda item: (min(item[2], item[3]), recall_priority * item[2] + (1.0 - recall_priority) * min(item[2], item[3]), item[4], -item[1], -abs(item[1] - 0.5)), reverse=True)
    return float(near_best[0][1])

def find_best_threshold_by_mcc(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    return find_best_validation_threshold(y_true=y_true, y_prob=y_prob)

def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float) -> Dict[str, float]:
    y_true = np.asarray(y_true).astype(int)
    y_prob = np.asarray(y_prob, dtype=np.float64).reshape(-1)
    y_pred = (y_prob >= threshold).astype(int)
    metrics = {}
    try:
        metrics['roc_auc'] = float(roc_auc_score(y_true, y_prob))
    except ValueError:
        metrics['roc_auc'] = float('nan')
    try:
        metrics['average_precision'] = float(average_precision_score(y_true, y_prob))
    except ValueError:
        metrics['average_precision'] = float('nan')
    metrics['accuracy'] = float(accuracy_score(y_true, y_pred))
    metrics['precision'] = float(precision_score(y_true, y_pred, pos_label=1, zero_division=0))
    metrics['recall'] = float(recall_score(y_true, y_pred, pos_label=1, zero_division=0))
    metrics['f1'] = float(f1_score(y_true, y_pred, pos_label=1, zero_division=0))
    metrics['precision_positive'] = metrics['precision']
    metrics['recall_positive'] = metrics['recall']
    metrics['f1_positive'] = metrics['f1']
    metrics['precision_negative'] = float(precision_score(y_true, y_pred, pos_label=0, zero_division=0))
    metrics['recall_negative'] = float(recall_score(y_true, y_pred, pos_label=0, zero_division=0))
    metrics['f1_negative'] = float(f1_score(y_true, y_pred, pos_label=0, zero_division=0))
    metrics['macro_precision'] = float(precision_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['macro_recall'] = float(recall_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['macro_f1'] = float(f1_score(y_true, y_pred, average='macro', zero_division=0))
    metrics['mcc'] = float(matthews_corrcoef(y_true, y_pred))
    metrics['balanced_accuracy'] = float(balanced_accuracy_score(y_true, y_pred))
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    metrics['true_negatives'] = int(tn)
    metrics['false_positives'] = int(fp)
    metrics['false_negatives'] = int(fn)
    metrics['true_positives'] = int(tp)
    metrics['sensitivity_recall_positive'] = float(tp / max(tp + fn, 1))
    metrics['specificity_recall_negative'] = float(tn / max(tn + fp, 1))
    metrics['threshold'] = float(threshold)
    return metrics

@torch.no_grad()
def predict_probabilities(model: RulePepModel, embeddings: np.ndarray, batch_size: int, device: torch.device, disabled_rule: Optional[Tuple[str, int]]=None) -> np.ndarray:

    model.eval()
    dummy_labels = np.zeros(len(embeddings), dtype=np.float32)
    dataset = EmbeddingDataset(embeddings, dummy_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    ensemble_states = getattr(model, '_checkpoint_ensemble_states', None)
    use_ensemble = bool(ensemble_states) and len(ensemble_states) > 1
    if not use_ensemble:
        all_probs = []
        for batch_embeddings, _ in loader:
            batch_embeddings = batch_embeddings.to(device)
            outputs = model(batch_embeddings, disabled_rule=disabled_rule)
            all_probs.append(outputs['probability'].detach().cpu().numpy())
        return np.concatenate(all_probs)
    original_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    snapshot_logits = []
    try:
        for item in ensemble_states:
            state_dict = item['state_dict'] if isinstance(item, dict) and 'state_dict' in item else item
            model.load_state_dict(state_dict)
            model.to(device)
            model.eval()
            all_logits = []
            for batch_embeddings, _ in loader:
                batch_embeddings = batch_embeddings.to(device)
                outputs = model(batch_embeddings, disabled_rule=disabled_rule)
                all_logits.append(outputs['logit'].detach().cpu().numpy())
            snapshot_logits.append(np.concatenate(all_logits))
    finally:
        model.load_state_dict(original_state)
        model.to(device)
        model.eval()
    mean_logits = np.mean(np.stack(snapshot_logits, axis=0), axis=0)
    probabilities = 1.0 / (1.0 + np.exp(-np.clip(mean_logits, -50, 50)))
    return probabilities.astype(np.float32)

@torch.no_grad()
def collect_symbolic_component_matrix(model: RulePepModel, embeddings: np.ndarray, batch_size: int, device: torch.device) -> Tuple[np.ndarray, np.ndarray, List[str]]:

    model.eval()
    dummy_labels = np.zeros(len(embeddings), dtype=np.float32)
    dataset = EmbeddingDataset(embeddings, dummy_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    rows = []
    raw_probs = []
    for batch_embeddings, _ in loader:
        batch_embeddings = batch_embeddings.to(device)
        outputs = model(batch_embeddings)
        batch_components = torch.stack([outputs['positive_evidence'], outputs['negative_evidence'], outputs['positive_rule_score'], outputs['negative_rule_score'], outputs['positive_existential_evidence'], outputs['negative_existential_evidence']], dim=1)
        rows.append(batch_components.detach().cpu().numpy())
        raw_probs.append(outputs['probability'].detach().cpu().numpy())
    feature_names = ['positive_fuzzy_or_evidence', 'negative_fuzzy_or_evidence', 'positive_additive_rule_score', 'negative_additive_rule_score', 'positive_existential_rule_evidence', 'negative_existential_rule_evidence']
    return (np.vstack(rows).astype(np.float32), np.concatenate(raw_probs).astype(np.float32), feature_names)

def _softplus_inverse_scalar(value: float) -> float:
    value = float(max(value, 1e-08))
    return float(math.log(math.expm1(value)))

def fit_symbolic_proof_calibrator(component_matrix: np.ndarray, labels: np.ndarray, epochs: int=800, lr: float=0.05, l2: float=0.02, seed: int=42) -> Dict[str, object]:

    set_seed(seed)
    x = torch.tensor(np.asarray(component_matrix, dtype=np.float32))
    y = torch.tensor(np.asarray(labels, dtype=np.float32).reshape(-1))
    positive_x = x[:, [0, 2, 4]]
    negative_x = x[:, [1, 3, 5]]
    init_weights = torch.tensor([1.0, 0.1, 0.4, 1.0, 0.1, 0.4], dtype=torch.float32)
    raw_weights = torch.nn.Parameter(torch.tensor([_softplus_inverse_scalar(v) for v in init_weights.tolist()], dtype=torch.float32))
    bias = torch.nn.Parameter(torch.tensor(0.0, dtype=torch.float32))
    optimizer = torch.optim.AdamW([raw_weights, bias], lr=float(lr), weight_decay=0.0)
    pos_count = torch.clamp(y.sum(), min=1.0)
    neg_count = torch.clamp((1.0 - y).sum(), min=1.0)
    total = torch.clamp(pos_count + neg_count, min=1.0)
    weights_per_sample = torch.where(y > 0.5, total / (2.0 * pos_count), total / (2.0 * neg_count))
    best_loss = float('inf')
    best_state = None
    for _ in range(int(max(epochs, 1))):
        weights = F.softplus(raw_weights)
        pos_weights = weights[[0, 2, 4]]
        neg_weights = weights[[1, 3, 5]]
        logits = bias + (positive_x * pos_weights.unsqueeze(0)).sum(dim=1) - (negative_x * neg_weights.unsqueeze(0)).sum(dim=1)
        loss_values = F.binary_cross_entropy_with_logits(logits, y, reduction='none')
        loss = (loss_values * weights_per_sample).mean()
        l2_penalty = ((weights - init_weights) ** 2).mean() + bias.pow(2)
        total_loss = loss + float(l2) * l2_penalty
        optimizer.zero_grad()
        total_loss.backward()
        optimizer.step()
        current = float(total_loss.detach().cpu().item())
        if current < best_loss:
            best_loss = current
            best_state = {'raw_weights': raw_weights.detach().clone(), 'bias': bias.detach().clone()}
    if best_state is not None:
        raw_weights.data.copy_(best_state['raw_weights'])
        bias.data.copy_(best_state['bias'])
    weights_np = F.softplus(raw_weights).detach().cpu().numpy().astype(float)
    bias_value = float(bias.detach().cpu().item())
    return {'enabled': True, 'bias': bias_value, 'weights': weights_np.tolist(), 'weight_names': ['positive_fuzzy_or_evidence_weight', 'negative_fuzzy_or_evidence_weight', 'positive_additive_rule_score_weight', 'negative_additive_rule_score_weight', 'positive_existential_rule_evidence_weight', 'negative_existential_rule_evidence_weight'], 'epochs': int(epochs), 'lr': float(lr), 'l2': float(l2), 'training_loss': float(best_loss), 'note': 'Sign-constrained calibration over symbolic proof components only.'}

def apply_symbolic_proof_calibrator(component_matrix: np.ndarray, calibrator: Dict[str, object]) -> Tuple[np.ndarray, np.ndarray]:

    x = np.asarray(component_matrix, dtype=np.float64)
    weights = np.asarray(calibrator['weights'], dtype=np.float64)
    bias = float(calibrator['bias'])
    pos = x[:, [0, 2, 4]]
    neg = x[:, [1, 3, 5]]
    pos_w = weights[[0, 2, 4]]
    neg_w = weights[[1, 3, 5]]
    logits = bias + np.sum(pos * pos_w.reshape(1, -1), axis=1) - np.sum(neg * neg_w.reshape(1, -1), axis=1)
    probs = 1.0 / (1.0 + np.exp(-np.clip(logits, -50, 50)))
    return (probs.astype(np.float32), logits.astype(np.float32))

def symbolic_validation_score(metrics: Dict[str, float]) -> float:

    return float(metrics['average_precision'] + 0.2 * max(metrics['mcc'], -1.0) + 0.1 * metrics['f1'] + 0.05 * metrics['balanced_accuracy'])

@torch.no_grad()
def save_logic_contribution_audit(model: RulePepModel, x_test: np.ndarray, y_test: np.ndarray, test_sequences: List[str], test_probabilities: np.ndarray, threshold: float, output_path: str, batch_size: int, device: torch.device) -> pd.DataFrame:

    model.eval()
    dummy_labels = np.zeros(len(x_test), dtype=np.float32)
    dataset = EmbeddingDataset(x_test, dummy_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    rows = []
    sample_offset = 0
    for batch_embeddings, _ in loader:
        batch_embeddings = batch_embeddings.to(device)
        outputs = model(batch_embeddings)
        positive_evidence = outputs['positive_evidence'].detach().cpu().numpy().reshape(-1)
        negative_evidence = outputs['negative_evidence'].detach().cpu().numpy().reshape(-1)
        positive_rule_score = outputs['positive_rule_score'].detach().cpu().numpy().reshape(-1)
        negative_rule_score = outputs['negative_rule_score'].detach().cpu().numpy().reshape(-1)
        positive_existential_log_support = outputs['positive_existential_log_support'].detach().cpu().numpy().reshape(-1)
        negative_existential_log_support = outputs['negative_existential_log_support'].detach().cpu().numpy().reshape(-1)
        positive_existential_evidence = outputs['positive_existential_evidence'].detach().cpu().numpy().reshape(-1)
        negative_existential_evidence = outputs['negative_existential_evidence'].detach().cpu().numpy().reshape(-1)
        final_logit = outputs['logit'].detach().cpu().numpy().reshape(-1)
        positive_rule_logit_contributions = outputs['positive_rule_logit_contributions'].detach().cpu().numpy()
        negative_rule_logit_contributions = outputs['negative_rule_logit_contributions'].detach().cpu().numpy()
        positive_symbolic_logit = positive_rule_logit_contributions.sum(axis=1).reshape(-1)
        negative_symbolic_logit = negative_rule_logit_contributions.sum(axis=1).reshape(-1)
        pairwise_interaction_logit = outputs['pairwise_interaction_logit'].detach().cpu().numpy().reshape(-1)
        positive_meta_symbolic_logit = outputs['positive_meta_symbolic_logit'].detach().cpu().numpy().reshape(-1)
        negative_meta_symbolic_logit = outputs['negative_meta_symbolic_logit'].detach().cpu().numpy().reshape(-1)
        symbolic_margin_from_rules = outputs['symbolic_margin_from_rules'].detach().cpu().numpy().reshape(-1)
        symbolic_proof_margin_logit = outputs['symbolic_proof_margin_logit'].detach().cpu().numpy().reshape(-1)
        bias = float(model.bias.detach().cpu().item())
        alpha_pos = float(outputs['alpha_pos'].detach().cpu().item())
        alpha_neg = float(outputs['alpha_neg'].detach().cpu().item())
        residual_pos_scale = float(outputs['residual_pos_scale'].detach().cpu().item())
        residual_neg_scale = float(outputs['residual_neg_scale'].detach().cpu().item())
        existential_pos_scale = float(outputs['existential_pos_scale'].detach().cpu().item())
        existential_neg_scale = float(outputs['existential_neg_scale'].detach().cpu().item())
        positive_logic_contribution = alpha_pos * positive_evidence
        negative_logic_contribution = -alpha_neg * negative_evidence
        positive_residual_contribution = residual_pos_scale * positive_rule_score
        negative_residual_contribution = -residual_neg_scale * negative_rule_score
        positive_existential_contribution = existential_pos_scale * positive_existential_log_support
        negative_existential_contribution = -existential_neg_scale * negative_existential_log_support
        positive_direct_contribution = positive_symbolic_logit
        negative_direct_contribution = -negative_symbolic_logit
        pairwise_direct_contribution = pairwise_interaction_logit
        positive_meta_direct_contribution = positive_meta_symbolic_logit
        negative_meta_direct_contribution = -negative_meta_symbolic_logit
        reconstructed_logit = bias + symbolic_margin_from_rules + symbolic_proof_margin_logit
        batch_size_actual = len(positive_evidence)
        for local_index in range(batch_size_actual):
            sample_index = sample_offset + local_index
            rows.append({'sample_index': sample_index, 'sequence': test_sequences[sample_index], 'true_label': int(y_test[sample_index]), 'predicted_probability': float(test_probabilities[sample_index]), 'predicted_label': int(test_probabilities[sample_index] >= threshold), 'bias': bias, 'positive_evidence': float(positive_evidence[local_index]), 'negative_evidence': float(negative_evidence[local_index]), 'sum_positive_rule_contributions': float(positive_direct_contribution[local_index]), 'minus_sum_negative_rule_contributions': float(negative_direct_contribution[local_index]), 'sum_signed_pairwise_rule_interactions': float(pairwise_direct_contribution[local_index]), 'sum_positive_meta_rule_contributions': float(positive_meta_direct_contribution[local_index]), 'minus_sum_negative_meta_rule_contributions': float(negative_meta_direct_contribution[local_index]), 'symbolic_rule_logit_without_bias': float(symbolic_margin_from_rules[local_index]), 'symbolic_proof_margin_logit': float(symbolic_proof_margin_logit[local_index]), 'alpha_pos_times_positive_evidence': float(positive_logic_contribution[local_index]), 'minus_alpha_neg_times_negative_evidence': float(negative_logic_contribution[local_index]), 'positive_rule_score': float(positive_rule_score[local_index]), 'negative_rule_score': float(negative_rule_score[local_index]), 'residual_pos_times_positive_rule_score': float(positive_residual_contribution[local_index]), 'minus_residual_neg_times_negative_rule_score': float(negative_residual_contribution[local_index]), 'positive_existential_evidence': float(positive_existential_evidence[local_index]), 'negative_existential_evidence': float(negative_existential_evidence[local_index]), 'positive_existential_log_support': float(positive_existential_log_support[local_index]), 'negative_existential_log_support': float(negative_existential_log_support[local_index]), 'existential_pos_times_log_support': float(positive_existential_contribution[local_index]), 'minus_existential_neg_times_log_support': float(negative_existential_contribution[local_index]), 'final_logit': float(final_logit[local_index]), 'reconstructed_logit': float(reconstructed_logit[local_index]), 'logit_reconstruction_error': float(final_logit[local_index] - reconstructed_logit[local_index]), 'alpha_pos': alpha_pos, 'alpha_neg': alpha_neg, 'residual_pos_scale': residual_pos_scale, 'residual_neg_scale': residual_neg_scale, 'existential_pos_scale': existential_pos_scale, 'existential_neg_scale': existential_neg_scale})
        sample_offset += batch_size_actual
    df = pd.DataFrame(rows)
    if not df.empty:
        if 'logit_contribution_by_ablation' not in df.columns and 'dependency_aware_logit_contribution_by_ablation' in df.columns:
            df['logit_contribution_by_ablation'] = df['dependency_aware_logit_contribution_by_ablation']
        if 'signed_logit_contribution' not in df.columns and 'direct_rule_logit_contribution' in df.columns:
            df['signed_logit_contribution'] = df['direct_rule_logit_contribution']
    df.to_csv(output_path, index=False)
    return df
