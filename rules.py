from __future__ import annotations

import datetime
import itertools
import os
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import average_precision_score
from torch.utils.data import DataLoader

from .data import EmbeddingDataset
from .evaluation import compute_metrics, predict_probabilities
from .model import RulePepModel
from .predicates import PredicateInitializer

def literal_name_from_index(literal_index: int, predicate_names: List[str]) -> str:
    n_predicates = len(predicate_names)
    if literal_index < n_predicates:
        return f'{predicate_names[literal_index]}_exists'
    base_index = literal_index - n_predicates
    return f'{predicate_names[base_index]}_absent'

def literal_truth_from_index(literal_index: int, predicate_values: np.ndarray) -> float:
    n_predicates = len(predicate_values)
    if literal_index < n_predicates:
        return float(predicate_values[literal_index])
    base_index = literal_index - n_predicates
    return float(1.0 - predicate_values[base_index])

def build_literal_matrix_from_predicates(predicates: np.ndarray) -> np.ndarray:
    predicates = np.asarray(predicates, dtype=np.float64)
    predicates = np.clip(predicates, 1e-06, 1.0 - 1e-06)
    return np.concatenate([predicates, 1.0 - predicates], axis=1)

@torch.no_grad()
def compute_predicate_matrix(model: RulePepModel, embeddings: np.ndarray, batch_size: int, device: torch.device) -> np.ndarray:

    model.eval()
    model.to(device)
    dummy_labels = np.zeros(len(embeddings), dtype=np.float32)
    dataset = EmbeddingDataset(embeddings, dummy_labels)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, drop_last=False)
    all_predicates = []
    for batch_embeddings, _ in loader:
        batch_embeddings = batch_embeddings.to(device)
        predicates = model.compute_predicates(batch_embeddings)
        all_predicates.append(predicates.detach().cpu().numpy())
    return np.vstack(all_predicates).astype(np.float32)

def _literal_allowed_by_polarity(literal_index: int, direction: str, n_pos_predicates: int, n_predicates: int, strict: bool=True) -> bool:

    if not strict:
        return True
    is_negated = literal_index >= n_predicates
    base_index = literal_index - n_predicates if is_negated else literal_index
    is_positive_bank = base_index < n_pos_predicates
    if direction == 'positive':
        return is_positive_bank and (not is_negated) or (not is_positive_bank and is_negated)
    if direction == 'negative':
        return not is_positive_bank and (not is_negated) or (is_positive_bank and is_negated)
    raise ValueError(f'Unknown rule direction: {direction}')

def score_literal_rule(literal_matrix: np.ndarray, target: np.ndarray, literal_indices: Tuple[int, ...]) -> Dict[str, float]:

    target = np.asarray(target).astype(int)
    truth = np.prod(literal_matrix[:, list(literal_indices)], axis=1)
    truth = np.asarray(truth, dtype=np.float64)
    try:
        average_precision = float(average_precision_score(target, truth))
    except ValueError:
        average_precision = 0.5
    pos_truth = truth[target == 1]
    neg_truth = truth[target == 0]
    mean_pos = float(pos_truth.mean()) if len(pos_truth) else 0.0
    mean_neg = float(neg_truth.mean()) if len(neg_truth) else 0.0
    separation = mean_pos - mean_neg
    activation_threshold = float(max(0.35, np.quantile(truth, 0.7)))
    activated = truth >= activation_threshold
    activated_count = int(activated.sum())
    if activated_count > 0:
        activated_precision = float(target[activated].mean())
        activated_target_coverage = float((activated & (target == 1)).sum() / max((target == 1).sum(), 1))
    else:
        activated_precision = 0.0
        activated_target_coverage = 0.0
    length_penalty = 0.025 * max(len(literal_indices) - 1, 0)
    score = 0.45 * average_precision + 0.25 * max(separation, 0.0) + 0.2 * activated_precision + 0.1 * activated_target_coverage - length_penalty
    return {'average_precision': float(average_precision), 'mean_target_truth': mean_pos, 'mean_other_truth': mean_neg, 'separation': float(separation), 'activation_threshold': activation_threshold, 'activated_count': activated_count, 'activated_precision': activated_precision, 'activated_target_coverage': activated_target_coverage, 'score': float(score)}

def mine_symbolic_rules_from_predicates(predicates: np.ndarray, labels: np.ndarray, predicate_names: List[str], n_pos_predicates: int, n_pos_rules: int, n_neg_rules: int, max_literals: int=3, min_separation: float=0.05, min_average_precision: float=0.6, min_coverage: float=0.05, min_activated_count: int=25, max_candidates_to_keep: int=500, strict_polarity: bool=True, mmr_lambda: float=0.35) -> Tuple[List[Dict[str, object]], List[Dict[str, object]], pd.DataFrame]:

    labels = np.asarray(labels).astype(int)
    literal_matrix = build_literal_matrix_from_predicates(predicates)
    n_predicates = len(predicate_names)
    n_literals = literal_matrix.shape[1]
    max_literals = int(max(1, min(max_literals, 3)))
    all_literal_combos: List[Tuple[int, ...]] = []
    for k in range(1, max_literals + 1):
        all_literal_combos.extend(itertools.combinations(range(n_literals), k))
    candidate_items: List[Dict[str, object]] = []
    for direction, target in [('positive', labels), ('negative', 1 - labels)]:
        for combo in all_literal_combos:
            base_predicate_ids = [idx % n_predicates for idx in combo]
            if len(set(base_predicate_ids)) < len(base_predicate_ids):
                continue
            if not all((_literal_allowed_by_polarity(literal_index=int(idx), direction=direction, n_pos_predicates=n_pos_predicates, n_predicates=n_predicates, strict=strict_polarity) for idx in combo)):
                continue
            stats = score_literal_rule(literal_matrix, target, combo)
            if stats['separation'] < float(min_separation) or stats['average_precision'] < float(min_average_precision):
                continue
            if stats['activated_target_coverage'] < float(min_coverage):
                continue
            if stats['activated_count'] < int(min_activated_count):
                continue
            truth = np.prod(literal_matrix[:, list(combo)], axis=1).astype(np.float64)
            literal_names = [literal_name_from_index(idx, predicate_names) for idx in combo]
            candidate_items.append({'direction': direction, 'literal_indices': ';'.join((str(int(i)) for i in combo)), 'literal_tuple': tuple((int(i) for i in combo)), 'literal_names': ' AND '.join(literal_names), 'num_literals': len(combo), 'truth_vector': truth, **stats})
    if not candidate_items:
        return ([], [], pd.DataFrame(columns=['direction', 'literal_indices', 'literal_names', 'num_literals', 'average_precision', 'separation', 'activated_count', 'activated_precision', 'activated_target_coverage', 'selected_for_initialization']))

    def _corr_abs(a: np.ndarray, b: np.ndarray) -> float:
        a = np.asarray(a, dtype=np.float64)
        b = np.asarray(b, dtype=np.float64)
        if float(np.std(a)) < 1e-08 or float(np.std(b)) < 1e-08:
            return 0.0
        return float(abs(np.corrcoef(a, b)[0, 1]))

    def _select(direction: str, n_rules: int) -> List[Dict[str, object]]:
        pool = [x for x in candidate_items if x['direction'] == direction]
        pool = sorted(pool, key=lambda x: (x['score'], x['average_precision'], x['separation']), reverse=True)
        selected: List[Dict[str, object]] = []
        selected_truths: List[np.ndarray] = []
        selected_literal_sets: List[set] = []
        while pool and len(selected) < n_rules:
            best_item = None
            best_mmr = -1000000000.0
            for item in pool:
                lit_set = set((int(x) for x in item['literal_tuple']))
                truth = np.asarray(item['truth_vector'], dtype=np.float64)
                if selected_truths:
                    max_corr = max((_corr_abs(truth, t) for t in selected_truths))
                    max_jaccard = max((len(lit_set & used) / max(len(lit_set | used), 1) for used in selected_literal_sets))
                else:
                    max_corr = 0.0
                    max_jaccard = 0.0
                diversity_penalty = float(mmr_lambda) * max_corr + 0.15 * max_jaccard
                mmr_score = float(item['score']) - diversity_penalty
                if mmr_score > best_mmr:
                    best_mmr = mmr_score
                    best_item = item
            if best_item is None:
                break
            selected.append(best_item)
            selected_truths.append(np.asarray(best_item['truth_vector'], dtype=np.float64))
            selected_literal_sets.append(set((int(x) for x in best_item['literal_tuple'])))
            pool = [x for x in pool if x is not best_item]
        return selected
    selected_pos = _select('positive', n_pos_rules)
    selected_neg = _select('negative', n_neg_rules)
    rows = []
    selected_keys = {(item['direction'], item['literal_indices']) for item in selected_pos + selected_neg}
    for item in candidate_items:
        row = {k: v for k, v in item.items() if k != 'truth_vector'}
        row['selected_for_initialization'] = (row['direction'], row['literal_indices']) in selected_keys
        rows.append(row)
    report_df = pd.DataFrame(rows)
    report_df = report_df.sort_values(['selected_for_initialization', 'direction', 'score', 'average_precision', 'separation'], ascending=[False, True, False, False, False]).head(max_candidates_to_keep).reset_index(drop=True)
    return (selected_pos, selected_neg, report_df)

def apply_mined_rule_initialization(model: RulePepModel, selected_pos_rules: List[Dict[str, object]], selected_neg_rules: List[Dict[str, object]], rule_anchor_logit: float=5.0, rule_off_logit: float=-8.0) -> None:


    def _quality_to_logit(item: Dict[str, object]) -> float:
        average_precision = float(item.get('average_precision', 0.5))
        precision = float(item.get('activated_precision', 0.5))
        separation = max(float(item.get('separation', 0.0)), 0.0)
        quality = 0.45 * average_precision + 0.35 * precision + 0.2 * min(separation, 1.0)
        quality = float(np.clip(quality, 0.06, 0.94))
        return float(np.log(quality / (1.0 - quality)))
    with torch.no_grad():
        model.pos_rule_selection_logits.fill_(float(rule_off_logit))
        model.neg_rule_selection_logits.fill_(float(rule_off_logit))
        model.pos_rule_confidence_logits.fill_(-2.0)
        model.neg_rule_confidence_logits.fill_(-2.0)
        model.pos_rule_gate_logits.fill_(-2.0)
        model.neg_rule_gate_logits.fill_(-2.0)
        for r, item in enumerate(selected_pos_rules[:model.n_pos_rules]):
            for lit in item.get('literal_tuple', ()):
                model.pos_rule_selection_logits[r, int(lit)] = float(rule_anchor_logit)
            model.pos_rule_confidence_logits[r] = _quality_to_logit(item)
            model.pos_rule_gate_logits[r] = _quality_to_logit(item)
        for r, item in enumerate(selected_neg_rules[:model.n_neg_rules]):
            for lit in item.get('literal_tuple', ()):
                model.neg_rule_selection_logits[r, int(lit)] = float(rule_anchor_logit)
            model.neg_rule_confidence_logits[r] = _quality_to_logit(item)
            model.neg_rule_gate_logits[r] = _quality_to_logit(item)

def describe_rule(model: RulePepModel, rule_kind: str, rule_index: int, predicate_names: List[str], selection_threshold: float, max_literals: int, predicate_values: Optional[np.ndarray]=None) -> Tuple[str, str]:
    if rule_kind == 'positive':
        selection_logits = model.pos_rule_selection_logits[rule_index]
        consequent = 'PositiveClass(p)'
    elif rule_kind == 'negative':
        selection_logits = model.neg_rule_selection_logits[rule_index]
        consequent = 'NegativeClass(p)'
    else:
        raise ValueError(f'Unknown rule kind: {rule_kind}')
    selection_weights = torch.sigmoid(selection_logits).detach().cpu().numpy()
    selected_indices = np.where(selection_weights >= selection_threshold)[0]
    if len(selected_indices) == 0:
        selected_indices = np.argsort(selection_weights)[::-1][:max_literals]
    else:
        selected_indices = selected_indices[np.argsort(selection_weights[selected_indices])[::-1]][:max_literals]
    literal_parts = []
    active_literal_parts = []
    for literal_index in selected_indices:
        literal_name = literal_name_from_index(literal_index=int(literal_index), predicate_names=predicate_names)
        weight = float(selection_weights[literal_index])
        literal_parts.append(f'{literal_name} [selection={weight:.3f}]')
        if predicate_values is not None:
            truth = literal_truth_from_index(literal_index=int(literal_index), predicate_values=predicate_values)
            active_literal_parts.append(f'{literal_name}={truth:.3f}')
    if literal_parts:
        antecedent = ' AND '.join(literal_parts)
    else:
        antecedent = 'TRUE'
    rule_text = f'IF {antecedent} THEN {consequent}'
    active_literals = '; '.join(active_literal_parts) if active_literal_parts else ''
    return (rule_text, active_literals)

@torch.no_grad()
def explain_single_peptide(model: RulePepModel, embedding: np.ndarray, predicate_names: List[str], top_k: int, selection_threshold: float, max_literals_per_rule: int) -> List[Dict[str, object]]:

    model.eval()
    original_device = next(model.parameters()).device
    x = torch.tensor(embedding.reshape(1, -1), dtype=torch.float32, device=original_device)
    outputs = model(x)
    full_logit = float(outputs['logit'].item())
    probability = float(outputs['probability'].item())
    predicate_values = outputs['predicates'].detach().cpu().numpy()[0]
    pos_raw_rule_truths = outputs['positive_rule_truths'].detach().cpu().numpy()[0]
    neg_raw_rule_truths = outputs['negative_rule_truths'].detach().cpu().numpy()[0]
    pos_rule_truths = outputs['positive_effective_rule_truths'].detach().cpu().numpy()[0]
    neg_rule_truths = outputs['negative_effective_rule_truths'].detach().cpu().numpy()[0]
    pos_exception_survival = outputs['positive_exception_survival'].detach().cpu().numpy()[0]
    neg_exception_survival = outputs['negative_exception_survival'].detach().cpu().numpy()[0]
    pos_direct_contributions = outputs['positive_direct_rule_contributions'].detach().cpu().numpy()[0]
    neg_direct_contributions = outputs['negative_direct_rule_contributions'].detach().cpu().numpy()[0]
    pos_confidence = outputs['positive_direct_rule_confidences'].detach().cpu().numpy()
    neg_confidence = outputs['negative_direct_rule_confidences'].detach().cpu().numpy()
    pos_gates = outputs['positive_rule_gates'].detach().cpu().numpy()
    neg_gates = outputs['negative_rule_gates'].detach().cpu().numpy()
    pos_weights = outputs['positive_rule_weights'].detach().cpu().numpy()
    neg_weights = outputs['negative_rule_weights'].detach().cpu().numpy()
    pos_active = outputs['positive_rule_active_mask'].detach().cpu().numpy().reshape(-1)
    neg_active = outputs['negative_rule_active_mask'].detach().cpu().numpy().reshape(-1)
    explanations = []

    def _top_base_predicate_for_rule(rule_kind: str, rule_index: int) -> Tuple[Optional[int], str]:
        if rule_kind == 'positive':
            selection_logits = model.pos_rule_selection_logits[rule_index]
        else:
            selection_logits = model.neg_rule_selection_logits[rule_index]
        selection_weights = torch.sigmoid(selection_logits).detach().cpu().numpy()
        literal_index = int(np.argmax(selection_weights))
        base_index = literal_index % len(predicate_names)
        return (base_index, literal_name_from_index(literal_index, predicate_names))

    def _predicate_mask_counterfactual(base_predicate_index: Optional[int]) -> Dict[str, float]:
        if base_predicate_index is None:
            return {'probability_with_top_predicate_masked': float('nan'), 'logit_with_top_predicate_masked': float('nan'), 'probability_change_when_top_predicate_masked': float('nan'), 'logit_change_when_top_predicate_masked': float('nan')}
        masked_outputs = model(x, disabled_predicate=int(base_predicate_index), predicate_mask_value=0.0)
        masked_logit = float(masked_outputs['logit'].item())
        masked_probability = float(masked_outputs['probability'].item())
        return {'probability_with_top_predicate_masked': masked_probability, 'logit_with_top_predicate_masked': masked_logit, 'probability_change_when_top_predicate_masked': probability - masked_probability, 'logit_change_when_top_predicate_masked': full_logit - masked_logit}
    for rule_index in range(model.n_pos_rules):
        ablated_outputs = model(x, disabled_rule=('positive', rule_index))
        ablated_logit = float(ablated_outputs['logit'].item())
        contribution = full_logit - ablated_logit
        direct_contribution = float(pos_direct_contributions[rule_index])
        ablated_probability = float(ablated_outputs['probability'].item())
        top_predicate_index, top_predicate_name = _top_base_predicate_for_rule('positive', rule_index)
        predicate_counterfactual = _predicate_mask_counterfactual(top_predicate_index)
        rule_text, active_literals = describe_rule(model=model, rule_kind='positive', rule_index=rule_index, predicate_names=predicate_names, selection_threshold=selection_threshold, max_literals=max_literals_per_rule, predicate_values=predicate_values)
        explanations.append({'rule_id': f'positive_rule_{rule_index + 1}', 'rule_type': 'fuzzy logical positive-class rule', 'rule': rule_text, 'active_literals': active_literals, 'rule_truth': float(pos_rule_truths[rule_index]), 'rule_raw_truth_before_exceptions': float(pos_raw_rule_truths[rule_index]), 'exception_survival': float(pos_exception_survival[rule_index]), 'rule_active': bool(pos_active[rule_index] > 0.5), 'rule_gate': float(pos_gates[rule_index]), 'rule_confidence': float(pos_confidence[rule_index]), 'rule_weight': float(pos_weights[rule_index]), 'direct_rule_logit_contribution': direct_contribution, 'dependency_aware_logit_contribution_by_ablation': float(contribution), 'dependency_mediated_logit_effect': float(contribution - direct_contribution), 'probability_without_rule': ablated_probability, 'probability_change_without_rule': probability - ablated_probability, 'top_predicate_in_rule': top_predicate_name, **predicate_counterfactual, 'direction': 'supports positive-class prediction', 'prediction_probability': probability})
    for rule_index in range(model.n_neg_rules):
        ablated_outputs = model(x, disabled_rule=('negative', rule_index))
        ablated_logit = float(ablated_outputs['logit'].item())
        contribution = full_logit - ablated_logit
        direct_contribution = -float(neg_direct_contributions[rule_index])
        ablated_probability = float(ablated_outputs['probability'].item())
        top_predicate_index, top_predicate_name = _top_base_predicate_for_rule('negative', rule_index)
        predicate_counterfactual = _predicate_mask_counterfactual(top_predicate_index)
        rule_text, active_literals = describe_rule(model=model, rule_kind='negative', rule_index=rule_index, predicate_names=predicate_names, selection_threshold=selection_threshold, max_literals=max_literals_per_rule, predicate_values=predicate_values)
        explanations.append({'rule_id': f'negative_rule_{rule_index + 1}', 'rule_type': 'fuzzy logical negative-class rule', 'rule': rule_text, 'active_literals': active_literals, 'rule_truth': float(neg_rule_truths[rule_index]), 'rule_raw_truth_before_exceptions': float(neg_raw_rule_truths[rule_index]), 'exception_survival': float(neg_exception_survival[rule_index]), 'rule_active': bool(neg_active[rule_index] > 0.5), 'rule_gate': float(neg_gates[rule_index]), 'rule_confidence': float(neg_confidence[rule_index]), 'rule_weight': float(neg_weights[rule_index]), 'direct_rule_logit_contribution': direct_contribution, 'dependency_aware_logit_contribution_by_ablation': float(contribution), 'dependency_mediated_logit_effect': float(contribution - direct_contribution), 'probability_without_rule': ablated_probability, 'probability_change_without_rule': probability - ablated_probability, 'top_predicate_in_rule': top_predicate_name, **predicate_counterfactual, 'direction': 'supports negative-class prediction', 'prediction_probability': probability})
    explanations = sorted(explanations, key=lambda item: abs(float(item.get('direct_rule_logit_contribution', item['dependency_aware_logit_contribution_by_ablation']))), reverse=True)
    return explanations[:top_k]

def save_test_explanations(model: RulePepModel, x_test: np.ndarray, y_test: np.ndarray, test_sequences: List[str], test_probabilities: np.ndarray, predicate_names: List[str], output_path: str, top_k: int, selection_threshold: float, max_literals_per_rule: int) -> pd.DataFrame:
    rows = []
    for sample_index in range(len(x_test)):
        explanation = explain_single_peptide(model=model, embedding=x_test[sample_index], predicate_names=predicate_names, top_k=top_k, selection_threshold=selection_threshold, max_literals_per_rule=max_literals_per_rule)
        for rank, item in enumerate(explanation, start=1):
            rows.append({'sample_index': sample_index, 'sequence': test_sequences[sample_index], 'true_label': int(y_test[sample_index]), 'predicted_probability': float(test_probabilities[sample_index]), 'rank': rank, **item})
    df = pd.DataFrame(rows)
    if not df.empty:
        if 'logit_contribution_by_ablation' not in df.columns and 'dependency_aware_logit_contribution_by_ablation' in df.columns:
            df['logit_contribution_by_ablation'] = df['dependency_aware_logit_contribution_by_ablation']
        if 'signed_logit_contribution' not in df.columns and 'direct_rule_logit_contribution' in df.columns:
            df['signed_logit_contribution'] = df['direct_rule_logit_contribution']
    df.to_csv(output_path, index=False)
    return df

def selected_literals_for_rule(model: RulePepModel, rule_kind: str, rule_index: int, predicate_names: List[str], selection_threshold: float, max_literals_per_rule: int) -> List[Dict[str, object]]:

    if rule_kind == 'positive':
        selection_logits = model.pos_rule_selection_logits[rule_index]
    elif rule_kind == 'negative':
        selection_logits = model.neg_rule_selection_logits[rule_index]
    else:
        raise ValueError(f'Unknown rule kind: {rule_kind}')
    selection_weights = torch.sigmoid(selection_logits).detach().cpu().numpy()
    ranked_literal_indices = np.argsort(selection_weights)[::-1]
    selected = [int(index) for index in ranked_literal_indices if float(selection_weights[index]) >= float(selection_threshold)]
    if not selected and len(ranked_literal_indices) > 0:
        selected = [int(ranked_literal_indices[0])]
    selected = selected[:int(max(max_literals_per_rule, 1))]
    rows = []
    for literal_index in selected:
        base_index = literal_index % len(predicate_names)
        is_negated = literal_index >= len(predicate_names)
        rows.append({'literal_index': int(literal_index), 'predicate_index': int(base_index), 'predicate_id': int(base_index + 1), 'predicate_name': predicate_names[base_index], 'literal_name': literal_name_from_index(literal_index, predicate_names), 'literal_polarity': 'negated' if is_negated else 'positive', 'selection_weight': float(selection_weights[literal_index])})
    return rows

def _predicate_kind_for_index(model: RulePepModel, predicate_index: int) -> str:
    if int(predicate_index) < model.n_pos_predicates:
        return 'positive_seed_predicate'
    return 'negative_seed_predicate'

def _window_for_residue(sequence: str, residue_index_zero_based: int, window_radius: int) -> Tuple[int, int, str]:
    if len(sequence) == 0:
        return (0, 0, '')
    radius = int(max(window_radius, 0))
    top = int(np.clip(residue_index_zero_based, 0, len(sequence) - 1))
    start = max(0, top - radius)
    end = min(len(sequence) - 1, top + radius)
    return (start + 1, end + 1, sequence[start:end + 1])

@torch.no_grad()
def save_rule_faithfulness_audit(model: RulePepModel, x_test: np.ndarray, y_test: np.ndarray, test_sequences: List[str], output_path: str, device: torch.device) -> pd.DataFrame:

    model.eval()
    rows = []
    for sample_index in range(len(x_test)):
        x = torch.tensor(x_test[sample_index].reshape(1, -1), dtype=torch.float32, device=device)
        outputs = model(x)
        full_logit = float(outputs['logit'].detach().cpu().item())
        full_probability = float(outputs['probability'].detach().cpu().item())
        pos_contrib = outputs['positive_rule_logit_contributions'].detach().cpu().numpy()[0]
        neg_contrib = outputs['negative_rule_logit_contributions'].detach().cpu().numpy()[0]
        pos_active = outputs['positive_rule_active_mask'].detach().cpu().numpy().reshape(-1)
        neg_active = outputs['negative_rule_active_mask'].detach().cpu().numpy().reshape(-1)
        for rule_index in range(model.n_pos_rules):
            ablated_outputs = model(x, disabled_rule=('positive', rule_index))
            ablated_logit = float(ablated_outputs['logit'].detach().cpu().item())
            ablated_probability = float(ablated_outputs['probability'].detach().cpu().item())
            actual_logit_change = full_logit - ablated_logit
            reported_signed_contribution = float(pos_contrib[rule_index])
            rows.append({'sample_index': int(sample_index), 'sequence': test_sequences[sample_index], 'true_label': int(y_test[sample_index]), 'rule_id': f'positive_rule_{rule_index + 1}', 'rule_kind': 'positive', 'rule_index': int(rule_index), 'rule_active': bool(pos_active[rule_index] > 0.5), 'full_logit': full_logit, 'ablated_logit': ablated_logit, 'reported_signed_rule_contribution': reported_signed_contribution, 'actual_logit_change_after_disabling_rule': float(actual_logit_change), 'dependency_mediated_logit_effect': float(actual_logit_change - reported_signed_contribution), 'full_probability': full_probability, 'ablated_probability': ablated_probability, 'actual_probability_change_after_disabling_rule': float(full_probability - ablated_probability)})
        for rule_index in range(model.n_neg_rules):
            ablated_outputs = model(x, disabled_rule=('negative', rule_index))
            ablated_logit = float(ablated_outputs['logit'].detach().cpu().item())
            ablated_probability = float(ablated_outputs['probability'].detach().cpu().item())
            actual_logit_change = full_logit - ablated_logit
            reported_signed_contribution = -float(neg_contrib[rule_index])
            rows.append({'sample_index': int(sample_index), 'sequence': test_sequences[sample_index], 'true_label': int(y_test[sample_index]), 'rule_id': f'negative_rule_{rule_index + 1}', 'rule_kind': 'negative', 'rule_index': int(rule_index), 'rule_active': bool(neg_active[rule_index] > 0.5), 'full_logit': full_logit, 'ablated_logit': ablated_logit, 'reported_signed_rule_contribution': reported_signed_contribution, 'actual_logit_change_after_disabling_rule': float(actual_logit_change), 'dependency_mediated_logit_effect': float(actual_logit_change - reported_signed_contribution), 'full_probability': full_probability, 'ablated_probability': ablated_probability, 'actual_probability_change_after_disabling_rule': float(full_probability - ablated_probability)})
    df = pd.DataFrame(rows)
    if not df.empty:
        df['absolute_dependency_mediated_logit_effect'] = df['dependency_mediated_logit_effect'].abs()
    df.to_csv(output_path, index=False)
    return df

@torch.no_grad()
def save_predicate_span_explanations(model: RulePepModel, x_test: np.ndarray, y_test: np.ndarray, test_sequences: List[str], test_probabilities: np.ndarray, token_embeddings_scaled: List[np.ndarray], predicate_names: List[str], output_path: str, top_k: int, selection_threshold: float, max_literals_per_rule: int, window_radius: int, device: torch.device) -> pd.DataFrame:

    model.eval()
    rows = []
    for sample_index, sequence in enumerate(test_sequences):
        x = torch.tensor(x_test[sample_index].reshape(1, -1), dtype=torch.float32, device=device)
        token_x = torch.tensor(token_embeddings_scaled[sample_index][None, :, :], dtype=torch.float32, device=device)
        outputs = model(x)
        token_predicates = model.compute_token_predicates(token_x)[0].detach().cpu().numpy()
        predicate_values = outputs['predicates'].detach().cpu().numpy()[0]
        pos_truths = outputs['positive_effective_rule_truths'].detach().cpu().numpy()[0]
        neg_truths = outputs['negative_effective_rule_truths'].detach().cpu().numpy()[0]
        pos_contrib = outputs['positive_rule_logit_contributions'].detach().cpu().numpy()[0]
        neg_contrib = outputs['negative_rule_logit_contributions'].detach().cpu().numpy()[0]
        rule_infos = []
        for rule_index in range(model.n_pos_rules):
            rule_infos.append({'rule_kind': 'positive', 'rule_index': int(rule_index), 'rule_id': f'positive_rule_{rule_index + 1}', 'rule_truth': float(pos_truths[rule_index]), 'signed_logit_contribution': float(pos_contrib[rule_index])})
        for rule_index in range(model.n_neg_rules):
            rule_infos.append({'rule_kind': 'negative', 'rule_index': int(rule_index), 'rule_id': f'negative_rule_{rule_index + 1}', 'rule_truth': float(neg_truths[rule_index]), 'signed_logit_contribution': -float(neg_contrib[rule_index])})
        rule_infos = sorted(rule_infos, key=lambda item: abs(item['signed_logit_contribution']), reverse=True)[:int(top_k)]
        for rule_info in rule_infos:
            literals = selected_literals_for_rule(model=model, rule_kind=rule_info['rule_kind'], rule_index=rule_info['rule_index'], predicate_names=predicate_names, selection_threshold=selection_threshold, max_literals_per_rule=max_literals_per_rule)
            for literal in literals:
                predicate_index = int(literal['predicate_index'])
                if literal['literal_polarity'] == 'negated':
                    residue_scores = 1.0 - token_predicates[:, predicate_index]
                    truth_value = 1.0 - float(predicate_values[predicate_index])
                else:
                    residue_scores = token_predicates[:, predicate_index]
                    truth_value = float(predicate_values[predicate_index])
                top_residue_zero_based = int(np.argmax(residue_scores)) if len(residue_scores) else 0
                window_start, window_end, window_sequence = _window_for_residue(sequence=sequence, residue_index_zero_based=top_residue_zero_based, window_radius=window_radius)
                rows.append({'sample_index': int(sample_index), 'sequence': sequence, 'rule_id': rule_info['rule_id'], 'predicate_name': literal['predicate_name'], 'predicate_id': int(literal['predicate_id']), 'predicate_kind': _predicate_kind_for_index(model, predicate_index), 'literal_polarity': literal['literal_polarity'], 'truth_value': float(truth_value), 'selection_weight': float(literal['selection_weight']), 'rule_truth': float(rule_info['rule_truth']), 'rule_signed_logit_contribution': float(rule_info['signed_logit_contribution']), 'predicted_probability': float(test_probabilities[sample_index]), 'true_label': int(y_test[sample_index]), 'top_residue_index': int(top_residue_zero_based + 1), 'top_window_start': int(window_start), 'top_window_end': int(window_end), 'top_window_sequence': window_sequence})
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return df

def _top_rule_for_predicate(model: RulePepModel, outputs: Dict[str, torch.Tensor], predicate_index: int, selection_threshold: float) -> Dict[str, object]:

    pos_contrib = outputs['positive_rule_logit_contributions'].detach().cpu().numpy()[0]
    neg_contrib = outputs['negative_rule_logit_contributions'].detach().cpu().numpy()[0]
    pos_active = outputs['positive_rule_active_mask'].detach().cpu().numpy().reshape(-1)
    neg_active = outputs['negative_rule_active_mask'].detach().cpu().numpy().reshape(-1)
    n_predicates = model.n_predicates
    best = {'supported_rule_id': '', 'supported_rule_kind': '', 'supported_rule_index': -1, 'supported_rule_literal_polarity': '', 'supported_rule_selection_weight': float('nan'), 'supported_rule_signed_logit_contribution': 0.0}
    for rule_kind in ['positive', 'negative']:
        if rule_kind == 'positive':
            selection_logits = model.pos_rule_selection_logits
            signed_contrib = pos_contrib
            n_rules = model.n_pos_rules
        else:
            selection_logits = model.neg_rule_selection_logits
            signed_contrib = -neg_contrib
            n_rules = model.n_neg_rules
        weights = torch.sigmoid(selection_logits).detach().cpu().numpy()
        active_mask = pos_active if rule_kind == 'positive' else neg_active
        for rule_index in range(n_rules):
            if rule_index >= len(active_mask) or active_mask[rule_index] <= 0.5:
                continue
            for literal_index, polarity in [(predicate_index, 'positive'), (n_predicates + predicate_index, 'negated')]:
                selection_weight = float(weights[rule_index, literal_index])
                if selection_weight < float(selection_threshold):
                    continue
                contribution = float(signed_contrib[rule_index])
                if abs(contribution) > abs(float(best['supported_rule_signed_logit_contribution'])):
                    best = {'supported_rule_id': f'{rule_kind}_rule_{rule_index + 1}', 'supported_rule_kind': rule_kind, 'supported_rule_index': int(rule_index), 'supported_rule_literal_polarity': polarity, 'supported_rule_selection_weight': selection_weight, 'supported_rule_signed_logit_contribution': contribution}
    return best

def _top_rule_change_after_intervention(model: RulePepModel, baseline_outputs: Dict[str, torch.Tensor], intervened_outputs: Dict[str, torch.Tensor]) -> Dict[str, object]:

    pos_base = baseline_outputs['positive_rule_logit_contributions'].detach().cpu().numpy()[0]
    neg_base = baseline_outputs['negative_rule_logit_contributions'].detach().cpu().numpy()[0]
    pos_new = intervened_outputs['positive_rule_logit_contributions'].detach().cpu().numpy()[0]
    neg_new = intervened_outputs['negative_rule_logit_contributions'].detach().cpu().numpy()[0]
    pos_active = baseline_outputs['positive_rule_active_mask'].detach().cpu().numpy().reshape(-1)
    neg_active = baseline_outputs['negative_rule_active_mask'].detach().cpu().numpy().reshape(-1)
    best = {'largest_changed_rule_id': '', 'largest_changed_rule_kind': '', 'largest_changed_rule_index': -1, 'largest_changed_rule_signed_logit_before': 0.0, 'largest_changed_rule_signed_logit_after': 0.0, 'largest_changed_rule_signed_logit_change_after_suppression': 0.0}
    for rule_index in range(model.n_pos_rules):
        if rule_index >= len(pos_active) or pos_active[rule_index] <= 0.5:
            continue
        before = float(pos_base[rule_index])
        after = float(pos_new[rule_index])
        change = before - after
        if abs(change) > abs(float(best['largest_changed_rule_signed_logit_change_after_suppression'])):
            best = {'largest_changed_rule_id': f'positive_rule_{rule_index + 1}', 'largest_changed_rule_kind': 'positive', 'largest_changed_rule_index': int(rule_index), 'largest_changed_rule_signed_logit_before': before, 'largest_changed_rule_signed_logit_after': after, 'largest_changed_rule_signed_logit_change_after_suppression': float(change)}
    for rule_index in range(model.n_neg_rules):
        if rule_index >= len(neg_active) or neg_active[rule_index] <= 0.5:
            continue
        before = float(-neg_base[rule_index])
        after = float(-neg_new[rule_index])
        change = before - after
        if abs(change) > abs(float(best['largest_changed_rule_signed_logit_change_after_suppression'])):
            best = {'largest_changed_rule_id': f'negative_rule_{rule_index + 1}', 'largest_changed_rule_kind': 'negative', 'largest_changed_rule_index': int(rule_index), 'largest_changed_rule_signed_logit_before': before, 'largest_changed_rule_signed_logit_after': after, 'largest_changed_rule_signed_logit_change_after_suppression': float(change)}
    return best

@torch.no_grad()
def save_predicate_intervention_audit(model: RulePepModel, x_test: np.ndarray, test_sequences: List[str], token_embeddings_scaled: List[np.ndarray], predicate_names: List[str], output_path: str, top_k_predicates: int, selection_threshold: float, window_radius: int, suppression_strength: float, device: torch.device, reference_probabilities: Optional[np.ndarray]=None) -> pd.DataFrame:

    model.eval()
    rows = []
    if len(x_test) != len(test_sequences):
        raise ValueError(f'x_test and test_sequences must contain the same number of samples: {len(x_test)} != {len(test_sequences)}')
    if len(token_embeddings_scaled) != len(test_sequences):
        raise ValueError(f'token_embeddings_scaled and test_sequences must contain the same number of samples: {len(token_embeddings_scaled)} != {len(test_sequences)}')
    suppression_strength = float(suppression_strength)
    if not 0.0 <= suppression_strength <= 1.0:
        raise ValueError(f'predicate_suppression_strength must be in [0, 1], received {suppression_strength}')
    for sample_index, sequence in enumerate(test_sequences):
        x = torch.tensor(x_test[sample_index].reshape(1, -1), dtype=torch.float32, device=device)
        baseline_outputs = model(x)
        baseline_probability = float(baseline_outputs['probability'].detach().cpu().item())
        baseline_logit = float(baseline_outputs['logit'].detach().cpu().item())
        sequence_predicates = baseline_outputs['predicates'].detach().cpu().numpy()[0]
        reference_probability = float('nan')
        if reference_probabilities is not None:
            reference_probability = float(reference_probabilities[sample_index])
            if not np.isclose(baseline_probability, reference_probability, atol=1e-06, rtol=1e-05):
                raise RuntimeError(f'Predicate-intervention baseline does not reproduce the ordinary model probability for sample {sample_index}: baseline={baseline_probability:.8f}, reference={reference_probability:.8f}. Use raw (uncalibrated) model probabilities as the reference.')
        token_x = torch.tensor(token_embeddings_scaled[sample_index][None, :, :], dtype=torch.float32, device=device)
        token_predicates = model.compute_token_predicates(token_x)[0].detach().cpu().numpy()
        predicate_scores = token_predicates.max(axis=0)
        top_predicates = np.argsort(sequence_predicates)[::-1][:int(max(top_k_predicates, 1))]
        for predicate_index in top_predicates:
            predicate_index = int(predicate_index)
            baseline_predicate_truth = float(sequence_predicates[predicate_index])
            intervened_predicate_truth = baseline_predicate_truth * (1.0 - suppression_strength)
            suppressed_outputs = model(x, disabled_predicate=predicate_index, predicate_mask_value=intervened_predicate_truth)
            suppressed_probability = float(suppressed_outputs['probability'].detach().cpu().item())
            suppressed_logit = float(suppressed_outputs['logit'].detach().cpu().item())
            residue_scores = token_predicates[:, predicate_index]
            top_residue_zero_based = int(np.argmax(residue_scores)) if len(residue_scores) else 0
            window_start, window_end, window_sequence = _window_for_residue(sequence=sequence, residue_index_zero_based=top_residue_zero_based, window_radius=window_radius)
            supported_rule = _top_rule_for_predicate(model=model, outputs=baseline_outputs, predicate_index=predicate_index, selection_threshold=selection_threshold)
            changed_rule = _top_rule_change_after_intervention(model=model, baseline_outputs=baseline_outputs, intervened_outputs=suppressed_outputs)
            predicate_effect_channel = 'direct_selected_rule' if supported_rule['supported_rule_id'] else 'indirect_rule_change'
            if not changed_rule['largest_changed_rule_id']:
                predicate_effect_channel = 'no_active_rule_change'
            rows.append({'sample_index': int(sample_index), 'sequence': sequence, 'predicate_id': int(predicate_index + 1), 'predicate_name': predicate_names[predicate_index], 'predicate_kind': _predicate_kind_for_index(model, predicate_index), 'sequence_level_predicate_truth': baseline_predicate_truth, 'intervened_predicate_truth': intervened_predicate_truth, 'max_token_truth': float(predicate_scores[predicate_index]), 'top_residue_index': int(top_residue_zero_based + 1), 'top_window_start': int(window_start), 'top_window_end': int(window_end), 'top_window_sequence': window_sequence, 'supported_rule_id': supported_rule['supported_rule_id'], 'supported_rule_kind': supported_rule['supported_rule_kind'], 'supported_rule_index': int(supported_rule['supported_rule_index']), 'supported_rule_literal_polarity': supported_rule['supported_rule_literal_polarity'], 'supported_rule_selection_weight': supported_rule['supported_rule_selection_weight'], 'supported_rule_signed_logit_contribution': supported_rule['supported_rule_signed_logit_contribution'], 'largest_changed_rule_id': changed_rule['largest_changed_rule_id'], 'largest_changed_rule_kind': changed_rule['largest_changed_rule_kind'], 'largest_changed_rule_index': int(changed_rule['largest_changed_rule_index']), 'largest_changed_rule_signed_logit_before': changed_rule['largest_changed_rule_signed_logit_before'], 'largest_changed_rule_signed_logit_after': changed_rule['largest_changed_rule_signed_logit_after'], 'largest_changed_rule_signed_logit_change_after_suppression': changed_rule['largest_changed_rule_signed_logit_change_after_suppression'], 'predicate_effect_channel': predicate_effect_channel, 'model_baseline_probability': baseline_probability, 'reference_model_probability': reference_probability, 'probability_after_predicate_suppression': suppressed_probability, 'probability_change_after_predicate_suppression': float(baseline_probability - suppressed_probability), 'model_baseline_logit': baseline_logit, 'logit_after_predicate_suppression': suppressed_logit, 'logit_change_after_predicate_suppression': float(baseline_logit - suppressed_logit), 'suppression_strength': suppression_strength, 'intervention_definition': 'sequence-level predicate truth forced toward zero', 'token_level_baseline_probability': baseline_probability, 'token_level_baseline_logit': baseline_logit})
    df = pd.DataFrame(rows)
    if not df.empty:
        df = df.sort_values(['sample_index', 'probability_change_after_predicate_suppression'], ascending=[True, False])
    df.to_csv(output_path, index=False)
    return df

def select_surviving_rules_from_ablation(ablation_df: pd.DataFrame, n_pos_rules: int, n_neg_rules: int, max_average_precision_improvement_allowed: float, min_surviving_rules: int, max_surviving_rules: int, min_mcc_drop: float=1e-08, min_f1_drop: float=1e-08, allow_min_rule_rescue: bool=False, min_positive_surviving_rules: int=1, min_negative_surviving_rules: int=1, use_grouped_pruning: bool=True) -> Tuple[np.ndarray, np.ndarray, pd.DataFrame]:

    if ablation_df.empty:
        return (np.ones(n_pos_rules, dtype=np.float32), np.ones(n_neg_rules, dtype=np.float32), ablation_df)
    df = ablation_df.copy()
    if 'combined_contribution_score' not in df.columns:
        df['combined_contribution_score'] = 0.35 * df.get('average_precision_drop_when_disabled', 0.0) + 0.35 * df.get('f1_drop_when_disabled', 0.0) + 0.3 * df.get('mcc_drop_when_disabled', 0.0)
    useful = ((df['mcc_drop_when_disabled'] > float(min_mcc_drop)) | (df['f1_drop_when_disabled'] > float(min_f1_drop))) & (df['average_precision_drop_when_disabled'] >= -float(max_average_precision_improvement_allowed))
    df['survives_pruning_rule'] = useful
    df['pruning_acceptance_rule'] = f'Keep only rules where disabling the rule lowers MCC or F1 on validation (ΔMCC > {float(min_mcc_drop):.3g} or ΔF1 > {float(min_f1_drop):.3g}), while disabling it does not improve average precision by more than {float(max_average_precision_improvement_allowed):.4f}. Then cap to the top {int(max_surviving_rules)} useful rules.'
    ranked = df.sort_values('combined_contribution_score', ascending=False).copy()
    surviving = ranked[ranked['survives_pruning_rule']].copy()
    max_keep = int(max(max_surviving_rules, 1))
    min_keep = int(max(min_surviving_rules, 0))
    if len(surviving) > max_keep:
        surviving = surviving.head(max_keep).copy()
    if allow_min_rule_rescue and len(surviving) < min_keep:
        rescue = ranked[~ranked.index.isin(surviving.index)].head(min_keep - len(surviving)).copy()
        surviving = pd.concat([surviving, rescue], axis=0)
        df['pruning_acceptance_rule'] = df['pruning_acceptance_rule'] + f' Rescue mode is ON, so top-ranked weak rules may be added until {min_keep} rules survive.'
    elif len(surviving) < min_keep:
        df['pruning_acceptance_rule'] = df['pruning_acceptance_rule'] + f' Requested minimum {min_keep} was not forced because rescue mode is OFF.'
    if bool(use_grouped_pruning):
        for polarity, min_count in [('positive', int(max(min_positive_surviving_rules, 0))), ('negative', int(max(min_negative_surviving_rules, 0)))]:
            if min_count <= 0:
                continue
            current = surviving[surviving['rule_kind'] == polarity]
            if len(current) >= min_count:
                continue
            candidates = ranked[(ranked['rule_kind'] == polarity) & ~ranked.index.isin(surviving.index)].head(min_count - len(current)).copy()
            if not candidates.empty:
                surviving = pd.concat([surviving, candidates], axis=0)
                df['pruning_acceptance_rule'] = df['pruning_acceptance_rule'] + f' Grouped pruning rescue added top-ranked {polarity} rule(s) to keep at least {min_count} {polarity} rule(s).'
    if len(surviving) > max_keep:
        protected_indices = []
        for polarity, min_count in [('positive', int(max(min_positive_surviving_rules, 0))), ('negative', int(max(min_negative_surviving_rules, 0)))]:
            protected_indices.extend(surviving[surviving['rule_kind'] == polarity].sort_values('combined_contribution_score', ascending=False).head(min_count).index.tolist())
        protected = surviving[surviving.index.isin(protected_indices)]
        remaining_slots = max(max_keep - len(protected), 0)
        unprotected = surviving[~surviving.index.isin(protected.index)]
        unprotected = unprotected.sort_values('combined_contribution_score', ascending=False).head(remaining_slots)
        surviving = pd.concat([protected, unprotected], axis=0)
    pos_mask = np.zeros(n_pos_rules, dtype=np.float32)
    neg_mask = np.zeros(n_neg_rules, dtype=np.float32)
    for _, row in surviving.iterrows():
        rule_kind = str(row['rule_kind'])
        rule_index = int(row['rule_index'])
        if rule_kind == 'positive' and 0 <= rule_index < n_pos_rules:
            pos_mask[rule_index] = 1.0
        elif rule_kind == 'negative' and 0 <= rule_index < n_neg_rules:
            neg_mask[rule_index] = 1.0
    df['survives_final_pruning_mask'] = False
    for index, row in df.iterrows():
        if row['rule_kind'] == 'positive':
            df.loc[index, 'survives_final_pruning_mask'] = bool(pos_mask[int(row['rule_index'])] > 0.5)
        else:
            df.loc[index, 'survives_final_pruning_mask'] = bool(neg_mask[int(row['rule_index'])] > 0.5)
    df['grouped_pruning_enabled'] = bool(use_grouped_pruning)
    df['min_positive_surviving_rules'] = int(max(min_positive_surviving_rules, 0))
    df['min_negative_surviving_rules'] = int(max(min_negative_surviving_rules, 0))
    return (pos_mask, neg_mask, df)

def save_learned_rules(model: RulePepModel, predicate_names: List[str], output_path: str, selection_threshold: float, max_literals_per_rule: int) -> pd.DataFrame:
    model.eval()
    rows = []
    pos_confidence = torch.sigmoid(model.pos_rule_confidence_logits).detach().cpu().numpy()
    neg_confidence = torch.sigmoid(model.neg_rule_confidence_logits).detach().cpu().numpy()
    pos_gates = torch.sigmoid(model.pos_rule_gate_logits).detach().cpu().numpy()
    neg_gates = torch.sigmoid(model.neg_rule_gate_logits).detach().cpu().numpy()
    pos_weights = F.softplus(model.pos_rule_weight_raw).detach().cpu().numpy()
    neg_weights = F.softplus(model.neg_rule_weight_raw).detach().cpu().numpy()
    pos_active = model.positive_rule_active_mask.detach().cpu().numpy()
    neg_active = model.negative_rule_active_mask.detach().cpu().numpy()
    pos_block = torch.sigmoid(model.positive_blocked_by_negative_logits).detach().cpu().numpy()
    neg_block = torch.sigmoid(model.negative_blocked_by_positive_logits).detach().cpu().numpy()
    for rule_index in range(model.n_pos_rules):
        rule_text, _ = describe_rule(model=model, rule_kind='positive', rule_index=rule_index, predicate_names=predicate_names, selection_threshold=selection_threshold, max_literals=max_literals_per_rule, predicate_values=None)
        rows.append({'rule_id': f'positive_rule_{rule_index + 1}', 'rule_type': 'positive-class logical rule', 'consequent': 'PositiveClass(p)', 'rule': rule_text, 'rule_active': bool(pos_active[rule_index] > 0.5), 'rule_gate': float(pos_gates[rule_index]), 'rule_confidence': float(pos_confidence[rule_index]), 'rule_weight': float(pos_weights[rule_index]), 'max_exception_blocked_by_opposite_rule': float(pos_block[rule_index].max()) if pos_block.shape[1] else 0.0, 'mean_exception_blocked_by_opposite_rule': float(pos_block[rule_index].mean()) if pos_block.shape[1] else 0.0})
    for rule_index in range(model.n_neg_rules):
        rule_text, _ = describe_rule(model=model, rule_kind='negative', rule_index=rule_index, predicate_names=predicate_names, selection_threshold=selection_threshold, max_literals=max_literals_per_rule, predicate_values=None)
        rows.append({'rule_id': f'negative_rule_{rule_index + 1}', 'rule_type': 'negative-class logical rule', 'consequent': 'NegativeClass(p)', 'rule': rule_text, 'rule_active': bool(neg_active[rule_index] > 0.5), 'rule_gate': float(neg_gates[rule_index]), 'rule_confidence': float(neg_confidence[rule_index]), 'rule_weight': float(neg_weights[rule_index]), 'max_exception_blocked_by_opposite_rule': float(neg_block[rule_index].max()) if neg_block.shape[1] else 0.0, 'mean_exception_blocked_by_opposite_rule': float(neg_block[rule_index].mean()) if neg_block.shape[1] else 0.0})
    df = pd.DataFrame(rows)
    if 'rule_active' in df.columns:
        df = df.sort_values(['rule_active', 'rule_confidence'], ascending=[False, False])
    else:
        df = df.sort_values('rule_confidence', ascending=False)
    df.to_csv(output_path, index=False)
    return df

def save_predicate_details(model: RulePepModel, initializer: PredicateInitializer, output_path: str) -> pd.DataFrame:
    model.eval()
    thresholds = model.predicate_thresholds.detach().cpu().numpy()
    temperatures = (F.softplus(model.predicate_temperature_raw) + model.min_temperature).detach().cpu().numpy()
    rows = []
    for i, name in enumerate(initializer.predicate_names):
        rows.append({'predicate': name, 'source': initializer.predicate_sources[i], 'learned_threshold': float(thresholds[i]), 'learned_temperature': float(temperatures[i]), 'description': 'Trainable learned latent predicate derived from the ESM-2 representation space'})
    df = pd.DataFrame(rows)
    df.to_csv(output_path, index=False)
    return df

def save_rule_ablation_importance(model: RulePepModel, x_val: np.ndarray, y_val: np.ndarray, base_val_probabilities: np.ndarray, threshold: float, output_path: str, batch_size: int, device: torch.device, max_average_precision_improvement_after_disabling: float=0.01, min_mcc_drop: float=1e-08, min_f1_drop: float=1e-08) -> pd.DataFrame:

    base_metrics = compute_metrics(y_true=y_val, y_prob=base_val_probabilities, threshold=threshold)
    rows = []
    for rule_index in range(model.n_pos_rules):
        ablated_prob = predict_probabilities(model=model, embeddings=x_val, batch_size=batch_size, device=device, disabled_rule=('positive', rule_index))
        metrics = compute_metrics(y_true=y_val, y_prob=ablated_prob, threshold=threshold)
        rows.append({'rule_id': f'positive_rule_{rule_index + 1}', 'rule_kind': 'positive', 'rule_index': int(rule_index), 'base_average_precision': base_metrics['average_precision'], 'ablated_average_precision': metrics['average_precision'], 'average_precision_drop_when_disabled': base_metrics['average_precision'] - metrics['average_precision'], 'base_f1': base_metrics['f1'], 'ablated_f1': metrics['f1'], 'f1_drop_when_disabled': base_metrics['f1'] - metrics['f1'], 'base_mcc': base_metrics['mcc'], 'ablated_mcc': metrics['mcc'], 'mcc_drop_when_disabled': base_metrics['mcc'] - metrics['mcc']})
    for rule_index in range(model.n_neg_rules):
        ablated_prob = predict_probabilities(model=model, embeddings=x_val, batch_size=batch_size, device=device, disabled_rule=('negative', rule_index))
        metrics = compute_metrics(y_true=y_val, y_prob=ablated_prob, threshold=threshold)
        rows.append({'rule_id': f'negative_rule_{rule_index + 1}', 'rule_kind': 'negative', 'rule_index': int(rule_index), 'base_average_precision': base_metrics['average_precision'], 'ablated_average_precision': metrics['average_precision'], 'average_precision_drop_when_disabled': base_metrics['average_precision'] - metrics['average_precision'], 'base_f1': base_metrics['f1'], 'ablated_f1': metrics['f1'], 'f1_drop_when_disabled': base_metrics['f1'] - metrics['f1'], 'base_mcc': base_metrics['mcc'], 'ablated_mcc': metrics['mcc'], 'mcc_drop_when_disabled': base_metrics['mcc'] - metrics['mcc']})
    df = pd.DataFrame(rows)
    if 'mcc_drop_when_disabled' in df.columns:
        df['combined_contribution_score'] = 0.35 * df['average_precision_drop_when_disabled'] + 0.35 * df['f1_drop_when_disabled'] + 0.3 * df['mcc_drop_when_disabled']
        df['passes_conservative_acceptance'] = ((df['mcc_drop_when_disabled'] > float(min_mcc_drop)) | (df['f1_drop_when_disabled'] > float(min_f1_drop))) & (df['average_precision_drop_when_disabled'] >= -float(max_average_precision_improvement_after_disabling))
        df['acceptance_rule'] = f'Keep if disabling the rule lowers MCC or F1 on validation (ΔMCC > {float(min_mcc_drop):.3g} or ΔF1 > {float(min_f1_drop):.3g}), while disabling it does not improve average precision by more than {float(max_average_precision_improvement_after_disabling):.4f}.'
        df = df.sort_values('combined_contribution_score', ascending=False)
    else:
        df = df.sort_values('average_precision_drop_when_disabled', ascending=False)
    try:
        df.to_csv(output_path, index=False)
    except PermissionError:
        import datetime
        root, ext = os.path.splitext(output_path)
        fallback_path = f"{root}_unlocked_{datetime.datetime.now().strftime('%Y%m%d_%H%M%S')}{ext}"
        print(f'Could not write {output_path!r} because it is open/locked. Writing fallback: {fallback_path}')
        df.to_csv(fallback_path, index=False)
    return df