from __future__ import annotations

import os

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

from .data import (
    EmbeddingDataset,
    compute_inverse_frequency_class_weights,
)
from .evaluation import (
    compute_metrics,
    find_best_validation_threshold,
    predict_probabilities,
)
from .model import RulePepModel
from .utils import weighted_mean_tensor

def pairwise_logit_ranking_loss(logits: torch.Tensor, labels: torch.Tensor, margin: float=0.15) -> torch.Tensor:

    labels = labels.float().reshape(-1)
    logits = logits.reshape(-1)
    pos_logits = logits[labels > 0.5]
    neg_logits = logits[labels <= 0.5]
    if pos_logits.numel() == 0 or neg_logits.numel() == 0:
        return logits.new_tensor(0.0)
    differences = pos_logits.unsqueeze(1) - neg_logits.unsqueeze(0)
    return F.softplus(float(margin) - differences).mean()

def make_batch_class_weights(labels: torch.Tensor, positive_weight: float, negative_weight: float) -> torch.Tensor:

    return torch.where(labels > 0.5, torch.full_like(labels, float(positive_weight)), torch.full_like(labels, float(negative_weight)))

def train_model(model: RulePepModel, x_train: np.ndarray, y_train: np.ndarray, x_val: np.ndarray, y_val: np.ndarray, args, device: torch.device) -> RulePepModel:
    model.to(device)
    train_dataset = EmbeddingDataset(x_train, y_train)
    class_balance_mode = getattr(args, 'class_balance_mode', 'weighted_loss')
    if getattr(args, 'use_class_weight', False):
        class_balance_mode = 'weighted_loss'
    valid_balance_modes = {'none', 'weighted_loss', 'weighted_sampler', 'weighted_loss_and_sampler'}
    if class_balance_mode not in valid_balance_modes:
        raise ValueError(f'Unknown class_balance_mode: {class_balance_mode}. Valid values: {sorted(valid_balance_modes)}')
    sample_weights_np, class_balance_report = compute_inverse_frequency_class_weights(y_train)
    positive_sample_weight = class_balance_report['positive_sample_weight']
    negative_sample_weight = class_balance_report['negative_sample_weight']
    use_weighted_loss = class_balance_mode in {'weighted_loss', 'weighted_loss_and_sampler'}
    use_weighted_sampler = class_balance_mode in {'weighted_sampler', 'weighted_loss_and_sampler'}
    if use_weighted_sampler:
        sampler_generator = torch.Generator()
        sampler_generator.manual_seed(args.seed)
        train_sampler = WeightedRandomSampler(weights=torch.as_tensor(sample_weights_np, dtype=torch.double), num_samples=len(sample_weights_np), replacement=True, generator=sampler_generator)
        train_loader = DataLoader(train_dataset, batch_size=args.train_batch_size, sampler=train_sampler, shuffle=False, drop_last=False)
    else:
        train_loader = DataLoader(train_dataset, batch_size=args.train_batch_size, shuffle=True, drop_last=False)
    print(f'Class balance mode: {class_balance_mode}')
    print(f"Training class balance weights: positive={positive_sample_weight:.4f}, negative={negative_sample_weight:.4f}, negative/positive ratio={class_balance_report['negative_to_positive_ratio']:.4f}")
    classification_loss_fn = nn.BCEWithLogitsLoss(reduction='none')
    adapter_params = []
    predicate_params = []
    logic_params = []
    predicate_parameter_names = {'prototype_vectors', 'predicate_thresholds', 'predicate_temperature_raw'}
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        if name.startswith('adapter.'):
            adapter_params.append(parameter)
        elif name in predicate_parameter_names:
            predicate_params.append(parameter)
        else:
            logic_params.append(parameter)
    optimizer_groups = []
    if adapter_params:
        optimizer_groups.append({'params': adapter_params, 'lr': float(args.lr) * float(getattr(args, 'adapter_lr_multiplier', 0.35)), 'weight_decay': float(args.weight_decay), 'name': 'adapter'})
    if predicate_params:
        optimizer_groups.append({'params': predicate_params, 'lr': float(args.lr) * float(getattr(args, 'predicate_lr_multiplier', 0.5)), 'weight_decay': float(args.weight_decay), 'name': 'predicates'})
    if logic_params:
        optimizer_groups.append({'params': logic_params, 'lr': float(args.lr), 'weight_decay': float(args.weight_decay), 'name': 'logic'})
    optimizer = torch.optim.AdamW(optimizer_groups, lr=args.lr, weight_decay=args.weight_decay)
    lr_scheduler = None
    if not getattr(args, 'disable_lr_scheduler', False):
        lr_scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='max', factor=float(getattr(args, 'lr_scheduler_factor', 0.5)), patience=int(getattr(args, 'lr_scheduler_patience', 12)), min_lr=float(getattr(args, 'min_lr', 1e-05)))
    best_state = None
    best_val_score = -np.inf
    best_epoch = -1
    epochs_without_improvement = 0
    training_history_rows = []
    checkpoint_ensemble_candidates = []
    use_checkpoint_ensemble = not getattr(args, 'disable_checkpoint_ensemble', False) and int(getattr(args, 'checkpoint_ensemble_size', 1)) > 1
    checkpoint_ensemble_size = max(int(getattr(args, 'checkpoint_ensemble_size', 1)), 1)
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        for batch_embeddings, batch_labels in train_loader:
            batch_embeddings = batch_embeddings.to(device)
            batch_labels = batch_labels.to(device)
            outputs = model(batch_embeddings)
            batch_sample_weights = None
            if use_weighted_loss:
                batch_sample_weights = make_batch_class_weights(labels=batch_labels, positive_weight=positive_sample_weight, negative_weight=negative_sample_weight)
            label_smoothing = float(getattr(args, 'label_smoothing', 0.0))
            if label_smoothing > 0.0:
                smooth = min(max(label_smoothing, 0.0), 0.45)
                classification_targets = batch_labels * (1.0 - smooth) + 0.5 * smooth
            else:
                classification_targets = batch_labels
            classification_loss_values = classification_loss_fn(outputs['logit'], classification_targets)
            classification_loss = weighted_mean_tensor(classification_loss_values, sample_weights=batch_sample_weights)
            rule_losses = model.logical_regularization_loss(outputs=outputs, labels=batch_labels, sample_weights=batch_sample_weights)
            evidence_alignment_loss = rule_losses['positive_evidence_loss'] + rule_losses['negative_evidence_loss']
            sparsity_loss = rule_losses['selection_sparsity_loss'] + args.lambda_confidence_sparsity * rule_losses['confidence_sparsity_loss']
            ranking_loss = pairwise_logit_ranking_loss(logits=outputs['logit'], labels=batch_labels, margin=float(getattr(args, 'pairwise_ranking_margin', 0.15)))
            total_loss = classification_loss + args.lambda_pairwise_ranking * ranking_loss + args.lambda_evidence * evidence_alignment_loss + args.lambda_contradiction * rule_losses['contradiction_loss'] + args.lambda_residual_rule_proof * rule_losses['residual_rule_proof_loss'] + args.lambda_existential_rule_proof * rule_losses['existential_rule_proof_loss'] + args.lambda_predicate_group * rule_losses['predicate_group_loss'] + args.lambda_predicate_contradiction * rule_losses['predicate_contradiction_loss'] + args.lambda_predicate_diversity * rule_losses['predicate_diversity_loss'] + args.lambda_rule_diversity * rule_losses['rule_diversity_loss'] + args.lambda_sparsity * sparsity_loss + args.lambda_binarization * rule_losses['binarization_loss'] + args.lambda_rule_exception_sparsity * rule_losses['exception_sparsity_loss'] + args.lambda_rule_interaction_sparsity * rule_losses['interaction_sparsity_loss'] + args.lambda_meta_rule_sparsity * rule_losses['meta_rule_sparsity_loss'] + args.lambda_tnorm_regularization * rule_losses['tnorm_regularization_loss'] + args.lambda_logit_l2 * rule_losses['logit_l2_loss'] + args.lambda_rule_polarity_balance * rule_losses['rule_polarity_balance_loss'] + args.lambda_predicate_residual * rule_losses['predicate_residual_loss'] + args.lambda_predicate_usage * rule_losses['predicate_usage_loss'] + args.lambda_rule_coverage * rule_losses['rule_coverage_loss']
            optimizer.zero_grad()
            total_loss.backward()
            if args.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
            optimizer.step()
            epoch_loss += float(total_loss.item()) * len(batch_labels)
        train_prob = predict_probabilities(model=model, embeddings=x_train, batch_size=args.train_batch_size, device=device)
        val_prob = predict_probabilities(model=model, embeddings=x_val, batch_size=args.train_batch_size, device=device)
        train_metrics = compute_metrics(y_true=y_train, y_prob=train_prob, threshold=0.5)
        epoch_val_threshold = find_best_validation_threshold(y_true=y_val, y_prob=val_prob, min_threshold=args.min_threshold, max_threshold=args.max_threshold, min_recall=args.min_threshold_recall, min_specificity=args.min_threshold_specificity, stability_band=args.threshold_stability_band, recall_priority=args.threshold_recall_priority)
        val_metrics = compute_metrics(y_true=y_val, y_prob=val_prob, threshold=epoch_val_threshold)

        def _safe_metric(name: str, default: float=0.0) -> float:
            value = float(val_metrics.get(name, default))
            return default if not np.isfinite(value) else value
        val_average_precision = _safe_metric('average_precision')
        val_auc = _safe_metric('roc_auc')
        if getattr(args, 'checkpoint_metric', 'composite') == 'composite':
            val_selection_score = 0.3 * val_average_precision + 0.25 * val_auc + 0.2 * max(_safe_metric('mcc', -1.0), -1.0) + 0.1 * _safe_metric('f1') + 0.1 * _safe_metric('balanced_accuracy') + 0.05 * min(_safe_metric('recall_positive'), _safe_metric('specificity_recall_negative'))
        else:
            val_selection_score = val_average_precision
        overfit_gap = max(float(train_metrics['mcc'] - val_metrics['mcc']), 0.0)
        val_selection_score = float(val_selection_score) - float(getattr(args, 'checkpoint_overfit_penalty', 0.01)) * overfit_gap
        if lr_scheduler is not None:
            lr_scheduler.step(float(val_selection_score))
        mean_epoch_loss = epoch_loss / max(len(train_dataset), 1)
        training_history_rows.append({'epoch': epoch, 'loss': float(mean_epoch_loss), 'train_accuracy': train_metrics['accuracy'], 'train_precision': train_metrics['precision'], 'train_recall': train_metrics['recall'], 'train_f1': train_metrics['f1'], 'train_average_precision': train_metrics['average_precision'], 'train_roc_auc': train_metrics['roc_auc'], 'train_mcc': train_metrics['mcc'], 'val_accuracy': val_metrics['accuracy'], 'val_precision': val_metrics['precision'], 'val_recall': val_metrics['recall'], 'val_f1': val_metrics['f1'], 'val_average_precision': val_metrics['average_precision'], 'val_roc_auc': val_metrics['roc_auc'], 'val_mcc': val_metrics['mcc'], 'val_selected_threshold': float(epoch_val_threshold), 'val_selection_score': float(val_selection_score), 'train_val_mcc_gap': float(overfit_gap)})
        current_state = None
        early_stop_min_delta = float(getattr(args, 'early_stop_min_delta', 0.0001))
        if val_selection_score > best_val_score + early_stop_min_delta:
            best_val_score = val_selection_score
            best_epoch = epoch
            current_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
            best_state = current_state
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
        if use_checkpoint_ensemble:
            min_ensemble_epoch = int(max(getattr(args, 'checkpoint_ensemble_min_epoch', 1), 1))
            if epoch >= min_ensemble_epoch:
                if current_state is None:
                    current_state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
                checkpoint_ensemble_candidates.append({'epoch': int(epoch), 'score': float(val_selection_score), 'state_dict': current_state})
                checkpoint_ensemble_candidates = sorted(checkpoint_ensemble_candidates, key=lambda item: item['score'], reverse=True)[:checkpoint_ensemble_size]
        if epoch == 1 or epoch % args.print_every == 0:
            print(f"Epoch {epoch:04d} | loss={mean_epoch_loss:.4f} | train_acc={train_metrics['accuracy']:.4f} | train_prec={train_metrics['precision']:.4f} | train_rec={train_metrics['recall']:.4f} | train_f1={train_metrics['f1']:.4f} | val_acc={val_metrics['accuracy']:.4f} | val_prec={val_metrics['precision']:.4f} | val_rec={val_metrics['recall']:.4f} | val_f1={val_metrics['f1']:.4f} | val_AP={val_metrics['average_precision']:.4f} | val_AUC={val_metrics['roc_auc']:.4f} | val_MCC={val_metrics['mcc']:.4f} | val_thr={epoch_val_threshold:.4f} | val_score={val_selection_score:.4f}")
        min_epochs = int(max(getattr(args, 'min_epochs', 1), 1))
        if epoch >= min_epochs and epochs_without_improvement >= args.patience:
            print(f'Early stopping at epoch {epoch}. Best epoch: {best_epoch}.')
            break
    training_history_path = os.path.join(args.output_dir, getattr(args, 'training_history_filename', 'training_history.csv'))
    pd.DataFrame(training_history_rows).to_csv(training_history_path, index=False)
    print(f'Saved training history to: {training_history_path}')
    if best_state is not None:
        model.load_state_dict(best_state)
    if use_checkpoint_ensemble and checkpoint_ensemble_candidates:
        checkpoint_ensemble_candidates = sorted(checkpoint_ensemble_candidates, key=lambda item: item['score'], reverse=True)[:checkpoint_ensemble_size]
        model._checkpoint_ensemble_states = checkpoint_ensemble_candidates
        model._checkpoint_ensemble_report = {'enabled': True, 'size': int(len(checkpoint_ensemble_candidates)), 'epochs': [int(item['epoch']) for item in checkpoint_ensemble_candidates], 'scores': [float(item['score']) for item in checkpoint_ensemble_candidates], 'min_epoch': int(max(getattr(args, 'checkpoint_ensemble_min_epoch', 1), 1)), 'note': 'Prediction averages logits from mature validation-selected neurosymbolic checkpoints; very early checkpoints are excluded.'}
    else:
        model._checkpoint_ensemble_states = []
        model._checkpoint_ensemble_report = {'enabled': False, 'size': 1, 'epochs': [int(best_epoch)] if best_epoch > 0 else [], 'scores': [float(best_val_score)] if np.isfinite(best_val_score) else [], 'note': 'Single best validation checkpoint used.'}
    return model