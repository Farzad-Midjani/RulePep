

from __future__ import annotations

import re
import warnings
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .config import STANDARD_AA

def sanitize_sequence(seq: str) -> str:




    seq = str(seq)
    seq = ''.join(re.findall('[A-Za-z]', seq)).upper()
    seq = ''.join((aa if aa in STANDARD_AA else 'X' for aa in seq))
    return seq

def is_valid_sequence(seq: str, min_len: int=2, max_len: int=200) -> bool:
    return min_len <= len(seq) <= max_len

def auto_detect_sequence_column(df: pd.DataFrame, preferred: str) -> str:
    if preferred in df.columns:
        return preferred
    preferred_lower = preferred.lower()
    for col in df.columns:
        if str(col).lower() == preferred_lower:
            return col
    best_col = None
    best_score = -1.0
    for col in df.columns:
        values = df[col].dropna().astype(str).head(100).tolist()
        if not values:
            continue
        valid = 0
        total = 0
        for value in values:
            seq = sanitize_sequence(value)
            if len(seq) == 0:
                continue
            total += 1
            aa_fraction = sum((aa in STANDARD_AA or aa == 'X' for aa in seq)) / len(seq)
            if aa_fraction > 0.8 and is_valid_sequence(seq):
                valid += 1
        score = valid / max(total, 1)
        if score > best_score:
            best_score = score
            best_col = col
    if best_col is None:
        raise ValueError(f'Could not detect sequence column. Please provide --sequence_column. Available columns: {list(df.columns)}')
    warnings.warn(f"Column '{preferred}' was not found. Auto-detected sequence column: '{best_col}'.")
    return best_col

def load_sequences_from_excel(path: str, sequence_column: str) -> List[str]:
    df = pd.read_excel(path)
    column = auto_detect_sequence_column(df, sequence_column)
    sequences = []
    for raw_seq in df[column].dropna().astype(str).tolist():
        seq = sanitize_sequence(raw_seq)
        if is_valid_sequence(seq):
            sequences.append(seq)
    if not sequences:
        raise ValueError(f'No valid peptide sequences found in: {path}')
    return sequences

def remove_exact_duplicate_sequences(sequences: List[str], labels: np.ndarray) -> Tuple[List[str], np.ndarray]:






    seq_to_labels: Dict[str, List[int]] = {}
    for seq, label in zip(sequences, labels):
        seq_to_labels.setdefault(seq, []).append(int(label))
    cleaned_sequences = []
    cleaned_labels = []
    conflict_count = 0
    duplicate_count = 0
    for seq, seq_labels in seq_to_labels.items():
        unique_labels = sorted(set(seq_labels))
        if len(seq_labels) > 1:
            duplicate_count += len(seq_labels) - 1
        if len(unique_labels) > 1:
            conflict_count += 1
            continue
        cleaned_sequences.append(seq)
        cleaned_labels.append(unique_labels[0])
    if duplicate_count > 0:
        print(f'Removed exact duplicate copies: {duplicate_count}')
    if conflict_count > 0:
        print(f'Removed conflicting duplicate sequences: {conflict_count}')
    return (cleaned_sequences, np.array(cleaned_labels, dtype=np.int64))

class EmbeddingDataset(Dataset):

    def __init__(self, embeddings: np.ndarray, labels: np.ndarray):
        self.embeddings = torch.tensor(embeddings, dtype=torch.float32)
        self.labels = torch.tensor(labels, dtype=torch.float32)

    def __len__(self) -> int:
        return len(self.labels)

    def __getitem__(self, index: int):
        return (self.embeddings[index], self.labels[index])

def compute_inverse_frequency_class_weights(labels: np.ndarray) -> Tuple[np.ndarray, Dict[str, float]]:

    labels_int = np.asarray(labels).astype(int)
    total = int(len(labels_int))
    positives = int(np.sum(labels_int == 1))
    negatives = int(np.sum(labels_int == 0))
    if positives == 0 or negatives == 0:
        raise ValueError('Training split must contain both positive and negative examples.')
    positive_weight = total / (2.0 * positives)
    negative_weight = total / (2.0 * negatives)
    sample_weights = np.where(labels_int == 1, positive_weight, negative_weight).astype(np.float32)
    report = {'train_total': float(total), 'train_positives': float(positives), 'train_negatives': float(negatives), 'train_positive_fraction': float(positives / total), 'train_negative_fraction': float(negatives / total), 'positive_sample_weight': float(positive_weight), 'negative_sample_weight': float(negative_weight), 'negative_to_positive_ratio': float(negatives / positives)}
    return (sample_weights, report)

def summarize_split_distribution(labels: np.ndarray) -> Dict[str, float]:
    labels_int = np.asarray(labels).astype(int)
    total = int(len(labels_int))
    positives = int(np.sum(labels_int == 1))
    negatives = int(np.sum(labels_int == 0))
    return {'total': float(total), 'positives': float(positives), 'negatives': float(negatives), 'positive_fraction': float(positives / max(total, 1)), 'negative_fraction': float(negatives / max(total, 1)), 'negative_to_positive_ratio': float(negatives / max(positives, 1))}
