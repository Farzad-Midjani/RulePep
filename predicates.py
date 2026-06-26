

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

def l2_normalize_np(x: np.ndarray, eps: float=1e-08) -> np.ndarray:
    norm = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.clip(norm, eps, None)

def cosine_similarity_matrix(x: np.ndarray, centers: np.ndarray) -> np.ndarray:
    return l2_normalize_np(x) @ l2_normalize_np(centers).T

def softplus_inverse_np(x: np.ndarray, eps: float=1e-06) -> np.ndarray:
    x = np.maximum(x, eps)
    return np.log(np.expm1(x))

@dataclass
class PredicateInitializer:

    scaler: StandardScaler
    pca: PCA
    prototype_centers: np.ndarray
    predicate_thresholds: np.ndarray
    predicate_temperatures: np.ndarray
    predicate_names: List[str]
    predicate_sources: List[str]
    n_pos_predicates: int
    n_neg_predicates: int
    latent_dim: int

    def transform_embeddings(self, embeddings: np.ndarray) -> np.ndarray:
        return self.scaler.transform(embeddings).astype(np.float32)

def select_hybrid_predicate_centers(class_z: np.ndarray, other_z: np.ndarray, n_centers: int, random_state: int, kmeans_fraction: float=0.65) -> np.ndarray:

    class_z = np.asarray(class_z, dtype=np.float32)
    other_z = np.asarray(other_z, dtype=np.float32)
    n_centers = int(max(n_centers, 0))
    if n_centers <= 0:
        return np.zeros((0, class_z.shape[1]), dtype=np.float32)
    if len(class_z) == 0:
        raise ValueError('Cannot initialize predicate centers from an empty class split.')
    n_centers = min(n_centers, len(class_z))
    if n_centers == 1:
        return class_z[[0]].astype(np.float32)
    n_kmeans = int(round(n_centers * float(kmeans_fraction)))
    n_kmeans = min(max(n_kmeans, 1), n_centers)
    n_boundary = n_centers - n_kmeans
    centers = []
    if n_kmeans > 0:
        kmeans = KMeans(n_clusters=n_kmeans, n_init=30, random_state=random_state)
        kmeans.fit(class_z)
        centers.append(kmeans.cluster_centers_.astype(np.float32))
    if n_boundary > 0:
        class_center = class_z.mean(axis=0, keepdims=True)
        other_center = other_z.mean(axis=0, keepdims=True) if len(other_z) else class_center
        dist_to_other = np.linalg.norm(class_z - other_center, axis=1)
        dist_to_class = np.linalg.norm(class_z - class_center, axis=1)
        hard_score = -standardize_1d(dist_to_other) + 0.45 * standardize_1d(dist_to_class)
        selected = []
        selected_vectors = []
        order = np.argsort(-hard_score)
        candidate_vectors = class_z
        candidate_norms = np.linalg.norm(candidate_vectors, axis=1, keepdims=True) + 1e-08
        candidate_unit = candidate_vectors / candidate_norms
        for _ in range(n_boundary):
            best_idx = None
            best_score = -1e+18
            for idx in order:
                idx = int(idx)
                if idx in selected:
                    continue
                if selected_vectors:
                    selected_stack = np.vstack(selected_vectors)
                    selected_unit = selected_stack / (np.linalg.norm(selected_stack, axis=1, keepdims=True) + 1e-08)
                    redundancy = float(np.max(candidate_unit[idx:idx + 1] @ selected_unit.T))
                else:
                    redundancy = 0.0
                score = float(hard_score[idx]) - 0.35 * redundancy
                if score > best_score:
                    best_score = score
                    best_idx = idx
            if best_idx is None:
                break
            selected.append(int(best_idx))
            selected_vectors.append(class_z[int(best_idx)])
        if selected_vectors:
            centers.append(np.vstack(selected_vectors).astype(np.float32))
    result = np.vstack(centers).astype(np.float32) if centers else class_z[:n_centers].astype(np.float32)
    if result.shape[0] < n_centers:
        needed = n_centers - result.shape[0]
        result = np.vstack([result, class_z[:needed]]).astype(np.float32)
    return result[:n_centers].astype(np.float32)

def standardize_1d(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64).reshape(-1)
    std = float(np.std(values))
    if std < 1e-08:
        return np.zeros_like(values)
    return (values - float(np.mean(values))) / std

def build_predicate_initializer(train_embeddings: np.ndarray, train_labels: np.ndarray, n_pos_predicates: int, n_neg_predicates: int, latent_dim: int, random_state: int) -> PredicateInitializer:

    scaler = StandardScaler()
    x_scaled = scaler.fit_transform(train_embeddings).astype(np.float32)
    max_latent_dim = min(x_scaled.shape[0] - 1, x_scaled.shape[1])
    latent_dim = min(latent_dim, max_latent_dim)
    latent_dim = max(2, latent_dim)
    pca = PCA(n_components=latent_dim, random_state=random_state)
    z = pca.fit_transform(x_scaled).astype(np.float32)
    pos_z = z[train_labels == 1]
    neg_z = z[train_labels == 0]
    if len(pos_z) == 0 or len(neg_z) == 0:
        raise ValueError('Training split must contain both positive and negative examples.')
    n_pos = min(n_pos_predicates, len(pos_z))
    n_neg = min(n_neg_predicates, len(neg_z))
    print(f'Initializing {n_pos} positive-seeded learned latent predicates')
    print(f'Initializing {n_neg} negative-seeded learned latent predicates')
    print(f'Latent neural adapter dimension: {latent_dim}')
    pos_centers = select_hybrid_predicate_centers(class_z=pos_z, other_z=neg_z, n_centers=n_pos, random_state=random_state, kmeans_fraction=0.65)
    neg_centers = select_hybrid_predicate_centers(class_z=neg_z, other_z=pos_z, n_centers=n_neg, random_state=random_state + 17, kmeans_fraction=0.65)
    prototype_centers = np.vstack([pos_centers, neg_centers]).astype(np.float32)
    all_similarity = cosine_similarity_matrix(z, prototype_centers)
    thresholds = []
    temperatures = []
    for i in range(n_pos):
        sim_to_pos = all_similarity[train_labels == 1, i]
        sim_to_neg = all_similarity[train_labels == 0, i]
        threshold = 0.5 * (np.median(sim_to_pos) + np.median(sim_to_neg))
        iqr = np.percentile(all_similarity[:, i], 75) - np.percentile(all_similarity[:, i], 25)
        temperature = max(0.05, 0.5 * float(iqr))
        thresholds.append(float(threshold))
        temperatures.append(float(temperature))
    offset = n_pos
    for j in range(n_neg):
        index = offset + j
        sim_to_neg = all_similarity[train_labels == 0, index]
        sim_to_pos = all_similarity[train_labels == 1, index]
        threshold = 0.5 * (np.median(sim_to_neg) + np.median(sim_to_pos))
        iqr = np.percentile(all_similarity[:, index], 75) - np.percentile(all_similarity[:, index], 25)
        temperature = max(0.05, 0.5 * float(iqr))
        thresholds.append(float(threshold))
        temperatures.append(float(temperature))
    predicate_names = []
    predicate_sources = []
    for i in range(n_pos):
        predicate_names.append(f'learned_latent_predicate_{i + 1}')
        predicate_sources.append('hybrid_ESM_predicate_bank_positive_seed')
    for j in range(n_neg):
        predicate_names.append(f'learned_latent_predicate_{n_pos + j + 1}')
        predicate_sources.append('hybrid_ESM_predicate_bank_negative_seed')
    return PredicateInitializer(scaler=scaler, pca=pca, prototype_centers=prototype_centers.astype(np.float32), predicate_thresholds=np.array(thresholds, dtype=np.float32), predicate_temperatures=np.array(temperatures, dtype=np.float32), predicate_names=predicate_names, predicate_sources=predicate_sources, n_pos_predicates=n_pos, n_neg_predicates=n_neg, latent_dim=latent_dim)
