

from __future__ import annotations

import os
import warnings
from typing import Dict, List

import numpy as np
import torch

from .config import ESM_FINAL_LAYER, ESM_MODEL_NAME, ESM_POOLING, ESM_REPR_LAYERS


def embedding_cache_stem() -> str:
    layers = "-".join(str(layer) for layer in ESM_REPR_LAYERS)
    return f"{ESM_MODEL_NAME}_layers{layers}_stats"


def read_npz_scalar(cache, key: str, default=None):
    if key not in cache.files:
        return default
    value = cache[key]
    if getattr(value, "shape", None) == ():
        return value.item()
    try:
        return value.tolist()
    except Exception:
        return value


def load_local_esm2_model(model_path: str):

    if not model_path:
        raise ValueError("--esm_model_path must point to esm2_t30_150M_UR50D.pt.")
    if not os.path.isfile(model_path):
        raise FileNotFoundError(
            "The local ESM-2 checkpoint was not found:\n"
            f"    {model_path}\n"
            "Pass --esm_model_path with the correct path."
        )

    try:
        import esm
    except ImportError as exc:
        raise ImportError(
            "The fair-esm package is required. Install it with: pip install fair-esm"
        ) from exc

    print(f"Loading {ESM_MODEL_NAME} from: {model_path}")
    try:
        model, alphabet = esm.pretrained.load_model_and_alphabet_local(model_path)
    except FileNotFoundError as exc:
        if "contact-regression" not in str(exc):
            raise
        if not hasattr(esm.pretrained, "load_model_and_alphabet_core"):
            raise RuntimeError(
                "This fair-esm installation cannot load the encoder without the optional "
                "contact-regression checkpoint. Update fair-esm or add the matching "
                "contact-regression file."
            ) from exc
        warnings.warn(
            "The optional contact-regression checkpoint was not found. "
            "Loading only the ESM encoder used for sequence embeddings.",
            RuntimeWarning,
        )
        try:
            model_data = torch.load(model_path, map_location="cpu", weights_only=False)
        except TypeError:
            model_data = torch.load(model_path, map_location="cpu")
        model, alphabet = esm.pretrained.load_model_and_alphabet_core(
            ESM_MODEL_NAME,
            model_data,
            regression_data=None,
        )

    detected_layers = int(getattr(model, "num_layers", 0))
    if detected_layers != ESM_FINAL_LAYER:
        raise ValueError(
            f"Expected {ESM_MODEL_NAME} with {ESM_FINAL_LAYER} layers, "
            f"but the loaded checkpoint reports {detected_layers}."
        )
    return model, alphabet


def _pool_sequence_embeddings(
    results: Dict[str, Dict[int, torch.Tensor]],
    batch_lens: torch.Tensor,
) -> torch.Tensor:
    pooled_layers = []
    for layer in ESM_REPR_LAYERS:
        token_representations = results["representations"][layer]
        sequence_representations = []
        for row_index, tokens_len in enumerate(batch_lens.tolist()):
            residues = token_representations[row_index, 1 : tokens_len - 1]
            mean_pool = residues.mean(dim=0)
            max_pool = residues.max(dim=0).values
            std_pool = residues.std(dim=0, unbiased=False)
            sequence_representations.append(
                torch.cat([mean_pool, max_pool, std_pool], dim=0)
            )
        pooled_layers.append(torch.stack(sequence_representations, dim=0))
    return torch.cat(pooled_layers, dim=1)


def _pool_token_embeddings(
    results: Dict[str, Dict[int, torch.Tensor]],
    tokens_len: int,
    row_index: int,
) -> torch.Tensor:
    pooled_layers = []
    for layer in ESM_REPR_LAYERS:
        residues = results["representations"][layer][row_index, 1 : tokens_len - 1]
        mean_pool = residues.mean(dim=0, keepdim=True)
        std_pool = residues.std(dim=0, unbiased=False, keepdim=True).expand_as(residues)
        pooled_layers.append(
            torch.cat([residues, torch.abs(residues - mean_pool), std_pool], dim=1)
        )
    return torch.cat(pooled_layers, dim=1)


@torch.no_grad()
def compute_esm2_embeddings(
    sequences: List[str],
    model_path: str,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> np.ndarray:

    model, alphabet = load_local_esm2_model(model_path)
    print(f"Using ESM layers {list(ESM_REPR_LAYERS)} with {ESM_POOLING} pooling")
    batch_converter = alphabet.get_batch_converter()
    model.to(device)
    model.eval()

    all_embeddings = []
    for start in range(0, len(sequences), batch_size):
        batch_sequences = sequences[start : start + batch_size]
        if max_length > 0:
            batch_sequences = [sequence[:max_length] for sequence in batch_sequences]
        batch_data = [
            (f"seq_{start + offset}", sequence)
            for offset, sequence in enumerate(batch_sequences)
        ]
        _, _, batch_tokens = batch_converter(batch_data)
        batch_lens = (batch_tokens != alphabet.padding_idx).sum(dim=1)
        results = model(
            batch_tokens.to(device),
            repr_layers=list(ESM_REPR_LAYERS),
            return_contacts=False,
        )
        all_embeddings.append(
            _pool_sequence_embeddings(results, batch_lens).cpu().numpy()
        )
        print(f"Embedded {min(start + batch_size, len(sequences))}/{len(sequences)} sequences")

    return np.vstack(all_embeddings).astype(np.float32)


@torch.no_grad()
def compute_esm2_token_embeddings(
    sequences: List[str],
    model_path: str,
    batch_size: int,
    max_length: int,
    device: torch.device,
) -> List[np.ndarray]:

    model, alphabet = load_local_esm2_model(model_path)
    print(f"Using ESM layers {list(ESM_REPR_LAYERS)} for token explanations")
    batch_converter = alphabet.get_batch_converter()
    model.to(device)
    model.eval()

    all_token_embeddings: List[np.ndarray] = []
    for start in range(0, len(sequences), batch_size):
        batch_sequences = sequences[start : start + batch_size]
        if max_length > 0:
            batch_sequences = [sequence[:max_length] for sequence in batch_sequences]
        batch_data = [
            (f"seq_{start + offset}", sequence)
            for offset, sequence in enumerate(batch_sequences)
        ]
        _, _, batch_tokens = batch_converter(batch_data)
        batch_lens = (batch_tokens != alphabet.padding_idx).sum(dim=1)
        results = model(
            batch_tokens.to(device),
            repr_layers=list(ESM_REPR_LAYERS),
            return_contacts=False,
        )
        for row_index, tokens_len in enumerate(batch_lens.tolist()):
            token_embeddings = _pool_token_embeddings(
                results,
                int(tokens_len),
                row_index,
            )
            all_token_embeddings.append(
                token_embeddings.cpu().numpy().astype(np.float32)
            )
        print(
            f"Token-embedded {min(start + batch_size, len(sequences))}/"
            f"{len(sequences)} sequences"
        )
    return all_token_embeddings
