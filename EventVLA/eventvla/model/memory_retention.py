"""Capacity-bounded keyframe retention policies for EventVLA evaluation.

The upstream RoboTwin-MeM client writes event keyframes into a fixed-size FIFO
bank.  This module keeps that behavior as the default and adds two training-free
alternatives for selector-only ablations:

* ``confidence_topk`` keeps the event detector's most confident keyframes.
* ``action_diversity`` keeps confident keyframes that cover distinct action
  phases, represented by compact statistics of the action chunk that led to
  each event.

The functions are deliberately independent of the EventVLA model so that the
same released checkpoint can be used for every retention-policy comparison.
"""

from __future__ import annotations

from typing import Any, Optional, Sequence

import numpy as np


SUPPORTED_RETENTION_POLICIES = (
    "fifo",
    "confidence_topk",
    "action_diversity",
)


def validate_retention_policy(policy: str) -> str:
    """Normalize and validate a retention policy name."""

    normalized = str(policy).strip().lower()
    if normalized not in SUPPORTED_RETENTION_POLICIES:
        raise ValueError(
            f"Unsupported keyframe retention policy `{policy}`. "
            f"Use one of: {list(SUPPORTED_RETENTION_POLICIES)}."
        )
    return normalized


def build_action_signature(actions: Optional[np.ndarray]) -> Optional[np.ndarray]:
    """Build a scale-normalized descriptor for one predicted action chunk.

    The descriptor concatenates net displacement, accumulated path length, and
    per-dimension motion variability.  It works for EventVLA's absolute, delta,
    and relative action layouts without assuming embodiment-specific indices.
    """

    if actions is None:
        return None

    action_array = np.asarray(actions, dtype=np.float32)
    if action_array.size == 0:
        return None
    if action_array.ndim == 1:
        action_array = action_array[None, :]
    if action_array.ndim != 2:
        raise ValueError(
            "Action chunks must have shape [time, action_dim] or [action_dim], "
            f"got {action_array.shape}."
        )

    action_array = np.nan_to_num(action_array, nan=0.0, posinf=0.0, neginf=0.0)
    if action_array.shape[0] > 1:
        action_delta = np.diff(action_array, axis=0)
    else:
        action_delta = np.zeros_like(action_array)

    net_displacement = action_array[-1] - action_array[0]
    path_length = np.sum(np.abs(action_delta), axis=0)
    motion_variability = np.std(action_delta, axis=0)
    signature = np.concatenate(
        [net_displacement, path_length, motion_variability],
        axis=0,
    ).astype(np.float32, copy=False)

    norm = float(np.linalg.norm(signature))
    if norm > 1e-8:
        signature = signature / norm
    return signature


def _confidence(entry: dict[str, Any]) -> float:
    value = float(entry.get("confidence", 0.0))
    if not np.isfinite(value):
        return 0.0
    return float(np.clip(value, 0.0, 1.0))


def _step(entry: dict[str, Any]) -> int:
    return int(entry.get("step", -1))


def _signature(entry: dict[str, Any]) -> Optional[np.ndarray]:
    value = entry.get("action_signature")
    if value is None:
        return None
    signature = np.asarray(value, dtype=np.float32).reshape(-1)
    if signature.size == 0:
        return None
    signature = np.nan_to_num(signature, nan=0.0, posinf=0.0, neginf=0.0)
    norm = float(np.linalg.norm(signature))
    if norm <= 1e-8:
        return None
    return signature / norm


def _cosine_distance(
    left: Optional[np.ndarray],
    right: Optional[np.ndarray],
) -> float:
    """Return cosine distance mapped to [0, 1]."""

    if left is None or right is None or left.shape != right.shape:
        return 0.0
    cosine = float(np.clip(np.dot(left, right), -1.0, 1.0))
    return 0.5 * (1.0 - cosine)


def _action_diversity_indices(
    entries: Sequence[dict[str, Any]],
    capacity: int,
    confidence_weight: float,
    diversity_weight: float,
) -> tuple[list[int], dict[int, float]]:
    """Greedily retain confident entries spanning different action phases."""

    weight_sum = float(confidence_weight) + float(diversity_weight)
    if confidence_weight < 0.0 or diversity_weight < 0.0 or weight_sum <= 0.0:
        raise ValueError(
            "confidence_weight and diversity_weight must be non-negative and "
            "have a positive sum."
        )
    confidence_weight = float(confidence_weight) / weight_sum
    diversity_weight = float(diversity_weight) / weight_sum

    signatures = [_signature(entry) for entry in entries]
    remaining = set(range(len(entries)))
    selected: list[int] = []
    selection_scores: dict[int, float] = {}

    while remaining and len(selected) < capacity:
        best_idx = None
        best_key = None
        best_score = 0.0
        for idx in remaining:
            confidence_score = _confidence(entries[idx])
            if not selected:
                diversity_score = 0.0
                score = confidence_score
            else:
                distances = [
                    _cosine_distance(signatures[idx], signatures[selected_idx])
                    for selected_idx in selected
                ]
                diversity_score = min(distances) if distances else 0.0
                score = (
                    confidence_weight * confidence_score
                    + diversity_weight * diversity_score
                )

            # Deterministic tie-breaking prefers confidence, then recency.
            key = (score, confidence_score, _step(entries[idx]), -idx)
            if best_key is None or key > best_key:
                best_idx = idx
                best_key = key
                best_score = score

        assert best_idx is not None
        selected.append(best_idx)
        selection_scores[best_idx] = float(best_score)
        remaining.remove(best_idx)

    return selected, selection_scores


def retain_keyframes(
    entries: Sequence[dict[str, Any]],
    capacity: int,
    policy: str = "fifo",
    confidence_weight: float = 0.35,
    diversity_weight: float = 0.65,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Apply a retention policy and return chronological entries plus a trace.

    The input is never mutated.  ``capacity <= 0`` returns an empty visible
    bank, matching EventVLA's interpretation of zero keyframe inputs.
    """

    normalized_policy = validate_retention_policy(policy)
    candidate_entries = list(entries)
    capacity = max(0, int(capacity))

    if capacity == 0:
        selected_indices: list[int] = []
        selection_scores: dict[int, float] = {}
    elif len(candidate_entries) <= capacity:
        selected_indices = list(range(len(candidate_entries)))
        selection_scores = {
            idx: _confidence(entry) for idx, entry in enumerate(candidate_entries)
        }
    elif normalized_policy == "fifo":
        selected_indices = list(
            range(len(candidate_entries) - capacity, len(candidate_entries))
        )
        selection_scores = {
            idx: float(idx) for idx in selected_indices
        }
    elif normalized_policy == "confidence_topk":
        ranked = sorted(
            range(len(candidate_entries)),
            key=lambda idx: (
                _confidence(candidate_entries[idx]),
                _step(candidate_entries[idx]),
                -idx,
            ),
            reverse=True,
        )
        selected_indices = ranked[:capacity]
        selection_scores = {
            idx: _confidence(candidate_entries[idx]) for idx in selected_indices
        }
    else:
        selected_indices, selection_scores = _action_diversity_indices(
            entries=candidate_entries,
            capacity=capacity,
            confidence_weight=confidence_weight,
            diversity_weight=diversity_weight,
        )

    selected_index_set = set(selected_indices)
    chronological_indices = sorted(
        selected_indices,
        key=lambda idx: (_step(candidate_entries[idx]), idx),
    )
    retained_entries = [candidate_entries[idx] for idx in chronological_indices]
    evicted_indices = [
        idx for idx in range(len(candidate_entries)) if idx not in selected_index_set
    ]
    newest_idx = len(candidate_entries) - 1

    trace = {
        "policy": normalized_policy,
        "capacity": capacity,
        "candidate_steps": [_step(entry) for entry in candidate_entries],
        "retained_steps": [_step(candidate_entries[idx]) for idx in chronological_indices],
        "evicted_steps": [_step(candidate_entries[idx]) for idx in evicted_indices],
        "newest_candidate_step": (
            _step(candidate_entries[newest_idx]) if candidate_entries else None
        ),
        "newest_candidate_retained": (
            newest_idx in selected_index_set if candidate_entries else False
        ),
        "entries": [
            {
                "step": _step(entry),
                "confidence": _confidence(entry),
                "selected": idx in selected_index_set,
                "selection_score": selection_scores.get(idx),
                "has_action_signature": _signature(entry) is not None,
            }
            for idx, entry in enumerate(candidate_entries)
        ],
    }
    return retained_entries, trace
