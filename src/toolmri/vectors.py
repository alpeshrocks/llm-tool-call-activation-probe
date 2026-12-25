"""Tool vectors and the nearest-vector reader, after Wu et al. (arXiv:2605.07990)."""

import numpy as np
from numpy.typing import NDArray

from toolmri.backends.base import FloatArray

IntArray = NDArray[np.int64]
BoolArray = NDArray[np.bool_]
Scores = NDArray[np.float64]


def tool_vectors(states: FloatArray, labels: IntArray, tools: int) -> FloatArray:
    """Mean state per tool: `[case, ..., width]` to `[tool, ..., width]`."""
    missing = sorted(set(range(tools)) - set(labels.tolist()))
    if missing:
        raise ValueError(f"no example requests for tool index {missing}")
    return np.stack([states[labels == t].mean(axis=0) for t in range(tools)])


def cosine(states: FloatArray, vectors: FloatArray) -> Scores:
    """Similarity of every state `[case, width]` to every vector `[tool, width]`."""
    a = states / np.maximum(np.linalg.norm(states, axis=-1, keepdims=True), 1e-12)
    b = vectors / np.maximum(np.linalg.norm(vectors, axis=-1, keepdims=True), 1e-12)
    return (a @ b.T).astype(np.float64)


def offered_only(scores: Scores, offered: BoolArray) -> Scores:
    """Tools that were not on offer can never win."""
    return np.where(offered, scores, -np.inf)


def point(scores: Scores, offered: BoolArray) -> IntArray:
    """The offered tool with the highest score."""
    return offered_only(scores, offered).argmax(axis=1).astype(np.int64)


def margin(scores: Scores, offered: BoolArray, tool: IntArray) -> Scores:
    """Score of `tool` minus the best other offered tool. Negative means the reader disagrees."""
    masked = offered_only(scores, offered)
    rows = np.arange(len(masked))
    mine = masked[rows, tool].copy()
    masked[rows, tool] = -np.inf
    return np.asarray(mine - masked.max(axis=1), dtype=np.float64)


def gap(scores: Scores, offered: BoolArray) -> Scores:
    """Best minus second best offered score: the paper's error signal."""
    top = np.sort(offered_only(scores, offered), axis=1)
    return np.asarray(top[:, -1] - top[:, -2], dtype=np.float64)
