"""Intervals and rankings. Rows from one wording are not independent, so wordings are resampled."""

import math
from collections.abc import Callable, Sequence

import numpy as np
from numpy.typing import NDArray
from scipy.stats import rankdata

Array = NDArray[np.float64]
Interval = tuple[float, float]

REPEATS = 1000


def wilson(hits: int, total: int, z: float = 1.96) -> Interval:
    if total == 0:
        return (0.0, 1.0)
    p = hits / total
    centre = p + z * z / (2 * total)
    spread = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total))
    scale = 1 + z * z / total
    return (max(0.0, (centre - spread) / scale), min(1.0, (centre + spread) / scale))


def auroc(risk: Array, is_error: NDArray[np.bool_]) -> float:
    """Chance that a wrong call has a higher risk than a right one. Ties count half."""
    errors = int(is_error.sum())
    rights = len(is_error) - errors
    if errors == 0 or rights == 0:
        return float("nan")
    ranks = rankdata(risk)
    return float((ranks[is_error].sum() - errors * (errors + 1) / 2) / (errors * rights))


def cluster_samples(
    clusters: Sequence[str], repeats: int = REPEATS, seed: int = 0
) -> list[NDArray[np.int64]]:
    """Row indices for each repeat, made by drawing whole clusters with replacement."""
    rng = np.random.default_rng(seed)
    labels = np.array(clusters)
    members = [np.flatnonzero(labels == name) for name in sorted(set(clusters))]
    return [
        np.concatenate([members[i] for i in rng.integers(0, len(members), len(members))])
        for _ in range(repeats)
    ]


def bootstrap(
    statistic: Callable[[NDArray[np.int64]], float], samples: Sequence[NDArray[np.int64]]
) -> Interval:
    """95% percentile interval. Repeats where the statistic is undefined are left out."""
    values = np.array([statistic(sample) for sample in samples])
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return (float("nan"), float("nan"))
    low, high = np.percentile(values, [2.5, 97.5])
    return (float(low), float(high))
