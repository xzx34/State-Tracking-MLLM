from __future__ import annotations

from bisect import bisect_left, bisect_right
from collections.abc import Sequence
import math
import random
import statistics
from typing import Any

def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

def _signed_sums(values: Sequence[float]) -> list[float]:
    sums = [0.0]
    for value in values:
        sums = [candidate + value for candidate in sums] + [
            candidate - value for candidate in sums
        ]
    return sums

def exact_one_sided_sign_flip(values: Sequence[float]) -> dict[str, Any]:
    """Count the exact sign-flip tail with a meet-in-the-middle enumeration."""

    finite = [float(value) for value in values]
    midpoint = len(finite) // 2
    left = _signed_sums(finite[:midpoint])
    right = sorted(_signed_sums(finite[midpoint:]))
    observed = sum(finite)
    tolerance = 1e-12 * max(1.0, abs(observed))
    tail = sum(
        len(right) - bisect_left(right, observed - left_sum - tolerance)
        for left_sum in left
    )
    assignments = 2 ** len(finite)
    return {
        "p": tail / assignments,
        "alternative": "greater_than_zero",
        "assignments": assignments,
        "method": "exact_paired_sign_flip_meet_in_the_middle",
    }

def summarize_paired_effects(
    rows: Sequence[tuple[str, int, float]],
    *,
    expected_replicates: Sequence[int],
    bootstrap_samples: int,
    bootstrap_seed: int,
) -> dict[str, Any]:
    expected = tuple(expected_replicates)
    ordered = sorted(rows, key=lambda item: item[1])
    assert tuple(item[1] for item in ordered) == expected
    values = [float(item[2]) for item in ordered]
    rng = random.Random(bootstrap_seed)
    bootstrap = [
        statistics.fmean(values[rng.randrange(len(values))] for _ in values)
        for _ in range(bootstrap_samples)
    ]
    return {
        "pair_count": len(values),
        "pair_effects": [
            {"pair_id": pair_id, "replicate": replicate, "effect": effect}
            for pair_id, replicate, effect in ordered
        ],
        "mean": statistics.fmean(values),
        "bootstrap_95_interval": [_quantile(bootstrap, 0.025), _quantile(bootstrap, 0.975)],
        "bootstrap_samples": bootstrap_samples,
        "bootstrap_seed": bootstrap_seed,
        "exact_sign_flip": exact_one_sided_sign_flip(values),
    }

def _apply_holm(panels: list[dict[str, Any]], *, family_id: str, alpha: float) -> None:
    indexed: list[tuple[float, int]] = []
    for index, panel in enumerate(panels):
        exact = panel['effect']['exact_sign_flip']
        indexed.append((float(exact['p']), index))
    indexed.sort(key=lambda item: (item[0], item[1]))
    running = 0.0
    adjusted: dict[int, float] = {}
    total = len(indexed)
    for rank, (raw, index) in enumerate(indexed):
        running = max(running, min(1.0, raw * (total - rank)))
        adjusted[index] = running
    for index, panel in enumerate(panels):
        effect = panel["effect"]
        lower = float(effect["bootstrap_95_interval"][0])
        panel["multiplicity"] = {
            "method": "Holm",
            "family_id": family_id,
            "family_size": total,
            "adjusted_p": adjusted[index],
            "alpha": alpha,
            "reject": adjusted[index] <= alpha,
        }
        panel["confirmation_gate"] = {
            "bootstrap_ci_lower_strictly_positive": lower > 0,
            "holm_reject": adjusted[index] <= alpha,
            "pass": lower > 0 and adjusted[index] <= alpha,
        }


def exact_two_sided_sign_flip(values):
    midpoint = len(values) // 2
    left = _signed_sums(values[:midpoint])
    right = sorted(_signed_sums(values[midpoint:]))
    observed = abs(sum(values))
    tolerance = 1e-12 * max(1.0, observed)
    threshold = observed - tolerance
    if threshold <= 0:
        return 1.0
    tail = sum(bisect_right(right, -threshold - value)
               + len(right) - bisect_left(right, threshold - value) for value in left)
    return tail / (2 ** len(values))


def bootstrap_mean(values, *, seed=20261110):
    rng = random.Random(seed)
    draws = [statistics.fmean(values[rng.randrange(len(values))] for _ in values)
             for _ in range(10_000)]
    return {'mean': statistics.fmean(values),
            'bootstrap_95_interval': [_quantile(draws, 0.025), _quantile(draws, 0.975)],
            'bootstrap_samples': 10_000, 'bootstrap_seed': seed}

def _q_statistic(matrix: Sequence[Sequence[float]]) -> tuple[float, int]:
    columns = list(zip(*matrix, strict=True))
    total = 0.0
    active = 0
    for column in columns:
        denominator = sum(value * value for value in column)
        if denominator > 0.0:
            total += sum(column) ** 2 / denominator
            active += 1
    return total, active


def matched_sign_flip_q(matrix, *, samples=1_000_000, seed=20261111):
    """Q_E with one shared random sign per instance across all four cells."""
    observed, active = _q_statistic(matrix)
    columns = list(zip(*matrix, strict=True))
    denominators = [sum(value * value for value in column) for column in columns]
    active_columns = [(column, denominator) for column, denominator in zip(columns, denominators)
                      if denominator > 0.0]
    rng = random.Random(seed)
    tolerance = 1e-12 * max(1.0, observed)
    tail = 0
    for _ in range(samples):
        signs = [1.0 if rng.randrange(2) == 0 else -1.0 for _ in matrix]
        q = sum(sum(sign * value for sign, value in zip(signs, column)) ** 2 / denominator
                for column, denominator in active_columns)
        tail += int(q >= observed - tolerance)
    return {'Q': observed, 'p': (tail + 1) / (samples + 1),
            'alternative': 'not_equal_any_direction',
            'method': 'monte_carlo_matched_sign_flip_self_normalized_Q',
            'cluster_count': len(matrix), 'active_route_count': active,
            'assignments': samples, 'seed': seed}


def holm_adjust(p_values):
    indexed = sorted(enumerate(p_values), key=lambda item: (item[1], item[0]))
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, (index, raw) in enumerate(indexed):
        running = max(running, min(1.0, raw * (len(p_values) - rank)))
        adjusted[index] = running
    return [{'raw_p': raw, 'adjusted_p': adjusted[index], 'reject': adjusted[index] <= 0.05}
            for index, raw in enumerate(p_values)]
