"""Calibration gates and matched, control-adjusted topology-transfer inference."""
from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import hashlib
import importlib
import importlib.util
import json
from pathlib import Path
import random
import statistics
from typing import Any
from ..stats import _quantile, _q_statistic

# Keep the tag's two numerical paths: NumPy uses its own RNG and reductions.
_np = importlib.import_module('numpy') if importlib.util.find_spec('numpy') else None

PROTOCOL_ID = "commuting-topology-transfer-v1"
REPORT_SCHEMA_VERSION = "1.0"
REPORT_PROTOCOL = "commuting-topology-transfer-evaluation-v1"
EXPECTED_SIZES = (6, 8)
EXPECTED_FAMILIES = (
    "component_bridging",
    "cycle_closure",
    "symmetry_breaking_chord",
    "sparse_bottleneck_bypass",
    "hub_attachment",
)
EXPECTED_SPLIT_REPLICATES = {
    "calibration": 8,
    "development": 4,
    "heldout": 32,
}
EXPECTED_HISTORIES = ("H12", "H21")
EXPECTED_MODALITIES = ("text", "image")
TASK_QUERY_IDS = (
    "degree_affected",
    "degree_control",
    "shortest_path_affected",
    "shortest_path_control",
)
EDGE_QUERY_IDS = ("edge_e1", "edge_e2")
ROUTES = (
    ("text", "degree"),
    ("text", "shortest_path"),
    ("image", "degree"),
    ("image", "shortest_path"),
)
DEFAULT_BOOTSTRAP_SAMPLES = 10_000
DEFAULT_SIGN_FLIP_SAMPLES = 1_000_000
DEFAULT_BOOTSTRAP_SEED = 20260830
DEFAULT_SIGN_FLIP_SEED = 20260831
DEFAULT_ALPHA = 0.05
DEFAULT_PARSE_RATE = 0.98
DEFAULT_COMPETENCE_ACCURACY = 0.70
DEFAULT_EDGE_ACCURACY = 0.90
DEFAULT_ADOPTION_ACCURACY = 0.85

def _normalized_model_path(value):
    return str(Path(value).expanduser().resolve(strict=False))


def _cell_identity(row):
    metadata = row['topology_transfer']
    return metadata['family'], metadata['num_nodes'], metadata['replicate_index']


def _canonical_query(row):
    return row['query']['canonical_query_id'], row['query']


def join_model_artifacts(manifest_rows, score_rows, prediction_rows):
    scores = {row['query_id']: row for row in score_rows}
    predictions = {row['query_id']: row for row in prediction_rows}
    joined = []
    for source in manifest_rows:
        score, prediction = scores[source['query_id']], predictions[source['query_id']]
        parse_ok = prediction['parse_ok'] is True
        parsed_answer, answer = prediction['parsed_answer'], source['query']['answer']
        correct = parse_ok and type(parsed_answer) is type(answer) and parsed_answer == answer
        margin = float(score['candidate_scoring']['correct_margin_sum_log_probability'])
        joined.append({**source, 'margin': margin, 'candidate_correct': margin > 0.0,
                       'parse_ok': parse_ok, 'prediction_correct': correct})
    return joined

def _rate(rows: Sequence[Mapping[str, Any]], field: str) -> float:
    return sum(row.get(field) is True for row in rows) / len(rows)


def compute_calibration_gates(
    joined_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    model_paths: Mapping[str, str | Path],
    families: Sequence[str],
    sizes: Sequence[int] = EXPECTED_SIZES,
    parse_rate_threshold: float = DEFAULT_PARSE_RATE,
    competence_accuracy_threshold: float = DEFAULT_COMPETENCE_ACCURACY,
    edge_accuracy_threshold: float = DEFAULT_EDGE_ACCURACY,
    adoption_accuracy_threshold: float = DEFAULT_ADOPTION_ACCURACY,
) -> dict[str, Any]:
    """Compute effect-blind, calibration-only gates for every model/cell."""

    thresholds = {
        "parse_rate": float(parse_rate_threshold),
        "competence_accuracy": float(competence_accuracy_threshold),
        "direct_edge_accuracy": float(edge_accuracy_threshold),
        "adoption_accuracy": float(adoption_accuracy_threshold),
    }
    expected_models = set(model_paths)
    cells: list[dict[str, Any]] = []
    for model_family in sorted(expected_models):
        by_cell: dict[tuple[str, int], list[Mapping[str, Any]]] = defaultdict(list)
        for row in joined_by_model[model_family]:
            family, size, _ = _cell_identity(row)
            by_cell[(family, size)].append(row)
        for family in families:
            for size in sizes:
                rows = by_cell.get((family, size), [])
                direct_task: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
                direct_edge: dict[tuple[str, str], list[Mapping[str, Any]]] = defaultdict(list)
                adoption: dict[tuple[str, str, str], list[Mapping[str, Any]]] = defaultdict(list)
                for row in rows:
                    canonical, _ = _canonical_query(row)
                    metadata = row["topology_transfer"]
                    history = str(metadata['history_id'])
                    modality = str(row['source_modality'])
                    if history == "direct_final" and canonical in TASK_QUERY_IDS:
                        direct_task[(modality, canonical)].append(row)
                    elif history == "direct_final" and canonical in EDGE_QUERY_IDS:
                        direct_edge[(modality, canonical)].append(row)
                    elif history in EXPECTED_HISTORIES and canonical in EDGE_QUERY_IDS:
                        adoption[(history, modality, canonical)].append(row)
                parse_rates = {
                    modality: _rate(
                        [
                            row
                            for row in rows
                            if str(row['source_modality']) == modality
                        ],
                        "parse_ok",
                    )
                    for modality in EXPECTED_MODALITIES
                }
                parse_rate = min(parse_rates.values())
                competence_rates = {
                    "|".join(key): _rate(value, "candidate_correct")
                    for key, value in sorted(direct_task.items())
                }
                direct_edge_rates = {
                    "|".join(key): _rate(value, "candidate_correct")
                    for key, value in sorted(direct_edge.items())
                }
                freegen_competence_rates = {
                    "|".join(key): _rate(value, "prediction_correct")
                    for key, value in sorted(direct_task.items())
                }
                freegen_edge_rates = {
                    "|".join(key): _rate(value, "prediction_correct")
                    for key, value in sorted(direct_edge.items())
                }
                competence_accuracy = min(competence_rates.values())
                direct_edge_accuracy = min(direct_edge_rates.values())
                adoption_rates = {
                    "|".join(key): _rate(value, "candidate_correct")
                    for key, value in sorted(adoption.items())
                }
                freegen_adoption_rates = {
                    "|".join(key): _rate(value, "prediction_correct")
                    for key, value in sorted(adoption.items())
                }
                minimum_adoption = min(adoption_rates.values())
                checks = {
                    "parse_rate": parse_rate >= thresholds["parse_rate"],
                    "competence_accuracy": competence_accuracy
                    >= thresholds["competence_accuracy"],
                    "direct_edge_accuracy": direct_edge_accuracy
                    >= thresholds["direct_edge_accuracy"],
                    "all_adoption_strata": minimum_adoption
                    >= thresholds["adoption_accuracy"],
                }
                cells.append(
                    {
                        "model_family": model_family,
                        "model_path": _normalized_model_path(model_paths[model_family]),
                        "graph_family": family,
                        "num_nodes": size,
                        "row_count": len(rows),
                        "metrics": {
                            "parse_rate": parse_rate,
                            "parse_rate_by_modality": parse_rates,
                            "competence_accuracy_by_stratum": competence_rates,
                            "minimum_competence_accuracy": competence_accuracy,
                            "direct_edge_accuracy_by_stratum": direct_edge_rates,
                            "minimum_direct_edge_accuracy": direct_edge_accuracy,
                            "adoption_accuracy_by_stratum": adoption_rates,
                            "minimum_adoption_accuracy": minimum_adoption,
                            "freegen_competence_accuracy_by_stratum": freegen_competence_rates,
                            "freegen_direct_edge_accuracy_by_stratum": freegen_edge_rates,
                            "freegen_adoption_accuracy_by_stratum": freegen_adoption_rates,
                        },
                        "checks": checks,
                        "pass": all(checks.values()),
                        "failure_reasons": [name for name, passed in checks.items() if not passed],
                    }
                )
    base = {
        "schema_version": REPORT_SCHEMA_VERSION,
        "protocol": REPORT_PROTOCOL,
        "dataset_protocol_id": PROTOCOL_ID,
        "source_split": "calibration",
        "models": {
            key: _normalized_model_path(value) for key, value in sorted(model_paths.items())
        },
        "families": list(families),
        "sizes": list(sizes),
        "thresholds": thresholds,
        "cells": cells,
        "passed_cell_count": sum(cell["pass"] for cell in cells),
        "failed_cell_count": sum(not cell["pass"] for cell in cells),
    }
    return base


def cluster_bootstrap_columns(
    matrix: Sequence[Sequence[float]],
    *,
    samples: int = DEFAULT_BOOTSTRAP_SAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
) -> list[list[float]]:
    """Percentile CIs from graph-replicate (row-cluster) resampling."""

    rows = [[float(value) for value in row] for row in matrix]
    n_rows = len(rows)
    n_columns = len(rows[0])
    draws: list[list[float]] = [[] for _ in range(n_columns)]
    if _np is not None:
        array = _np.asarray(rows, dtype=float)
        rng = _np.random.default_rng(seed)
        remaining = samples
        while remaining:
            chunk = min(remaining, 4096)
            indices = rng.integers(0, n_rows, size=(chunk, n_rows))
            means = array[indices].mean(axis=1)
            for column in range(n_columns):
                draws[column].extend(means[:, column].tolist())
            remaining -= chunk
    else:  # pragma: no cover - normal test/formal environments have NumPy.
        rng = random.Random(seed)
        for _ in range(samples):
            indices = [rng.randrange(n_rows) for _ in range(n_rows)]
            for column in range(n_columns):
                draws[column].append(
                    statistics.fmean(rows[index][column] for index in indices)
                )
    return [
        [_quantile(column, 0.025), _quantile(column, 0.975)] for column in draws
    ]


def matched_sign_flip_q(
    effects: Mapping[str, Sequence[Sequence[float]]],
    *,
    samples: int = DEFAULT_SIGN_FLIP_SAMPLES,
    seed: int = DEFAULT_SIGN_FLIP_SEED,
) -> dict[str, dict[str, Any]]:
    """Matched two-sided vector tests using a common sign per graph cluster.

    Each matrix has graph clusters in rows and route effects in columns.  The
    self-normalized statistic is sum_j (sum_i x_ij)^2 / sum_i x_ij^2.
    """

    matrices: dict[str, list[list[float]]] = {}
    cluster_count: int | None = None
    observed: dict[str, float] = {}
    active: dict[str, int] = {}
    for name, matrix in effects.items():
        rows = [[float(value) for value in row] for row in matrix]
        if cluster_count is None:
            cluster_count = len(rows)
        matrices[name] = rows
        observed[name], active[name] = _q_statistic(rows)
    assert cluster_count is not None
    exact_assignments = 1 << cluster_count if cluster_count <= 20 else samples + 1
    exact = exact_assignments <= samples
    assignment_count = exact_assignments if exact else samples
    tails = {name: 0 for name in matrices}
    tolerance = {name: 1e-12 * max(1.0, value) for name, value in observed.items()}
    if _np is not None:
        arrays = {name: _np.asarray(matrix, dtype=float) for name, matrix in matrices.items()}
        denominators = {
            name: (array * array).sum(axis=0) for name, array in arrays.items()
        }
        rng = _np.random.default_rng(seed)
        offset = 0
        while offset < assignment_count:
            chunk = min(4096, assignment_count - offset)
            if exact:
                integers = _np.arange(offset, offset + chunk, dtype=_np.uint64)[:, None]
                bits = (integers >> _np.arange(cluster_count, dtype=_np.uint64)) & 1
                signs = 1.0 - 2.0 * bits.astype(float)
            else:
                signs = rng.integers(0, 2, size=(chunk, cluster_count), dtype=_np.int8)
                signs = 1.0 - 2.0 * signs.astype(float)
            for name, array in arrays.items():
                denominator = denominators[name]
                keep = denominator > 0.0
                if not keep.any():
                    q_values = _np.zeros(chunk, dtype=float)
                else:
                    sums = signs @ array[:, keep]
                    q_values = ((sums * sums) / denominator[keep]).sum(axis=1)
                tails[name] += int(
                    _np.count_nonzero(q_values >= observed[name] - tolerance[name])
                )
            offset += chunk
    else:  # pragma: no cover
        rng = random.Random(seed)
        for assignment in range(assignment_count):
            if exact:
                signs = [1.0 if (assignment >> index) & 1 == 0 else -1.0 for index in range(cluster_count)]
            else:
                signs = [1.0 if rng.randrange(2) == 0 else -1.0 for _ in range(cluster_count)]
            for name, matrix in matrices.items():
                permuted = [
                    [signs[index] * value for value in row]
                    for index, row in enumerate(matrix)
                ]
                q_value, _ = _q_statistic(permuted)
                tails[name] += int(q_value >= observed[name] - tolerance[name])
    result: dict[str, dict[str, Any]] = {}
    for name in matrices:
        if exact:
            p_value = tails[name] / assignment_count
            method = "exact_matched_sign_flip_self_normalized_Q"
        else:
            p_value = (tails[name] + 1) / (assignment_count + 1)
            method = "monte_carlo_matched_sign_flip_self_normalized_Q"
        result[name] = {
            "Q": observed[name],
            "p": p_value,
            "alternative": "not_equal_any_direction",
            "method": method,
            "cluster_count": cluster_count,
            "active_route_count": active[name],
            "assignments": assignment_count,
            "seed": None if exact else seed,
        }
    return result


def holm_adjust(
    p_values: Mapping[str, float], *, alpha: float = DEFAULT_ALPHA
) -> dict[str, dict[str, Any]]:
    alpha_value = float(alpha)
    indexed: list[tuple[float, str]] = []
    for key, value in p_values.items():
        p_value = float(value)
        indexed.append((p_value, key))
    indexed.sort(key=lambda item: (item[0], item[1]))
    running = 0.0
    adjusted: dict[str, float] = {}
    total = len(indexed)
    for rank, (raw, key) in enumerate(indexed):
        running = max(running, min(1.0, raw * (total - rank)))
        adjusted[key] = running
    return {
        key: {
            "raw_p": float(p_values[key]),
            "adjusted_p": adjusted[key],
            "reject": adjusted[key] <= alpha_value,
            "method": "Holm",
            "family_size": total,
            "alpha": alpha_value,
        }
        for key in p_values
    }


def partial_conjunction_p(p_values: Sequence[float], *, minimum_nonnull: int) -> float:
    """Bonferroni partial-conjunction p value, valid under arbitrary dependence."""

    values = [float(value) for value in p_values]
    ordered = sorted(values)
    return min(1.0, (len(values) - minimum_nonnull + 1) * ordered[minimum_nonnull - 1])


def _stable_seed(base: int, *parts: object) -> int:
    payload = "\0".join(str(part) for part in (base, *parts)).encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") % (2**32)


def _effect_panels(
    joined_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    model_paths: Mapping[str, str | Path],
    families: Sequence[str],
    sizes: Sequence[int],
    expected_replicates: int,
    gates: Mapping[tuple[str, str, int], bool],
    bootstrap_samples: int,
    bootstrap_seed: int,
    sign_flip_samples: int,
    sign_flip_seed: int,
) -> list[dict[str, Any]]:
    panels: list[dict[str, Any]] = []
    for model_family in sorted(model_paths):
        values: dict[tuple[str, int, int, str, str, str], float] = {}
        pairs: dict[tuple[str, int, int], str] = {}
        initial_connectivity: dict[tuple[str, int, int], bool] = {}
        for row in joined_by_model[model_family]:
            family, size, replicate = _cell_identity(row)
            metadata = row["topology_transfer"]
            history = metadata['history_id']
            modality = row['source_modality']
            canonical, _ = _canonical_query(row)
            key = (family, size, replicate, str(modality), canonical, str(history))
            values[key] = float(row["margin"])
            pair_key = (family, size, replicate)
            pair_id = row.get("pair_id")
            pairs[pair_key] = pair_id
            connected = metadata.get("initial_connected")
            initial_connectivity[pair_key] = connected
        for family in families:
            for size in sizes:
                route_payload: list[dict[str, Any]] = []
                bootstrap_matrix: list[list[float]] = []
                column_names: list[tuple[int, str]] = []
                a_matrix: list[list[float]] = [[] for _ in range(expected_replicates)]
                e_matrix: list[list[float]] = [[] for _ in range(expected_replicates)]
                route_raw: list[dict[str, list[float]]] = []
                for route_index, (modality, query_family) in enumerate(ROUTES):
                    affected_id = f"{query_family}_affected"
                    control_id = f"{query_family}_control"
                    metrics = {
                        "margin_H12_affected": [],
                        "margin_H21_affected": [],
                        "margin_H12_control": [],
                        "margin_H21_control": [],
                        "delta_A": [],
                        "delta_C": [],
                        "e": [],
                    }
                    for replicate in range(expected_replicates):
                        required = {
                            "margin_H12_affected": (
                                family,
                                size,
                                replicate,
                                modality,
                                affected_id,
                                "H12",
                            ),
                            "margin_H21_affected": (
                                family,
                                size,
                                replicate,
                                modality,
                                affected_id,
                                "H21",
                            ),
                            "margin_H12_control": (
                                family,
                                size,
                                replicate,
                                modality,
                                control_id,
                                "H12",
                            ),
                            "margin_H21_control": (
                                family,
                                size,
                                replicate,
                                modality,
                                control_id,
                                "H21",
                            ),
                        }
                        for name, key in required.items():
                            metrics[name].append(values[key])
                        delta_a = (
                            metrics["margin_H21_affected"][-1]
                            - metrics["margin_H12_affected"][-1]
                        )
                        delta_c = (
                            metrics["margin_H21_control"][-1]
                            - metrics["margin_H12_control"][-1]
                        )
                        metrics["delta_A"].append(delta_a)
                        metrics["delta_C"].append(delta_c)
                        metrics["e"].append(delta_a - delta_c)
                        a_matrix[replicate].append(delta_a)
                        e_matrix[replicate].append(delta_a - delta_c)
                    route_raw.append(metrics)
                    for metric_name in metrics:
                        column_names.append((route_index, metric_name))
                for replicate in range(expected_replicates):
                    bootstrap_matrix.append(
                        [
                            route_raw[route_index][metric_name][replicate]
                            for route_index, metric_name in column_names
                        ]
                    )
                intervals = cluster_bootstrap_columns(
                    bootstrap_matrix,
                    samples=bootstrap_samples,
                    seed=_stable_seed(bootstrap_seed, model_family, family, size),
                )
                interval_map = {
                    name: interval for name, interval in zip(column_names, intervals, strict=True)
                }
                for route_index, (modality, query_family) in enumerate(ROUTES):
                    summaries: dict[str, Any] = {}
                    for metric_name, metric_values in route_raw[route_index].items():
                        summaries[metric_name] = {
                            "mean": statistics.fmean(metric_values),
                            "sample_sd": (
                                statistics.stdev(metric_values)
                                if len(metric_values) > 1
                                else 0.0
                            ),
                            "cluster_bootstrap_95_interval": interval_map[
                                (route_index, metric_name)
                            ],
                        }
                    route_payload.append(
                        {
                            "source_modality": modality,
                            "query_family": query_family,
                            "cluster_count": expected_replicates,
                            "margins_and_effects": summaries,
                            "replicate_effects": [
                                {
                                    "replicate": replicate,
                                    "pair_id": pairs[(family, size, replicate)],
                                    "delta_A": route_raw[route_index]["delta_A"][replicate],
                                    "delta_C": route_raw[route_index]["delta_C"][replicate],
                                    "e": route_raw[route_index]["e"][replicate],
                                }
                                for replicate in range(expected_replicates)
                            ],
                        }
                    )
                gate_pass = gates[(model_family, family, size)]
                connectedness_values = {
                    initial_connectivity[(family, size, replicate)]
                    for replicate in range(expected_replicates)
                }
                initial_connected = next(iter(connectedness_values))
                if gate_pass:
                    tests = matched_sign_flip_q(
                        {"Q_A": a_matrix, "Q_E": e_matrix},
                        samples=sign_flip_samples,
                        seed=_stable_seed(sign_flip_seed, model_family, family, size),
                    )
                else:
                    q_a, active_a = _q_statistic(a_matrix)
                    q_e, active_e = _q_statistic(e_matrix)
                    tests = {
                        "Q_A": {
                            "Q": q_a,
                            "p": 1.0,
                            "alternative": "not_equal_any_direction",
                            "method": "calibration_gate_failure_p_equals_one",
                            "cluster_count": expected_replicates,
                            "active_route_count": active_a,
                            "assignments": 0,
                            "seed": None,
                        },
                        "Q_E": {
                            "Q": q_e,
                            "p": 1.0,
                            "alternative": "not_equal_any_direction",
                            "method": "calibration_gate_failure_p_equals_one",
                            "cluster_count": expected_replicates,
                            "active_route_count": active_e,
                            "assignments": 0,
                            "seed": None,
                        },
                    }
                panels.append(
                    {
                        "model_family": model_family,
                        "model_path": _normalized_model_path(model_paths[model_family]),
                        "graph_family": family,
                        "num_nodes": size,
                        "initial_connected": initial_connected,
                        "connectedness_stratum": (
                            "connected"
                            if initial_connected
                            else "disconnected"
                        ),
                        "gate_pass": gate_pass,
                        "routes": route_payload,
                        "tests": tests,
                        "_cluster_ids": [
                            (family, size, replicate) for replicate in range(expected_replicates)
                        ],
                        "_Q_A_matrix": a_matrix,
                        "_Q_E_matrix": e_matrix,
                    }
                )
    return panels


def _global_q(
    panels: Sequence[Mapping[str, Any]],
    *,
    samples: int,
    seed: int,
) -> dict[str, Any]:
    eligible = [panel for panel in panels if panel.get("gate_pass") is True]
    if not eligible:
        return {
            "eligible_cell_count": 0,
            "ineligible_cell_count": len(panels),
            "Q_A": {"Q": 0.0, "p": 1.0, "method": "no_gate_eligible_cells"},
            "Q_E": {"Q": 0.0, "p": 1.0, "method": "no_gate_eligible_cells"},
        }
    cluster_ids = sorted(
        {cluster for panel in eligible for cluster in panel["_cluster_ids"]}
    )
    cluster_index = {cluster: index for index, cluster in enumerate(cluster_ids)}
    matrices: dict[str, list[list[float]]] = {
        "Q_A": [[] for _ in cluster_ids],
        "Q_E": [[] for _ in cluster_ids],
    }
    for test_name in ("Q_A", "Q_E"):
        for panel in eligible:
            panel_matrix = panel[f"_{test_name}_matrix"]
            panel_clusters = panel["_cluster_ids"]
            route_count = len(panel_matrix[0])
            columns = [[0.0 for _ in cluster_ids] for _ in range(route_count)]
            for cluster, row in zip(panel_clusters, panel_matrix, strict=True):
                index = cluster_index[cluster]
                for route, value in enumerate(row):
                    columns[route][index] = value
            for index in range(len(cluster_ids)):
                matrices[test_name][index].extend(
                    columns[route][index] for route in range(route_count)
                )
    tests = matched_sign_flip_q(matrices, samples=samples, seed=seed)
    return {
        "eligible_cell_count": len(eligible),
        "ineligible_cell_count": len(panels) - len(eligible),
        "graph_cluster_count": len(cluster_ids),
        **tests,
    }


def _breadth(
    panels: Sequence[Mapping[str, Any]],
    *,
    model_families: Sequence[str],
    graph_families: Sequence[str],
    sizes: Sequence[int],
    test_name: str,
) -> dict[str, Any]:
    lookup = {
        (str(panel["model_family"]), str(panel["graph_family"]), int(panel["num_nodes"])): float(
            panel["tests"][test_name]["p"]
        )
        for panel in panels
    }
    model_family_rows: list[dict[str, Any]] = []
    size_p: dict[tuple[str, str], float] = {}
    for model in model_families:
        for family in graph_families:
            component = [lookup[(model, family, size)] for size in sizes]
            p_value = partial_conjunction_p(component, minimum_nonnull=2)
            size_p[(model, family)] = p_value
            model_family_rows.append(
                {
                    "model_family": model,
                    "graph_family": family,
                    "size_p_values": {str(size): lookup[(model, family, size)] for size in sizes},
                    "minimum_sizes": 2,
                    "p": p_value,
                    "formula": "max(p_n6,p_n8)",
                }
            )
    family_rows: list[dict[str, Any]] = []
    family_p: dict[str, float] = {}
    for family in graph_families:
        component = [size_p[(model, family)] for model in model_families]
        p_value = partial_conjunction_p(component, minimum_nonnull=2)
        family_p[family] = p_value
        family_rows.append(
            {
                "graph_family": family,
                "model_p_values": {
                    model: size_p[(model, family)] for model in model_families
                },
                "minimum_models": 2,
                "p": p_value,
            }
        )
    overall = partial_conjunction_p(
        [family_p[family] for family in graph_families], minimum_nonnull=3
    )
    return {
        "test": test_name,
        "method": "nested_Bonferroni_partial_conjunction_arbitrary_dependence",
        "model_family_size_stage": model_family_rows,
        "graph_family_model_stage": family_rows,
        "minimum_graph_families": 3,
        "p": overall,
        "reject_at_0.05": overall <= DEFAULT_ALPHA,
        "claim_scope": (
            "at least 3-of-5 graph families; each in at least 2-of-3 models; "
            "each model-family in both n=6 and n=8"
        ),
    }


def _strip_private(panel: Mapping[str, Any]) -> dict[str, Any]:
    return {key: value for key, value in panel.items() if not key.startswith("_")}


def _heldout_analysis(
    joined_by_model: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    model_paths: Mapping[str, str | Path],
    families: Sequence[str],
    sizes: Sequence[int],
    expected_replicates: int,
    gates: Mapping[tuple[str, str, int], bool],
    bootstrap_samples: int,
    bootstrap_seed: int,
    sign_flip_samples: int,
    sign_flip_seed: int,
) -> dict[str, Any]:
    panels = _effect_panels(
        joined_by_model,
        model_paths=model_paths,
        families=families,
        sizes=sizes,
        expected_replicates=expected_replicates,
        gates=gates,
        bootstrap_samples=bootstrap_samples,
        bootstrap_seed=bootstrap_seed,
        sign_flip_samples=sign_flip_samples,
        sign_flip_seed=sign_flip_seed,
    )
    identifiers = {
        index: f"{panel['model_family']}|{panel['graph_family']}|n{panel['num_nodes']}"
        for index, panel in enumerate(panels)
    }
    multiplicity: dict[str, Any] = {}
    for test_name in ("Q_A", "Q_E"):
        adjustments = holm_adjust(
            {
                identifiers[index]: float(panel["tests"][test_name]["p"])
                for index, panel in enumerate(panels)
            }
        )
        multiplicity[test_name] = {
            "method": "Holm",
            "family_size": len(panels),
            "alpha": DEFAULT_ALPHA,
        }
        for index, panel in enumerate(panels):
            panel["tests"][test_name]["multiplicity"] = adjustments[identifiers[index]]
    omnibus = _global_q(panels, samples=sign_flip_samples, seed=sign_flip_seed)
    model_omnibus: dict[str, Any] = {}
    for model_family in sorted(model_paths):
        model_omnibus[model_family] = _global_q(
            [
                panel
                for panel in panels
                if panel["model_family"] == model_family
            ],
            samples=sign_flip_samples,
            seed=_stable_seed(sign_flip_seed, "model_omnibus", model_family),
        )
    model_omnibus_holm: dict[str, Any] = {}
    for test_name in ("Q_A", "Q_E"):
        adjusted = holm_adjust(
            {
                model_family: float(result[test_name]["p"])
                for model_family, result in model_omnibus.items()
            }
        )
        model_omnibus_holm[test_name] = adjusted
        for model_family in model_omnibus:
            model_omnibus[model_family][test_name]["multiplicity"] = adjusted[
                model_family
            ]
    breadth = {
        test_name: _breadth(
            panels,
            model_families=sorted(model_paths),
            graph_families=families,
            sizes=sizes,
            test_name=test_name,
        )
        for test_name in ("Q_A", "Q_E")
    }
    return {
        "estimands": {
            "margin": "correct candidate sum-log-probability minus best incorrect candidate",
            "delta_A": "margin(H21,affected)-margin(H12,affected)",
            "delta_C": "margin(H21,control)-margin(H12,control)",
            "e": "delta_A-delta_C",
            "Q_A": "sum_route (sum_replicate delta_A)^2/sum_replicate delta_A^2",
            "Q_E": "sum_route (sum_replicate e)^2/sum_replicate e^2",
        },
        "statistics": {
            "bootstrap_samples": bootstrap_samples,
            "bootstrap_seed": bootstrap_seed,
            "sign_flip_samples": sign_flip_samples,
            "sign_flip_seed": sign_flip_seed,
            "formal_sign_flip_default": DEFAULT_SIGN_FLIP_SAMPLES,
            "two_sided": True,
            "shared_sign_within_graph_cluster_across_routes_and_models": True,
        },
        "cells": [_strip_private(panel) for panel in panels],
        "omnibus": omnibus,
        "model_omnibus": {
            "tests": model_omnibus,
            "holm_across_three_models": model_omnibus_holm,
        },
        "multiplicity": multiplicity,
        "breadth": breadth,
    }


def analyze_scores(paths, analysis_split, calibration_gates=None):
    rows_by_model, model_paths = {}, {}
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        rows = [row for row in rows if row['topology_transfer']['split'] == analysis_split]
        model = rows[0]['model_family']
        model_paths[model] = rows[0]['model_id']
        rows_by_model[model] = join_model_artifacts(rows, rows, rows)
    split = analysis_split
    if split == 'calibration':
        return compute_calibration_gates(rows_by_model, model_paths=model_paths,
                                         families=EXPECTED_FAMILIES)
    if split == 'development':
        return {'row_counts': {model: len(rows) for model, rows in rows_by_model.items()}}
    gates = {(cell['model_family'], cell['graph_family'], cell['num_nodes']): cell['pass']
             for cell in calibration_gates['cells']}
    return _heldout_analysis(
        rows_by_model, model_paths=model_paths, families=EXPECTED_FAMILIES,
        sizes=EXPECTED_SIZES, expected_replicates=EXPECTED_SPLIT_REPLICATES[split],
        gates=gates, bootstrap_samples=DEFAULT_BOOTSTRAP_SAMPLES,
        bootstrap_seed=DEFAULT_BOOTSTRAP_SEED, sign_flip_samples=DEFAULT_SIGN_FLIP_SAMPLES,
        sign_flip_seed=DEFAULT_SIGN_FLIP_SEED)
