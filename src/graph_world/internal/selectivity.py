"""Pair-first intervention effects, collateral, and fixed confirmation selectivity."""

from __future__ import annotations

from collections import defaultdict

from collections.abc import Mapping, Sequence

import json, math, random

from statistics import fmean

from typing import Any

DIRECTIONS = ('H12_to_H21', 'H21_to_H12')
TRACE_ROLES = ('second_update_span', 'answer_readout')
ALPHAS = (0., .25, .5, .75, 1.)
CONTROL_ROLE = 'answer_readout'
NUISANCE_CONTROLS = (*('random_seed_' + str(i) for i in range(5)), 'same_answer_derangement', 'wrong_query')
CONTROL_NAMES = ('identity', *NUISANCE_CONTROLS, 'cross_family_loo')
MINIMUM_POSITIVE_REPLICATES = 18
MINIMUM_RECOVERY = .20
MAXIMUM_COLLATERAL = MAXIMUM_STRUCTURED_SPILLOVER = MAXIMUM_NUISANCE_RATIO = .33
IDENTITY_MAXIMUM_MARGIN_MOVEMENT = IDENTITY_MAXIMUM_ACTIVATION_ENDPOINT_ERROR = 1e-6

def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    position = probability * (len(ordered) - 1)
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

def _bootstrap(values: Sequence[float], samples: int, seed: int) -> tuple[float, float]:
    generator = random.Random(seed)
    size = len(values)
    estimates = [fmean((values[generator.randrange(size)] for _ in range(size))) for _ in range(samples)]
    return (_quantile(estimates, 0.025), _quantile(estimates, 0.975))

def robust_site_report(rows: Sequence[Mapping[str, Any]], *, bootstrap_samples: int=2000, bootstrap_seed: int=0) -> dict[str, Any]:
    """Pair-first, multiplicity-balanced checkerboard and absolute collateral."""
    grouped: dict[tuple[str, str, str, bool], list[float]] = defaultdict(list)
    for row in rows:
        key = (str(row['pair_id']), str(row['source_modality']), str(row['query_family']), bool(row['affected']))
        grouped[key].append(float(row['margin_movement']))
    pair_ids = sorted({key[0] for key in grouped})
    pair_effects: list[float] = []
    pair_ca: list[float] = []
    pair_cu: list[float] = []
    absolute_affected: list[float] = []
    absolute_unaffected: list[float] = []
    for pair_id in pair_ids:
        cells: dict[tuple[str, str, bool], float] = {}
        for source in ('text', 'image'):
            for family in ('degree', 'shortest_path'):
                for affected in (False, True):
                    values = grouped.get((pair_id, source, family, affected))
                    cells[source, family, affected] = fmean(values)

        def checker(affected: bool) -> float:
            return cells['text', 'degree', affected] - cells['text', 'shortest_path', affected] - cells['image', 'degree', affected] + cells['image', 'shortest_path', affected]
        ca = checker(True)
        cu = checker(False)
        pair_ca.append(ca)
        pair_cu.append(cu)
        pair_effects.append(ca - cu)
        absolute_affected.append(fmean((abs(cells[source, family, True]) for source in ('text', 'image') for family in ('degree', 'shortest_path'))))
        absolute_unaffected.append(fmean((abs(cells[source, family, False]) for source in ('text', 'image') for family in ('degree', 'shortest_path'))))
    effect = fmean(pair_effects)
    ca = fmean(pair_ca)
    cu = fmean(pair_cu)
    affected_abs = fmean(absolute_affected)
    unaffected_abs = fmean(absolute_unaffected)
    lower, upper = _bootstrap(pair_effects, bootstrap_samples, bootstrap_seed)
    return {'effect': {'mean': effect, 'ci_lower': lower, 'ci_upper': upper, 'positive_pair_count': sum((value > 0 for value in pair_effects)), 'pair_count': len(pair_effects)}, 'decomposition': {'affected_checkerboard': ca, 'unaffected_checkerboard': cu, 'total': effect, 'structured_unaffected_share': abs(cu) / max(abs(ca) + abs(cu), 1e-12)}, 'robust_collateral': {'cell_balanced_mean_absolute_affected': affected_abs, 'cell_balanced_mean_absolute_unaffected': unaffected_abs, 'mean_absolute_ratio': unaffected_abs / max(affected_abs, 1e-12), 'small_denominator_floor': 1e-12}, 'bootstrap_samples': bootstrap_samples, 'bootstrap_seed': bootstrap_seed}

def _finite_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and (not isinstance(value, bool)) and math.isfinite(float(value))

def _finite_score_vector(value: Any) -> bool:
    return isinstance(value, Mapping) and len(value) == 4 and all((isinstance(key, str) and _finite_number(item) for key, item in value.items()))

def _oriented_row(row: Mapping[str, Any]) -> dict[str, Any]:
    direction = str(row['direction'])
    movement = float(row['margin_movement'])
    if direction == 'H12_to_H21':
        oriented = movement
    elif direction == 'H21_to_H12':
        oriented = -movement
    return {**row, 'margin_movement': oriented}

def commuting_site_report(rows: Sequence[Mapping[str, Any]], *, bootstrap_samples: int=2000, bootstrap_seed: int=0) -> dict[str, Any]:
    """Pair-first D_commute with the same collateral decomposition as behavior."""
    direction = str(rows[0]['direction'])
    report = robust_site_report([_oriented_row(row) for row in rows], bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed)
    report['estimand'] = '[(H21-H12)_affected-(H21-H12)_unaffected]_degree,text - shortest,text - degree,image + shortest,image'
    report['original_direction'] = direction
    return report

def identity_diagnostics(rows: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Return the v2 identity gate and its non-decision vector diagnostic."""
    centered_drifts: list[float] = []
    centered_valid = True
    for row in rows:
        baseline = row.get('baseline_centered_log_probabilities')
        intervened = row.get('intervened_centered_log_probabilities')
        if not _finite_score_vector(baseline) or not _finite_score_vector(intervened) or set(baseline) != set(intervened):
            centered_valid = False
            continue
        centered_drifts.extend((abs(float(intervened[key]) - float(baseline[key])) for key in baseline))
    margin_movements = [abs(float(row['margin_movement'])) for row in rows if isinstance(row.get('margin_movement'), (int, float)) and (not isinstance(row.get('margin_movement'), bool)) and math.isfinite(float(row['margin_movement']))]
    endpoint_errors = [abs(float(row['activation_endpoint_max_abs_error'])) for row in rows if isinstance(row.get('activation_endpoint_max_abs_error'), (int, float)) and (not isinstance(row.get('activation_endpoint_max_abs_error'), bool)) and math.isfinite(float(row['activation_endpoint_max_abs_error']))]
    maximum_margin = max(margin_movements, default=math.inf)
    maximum_endpoint = max(endpoint_errors, default=math.inf)
    return {'identity_row_count': len(rows), 'identity_correct_margin_max_abs_movement': maximum_margin, 'identity_activation_endpoint_max_abs_error': maximum_endpoint, 'identity_centered_vector_max_abs_drift_diagnostic': max(centered_drifts) if centered_valid and centered_drifts else None, 'identity_centered_vector_finite': centered_valid and bool(centered_drifts), 'identity_pass': len(rows) > 0 and len(margin_movements) == len(rows) and (len(endpoint_errors) == len(rows)) and centered_valid and bool(centered_drifts) and (maximum_margin <= IDENTITY_MAXIMUM_MARGIN_MOVEMENT) and (maximum_endpoint <= IDENTITY_MAXIMUM_ACTIVATION_ENDPOINT_ERROR)}

def _actual_reports(actual: Sequence[Mapping[str, Any]], *, behavior_d: float, bootstrap_samples: int, bootstrap_seed: int) -> tuple[dict[str, Any], dict[str, Any]]:
    curves: dict[str, Any] = defaultdict(lambda: defaultdict(dict))
    endpoints: dict[str, Any] = defaultdict(dict)
    for role_index, role in enumerate(TRACE_ROLES):
        for direction_index, direction in enumerate(DIRECTIONS):
            for alpha_index, alpha in enumerate(ALPHAS):
                selected = [row for row in actual if row['trace_role'] == role and row['direction'] == direction and (float(row['alpha']) == alpha)]
                report = commuting_site_report(selected, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed + role_index * 100 + direction_index * 10 + alpha_index)
                curves[role][direction][f'alpha={alpha:g}'] = report
                if alpha == 1.0:
                    recovery = float(report['effect']['mean']) / behavior_d
                    endpoints[role][direction] = {**report, 'behavior_normalized_recovery': recovery}
    return ({role: {direction: dict(cells) for direction, cells in directions.items()} for role, directions in curves.items()}, {role: dict(directions) for role, directions in endpoints.items()})

def _control_reports(controls: Sequence[Mapping[str, Any]], *, bootstrap_samples: int, bootstrap_seed: int) -> dict[str, Any]:
    result: dict[str, Any] = defaultdict(dict)
    for control_index, control in enumerate(CONTROL_NAMES):
        for direction_index, direction in enumerate(DIRECTIONS):
            selected = [row for row in controls if row['control'] == control and row['direction'] == direction]
            if selected:
                result[control][direction] = commuting_site_report(selected, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed + 1000 + control_index * 10 + direction_index)
    return {control: dict(directions) for control, directions in result.items()}

def summarize_mechanism(curves, endpoints, reports, identity, unavailable, behavior_d) -> dict[str, Any]:
    answer_pass = all((endpoints[CONTROL_ROLE][direction]['effect']['ci_lower'] > 0 and endpoints[CONTROL_ROLE][direction]['effect']['positive_pair_count'] >= MINIMUM_POSITIVE_REPLICATES and (endpoints[CONTROL_ROLE][direction]['behavior_normalized_recovery'] >= MINIMUM_RECOVERY) for direction in DIRECTIONS))
    equivalence = {}
    for direction in DIRECTIONS:
        report = endpoints['second_update_span'][direction]
        lower = float(report['effect']['ci_lower']) / float(behavior_d)
        upper = float(report['effect']['ci_upper']) / float(behavior_d)
        equivalence[direction] = {'behavior_normalized_ci': [lower, upper], 'equivalence_bounds': [-MINIMUM_RECOVERY, MINIMUM_RECOVERY], 'equivalent': lower > -MINIMUM_RECOVERY and upper < MINIMUM_RECOVERY}
    unavailable_answer = [row for row in unavailable if row.get('trace_role') == CONTROL_ROLE]
    nuisance_ratios: dict[str, Any] = {}
    nuisance_pass = True
    for control in NUISANCE_CONTROLS:
        nuisance_ratios[control] = {}
        for direction in DIRECTIONS:
            control_report = reports.get(control, {}).get(direction)
            actual_mean = float(endpoints[CONTROL_ROLE][direction]['effect']['mean'])
            if not isinstance(control_report, Mapping) or actual_mean <= 0:
                ratio = None
                nuisance_pass = False
            else:
                ratio = abs(float(control_report['effect']['mean'])) / actual_mean
                nuisance_pass = nuisance_pass and math.isfinite(ratio) and (ratio <= MAXIMUM_NUISANCE_RATIO)
            nuisance_ratios[control][direction] = ratio
    loo: dict[str, Any] = {}
    loo_pass = True
    for direction in DIRECTIONS:
        report = reports.get('cross_family_loo', {}).get(direction)
        if not isinstance(report, Mapping):
            loo[direction] = None
            loo_pass = False
            continue
        recovery = float(report['effect']['mean']) / float(behavior_d)
        passed = report['effect']['ci_lower'] > 0 and report['effect']['positive_pair_count'] >= MINIMUM_POSITIVE_REPLICATES and (recovery >= MINIMUM_RECOVERY) and (report['robust_collateral']['mean_absolute_ratio'] <= MAXIMUM_COLLATERAL) and (report['decomposition']['structured_unaffected_share'] <= MAXIMUM_STRUCTURED_SPILLOVER)
        loo[direction] = {'behavior_normalized_recovery': recovery, 'pass': passed}
        loo_pass = loo_pass and passed
    collateral_pass = answer_pass and all((endpoints[CONTROL_ROLE][direction]['robust_collateral']['mean_absolute_ratio'] <= MAXIMUM_COLLATERAL and endpoints[CONTROL_ROLE][direction]['decomposition']['structured_unaffected_share'] <= MAXIMUM_STRUCTURED_SPILLOVER for direction in DIRECTIONS))
    selective = collateral_pass and (not unavailable_answer) and bool(identity['identity_pass']) and nuisance_pass and loo_pass
    base = {'behavior_D_commute': float(behavior_d), 'actual_curves': curves, 'actual_endpoints': endpoints, 'answer_readout_gate': {'minimum_positive_replicates_per_direction': MINIMUM_POSITIVE_REPLICATES, 'minimum_behavior_normalized_recovery': MINIMUM_RECOVERY, 'pass': answer_pass}, 'second_update_equivalence': equivalence, 'controls': reports, 'selectivity': {'collateral_and_structured_pass': collateral_pass, **identity, 'nuisance_control_effect_ratios': nuisance_ratios, 'nuisance_controls_pass': nuisance_pass, 'cross_family_loo': loo, 'cross_family_loo_pass': loo_pass, 'control_grid_complete': not unavailable_answer, 'selective': selective}, 'classification': 'selective_commuting_route' if selective else 'no_selective_commuting_route'}
    return base


def analyze_heldout(actual, controls, unavailable, *, behavior_d, bootstrap_samples=10_000, bootstrap_seed=20260901):
    curves, endpoints = _actual_reports(actual, behavior_d=behavior_d,
                                       bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed)
    reports = _control_reports(controls, bootstrap_samples=bootstrap_samples, bootstrap_seed=bootstrap_seed)
    identity = identity_diagnostics([r for r in controls if r['control'] == 'identity'])
    return summarize_mechanism(curves, endpoints, reports, identity, unavailable, behavior_d)


def recompute_report(path):
    r = json.loads(path.read_text())
    curves = {role: {direction: {alpha: _derived_ratios(site) for alpha, site in cells.items()}
                    for direction, cells in directions.items()}
              for role, directions in r['actual_curves'].items()}
    controls = {control: {direction: _derived_ratios(site) for direction, site in directions.items()}
                for control, directions in r['controls'].items()}
    endpoints = {}
    for role, directions in curves.items():
        endpoints[role] = {direction: dict(cells['alpha=1'], behavior_normalized_recovery=
                                          float(cells['alpha=1']['effect']['mean']) / r['behavior_D_commute'])
                           for direction, cells in directions.items()}
    identity = {k: v for k, v in r['selectivity'].items() if k.startswith('identity_')}
    identity['identity_pass'] = (identity['identity_row_count'] > 0 and identity['identity_centered_vector_finite']
                                 and identity['identity_correct_margin_max_abs_movement'] <= 1e-6
                                 and identity['identity_activation_endpoint_max_abs_error'] <= 1e-6)
    return summarize_mechanism(curves, endpoints, controls, identity,
                               r['control_availability']['unavailable_controls'], r['behavior_D_commute'])


def _derived_ratios(site):
    decomposition, collateral = dict(site['decomposition']), dict(site['robust_collateral'])
    ca, cu = decomposition['affected_checkerboard'], decomposition['unaffected_checkerboard']
    decomposition['structured_unaffected_share'] = abs(cu) / max(abs(ca) + abs(cu), 1e-12)
    collateral['mean_absolute_ratio'] = (collateral['cell_balanced_mean_absolute_unaffected']
                                         / max(collateral['cell_balanced_mean_absolute_affected'], 1e-12))
    return dict(site, decomposition=decomposition, robust_collateral=collateral)
