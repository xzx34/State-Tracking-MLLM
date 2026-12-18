"""Final-state H2/H3 with the sealed paired-swap and bootstrap arithmetic."""

from __future__ import annotations

from bisect import bisect_left, bisect_right

from collections import defaultdict

from collections.abc import Mapping, Sequence

import json, math, random, statistics

from typing import Any

from ..stats import _quantile

MODEL_FAMILIES = ('qwen3_vl', 'gemma4')

FAMILIES = ('degree', 'shortest_path')

SOURCES = TERMINALS = ('text', 'image')

def _accepted_swap_delta_intervals(first_sum: float, second_sum: float) -> list[tuple[float, float]]:
    """Solve |A+d|-|B-d| >= |A|-|B| as a union of closed intervals."""
    threshold = abs(first_sum) - abs(second_sum)
    tolerance = 1e-12 * max(1.0, abs(threshold))
    breaks = sorted((-first_sum, second_sum))
    ranges = ((-math.inf, breaks[0]), (breaks[0], breaks[1]), (breaks[1], math.inf))
    accepted: list[tuple[float, float]] = []
    for (lower, upper) in ranges:
        if math.isinf(lower):
            sample = upper - max(1.0, abs(upper) + 1.0)
        elif math.isinf(upper):
            sample = lower + max(1.0, abs(lower) + 1.0)
        else:
            sample = (lower + upper) / 2.0
        first_sign = 1.0 if sample + first_sum >= 0.0 else -1.0
        second_sign = 1.0 if second_sum - sample >= 0.0 else -1.0
        slope = first_sign + second_sign
        intercept = first_sign * first_sum - second_sign * second_sum
        target = threshold - tolerance
        if slope == 0.0:
            if intercept >= target:
                accepted.append((lower, upper))
            continue
        crossing = (target - intercept) / slope
        if slope > 0.0:
            candidate = (max(lower, crossing), upper)
        else:
            candidate = (lower, min(upper, crossing))
        if candidate[0] <= candidate[1]:
            accepted.append(candidate)
    merged: list[tuple[float, float]] = []
    for (lower, upper) in accepted:
        if merged and lower <= merged[-1][1] + tolerance:
            merged[-1] = (merged[-1][0], max(merged[-1][1], upper))
        else:
            merged.append((lower, upper))
    return merged

def _subset_sums(values: Sequence[float]) -> list[float]:
    sums = [0.0]
    for value in values:
        sums += [candidate + value for candidate in sums[:]]
    return sums

def exact_one_sided_paired_swap(first: Sequence[float], second: Sequence[float]) -> dict[str, Any]:
    """Exact paired-swap tail for abs(mean(first))-abs(mean(second))."""
    first_values = [float(value) for value in first]
    second_values = [float(value) for value in second]
    differences = [second_value - first_value for (first_value, second_value) in zip(first_values, second_values, strict=True)]
    midpoint = len(differences) // 2
    left = _subset_sums(differences[:midpoint])
    right = sorted(_subset_sums(differences[midpoint:]))
    intervals = _accepted_swap_delta_intervals(sum(first_values), sum(second_values))
    tail = 0
    for left_sum in left:
        for (lower, upper) in intervals:
            start = 0 if math.isinf(lower) and lower < 0 else bisect_left(right, lower - left_sum)
            stop = len(right) if math.isinf(upper) and upper > 0 else bisect_right(right, upper - left_sum)
            tail += max(0, stop - start)
    assignments = 2 ** len(first_values)
    return {'p': tail / assignments, 'alternative': 'greater_than_zero', 'assignments': assignments, 'method': 'exact_paired_swap_randomization_meet_in_the_middle'}

def summarize_nonlinear_paired_swap(rows: Sequence[tuple[str, int, float, float]], *, bootstrap_samples: int, bootstrap_seed: int, first_label: str, second_label: str) -> dict[str, Any]:
    ordered = sorted(rows, key=lambda item: item[1])
    first = [float(item[2]) for item in ordered]
    second = [float(item[3]) for item in ordered]
    rng = random.Random(bootstrap_seed)
    primary_bootstrap: list[float] = []
    secondary_bootstrap: list[float] = []
    for _ in range(bootstrap_samples):
        indices = [rng.randrange(len(ordered)) for _ in ordered]
        primary_bootstrap.append(abs(statistics.fmean((first[index] for index in indices))) - abs(statistics.fmean((second[index] for index in indices))))
        secondary_bootstrap.append(statistics.fmean((abs(first[index]) - abs(second[index]) for index in indices)))
    primary = abs(statistics.fmean(first)) - abs(statistics.fmean(second))
    secondary = statistics.fmean((abs(first_value) - abs(second_value) for (first_value, second_value) in zip(first, second, strict=True)))
    return {'estimate': primary, 'bootstrap_95_interval': [_quantile(primary_bootstrap, 0.025), _quantile(primary_bootstrap, 0.975)], 'bootstrap_samples': bootstrap_samples, 'bootstrap_seed': bootstrap_seed, 'exact_paired_swap': exact_one_sided_paired_swap(first, second), 'pair_count': len(ordered), 'pair_effects': [{'pair_id': pair_id, 'replicate': replicate, first_label: first_value, second_label: second_value, 'secondary_pairwise_absolute_change': abs(first_value) - abs(second_value)} for ((pair_id, replicate, _, _), first_value, second_value) in zip(ordered, first, second, strict=True)], 'secondary_pairwise_absolute_change': {'estimand': f'mean(abs({first_label}_i)-abs({second_label}_i))', 'estimate': secondary, 'bootstrap_95_interval': [_quantile(secondary_bootstrap, 0.025), _quantile(secondary_bootstrap, 0.975)]}}

def _apply_holm(panels: list[dict[str, Any]], *, family_id: str, alpha: float) -> None:
    indexed: list[tuple[float, int]] = []
    for (index, panel) in enumerate(panels):
        indexed.append((float(panel['effect']['exact_paired_swap']['p']), index))
    indexed.sort(key=lambda item: (item[0], item[1]))
    running = 0.0
    adjusted: dict[int, float] = {}
    total = len(indexed)
    for (rank, (raw, index)) in enumerate(indexed):
        running = max(running, min(1.0, raw * (total - rank)))
        adjusted[index] = running
    for (index, panel) in enumerate(panels):
        effect = panel['effect']
        lower = float(effect['bootstrap_95_interval'][0])
        panel['multiplicity'] = {'method': 'Holm', 'family_id': family_id, 'family_size': total, 'adjusted_p': adjusted[index], 'alpha': alpha, 'reject': adjusted[index] <= alpha}
        panel['confirmation_gate'] = {'bootstrap_ci_lower_strictly_positive': lower > 0, 'holm_reject': adjusted[index] <= alpha, 'pass': lower > 0 and adjusted[index] <= alpha}

def _pair_ids(rows, metadata_key):
    return {r[metadata_key]['replicate_index']: r['pair_id'] for r in rows}

def _matched_route_effects(rows: Sequence[Mapping[str, Any]], *, metadata_key: str, history_field: str | None, histories: tuple[str, str], panel_fields: Sequence[str]) -> tuple[dict[tuple[Any, ...], float], dict[int, str]]:
    """Build (control-treatment)_affected-unaffected cells for each panel."""
    history_values: dict[tuple[Any, ...], dict[str, float]] = defaultdict(dict)
    pairs = _pair_ids(rows, metadata_key)
    for row in rows:
        metadata = row[metadata_key]
        query = row.get('query')
        family = query.get('type')
        match_id = query.get('match_id')
        canonical = query.get('canonical_query_id')
        role = query.get('query_role')
        replicate = int(metadata['replicate_index'])
        panel = tuple((row[field] if field in row else metadata[field] for field in panel_fields))
        key = (replicate, *panel, str(family), str(match_id), query.get('affected') is True, str(canonical), str(role))
        history = str(metadata[history_field]) if history_field is not None else str(row['condition'])
        history_values[key][history] = float(row.get('margin'))
    deltas: dict[tuple[Any, ...], list[float]] = defaultdict(list)
    for (key, values) in history_values.items():
        (replicate, *middle, family, match_id, affected, _, _) = key
        deltas[(replicate, *middle, family, match_id, affected)].append(values[histories[1]] - values[histories[0]])
    panel_values: dict[tuple[Any, ...], float] = {}
    panel_prefixes = {key[:-2] for key in deltas}
    for prefix in panel_prefixes:
        (replicate, *panel, family) = prefix
        match_ids = {key[-2] for key in deltas if key[:-2] == prefix}
        matched: list[float] = []
        for match_id in match_ids:
            affected = deltas.get((*prefix, match_id, True), [])
            unaffected = deltas.get((*prefix, match_id, False), [])
            matched.append(statistics.fmean(affected) - statistics.fmean(unaffected))
        panel_values[(replicate, *panel, family)] = statistics.fmean(matched)
    return (panel_values, pairs)

def _checkerboards(route: Mapping[tuple[Any, ...], float], pairs: Mapping[int, str], *, replicates: Sequence[int], panels: Sequence[tuple[Any, ...]]) -> dict[tuple[Any, ...], tuple[str, float]]:
    result: dict[tuple[Any, ...], tuple[str, float]] = {}
    for replicate in replicates:
        for panel in panels:
            cells = {(source, family): route[(replicate, *panel, source, family)] for source in SOURCES for family in FAMILIES}
            effect = cells['text', 'degree'] - cells['text', 'shortest_path'] - (cells['image', 'degree'] - cells['image', 'shortest_path'])
            result[(*panel, replicate)] = (pairs[replicate], effect)
    return result

def _no_refresh_checkerboards(rows: Sequence[Mapping[str, Any]], replicates: Sequence[int]) -> dict[int, tuple[str, float]]:
    (route, pairs) = _matched_route_effects(rows, metadata_key='stage3b', history_field=None, histories=('real_edit', 'idempotent_noop'), panel_fields=('source_modality',))
    values = _checkerboards(route, pairs, replicates=replicates, panels=((),))
    return {replicate: values[replicate,] for replicate in replicates}

def _refresh_checkerboards(rows: Sequence[Mapping[str, Any]], replicates: Sequence[int]) -> dict[tuple[str, str, int], tuple[str, float]]:
    (route, pairs) = _matched_route_effects(rows, metadata_key='refresh_specificity', history_field='history', histories=('real_edit', 'idempotent_noop'), panel_fields=('terminal_modality', 'refresh_content', 'source_modality'))
    panels = (('text', 'correct_final'), ('image', 'correct_final'), ('image', 'stale_initial'))
    return _checkerboards(route, pairs, replicates=replicates, panels=panels)

def analyze_joined(joined: Mapping[str, Mapping[str, Sequence[Mapping[str, Any]]]], *, replicates: Sequence[int], samples: int, seed: int, alpha: float) -> dict[str, Any]:
    """Compute the frozen hypotheses directly from joined manifest/score rows."""
    no_refresh: dict[str, dict[int, tuple[str, float]]] = {}
    refresh: dict[str, dict[tuple[str, str, int], tuple[str, float]]] = {}
    for family in MODEL_FAMILIES:
        no_refresh[family] = _no_refresh_checkerboards(joined[family]['no_refresh'], replicates)
        refresh[family] = _refresh_checkerboards(joined[family]['refresh'], replicates)
    h2: list[dict[str, Any]] = []
    for (family_index, family) in enumerate(MODEL_FAMILIES):
        for (terminal_index, terminal) in enumerate(TERMINALS):
            rows: list[tuple[str, int, float, float]] = []
            for replicate in replicates:
                (baseline_pair, baseline_d) = no_refresh[family][replicate]
                (refresh_pair, refreshed_d) = refresh[family][terminal, 'correct_final', replicate]
                rows.append((baseline_pair, replicate, baseline_d, refreshed_d))
            h2.append({'model_family': family, 'terminal_modality': terminal, 'estimand': 'abs(mean(D_no_refresh))-abs(mean(D_correct_refresh))', 'effect': summarize_nonlinear_paired_swap(rows, bootstrap_samples=samples, bootstrap_seed=seed + 200 + family_index * 10 + terminal_index, first_label='D_no_refresh', second_label='D_correct_refresh')})
    _apply_holm(h2, family_id='H2_correct_refresh_two_models_by_two_terminals', alpha=alpha)
    h3: list[dict[str, Any]] = []
    for (family_index, family) in enumerate(MODEL_FAMILIES):
        rows = []
        for replicate in replicates:
            (correct_pair, correct_d) = refresh[family]['image', 'correct_final', replicate]
            (stale_pair, stale_d) = refresh[family]['image', 'stale_initial', replicate]
            rows.append((correct_pair, replicate, stale_d, correct_d))
        h3.append({'model_family': family, 'terminal_modality': 'image', 'estimand': 'abs(mean(D_stale_initial))-abs(mean(D_correct_final))', 'effect': summarize_nonlinear_paired_swap(rows, bootstrap_samples=samples, bootstrap_seed=seed + 300 + family_index, first_label='D_stale_initial', second_label='D_correct_final')})
    _apply_holm(h3, family_id='H3_image_stale_specificity_two_models', alpha=alpha)
    return {'H2_correct_refresh': {'claim': 'correct complete refresh reduces the absolute aggregate residual', 'panels': h2, 'all_panels_pass': all((panel['confirmation_gate']['pass'] for panel in h2))}, 'H3_image_stale_specificity': {'claim': 'image-terminal stale refresh leaves more absolute aggregate residual than correct refresh', 'panels': h3, 'all_panels_pass': all((panel['confirmation_gate']['pass'] for panel in h3))}}


def analyze_effects_report(path):
    original = json.loads(path.read_text())['hypotheses']
    result = {}
    for name, labels, family_id in [
        ('H2_correct_refresh', ('D_no_refresh', 'D_correct_refresh'), 'H2_correct_refresh_two_models_by_two_terminals'),
        ('H3_image_stale_specificity', ('D_stale_initial', 'D_correct_final'), 'H3_image_stale_specificity_two_models')]:
        panels = []
        for panel in original[name]['panels']:
            effect = panel['effect']
            rows = [(r['pair_id'], r['replicate'], r[labels[0]], r[labels[1]]) for r in effect['pair_effects']]
            panels.append({k: panel[k] for k in ('model_family', 'terminal_modality', 'estimand')})
            panels[-1]['effect'] = summarize_nonlinear_paired_swap(
                rows, bootstrap_samples=10_000,
                bootstrap_seed=effect['bootstrap_seed'], first_label=labels[0], second_label=labels[1])
        _apply_holm(panels, family_id=family_id, alpha=0.05)
        result[name] = {'claim': original[name]['claim'], 'panels': panels,
                        'all_panels_pass': all(p['confirmation_gate']['pass'] for p in panels)}
    return result


def analyze_scores(paths):
    joined = {family: {'no_refresh': [], 'refresh': []} for family in MODEL_FAMILIES}
    for path in paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            key = 'stage3b' if row['terminal_modality'] == 'none' else 'refresh_specificity'
            if row[key]['split'] != 'heldout_test':
                continue
            row['margin'] = row['candidate_scoring']['correct_margin_sum_log_probability']
            model = row['model_id'].lower()
            family = 'gemma4' if 'gemma' in model else 'qwen3_vl'
            joined[family]['no_refresh' if key == 'stage3b' else 'refresh'].append(row)
    return analyze_joined(joined, replicates=range(24, 48), samples=10_000, seed=20260901, alpha=0.05)
