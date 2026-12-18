"""Relational agreement through within-model cosine RDM ranks."""

from __future__ import annotations

import bisect, json, math, random, statistics

from collections import defaultdict

from collections.abc import Sequence

from typing import Any

MODEL_FAMILIES = ('qwen3_vl', 'gemma4')

SOURCE_MODALITIES = ('text', 'image')

TRACE_ROLES = ('second_update_span', 'answer_readout')

SPLIT_REPLICATES = {'heldout_test': tuple(range(24, 48))}

MINIMUM_COMPLETE_PAIRED_REPLICATES = 18
FWER_ALPHA = .05
SCHEMA_VERSION = '1.0'
PROTOCOL = 'atlas_stage3b_confirmation_cross_model_geometry_v1'
POOLING_SCHEMA = 'mean_pool_all_batch_token_axes_preserve_hidden_then_H12_minus_H21'

def _python_cosine(left: Sequence[float], right: Sequence[float]) -> float:
    dot = sum((a * b for a, b in zip(left, right)))
    left_norm = math.sqrt(sum((value * value for value in left)))
    right_norm = math.sqrt(sum((value * value for value in right)))
    return max(-1.0, min(1.0, dot / (left_norm * right_norm)))

def _cosine_rdm(vectors: Sequence[Any]) -> tuple[list[float], list[float]]:
    """Return vector norms and upper-triangle cosine distances.

    Python sequences support dependency-light fixtures; production tensors stay
    in their native torch backend so hidden-width operations remain vectorized.
    """
    if hasattr(vectors[0], 'detach'):
        import torch
        matrix = torch.stack([value.reshape(-1).float() for value in vectors])
        norms = torch.linalg.vector_norm(matrix, dim=1)
        unit = matrix / norms[:, None]
        triangle = torch.triu_indices(len(vectors), len(vectors), offset=1)
        distances = 1.0 - (unit @ unit.T)[triangle[0], triangle[1]]
        return ([float(value) for value in norms.tolist()], [float(value) for value in distances.tolist()])
    rows = [[float(value) for value in vector] for vector in vectors]
    norms = [math.sqrt(sum((value * value for value in row))) for row in rows]
    distances = [1.0 - _python_cosine(rows[left], rows[right]) for left in range(len(rows)) for right in range(left + 1, len(rows))]
    return (norms, distances)

def _average_ranks(values: Sequence[float]) -> list[float]:
    ordered = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    cursor = 0
    while cursor < len(ordered):
        end = cursor + 1
        while end < len(ordered) and values[ordered[end]] == values[ordered[cursor]]:
            end += 1
        rank = (cursor + 1 + end) / 2
        for index in ordered[cursor:end]:
            ranks[index] = rank
        cursor = end
    return ranks

def _spearman(left: Sequence[float], right: Sequence[float]) -> float:
    left_rank = _average_ranks(left)
    right_rank = _average_ranks(right)
    left_mean = statistics.fmean(left_rank)
    right_mean = statistics.fmean(right_rank)
    numerator = sum(((a - left_mean) * (b - right_mean) for a, b in zip(left_rank, right_rank)))
    left_scale = math.sqrt(sum(((value - left_mean) ** 2 for value in left_rank)))
    right_scale = math.sqrt(sum(((value - right_mean) ** 2 for value in right_rank)))
    return numerator / (left_scale * right_scale)

def _quantile(values: Sequence[float], probability: float) -> float:
    ordered = sorted((float(value) for value in values))
    position = (len(ordered) - 1) * probability
    lower, upper = (math.floor(position), math.ceil(position))
    if lower == upper:
        return ordered[lower]
    weight = position - lower
    return ordered[lower] * (1.0 - weight) + ordered[upper] * weight

def _bootstrap(values: Sequence[float], *, samples: int, seed: int) -> list[float]:
    generator = random.Random(seed)
    estimates = [statistics.fmean((generator.choice(values) for _ in values)) for _ in range(samples)]
    return [_quantile(estimates, 0.025), _quantile(estimates, 0.975)]

def _one_sided_exact_sign_flip(values: Sequence[float]) -> dict[str, Any]:
    observed_sum = sum(values)
    permutations = 1 << len(values)
    midpoint = len(values) // 2

    def signed_sums(items: Sequence[float]) -> list[float]:
        sums = [0.0]
        for value in items:
            sums = [subtotal - value for subtotal in sums] + [subtotal + value for subtotal in sums]
        return sums
    left = signed_sums(values[:midpoint])
    right = sorted(signed_sums(values[midpoint:]))
    extreme = sum((len(right) - bisect.bisect_left(right, observed_sum - subtotal - 1e-15) for subtotal in left))
    return {'method': 'exact paired sign flip within replicate cluster', 'alternative': 'greater', 'permutation_count': permutations, 'p_value': extreme / permutations}

def _holm(p_values: Sequence[float]) -> list[float]:
    order = sorted(range(len(p_values)), key=lambda index: p_values[index])
    adjusted = [0.0] * len(p_values)
    running = 0.0
    for rank, index in enumerate(order):
        running = max(running, (len(p_values) - rank) * float(p_values[index]))
        adjusted[index] = min(1.0, running)
    return adjusted

def summarize_geometry(site_results, bootstrap_samples=10000, bootstrap_seed=20260901) -> dict[str, Any]:
    site_results = [dict(site) for site in site_results]
    analysis_split = 'heldout_test'
    rhos = {(s['source_modality'], s['trace_role'], r['replicate']): r['rho'] for s in site_results for r in s['replicate_rdm_spearman']}
    for si, source in enumerate(SOURCE_MODALITIES):
        for ri, role in enumerate(TRACE_ROLES):
            s = next((s for s in site_results if s['source_modality'] == source and s['trace_role'] == role))
            values = [r['rho'] for r in s['replicate_rdm_spearman'] if r['rho'] is not None]
            sufficient = len(values) >= MINIMUM_COMPLETE_PAIRED_REPLICATES
            s.update(defined_replicate_count=len(values), undefined_replicate_count=24 - len(values), threshold_pass=sufficient, mean_rho=statistics.fmean(values) if values else None, replicate_cluster_bootstrap_95_interval=_bootstrap(values, samples=bootstrap_samples, seed=bootstrap_seed + si * 10 + ri) if sufficient else None)
    contrasts: list[dict[str, Any]] = []
    for source_index, source in enumerate(SOURCE_MODALITIES):
        complete = [replicate for replicate in SPLIT_REPLICATES[analysis_split] if all((rhos[source, role, replicate] is not None for role in TRACE_ROLES))]
        differences = [float(rhos[source, 'second_update_span', replicate]) - float(rhos[source, 'answer_readout', replicate]) for replicate in complete]
        sufficient = len(complete) >= MINIMUM_COMPLETE_PAIRED_REPLICATES
        test = _one_sided_exact_sign_flip(differences) if sufficient else {'method': 'exact paired sign flip within replicate cluster', 'alternative': 'greater', 'permutation_count': None, 'p_value': None, 'not_computed_reason': 'insufficient_complete_paired_replicates'}
        contrasts.append({'source_modality': source, 'contrast': 'rho(second_update_span@0.8)-rho(answer_readout@0.8)', 'complete_paired_replicates': complete, 'excluded_replicates': [replicate for replicate in SPLIT_REPLICATES[analysis_split] if replicate not in complete], 'complete_paired_replicate_count': len(complete), 'minimum_complete_paired_replicates': MINIMUM_COMPLETE_PAIRED_REPLICATES, 'threshold_pass': sufficient, 'imputation_performed': False, 'estimate': statistics.fmean(differences) if differences else None, 'replicate_paired_differences': differences, 'replicate_cluster_bootstrap_95_interval': _bootstrap(differences, samples=bootstrap_samples, seed=bootstrap_seed + 100 + source_index) if sufficient else None, 'paired_sign_flip_test': test})
    p_values = [row['paired_sign_flip_test']['p_value'] for row in contrasts]
    if any((value is None for value in p_values)):
        holm_status = 'not_computed_fail_closed_incomplete_stratum'
        adjusted: list[float | None] = [None] * len(contrasts)
    else:
        holm_status = 'complete'
        adjusted = _holm([float(value) for value in p_values])
    for row, corrected in zip(contrasts, adjusted, strict=True):
        row['paired_sign_flip_test'].update({'holm_family_size': 2, 'fwer_alpha': FWER_ALPHA, 'holm_bonferroni_adjusted_p_value': corrected, 'reject_holm_bonferroni_fwer_0_05': None if corrected is None else corrected <= FWER_ALPHA})
    base = {'schema_version': SCHEMA_VERSION, 'protocol': PROTOCOL, 'phase': 'heldout_cross_model_geometry_complete', 'analysis_split': 'heldout_test', 'replicates': list(SPLIT_REPLICATES['heldout_test']), 'model_families': list(MODEL_FAMILIES), 'site_results': site_results, 'role_contrasts': contrasts, 'holm_correction': {'method': 'Holm-Bonferroni', 'family': 'two fixed source-modality role contrasts', 'family_size': 2, 'status': holm_status, 'fwer_alpha': FWER_ALPHA}, 'interpretation': {'shared_geometry_is_not_shared_neurons': True, 'shared_geometry_is_not_a_shared_algorithm': True, 'site_selection_performed': False, 'raw_neuron_alignment_performed': False}, 'development_opened': True, 'heldout_opened': True}
    return base


def _rdm(rows):
    ordered = sorted(rows, key=lambda row: str(row['item_id']))
    labels = [str(row['item_id']) for row in ordered]
    vectors = [r['vector'] for r in ordered]
    zero = any(float(v.float().norm().item()) == 0 if hasattr(v, 'detach')
               else sum(float(x) ** 2 for x in v) == 0 for v in vectors)
    return (labels, None, 'zero_norm_order_contrast') if zero else (labels, _cosine_rdm(vectors)[1], None)


def analyze_confirmation_geometry(model_rows, *, bootstrap_samples=10_000, bootstrap_seed=20260901):
    indexed = {}
    for family, rows in model_rows.items():
        cells = defaultdict(list)
        for row in rows:
            cells[(int(row['replicate']), str(row['source_modality']), str(row['trace_role']))].append(row)
        indexed[family] = cells
    sites = []
    for source in SOURCE_MODALITIES:
        for role in TRACE_ROLES:
            observations = []
            for rep in range(24, 48):
                ll, left, lr = _rdm(indexed[MODEL_FAMILIES[0]][rep, source, role])
                rl, right, rr = _rdm(indexed[MODEL_FAMILIES[1]][rep, source, role])
                assert ll == rl
                reason = ('zero_norm_order_contrast' if left is None or right is None else
                          'rdm_rank_zero_variance' if len(set(left)) == 1 or len(set(right)) == 1 else None)
                rho = None if reason else _spearman(left, right)
                observations.append(dict(replicate=rep, status='defined' if rho is not None else 'undefined',
                                         rho=rho, undefined_reason=reason, left_undefined_reason=lr,
                                         right_undefined_reason=rr, item_labels=ll))
            sites.append(dict(source_modality=source, trace_role=role, requested_normalized_depth=.8,
                              activation_pooling=POOLING_SCHEMA, comparison_space='within-model cosine RDM ranks',
                              raw_neuron_alignment=False, replicate_rdm_spearman=observations,
                              minimum_complete_paired_replicates=18))
    return summarize_geometry(sites, bootstrap_samples, bootstrap_seed)


def geometry_from_captures(paths):
    from safetensors.torch import load_file
    model_rows = {}
    for path in paths:
        records = [json.loads(l) for l in path.read_text().splitlines()]
        indexed = defaultdict(dict)
        for c in records:
            r = c['record']
            indexed[r['pair_id'], r['source_modality'], r['query']['canonical_query_id']][r['condition']] = c
        rows = []
        for pair in indexed.values():
            a, b = pair['H12'], pair['H21']
            ta, tb = load_file(str(path.parent / a['tensor_file'])), load_file(str(path.parent / b['tensor_file']))
            r, q = a['record'], a['record']['query']
            for role in TRACE_ROLES:
                va, vb = ta[role].detach().cpu().float(), tb[role].detach().cpu().float()
                vector = va.reshape(-1, int(va.shape[-1])).mean(dim=0) - vb.reshape(-1, int(vb.shape[-1])).mean(dim=0)
                rows.append(dict(replicate=r['commuting']['replicate_index'], source_modality=r['source_modality'],
                                 trace_role=role, item_id=q['type'] + (':affected' if q['affected'] else ':unaffected'), vector=vector))
        model_rows[records[0]['model_family']] = rows
    return analyze_confirmation_geometry(model_rows)
