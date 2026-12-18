"""K4 interpolation and fixed nuisance controls; scoring uses the R1 adapter unchanged."""
import hashlib
import json
import math
from pathlib import Path
from ..graphs import derive_legal_answer_candidates
from ..models import HFMultimodalModel
from ..prompts import request_from_record
from .capture import prepare, site, score_summary

ALPHAS = (0., .25, .5, .75, 1.)
DIRECTIONS = ('H12_to_H21', 'H21_to_H12')
RANDOM_SEEDS = (731, 1459, 2903, 5801, 11617)


def interpolate(target, donor, alpha):
    if alpha == 0.:
        return target
    if alpha == 1.:
        return donor
    return target + (donor - target) * alpha


def intervene(model, request, candidates, role, donor, *, alpha=1., mode='interpolate'):
    prepared = prepare(model, request)
    index, layer = site(model)
    positions = prepared['positions'][role]
    donor = donor.to(model._resolved_device)
    values = []

    def hook(module, inputs, output):
        target = output[:, list(positions), :]
        patched = interpolate(target, donor, alpha) if mode == 'interpolate' else target + donor * alpha
        working = output.clone()
        working[:, list(positions), :] = patched
        values.append(working[:, list(positions), :].detach().clone().cpu())
        return working

    handle = layer.register_forward_hook(hook)
    try:
        scores = model.score_candidates(request, candidates)
    finally:
        handle.remove()
    assert len(values) == len(candidates)
    return scores, values


def centered_log_probabilities(scores):
    values = [float(value) for value in scores.values()]
    mean = sum(values) / 4.0
    return {key: float(scores[key]) - mean for key in sorted(scores)}


def donor_replay_score(target, patched, donor):
    keys = sorted(target)
    denominator = math.sqrt(sum((float(target[k]) - float(donor[k])) ** 2 for k in keys))
    distance = math.sqrt(sum((float(patched[k]) - float(donor[k])) ** 2 for k in keys))
    differences = [float(patched[k]) - float(donor[k]) for k in keys]
    return {'defined': denominator > 0., 'normalized_score': None if denominator == 0. else 1. - distance / denominator,
            'target_to_donor_norm': denominator, 'patched_to_donor_norm': distance,
            'centered_rmse': math.sqrt(sum(v * v for v in differences) / 4.),
            'centered_max_abs_error': max(abs(v) for v in differences)}


def random_direction(delta, seed, job_id):
    import torch
    stable = int(hashlib.sha256(f'{seed}:{job_id}'.encode()).hexdigest()[:16], 16)
    generator = torch.Generator(device='cpu')
    generator.manual_seed(stable)
    random = torch.randn(delta.shape, generator=generator, dtype=torch.float32)
    norm = torch.linalg.vector_norm(delta.float())
    random_norm = torch.linalg.vector_norm(random)
    assert bool(torch.isfinite(norm).item()) and float(norm) != 0.
    return (random * (norm / random_norm)).to(dtype=delta.dtype)


def signature(capture, role, tensor):
    positions = capture['positions'][role]
    offsets = capture['spans']['edit_2'] if role == 'second_update_span' else positions[0]
    frozen = tuple(tuple(s) for s in offsets) if isinstance(offsets, list) else offsets
    return capture['layer_index'], tuple(tensor.shape), len(positions), frozen


def control_donor(pair, direction, control, pairs, tensors):
    donor_history, target_history = ('H21', 'H12') if direction == 'H12_to_H21' else ('H12', 'H21')
    actual, target = pair[donor_history], pair[target_history]
    r, q = actual['record'], actual['record']['query']
    role = 'answer_readout'
    sig = signature(target, role, tensors[target['record']['query_id']][role])
    candidates = []
    for other in pairs:
        c = other[donor_history]
        o, oq = c['record'], c['record']['query']
        same_answer = (o['commuting']['replicate_index'] != r['commuting']['replicate_index']
                       and o['source_modality'] == r['source_modality'] and oq['type'] == q['type']
                       and oq['affected'] == q['affected'] and oq['answer'] == q['answer'])
        wrong_query = (o['commuting']['replicate_index'] == r['commuting']['replicate_index']
                       and o['source_modality'] == r['source_modality'] and oq['type'] == q['type']
                       and oq['canonical_query_id'] != q['canonical_query_id'])
        if ((control == 'same_answer_derangement' and same_answer) or (control == 'wrong_query' and wrong_query)):
            if signature(c, role, tensors[o['query_id']][role]) == sig:
                candidates.append(c)
    return min(candidates, key=lambda c: c['record']['query_id']) if candidates else None


def cross_family_loo(pair, direction, pairs, tensors, role):
    import torch
    target_capture = pair['H12' if direction == 'H12_to_H21' else 'H21']
    r, q = target_capture['record'], target_capture['record']['query']
    target = tensors[r['query_id']][role]
    sig = signature(target_capture, role, target)
    source_family = 'shortest_path' if q['type'] == 'degree' else 'degree'
    by_graph_pair = {}
    for other in pairs:
        c = other['H12']['record']
        if (c['commuting']['replicate_index'] == r['commuting']['replicate_index']
            or c['source_modality'] != r['source_modality'] or c['query']['type'] != source_family
            or c['query']['affected'] != q['affected']):
            continue
        a, b = other['H12'], other['H21']
        va, vb = tensors[a['record']['query_id']][role], tensors[b['record']['query_id']][role]
        if signature(a, role, va) != sig or signature(b, role, vb) != sig:
            continue
        by_graph_pair.setdefault(c['pair_id'], []).append(vb.float() - va.float())
    expected = len({p['H12']['record']['commuting']['replicate_index'] for p in pairs}) - 1
    if len(by_graph_pair) != expected or expected < 1:
        return None, len(by_graph_pair), expected
    pair_means = [torch.stack(by_graph_pair[k]).mean(dim=0) for k in sorted(by_graph_pair)]
    value = torch.stack(pair_means).mean(dim=0)
    if direction == 'H21_to_H12':
        value = -value
    return value.to(dtype=target.dtype, device=target.device).clone(), len(by_graph_pair), expected


def _random_job_id(split, control, direction, target_id, seed):
    # The sealed job identifier is part of the scientific random-control seed.
    base = dict(protocol='atlas_stage3b_confirmation_mechanism_v1', analysis_split=split, phase='controls',
                control=control, direction=direction, trace_role='answer_readout', requested_normalized_depth=.8,
                alpha=1., target_query_id=target_id, donor_query_id=None, random_seed=seed)
    return hashlib.sha256(json.dumps(base, sort_keys=True, separators=(',', ':'), ensure_ascii=False, allow_nan=False).encode()).hexdigest()


def run_interventions(captures_path, model_id, family, output_dir):
    from safetensors.torch import load_file
    captures = [json.loads(l) for l in captures_path.read_text().splitlines()]
    captures = [c for c in captures if c['record']['commuting']['split'] == 'heldout_test']
    by_pair, tensors = {}, {}
    for c in captures:
        r = c['record']
        key = r['pair_id'], r['source_modality'], r['query']['canonical_query_id']
        by_pair.setdefault(key, {})[r['condition']] = c
        tensors[r['query_id']] = load_file(str(captures_path.parent / c['tensor_file']))
    pairs = [p for _, p in sorted(by_pair.items())]
    model = HFMultimodalModel(model_id, family=family)
    protocol = {'protocol_id': 'likelihood_margin_stage3b_v1', 'schema_version': '1.0'}
    output_dir.mkdir(parents=True, exist_ok=True)
    unavailable = []
    with (output_dir / 'actual.jsonl').open('w') as actual_stream, (output_dir / 'controls.jsonl').open('w') as control_stream:
        for pair in pairs:
            for direction in DIRECTIONS:
                actual_donor, target = (pair['H21'], pair['H12']) if direction == 'H12_to_H21' else (pair['H12'], pair['H21'])
                r, q = target['record'], target['record']['query']
                for role in ('second_update_span', 'answer_readout'):
                    target_tensor = tensors[r['query_id']][role]
                    donor_tensor = tensors[actual_donor['record']['query_id']][role]
                    jobs = [('actual', alpha, actual_donor, donor_tensor, 'interpolate') for alpha in ALPHAS]
                    if role == 'answer_readout':
                        jobs.append(('identity', 1., target, target_tensor, 'interpolate'))
                        for i, seed in enumerate(RANDOM_SEEDS):
                            name = f'random_seed_{i}'
                            value = random_direction(donor_tensor - target_tensor, seed,
                                                     _random_job_id('heldout_test', name, direction, r['query_id'], seed))
                            jobs.append((name, 1., None, value, 'add'))
                        for name in ('same_answer_derangement', 'wrong_query'):
                            donor = control_donor(pair, direction, name, pairs, tensors)
                            if donor is None:
                                unavailable.append(dict(control=name, trace_role=role, direction=direction,
                                                        target_query_id=r['query_id'], reason='no_exact_offset_width_shape_compatible_donor'))
                            else:
                                jobs.append((name, 1., donor, tensors[donor['record']['query_id']][role], 'interpolate'))
                        value, count, expected = cross_family_loo(pair, direction, pairs, tensors, role)
                        if value is None:
                            unavailable.append(dict(control='cross_family_loo', trace_role=role, direction=direction,
                                                    target_query_id=r['query_id'], reason='incomplete_exact_offset_width_shape_compatible_loo_pool',
                                                    compatible_source_graph_pair_count=count, required_source_graph_pair_count=expected))
                        else:
                            jobs.append(('cross_family_loo', 1., None, value, 'add'))
                    derived = derive_legal_answer_candidates(r, protocol)
                    for control, alpha, donor, value, mode in jobs:
                        assert signature(target, role, target_tensor) == signature(actual_donor, role, donor_tensor)
                        result, patched = intervene(model, request_from_record(r, Path(target['manifest_dir'])),
                                                    derived.candidates, role, value, alpha=alpha, mode=mode)
                        scores = score_summary(derived, result)
                        centered = centered_log_probabilities(scores['candidate_sum_log_probabilities'])
                        baseline = target['centered_candidate_sum_log_probabilities']
                        donor_centered = donor['centered_candidate_sum_log_probabilities'] if donor else None
                        row = dict(control=control, alpha=alpha, trace_role=role, direction=direction,
                                   pair_id=r['pair_id'], replicate=r['commuting']['replicate_index'], source_modality=r['source_modality'],
                                   query_family=q['type'], affected=q['affected'], requested_normalized_depth=.8,
                                   baseline_centered_log_probabilities=baseline, intervened_centered_log_probabilities=centered,
                                   donor_centered_log_probabilities=donor_centered,
                                   donor_replay=donor_replay_score(baseline, centered, donor_centered) if donor else None,
                                   activation_endpoint_max_abs_error=max(float((v.float() - value.float()).abs().max().item()) for v in patched) if control == 'identity' else None,
                                   baseline_correct_margin=target['scores']['correct_margin'], intervened_correct_margin=scores['correct_margin'],
                                   margin_movement=scores['correct_margin'] - target['scores']['correct_margin'])
                        (actual_stream if control == 'actual' else control_stream).write(json.dumps(row, sort_keys=True) + '\n')
    (output_dir / 'unavailable.json').write_text(json.dumps(unavailable, indent=2) + '\n')
