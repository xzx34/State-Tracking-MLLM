from __future__ import annotations

from collections import defaultdict
from collections.abc import Mapping, Sequence
import json
from typing import Any
from ..stats import (_apply_holm, bootstrap_mean, exact_two_sided_sign_flip,
                     holm_adjust, matched_sign_flip_q, summarize_paired_effects)

SOURCES = ('text', 'image')
FAMILIES = ('degree', 'shortest_path')
CELLS = [(source, family) for source in SOURCES for family in FAMILIES]


def _pair_ids(rows, metadata_key):
    return {row[metadata_key]['replicate_index']: row['pair_id'] for row in rows}


def _commuting_checkerboards(rows: Sequence[Mapping[str, Any]], replicates: Sequence[int]) -> dict[int, tuple[str, float]]:
    histories: dict[tuple[int, str, str, bool, str], dict[str, float]] = defaultdict(dict)
    pairs = _pair_ids(rows, 'commuting')
    for row in rows:
        metadata = row['commuting']
        query = row.get('query')
        key = (
            int(metadata['replicate_index']), str(row['source_modality']),
            str(query.get('type')), query.get('affected') is True,
            str(query.get('match_id')),
        )
        history = str(metadata.get('history_id'))
        histories[key][history] = float(row['margin'])
    deltas: dict[tuple[int, str, str, bool], list[float]] = defaultdict(list)
    for key, values in histories.items():
        replicate, source, family, affected, _ = key
        deltas[replicate, source, family, affected].append(values['H21'] - values['H12'])
    route: dict[tuple[int, str, str], float] = {}
    for replicate in replicates:
        for source in SOURCES:
            for family in FAMILIES:
                affected = deltas.get((replicate, source, family, True), [])
                unaffected = deltas.get((replicate, source, family, False), [])
                route[replicate, source, family] = affected[0] - unaffected[0]
    result: dict[int, tuple[str, float]] = {}
    for replicate in replicates:
        effect = (
            route[replicate, 'text', 'degree']
            - route[replicate, 'text', 'shortest_path']
            - route[replicate, 'image', 'degree']
            + route[replicate, 'image', 'shortest_path']
        )
        result[replicate] = (pairs[replicate], effect)
    return result


def analyze_effects_report(path):
    original = json.loads(path.read_text())['hypotheses']['H1_commuting']
    panels = []
    for panel in original['panels']:
        effect = panel['effect']
        rows = [(row['pair_id'], row['replicate'], row['effect']) for row in effect['pair_effects']]
        panels.append({
            'model_family': panel['model_family'], 'estimand': panel['estimand'],
            'effect': summarize_paired_effects(
                rows, expected_replicates=range(24, 48),
                bootstrap_samples=10_000, bootstrap_seed=effect['bootstrap_seed']),
        })
    _apply_holm(panels, family_id='H1_D_commute_two_models', alpha=0.05)
    return {'H1_commuting': {
        'claim': 'D_commute is greater than zero in both models', 'panels': panels,
        'all_panels_pass': all(panel['confirmation_gate']['pass'] for panel in panels),
    }}


def _accuracy(rows):
    correct = sum(row['top'] == row['candidate_scoring']['correct_candidate_id'] for row in rows)
    return {'correct': correct, 'count': len(rows), 'accuracy': correct / len(rows)}


def _seed(model_id):
    checkpoint = model_id.rstrip('/').split('/')[-1].casefold()
    if checkpoint == 'qwen3-vl-8b-instruct':
        return 20261001
    if checkpoint == 'gemma-4-12b-it':
        return 20261002
    return 20261110


def analyze_score_file(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    rows = [row for row in rows if row['commuting']['split'] == 'heldout_test']
    model_id = rows[0]['model_id']
    groups, histories = defaultdict(list), defaultdict(dict)
    for row in rows:
        scoring = row['candidate_scoring']
        row['top'] = max(scoring['candidates'], key=lambda item: item['sum_log_probability'])['candidate_id']
        row['margin'] = scoring['correct_margin_sum_log_probability']
        replicate = row['commuting']['replicate_index']
        source, family = row['source_modality'], row['query']['type']
        role = 'affected' if row['query']['affected'] else 'matched_unaffected'
        history = row['commuting']['history_id']
        groups[(source, family, role, history)].append(row)
        histories[(replicate, source, family, role)][history] = row
    accuracy = {'overall': _accuracy(rows), 'conditions': [
        dict(zip(('presentation', 'family', 'role', 'history'), key), **_accuracy(group))
        for key, group in sorted(groups.items())]}
    changes = defaultdict(lambda: {'pairs': 0, 'changed': 0, 'correct_both': 0})
    deltas = {}
    for (replicate, source, family, role), pair in sorted(histories.items()):
        h12, h21 = pair['H12'], pair['H21']
        cell = changes[(source, family, role)]
        cell['pairs'] += 1
        cell['changed'] += int(h12['top'] != h21['top'])
        cell['correct_both'] += int(all(row['top'] == row['candidate_scoring']['correct_candidate_id']
                                        for row in (h12, h21)))
        deltas[(replicate, source, family, role)] = h21['margin'] - h12['margin']
    answer_changes = {
        'total': {key: sum(cell[key] for cell in changes.values())
                  for key in ('pairs', 'changed', 'correct_both')},
        'conditions': [dict(zip(('presentation', 'family', 'role'), key), **cell)
                       for key, cell in sorted(changes.items())],
    }
    replicates = sorted({row['commuting']['replicate_index'] for row in rows})
    cells, e_columns = [], []
    for source, family in CELLS:
        affected = [deltas[(rep, source, family, 'affected')] for rep in replicates]
        unaffected = [deltas[(rep, source, family, 'matched_unaffected')] for rep in replicates]
        effects = [a - u for a, u in zip(affected, unaffected)]
        e_columns.append(effects)
        cells.append({'presentation': source, 'family': family,
                      'delta_A': bootstrap_mean(affected), 'delta_U': bootstrap_mean(unaffected),
                      'E': bootstrap_mean(effects), 'positive_instances': sum(e > 0 for e in effects)})
    checkerboards = _commuting_checkerboards(rows, replicates)
    theta = summarize_paired_effects(
        [(checkerboards[rep][0], rep, checkerboards[rep][1]) for rep in replicates],
        expected_replicates=replicates, bootstrap_samples=10_000, bootstrap_seed=_seed(model_id))
    values = [checkerboards[rep][1] for rep in replicates]
    theta['positive_instances'] = sum(value > 0 for value in values)
    theta['two_sided_exact_sign_flip_p'] = exact_two_sided_sign_flip(values)
    q_e = matched_sign_flip_q(list(zip(*e_columns, strict=True)))
    q_e['columns'] = [{'presentation': source, 'family': family} for source, family in CELLS]
    return {'score_file': str(path), 'model_id': model_id, 'row_count': len(rows),
            'accuracy': accuracy, 'answer_changes': answer_changes, 'cells': cells,
            'theta': theta, 'q_e': q_e}


def analyze_scores(paths):
    reports = [analyze_score_file(path) for path in paths]
    return {'scores': reports, 'holm': {
        'method': 'Holm', 'alpha': 0.05, 'family_size': len(reports),
        'theta_one_sided': [dict(score_file=str(path), **adjustment) for path, adjustment in zip(
            paths, holm_adjust([report['theta']['exact_sign_flip']['p'] for report in reports]))],
        'q_e': [dict(score_file=str(path), **adjustment) for path, adjustment in zip(
            paths, holm_adjust([report['q_e']['p'] for report in reports]))],
    }}


def analyze_wording_scores(scores_a, scores_b):
    rows, margins = {}, {}
    replicates = list(range(24, 48))
    for wording, path in (('a', scores_a), ('b', scores_b)):
        rows[wording] = {}
        for line in path.read_text().splitlines():
            row = json.loads(line)
            if row['commuting']['split'] != 'heldout_test':
                continue
            scoring = row['candidate_scoring']
            row['top'] = max(scoring['candidates'], key=lambda item: item['sum_log_probability'])['candidate_id']
            row['margin'] = scoring['correct_margin_sum_log_probability']
            rows[wording][row['query_id']] = row
            key = (wording, row['commuting']['replicate_index'], row['source_modality'],
                   row['query']['type'], row['query']['affected'], row['commuting']['history_id'])
            margins[key] = row['margin']
    assert rows['a'].keys() == rows['b'].keys() and len(rows['a']) == 384

    def summarize(histories, orders):
        oa, ob = orders['a'], orders['b']
        v12 = [b - a for a, b in zip(histories['a', 'H12'], histories['b', 'H12'])]
        v21 = [b - a for a, b in zip(histories['a', 'H21'], histories['b', 'H21'])]
        values = {'O_a': oa, 'O_b': ob, 'O_b_minus_O_a': [b - a for a, b in zip(oa, ob)],
                  'O_average': [(a + b) / 2 for a, b in zip(oa, ob)],
                  'V_H12': v12, 'V_H21': v21,
                  'V_average': [(a + b) / 2 for a, b in zip(v12, v21)]}
        return {name: dict(bootstrap_mean(effects), two_sided_exact_sign_flip_p=exact_two_sided_sign_flip(effects),
                           instance_effects=effects) for name, effects in values.items()}

    cells, cell_histories = [], []
    for source, family in CELLS:
        histories, orders = {}, {}
        for wording in ('a', 'b'):
            for history in ('H12', 'H21'):
                histories[wording, history] = [margins[wording, rep, source, family, True, history]
                                               - margins[wording, rep, source, family, False, history]
                                               for rep in replicates]
            orders[wording] = [(margins[wording, rep, source, family, True, 'H21']
                                - margins[wording, rep, source, family, True, 'H12'])
                               - (margins[wording, rep, source, family, False, 'H21']
                                  - margins[wording, rep, source, family, False, 'H12']) for rep in replicates]
        cell_histories.append(histories)
        cells.append({'presentation': source, 'family': family, 'quantities': summarize(histories, orders)})
    histories = {key: [td - ts - id_ + is_ for td, ts, id_, is_ in zip(
        *(cell[key] for cell in cell_histories))] for key in cell_histories[0]}
    orders = {}
    for wording in ('a', 'b'):
        checkerboards = _commuting_checkerboards(list(rows[wording].values()), replicates)
        orders[wording] = [checkerboards[rep][1] for rep in replicates]
    return {'scores_a': str(scores_a), 'scores_b': str(scores_b), 'replicates': replicates,
            'contrast': summarize(histories, orders), 'cells': cells,
            'accuracy_b': _accuracy(list(rows['b'].values())),
            'answer_changes': {'matched_prompts': len(rows['a']), 'changed': sum(
                rows['a'][key]['top'] != rows['b'][key]['top'] for key in rows['a'])}}
