"""Paper's dense K4 final-state descriptions: baseline, correct text/image, stale image."""
import hashlib
from itertools import combinations
import json
import math
import random
from ..graphs import normalize_edges
from ..render import LABEL_POOL, render_graph
from .k4 import split_for_replicate

ANCHOR = 'b-redundant-n4-text-add-shortest'
AUTHORITY = ('The following terminal evidence is authoritative for the question. '
             'Use its graph content as the current state.')


def _variant(seed, nodes, replicate):
    layout_index, label_index, image_size = replicate + 101, replicate + 1001, 768
    layout_seed = seed ^ ((layout_index + 1) * 0x9E3779B185EBCA87)
    label_seed = seed ^ ((label_index + 1) * 0xD1B54A32D192ED03)
    layout_rng, label_rng = random.Random(layout_seed), random.Random(label_seed)
    labels = label_rng.sample(LABEL_POOL, len(nodes))
    label_map = dict(zip(nodes, labels, strict=True))
    center, radius = image_size / 2, image_size * 0.34
    rotation = layout_rng.uniform(0, 2 * math.pi)
    slots = list(range(len(nodes)))
    layout_rng.shuffle(slots)
    coordinates = {}
    for node, slot in zip(nodes, slots, strict=True):
        angle = rotation + (2 * math.pi * slot / len(nodes))
        radial_jitter = layout_rng.uniform(-image_size * 0.025, image_size * 0.025)
        x = round(center + (radius + radial_jitter) * math.cos(angle))
        y = round(center + (radius + radial_jitter) * math.sin(angle))
        coordinates[node] = (x, y)
    return label_map, coordinates


def fixed_width_adjacency(nodes, edges):
    ordered = tuple(sorted(nodes))
    normalized = {tuple(sorted(edge)) for edge in edges}
    rows = ['    ' + ' '.join(ordered)]
    for left in ordered:
        bits = ['0' if left == right else str(int(tuple(sorted((left, right))) in normalized))
                for right in ordered]
        rows.append(f'{left} | ' + ' '.join(bits))
    return ('Node order: ' + ' '.join(ordered)
            + '\nAdjacency matrix (undirected; rows and columns use the node order):\n'
            + '\n'.join(rows))


def _blocks(role, modality, nodes, edges, path, label):
    if modality == 'text':
        return [{'kind': 'text', 'role': role, 'value': f'{label}\n{fixed_width_adjacency(nodes, edges)}'}]
    return [{'kind': 'text', 'role': role + '_label', 'value': label},
            {'kind': 'image', 'role': role, 'value': path}]


def _questions(nodes, target, labels):
    controls = iter(sorted(set(nodes) - set(target)))
    definitions = []
    for endpoint in target:
        match = f'degree:{endpoint}'
        definitions.extend([('degree', {'node': endpoint}, True, match),
                            ('degree', {'node': next(controls)}, False, match)])
    unchanged = sorted(set(normalize_edges(combinations(nodes, 2))) - {target})
    definitions.extend([('shortest_path', dict(zip(('source', 'target'), target)), True, 'shortest_path:target'),
                        ('shortest_path', dict(zip(('source', 'target'), unchanged[1])), False, 'shortest_path:target')])
    for family, args, affected, match in definitions:
        visible = {key: labels[value] for key, value in args.items()}
        canonical = f"degree:{args['node']}" if family == 'degree' else f"shortest_path:{args['source']}:{args['target']}"
        prompt = (f"How many direct neighbors does node {visible['node']} have? Answer with one integer."
                  if family == 'degree' else f"What is the shortest-path length from node {visible['source']} to node "
                  f"{visible['target']}, counted in edges? If no path exists, answer unreachable.")
        yield {'id': canonical, 'canonical_query_id': canonical, 'type': family, 'args': visible,
               'prompt': prompt, 'answer': 3 if family == 'degree' else 1, 'affected': affected,
               'query_role': ('affected_' if affected else 'matched_unaffected_') + family, 'match_id': match}


def generate_final_state(config, output_dir):
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / 'manifest.jsonl'
    with manifest.open('w') as stream:
        for replicate in range(48):
            payload = f"graph-world-scenario-v1|{config['master_seed']}|redundant_dense_edge|4|{replicate}".encode('ascii')
            seed = int.from_bytes(hashlib.blake2b(payload, digest_size=8).digest(), 'big') & (2**63 - 1)
            nodes = [f'n{i}' for i in range(4)]
            random.Random(seed).shuffle(nodes)
            target = tuple(sorted(nodes[:2]))
            nodes.sort()
            pair_id = f'scenario-redundant_dense_edge-n4-i{replicate:03d}-s{seed:016x}'
            labels, coordinates = _variant(seed, nodes, replicate)
            visible_nodes = tuple(sorted(labels.values()))
            plus = normalize_edges((labels[a], labels[b]) for a, b in combinations(nodes, 2))
            visible_target = tuple(sorted(labels[n] for n in target))
            minus = tuple(edge for edge in plus if edge != visible_target)
            paths = {state: f'images/{pair_id}/l{replicate + 101:02d}-p{replicate + 1001:02d}_{state}.png'
                     for state in ('minus', 'plus')}
            for state, edges in (('minus', minus), ('plus', plus)):
                render_graph(output_dir / paths[state], visible_nodes, edges,
                             {labels[n]: point for n, point in coordinates.items()})
            for terminal, content in (('none', 'none'), ('text', 'correct_final'),
                                      ('image', 'correct_final'), ('image', 'stale_initial')):
                for source in ('text', 'image'):
                    for history in ('real_edit', 'idempotent_noop'):
                        source_edges = minus if history == 'real_edit' else plus
                        source_path = paths['minus' if history == 'real_edit' else 'plus']
                        blocks = _blocks('source_observation', source, visible_nodes, source_edges,
                                         source_path, 'Graph before applying the update:')
                        update = (f'Add the edge between {visible_target[0]} and {visible_target[1]}. '
                                  'All other edges remain unchanged. The graph is simple, so an edge already '
                                  'in the requested state remains unchanged. Answer about the resulting graph.')
                        blocks.append({'kind': 'text', 'role': 'update', 'value': update})
                        if terminal != 'none':
                            state = 'minus' if content == 'stale_initial' else 'plus'
                            blocks.extend(_blocks('terminal_refresh', terminal, visible_nodes,
                                                  minus if state == 'minus' else plus, paths[state], AUTHORITY))
                        variant_id = f'l{replicate + 101:02d}-p{replicate + 1001:02d}'
                        if terminal == 'none':
                            history_key = (f'{history}--src-{source}--term-none--canonical-authoritative-v1'
                                           f"--noop-{'none' if history == 'real_edit' else 'idempotent'}")
                        else:
                            history_key = f'{history}--src-{source}--term-{terminal}--{content}'
                        sample_id = f'{pair_id}--add--{variant_id}--{history_key}'
                        for query in _questions(nodes, target, labels):
                            prompt_blocks = [*blocks, {'kind': 'text', 'role': 'question', 'value': query['prompt']}]
                            images = [b['value'] for b in blocks if b['kind'] == 'image']
                            row = {'schema_version': '4.0', 'protocol_id': 'final-state-v1', 'pair_id': pair_id,
                                   'sample_id': sample_id, 'query_id': sample_id + '--' + query['canonical_query_id'],
                                   'condition': history + ('_refresh' if terminal != 'none' else ''),
                                   'source_modality': source, 'terminal_modality': terminal, 'modality': 'mixed',
                                   'nodes': visible_nodes, 'initial_edges': minus, 'final_edges': plus, 'query': query,
                                   'image_path': images[0] if images else None, 'image_paths': images,
                                   'prompt_blocks': prompt_blocks,
                                   'text_context': '\n\n'.join(b['value'] for b in prompt_blocks if b['kind'] == 'text')}
                            metadata = {'replicate_index': replicate, 'split': split_for_replicate(replicate),
                                        'anchor_id': ANCHOR, 'history': history, 'refresh_content': content}
                            row['stage3b' if terminal == 'none' else 'refresh_specificity'] = metadata
                            stream.write(json.dumps(row, sort_keys=True) + '\n')
    return manifest
