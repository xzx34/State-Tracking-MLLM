from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import random
from typing import Any, cast
import networkx as nx
from ..render import LABEL_POOL, render_graph
from ..graphs import normalize_edge, normalize_edges
from ..prompts import fixed_width_adjacency, _question, _edit_block

PROTOCOL_ID = "commuting_dense_n4_add_add_v1"
PROTOCOL_VERSION = "1.0"
SCHEMA_VERSION = "4.0"
EXPECTED_REPEAT_COUNT = 48
EXPECTED_SPLITS = {"localization": 16, "development": 8, "heldout_test": 24}
EXPECTED_NODES = ("n0", "n1", "n2", "n3")
EXPECTED_INITIAL_EDGES = (
    ("n0", "n3"),
    ("n1", "n2"),
    ("n1", "n3"),
    ("n2", "n3"),
)
EXPECTED_EDITS = (
    {"edit_id": "e1", "operation": "add", "edge": ["n0", "n1"]},
    {"edit_id": "e2", "operation": "add", "edge": ["n0", "n2"]},
)
EXPECTED_HISTORIES = {"H12": ["e1", "e2"], "H21": ["e2", "e1"]}
EXPECTED_SOURCE_MODALITIES = ("text", "image")
EXPECTED_QUERIES = (
    {
        "query_id": "degree:n0",
        "family": "degree",
        "args": {"node": "n0"},
        "affected": True,
        "match_id": "degree-main",
    },
    {
        "query_id": "degree:n3",
        "family": "degree",
        "args": {"node": "n3"},
        "affected": False,
        "match_id": "degree-main",
    },
    {
        "query_id": "shortest_path:n0:n1",
        "family": "shortest_path",
        "args": {"source": "n0", "target": "n1"},
        "affected": True,
        "match_id": "shortest-path-main",
    },
    {
        "query_id": "shortest_path:n1:n2",
        "family": "shortest_path",
        "args": {"source": "n1", "target": "n2"},
        "affected": False,
        "match_id": "shortest-path-main",
    },
)
MAIN_ESTIMAND = {
    "name": "H21-H12 source-by-query checkerboard",
    "symbol": "D_commute",
    "history_contrast": "H21-H12",
    "cell_effect": "E=(H21-H12)_affected-(H21-H12)_matched_unaffected",
    "contrast": (
        "D_commute=[(E_degree,text-E_shortest,text)-"
        "(E_degree,image-E_shortest,image)]"
    ),
    "unit": "replicate",
    "source_modalities": ["text", "image"],
    "query_families": ["degree", "shortest"],
}
def split_for_replicate(replicate):
    if replicate < 16:
        return 'localization'
    if replicate < 24:
        return 'development'
    return 'heldout_test'

@dataclass(frozen=True)
class _Variant:
    label_map: dict[str, str]
    coordinates: dict[str, tuple[int, int]]
    layout_seed: int
    label_seed: int

def _variant(master_seed: int, replicate: int) -> _Variant:
    digest = hashlib.sha256(
        f"{PROTOCOL_ID}\0{master_seed}\0{replicate}".encode("utf-8")
    ).digest()
    layout_seed = int.from_bytes(digest[:8], "big")
    label_seed = int.from_bytes(digest[8:16], "big")
    labels = random.Random(label_seed).sample(LABEL_POOL, len(EXPECTED_NODES))
    label_map = dict(zip(EXPECTED_NODES, labels, strict=True))
    slots = [(144, 144), (624, 144), (624, 624), (144, 624)]
    random.Random(layout_seed).shuffle(slots)
    coordinates = dict(zip(EXPECTED_NODES, slots, strict=True))
    return _Variant(label_map, coordinates, layout_seed, label_seed)

def _visible_edges(edges: Sequence[tuple[str, str]], labels: Mapping[str, str]) -> tuple[tuple[str, str], ...]:
    return normalize_edges((labels[left], labels[right]) for left, right in edges)

def _answer(graph: nx.Graph, query: Mapping[str, Any]) -> int:
    args = cast(Mapping[str, str], query["args"])
    if query["family"] == "degree":
        return int(graph.degree[args["node"]])
    return int(nx.shortest_path_length(graph, args["source"], args["target"]))

def _record(
    *,
    replicate: int,
    source_modality: str,
    history_id: str,
    query: Mapping[str, Any],
    variant: _Variant,
    image_path: Path,
    output_dir: Path,
) -> dict[str, Any]:
    labels = variant.label_map
    edit_map = {edit["edit_id"]: edit for edit in EXPECTED_EDITS}
    ordered_edits = [edit_map[edit_id] for edit_id in EXPECTED_HISTORIES[history_id]]
    visible_nodes = tuple(sorted(labels.values()))
    visible_initial = _visible_edges(EXPECTED_INITIAL_EDGES, labels)
    final_edges = normalize_edges((*EXPECTED_INITIAL_EDGES, *(tuple(edit["edge"]) for edit in EXPECTED_EDITS)))
    visible_final = _visible_edges(final_edges, labels)
    source_block = (
        {
            "kind": "text",
            "role": "source_observation",
            "value": fixed_width_adjacency(visible_nodes, visible_initial),
        }
        if source_modality == "text"
        else {
            "kind": "image",
            "role": "source_observation",
            "value": str(image_path.relative_to(output_dir)),
        }
    )
    edit_blocks = [
        _edit_block(index, edit, labels)
        for index, edit in enumerate(ordered_edits, start=1)
    ]
    prompt = _question(query, labels)
    blocks = [source_block, *edit_blocks, {"kind": "text", "role": "question", "value": prompt}]
    canonical_graph = nx.Graph()
    canonical_graph.add_nodes_from(EXPECTED_NODES)
    canonical_graph.add_edges_from(final_edges)
    answer = _answer(canonical_graph, query)
    pair_id = f"{PROTOCOL_ID}:r{replicate:02d}"
    sample_id = f"{pair_id}:{source_modality}:{history_id}"
    history_text_length = sum(len(block["value"]) for block in edit_blocks)
    visible_edits = []
    for edit_id, edit in zip(EXPECTED_HISTORIES[history_id], ordered_edits, strict=True):
        left, right = cast(Sequence[str], edit["edge"])
        visible_edits.append(
            {
                "edit_id": edit_id,
                "operation": "add",
                "edge": list(normalize_edge(labels[left], labels[right])),
                "canonical_edge": list(edit["edge"]),
                "real_edit": True,
            }
        )
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "pair_id": pair_id,
        "sample_id": sample_id,
        "query_id": f"{sample_id}--{query['query_id']}",
        "condition": history_id,
        "modality": source_modality,
        "source_modality": source_modality,
        "nodes": list(visible_nodes),
        "initial_edges": [list(edge) for edge in visible_initial],
        "final_edges": [list(edge) for edge in visible_final],
        "edits": visible_edits,
        "query": {
            "id": query["query_id"],
            "canonical_query_id": query["query_id"],
            "type": query["family"],
            "args": {key: labels[value] for key, value in cast(Mapping[str, str], query["args"]).items()},
            "canonical_args": query["args"],
            "prompt": prompt,
            "answer": answer,
            "affected": query["affected"],
            "query_role": ("affected" if query["affected"] else "matched_unaffected") + f"_{query['family']}",
            "match_id": query["match_id"],
        },
        "image_path": str(image_path.relative_to(output_dir)) if source_modality == "image" else None,
        "image_paths": [str(image_path.relative_to(output_dir))] if source_modality == "image" else [],
        "text_context": "\n\n".join(block["value"] for block in blocks if block["kind"] == "text"),
        "prompt_blocks": blocks,
        "render": {
            "label_map": dict(sorted(labels.items())),
            "coordinates": {node: list(variant.coordinates[node]) for node in sorted(variant.coordinates)},
            "layout_seed": variant.layout_seed,
            "label_seed": variant.label_seed,
        },
        "commuting": {
            "protocol_version": PROTOCOL_VERSION,
            "replicate_index": replicate,
            "split": split_for_replicate(replicate),
            "history_id": history_id,
            "canonical_edit_order": EXPECTED_HISTORIES[history_id],
            "history_text_length": history_text_length,
            "all_edits_real": True,
            "same_terminal_graph": True,
            "main_estimand": MAIN_ESTIMAND,
            "development_opened": False,
            "heldout_opened": False,
        },
    }

def generate_commuting_dataset(config, output_dir, *, wording='a'):
    manifest = output_dir / 'manifest.jsonl'
    output_dir.mkdir(parents=True, exist_ok=True)
    master_seed = cast(int, config['master_seed'])
    with manifest.open('w', encoding='utf-8', newline='\n') as stream:
        for replicate in range(EXPECTED_REPEAT_COUNT):
            variant = _variant(master_seed, replicate)
            visible_nodes = tuple(sorted(variant.label_map.values()))
            visible_initial = _visible_edges(EXPECTED_INITIAL_EDGES, variant.label_map)
            image_path = output_dir / 'images' / f'r{replicate:02d}-source.png'
            render_graph(image_path, visible_nodes, visible_initial,
                         {variant.label_map[node]: point for node, point in variant.coordinates.items()})
            for source_modality in EXPECTED_SOURCE_MODALITIES:
                for history_id in EXPECTED_HISTORIES:
                    for query in EXPECTED_QUERIES:
                        record = _record(replicate=replicate, source_modality=source_modality,
                                         history_id=history_id, query=query, variant=variant,
                                         image_path=image_path, output_dir=output_dir)
                        if wording == 'b':
                            for block in record['prompt_blocks'][1:3]:
                                prefix, endpoints = block['value'].split('between ')
                                left, right = endpoints[:-1].split(' and ')
                                block['value'] = f'{prefix}between {right} and {left}.'
                            record['text_context'] = '\n\n'.join(block['value'] for block in record['prompt_blocks'] if block['kind'] == 'text')
                        stream.write(json.dumps(record, sort_keys=True, separators=(',', ':')) + '\n')
    return manifest
