"""Sparse topology-transfer graphs, prompts, and split-local render variants."""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import random
from typing import Any
import networkx as nx
from ..graphs import oracle_answer, normalize_edge, normalize_edges
from ..render import DEFAULT_IMAGE_SIZE, LABEL_POOL, render_graph

PROTOCOL_ID = "commuting-topology-transfer-v1"
PROTOCOL_VERSION = "1.0"
SCHEMA_VERSION = "4.0"
MASTER_SEED = 20260830

NODE_SIZES = (6, 8)
FAMILIES = (
    "component_bridging",
    "cycle_closure",
    "symmetry_breaking_chord",
    "sparse_bottleneck_bypass",
    "hub_attachment",
)
SOURCE_MODALITIES = ("text", "image")
HISTORIES = {"H12": ("e1", "e2"), "H21": ("e2", "e1")}
QUERY_ROLES = (
    "degree_affected",
    "degree_control",
    "shortest_path_affected",
    "shortest_path_control",
    "edge_e1",
    "edge_e2",
)
ADOPTION_QUERY_ROLES = QUERY_ROLES[4:]
SPLIT_COUNTS = {"calibration": 8, "development": 4, "heldout": 32}

ANALYSIS_REGISTRATION = {
    "history_contrast": "H21-H12",
    "affected_roles": ["degree_affected", "shortest_path_affected"],
    "control_roles": ["degree_control", "shortest_path_control"],
    "adoption_diagnostics": ["edge_e1", "edge_e2"],
    "cell_effect": "e=delta_A-delta_C",
}


@dataclass(frozen=True)
class QueryDefinition:
    role: str
    query_type: str
    args: tuple[tuple[str, str], ...]
    affected: bool
    match_id: str | None
    analysis_role: str

    @property
    def args_dict(self) -> dict[str, str]:
        return dict(self.args)


@dataclass(frozen=True)
class TopologyTemplate:
    cell_id: str
    family: str
    num_nodes: int
    nodes: tuple[str, ...]
    initial_edges: tuple[tuple[str, str], ...]
    final_edges: tuple[tuple[str, str], ...]
    e1: tuple[str, str]
    e2: tuple[str, str]
    queries: tuple[QueryDefinition, ...]

    @property
    def edits(self) -> dict[str, tuple[str, str]]:
        return {"e1": self.e1, "e2": self.e2}


@dataclass(frozen=True)
class RenderVariant:
    seed_namespace: str
    label_seed: int
    layout_seed: int
    label_map: dict[str, str]
    coordinates: dict[str, tuple[int, int]]


def _path(nodes: Sequence[str]) -> set[tuple[str, str]]:
    return {
        normalize_edge(nodes[index], nodes[index + 1])
        for index in range(len(nodes) - 1)
    }


def _cycle(nodes: Sequence[str]) -> set[tuple[str, str]]:
    return _path(nodes) | {normalize_edge(nodes[-1], nodes[0])}


def _template_edges(
    family: str, nodes: tuple[str, ...]
) -> tuple[set[tuple[str, str]], tuple[str, str], tuple[str, str]]:
    n = len(nodes)
    midpoint = n // 2
    if family == "component_bridging":
        # Removing the first two path edges leaves two isolated vertices and
        # one path component. Both registered updates are genuine bridges.
        e1 = normalize_edge(nodes[0], nodes[1])
        e2 = normalize_edge(nodes[1], nodes[2])
        final = _path(nodes)
    elif family == "cycle_closure":
        e1 = normalize_edge(nodes[0], nodes[-1])
        e2 = normalize_edge(nodes[0], nodes[1])
        final = _cycle(nodes)
    elif family == "symmetry_breaking_chord":
        e1 = normalize_edge(nodes[0], nodes[midpoint])
        e2 = normalize_edge(nodes[0], nodes[1])
        final = _cycle(nodes) | {e1}
    elif family == "sparse_bottleneck_bypass":
        # A path is the sparse backbone. Two cross-lobe additions bypass its
        # central bottleneck without diluting the updates in a dense graph.
        e1 = normalize_edge(nodes[0], nodes[-1])
        e2 = normalize_edge(nodes[1], nodes[-1])
        final = _path(nodes) | {e1, e2}
    elif family == "hub_attachment":
        hub, anchor, tail, satellite = nodes[:4]
        e1 = normalize_edge(hub, tail)
        e2 = normalize_edge(tail, satellite)
        initial = {
            normalize_edge(hub, anchor),
            normalize_edge(anchor, tail),
            normalize_edge(hub, satellite),
            *(normalize_edge(hub, node) for node in nodes[4:]),
        }
        final = initial | {e1, e2}
    else:
        raise ValueError(f"unknown topology family: {family!r}")
    return final, e1, e2


def _make_graph(
    nodes: Sequence[str], edges: Iterable[tuple[str, str]]
) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    return graph


def _semantic_edge_key(
    edge: tuple[str, str], node_index: Mapping[str, int]
) -> tuple[int, int]:
    return tuple(sorted((node_index[edge[0]], node_index[edge[1]])))


def _derive_queries(
    nodes: tuple[str, ...],
    initial_edges: tuple[tuple[str, str], ...],
    final_edges: tuple[tuple[str, str], ...],
    e1: tuple[str, str],
    e2: tuple[str, str],
) -> tuple[QueryDefinition, ...]:
    initial = _make_graph(nodes, initial_edges)
    final = _make_graph(nodes, final_edges)
    node_index = {node: index for index, node in enumerate(nodes)}
    edit_nodes = set(e1) | set(e2)

    degree_matches: list[tuple[tuple[int, int], str, str]] = []
    for affected in edit_nodes:
        controls = [
            control
            for control in nodes
            if control not in edit_nodes
            and initial.degree[control] == final.degree[control]
            and final.degree[control] == final.degree[affected]
        ]
        if initial.degree[affected] == final.degree[affected] or not controls:
            continue
        incidence = int(affected in e1) + int(affected in e2)
        control = min(controls, key=node_index.__getitem__)
        degree_matches.append(
            ((-incidence, node_index[affected]), affected, control)
        )
    _, degree_affected, degree_control = min(degree_matches)

    target_signature = sorted((final.degree[e1[0]], final.degree[e1[1]]))
    shortest_controls: list[
        tuple[tuple[int, int, tuple[int, int]], tuple[str, str]]
    ] = []
    for raw_edge in initial.edges:
        edge = normalize_edge(*raw_edge)
        signature = sorted((final.degree[edge[0]], final.degree[edge[1]]))
        mismatch = sum(
            abs(left - right)
            for left, right in zip(target_signature, signature, strict=True)
        )
        overlap = len(set(edge) & edit_nodes)
        shortest_controls.append(
            ((overlap, mismatch, _semantic_edge_key(edge, node_index)), edge)
        )
    _, shortest_control = min(shortest_controls)

    return (
        QueryDefinition(
            "degree_affected",
            "degree",
            (("node", degree_affected),),
            True,
            "degree-main",
            "primary_affected",
        ),
        QueryDefinition(
            "degree_control",
            "degree",
            (("node", degree_control),),
            False,
            "degree-main",
            "primary_control",
        ),
        QueryDefinition(
            "shortest_path_affected",
            "shortest_path",
            (("source", e1[0]), ("target", e1[1])),
            True,
            "shortest-path-main",
            "primary_affected",
        ),
        QueryDefinition(
            "shortest_path_control",
            "shortest_path",
            (("source", shortest_control[0]), ("target", shortest_control[1])),
            False,
            "shortest-path-main",
            "primary_control",
        ),
        QueryDefinition(
            "edge_e1",
            "edge_exists",
            (("left", e1[0]), ("right", e1[1])),
            True,
            None,
            "adoption_diagnostic",
        ),
        QueryDefinition(
            "edge_e2",
            "edge_exists",
            (("left", e2[0]), ("right", e2[1])),
            True,
            None,
            "adoption_diagnostic",
        ),
    )


def build_topology_template(family: str, num_nodes: int) -> TopologyTemplate:
    nodes = tuple(f"v{index}" for index in range(num_nodes))
    final_set, e1, e2 = _template_edges(family, nodes)
    final_edges = normalize_edges(final_set)
    initial_edges = normalize_edges(final_set - {e1, e2})
    queries = _derive_queries(nodes, initial_edges, final_edges, e1, e2)
    template = TopologyTemplate(
        cell_id=f"{family}-n{num_nodes}",
        family=family,
        num_nodes=num_nodes,
        nodes=nodes,
        initial_edges=initial_edges,
        final_edges=final_edges,
        e1=e1,
        e2=e2,
        queries=queries,
    )
    return template


def all_topology_templates() -> tuple[TopologyTemplate, ...]:
    return tuple(
        build_topology_template(family, size)
        for family in FAMILIES
        for size in NODE_SIZES
    )


def build_render_variant(
    template: TopologyTemplate,
    split: str,
    replicate_index: int,
    *,
    master_seed: int = MASTER_SEED,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> RenderVariant:
    namespace = (
        f"{PROTOCOL_ID}|{master_seed}|{template.cell_id}|{split}|"
        f"r{replicate_index:02d}"
    )
    digest = hashlib.sha256(namespace.encode("utf-8")).digest()
    layout_seed = int.from_bytes(digest[:8], "big")
    label_seed = int.from_bytes(digest[8:16], "big")
    labels = random.Random(label_seed).sample(LABEL_POOL, template.num_nodes)
    label_map = dict(zip(template.nodes, labels, strict=True))

    layout_rng = random.Random(layout_seed)
    base = _family_base_coordinates(template)
    reflect_x = layout_rng.choice((False, True))
    reflect_y = layout_rng.choice((False, True))
    quarter_turns = layout_rng.randrange(4)
    coordinates: dict[str, tuple[int, int]] = {}
    for node in template.nodes:
        x, y = base[node]
        if reflect_x:
            x = 1.0 - x
        if reflect_y:
            y = 1.0 - y
        for _ in range(quarter_turns):
            x, y = 1.0 - y, x
        x += layout_rng.uniform(-0.012, 0.012)
        y += layout_rng.uniform(-0.012, 0.012)
        coordinates[node] = (round(image_size * x), round(image_size * y))
    return RenderVariant(namespace, label_seed, layout_seed, label_map, coordinates)


def _family_base_coordinates(
    template: TopologyTemplate,
) -> dict[str, tuple[float, float]]:
    """Create readable semantic layouts before controlled nuisance transforms."""

    nodes = template.nodes
    n = template.num_nodes
    if template.family == "component_bridging":
        return {
            node: (
                0.14 + 0.72 * index / (n - 1),
                0.50 + (0.055 if index % 2 else -0.055),
            )
            for index, node in enumerate(nodes)
        }
    if template.family in {"cycle_closure", "symmetry_breaking_chord"}:
        return {
            node: (
                0.50 + 0.34 * math.cos(-math.pi / 2 + 2 * math.pi * index / n),
                0.50 + 0.34 * math.sin(-math.pi / 2 + 2 * math.pi * index / n),
            )
            for index, node in enumerate(nodes)
        }
    if template.family == "sparse_bottleneck_bypass":
        midpoint = n // 2
        left = nodes[:midpoint]
        right = nodes[midpoint:]
        result: dict[str, tuple[float, float]] = {}
        for index, node in enumerate(left):
            angle = math.pi / 2 + math.pi * index / max(1, len(left) - 1)
            result[node] = (
                0.32 + 0.20 * math.cos(angle),
                0.50 - 0.29 * math.sin(angle),
            )
        for index, node in enumerate(right):
            angle = -math.pi / 2 + math.pi * index / max(1, len(right) - 1)
            result[node] = (
                0.68 + 0.20 * math.cos(angle),
                0.50 + 0.29 * math.sin(angle),
            )
        return result
    if template.family == "hub_attachment":
        result = {nodes[0]: (0.50, 0.50)}
        radius = 0.34
        for index, node in enumerate(nodes[1:]):
            angle = -math.pi / 2 + 2 * math.pi * index / (n - 1)
            result[node] = (
                0.50 + radius * math.cos(angle),
                0.50 + radius * math.sin(angle),
            )
        return result
    raise ValueError(f"unknown topology family: {template.family!r}")


def conditions_for_split(split: str) -> tuple[str, ...]:
    if split == "calibration":
        return ("direct_final", "H12", "H21")
    if split in {"development", "heldout"}:
        return ("H12", "H21")
    raise ValueError(f"unknown split: {split!r}")


def query_roles_for_condition(split: str, condition: str) -> tuple[str, ...]:
    if split == "calibration" and condition in HISTORIES:
        return ADOPTION_QUERY_ROLES
    return QUERY_ROLES


def fixed_width_adjacency(
    nodes: Sequence[str], edges: Sequence[tuple[str, str]], *, state_name: str
) -> str:
    ordered = tuple(sorted(nodes))
    edge_set = set(normalize_edges(edges))
    rows = ["    " + " ".join(ordered)]
    for left in ordered:
        bits = [
            "0" if left == right else str(int(normalize_edge(left, right) in edge_set))
            for right in ordered
        ]
        rows.append(f"{left} | " + " ".join(bits))
    return (
        f"{state_name}. Node order: "
        + " ".join(ordered)
        + "\nAdjacency matrix (undirected; rows and columns use the node order):\n"
        + "\n".join(rows)
    )


def _visible_edges(
    edges: Sequence[tuple[str, str]], labels: Mapping[str, str]
) -> tuple[tuple[str, str], ...]:
    return normalize_edges((labels[left], labels[right]) for left, right in edges)


def _question_prompt(
    query: QueryDefinition, labels: Mapping[str, str]
) -> str:
    args = query.args_dict
    if query.query_type == "degree":
        return f"What is the degree of {labels[args['node']]}?"
    if query.query_type == "shortest_path":
        return (
            "What is the shortest-path distance between "
            f"{labels[args['source']]} and {labels[args['target']]}?"
        )
    if query.query_type == "edge_exists":
        return (
            f"Are {labels[args['left']]} and {labels[args['right']]} "
            "connected by an edge? Answer yes or no."
        )
    raise ValueError(f"unsupported query type: {query.query_type!r}")


def _edit_block(
    index: int,
    edge: tuple[str, str],
    labels: Mapping[str, str],
) -> dict[str, str]:
    return {
        "kind": "text",
        "role": f"edit_{index}",
        "value": (
            f"Update {index} of 2: Add the edge between "
            f"{labels[edge[0]]} and {labels[edge[1]]}."
        ),
    }


def build_manifest_record(
    template: TopologyTemplate,
    split: str,
    replicate_index: int,
    source_modality: str,
    condition: str,
    query_role: str,
    output_dir: Path,
    *,
    master_seed: int = MASTER_SEED,
) -> dict[str, Any]:
    query = next(item for item in template.queries if item.role == query_role)
    variant = build_render_variant(
        template, split, replicate_index, master_seed=master_seed
    )
    labels = variant.label_map
    direct_final = condition == "direct_final"
    source_canonical = template.final_edges if direct_final else template.initial_edges
    record_initial = template.final_edges if direct_final else template.initial_edges
    visible_nodes = tuple(sorted(labels.values()))
    visible_source = _visible_edges(source_canonical, labels)
    visible_initial = _visible_edges(record_initial, labels)
    visible_final = _visible_edges(template.final_edges, labels)
    state_tag = "final" if direct_final else "initial"
    image_path = (
        output_dir
        / "images"
        / template.cell_id
        / f"{split}-r{replicate_index:02d}-{state_tag}.png"
    )
    relative_image = str(image_path.relative_to(output_dir))

    if source_modality == "text":
        source_block: dict[str, str] = {
            "kind": "text",
            "role": "source_observation",
            "value": fixed_width_adjacency(
                visible_nodes,
                visible_source,
                state_name="Final graph" if direct_final else "Initial graph",
            ),
        }
    else:
        source_block = {
            "kind": "image",
            "role": "source_observation",
            "value": relative_image,
        }

    ordered_edit_ids = () if direct_final else HISTORIES[condition]
    edit_blocks = [
        _edit_block(index, template.edits[edit_id], labels)
        for index, edit_id in enumerate(ordered_edit_ids, start=1)
    ]
    prompt = _question_prompt(query, labels)
    blocks = [
        source_block,
        *edit_blocks,
        {"kind": "text", "role": "question", "value": prompt},
    ]
    final_graph = _make_graph(template.nodes, template.final_edges)
    initial_graph = _make_graph(template.nodes, template.initial_edges)
    answer = oracle_answer(final_graph, query.query_type, query.args_dict)

    visible_edits = []
    for edit_id in ordered_edit_ids:
        edge = template.edits[edit_id]
        visible_edits.append(
            {
                "edit_id": edit_id,
                "operation": "add",
                "edge": list(normalize_edge(labels[edge[0]], labels[edge[1]])),
                "canonical_edge": list(edge),
                "real_edit": True,
            }
        )
    pair_id = (
        f"{PROTOCOL_ID}:{template.cell_id}:{split}:r{replicate_index:02d}"
    )
    sample_id = f"{pair_id}:{source_modality}:{condition}"
    query_args = query.args_dict
    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_id": PROTOCOL_ID,
        "pair_id": pair_id,
        "sample_id": sample_id,
        "query_id": f"{sample_id}--{query.role}",
        "condition": condition,
        "modality": source_modality,
        "source_modality": source_modality,
        "nodes": list(visible_nodes),
        "initial_edges": [list(edge) for edge in visible_initial],
        "final_edges": [list(edge) for edge in visible_final],
        "edits": visible_edits,
        "query": {
            "id": query.role,
            "canonical_query_id": query.role,
            "query_role": query.role,
            "match_id": query.match_id,
            "type": query.query_type,
            "args": {key: labels[value] for key, value in query_args.items()},
            "canonical_args": query_args,
            "prompt": prompt,
            "answer": answer,
            "affected": query.affected,
            "analysis_role": query.analysis_role,
        },
        "image_path": relative_image if source_modality == "image" else None,
        "image_paths": [relative_image] if source_modality == "image" else [],
        "text_context": "\n\n".join(
            block["value"] for block in blocks if block["kind"] == "text"
        ),
        "prompt_blocks": blocks,
        "render": {
            "seed_namespace": variant.seed_namespace,
            "label_seed": variant.label_seed,
            "layout_seed": variant.layout_seed,
            "label_map": dict(sorted(labels.items())),
            "coordinates": {
                node: list(variant.coordinates[node]) for node in sorted(variant.coordinates)
            },
        },
        "topology_transfer": {
            "protocol_version": PROTOCOL_VERSION,
            "family": template.family,
            "cell_id": template.cell_id,
            "num_nodes": template.num_nodes,
            "split": split,
            "replicate_index": replicate_index,
            "history_id": condition,
            "canonical_edit_order": list(ordered_edit_ids),
            "history_text_length": sum(len(block["value"]) for block in edit_blocks),
            "all_edits_real": True,
            "same_terminal_graph": True,
            "source_state": state_tag,
            "master_seed": master_seed,
            "seed_namespace": variant.seed_namespace,
            "canonical_e1": list(template.e1),
            "canonical_e2": list(template.e2),
            "initial_edge_count": len(template.initial_edges),
            "final_edge_count": len(template.final_edges),
            "initial_connected": nx.is_connected(initial_graph),
            "final_connected": nx.is_connected(final_graph),
            "initial_component_count": nx.number_connected_components(initial_graph),
            "analysis": ANALYSIS_REGISTRATION,
        },
    }


def _render_source_images(
    template: TopologyTemplate,
    split: str,
    replicate_index: int,
    output_dir: Path,
    *,
    master_seed: int,
) -> None:
    variant = build_render_variant(
        template, split, replicate_index, master_seed=master_seed
    )
    visible_nodes = tuple(sorted(variant.label_map.values()))
    coordinates = {
        variant.label_map[node]: point for node, point in variant.coordinates.items()
    }
    states = {"initial": template.initial_edges}
    if split == "calibration":
        states["final"] = template.final_edges
    for state, edges in states.items():
        path = (
            output_dir
            / "images"
            / template.cell_id
            / f"{split}-r{replicate_index:02d}-{state}.png"
        )
        render_graph(
            path,
            visible_nodes,
            _visible_edges(edges, variant.label_map),
            coordinates,
        )


def generate_topology_transfer(output_dir, *, split_limits=None, master_seed=MASTER_SEED):
    limits = dict(SPLIT_COUNTS) if split_limits is None else split_limits
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest = output_dir / 'manifest.jsonl'
    templates = all_topology_templates()
    with manifest.open('w', encoding='utf-8', newline='\n') as stream:
        for split, count in limits.items():
            for template in templates:
                for replicate in range(count):
                    _render_source_images(template, split, replicate, output_dir, master_seed=master_seed)
                    for modality in SOURCE_MODALITIES:
                        for condition in conditions_for_split(split):
                            for role in query_roles_for_condition(split, condition):
                                row = build_manifest_record(template, split, replicate, modality,
                                                            condition, role, output_dir, master_seed=master_seed)
                                stream.write(json.dumps(row, sort_keys=True, separators=(',', ':')) + '\n')
    return manifest
