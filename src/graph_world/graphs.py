from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any
from urllib.parse import quote
import networkx as nx

Edge = tuple[str, str]

@dataclass(frozen=True)
class AnswerCandidate:
    candidate_id: str
    text: str

@dataclass(frozen=True)
class LegalAnswerCandidates:
    protocol_id: str
    protocol_version: str
    candidates: tuple[AnswerCandidate, ...]
    candidate_answers: tuple[tuple[str, Any], ...]
    correct_candidate_id: str
    initial_candidate_id: str
    final_candidate_id: str
    initial_answer: Any
    final_answer: Any

    @property
    def is_informative(self):
        return self.initial_candidate_id != self.final_candidate_id

    def answer_for(self, candidate_id):
        return dict(self.candidate_answers)[candidate_id]

def normalize_edge(left: str, right: str) -> Edge:
    """Return a canonical undirected edge."""
    return (left, right) if left < right else (right, left)

def normalize_edges(edges: Iterable[Edge]) -> tuple[Edge, ...]:
    """Canonicalize, deduplicate, and sort an edge collection."""

    return tuple(sorted({normalize_edge(*edge) for edge in edges}))

def make_graph(nodes: Sequence[str], edges: Iterable[Edge]) -> nx.Graph:
    graph = nx.Graph()
    graph.add_nodes_from(nodes)
    graph.add_edges_from(edges)
    return graph

def oracle_answer(graph: nx.Graph, query_type: str, args: Mapping[str, object]) -> object:
    """Evaluate one supported query against an exact NetworkX graph."""

    if query_type == "edge_exists":
        return graph.has_edge(str(args["left"]), str(args["right"]))
    if query_type == "degree":
        return int(graph.degree[str(args["node"])])
    if query_type == "neighbors":
        return sorted(graph.neighbors(str(args["node"])))
    if query_type == "connectivity":
        return nx.has_path(graph, str(args["source"]), str(args["target"]))
    if query_type == "shortest_path":
        source = str(args["source"])
        target = str(args["target"])
        if not nx.has_path(graph, source, target):
            return "unreachable"
        return int(nx.shortest_path_length(graph, source, target))
    if query_type == "component_count":
        return nx.number_connected_components(graph)
    raise ValueError(f"unsupported query type: {query_type}")

def legal_answers_for_query(query_type: str, num_nodes: int) -> tuple[Any, ...]:
    """Return the complete canonical support for one simple-graph question."""

    if query_type in {"edge_exists", "connectivity"}:
        return (False, True)
    if query_type == "degree":
        return tuple(range(num_nodes))
    if query_type == "shortest_path":
        return (*range(1, num_nodes), "unreachable")
    if query_type == "component_count":
        return tuple(range(1, num_nodes + 1))
    raise ValueError(f"unsupported production query type: {query_type!r}")

def canonical_answer_text(answer: Any) -> str:
    """Render a core graph oracle in the short-answer surface used by prompts."""

    if isinstance(answer, bool):
        return "yes" if answer else "no"
    if isinstance(answer, int):
        return str(answer)
    if isinstance(answer, str):
        value = answer.strip()
        return value
    if isinstance(answer, (list, tuple)):
        if not answer:
            return "none"
        return ", ".join(answer)
    raise ValueError(
        f"unsupported candidate answer type: {type(answer).__name__}"
    )

def canonical_answer_id(answer: Any) -> str:
    """Return a stable identifier that never conflates booleans and integers."""

    if isinstance(answer, bool):
        return f"answer:bool:{str(answer).lower()}"
    if isinstance(answer, int):
        return f"answer:int:{answer}"
    if isinstance(answer, str):
        return f"answer:string:{quote(answer, safe='')}"
    raise ValueError(
        f"unsupported production answer type: {type(answer).__name__}"
    )

def derive_legal_answer_candidates(record, protocol):
    nodes = record['nodes']
    query = record['query']
    initial_answer = oracle_answer(make_graph(nodes, record['initial_edges']), query['type'], query['args'])
    final_answer = oracle_answer(make_graph(nodes, record['final_edges']), query['type'], query['args'])
    support = legal_answers_for_query(query['type'], len(nodes))
    initial_candidate_id = canonical_answer_id(initial_answer)
    final_candidate_id = canonical_answer_id(final_answer)
    candidates = tuple(AnswerCandidate(canonical_answer_id(answer), canonical_answer_text(answer)) for answer in support)
    candidate_answers = tuple((candidate.candidate_id, answer) for candidate, answer in zip(candidates, support, strict=True))
    return LegalAnswerCandidates(protocol['protocol_id'], protocol['schema_version'], candidates,
                                 candidate_answers, final_candidate_id, initial_candidate_id,
                                 final_candidate_id, initial_answer, final_answer)
