from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
import re
from typing import Any, cast
from .graphs import normalize_edge, normalize_edges

RESPONSE_RULE = "Return only the requested answer, with no explanation."

@dataclass(frozen=True)
class ContentPart:
    kind: str
    value: str
    role: str

@dataclass(frozen=True)
class ModelRequest:
    question: str
    image_paths: tuple[str, ...] = ()
    ordered_content: tuple[ContentPart, ...] = ()

    def render_prompt(self):
        return "\n".join(part.value.strip() for part in self.ordered_content if part.kind == 'text').strip()

def fixed_width_adjacency(nodes: Sequence[str], edges: Sequence[tuple[str, str]]) -> str:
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
        "Initial graph. Node order: "
        + " ".join(ordered)
        + "\nAdjacency matrix (undirected; rows and columns use the node order):\n"
        + "\n".join(rows)
    )

def _question(query: Mapping[str, Any], labels: Mapping[str, str]) -> str:
    args = cast(Mapping[str, str], query["args"])
    if query["family"] == "degree":
        return f"What is the degree of {labels[args['node']]}?"
    return (
        "What is the shortest-path distance between "
        f"{labels[args['source']]} and {labels[args['target']]}?"
    )

def _edit_block(index: int, edit: Mapping[str, Any], labels: Mapping[str, str]) -> dict[str, str]:
    left, right = cast(Sequence[str], edit["edge"])
    return {
        "kind": "text",
        "role": f"edit_{index}",
        "value": f"Update {index} of 2: Add the edge between {labels[left]} and {labels[right]}.",
    }

def request_from_record(record, manifest_dir):
    question = record['query']['prompt']
    parts, image_paths = [], []
    for block in record['prompt_blocks']:
        kind, role, value = block['kind'], block['role'], block['value']
        if role == 'question':
            value = (f"Question:\n{question.rstrip()}\n\n"
                     f"Response rule: {RESPONSE_RULE}")
        elif kind == 'image':
            if re.match(r"^(?:https?|data|file):", value):
                resolved = value
            else:
                path = Path(value).expanduser()
                if not path.is_absolute():
                    path = manifest_dir / path
                resolved = str(path.resolve())
            value = resolved
            image_paths.append(resolved)
        parts.append(ContentPart(kind, value, role))
    return ModelRequest(
        question=question, image_paths=tuple(image_paths), ordered_content=tuple(parts),
    )
