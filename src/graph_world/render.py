from __future__ import annotations

from pathlib import Path
from PIL import Image, ImageDraw, ImageFont
from .graphs import Edge, normalize_edges

LABEL_POOL = tuple("ABCDEFGHJKLMNPQRSTUVWXYZ")
DEFAULT_IMAGE_SIZE = 768

def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in (
        "DejaVuSans-Bold.ttf",
        "DejaVuSans-Bold.ttf",
    ):
        try:
            return ImageFont.truetype(path, size=size)
        except OSError:
            continue
    return ImageFont.load_default()

def render_graph(
    path: Path,
    nodes: tuple[str, ...],
    edges: tuple[Edge, ...],
    coordinates: dict[str, tuple[int, int]],
    *,
    image_size: int = DEFAULT_IMAGE_SIZE,
) -> None:
    """Render a graph without rerunning layout."""

    image = Image.new("RGB", (image_size, image_size), "#FAF7EF")
    draw = ImageDraw.Draw(image)
    edge_color = "#263238"
    node_fill = "#F4A261"
    node_outline = "#162A2C"
    node_radius = max(28, image_size // 20)
    line_width = max(5, image_size // 110)

    for left, right in normalize_edges(edges):
        draw.line(
            (coordinates[left], coordinates[right]),
            fill=edge_color,
            width=line_width,
        )

    font = _font(max(24, image_size // 24))
    for node in sorted(nodes):
        x, y = coordinates[node]
        box = (x - node_radius, y - node_radius, x + node_radius, y + node_radius)
        draw.ellipse(
            box,
            fill=node_fill,
            outline=node_outline,
            width=max(3, line_width // 2),
        )
        text_box = draw.textbbox((0, 0), node, font=font)
        text_width = text_box[2] - text_box[0]
        text_height = text_box[3] - text_box[1]
        draw.text(
            (x - text_width / 2, y - text_height / 2 - text_box[1]),
            node,
            fill="#102A2E",
            font=font,
        )

    path.parent.mkdir(parents=True, exist_ok=True)
    image.save(path, format="PNG", optimize=False)
