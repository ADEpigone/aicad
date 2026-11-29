"""A few drawing primitives for the figures of the data-structure chapter.

Plain SVG text, no dependency: each figure is a function of `data_structures.py` that places
boxes, cells, labels and arrows at explicit coordinates. The palette is shared by every figure, so
that a colour means the same thing everywhere (see `PALETTE`).
"""

from __future__ import annotations

from html import escape
from pathlib import Path

# One meaning per colour, in every figure.
PALETTE = {
    "ink": "#1f2937",  # text and outlines
    "muted": "#6b7280",  # secondary text
    "line": "#9ca3af",  # neutral arrows and grid
    "panel": "#f8fafc",  # background of a group of boxes
    "panel_line": "#cbd5e1",
    "cell": "#ffffff",
    "td": "#1d4ed8",  # top-down properties
    "td_fill": "#dbeafe",
    "bu": "#c2410c",  # bottom-up properties
    "bu_fill": "#ffedd5",
    "const": "#15803d",  # entry / exit constants, NONE fallbacks
    "const_fill": "#dcfce7",
    "dead": "#9ca3af",  # deactivated nodes and edges
    "dead_fill": "#f3f4f6",
    "focus": "#7c3aed",  # the element a figure follows
    "focus_fill": "#ede9fe",
    "new": "#0e7490",  # created by the step shown
    "new_fill": "#cffafe",
}

SANS = "Inter, 'DejaVu Sans', Helvetica, Arial, sans-serif"
MONO = "'DejaVu Sans Mono', Menlo, Consolas, monospace"


class Svg:
    """An SVG document built element by element."""

    def __init__(self, width: float, height: float):
        self.width = width
        self.height = height
        self.items: list[str] = []
        self.markers: set[str] = set()

    # Shapes ----------------------------------------------------------------------------------

    def rect(self, x, y, w, h, fill="cell", stroke="ink", width=1.0, dash=False, rx=3.0):
        dash_attr = ' stroke-dasharray="4 3"' if dash else ""
        self.items.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{w:.1f}" height="{h:.1f}" rx="{rx}" '
            f'fill="{color(fill)}" stroke="{color(stroke)}" stroke-width="{width}"{dash_attr}/>'
        )

    def circle(self, x, y, r, fill="cell", stroke="ink", width=1.2, dash=False):
        dash_attr = ' stroke-dasharray="3 2"' if dash else ""
        self.items.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{r}" fill="{color(fill)}" '
            f'stroke="{color(stroke)}" stroke-width="{width}"{dash_attr}/>'
        )

    def text(self, x, y, s, size=12, anchor="middle", mono=False, weight="normal",
             fill="ink", italic=False):
        family = MONO if mono else SANS
        style = ' font-style="italic"' if italic else ""
        self.items.append(
            f'<text x="{x:.1f}" y="{y:.1f}" font-family="{family}" font-size="{size}" '
            f'text-anchor="{anchor}" dominant-baseline="central" font-weight="{weight}" '
            f'fill="{color(fill)}"{style} xml:space="preserve">{escape(s)}</text>'
        )

    def line(self, x1, y1, x2, y2, stroke="line", width=1.2, arrow=False, dash=False):
        self.path(f"M{x1:.1f},{y1:.1f} L{x2:.1f},{y2:.1f}", stroke, width, arrow, dash)

    def path(self, d, stroke="line", width=1.2, arrow=False, dash=False, fill="none"):
        attrs = ""
        if arrow:
            name = self._marker(stroke)
            attrs += f' marker-end="url(#{name})"'
        if dash:
            attrs += ' stroke-dasharray="4 3"'
        self.items.append(
            f'<path d="{d}" fill="{color(fill) if fill != "none" else "none"}" '
            f'stroke="{color(stroke)}" stroke-width="{width}"{attrs}/>'
        )

    def curve(self, x1, y1, x2, y2, bend=0.0, stroke="line", width=1.2, arrow=True, dash=False,
              vertical=False):
        """A cubic curve from (x1, y1) to (x2, y2). `bend` pushes the control points sideways
        (perpendicular to a straight line); `vertical` leaves and enters vertically."""
        if vertical:
            dy = (y2 - y1) * 0.5
            d = (f"M{x1:.1f},{y1:.1f} C{x1 + bend:.1f},{y1 + dy:.1f} "
                 f"{x2 + bend:.1f},{y2 - dy:.1f} {x2:.1f},{y2:.1f}")
        else:
            dx = (x2 - x1) * 0.5
            d = (f"M{x1:.1f},{y1:.1f} C{x1 + dx:.1f},{y1 + bend:.1f} "
                 f"{x2 - dx:.1f},{y2 + bend:.1f} {x2:.1f},{y2:.1f}")
        self.path(d, stroke, width, arrow, dash)

    # Composites ------------------------------------------------------------------------------

    def cells(self, x, y, labels, w=34, h=24, fills=None, strokes=None, dashes=None, mono=True,
              size=11, text_fills=None):
        """A row of adjacent cells, one per label; returns the x of the left edge of each cell."""
        lefts = []
        for i, label in enumerate(labels):
            left = x + i * w
            lefts.append(left)
            fill = fills[i] if fills else "cell"
            stroke = strokes[i] if strokes else "ink"
            dash = dashes[i] if dashes else False
            self.rect(left, y, w, h, fill=fill, stroke=stroke, dash=dash, rx=0)
            tf = text_fills[i] if text_fills else ("dead" if dash else "ink")
            self.text(left + w / 2, y + h / 2, label, size=size, mono=mono, fill=tf)
        return lefts

    def label_box(self, x, y, w, h, title, lines=(), fill="cell", stroke="ink", title_size=12,
                  size=11, mono_lines=True, dash=False, title_fill="ink"):
        """A box with a bold title and lines of text under it."""
        self.rect(x, y, w, h, fill=fill, stroke=stroke, dash=dash)
        self.text(x + 8, y + 14, title, size=title_size, anchor="start", weight="bold",
                  fill=title_fill, mono=False)
        for i, line in enumerate(lines):
            self.text(x + 10, y + 32 + i * 16, line, size=size, anchor="start", mono=mono_lines)

    def legend(self, x, y, entries, size=11, gap=18):
        """Coloured swatches with a label each, in a column."""
        for i, (fill, stroke, label, dash) in enumerate(entries):
            yy = y + i * gap
            self.rect(x, yy - 6, 16, 12, fill=fill, stroke=stroke, dash=dash, rx=2)
            self.text(x + 22, yy, label, size=size, anchor="start")

    def title(self, x, y, s, size=13):
        self.text(x, y, s, size=size, anchor="start", weight="bold")

    # Output ----------------------------------------------------------------------------------

    def _marker(self, stroke: str) -> str:
        name = "arrow-" + color(stroke).lstrip("#")
        self.markers.add(stroke)
        return name

    def render(self) -> str:
        defs = []
        for stroke in sorted(self.markers):
            c = color(stroke)
            defs.append(
                f'<marker id="arrow-{c.lstrip("#")}" viewBox="0 0 10 10" refX="9" refY="5" '
                f'markerWidth="7" markerHeight="7" orient="auto-start-reverse">'
                f'<path d="M0,0 L10,5 L0,10 z" fill="{c}"/></marker>'
            )
        return (
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {self.width} {self.height}" '
            f'width="{self.width}" height="{self.height}">\n'
            f'<defs>{"".join(defs)}</defs>\n'
            f'<rect width="100%" height="100%" fill="#ffffff"/>\n'
            + "\n".join(self.items)
            + "\n</svg>\n"
        )

    def save(self, path: Path):
        path.write_text(self.render())


def color(name: str) -> str:
    return PALETTE.get(name, name)
