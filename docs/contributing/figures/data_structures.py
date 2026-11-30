"""Draws the figures of `docs/contributing/data-structures.md`.

    python docs/contributing/figures/data_structures.py

writes one SVG per figure next to this script. The figures follow one running example: the
variables a, b, c, d with the values {0, 1, 2}, the constraints c0 = NotEquals(a, b),
c1 = AllDifferent(b, c, d) and c2 = NotEquals(a, d), branched in the order a, b, c, d, and the
diagram that `Compiler::refine(2, usize::MAX)` leaves. The node and edge positions and the
properties drawn are the ones the compiler holds for it: the test
`the_figures_of_the_data_structure_chapter_match_the_compiler` (in `src/mdd/compiler/test_mdd.rs`)
compares `NODES`, `EDGES`, `NE_ROWS` and `AD_ROWS` with what the compiler builds, and prints the
values to put here when they differ.
"""

from __future__ import annotations

from pathlib import Path

from svg import Svg

HERE = Path(__file__).resolve().parent

# The running example, as the compiler holds it after `refine(2, usize::MAX)` -------------------

VARIABLES = ["a", "b", "c", "d"]
# Nodes per layer (layer 4 is the sink's).
NODES = [1, 2, 2, 2, 1]
# Edges per layer, in storage order: (from position, to position, value).
EDGES = [
    [(0, 0, 0), (0, 1, 2), (0, 1, 1)],
    [(0, 0, 1), (1, 1, 2), (1, 1, 1), (1, 1, 0), (0, 0, 2)],
    [(0, 0, 0), (1, 0, 2), (1, 1, 1), (1, 1, 0)],
    [(0, 0, 1), (0, 0, 2), (0, 0, 0), (1, 0, 0), (1, 0, 2), (1, 0, 1)],
]


def parents_of(layer, position):
    """Parent edge positions (in EDGES[layer - 1]) of a node, in storage order."""
    if layer == 0:
        return []
    return [i for i, (_, to, _) in enumerate(EDGES[layer - 1]) if to == position]


def children_of(layer, position):
    if layer == len(EDGES):
        return []
    return [i for i, (frm, _, _) in enumerate(EDGES[layer]) if frm == position]


def node_x(layer, position, center=330, gap=150):
    count = NODES[layer]
    return center + (position - (count - 1) / 2) * gap


def draw_diagram(s: Svg, top=60, center=330, gap=150, layer_gap=92, focus_edges=(),
                 dead_edges=(), labels=True, node_r=9, focus_nodes=(), new_nodes=()):
    """The example diagram, root at the top. Returns the node coordinates."""
    pos = {}
    for layer, count in enumerate(NODES):
        for p in range(count):
            pos[(layer, p)] = (node_x(layer, p, center, gap), top + layer * layer_gap)
    for layer, edges in enumerate(EDGES):
        groups: dict[tuple[int, int], list[int]] = {}
        for i, (frm, to, _) in enumerate(edges):
            groups.setdefault((frm, to), []).append(i)
        for (frm, to), members in groups.items():
            x1, y1 = pos[(layer, frm)]
            x2, y2 = pos[(layer + 1, to)]
            for k, i in enumerate(members):
                bend = (k - (len(members) - 1) / 2) * 34
                value = edges[i][2]
                stroke = "focus" if (layer, i) in focus_edges else "ink"
                dashed = (layer, i) in dead_edges
                if dashed:
                    stroke = "dead"
                mx, my = (x1 + x2) / 2 + bend * 0.75, (y1 + y2) / 2
                d = (f"M{x1:.1f},{y1 + node_r:.1f} Q{mx + bend * 0.25:.1f},{my:.1f} "
                     f"{x2:.1f},{y2 - node_r - 1:.1f}")
                s.path(d, stroke=stroke, width=1.6 if stroke == "focus" else 1.1, arrow=True,
                       dash=dashed)
                if labels:
                    lx = (x1 + x2) / 2 + bend * 0.62
                    s.rect(lx - 7, my - 8, 14, 16, fill="cell", stroke="cell", rx=2)
                    s.text(lx, my, str(value), size=11, mono=True,
                           fill="focus" if stroke == "focus" else "ink")
    for (layer, p), (x, y) in pos.items():
        fill, stroke = "cell", "ink"
        if (layer, p) in focus_nodes:
            fill, stroke = "focus_fill", "focus"
        if (layer, p) in new_nodes:
            fill, stroke = "new_fill", "new"
        s.circle(x, y, node_r, fill=fill, stroke=stroke)
        s.text(x + node_r + 4, y - 9, f"({layer},{p})", size=10, anchor="start", mono=True,
               fill="muted")
    return pos


# Figure 1: the running example ---------------------------------------------------------------

def figure_example():
    s = Svg(820, 470)
    s.title(20, 22, "The running example: the diagram after refine(2, usize::MAX)")
    pos = draw_diagram(s, top=70, center=300)
    for layer in range(5):
        y = 70 + layer * 92
        label = f"layer {layer} · {VARIABLES[layer]}" if layer < 4 else "layer 4 · sink"
        s.text(30, y, label, size=12, anchor="start", fill="muted")
    x0 = 520
    s.label_box(x0, 60, 280, 116, "Problem", [
        "a, b, c, d ∈ {0, 1, 2}",
        "c0 = NotEquals(a, b)",
        "c1 = AllDifferent(b, c, d)",
        "c2 = NotEquals(a, d)",
    ], fill="panel", stroke="panel_line")
    s.label_box(x0, 190, 280, 100, "Branching order", [
        "layer l branches on order[l]:",
        "order = [a, b, c, d]",
        "an edge of layer l assigns order[l]",
    ], fill="panel", stroke="panel_line")
    s.label_box(x0, 304, 280, 126, "Reading the picture", [
        "(l,p): node at position p of layer l",
        "edge label: value of the variable",
        "6 solutions (a = c, {b,c,d} = {0,1,2});",
        "width 2 keeps 60 paths: a relaxation",
    ], fill="panel", stroke="panel_line", mono_lines=False)
    s.save(HERE / "example.svg")


# Figure 2: who owns what ---------------------------------------------------------------------

def figure_ownership():
    s = Svg(860, 552)
    s.title(20, 22, "Ownership: a Compiler owns the diagram and the constraint groups")
    # Compiler
    s.rect(20, 44, 560, 488, fill="panel", stroke="panel_line")
    s.text(34, 62, "Compiler", size=13, anchor="start", weight="bold")
    # LayeredMdd
    s.rect(36, 80, 250, 236, fill="cell", stroke="ink")
    s.text(48, 96, "mdd: LayeredMdd", size=12, anchor="start", weight="bold", mono=True)
    rows = [
        ("problem", "Arc<Problem>"),
        ("nodes", "Vec<Vec<Node>>"),
        ("edges", "Vec<Vec<Edge>>"),
        ("order", "Vec<VariableIndex>"),
        ("active_nodes", "usize"),
        ("stale_nodes", "usize"),
        ("active_edges", "usize"),
        ("stale_edges", "usize"),
    ]
    for i, (name, ty) in enumerate(rows):
        y = 116 + i * 24
        s.rect(46, y, 230, 22, fill="cell", stroke="panel_line", rx=0)
        s.text(54, y + 11, name, size=11, anchor="start", mono=True)
        s.text(268, y + 11, ty, size=11, anchor="end", mono=True, fill="muted")
    # Groups
    s.rect(300, 80, 266, 236, fill="cell", stroke="ink")
    s.text(312, 96, "groups: Vec<Kind>", size=12, anchor="start", weight="bold", mono=True)
    s.text(312, 116, "one per kind present, first-seen order", size=10, anchor="start",
           fill="muted")
    kinds = [("Kind::NotEquals", "Group<NotEquals>", "members c0, c2"),
             ("Kind::AllDifferent", "Group<AllDifferent>", "member c1")]
    for i, (k, g, m) in enumerate(kinds):
        y = 132 + i * 62
        s.rect(312, y, 242, 52, fill="cell", stroke="panel_line")
        s.text(320, y + 13, k, size=11, anchor="start", mono=True, weight="bold")
        s.text(320, y + 30, g, size=11, anchor="start", mono=True)
        s.text(320, y + 44, m, size=10, anchor="start", fill="muted")
    s.text(312, 266, "a Group<C> holds the members (cloned", size=10, anchor="start",
           fill="muted")
    s.text(312, 280, "constraints) and their property rows", size=10, anchor="start",
           fill="muted")
    s.text(312, 294, "(see Groups and rows)", size=10, anchor="start", fill="muted")
    # Compiler-level tables
    small = [
        ("locate", "Vec<(group, member)>", "constraint → where it is"),
        ("full_pass", "PerLayer<ConstraintIndex>", "who the full bottom-up pass visits"),
        ("order_keys", "PerLayer<(group, column)>", "keys of the merge heuristic"),
        ("row_hashes", "PerLayer<u64>", "cached hash of each node's rows"),
        ("merge_heuristic", "MergeHeuristic", ""),
        ("select_heuristic", "SelectHeuristic", ""),
    ]
    for i, (name, ty, what) in enumerate(small):
        y = 332 + i * 32
        s.rect(36, y, 530, 26, fill="cell", stroke="panel_line", rx=0)
        s.text(46, y + 13, name, size=11, anchor="start", mono=True)
        s.text(200, y + 13, ty, size=11, anchor="start", mono=True, fill="muted")
        s.text(556, y + 13, what, size=10, anchor="end", fill="muted")
    # Problem (shared)
    s.rect(620, 80, 220, 120, fill="cell", stroke="ink")
    s.text(632, 96, "Problem", size=12, anchor="start", weight="bold")
    for i, line in enumerate(["variables: Vec<Variable>",
                              "constraints: Vec<Box<dyn",
                              "    Constraint>>",
                              "destroy_units"]):
        s.text(632, 118 + i * 18, line, size=11, anchor="start", mono=True)
    s.path("M276,127 L292,127 L292,72 L604,72 L604,104 L618,104", stroke="ink", width=1.3,
           arrow=True)
    s.text(450, 64, "Arc<Problem>: shared, read-only", size=10, fill="muted")
    s.line(620, 150, 568, 150, stroke="line", dash=True, arrow=True)
    s.text(632, 218, "the constraints are cloned once", size=10, anchor="start", fill="muted")
    s.text(632, 232, "into the groups: each clone learns", size=10, anchor="start",
           fill="muted")
    s.text(632, 246, "the branching order of this diagram", size=10, anchor="start",
           fill="muted")
    # into_mdd
    s.rect(620, 330, 220, 120, fill="cell", stroke="focus")
    s.text(632, 346, "Mdd, from into_mdd()", size=12, anchor="start", weight="bold",
           fill="focus")
    for i, line in enumerate(["laid out from the LayeredMdd in", "compressed sparse rows; the rest",
                              "is dropped. Read by counting,", "sampling, wmc, bp and the loss;",
                              "MddArena keeps one per shape."]):
        s.text(632, 368 + i * 16, line, size=10.5, anchor="start")
    s.line(580, 390, 618, 390, stroke="focus", width=1.6, arrow=True)
    s.save(HERE / "ownership.svg")

# Figure 3: nodes and edges in layered vectors --------------------------------------------------

def node_record(s, x, y, layer, p, focus=False, cell=34):
    """A node drawn as a record: its index on the left, then its parent and child edge lists
    (parents on top, so that their pointers leave upwards and the children's downwards)."""
    parents = [f"{layer - 1},{i}" for i in parents_of(layer, p)]
    children = [f"{layer},{i}" for i in children_of(layer, p)]
    width = 120 + max(len(parents), len(children), 1) * cell + 8
    stroke = "focus" if focus else "ink"
    s.rect(x, y, width, 60, fill="focus_fill" if focus else "cell", stroke=stroke,
           width=1.6 if focus else 1.0)
    s.text(x + 8, y + 22, "Node", size=11, anchor="start", weight="bold", fill=stroke)
    s.text(x + 8, y + 38, f"({layer},{p})", size=11, anchor="start", mono=True, weight="bold",
           fill=stroke)
    cells = {}
    for row, (name, items) in enumerate([("parents", parents), ("children", children)]):
        yy = y + 8 + row * 26
        s.text(x + 62, yy + 9, name, size=10, anchor="start", fill="muted")
        if not items:
            s.text(x + 120, yy + 9, "[ ]", size=10, anchor="start", mono=True, fill="muted")
        lefts = s.cells(x + 120, yy, items, w=cell, h=18, size=10)
        cells[name] = [(l + cell / 2, yy) for l in lefts]
    return width, cells


def figure_storage():
    s = Svg(1080, 620)
    s.title(20, 22, "Storage of the diagram: one vector of nodes and one of edges per layer")
    s.text(20, 44, "Indices, not pointers: NodeIndex(layer, position) and EdgeIndex(layer, "
           "position) address mdd.nodes[layer][position] and mdd.edges[layer][position].",
           size=11, anchor="start", fill="muted")
    focus = (1, 1)
    node_cells = {}
    node_boxes = {}
    for layer, count in enumerate(NODES):
        y = 64 + layer * 112
        s.text(20, y + 35, f"nodes[{layer}]", size=11, anchor="start", mono=True, weight="bold")
        x = 96
        for p in range(count):
            w, cells = node_record(s, x, y, layer, p, focus=(layer, p) == focus)
            node_cells[(layer, p)] = cells
            node_boxes[(layer, p)] = (x, y, w)
            x += w + 14
    # Edge vectors, between the node layers.
    edge_cells = {}
    ex = 620
    for layer, edges in enumerate(EDGES):
        y = 64 + layer * 112 + 74
        s.text(ex - 8, y + 16, f"edges[{layer}]", size=11, anchor="end", mono=True,
               weight="bold")
        for i, (frm, to, v) in enumerate(edges):
            x = ex + i * 72
            is_focus = (layer == 0 and to == 1) or (layer == 1 and frm == 1)
            stroke = "focus" if is_focus else "ink"
            s.rect(x, y, 70, 34, fill="focus_fill" if is_focus else "cell", stroke=stroke,
                   rx=0)
            s.text(x + 35, y + 9, f"({layer},{i})", size=9, mono=True, fill="muted")
            s.text(x + 35, y + 24, f"{layer},{frm}→{layer + 1},{to} ={v}", size=9.5,
                   mono=True, fill=stroke)
            edge_cells[(layer, i)] = (x, y)
    # Pointers of the focus node: its lists name edges, the edges name nodes. Each arrow leaves
    # from the middle of the list cell, as in a linked-list drawing.
    def pointer(cx, cy, tx, ty, up):
        c1y = cy - 40 if up else cy + 40
        c2y = ty + 40 if up else ty - 40
        s.path(f"M{cx:.1f},{cy:.1f} C{cx:.1f},{c1y:.1f} {tx:.1f},{c2y:.1f} {tx:.1f},{ty:.1f}",
               stroke="focus", width=1.3, arrow=True)
    for k, i in enumerate(parents_of(*focus)):
        cx, cy = node_cells[focus]["parents"][k]
        x, y = edge_cells[(0, i)]
        pointer(cx, cy, x + 35, y + 35, up=True)
    for k, i in enumerate(children_of(*focus)):
        cx, cy = node_cells[focus]["children"][k]
        x, y = edge_cells[(1, i)]
        pointer(cx, cy + 18, x + 35, y - 1, up=False)
    # The edges of the focus node lead to (2, 1).
    tx, ty, tw = node_boxes[(2, 1)]
    for i in children_of(*focus):
        x, y = edge_cells[(1, i)]
        s.path(f"M{x + 35:.1f},{y + 34:.1f} C{x + 35:.1f},{y + 80:.1f} {tx + tw + 60:.1f},"
               f"{ty + 35:.1f} {tx + tw + 1:.1f},{ty + 35:.1f}", stroke="focus", width=1.0,
               arrow=True, dash=True)
    s.legend(620, 560, [
        ("focus_fill", "focus", "node (1,1): its parent and child lists hold EdgeIndex values", False),
        ("cell", "ink", "edge cell: from → to and the value index; dashed arrow: Edge::to", False),
    ])
    s.save(HERE / "storage.svg")


# Figure 4: deleting without moving ------------------------------------------------------------

def figure_deactivation():
    s = Svg(1000, 490)
    s.title(20, 22, "Deleting without moving: deactivate now, compact later")
    # Panel A: deactivate an edge.
    s.rect(20, 40, 440, 250, fill="panel", stroke="panel_line")
    s.text(34, 58, "1. deactivate_edge(EdgeIndex(l, 1))", size=12, anchor="start",
           weight="bold", mono=True)
    s.rect(40, 80, 210, 74, fill="cell", stroke="ink")
    s.text(50, 92, "Node u", size=11, anchor="start", weight="bold")
    s.text(50, 114, "children", size=10, anchor="start", fill="muted")
    lefts = s.cells(110, 104, ["l,0", "l,1", "l,2"], w=40, h=20, size=10,
                    dashes=[False, True, False], fills=["cell", "dead_fill", "cell"],
                    strokes=["ink", "dead", "ink"])
    s.text(104, 92, "active_children: 3 → 2", size=10, anchor="start", mono=True,
           fill="focus")
    s.text(40, 266, "edges[l]", size=10.5, anchor="start", mono=True, weight="bold")
    for i in range(3):
        x = 40 + i * 70
        dead = i == 1
        s.rect(x, 206, 64, 40, fill="dead_fill" if dead else "cell",
               stroke="dead" if dead else "ink", dash=dead, rx=0)
        s.text(x + 32, 218, f"(l,{i})", size=9.5, mono=True, fill="muted")
        s.text(x + 32, 234, "inactive" if dead else "active", size=9, mono=True,
               fill="dead" if dead else "ink")
        s.curve(lefts[i] + 20, 124, x + 32, 205, bend=0, stroke="dead" if dead else "line",
                dash=dead, vertical=True, width=1.0)
    notes = ["The edge is flagged; its", "entries stay in both lists.",
             "The endpoints' active counts", "drop by one, and the diagram",
             "moves one edge from", "active_edges to stale_edges.", "",
             "O(1), and no EdgeIndex", "held elsewhere changes.",
             "Walks skip the stale entries."]
    for i, line in enumerate(notes):
        s.text(282, 84 + i * 17, line, size=11, anchor="start")
    # Panel B: compaction.
    s.rect(480, 40, 500, 250, fill="panel", stroke="panel_line")
    s.text(494, 58, "2. compaction (compact_around, force_clean)", size=12, anchor="start",
           weight="bold", mono=True)
    labels = ["e0", "e1", "e2", "e3", "e4"]
    dead = [False, True, False, True, False]
    s.text(494, 96, "before", size=10.5, anchor="start", fill="muted")
    before = s.cells(560, 86, labels, w=44, h=22, dashes=dead,
                     fills=["dead_fill" if d else "cell" for d in dead],
                     strokes=["dead" if d else "ink" for d in dead])
    s.text(494, 140, "remap", size=10.5, anchor="start", fill="muted")
    remap = ["0", "–", "1", "–", "2"]
    s.cells(560, 130, remap, w=44, h=22, fills=["focus_fill" if r != "–" else "cell"
                                                 for r in remap])
    s.text(494, 184, "after", size=10.5, anchor="start", fill="muted")
    after = s.cells(560, 174, ["e0", "e2", "e4"], w=44, h=22)
    for old, new in [(0, 0), (2, 1), (4, 2)]:
        s.curve(before[old] + 22, 152, after[new] + 22, 174, stroke="focus", vertical=True)
    s.text(800, 92, "survivors move to the", size=10.5, anchor="start")
    s.text(800, 108, "front, in order; the", size=10.5, anchor="start")
    s.text(800, 124, "vector is truncated", size=10.5, anchor="start")
    s.text(800, 150, "every EdgeIndex(l, i) in", size=10.5, anchor="start")
    s.text(800, 166, "the node lists becomes", size=10.5, anchor="start")
    s.text(800, 182, "EdgeIndex(l, remap[i])", size=10.5, anchor="start", mono=True)
    s.text(494, 222, "The same remap is applied to nodes[l] and to the property rows of the",
           size=10.5, anchor="start")
    s.text(494, 238, "layer (Group::compact_layer), and Edge::from / Edge::to are renamed.",
           size=10.5, anchor="start")
    s.text(494, 254, "Keeping the order keeps the compiled diagram independent of when it runs.",
           size=10.5, anchor="start", fill="muted")
    # Panel C: when, and how memory is given back.
    s.rect(20, 310, 960, 160, fill="panel", stroke="panel_line")
    s.text(34, 328, "3. when it runs, and how the memory is given back", size=12,
           anchor="start", weight="bold")
    rows = [("compact_around(layer)", "after each split of refine: the split layer and the edges on both sides"),
            ("clean()", "once per sweep, only if stale > active / CLEAN_FRACTION (= 2), as CUDD does"),
            ("force_clean()", "unconditionally where readers walk the lists: end of Compiler::new and of refine")]
    for i, (name, what) in enumerate(rows):
        y = 354 + i * 20
        s.text(40, y, name, size=11, anchor="start", mono=True)
        s.text(220, y, what, size=11, anchor="start")
    # capacity bars
    y = 430
    s.text(40, y + 7, "release:", size=11, anchor="start", mono=True)
    s.rect(110, y, 60, 14, fill="td_fill", stroke="td", rx=0)
    s.rect(170, y, 240, 14, fill="cell", stroke="line", dash=True, rx=0)
    s.text(140, y + 26, "len", size=10, fill="td")
    s.text(290, y + 26, "spare capacity left by a large split", size=10, fill="muted")
    s.line(420, y + 7, 470, y + 7, stroke="ink", arrow=True)
    s.rect(480, y, 60, 14, fill="td_fill", stroke="td", rx=0)
    s.text(510, y + 26, "fresh allocation of len", size=10, fill="td")
    s.text(600, y + 2, "when capacity > 4 · max(len, 4 · row), the vector moves to a", size=10.5,
           anchor="start")
    s.text(600, y + 18, "new allocation; shrink_to would leave a hole the next split", size=10.5,
           anchor="start")
    s.text(600, y + 34, "cannot reuse (1.4 GB instead of 250 MB on gcol100, W = 10).",
           size=10.5, anchor="start")
    s.save(HERE / "deactivation.svg")


# Figure 5: the properties, field by field -----------------------------------------------------

def property_card(s, x, y, w, h, name, size, fields, notes, heap=None):
    """A property type: its fields as cells, where its heap part lives, and what it means."""
    s.rect(x, y, w, h, fill="panel", stroke="panel_line")
    s.text(x + 10, y + 15, name, size=11.5, anchor="start", weight="bold", mono=True)
    s.text(x + w - 10, y + 15, f"{size} B", size=11, anchor="end", fill="muted")
    cx = x + 10
    centers = []
    for label, nbytes, kind in fields:
        if kind == "or":
            s.text(cx + 12, y + 41, "or", size=10, fill="muted")
            cx += 24
            continue
        cw = max(len(label) * 6.3 + 14, nbytes * 4.0)
        fill = {"td": "td_fill", "bu": "bu_fill", "both": "cell"}[kind]
        stroke = {"td": "td", "bu": "bu", "both": "ink"}[kind]
        s.rect(cx, y + 28, cw, 26, fill=fill, stroke=stroke, rx=0)
        s.text(cx + cw / 2, y + 41, label, size=10, mono=True)
        centers.append(cx + cw / 2)
        cx += cw
    top = y + 72
    if heap:
        index, label, cells = heap
        hx = centers[index] - 11
        hy = y + 68
        s.line(centers[index], y + 54, centers[index], hy - 1, stroke="line", arrow=True)
        s.cells(hx, hy, cells, w=22, h=18, size=9, dashes=[True] * len(cells))
        s.text(hx + len(cells) * 22 + 8, hy + 9, label, size=9.5, anchor="start", fill="muted")
        top = y + 100
    for i, line in enumerate(notes):
        s.text(x + 10, top + i * 15, line, size=10.5, anchor="start")


def figure_properties():
    s = Svg(1000, 640)
    s.title(20, 22, "Properties: plain data, one value per node, per constraint, per direction")
    s.text(20, 42, "Sizes are std::mem::size_of on a 64-bit target. A white field serves both "
           "directions; blue only top-down, orange only bottom-up.", size=11, anchor="start",
           fill="muted")
    w, h, gx, gy = 316, 150, 14, 14
    cards = [
        ("AmongProperty", 8, [("min: u32", 4, "both"), ("max: u32", 4, "both")],
         ["fewest and most counted values on the paths", "symbol: u32, 1 if the value is counted",
          "AtLeastProperty has the same layout"], None),
        ("SumProperty", 16, [("min: isize", 8, "both"), ("max: isize", 8, "both")],
         ["smallest and largest partial sum", "symbol: isize, the value itself",
          "identity: [isize::MAX, isize::MIN]"], None),
        ("NotEqualsProperty", 16, [("set: Bitset", 16, "both")],
         ["values taken by x or y on the paths", "symbol: u32, the bit of the value",
          "merge: union"], None),
        ("RegularProperty", 16, [("states: Bitset", 16, "both")],
         ["automaton states the paths can be in", "symbol: u32, column of the alphabet",
          "merge: union"], None),
        ("AllDifferentProperty", 32, [("A: Bitset", 16, "both"), ("S: Bitset", 16, "both")],
         ["values on all paths (A), on some path (S)", "symbol: u32, the bit of the value",
          "merge: A ∩ A', S ∪ S'"], None),
        ("GccProperty", 32, [("min: Box<[u32]>", 16, "both"), ("max: Box<[u32]>", 16, "both")],
         ["per bounded value: fewest, most occurrences", "symbol: u32, slot of the value"],
         (0, "heap: one u32 per bounded value", ["", "", ""])),
        ("TableProperty", 24, [("nodes: Vec<u32>", 24, "both")],
         ["reachable nodes of the table's own MDD", "symbol: isize, the value"],
         (0, "heap: sorted node ids", ["3", "7", "8", "12"])),
        ("Bitset (enum)", 16, [("Inline(u64)", 0, "both"), ("", 0, "or"),
                               ("Heap(Box<[u64]>)", 0, "both")],
         ["one word inline up to 64 elements: no", "allocation for small domains; a larger",
          "set is a boxed slice, still two words"], None),
    ]
    for i, (name, size, fields, notes, heap) in enumerate(cards):
        col, row = i % 3, i // 3
        property_card(s, 20 + col * (w + gx), 56 + row * (h + gy), w, h, name, size, fields,
                      notes, heap)
    # Disjunctive, wide.
    x, y = 20 + 2 * (w + gx), 56 + 2 * (h + gy)
    s.rect(x, y, w, h, fill="panel", stroke="panel_line")
    s.text(x + 10, y + 15, "DisjunctiveProperty", size=11.5, anchor="start", weight="bold",
           mono=True)
    s.text(x + w - 10, y + 15, "88 B", size=11, anchor="end", fill="muted")
    s.rect(x + 10, y + 28, 120, 26, fill="cell", stroke="ink", rx=0)
    s.text(x + 70, y + 41, "permutation (A,S)", size=10, mono=True)
    for k, (label, kind) in enumerate([("ect_best", "td"), ("ect_worst", "td"),
                                       ("lst_best", "bu"), ("lst_worst", "bu")]):
        cx = x + 130 + (k % 2) * 88
        cy = y + 28 + (k // 2) * 26
        s.rect(cx, cy, 88, 26, fill=f"{kind}_fill", stroke=kind, rx=0)
        s.text(cx + 44, cy + 13, label, size=10, mono=True)
    s.rect(x + 10, y + 54, 120, 26, fill="cell", stroke="ink", rx=0)
    s.text(x + 70, y + 67, "open: Open", size=10, mono=True)
    for i, line in enumerate(["jobs placed (as AllDifferent) and time bounds",
                              "symbol: DisjunctiveSymbol {value, bit}, 16 B",
                              "absorb is not merge: ABSORB_COPIES = false"]):
        s.text(x + 10, y + 98 + i * 15, line, size=10.5, anchor="start")
    s.text(20, 566, "Every operation lives on the constraint (Propagator), not on the "
           "property: identity_property, set_identity, update, update_backward, merge, absorb,",
           size=11, anchor="start")
    s.text(20, 584, "absorb_backward, is_single_state, is_assignment_invalid, push_order_key. "
           "So a property holds no pointer to its constraint, and comparing or hashing two of",
           size=11, anchor="start")
    s.text(20, 602, "them is the standard PartialEq / Hash of the type: this is what collapse "
           "and the split classes rely on.", size=11, anchor="start")
    s.save(HERE / "properties.svg")


# Figure 6: where a constraint is stored -------------------------------------------------------

def figure_live():
    s = Svg(1000, 440)
    s.title(20, 22, "Live properties: a constraint is stored only between its first and last "
            "scope layer")
    col = lambda layer: 250 + layer * 170
    # Top strip: the layers and the variables their edges assign.
    s.text(20, 66, "node layers", size=11, anchor="start", fill="muted")
    s.text(20, 96, "edges assign", size=11, anchor="start", fill="muted")
    for layer in range(5):
        s.circle(col(layer), 66, 8)
        s.text(col(layer), 46, f"layer {layer}" + (" (root)" if layer == 0 else
                                                   " (sink)" if layer == 4 else ""),
               size=11, fill="muted")
        if layer < 4:
            s.line(col(layer) + 10, 66, col(layer + 1) - 11, 66, stroke="ink", arrow=True)
            s.text((col(layer) + col(layer + 1)) / 2, 96, f"edges[{layer}]: {VARIABLES[layer]}",
                   size=11, mono=True)
    rows = [("c0 = NotEquals(a, b)", [0, 1], "NotEquals, member 0"),
            ("c1 = AllDifferent(b, c, d)", [1, 2, 3], "AllDifferent, member 0"),
            ("c2 = NotEquals(a, d)", [0, 3], "NotEquals, member 1")]
    for r, (name, scope, where) in enumerate(rows):
        y = 140 + r * 70
        s.text(20, y + 4, name, size=11.5, anchor="start", mono=True, weight="bold")
        s.text(20, y + 22, where, size=10, anchor="start", fill="muted")
        first, last = min(scope), max(scope)
        for layer in range(5):
            live = first < layer <= last
            if live:
                s.rect(col(layer) - 38, y - 10, 76, 28, fill="focus_fill", stroke="focus")
                s.text(col(layer), y + 4, "stored", size=10.5, fill="focus")
            elif layer == first:
                s.rect(col(layer) - 38, y - 10, 76, 28, fill="const_fill", stroke="const")
                s.text(col(layer), y + 4, "entry", size=10.5, fill="const")
            elif layer == last + 1:
                s.rect(col(layer) - 38, y - 10, 76, 28, fill="const_fill", stroke="const")
                s.text(col(layer), y + 4, "exit", size=10.5, fill="const")
            else:
                s.text(col(layer), y + 4, "·", size=14, fill="line")
        for layer in scope:
            mid = (col(layer) + col(layer + 1)) / 2
            s.rect(mid - 26, y - 6, 52, 20, fill="cell", stroke="ink", rx=10)
            s.text(mid, y + 4, "scope", size=10)
    y = 360
    s.text(20, y, "live at l  ⇔  first < l ≤ last", size=12, anchor="start", mono=True,
           weight="bold")
    s.text(20, y + 22, "Above (l ≤ first) every node has the same top-down property: the "
           "constraint's entry (the root's empty property at layer 0, the identity that "
           "absorbed it below).", size=11, anchor="start")
    s.text(20, y + 40, "Below (l > last) every node has the same bottom-up property, the exit; "
           "the top-down one is never read again. Neither is stored: one constant per "
           "constraint.", size=11, anchor="start")
    s.text(20, y + 58, "Filtering an edge of the first scope layer reads the entry in place of "
           "the parent's row; of the last scope layer, the exit in place of the child's row.",
           size=11, anchor="start")
    s.save(HERE / "live.svg")


# Figure 7: groups and rows --------------------------------------------------------------------

NE_ROWS = {  # NotEquals group: layer -> (live members, top-down rows, bottom-up rows)
    1: (["c0", "c2"], [["{0}", "{0}"], ["{1,2}", "{1,2}"]],
        [["{1,2}", "{0,1,2}"], ["{0,1,2}", "{0,1,2}"]]),
    2: (["c2"], [["{0}"], ["{1,2}"]], [["{0,1,2}"], ["{0,1,2}"]]),
    3: (["c2"], [["{0,1,2}"], ["{1,2}"]], [["{0,1,2}"], ["{0,1,2}"]]),
}
AD_ROWS = {  # AllDifferent group
    1: ([], [[], []], [[], []]),
    2: (["c1"], [["∅ | 12"], ["∅ | 012"]], [["0 | 012"], ["∅ | 012"]]),
    3: (["c1"], [["∅ | 012"], ["∅ | 012"]], [["∅ | 012"], ["∅ | 012"]]),
}


def group_panel(s, y, name, rows, entry, cell_w, members):
    s.rect(20, y, 960, 200, fill="panel", stroke="panel_line")
    s.text(34, y + 18, name, size=12.5, anchor="start", weight="bold", mono=True)
    for i, line in enumerate(members):
        s.text(34, y + 36 + i * 14, line, size=10.5, anchor="start", fill="muted")
    for k, layer in enumerate([1, 2, 3]):
        live, td, bu = rows[layer]
        x0 = 200 + k * 260
        s.text(x0, y + 18, f"layer {layer}", size=11.5, anchor="start", weight="bold")
        s.text(x0 + 60, y + 18, f"live = [{', '.join(live)}]", size=10.5, anchor="start",
               mono=True, fill="focus")
        for d, (label, table, kind) in enumerate([("top_down", td, "td"),
                                                   ("bottom_up", bu, "bu")]):
            yy = y + 40 + d * 74
            s.text(x0, yy, f"{label}[{layer}]", size=10, anchor="start", mono=True, fill=kind)
            flat = [v for row in table for v in row]
            if not flat:
                s.text(x0, yy + 24, "[ ]  (width 0)", size=10.5, anchor="start", mono=True,
                       fill="muted")
                continue
            lefts = s.cells(x0, yy + 12, flat, w=cell_w, h=24, size=10,
                            fills=[f"{kind}_fill"] * len(flat), strokes=[kind] * len(flat))
            width = len(live)
            for p in range(len(table)):
                left = lefts[p * width]
                right = left + width * cell_w
                s.path(f"M{left + 2:.1f},{yy + 42} L{left + 2:.1f},{yy + 47} "
                       f"L{right - 2:.1f},{yy + 47} L{right - 2:.1f},{yy + 42}", stroke="ink",
                       width=0.9)
                s.text((left + right) / 2, yy + 56, f"node ({layer},{p})", size=9.5,
                       fill="muted")
    for i, (label, values) in enumerate([("entry", entry), ("exit", entry)]):
        yy = y + 84 + i * 52
        s.text(34, yy, label, size=10.5, anchor="start", fill="const", weight="bold")
        s.cells(34, yy + 10, values, w=cell_w, h=22, size=10,
                fills=["const_fill"] * len(values), strokes=["const"] * len(values))
    s.text(34, y + 188, "layers 0 and 4: width 0", size=9.5, anchor="start", fill="muted")


def figure_rows():
    s = Svg(1000, 560)
    s.title(20, 22, "Groups and rows: the properties of the running example after "
            "refine(2, usize::MAX)")
    s.text(20, 42, "A row is a node; a column is a live member. top_down[l][p · w + j] is the "
           "property of member live[l][j] at node (l, p), with w = live[l].len().", size=11,
           anchor="start", fill="muted")
    group_panel(s, 56, "Group<NotEquals>", NE_ROWS, ["∅", "∅"], 56,
                ["members: c0 (0), c2 (1)"])
    group_panel(s, 270, "Group<AllDifferent>", AD_ROWS, ["∅ | ∅"], 64,
                ["members: c1 (0)"])
    s.text(20, 492, "NotEquals: the values of x or y on the paths. AllDifferent: A | S, the "
           "values on all paths and on some path (\"12\" is {1, 2}).", size=11,
           anchor="start")
    s.text(20, 510, "The rows of a layer are contiguous: folding the parents of a node reads "
           "each parent's row in order, merging two nodes joins two rows, and collapse hashes "
           "a row.", size=11, anchor="start")
    s.text(20, 528, "Each group is one enum variant (Kind), matched once: the loops over a row "
           "call the concrete Propagator of the kind, with no trait object.", size=11,
           anchor="start")
    s.save(HERE / "rows.svg")


# Figure 8: a fold, driven by the per-layer descriptors -----------------------------------------

def figure_fold():
    s = Svg(1000, 600)
    s.title(20, 22, "fold_parents(node (2,1)): the descriptors of layer 2 say what to read and "
            "where to write")
    # Left: the inputs.
    s.text(20, 52, "inputs: layer 1 and the constants", size=11.5, anchor="start",
           weight="bold")
    s.text(20, 76, "NotEquals  top_down[1]", size=10, anchor="start", mono=True, fill="td")
    ne = s.cells(20, 86, ["{0}", "{0}", "{1,2}", "{1,2}"], w=54, h=24, size=10,
                 fills=["td_fill"] * 4, strokes=["td"] * 4)
    for k, c in enumerate(["c0", "c2", "c0", "c2"]):
        s.text(ne[k] + 27, 120, c, size=9.5, fill="muted", mono=True)
    s.text(20 + 54, 136, "node (1,0)", size=9.5, fill="muted")
    s.text(20 + 54 * 3, 136, "node (1,1)", size=9.5, fill="muted")
    s.text(20, 168, "AllDifferent  entry", size=10, anchor="start", mono=True, fill="const")
    s.cells(20, 178, ["∅ | ∅"], w=70, h=24, size=10, fills=["const_fill"], strokes=["const"])
    s.text(20, 214, "c1 is not stored at layer 1", size=9.5, anchor="start", fill="muted")
    s.text(20, 240, "AllDifferent  symbols[1]", size=10, anchor="start", mono=True)
    s.cells(20, 250, ["0", "1", "2"], w=30, h=22, size=10)
    s.text(116, 261, "index: scope · 3 + value", size=9.5, anchor="start", fill="muted")
    # Middle: the parent edges.
    s.text(330, 200, "active parent edges of (2,1)", size=11.5, anchor="start", weight="bold")
    for k, (e, v) in enumerate([(1, 2), (2, 1), (3, 0)]):
        s.rect(330, 210 + k * 26, 170, 24, fill="cell", stroke="ink", rx=0)
        s.text(338, 222 + k * 26, f"edges[1][{e}]", size=9.5, anchor="start", mono=True,
               fill="muted")
        s.text(492, 222 + k * 26, f"(1,1)→(2,1) ={v}", size=9.5, anchor="end", mono=True)
    s.text(520, 236, "each one is folded:", size=10, anchor="start", fill="muted")
    s.text(520, 250, "value 2, then 1, then 0", size=10, anchor="start", fill="muted")
    # Right: scratch and the target rows.
    s.text(660, 52, "scratch", size=11.5, anchor="start", weight="bold")
    s.text(820, 52, "rows of layer 2", size=11.5, anchor="start", weight="bold")
    s.cells(660, 86, ["{1,2}"], w=70, h=24, size=10, fills=["new_fill"], strokes=["new"])
    s.cells(660, 150, ["∅ | 012"], w=70, h=24, size=10, fills=["new_fill"], strokes=["new"])
    s.text(820, 124, "NotEquals  top_down[2]", size=10, anchor="start", mono=True, fill="td")
    ne2 = s.cells(820, 86, ["{0}", "{1,2}"], w=60, h=24, size=10,
                  fills=["td_fill", "focus_fill"], strokes=["td", "focus"])
    s.text(820, 188, "AllDifferent  top_down[2]", size=10, anchor="start", mono=True, fill="td")
    ad2 = s.cells(820, 150, ["∅ | 12", "∅ | 012"], w=70, h=24, size=10,
                  fills=["td_fill", "focus_fill"], strokes=["td", "focus"])
    s.text(820, 206, "highlighted: the row of node (2,1)", size=9.5, anchor="start",
           fill="focus")
    # Arrows.
    s.line(ne[3] + 55, 98, 658, 98, stroke="td", width=1.3, arrow=True)
    s.text(450, 88, "absorb × 1: one distinct parent (Fold of NotEquals)", size=10, fill="td")
    s.curve(91, 190, 658, 162, bend=-30, stroke="const", width=1.3)
    s.text(450, 158, "update × 3 (Fold of AllDifferent)", size=10, fill="const")
    s.curve(695, 86, ne2[1] + 30, 85, bend=-26, stroke="focus", width=1.2, dash=True)
    s.curve(695, 150, ad2[1] + 35, 149, bend=-26, stroke="focus", width=1.2, dash=True)
    s.text(790, 112, "swap", size=10, fill="focus")
    # The descriptors.
    s.rect(20, 300, 960, 108, fill="panel", stroke="panel_line")
    s.text(34, 318, "the descriptors of layer 2, built once by Group::new", size=11.5,
           anchor="start", weight="bold")
    s.text(34, 342, "NotEquals.top_down_absorbed[2]", size=10.5, anchor="start", mono=True)
    s.rect(34, 350, 320, 24, fill="cell", stroke="ink", rx=0)
    s.text(194, 362, "Fold { column 0, member 1, source 1, scope NONE }", size=9.5, mono=True)
    s.text(34, 390, "c2 is live, layer 1 is out of its scope: absorb column 1", size=10.5,
           anchor="start")
    s.text(500, 342, "AllDifferent.top_down_folded[2]", size=10.5, anchor="start", mono=True)
    s.rect(500, 350, 320, 24, fill="cell", stroke="ink", rx=0)
    s.text(660, 362, "Fold { column 0, member 0, source NONE, scope 0 }", size=9.5, mono=True)
    s.text(500, 390, "b is in c1's scope: update; source NONE, so read entry[0]", size=10.5,
           anchor="start")
    s.text(850, 356, "NONE = u32::MAX:", size=9.5, anchor="start", fill="muted")
    s.text(850, 370, "not stored there", size=9.5, anchor="start", fill="muted")
    # The algorithm.
    s.rect(20, 420, 960, 164, fill="panel", stroke="panel_line")
    s.text(34, 438, "Group::fold_parents, in the order of the code", size=11.5, anchor="start",
           weight="bold")
    steps = [
        "1. set_identity on the scratch column of every Fold of the layer (no allocation: the "
        "scratch row is reused).",
        "2. For each active parent edge, with parent = its row in top_down[l - 1]:",
        "   folded:   update(scratch[column], source == NONE ? entry[member] : "
        "parent[source], symbols[l - 1][scope · domain + value])",
        "   then for each distinct parent:  absorbed: absorb(scratch[column], parent[source])",
        "3. changed |= scratch[column] != row[column]; then swap them. The caller filters the "
        "node's edges and flags its children only if something changed.",
        "With a single active parent and ABSORB_COPIES, the absorbed columns are copied from "
        "the parent's row instead.",
    ]
    for i, line in enumerate(steps):
        s.text(34, 462 + i * 20, line, size=11, anchor="start", mono=line.startswith("   "),
               fill="muted" if i == 5 else "ink")
    s.save(HERE / "fold.svg")


# Figure 9: filtering the edges of a node ------------------------------------------------------

def figure_filter():
    s = Svg(1000, 520)
    s.title(20, 22, "filter(node (1,0)): each Filter pairs a parent property with a child "
            "property, or a constant")
    # Parent side.
    s.text(20, 52, "parent side: top-down at layer 1", size=11.5, anchor="start", weight="bold")
    s.text(20, 76, "NotEquals  top_down[1], row (1,0)", size=10, anchor="start", mono=True,
           fill="td")
    pn = s.cells(20, 86, ["{0}", "{0}"], w=54, h=24, size=10,
                 fills=["focus_fill", "td_fill"], strokes=["focus", "td"])
    s.text(pn[0] + 27, 120, "c0", size=9.5, mono=True, fill="muted")
    s.text(pn[1] + 27, 120, "c2", size=9.5, mono=True, fill="muted")
    s.text(20, 150, "AllDifferent  entry[0]", size=10, anchor="start", mono=True, fill="const")
    pa = s.cells(20, 160, ["∅ | ∅"], w=70, h=24, size=10, fills=["const_fill"],
                 strokes=["const"])
    s.text(20, 196, "c1 is not stored at layer 1", size=9.5, anchor="start", fill="muted")
    # Edges.
    s.text(380, 52, "child edges of (1,0)", size=11.5, anchor="start", weight="bold")
    edges = [("edges[1][0]", "b = 1 → (2,0)", False), ("edges[1][4]", "b = 2 → (2,0)", False),
             ("(earlier)", "b = 0 → (2,0)", True)]
    for k, (name, what, dead) in enumerate(edges):
        y = 66 + k * 32
        s.rect(380, y, 200, 26, fill="dead_fill" if dead else "cell",
               stroke="dead" if dead else "ink", dash=dead, rx=0)
        s.text(388, y + 13, name, size=9.5, anchor="start", mono=True, fill="muted")
        s.text(572, y + 13, what, size=10, anchor="end", mono=True,
               fill="dead" if dead else "ink")
    s.text(380, 176, "b = 0 was deactivated by this filter", size=10, anchor="start",
           fill="muted")
    s.text(380, 190, "during refine, then dropped by a compaction", size=10, anchor="start",
           fill="muted")
    # Child side.
    s.text(700, 52, "child side: bottom-up below", size=11.5, anchor="start", weight="bold")
    s.text(700, 76, "NotEquals  exit[0]", size=10, anchor="start", mono=True, fill="const")
    cn = s.cells(700, 86, ["∅"], w=54, h=24, size=10, fills=["const_fill"], strokes=["const"])
    s.text(700, 124, "c0 is not stored at layer 2", size=9.5, anchor="start", fill="muted")
    s.text(700, 150, "AllDifferent  bottom_up[2], row (2,0)", size=10, anchor="start",
           mono=True, fill="bu")
    ca = s.cells(700, 160, ["0 | 012", "∅ | 012"], w=70, h=24, size=10,
                 fills=["focus_fill", "bu_fill"], strokes=["focus", "bu"])
    s.text(700, 196, "c = 0 on all paths below (2,0)", size=9.5, anchor="start", fill="muted")
    # Every property is read for every edge: the arrows land on a bracket around the edges.
    s.path("M372,66 L366,66 L366,122 L372,122", stroke="ink", width=1.0)
    s.path("M588,66 L594,66 L594,122 L588,122", stroke="ink", width=1.0)
    s.curve(pn[0] + 54, 98, 365, 86, bend=0, stroke="focus", width=1.2)
    s.curve(pa[0] + 70, 172, 365, 104, bend=0, stroke="const", width=1.2)
    s.curve(cn[0] - 1, 98, 595, 86, bend=0, stroke="const", width=1.2)
    s.curve(ca[0] - 1, 172, 595, 104, bend=0, stroke="focus", width=1.2)
    # Descriptors and verdicts.
    s.rect(20, 222, 960, 128, fill="panel", stroke="panel_line")
    s.text(34, 240, "bottom_up_filters[1]: one Filter per member whose scope contains layer 1",
           size=11.5, anchor="start", weight="bold")
    s.text(34, 266, "NotEquals", size=10.5, anchor="start", mono=True)
    s.rect(130, 254, 380, 24, fill="cell", stroke="ink", rx=0)
    s.text(320, 266, "Filter { scope 0, member 0, top_down 0, bottom_up NONE }", size=9.5,
           mono=True)
    s.text(530, 266, "parent: row column 0; child: exit[0]", size=10.5, anchor="start")
    s.text(34, 300, "AllDifferent", size=10.5, anchor="start", mono=True)
    s.rect(130, 288, 380, 24, fill="cell", stroke="ink", rx=0)
    s.text(320, 300, "Filter { scope 0, member 0, top_down NONE, bottom_up 0 }", size=9.5,
           mono=True)
    s.text(530, 300, "parent: entry[0]; child: row column 0 at layer 2", size=10.5,
           anchor="start")
    s.text(34, 332, "top_down_filters[1] keeps only the Filters whose top_down column is "
           "stored (here the NotEquals one): update_top_down filters with the property it "
           "just refolded.", size=10.5, anchor="start", fill="muted")
    # Verdicts.
    s.text(20, 380, "is_assignment_invalid(parent, child, layer 1, symbol of b)", size=11.5,
           anchor="start", weight="bold", mono=True)
    header = ["edge", "NotEquals c0", "AllDifferent c1", "result"]
    rows = [["b = 1", "1 ∉ {0}: keep", "1 ∉ A = {0}: keep", "active"],
            ["b = 2", "2 ∉ {0}: keep", "2 ∉ A = {0}: keep", "active"],
            ["b = 0", "a is 0 on every path: invalid", "0 ∈ A = {0}: invalid", "deactivated"]]
    widths = [100, 220, 240, 140]
    y = 394
    x = 20
    for j, h in enumerate(header):
        s.rect(x, y, widths[j], 24, fill="panel", stroke="panel_line", rx=0)
        s.text(x + 8, y + 12, h, size=10.5, anchor="start", weight="bold")
        x += widths[j]
    for i, row in enumerate(rows):
        x = 20
        for j, cell in enumerate(row):
            dead = row[-1] == "deactivated"
            s.rect(x, y + 24 * (i + 1), widths[j], 24, fill="dead_fill" if dead else "cell",
                   stroke="panel_line", rx=0)
            s.text(x + 8, y + 24 * (i + 1) + 12, cell, size=10.5, anchor="start",
                   mono=j == 0)
            x += widths[j]
    s.text(730, 420, "A deactivated edge can leave a", size=10.5, anchor="start")
    s.text(730, 436, "node without children or parents:", size=10.5, anchor="start")
    s.text(730, 452, "remove_node deactivates it and", size=10.5, anchor="start")
    s.text(730, 468, "cascades to its neighbours.", size=10.5, anchor="start")
    s.save(HERE / "filter.svg")


# Figure 10: a split ---------------------------------------------------------------------------

def mini_graph(s, x, y, parent, targets, children_of_target, styles):
    """A fragment: one parent node, edges (value, target) to the nodes of a layer, and the
    children of those nodes in the next layer."""
    s.circle(x + 150, y, 8)
    s.text(x + 162, y - 8, parent, size=10, anchor="start", mono=True, fill="muted")
    tx = {}
    names = sorted({t for _, t in targets})
    for i, name in enumerate(names):
        tx[name] = x + 40 + i * (220 / max(1, len(names) - 1)) if len(names) > 1 else x + 150
    for k, (value, target) in enumerate(targets):
        same = [i for i, (_, t) in enumerate(targets) if t == target]
        bend = (same.index(k) - (len(same) - 1) / 2) * 60
        x2 = tx[target]
        mx = (x + 150 + x2) / 2 + bend
        s.path(f"M{x + 150},{y + 8} Q{mx:.1f},{y + 40} {x2:.1f},{y + 72}", stroke="ink",
               width=1.1, arrow=True)
        lx = (x + 150 + x2) / 2 + bend / 2
        s.rect(lx - 7, y + 32, 14, 16, fill="cell", stroke="cell")
        s.text(lx, y + 40, str(value), size=10.5, mono=True)
    for name, cx in tx.items():
        fill, stroke = styles.get(name, ("cell", "ink"))
        s.circle(cx, y + 80, 8, fill=fill, stroke=stroke)
        s.text(cx + 11, y + 72, name, size=10, anchor="start", mono=True,
               fill=stroke if stroke != "ink" else "muted")
        s.text(cx, y + 98, children_of_target.get(name, ""), size=9.5, mono=True,
               fill="muted")


def figure_split():
    s = Svg(1000, 560)
    s.title(20, 22, "split_node(node (2,1)): one node per class of parent edges, appended at "
            "the end of every vector")
    for panel, x0 in enumerate([20, 510]):
        s.rect(x0, 40, 470, 505, fill="panel", stroke="panel_line")
    s.text(34, 58, "before", size=12, anchor="start", weight="bold")
    s.text(524, 58, "after split_node (before the propagation)", size=12, anchor="start",
           weight="bold")
    s.text(34, 192, "c: 2,1,0 = the child edges of a node (values of c)", size=9.5,
           anchor="start", fill="muted")
    mini_graph(s, 34, 84, "(1,1)", [(2, "(2,1)"), (1, "(2,1)"), (0, "(2,1)")],
               {"(2,1)": "c: 2,1,0"}, {"(2,1)": ("focus_fill", "focus")})
    mini_graph(s, 524, 84, "(1,1)", [(2, "(2,1)"), (0, "(2,2)"), (1, "(2,3)")],
               {"(2,1)": "c: 2,1,0", "(2,2)": "c: 2,1,0", "(2,3)": "c: 2,1,0"},
               {"(2,1)": ("focus_fill", "focus"), "(2,2)": ("new_fill", "new"),
                "(2,3)": ("new_fill", "new")})
    # Classes.
    s.text(34, 216, "through_edge: what each parent edge brings to layer 2", size=11,
           anchor="start", weight="bold")
    for k, (v, ad) in enumerate([(2, "{2} | {2}"), (1, "{1} | {1}"), (0, "{0} | {0}")]):
        y = 232 + k * 24
        s.text(44, y + 10, f"b = {v}", size=10.5, anchor="start", mono=True)
        s.cells(100, y, ["{1,2}", ad], w=86, h=20, size=10)
    s.text(290, 242, "NotEquals: equal", size=10, anchor="start", fill="muted")
    s.text(290, 258, "AllDifferent: all differ", size=10, anchor="start", fill="muted")
    s.text(290, 274, "→ 3 classes", size=10, anchor="start", fill="muted")
    s.text(44, 316, "the hash of the scratch rows finds the class;", size=10.5, anchor="start")
    s.text(44, 332, "scratches_agree confirms it (no false merge).", size=10.5, anchor="start")
    # Vectors, before.
    def vectors(x0, after):
        y = 360
        s.text(x0 + 14, y, "nodes[2]", size=10.5, anchor="start", mono=True, weight="bold")
        labels = ["(2,0)", "(2,1)"] + (["(2,2)", "(2,3)"] if after else [])
        fills = ["cell", "focus_fill"] + ["new_fill"] * (2 if after else 0)
        strokes = ["ink", "focus"] + ["new"] * (2 if after else 0)
        s.cells(x0 + 100, y - 12, labels, w=52, h=24, size=10, fills=fills, strokes=strokes)
        y += 44
        s.text(x0 + 14, y, "edges[1]", size=10.5, anchor="start", mono=True, weight="bold")
        labels = ["0", "1:2", "2:1", "3:0", "4"] + (["5:0", "6:1"] if after else [])
        dashes = [False, False, after, after, False] + [False, False][: 2 if after else 0]
        fills = ["cell"] * 5 + ["new_fill"] * (2 if after else 0)
        fills = ["dead_fill" if d else f for d, f in zip(dashes, fills)]
        strokes = ["dead" if d else ("new" if f == "new_fill" else "ink")
                   for d, f in zip(dashes, fills)]
        s.cells(x0 + 100, y - 12, labels, w=46, h=24, size=10, fills=fills, strokes=strokes,
                dashes=dashes)
        s.text(x0 + 14, y + 16, "position:value of b", size=9, anchor="start", fill="muted")
        y += 44
        s.text(x0 + 14, y, "edges[2]", size=10.5, anchor="start", mono=True, weight="bold")
        labels = [str(i) for i in range(4)] + ([str(i) for i in range(4, 10)] if after else [])
        fills = ["cell"] * 4 + ["new_fill"] * (6 if after else 0)
        strokes = ["ink"] * 4 + ["new"] * (6 if after else 0)
        s.cells(x0 + 100, y - 12, labels, w=34, h=24, size=10, fills=fills, strokes=strokes)
        y += 44
        s.text(x0 + 14, y, "rows of layer 2", size=10.5, anchor="start", mono=True,
               weight="bold")
        labels = ["(2,0)", "(2,1)"] + (["id", "id"] if after else [])
        fills = ["td_fill", "focus_fill"] + ["new_fill"] * (2 if after else 0)
        strokes = ["td", "focus"] + ["new"] * (2 if after else 0)
        s.cells(x0 + 130, y - 12, labels, w=52, h=24, size=10, fills=fills, strokes=strokes)
        s.text(x0 + 14, y + 22, "(in each group, both directions)", size=9.5, anchor="start",
               fill="muted")
    vectors(20, False)
    vectors(510, True)
    notes = ["edges[1][1] (b = 2) stays: the first edge keeps the original node.",
             "b = 0 and b = 1 get new edges 5 and 6 to the new nodes; 2 and 3 are deactivated.",
             "Each new node gets a copy of the original's child edges (edges[2][4..10]).",
             "push_node appends an identity row per new node; the property flags are set,",
             "update_top_down refolds them and the filters remove c = b (AllDifferent).",
             "Then collapse, merge_layer and compact_around bring the layer back to width."]
    for i, line in enumerate(notes):
        s.text(524, 216 + i * 18, line, size=10.2, anchor="start")
    s.save(HERE / "split.svg")


# Figure 11: a merge ---------------------------------------------------------------------------

def figure_merge():
    s = Svg(1000, 510)
    s.title(20, 22, "merge_nodes(from u, into w): edges move, duplicates go, conflicts merge "
            "the children in turn")
    for x0 in (20, 510):
        s.rect(x0, 40, 470, 300, fill="panel", stroke="panel_line")
    s.text(34, 58, "before", size=12, anchor="start", weight="bold")
    s.text(524, 58, "after", size=12, anchor="start", weight="bold")

    def node(x, y, name, kind="cell"):
        fill, stroke = {"cell": ("cell", "ink"), "from": ("dead_fill", "dead"),
                        "into": ("focus_fill", "focus"), "new": ("new_fill", "new")}[kind]
        s.circle(x, y, 9, fill=fill, stroke=stroke, dash=kind == "from")
        s.text(x + 13, y - 9, name, size=11, anchor="start", mono=True,
               fill=stroke if kind != "cell" else "ink")

    def edge(x1, y1, x2, y2, value, kind="ink"):
        dead = kind == "dead"
        s.line(x1, y1 + 9, x2, y2 - 10, stroke=kind, width=1.6 if kind == "focus" else 1.1,
               arrow=True, dash=dead)
        mx, my = (x1 + x2) / 2, (y1 + y2) / 2
        s.rect(mx - 7, my - 8, 14, 16, fill="panel", stroke="panel")
        s.text(mx, my, str(value), size=10.5, mono=True, fill=kind if kind != "ink" else "ink")

    # Before.
    p, q, u, w, x, y, z = (130, 90), (370, 90), (130, 190), (370, 190), (130, 300), (290, 300), (430, 300)
    for a, b, v in [(p, u, 0), (q, w, 1), (u, x, 0), (u, y, 1), (w, x, 0), (w, z, 1)]:
        edge(*a, *b, v)
    node(*p, "p"); node(*q, "q"); node(*u, "u", "from"); node(*w, "w", "into")
    node(*x, "x"); node(*y, "y"); node(*z, "z")
    s.text(34, 190, "layer l", size=10, anchor="start", fill="muted")
    s.text(34, 300, "layer l+1", size=10, anchor="start", fill="muted")
    # After.
    o = 490
    P, Q, U, W, X, Y, Z = [(a + o, b) for a, b in (p, q, u, w, x, y, z)]
    edge(*P, *W, 0, "focus")
    edge(*Q, *W, 1)
    edge(*U, *X, 0, "dead")
    edge(*U, *Y, 1, "dead")
    edge(*W, *X, 0)
    edge(*W, *Z, 1)
    node(*P, "p"); node(*Q, "q"); node(*U, "u", "from"); node(*W, "w", "into")
    node(*X, "x"); node(*Y, "y", "from"); node(*Z, "z", "into")
    s.curve(Y[0] + 10, Y[1], Z[0] - 11, Z[1], bend=-30, stroke="focus", width=1.4, dash=True)
    s.text((Y[0] + Z[0]) / 2, Y[1] + 24, "merge y into z (worklist)", size=10, fill="focus")
    # Steps.
    steps = [
        ("1", "the parent edges of u are redirected: Edge::set_to(w), pushed on w's parent list"),
        ("2", "u's child edge of a value w lacks moves to w (set_from)"),
        ("3", "u's child edge to the child w already has for that value (u -0-> x): deactivated"),
        ("4", "u's child edge to another child for the value (u -1-> y vs w -1-> z): deactivated,"),
        ("", "and (y, z) goes on the worklist: the children are merged in turn, layer by layer"),
        ("5", "the rows of w join the rows of u, both directions (Group::merge_nodes uses"),
        ("", "Propagator::merge column by column); u is deactivated"),
        ("6", "absorbed[u] = w: a later entry naming u is followed to w. Returns the nodes that"),
        ("", "took over (w, z); repair_after_merges refolds around them before any filter"),
    ]
    y = 362
    for n, line in steps:
        if n:
            s.text(34, y, n, size=11, anchor="start", weight="bold", fill="focus")
        s.text(52, y, line, size=11, anchor="start")
        y += 16
    s.save(HERE / "merge.svg")


# Figure 12: which step touches which structure ------------------------------------------------

REFINE_STEPS = [
    # (step, function, [vectors, lists, flags, top_down, bottom_up, scratch]) with W, R or "".
    ("pick a node to split", "SelectHeuristic → is_splittable", ["", "R", "", "R", "", "W"]),
    ("split it", "split_node", ["W", "W", "W", "W", "W", "W"]),
    ("propagate down", "update_top_down", ["W", "W", "W", "W", "R", "W"]),
    ("propagate up", "update_bottom_up", ["W", "W", "W", "R", "W", "W"]),
    ("exact merge", "collapse → merge_nodes", ["W", "W", "", "W", "W", ""]),
    ("repair", "repair_after_merges", ["W", "W", "W", "W", "W", "W"]),
    ("lossy merge", "merge_layer → merge_nodes", ["W", "W", "", "W", "W", ""]),
    ("repair", "repair_after_merges", ["W", "W", "W", "W", "W", "W"]),
    ("compact the layer", "compact_around", ["W", "W", "", "W", "W", ""]),
    ("relaxed flags", "update_exactness", ["", "R", "W", "R", "", ""]),
    ("— once per sweep —", "", None),
    ("collect", "clean (on pressure)", ["W", "W", "", "W", "W", ""]),
    ("detect a cycle", "fingerprint", ["R", "R", "", "R", "R", ""]),
    ("— no split left, or a cycle —", "", None),
    ("recompute everything", "settle", ["W", "W", "W", "W", "W", "W"]),
    ("go on?", "new fingerprint, no lossy merge", ["R", "R", "", "R", "R", ""]),
]


def figure_refine():
    columns = ["node & edge\nvectors", "edge lists\n& counts", "flags", "top_down\nrows",
               "bottom_up\nrows", "scratch\nrows"]
    s = Svg(1000, 600)
    s.title(20, 22, "One sweep of refine, layer by layer: what each step reads (R) and "
            "writes (W)")
    x_cols = [560 + i * 72 for i in range(len(columns))]
    for x, name in zip(x_cols, columns):
        for k, part in enumerate(name.split("\n")):
            s.text(x, 52 + k * 13, part, size=10, fill="muted")
    y = 84
    for step, function, marks in REFINE_STEPS:
        if marks is None:
            s.text(20, y + 10, step, size=10.5, anchor="start", fill="muted", italic=True)
            y += 26
            continue
        s.rect(20, y, 940, 26, fill="panel", stroke="panel_line", rx=2)
        s.text(30, y + 13, step, size=11, anchor="start")
        s.text(220, y + 13, function, size=10.5, anchor="start", mono=True)
        for x, mark in zip(x_cols, marks):
            if mark == "W":
                s.rect(x - 14, y + 5, 28, 16, fill="ink", stroke="ink", rx=3)
                s.text(x, y + 13, "W", size=10, fill="#ffffff", weight="bold")
            elif mark == "R":
                s.rect(x - 14, y + 5, 28, 16, fill="cell", stroke="ink", rx=3)
                s.text(x, y + 13, "R", size=10)
        y += 30
    s.path(f"M16,{86} L8,{86} L8,{84 + 30 * 10 - 6} L16,{84 + 30 * 10 - 6}", stroke="line",
           width=1.2)
    s.text(20, y + 14, "The per-layer tables of the groups (live, scope, symbols, Fold, Filter) "
           "and of the compiler (full_pass, order_keys, locate) are read by every step and",
           size=10.5, anchor="start")
    s.text(20, y + 30, "written by none: Compiler::new builds them from the branching order, "
           "which never changes afterwards.", size=10.5, anchor="start")
    s.save(HERE / "refine.svg")


if __name__ == "__main__":
    figure_example()
    figure_ownership()
    figure_storage()
    figure_deactivation()
    figure_properties()
    figure_live()
    figure_rows()
    figure_fold()
    figure_filter()
    figure_split()
    figure_merge()
    figure_refine()
