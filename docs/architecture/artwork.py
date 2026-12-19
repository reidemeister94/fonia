"""Draw the architecture documentation plates from LikeC4's computed model, without a browser."""

import json
import sys
from html import escape
from pathlib import Path
from textwrap import wrap

from resvg_py import svg_to_bytes

INK, GRAY, LINE, PAPER = "#142B40", "#486176", "#D1DFE7", "#F5F8FA"
TEAL, BLUE, PURPLE, ORANGE = "#00796E", "#205FBD", "#7054BB", "#BD4F2C"
WIDTH = 1500

ICONS = {
    "user": "M12 12a4 4 0 1 0 0-8 4 4 0 0 0 0 8z M4 21a8 8 0 0 1 16 0",
    "mic": "M12 3a3 3 0 0 0-3 3v6a3 3 0 0 0 6 0V6a3 3 0 0 0-3-3z M19 10v2a7 7 0 0 1-14 0v-2 M12 19v3 M8 22h8",
    "file": "M6 2h8l5 5v15H6z M14 2v5h5 M9 13h6 M9 17h4",
    "wave": "M2 12h2 M6 8v8 M10 4v16 M14 7v10 M18 9v6 M22 12h-1",
    "terminal": "M3 5h18v14H3z M7 10l3 2.5L7 15 M12 15h5",
    "server": "M3 4h18v6H3z M3 14h18v6H3z M7 7h.2 M7 17h.2 M11 7h6 M11 17h6",
    "cpu": "M5 5h14v14H5z M9 9h6v6H9z M9 2v3m6-3v3M9 19v3m6-3v3M2 9h3m-3 6h3M19 9h3m-3 6h3",
    "bolt": "M13 2L4 14h7l-1 8 9-12h-7l1-8z",
    "cloud": "M7 19a5 5 0 1 1-1-10 7 7 0 0 1 14 2 4 4 0 0 1-1 8H7z",
    "sliders": "M3 7h4m4 0h10M3 17h10m4 0h4M7 5h4v4H7zM13 15h4v4h-4z",
    "pulse": "M2 12h5l3-9 4 18 3-9h5",
    "text": "M4 6h16 M4 12h12 M4 18h14",
    "table": "M3 4h18v16H3zM3 9h18M3 14h18M9 9v11",
    "nodes": "M9 3h6v5H9zM3 16h6v5H3zM15 16h6v5h-6zM12 8v4M6 16v-4h12v4",
}

SYMBOLS = {
    word: icon_name
    for icon_name, words in {
        "user": "user",
        "mic": "microphone live",
        "file": "audio_files outputs markdown",
        "wave": "fonia audio splitter",
        "terminal": "cli",
        "server": "daemon launchd",
        "cpu": "mlx_gpu backend mlx_engine encoder decoder",
        "bolt": "live_decode",
        "cloud": "hf_hub",
        "sliders": "ffmpeg",
        "pulse": "profiling bench",
        "text": "detokenizer",
    }.items()
    for word in words.split()
}

STYLES = {
    "audio": ("Audio / PCM", ORANGE, "none"),
    "ipc": ("IPC / GPU", BLUE, "8 5"),
    "control": ("Control / Lifecycle", GRAY, "4 5"),
    "data": ("Data / Metrics", TEAL, "8 5"),
    "contract": ("Contract / Schema", PURPLE, "none"),
}

COLOR_TO_STYLE = {
    "stream": "audio",
    "service": "ipc",
    "slate": "control",
    "process": "data",
    "persistence": "contract",
}


def text(x, y, value, size=20, color=INK, bold=False, mono=False, align="start", spacing=0):
    family = (
        "Menlo,DejaVu Sans Mono,monospace"
        if mono
        else "Helvetica Neue,Arial,Liberation Sans,sans-serif"
    )
    weight = 700 if bold else 400
    return (
        f'<text x="{x}" y="{y}" text-anchor="{align}" font-family="{family}" '
        f'font-size="{size}" fill="{color}" font-weight="{weight}" '
        f'letter-spacing="{spacing}">{escape(value)}</text>'
    )


def rect(x, y, w, h, fill, r=0, border="none"):
    return (
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{r}" '
        f'fill="{fill}" stroke="{border}" stroke-width="1.5"/>'
    )


def icon(x, y, symbol, color, size=30):
    return (
        f'<path transform="translate({x} {y}) scale({size / 24})" d="{ICONS[symbol]}" '
        f'fill="none" stroke="{color}" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"/>'
    )


def plate(view, number, section, content, height, legend):
    h = height + 72
    title = view["title"]
    desc = view["description"]["txt"]
    desc_fs = min(22, max(16, int(1388 / (0.52 * max(1, len(desc))))))
    result = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{WIDTH}" height="{h}" viewBox="0 0 {WIDTH} {h}">',
        f"<title>{escape(title)}</title><desc>{escape(desc)}</desc>",
        (
            f'<defs><pattern id="dots-{number}" width="22" height="22" patternUnits="userSpaceOnUse">'
            '<circle cx="1" cy="1" r="1" fill="#DCE5EB"/></pattern></defs>'
        ),
        rect(0, 0, WIDTH, h, "white"),
        rect(0, 182, WIDTH, height - 182, PAPER),
        rect(0, 182, WIDTH, height - 182, f"url(#dots-{number})"),
        rect(55, 37, 6, 16, TEAL, 3),
        rect(65, 29, 6, 30, INK, 3),
        rect(75, 33, 6, 22, ORANGE, 3),
        rect(85, 39, 6, 12, TEAL, 3),
        text(105, 51, "FONIA", 16, INK, True, True, spacing=1.6),
        text(
            1445,
            51,
            f"{section.upper()}   /   {number:02}",
            17,
            TEAL,
            True,
            True,
            "end",
            1.3,
        ),
        text(54, 112, title, 46, INK, True, spacing=-1.3),
        text(56, 154, desc, desc_fs, GRAY),
        content,
    ]
    x = 56
    for label, color, dash in legend:
        result.append(
            f'<path d="M{x} {h - 35}h43" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}"/>'
        )
        result.append(text(x + 56, h - 29, label, 18, GRAY))
        x += 103 + len(label) * 10
    result.append(text(1444, h - 29, view["id"], 16, GRAY, False, True, "end"))
    return "".join(result) + "</svg>"


def node(n, x, y, w, h, accent=False):
    key = n["id"].split(".")[-1]
    color = {
        "store": PURPLE,
        "component": TEAL,
        "container": BLUE,
        "system": INK,
        "actor": INK,
    }.get(n["kind"], GRAY)
    title = n["title"]
    fg, sub, ink = ("white", "#D4E4F0", "#62F0D8") if accent else (INK, GRAY, color)
    out = [
        rect(x, y + 5, w, h, "#DFE7EC", 17),
        rect(x, y, w, h, INK if accent else "white", 17, INK if accent else LINE),
        rect(x + 20, y + 20, 48, 48, ink + "18", 13),
        icon(x + 30, y + 30, SYMBOLS.get(key, "nodes"), ink, 28),
    ]
    fs = min(25, max(18, int((w - 105) / (0.55 * max(1, len(title))))))
    out.append(text(x + 83, y + 52, title, fs, fg, True, spacing=-0.5))
    for i, line in enumerate(
        wrap(
            n["description"]["txt"],
            width=int((w - 46) / 10.6),
            break_long_words=False,
            break_on_hyphens=False,
        )
    ):
        out.append(text(x + 23, y + 99 + 25 * i, line, 19, sub))
    return "".join(out)


def connector(points, color, dash="none"):
    """Round the corners of a horizontal/vertical path, leaving both ports straight."""

    def toward(p, q, d):
        return tuple(a + max(-d, min(d, b - a)) for a, b in zip(p, q, strict=True))

    path = f"M{points[0][0]} {points[0][1]}"
    for a, b, c in zip(points, points[1:], points[2:], strict=False):
        x1, y1 = toward(b, a, 16)
        x2, y2 = toward(b, c, 16)
        path += f" L{x1} {y1} Q{b[0]} {b[1]} {x2} {y2}"
    x, y = points[-1]
    dx, dy = toward((0, 0), (x - points[-2][0], y - points[-2][1]), 1)
    path += f" L{x - 8 * dx} {y - 8 * dy}"
    return (
        f'<path d="{path}" fill="none" stroke="{color}" stroke-width="3" stroke-dasharray="{dash}"/>'
        f'<circle cx="{points[0][0]}" cy="{points[0][1]}" r="4.5" fill="{color}"/>'
        f'<path d="M{x} {y}l{-13 * dx + 7 * dy} {-13 * dy - 7 * dx}l{-14 * dy} {14 * dx}z" fill="{color}"/>'
    )


def route(a, b, w, h):
    x, y = a
    u, v = b
    dx = 1 if u > x else -1
    dy = 1 if v > y else -1
    if y == v and abs(x - u) < 650:
        return [(x + dx * w // 2, y), (u - dx * w // 2, v)]
    if x == u:
        return [(x, y + dy * h // 2), (u, v - dy * h // 2)]
    if y == v:
        mid = y + h // 2 + 73
        return [(x, y + h // 2), (x, mid), (u, mid), (u, y + h // 2)]
    mid = (y + v) // 2
    return [
        (x + dx * 104, y + dy * h // 2),
        (x + dx * 104, mid),
        (u - dx * 104, mid),
        (u - dx * 104, v - dy * h // 2),
    ]


def edge_label(points, label, color):
    a, b = points[:2] if len(points) == 2 else points[1:3]
    x, y = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    if a[0] == b[0]:
        pad_w = max(12, len(label) * 10 + 14)
        return rect(x - pad_w / 2, y - 15, pad_w, 30, PAPER, 4) + text(
            x, y + 6, label, 17, color, True, align="middle"
        )
    lines = wrap(label, max(12, int(abs(a[0] - b[0]) / 10.7)), break_long_words=False)
    return "".join(
        text(x, y - 13 - (len(lines) - i - 1) * 21, t, 17, color, True, align="middle")
        for i, t in enumerate(lines)
    )


def field(n, x, y, w, h, accent):
    color = PURPLE if n["kind"] == "entity" else TEAL
    title = n["title"]
    out = [
        rect(x, y + 5, w, h, "#DFE7EC", 15),
        rect(x, y, w, h, "white", 15, LINE),
        rect(x, y, w, 54, INK if accent else color, 15),
        rect(x, y + 28, w, 26, INK if accent else color),
        icon(x + 17, y + 14, "table", "white", 25),
        text(
            x + 54,
            y + 35,
            title,
            min(21, max(15, int((w - 64) / (0.61 * max(1, len(title)))))),
            "white",
            True,
            True,
        ),
    ]
    lines = []
    if n.get("technology"):
        lines.append(n["technology"])
    lines.extend(
        line.strip(" ·") for line in wrap(n["description"]["txt"], 29, break_long_words=False)
    )
    for i, line in enumerate(lines):
        out.append(
            text(
                x + 19,
                y + 84 + i * 26,
                line,
                16,
                color if i == 0 else GRAY,
                i == 0,
                True,
            )
        )
    return "".join(out)


def grid_view(v, focus, layout):
    rows = [r.split() for r in layout.split(" / ")]
    cols = len(rows[0])
    w = 348
    if v["id"] == "data_model":
        h = 196
    elif v["id"] == "mlx_engine":
        h = 176
    else:
        h = 166
    row_step = h + 116
    gap = (WIDTH - 110 - w) // max(1, cols - 1)
    top_center = 248 + h // 2
    pos = {
        name: (55 + w // 2 + i * gap, top_center + row_step * j)
        for j, row in enumerate(rows)
        for i, name in enumerate(row)
        if name != "."
    }
    nodes = {n["id"].split(".")[-1]: n for n in v["nodes"] if not n["children"]}
    if pos.keys() != nodes.keys() or focus not in nodes:
        raise ValueError(f"Check layout and focus for {v['id']}: {pos.keys() ^ nodes.keys()}")
    out = []
    for name, (x, y) in pos.items():
        n = nodes[name]
        draw = field if n["kind"] in ("entity", "snapshot") else node
        out.append(draw(n, x - w // 2, y - h // 2, w, h, name == focus))
    kinds = set()
    bottom = max(y for _, y in pos.values()) + h // 2
    for e in v["edges"]:
        a, b = [e[k].split(".")[-1] for k in ("source", "target")]
        k = e.get("kind") or COLOR_TO_STYLE.get(e.get("color", ""), "ipc")
        kinds.add(k)
        _, color, dash = STYLES[k]
        points = route(pos[a], pos[b], w, h)
        bottom = max(bottom, max(y for _, y in points))
        out.append(connector(points, color, dash))
        out.append(edge_label(points, e["label"], color))
    return (
        "".join(out),
        bottom + 68,
        [value for k, value in STYLES.items() if k in kinds],
    )


def steps(flow, edges, group=None):
    for item in flow:
        if isinstance(item, str):
            yield group, edges[item]
        else:
            yield from steps(item["flow"], edges, item)


def sequence(v):
    nodes = v["nodes"]
    count = len(nodes)
    if count <= 5:
        first_x, span, col_w = 720, 620, 148
    else:
        first_x, span, col_w = 696, 676, min(132, 676 // max(1, count - 1) - 10)
    half_w = col_w // 2
    columns = {n["id"]: first_x + i * span // max(1, count - 1) for i, n in enumerate(nodes)}
    label_budget = (first_x - half_w) - 148
    out = [text(60, 269, "STEP", 17, GRAY, True, True, spacing=2)]
    for n in nodes:
        x = columns[n["id"]]
        title_fs = min(16, max(10, int((col_w - 22) / (0.60 * max(1, len(n["title"]))))))
        out.extend(
            [
                rect(x - half_w, 214, col_w, 79, INK, 13),
                icon(
                    x - 13,
                    224,
                    SYMBOLS.get(n["id"].split(".")[-1], "nodes"),
                    "#69E6D7",
                    26,
                ),
                text(x, 276, n["title"], title_fs, "white", True, align="middle"),
            ]
        )
    all_steps = list(steps(v["flow"], {e["id"]: e for e in v["edges"]}))
    lbl_fs = min(
        [20] + [max(14, int(label_budget / (0.52 * max(1, len(e["label"]))))) for _, e in all_steps]
    )
    y = 313
    prev = None
    for i, (group, e) in enumerate(all_steps, 1):
        if group and group != prev:
            kind = {
                "opt": "IF",
                "alt-when": "IF",
                "alt-else": "ELSE",
                "loop": "LOOP",
            }[group["_type"]]
            out.extend(
                [
                    rect(55, y, 1390, 40, "#DBEEEB", 8),
                    text(78, y + 26, kind, 16, TEAL, True, True, spacing=1),
                    text(178, y + 27, group["title"], 19, INK, True),
                ]
            )
            y += 40
        prev = group
        out.append(rect(55, y, 1390, 60, "white" if i % 2 else "#F0F5F9", 7))
        if group:
            out.append(rect(55, y, 5, 60, TEAL, 2))
        for x in columns.values():
            out.append(
                f'<path d="M{x} {y}v60" stroke="#C0CED9" stroke-dasharray="4 4" stroke-width="2"/>'
            )
        a, b = columns[e["source"]], columns[e["target"]]
        cy = y + 30
        points = (
            [(a, cy), (b, cy)]
            if a != b
            else [(a, cy - 12), (a + 52, cy - 12), (a + 52, cy + 12), (a, cy + 12)]
        )
        if e.get("color") == "service":
            back = False
        elif e.get("color") == "process":
            back = True
        else:
            back = e.get("dir") == "back"
        color = TEAL if back else BLUE
        out.extend(
            [
                text(79, y + 36, f"{i:02}", 17, color, True, True),
                text(132, y + 37, e["label"], lbl_fs, INK),
                connector(points, color, "8 5" if back else "none"),
            ]
        )
        y += 60
    return (
        "".join(out),
        y + 34,
        [("Step", BLUE, "none"), ("Response", TEAL, "8 5")],
    )


def mobile_list(view):
    """Keep the same connections readable below the overview on narrow screens."""
    labels = {n["id"]: n["title"] for n in view["nodes"]}
    items = []
    if "flow" in view:
        for group, e in steps(view["flow"], {e["id"]: e for e in view["edges"]}):
            condition = f"{group['title']} · " if group else ""
            items.append(
                (
                    labels[e["source"]] + " → " + labels[e["target"]],
                    condition + e["label"],
                )
            )
    elif view["edges"]:
        for e in view["edges"]:
            items.append((labels[e["source"]] + " → " + labels[e["target"]], e["label"]))
    tag = "ol" if "flow" in view else "ul"
    rows = "".join(f"<li><strong>{escape(a)}</strong>{escape(b)}</li>" for a, b in items)
    return f"<aside><p>{escape(view['description']['txt'])}</p><{tag}>{rows}</{tag}></aside>"


def main(folder):
    views = json.loads((folder / "model.json").read_text())["views"]
    layouts = json.loads(Path("layouts.json").read_text())
    if views.keys() != layouts.keys():
        raise ValueError(f"Update layouts.json for {views.keys() ^ layouts.keys()}")
    sections = []
    (folder / "img").mkdir()
    for i, (name, (chapter, focus, layout)) in enumerate(layouts.items(), 1):
        v = views[name]
        if layout:
            body = grid_view(v, focus, layout)
        elif "flow" in v:
            body = sequence(v)
        else:
            raise ValueError(f"Unsupported view type for {name}")
        svg = plate(v, i, chapter, *body)
        sections.append(
            f'<section id="{name}" data-group="{escape(chapter)}">{svg}{mobile_list(v)}</section>'
        )
        (folder / "img" / f"{name}.png").write_bytes(svg_to_bytes(svg_string=svg, width=2100))
    template = Path("viewer.html").read_text()
    (folder / "architecture.html").write_text(
        template.replace("<!-- diagrams -->", "\n".join(sections))
    )


if __name__ == "__main__":
    main(Path(sys.argv[1]))
