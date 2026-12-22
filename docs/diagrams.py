"""Draws docs/how-it-learns.svg and docs/exp/age.svg (plain SVG, no dependencies). The PNGs are browser screenshots of them at 2x.
    python3 docs/diagrams.py"""
from pathlib import Path

HERE = Path(__file__).parent
INK, SOFT, LINE, BLUE, GREEN, PINK = "#16222b", "#5f6b73", "#8b979f", "#257de0", "#18794a", "#d6127e"
TINT = {BLUE: "#eaf3fd", GREEN: "#e8f5ee", PINK: "#fdebf4", INK: "#ffffff"}


def text(x, y, s, size=18, color=INK, weight=400, anchor="middle"):
    return f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" font-weight="{weight}" text-anchor="{anchor}">{s}</text>'


def box(x, y, w, h, title, sub="", color=INK):
    mid = x + w / 2
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="14" fill="{TINT[color]}" stroke="{color}" stroke-width="2"/>'
            + text(mid, y + h / 2 + (-5 if sub else 7), title, 20, INK, 650) + (text(mid, y + h / 2 + 21, sub, 16, SOFT) if sub else ""))


def arrow(path, color=LINE, width=2.5):
    return f'<path d="{path}" fill="none" stroke="{color}" stroke-width="{width}" stroke-linejoin="round" marker-end="url(#{color[1:]})"/>'


def svg(name, w, h, parts):
    heads = "".join(f'<marker id="{c[1:]}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="6" markerHeight="6" orient="auto">'
                    f'<path d="M0 0 10 5 0 10z" fill="{c}"/></marker>' for c in (LINE, GREEN, PINK, BLUE))
    (HERE / name).write_text(f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}" '
                             f'font-family="Inter, -apple-system, Segoe UI, Helvetica, Arial, sans-serif"><defs>{heads}</defs>'
                             f'<rect width="{w}" height="{h}" rx="18" fill="#ffffff"/>' + "\n".join(parts) + "</svg>\n")


def how_it_learns():
    y, bw, xs = 215, 220, (40, 330, 620, 910)
    p = [box(xs[0], y, bw, 90, "Question", "“How many rising stars?”"), box(xs[1], y, bw, 90, "Find similar cases", "2 from memory"),
         box(xs[2], y, bw, 90, "Model generates SQL", "using those cases"), box(xs[3], y, bw, 90, "Check the count", "right = 1, wrong = 0")]
    p += [arrow(f"M{x + bw + 6} {y + 45}H{x + 284}") for x in xs[:3]]
    p += [box(xs[1], 50, bw, 90, "Memory", "keeps the case + feedback", GREEN), box(xs[2], 380, bw, 90, "Training", "rewards right answers", PINK),
          arrow("M1020 209V109Q1020 95 1006 95H558", GREEN, 3), arrow("M440 146V207", GREEN, 3),
          arrow("M1020 311V411Q1020 425 1006 425H848", PINK, 3), arrow("M730 374V313", PINK, 3),
          text(40, 88, "Loop 1", 24, GREEN, 750, "start"), text(40, 114, "learn what to show", 18, SOFT, 400, "start"),
          text(330, 418, "Loop 2", 24, PINK, 750, "start"), text(330, 444, "learn how to answer", 18, SOFT, 400, "start")]
    svg("how-it-learns.svg", 1170, 520, p)


def age():
    p, w, h = [], 150, 58
    lane = lambda y, s: text(40, y, s, 18, INK, 600, "start")
    cell = lambda x, y, s, c, w=w: f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="10" fill="{TINT[c]}" stroke="{c}" stroke-width="2"/>' + text(x + w / 2, y + 35, s, 18, INK, 600)
    p += [text(40, 48, "Synchronous", 24, BLUE, 750, "start"), text(204, 48, "each version learns from its own samples", 18, SOFT, 400, "start"), lane(107, "One GPU")]
    for i in range(3):
        x = 160 + i * 330
        p += [cell(x, 72, f"v{i + 1} generates", BLUE, 140), cell(x + 165, 72, f"v{i + 1} trains", PINK, 140), arrow(f"M{x + 142} 101H{x + 162}", LINE, 2)]
    p += [f'<path d="M40 172H1130" stroke="#e3e8eb" stroke-width="2"/>',
          text(40, 218, "Asynchronous", 24, PINK, 750, "start"), text(218, 218, "generation and training run at once, so samples come from older weights", 18, SOFT, 400, "start"),
          lane(277, "GPU 1"), lane(407, "GPU 2")]
    for i in range(5):
        x = 160 + i * 195
        p += [cell(x, 242, f"v{i + 1} generates", BLUE)]
        if i >= 2:
            p += [cell(x, 372, f"v{i + 1} trains", PINK), arrow(f"M{x - 390 + w / 2} 304C{x - 390 + w / 2} 345 {x + w / 2} 325 {x + w / 2} 366", PINK, 2.5)]
    p += [text(335, 402, "v3 trains on samples of v1:", 17, SOFT), text(335, 426, "sample age = 2", 20, PINK, 700)]
    svg("exp/age.svg", 1170, 470, p)


how_it_learns()
age()
