"""Draw the check-score-per-round chart from history.csv (pure Python, no plotting dependency).

    env -u PYTHONPATH .venv/bin/python tools/make_chart.py

Reads history.csv (the public desk run, as committed) and tools/history_second_desk.csv (the second
desk, whose style is the opposite of Harbour's), and writes docs/score_by_round.svg. The two baselines
come from tools/eval_instructions.py with INITIAL_INSTRUCTIONS only:

    python tools/eval_instructions.py --split test                      -> 55.0%  (public test)
    python tools/eval_instructions.py --desk desk_b --split check        -> 49.1%  (second desk check)
"""
from __future__ import annotations

import csv
from pathlib import Path

W, H = 760, 380
LEFT, RIGHT, TOP, BOTTOM = 70, 30, 40, 60
PLOT_W, PLOT_H = W - LEFT - RIGHT, H - TOP - BOTTOM

SERIES = [
    ("Public desk (Harbour)", "history.csv", 55.0, 100.0),
    ("Second desk (opposite style)", "tools/history_second_desk.csv", 49.1, 100.0),
]
COLOURS = ["#1f6feb", "#d2691e"]


def points(path: str) -> list[tuple[str, float]]:
    """[(label, check_score)] starting with the plain-instruction baseline, then every round."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    out = [("plain", 0.0)]
    for row in rows:
        score = row.get("check_score") or ""
        if not score:
            continue
        out.append((f"round {row.get('round')}", float(score)))
    return out


def main() -> None:
    data = []
    for name, path, baseline, test_score in SERIES:
        series = points(path)
        series[0] = ("plain", baseline)
        data.append((name, series, test_score))

    labels = ["plain"] + sorted({label for _, series, _ in data for label, _ in series[1:]},
                                key=lambda s: int(s.split()[-1])) + ["test"]
    pad = 34                                          # keep the first point clear of the y-axis labels
    x_step = (PLOT_W - pad) / max(len(labels) - 1, 1)
    y = lambda value: TOP + PLOT_H * (1 - value / 100.0)          # noqa: E731
    x = lambda index: LEFT + pad + index * x_step                  # noqa: E731

    parts = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
             f'viewBox="0 0 {W} {H}" font-family="-apple-system, Segoe UI, Helvetica, Arial">',
             f'<rect width="{W}" height="{H}" fill="#ffffff"/>',
             f'<text x="{LEFT}" y="24" font-size="15" font-weight="600" fill="#111">'
             f'Check score by round, and the score on test.json (same code, same model)</text>']
    for value in (20, 40, 60, 80, 100):
        parts.append(f'<line x1="{LEFT}" y1="{y(value):.1f}" x2="{LEFT + PLOT_W}" y2="{y(value):.1f}" '
                     f'stroke="#e6e6e6"/>')
        parts.append(f'<text x="{LEFT - 10}" y="{y(value) + 4:.1f}" font-size="11" fill="#666" '
                     f'text-anchor="end">{value}</text>')
    test_index = labels.index("test")
    parts.append(f'<line x1="{x(test_index) - 26:.1f}" y1="{TOP}" x2="{x(test_index) - 26:.1f}" '
                 f'y2="{TOP + PLOT_H}" stroke="#d0d0d0" stroke-dasharray="4 4"/>')
    for index, label in enumerate(labels):
        parts.append(f'<text x="{x(index):.1f}" y="{H - BOTTOM + 22}" font-size="11" fill="#444" '
                     f'text-anchor="middle">{label}</text>')
    parts.append(f'<text x="{LEFT - 46}" y="{TOP + PLOT_H / 2:.0f}" font-size="11" fill="#666" '
                 f'transform="rotate(-90 {LEFT - 46} {TOP + PLOT_H / 2:.0f})" text-anchor="middle">'
                 f'accuracy on check.json (%)</text>')

    for (name, series, test_score), colour in zip(data, COLOURS):
        coords = []
        for label, value in series:
            index = labels.index(label)
            coords.append((x(index), y(value), value))
        path = " ".join(f"{px:.1f},{py:.1f}" for px, py, _ in coords)
        parts.append(f'<polyline points="{path}" fill="none" stroke="{colour}" stroke-width="2.2"/>')
        for index, (px, py, value) in enumerate(coords):
            parts.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="4" fill="{colour}"/>')
            anchor = "start" if index == 0 else "middle"
            dx = 8 if index == 0 else 0
            parts.append(f'<text x="{px + dx:.1f}" y="{py - 10:.1f}" font-size="11" fill="{colour}" '
                         f'text-anchor="{anchor}">{value:.1f}</text>')
        # the test score: a separate marker on the right, not joined to the check curve
        tx, ty = x(labels.index("test")), y(test_score)
        parts.append(f'<circle cx="{tx:.1f}" cy="{ty:.1f}" r="5" fill="#ffffff" stroke="{colour}" '
                     f'stroke-width="2.4"/>')
        parts.append(f'<text x="{tx:.1f}" y="{ty - 12:.1f}" font-size="11" fill="{colour}" '
                     f'text-anchor="middle">{test_score:.1f}</text>')

    for index, (name, series, test_score) in enumerate(data):
        cx = LEFT + 8 + index * 250
        parts.append(f'<circle cx="{cx}" cy="{H - 18}" r="4" fill="{COLOURS[index]}"/>')
        parts.append(f'<text x="{cx + 10}" y="{H - 14}" font-size="11" fill="#333">{name}</text>')
    parts.append(f'<text x="{LEFT + PLOT_W}" y="{H - 14}" font-size="10" fill="#888" '
                 f'text-anchor="end">hollow marker = test score after the loop</text>')
    parts.append("</svg>")

    out = Path("docs/score_by_round.svg")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(parts), encoding="utf-8")
    print(f"wrote {out}")
    for name, series, test_score in data:
        print(f"  {name}: {series} -> test {test_score}")


if __name__ == "__main__":
    main()
