"""Diagnose the house-style induction (no model calls): what did the loop learn, and how far does
the deterministic part get?

    env -u PYTHONPATH .venv/bin/python tools/style_fit.py [--desk public_desk] [-v]
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hw5  # noqa: E402


def load_desk(folder: Path) -> dict:
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--desk", default="public_desk")
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    desk = load_desk(Path(args.desk))
    print(f"desk: {desk['desk']}\n")
    style, evidence = hw5.fit_style(desk["learn"])
    print("learned style:")
    for kind, reading in style.items():
        stats = evidence[kind]
        options = ", ".join(f"{k}={v[0]}/{v[1]}" for k, v in stats["options"].items())
        print(f"  {kind:12} -> {reading:14} hit {stats['matched']}/{stats['of']}"
              f"  runner-up {stats['runner_up_hit_rate']:.2f}   [{options}]")
    print("\nrules the analyst gets:")
    print(hw5.rules_text(style, evidence))

    print("\ndeterministic-only accuracy (the floor the LLM loop starts from):")
    for split in ("learn", "check", "test"):
        items = desk[split]
        hits, covered, kinds = 0, 0, Counter()
        misses = []
        for item in items:
            value = hw5.solve_with_style(style, item)
            parts = hw5.parse_question(item["question"])
            if value is None:
                misses.append((item["id"], parts["kind"], "no numbers"))
                continue
            covered += 1
            if hw5.is_correct(value, item["answer"]):
                hits += 1
            else:
                kinds[parts["kind"]] += 1
                misses.append((item["id"], parts["kind"],
                               f"got {value:.2f} want {item['answer']}"))
        print(f"  {split:6} {hits:3}/{len(items):3} = {100 * hits / len(items):5.1f}%"
              f"   (numbered {covered}/{len(items)}, wrong {dict(kinds)})")
        if args.verbose:
            for mid, kind, why in misses:
                print(f"      {mid} {kind}: {why}")


if __name__ == "__main__":
    main()
