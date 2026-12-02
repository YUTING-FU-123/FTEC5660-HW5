"""Score a set of instructions on a desk split with the real answer() (costs 1 call per question).

    env -u PYTHONPATH .venv/bin/python tools/eval_instructions.py --split test --rules
    env -u PYTHONPATH .venv/bin/python tools/eval_instructions.py --split test --instructions-file best_instructions.txt

--rules fits the house style on learn.json and appends the learned rules (and the machine-readable
style line) to INITIAL_INSTRUCTIONS, so the two paths can be compared on the same split.
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hw5  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--desk", default="public_desk")
    parser.add_argument("--split", default="test", choices=["learn", "check", "test"])
    parser.add_argument("--rules", action="store_true", help="append the learned house style")
    parser.add_argument("--instructions-file", default=None)
    parser.add_argument("-v", "--verbose", action="store_true")
    args = parser.parse_args()

    folder = Path(args.desk)
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    splits = {n: json.loads((folder / f"{n}.json").read_text(encoding="utf-8"))
              for n in ("learn", "check", "test")}

    if args.instructions_file:
        instructions = Path(args.instructions_file).read_text(encoding="utf-8")
    else:
        instructions = hw5.INITIAL_INSTRUCTIONS
        if args.rules:
            style, evidence = hw5.fit_style(splits["learn"])
            instructions = hw5.with_style_tag(
                instructions + "\n\n" + hw5.rules_text(style, evidence), style)

    hw5.load_env_file()
    llm, _ = hw5.make_llms(5 * len(splits[args.split]))
    accuracy, rows = hw5.score(llm, instructions, splits[args.split])

    wrong = Counter()
    for row in rows:
        if not row["correct"]:
            wrong[hw5.parse_question(row["question"])["kind"] or "?"] += 1
    calls = llm.calls()
    t_in, t_out = llm.tokens()
    print(f"desk {desk['desk']} | split {args.split} | {len(rows)} questions")
    print(f"accuracy {accuracy:.1f}%  ({sum(r['correct'] for r in rows)}/{len(rows)})")
    print(f"wrong by kind: {dict(wrong) or 'none'}")
    print(f"calls {calls} | tokens {t_in:,}/{t_out:,} | cost ~${(t_in * 0.15 + t_out * 0.6) / 1e6:.4f}")
    if args.verbose:
        for row in rows:
            if not row["correct"]:
                print(f"  {row['id']}: got {row['model_answer']} want {row['correct_answer']}"
                      f"  :: {row['question'][:90]}")


if __name__ == "__main__":
    main()
