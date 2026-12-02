"""Build a second desk with a different house style, to test that the loop learns rather than copies.

    env -u PYTHONPATH .venv/bin/python tools/make_desk.py --out desk_b

Only questions whose numbers the deterministic reader reproduces exactly (its reading of the public
desk matches the public answer) are kept: those are the items where the table was read correctly, so
the recomputed alternative reading is trustworthy. The answers are then replaced by a different
reading:
    change -> amount     growth -> total_pct     share -> rel_pct
    by how much -> pct   average -> sum          ratio -> inverse
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hw5  # noqa: E402

ALT = {"change": "amount", "growth": "total_pct", "share": "rel_pct",
       "by how much": "pct", "average": "sum", "ratio": "inverse"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="public_desk")
    parser.add_argument("--out", default="desk_b")
    args = parser.parse_args()

    src, out = Path(args.source), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    # The public desk's own reading, so we can tell a correctly-read table from a mis-read one.
    learn = json.loads((src / "learn.json").read_text(encoding="utf-8"))
    public_style, _ = hw5.fit_style(learn)

    kept = {}
    for split in ("learn", "check", "test"):
        items = json.loads((src / f"{split}.json").read_text(encoding="utf-8"))
        rebuilt, dropped = [], 0
        for item in items:
            parts = hw5.parse_question(item["question"])
            kind, alt = parts["kind"], ALT.get(parts["kind"])
            reading = public_style.get(kind or "")
            if not kind or not alt or not reading:
                dropped += 1
                continue
            rows, sentences = hw5._read_report(item["report"])
            check_value = hw5.solve(kind, reading, parts, rows, sentences)
            if check_value is None or not hw5.is_correct(check_value, item["answer"]):
                dropped += 1                      # the numbers were not read correctly: skip it
                continue
            value = hw5.solve(kind, alt, parts, rows, sentences)
            if value is None or hw5.is_correct(value, item["answer"]):
                dropped += 1                      # the alternative reading does not differ
                continue
            rebuilt.append({**item, "answer": round(value, 6)})
        kept[split] = {"items": len(rebuilt), "dropped": dropped}
        (out / f"{split}.json").write_text(json.dumps(rebuilt, indent=1), encoding="utf-8")
    (out / "desk.json").write_text(json.dumps(
        {"desk": "Second desk (different house style)", "files": kept}, indent=1), encoding="utf-8")
    print(f"wrote {out}: {kept}")


if __name__ == "__main__":
    main()
