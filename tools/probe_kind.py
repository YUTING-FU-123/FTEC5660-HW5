"""Why do the 'by how much' questions fail? Free probe: compare every candidate reading with the answer."""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import hw5  # noqa: E402

SPLIT = sys.argv[1] if len(sys.argv) > 1 else "test"
KIND = sys.argv[2] if len(sys.argv) > 2 else "by how much"

items = json.loads(Path(f"public_desk/{SPLIT}.json").read_text(encoding="utf-8"))
rows, sentences = None, None
for item in items:
    parts = hw5.parse_question(item["question"])
    if parts["kind"] != KIND:
        continue
    rows, sentences = hw5._read_report(item["report"])
    label, values = hw5._entity_values(rows, sentences, parts["entity"])
    got = {r: hw5.solve(KIND, r, parts, rows, sentences) for r in hw5.READINGS[KIND]}
    hits = {r: (v is not None and hw5.is_correct(v, item["answer"])) for r, v in got.items()}
    mark = "".join("1" if hits[r] else "0" for r in hw5.READINGS[KIND])
    vals = {r: (round(v, 3) if isinstance(v, float) else None) for r, v in got.items()}
    print(f"{item['id']} answer={item['answer']:<12} y={parts['y1']}->{parts['y2']} "
          f"num={'yes' if values else 'no '} hits={mark}  {vals}")
    print(f"    {item['question'][:100]}")
