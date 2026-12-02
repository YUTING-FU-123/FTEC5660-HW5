#!/usr/bin/env python3
"""FTEC5660 HW5 starter: a self-improving analyst for an equity research desk.

How this file works
-------------------
Step 1. You run:  python3 hw5.py --desk public_desk
Step 2. The provided code loads the desk's three files:
          learn.json  last quarter's questions WITH the desk's answers
          check.json  more answered questions, to test a new version
          test.json   new questions (used only at the end, to score you)
Step 3. improve() (YOUR CODE) starts from INITIAL_INSTRUCTIONS, finds the
        analyst's mistakes on learn.json, asks an LLM to rewrite the
        instructions, keeps a new version only if it is better, and repeats.
Step 4. The provided code answers test.json with your best instructions,
        writes best_instructions.txt, history.csv and results.csv, and
        prints your score.

You write the part marked ### YOUR CODE HERE. You may also change
INITIAL_INSTRUCTIONS and answer(). Everything below the line
"Everything below is provided" is ready to use: read it to see what the
helpers do.

Grading: we run YOUR improve() on a DIFFERENT desk whose house style is not
the same as this desk's. Rules you copy from this desk's answers will not
help there: only a loop that really learns will.
"""

from __future__ import annotations

import argparse
import ast
import csv
import json
import operator
import os
import random
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

MODEL_NAME = "deepseek-v4-flash"
MAX_ROUNDS = 5      # improve() may rewrite the instructions at most this often
MAX_CALLS = 1500    # model calls improve() may make (about US$0.40)
WORKERS = 16        # questions answered at the same time

# The analyst's first instructions. You may change them, but remember: we
# grade on another desk, so do not write this desk's house style here.
INITIAL_INSTRUCTIONS = (
    "You are an analyst at an equity research desk. You answer questions "
    "about a company's annual report. Use the table and the text."
)

# =============================================================================
# Helpers: read the question, read the report, and learn the desk's reading of
# each question kind from the answered questions. No model calls, no files.
# =============================================================================

YEAR_RE = re.compile(r"(?:19|20)\d{2}")
NUMBER_RE = re.compile(r"\(?-?[\d,]+(?:\.\d+)?\)?")

# Every way a kind of question can be read. The loop fits one reading per kind.
# "abs_*" is the desk convention that a decrease is reported as a positive magnitude.
READINGS = {
    "change": ["pct", "abs_pct", "amount"],
    "growth": ["cagr", "abs_cagr", "total_pct", "per_year_pct", "amount", "mean_of_yearly"],
    "share": ["pp", "abs_pp", "rel_pct", "frac_pp", "ratio"],
    "by how much": ["amount", "abs_amount", "pct"],
    "average": ["mean", "sum", "last", "first"],
    "ratio": ["ratio", "inverse", "pct"],
}

KIND_PATTERNS = [
    ("share", re.compile(r"(?:How did|What was the change in)\s+(?P<entity>.+?)\s+as a share of\s+"
                         r"(?P<total>.+?)[,]?\s+(?:net\s+)?(?:change\s+)?from\s+(?P<y1>\d{4})\s+to\s+(?P<y2>\d{4})", re.I)),
    ("by how much", re.compile(r"By how much did\s+(?P<entity>.+?)\s+(?:increase|decrease|change)\s+from\s+"
                               r"(?P<y1>\d{4})\s+to\s+(?P<y2>\d{4})", re.I)),
    ("growth", re.compile(r"growth in\s+(?P<entity>.+?)\s+from\s+(?P<y1>\d{4})\s+to\s+(?P<y2>\d{4})", re.I)),
    ("average", re.compile(r"average\s+(?P<entity>.+?)\s+(?:over|of|for)\s+(?P<y1>\d{4})\s+and\s+(?P<y2>\d{4})", re.I)),
    ("ratio", re.compile(r"ratio of\s+(?P<entity>.+?)\s+to\s+(?P<total>.+?)\s+in\s+(?P<y1>\d{4})", re.I)),
    ("change", re.compile(r"change in\s+(?P<entity>.+?)\s+from\s+(?P<y1>\d{4})\s+to\s+(?P<y2>\d{4})", re.I)),
]

STYLE_TAG = "HOUSE_STYLE "


def _to_num(text: str) -> float | None:
    """'1,452.4', '(135)', '$898' -> a float (parentheses mean negative)."""
    raw = str(text).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = raw.startswith("(") and raw.endswith(")")
    try:
        value = float(raw.strip("()"))
    except ValueError:
        return None
    return -value if negative else value


def _tokens(label: str) -> list[str]:
    return re.sub(r"[^a-z0-9 ]+", " ", str(label).lower()).split()


def _years_in(text: str) -> list[int]:
    return [int(y) for y in YEAR_RE.findall(str(text))]


def _read_report(report: str) -> tuple[dict[str, dict[int, float]], list[str]]:
    """(row label -> {year: value}, the text part of the report split into sentences)."""
    head, _, text = str(report).partition("TEXT")
    rows: dict[str, dict[int, float]] = {}
    years: list[int] = []
    for line in head.splitlines():
        cells = [c.strip() for c in line.split("|")]
        if len(cells) < 2:
            continue
        found = [int(c) for c in cells[1:] if YEAR_RE.fullmatch(c)]
        if len(found) >= 2:
            years = found
            continue
        values = {}
        for i, cell in enumerate(cells[1:]):
            value = _to_num(cell) if NUMBER_RE.fullmatch(cell) else None
            if value is not None and i < len(years):
                values[years[i]] = value
        label = cells[0]
        if label and values:
            rows.setdefault(" ".join(_tokens(label)), {}).update(values)
    sentences = [s.strip() for s in re.split(r"(?<=[.;])\s+|\n", text) if s.strip()]
    return rows, sentences


def _best_row(rows: dict[str, dict[int, float]], entity: str,
              exclude: str | None = None) -> tuple[str, dict[int, float]]:
    """The table row whose label best matches the entity, never the row already used as the total.

    Matching the entity and its total to the same row is what silently turns a share question into
    0.0 and a ratio into 1.0, so the caller passes the entity's label as `exclude`.
    """
    target = set(_tokens(entity))
    if not target:
        return "", {}
    best_label, best_values, best_score = "", {}, 0.0
    for label, values in rows.items():
        if label == exclude:
            continue
        tokens = set(label.split())
        overlap = len(target & tokens) / len(target)
        score = overlap + (0.2 if tokens == target else 0.0)   # prefer an exact label match
        if score > best_score and overlap >= 0.6:
            best_label, best_values, best_score = label, values, score
    return best_label, best_values


def _match_row(rows: dict[str, dict[int, float]], entity: str,
               exclude: str | None = None) -> dict[int, float]:
    return _best_row(rows, entity, exclude)[1]


def _text_numbers(sentences: list[str], entity: str) -> dict[int, float]:
    """Numbers that sit in a sentence naming the entity, paired with the years in that sentence."""
    target = set(_tokens(entity))
    for sentence in sentences:
        tokens = set(_tokens(sentence))
        if len(target & tokens) / max(len(target), 1) < 0.6:
            continue
        years = _years_in(sentence)
        values = [_to_num(n) for n in NUMBER_RE.findall(sentence)]
        values = [v for v in values if v is not None]
        if len(years) >= 2 and len(values) >= 2:
            return dict(zip(years, values))
    return {}


def _entity_values(report_rows, sentences, entity: str, exclude: str | None = None
                   ) -> tuple[str, dict[int, float]]:
    """(label, {year: value}) for the entity, from the table first and from the notes second."""
    label, values = _best_row(report_rows, entity, exclude)
    if values:
        return label, values
    return "", _text_numbers(sentences, entity)


def parse_question(question: str) -> dict:
    """{kind, entity, total, y1, y2} for one of the six kinds (kind None if unrecognised)."""
    for kind, pattern in KIND_PATTERNS:
        match = pattern.search(question)
        if not match:
            continue
        groups = match.groupdict()
        return {"kind": kind,
                "entity": groups.get("entity", "").strip(),
                "total": (groups.get("total") or "").strip(),
                "y1": int(groups["y1"]) if groups.get("y1") else None,
                "y2": int(groups["y2"]) if groups.get("y2") else None}
    return {"kind": None, "entity": "", "total": "", "y1": None, "y2": None}


def solve(kind: str, reading: str, parts: dict, rows, sentences) -> float | None:
    """Apply one reading of one kind to the report; None when the numbers are not there."""
    entity, total = parts["entity"], parts["total"]
    y1, y2 = parts["y1"], parts["y2"]
    entity_label, values = _entity_values(rows, sentences, entity)
    if not values:
        return None

    if kind == "share":
        _, base = _entity_values(rows, sentences, total, exclude=entity_label or None)
        if y1 not in values or y2 not in values or y1 not in base or y2 not in base:
            return None
        if not base[y1] or not base[y2]:
            return None
        s1, s2 = values[y1] / base[y1], values[y2] / base[y2]
        return {"pp": (s2 - s1) * 100, "abs_pp": abs(s2 - s1) * 100,
                "rel_pct": (s2 - s1) / s1 * 100 if s1 else None,
                "frac_pp": s2 - s1, "ratio": s2 / s1 if s1 else None}.get(reading)

    if kind == "ratio":
        if y1 not in values:
            return None
        _, base = _entity_values(rows, sentences, total, exclude=entity_label or None)
        if y1 not in base or not base[y1]:
            return None
        ratio = values[y1] / base[y1]
        return {"ratio": ratio, "inverse": 1 / ratio if ratio else None,
                "pct": ratio * 100}.get(reading)

    if kind == "average":
        if y1 not in values or y2 not in values:
            return None
        return {"mean": (values[y1] + values[y2]) / 2, "sum": values[y1] + values[y2],
                "last": values[y2], "first": values[y1]}.get(reading)

    if y1 not in values or y2 not in values:
        return None
    a, b = values[y1], values[y2]
    span = max((y2 or y1) - (y1 or y2), 1) if y1 != y2 else 1
    if kind in ("change", "by how much"):
        amount = b - a
        pct = amount / abs(a) * 100 if a else None
        return {"amount": amount, "abs_amount": abs(amount), "pp": amount,
                "pct": pct, "abs_pct": abs(pct) if pct is not None else None}.get(reading)
    if kind == "growth":
        total_pct = (b - a) / abs(a) * 100 if a else None
        yearly = None
        if len(values) >= 2:
            keys = sorted(values)
            steps = [(values[k2] - values[k1]) / abs(values[k1]) * 100
                     for k1, k2 in zip(keys, keys[1:]) if values[k1]]
            yearly = sum(steps) / len(steps) if steps else None
        cagr = ((b / a) ** (1 / span) - 1) * 100 if a > 0 and b > 0 else None
        return {"cagr": cagr, "abs_cagr": abs(cagr) if cagr is not None else None,
                "total_pct": total_pct, "per_year_pct": total_pct / span if total_pct is not None else None,
                "amount": b - a, "mean_of_yearly": yearly}.get(reading)
    return None


def fit_style(learn: list[dict]) -> tuple[dict[str, str], dict[str, dict]]:
    """The reading each kind fits best, plus the evidence (matches / items with numbers)."""
    calls: dict[str, dict[str, list[int]]] = {}
    for item in learn:
        parts = parse_question(item["question"])
        kind = parts["kind"]
        if not kind:
            continue
        rows, sentences = _read_report(item["report"])
        for reading in READINGS[kind]:
            value = solve(kind, reading, parts, rows, sentences)
            if value is None:
                continue
            hit = int(is_correct(value, item["answer"]))
            calls.setdefault(kind, {}).setdefault(reading, [0, 0])
            calls[kind][reading][0] += hit
            calls[kind][reading][1] += 1

    style, evidence = {}, {}
    for kind, options in calls.items():
        ranked = sorted(options.items(), key=lambda kv: (-kv[1][0], kv[1][1]))
        best_reading, best_stats = ranked[0]
        runner_up = ranked[1][1][0] / max(ranked[1][1][1], 1) if len(ranked) > 1 else 0.0
        style[kind] = best_reading
        evidence[kind] = {"reading": best_reading, "matched": best_stats[0], "of": best_stats[1],
                          "hit_rate": round(best_stats[0] / max(best_stats[1], 1), 3),
                          "runner_up_hit_rate": round(runner_up, 3),
                          "options": {k: v for k, v in options.items()}}
    return style, evidence


def rules_text(style: dict[str, str], evidence: dict[str, dict]) -> str:
    """The learned house style as instructions for the analyst (English, one rule per kind)."""
    say = {
        "change": {"pct": "answer the percentage change (Y2 - Y1) / Y1 * 100",
                   "abs_pct": "answer the absolute percentage change as a positive number",
                   "amount": "answer the amount Y2 - Y1", "pp": "answer the difference in the ratio itself"},
        "growth": {"cagr": "answer the compound annual growth rate in percent: ((Y2 / Y1) ** (1 / years) - 1) * 100",
                   "abs_cagr": "answer the compound annual growth rate in percent as a positive magnitude",
                   "total_pct": "answer the total percentage change over the period (Y2 - Y1) / Y1 * 100",
                   "per_year_pct": "answer the total percentage change divided by the number of years",
                   "amount": "answer the amount change Y2 - Y1",
                   "mean_of_yearly": "answer the arithmetic mean of the year-on-year percentage changes"},
        "share": {"pp": "answer the change in the share in percentage points: (Y2 share - Y1 share) * 100",
                  "abs_pp": "answer the change in the share in percentage points, as a positive magnitude",
                  "rel_pct": "answer the relative change of the share in percent",
                  "frac_pp": "answer the change in the share as a fraction, not multiplied by 100",
                  "ratio": "answer the ratio of the later share to the earlier share"},
        "by how much": {"amount": "answer the amount Y2 - Y1",
                        "abs_amount": "answer the size of the amount change as a positive number, so a "
                                      "decrease is reported without a minus sign",
                        "pct": "answer the percentage change"},
        "average": {"mean": "answer the arithmetic mean of the two years",
                    "sum": "answer the sum of the two years", "last": "answer the later year",
                    "first": "answer the earlier year"},
        "ratio": {"ratio": "answer entity / total", "inverse": "answer total / entity",
                  "pct": "answer entity / total * 100"},
    }
    lines = ["The desk's house style, learned from last quarter's answered questions:"]
    for kind in ("change", "growth", "share", "by how much", "average", "ratio"):
        reading = style.get(kind)
        if not reading:
            continue
        lines.append(f"- {kind}: {say[kind].get(reading, reading)}.")
    lines.append("- Never round: give at least 4 decimals, and follow the rule for the kind of question "
                 "rather than assuming a decrease is negative.")
    return "\n".join(lines)


def solve_with_style(style: dict[str, str], item: dict) -> float | None:
    """Answer one question deterministically with the learned style (None if it cannot)."""
    parts = parse_question(item["question"])
    kind = parts["kind"]
    reading = style.get(kind) if kind else None
    if not kind or not reading:
        return None
    rows, sentences = _read_report(item["report"])
    return solve(kind, reading, parts, rows, sentences)


def style_from_instructions(instructions: str) -> dict[str, str]:
    """The machine-readable HOUSE_STYLE line that improve() writes into the instructions."""
    for line in str(instructions).splitlines():
        if line.startswith(STYLE_TAG):
            try:
                value = json.loads(line[len(STYLE_TAG):])
            except json.JSONDecodeError:
                return {}
            return {str(k): str(v) for k, v in value.items()} if isinstance(value, dict) else {}
    return {}


def with_style_tag(instructions: str, style: dict[str, str]) -> str:
    """Append the style as one machine-readable line so answer() can use it without files."""
    kept = [line for line in str(instructions).splitlines() if not line.startswith(STYLE_TAG)]
    return "\n".join(kept).strip() + "\n" + STYLE_TAG + json.dumps(style, sort_keys=True)



# The reply format is added after the instructions on every call.
ANSWER_FORMAT = """
Reply with JSON only: {"formula": "<arithmetic on the numbers you read>", "answer": <a number>}
Give amounts in the units of the table (no $ or commas) and percentages as a
number (12.5 means 12.5%). Do not round to fewer than 4 decimals."""


def answer(llm: Any, instructions: str, item: dict) -> float | None:
    """Answer ONE question with the given instructions; return a number.

    The analyst is asked for the arithmetic as well as the number, and the arithmetic is executed
    with calc(): a long percentage computed in the model's head is the most common way to lose a
    question to a rounding slip. The learned house style also lets us fall back to a deterministic
    computation when the model call fails or returns nothing parseable.
    """
    reply = ask(llm, instructions + "\n" + ANSWER_FORMAT,
                item["report"] + "\n\nQUESTION: " + item["question"])
    parsed = parse_json(reply)
    value = calc(str(parsed["formula"])) if parsed.get("formula") else None
    if value is None:
        value = to_float(parsed.get("answer"))
    if value is None:
        style = style_from_instructions(instructions)
        if style:
            value = solve_with_style(style, item)
    return value


def improve(llm: Any, llm_creative: Any, learn: list[dict], check: list[dict],
            max_rounds: int = MAX_ROUNDS) -> tuple[str, list[dict]]:
    """Your self-improving loop. Return (best instructions, history).

    Round 0 is free of model calls spent on guessing: the desk's reading of each question kind is
    fitted from its own answered questions, so the analyst starts from the house style rather than
    from a generic prompt. The remaining rounds are the Tutorial-11 hill climb: show the optimizer a
    balanced sample of the mistakes, ask for rules per kind, and keep a rewrite only when it beats
    the current version on ``check`` by a margin (one question out of a hundred can be luck).
    """
    margin = 2                       # questions out of 100 a rewrite must win by
    per_kind = 2                     # mistakes shown per question kind
    max_shown = 10                   # mistakes per optimizer prompt
    history: list[dict] = []

    style, evidence = fit_style(learn)
    best = with_style_tag(INITIAL_INSTRUCTIONS + "\n\n" + rules_text(style, evidence), style)

    learn_acc, learn_rows = score(llm, best, learn)      # 80 calls
    best_check, _ = score(llm, best, check)              # 100 calls
    history.append({"round": 0, "learn_score": round(learn_acc, 1),
                    "check_score": round(best_check, 1), "kept": True,
                    "learned_style": json.dumps(style, sort_keys=True),
                    "note": "house style fitted from learn, no optimizer call",
                    "instructions": best})
    print(f"  round 0: learn {learn_acc:.1f} | check {best_check:.1f} | style {style}")

    stale = 0
    for round_index in range(1, max_rounds + 1):
        if llm.calls() > MAX_CALLS - 300:                 # leave room for a final rewrite
            history.append({"round": round_index, "kept": False, "note": "stopped: call budget"})
            break
        if best_check >= 98:
            history.append({"round": round_index, "kept": False, "note": "stopped: check at ceiling"})
            break

        wrong = [row for row in learn_rows if not row["correct"]]
        if not wrong:
            history.append({"round": round_index, "kept": False, "note": "stopped: no mistakes left"})
            break

        shown = _stratified(wrong, per_kind, max_shown)
        prompt = _optimizer_prompt(best, shown, style, wrong)
        reply = ask(llm_creative, OPTIMIZER_SYSTEM, prompt)          # 1 call
        proposal = parse_json(reply)
        text = str(proposal.get("instructions") or "").strip()
        proposed_style = {k: v for k, v in (proposal.get("style") or {}).items()
                          if k in READINGS and v in READINGS[k]}
        problem = _lint(text)

        entry = {"round": round_index, "learn_score": "", "check_score": "",
                 "kept": False, "note": problem or "", "mistakes_shown": len(shown),
                 "proposed_style": json.dumps(proposed_style, sort_keys=True)}
        if problem or not text:
            history.append({**entry, "note": problem or "no instructions in the reply"})
            print(f"  round {round_index}: rejected ({entry['note'][:60]})")
            stale += 1
            if stale >= 2:
                break
            continue

        candidate = with_style_tag(text, proposed_style or style)
        new_check, _ = score(llm, candidate, check)                  # 100 calls
        previous_check = best_check
        keep = new_check >= previous_check + margin
        entry.update({"check_score": round(new_check, 1), "kept": keep,
                      "instructions": candidate if keep else ""})
        if keep:
            best, best_check = candidate, new_check
            if proposed_style:
                style = proposed_style
            learn_acc, learn_rows = score(llm, best, learn)          # 80 calls, refresh mistakes
            entry["learn_score"] = round(learn_acc, 1)
            stale = 0
        else:
            stale += 1
        history.append(entry)
        print(f"  round {round_index}: check {new_check:.1f} vs {previous_check:.1f} -> "
              f"{'kept' if keep else 'dropped'}")
        if stale >= 2:
            break
    return best, history


OPTIMIZER_SYSTEM = (
    "You are a meticulous equity-research desk editor. An analyst answers questions about annual "
    "report tables, and this desk has a house style that is written down nowhere: it fixes, for each "
    "kind of question, whether the answer is an amount or a percentage, a total or a per-year or a "
    "compound rate, a percentage-point change or a relative change, and whether a decrease is "
    "reported with a minus sign. You only see the analyst's recent mistakes. Infer the desk's "
    "convention for each kind from them, and rewrite the analyst's instructions so it follows the "
    "desk's convention. Write general rules per kind of question, never rules about one company or "
    "one number. Never tell the analyst to round: a rounded answer is marked wrong. Reply with JSON "
    'only: {"style": {"<kind>": "<reading>"}, "instructions": "<the full new instructions>"}.'
)


def _kind_of(question: str) -> str:
    return parse_question(question)["kind"] or "other"


def _stratified(rows: list[dict], per_kind: int, limit: int) -> list[dict]:
    """A balanced sample of mistakes: at most `per_kind` per question kind, not ten of the same."""
    buckets: dict[str, list[dict]] = {}
    for row in rows:
        buckets.setdefault(_kind_of(row["question"]), []).append(row)
    picked: list[dict] = []
    for depth in range(per_kind):
        for kind in sorted(buckets):
            if depth < len(buckets[kind]):
                picked.append(buckets[kind][depth])
            if len(picked) >= limit:
                return picked
    return picked


def _lint(instructions: str) -> str:
    """Reject a rewrite that would cost marks (the handout measured a rounding rule at 8/200)."""
    text = str(instructions)
    if not text.strip():
        return "empty instructions"
    if re.search(r"(?<!not )\bround\b[^.\n]{0,30}\b(one|two|three|four|\d+)\s*(decimal|dp|place)", text, re.I):
        return "rejected: asks the analyst to round"
    if re.search(r"\bround\s*\(", text):
        return "rejected: asks the analyst to round"
    if len(text) > 6000:
        return "rejected: instructions too long"
    return ""


def _optimizer_prompt(instructions: str, shown: list[dict], style: dict[str, str],
                      wrong: list[dict]) -> str:
    """The mistakes, the kind of error they are, and the readings the loop may choose from."""
    counts: dict[str, int] = {}
    for row in wrong:
        counts[_kind_of(row["question"])] = counts.get(_kind_of(row["question"]), 0) + 1
    kind_summary = ", ".join(f"{k} {v} wrong" for k, v in sorted(counts.items()))
    readings = "\n".join(f"- {kind}: one of {', '.join(options)}"
                         for kind, options in READINGS.items())
    fitted = ", ".join(f"{k}={v}" for k, v in sorted(style.items()))
    mistakes = "\n\n".join(mistake_text(row) for row in shown)
    return (
        f"CURRENT INSTRUCTIONS\n{instructions}\n\n"
        f"THE READING OF EACH KIND THE LOOP FITTED SO FAR\n{fitted}\n\n"
        f"MISTAKES THIS ROUND ({kind_summary})\n\n{mistakes}\n\n"
        f"THE READINGS YOU MAY CHOOSE PER KIND\n{readings}\n\n"
        "For each kind, decide from the mistakes which reading the desk uses. The 'CORRECT ANSWER' "
        "is a number in the units of the table, or a percentage written as a number. Work out what "
        "the desk did differently: an amount where the analyst gave a percentage, a compound rate "
        "where it gave a total, a percentage-point change where it gave a relative one, or a "
        "positive magnitude where it gave a signed number.\n"
        "Rewrite the instructions: keep what already works, add one clear formula per kind of "
        "question, say explicitly whether to multiply by 100, and never ask for rounding. "
        "Reply with JSON only: {\"style\": {kind: reading}, \"instructions\": \"...\"}."
    )



# Everything below is provided. No edits are needed.


def load_env_file(path: Path = Path(".env")) -> None:
    """Load the simple KEY=VALUE entries used by this homework."""
    if not path.is_file():
        return
    for raw_line in path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        os.environ.setdefault(key.strip(), value.strip().strip("\"'"))


class LimitedLLM:
    """A DeepSeek model that counts its calls and tokens.

    After ``limit`` calls it stops calling DeepSeek and returns an empty
    reply, so a loop that runs too long cannot cost a lot of money.
    Use it like the usual model: llm.invoke(messages) or
    llm.with_structured_output(MyClass).invoke(messages).
    """

    def __init__(self, model: Any, limit: int, counter: dict | None = None,
                 structured: bool = False):
        from langchain_core.callbacks import UsageMetadataCallbackHandler

        self._model = model
        self._structured = structured
        self.limit = limit
        self.counter = counter if counter is not None else {
            "calls": 0, "lock": threading.Lock(),
            "usage": UsageMetadataCallbackHandler()}

    def invoke(self, messages: Any, config: dict | None = None, **kwargs: Any):
        from langchain_core.messages import AIMessage

        with self.counter["lock"]:
            self.counter["calls"] += 1
            over = self.counter["calls"] > self.limit
        if over:
            return None if self._structured else AIMessage(content="")
        config = dict(config or {})
        config["callbacks"] = list(config.get("callbacks") or []) + [
            self.counter["usage"]]
        return self._model.invoke(messages, config=config, **kwargs)

    def with_structured_output(self, schema: Any, **kwargs: Any) -> "LimitedLLM":
        inner = self._model.with_structured_output(schema, **kwargs)
        return LimitedLLM(inner, self.limit, self.counter, structured=True)

    def calls(self) -> int:
        return min(self.counter["calls"], self.limit)

    def tokens(self) -> tuple[int, int]:
        meta = self.counter["usage"].usage_metadata.values()
        return (sum(m.get("input_tokens", 0) for m in meta),
                sum(m.get("output_tokens", 0) for m in meta))


def make_llms(limit: int) -> tuple[LimitedLLM, LimitedLLM]:
    """llm (temperature 0) does the work; llm_creative (0.8) rewrites.

    Both share one call counter and one limit.
    """
    from langchain_deepseek import ChatDeepSeek

    kw: dict[str, Any] = dict(model=os.environ.get("HW5_MODEL", MODEL_NAME),
                              timeout=60, max_retries=2)
    if os.environ.get("DEEPSEEK_API_BASE"):
        kw["api_base"] = os.environ["DEEPSEEK_API_BASE"]
    llm = LimitedLLM(ChatDeepSeek(temperature=0, **kw), limit)
    creative = LimitedLLM(ChatDeepSeek(temperature=0.8, **kw), limit, llm.counter)
    return llm, creative


def ask(llm: Any, system: str, user: str) -> str:
    """One call: a system message and a user message; returns the reply text."""
    try:
        reply = llm.invoke([("system", system), ("user", user)])
    except Exception as exc:  # a failed call counts as an empty reply
        print(f"  (model call failed: {str(exc)[:80]})")
        return ""
    return str(getattr(reply, "content", reply) or "")


def parse_json(text: str) -> dict:
    """The first {...} in the text as a dictionary ({} if there is none)."""
    match = re.search(r"\{.*\}", str(text), re.S)
    if not match:
        return {}
    try:
        value = json.loads(match.group(0))
    except json.JSONDecodeError:
        return {}
    return value if isinstance(value, dict) else {}


def to_float(value: Any) -> float | None:
    """12.5, '12.5', '12.5%', '$1,452.4', '(135)' -> a float; else None."""
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    text = str(value).strip().replace(",", "").replace("$", "").replace("%", "")
    negative = text.startswith("(") and text.endswith(")")
    try:
        number = float(text.strip("()"))
    except ValueError:
        return None
    return -number if negative else number


_OPS = {ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
        ast.Div: operator.truediv, ast.Pow: operator.pow,
        ast.USub: operator.neg, ast.UAdd: operator.pos}


def calc(formula: str) -> float | None:
    """A safe calculator: + - * / ** ( ), round() and abs() on numbers.

    calc("(1496.5 - 1202.9) / 1202.9 * 100") -> 24.408...
    Returns None if the formula is not valid.
    """

    def ev(node: ast.AST) -> float:
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
            right = ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 100:
                raise ValueError("power too large")
            return _OPS[type(node.op)](ev(node.left), right)
        if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
            return _OPS[type(node.op)](ev(node.operand))
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in ("round", "abs") and not node.keywords):
            return {"round": round, "abs": abs}[node.func.id](*map(ev, node.args))
        raise ValueError("not allowed")

    try:
        text = re.sub(r"(?<=\d),(?=\d{3})", "", str(formula))  # 1,452.4 -> 1452.4
        return float(ev(ast.parse(text, mode="eval")))
    except Exception:
        return None


def is_correct(model_answer: float | None, correct_answer: float) -> int:
    """1 if within 0.5% of the correct number (or within 0.01), else 0."""
    if model_answer is None:
        return 0
    tolerance = max(0.005 * abs(correct_answer), 0.01)
    return int(abs(model_answer - correct_answer) <= tolerance)


def question_only(item: dict) -> dict:
    """The item without its answer: what answer() is allowed to see."""
    return {"id": item["id"], "report": item["report"], "question": item["question"]}


def score(llm: Any, instructions: str, items: list[dict],
          answer_fn: Any = None) -> tuple[float, list[dict]]:
    """Answer every item (WORKERS at a time); return (accuracy %, rows)."""
    answer_fn = answer_fn or answer

    def one(item: dict) -> float | None:
        try:
            return answer_fn(llm, instructions, question_only(item))
        except Exception as exc:
            print(f"  (answer() failed on {item['id']}: {str(exc)[:80]})")
            return None

    with ThreadPoolExecutor(WORKERS) as pool:
        answers = list(pool.map(one, items))
    rows = []
    for item, model_answer in zip(items, answers):
        rows.append({"id": item["id"], "question": item["question"],
                     "report": item["report"], "model_answer": model_answer,
                     "correct_answer": item["answer"],
                     "correct": is_correct(model_answer, item["answer"])})
    accuracy = 100 * sum(r["correct"] for r in rows) / max(len(rows), 1)
    return accuracy, rows


def mistake_text(row: dict) -> str:
    """One wrong answer as text, ready to paste into an optimizer prompt."""
    return (f"--- {row['id']}\n{row['report']}\n\nQUESTION: {row['question']}\n"
            f"ANALYST ANSWERED: {row['model_answer']}\n"
            f"CORRECT ANSWER: {row['correct_answer']}")


def load_desk(folder: Path) -> dict[str, Any]:
    """The desk's name and its learn, check and test questions."""
    desk = json.loads((folder / "desk.json").read_text(encoding="utf-8"))
    for name in ("learn", "check", "test"):
        desk[name] = json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
    return desk


def write_history(history: Any, path: Path) -> None:
    rows = [h for h in (history or []) if isinstance(h, dict)]
    keys = sorted({k for h in rows for k in h}, key=lambda k: (k == "instructions", k))
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=keys or ["round"])
        writer.writeheader()
        writer.writerows(rows)


def write_results(rows: list[dict], path: Path) -> None:
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["id", "question", "model_answer", "correct_answer", "correct"])
        for r in rows:
            writer.writerow([r["id"], r["question"], r["model_answer"],
                             r["correct_answer"], r["correct"]])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run FTEC5660 HW5 on one desk")
    parser.add_argument("--desk", required=True, type=Path,
                        help="folder with desk.json, learn.json, check.json, test.json")
    parser.add_argument("--rounds", type=int, default=MAX_ROUNDS,
                        help=f"rounds for improve() (at most {MAX_ROUNDS})")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    load_env_file()                                        # read the API key
    desk = load_desk(args.desk)                            # Step 2
    print(f"Desk: {desk['desk']}  learn {len(desk['learn'])}, "
          f"check {len(desk['check'])}, test {len(desk['test'])}")
    start = time.time()

    llm, creative = make_llms(MAX_CALLS)                   # Step 3: your loop
    instructions, history = improve(llm, creative, desk["learn"], desk["check"],
                                    min(args.rounds, MAX_ROUNDS))
    if not isinstance(instructions, str) or not instructions.strip():
        raise SystemExit("improve() must return the instructions as text")
    t_in, t_out = llm.tokens()
    print(f"improve(): {llm.calls()} model calls, {t_in:,} / {t_out:,} tokens"
          + ("  (call limit reached!)" if llm.calls() >= MAX_CALLS else ""))
    Path("best_instructions.txt").write_text(instructions, encoding="utf-8")
    write_history(history, Path("history.csv"))

    test_llm, _ = make_llms(5 * len(desk["test"]))         # Step 4: the test
    accuracy, rows = score(test_llm, instructions, desk["test"])
    write_results(rows, Path("results.csv"))
    minutes = (time.time() - start) / 60
    print(f"Wrote best_instructions.txt, history.csv, results.csv ({minutes:.1f} min).")
    print(f"Test score: {sum(r['correct'] for r in rows)}/{len(rows)} "
          f"({accuracy:.1f}%)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
