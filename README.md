# FTEC5660 Homework 5 — a self-improving analyst

An equity-research desk answers short questions about annual-report tables in its own **house style**,
which is written down nowhere: one desk reports "the change in X" as a percentage, another as an amount;
one reports "growth over three years" as a compound rate, another as a total. The house style is not in
the prompt, so the analyst has to learn it from last quarter's answered questions — the desk's numbers,
and nothing else.

This repository is that loop. On the public desk (Harbour Equity Research) it goes from **55/100 with the
starter instructions to 100/100**, in about 180 model calls and two minutes. On a second desk whose house
style is the *opposite* of Harbour's, the same code goes from 49% to 100% on the check set in one
optimizer round and scores 57/57 on the unseen test questions.

Repeated runs move by about one question — three runs of the loop on the public desk scored 100, 100 and
99 on `test.json`, and the answers change because the analyst is a language model even at temperature 0.
The artefacts in this repository (`best_instructions.txt`, `history.csv`, `results.csv`) are from the run
that scored 100, and the instructions they contain are what the loop fits deterministically, so a re-run
reproduces the same rules.

| Run | Plain instructions | Round 0 (style fitted) | Round 1 (optimizer) | test.json |
|---|---|---|---|---|
| Public desk (Harbour) | 55.0% | **100.0%** | — (at ceiling) | **100/100** |
| Second desk (opposite style) | 49.1% | 92.5% | **100.0%** (kept) | **57/57** |

## Quick start

```bash
git clone https://github.com/YUTING-FU-123/FTEC5660-HW5.git
cd FTEC5660-HW5
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

echo "DEEPSEEK_API_KEY=your_key_here" > .env      # never committed (.gitignore)
python3 hw5.py --desk public_desk                 # ~2 minutes, ~180 model calls
```

It writes `best_instructions.txt`, `history.csv` and `results.csv` and prints the test score. The
harness on this machine exports its own `PYTHONPATH`, so the reliable invocation is
`env -u PYTHONPATH .venv/bin/python hw5.py --desk public_desk`.

## What is in the repository

```
hw5.py                          improve(), answer(), and the helpers above them
best_instructions.txt           what the loop kept on the public desk (last run)
history.csv                     one row per round of that run
results.csv                     every test question with my answer and the desk's
requirements.txt                langchain-core, langchain-deepseek
docs/score_by_round.svg         the chart in section 2
desk_b/                         a second desk with the opposite house style (see section 4)
tools/style_fit.py              what the loop fitted, and the deterministic floor
tools/eval_instructions.py      score any instructions on a split (used for the baselines)
tools/make_desk.py              builds desk_b from the public questions
tools/make_chart.py             draws docs/score_by_round.svg from the history files
tools/history_second_desk.csv   the second desk's rounds
tools/probe_kind.py             per-kind evidence: which reading the desk's answers support
FTEC5660_HW5_Reflection_YutingFu.pdf   Task 3 reflection (same text as the section at the end)
```

---

# Homework 5 solution

## 1. The loop

```mermaid
flowchart TD
    A["learn.json: 80 questions with the desk's answers"] --> B["fit_style: for each kind of question, try every reading and keep the one the desk's numbers support"]
    B --> C["instructions = starter prompt + the learned rules + a HOUSE_STYLE line"]
    C --> D["answer every learn question with the analyst, 80 calls"]
    C --> E["answer every check question, 100 calls"]
    D --> F["mistakes, balanced across the six kinds, at most 2 each"]
    F --> G["optimizer, temperature 0.8: name the convention per kind and rewrite the instructions"]
    G --> H{"lint: no rounding rule?"}
    H -- "no" --> I["drop the rewrite"]
    H -- "yes" --> J["score the new instructions on check, 100 calls"]
    J --> K{"better by 2 questions?"}
    K -- "no" --> I
    K -- "yes" --> L["keep it, refresh the learn mistakes, 80 calls"]
    L --> F
    I --> M{"5 rounds or 2 stale rounds?"}
    M -- "no" --> F
    M -- "yes" --> N["best instructions"]
    N --> O["answer test.json, 100 calls, print the score"]
```

The loop has two layers. **Round 0 costs no optimizer call**: for each of the six kinds of question it
tries every plausible reading of that kind — amount or percentage, total or per-year or compound rate,
percentage-point or relative change, mean or sum, direct or inverse ratio, and a signed or unsigned
decrease — against the numbers in `learn.json`, and keeps the reading that reproduces the desk's answers.
Only the readings that actually differ are enumerated, and a reading has to reproduce the desk's number
within the homework's tolerance (0.5% or 0.01) to count. The winning reading per kind is written into the
instructions twice: as a sentence the analyst can read, and as a `HOUSE_STYLE {...}` line that `answer()`
parses so it can fall back to a deterministic computation when the model returns nothing usable.

The remaining rounds are the hill climb. Each round shows the optimizer at most two mistakes per kind
(so it sees the systematic difference, not ten copies of one error), with the report, the question, the
analyst's answer and the desk's number. It is asked to name the desk's convention per kind and to return
the full new instructions as JSON. A rewrite is rejected outright if it tells the analyst to round — the
handout measured that mistake at 8 questions out of 200, and I measured a rounding rule twice in early
runs — and it is kept only if it beats the current version on `check.json` by **two questions**, because
one question in a hundred is luck. The loop stops after five rounds, after two consecutive dropped
rewrites, or as soon as `check` reaches 98%.

The analyst answers one question per call, and is asked for the arithmetic as well as the number
(`{"formula": "...", "answer": ...}`), which `calc()` then executes: a long percentage computed in the
model's head is the most common way to lose a question to a rounding slip.

Budget: round 0 is 180 calls (80 learn + 100 check); a kept round adds 181 (1 optimizer + 100 check +
80 learn). The measured public run used 180 calls and the second desk 193, both well inside the 1,500
limit, and both finished in under 4 minutes against the 30-minute limit.

## 2. Scores per round

![check score by round](docs/score_by_round.svg)

Both curves start from the same code and the same model (`deepseek-v4-flash`), with only the
`INITIAL_INSTRUCTIONS` in place: 55.0% on the public check set and 49.1% on the second desk's. The
numbers come from `history.csv` (public desk) and `tools/history_second_desk.csv` (second desk), and the
test scores from `results.csv`. On the public desk the first version already reaches 100%, so the loop
correctly refuses to spend optimizer rounds it cannot improve on — `history.csv` records that as
`stopped: check at ceiling`. On the second desk the first version reaches 92.5% and one rewrite takes it
to 100%, which is where the hill climb earns its keep.

Total cost, measured from the token counters: about US$0.11 for the public run and US$0.11 for the
second-desk run.

## 3. What the learned instructions actually say

`best_instructions.txt` on the public desk (verbatim, rule by rule), and what the desk's answers
independently support — `tools/probe_kind.py` recomputes each reading from the tables and the desk's
numbers:

| Rule the loop wrote | Supported by the desk's own answers | Independent check |
|---|---|---|
| change → `(Y2 - Y1) / Y1 * 100` | 10 of the 13 change questions whose numbers are in the table | the amount reading matches 1 of 13, so the fit is not close |
| growth → CAGR `((Y2 / Y1)^(1/years) - 1) * 100` | 12 of 12 | total % matches 0 of 12, per-year % 1 of 12 |
| share → percentage-point change `(Y2 share - Y1 share) * 100` | 8 of 10 | relative change matches 0 of 10 |
| by how much → the **size** of the amount, decrease reported positive | 5 of 8 (the other 3 have the numbers in the notes, not the table) | signed amount matches 4 of 8: this is the one rule where two readings were close |
| average → arithmetic mean | 4 of 4 | sum, later year, earlier year all match 0 |
| ratio → entity / total | 4 of 5 | inverse matches 0 of 5 |

Two things are worth flagging. The **sign convention is the one rule that is nearly wrong**: 5 of 8 vs 4
of 8 is a thin margin, and it only wins because three "By how much did X *decrease*" questions are
answered with a positive number. The rule text says so explicitly ("so a decrease is reported without a
minus sign") precisely because the margin was small, and adding that unsigned reading is what took the
public test set from 95/100 to 100/100. The other warning is what is *absent*: the instructions contain no
rounding rule. The lint that rejects such a rewrite never had to fire in the runs below — no optimizer
answer here tried to round — but the handout's own measurement (a rounding rule cost 8 questions out of
200) is why the guard is in the loop rather than in my hopes.

The precision of the formulas is worth stating: the rules multiply by 100 where the desk wants a
percentage and do not where it wants a fraction (the ratio rule), and they never round. The one place a
formula is arguably too specific is `growth`: the desk uses a compound rate for a two-year window, and
CAGR and "the square root of the total change" coincide there; on a longer window the two would differ,
and the loop would have to re-fit.

## 4. Does it *learn*, or did it copy Harbour?

The graded run happens on a different desk, so the honest test is a desk with a different house style.
`tools/make_desk.py` rebuilds the same questions with **the opposite reading** for every kind (change as
an amount, growth as the total change, share as a relative change, "by how much" as a percentage, average
as a sum, ratio inverted), keeping only the questions whose numbers the deterministic reader reproduces
exactly — 43 learn, 53 check, 57 test questions. The same `hw5.py`, unchanged, on that desk:

- round 0 fits `{change: amount, growth: total_pct, share: rel_pct, by how much: pct, average: sum,
  ratio: inverse}` — the opposite of Harbour's on every kind — and scores 92.5% on check;
- round 1's rewrite scores 100% and is kept. The optimizer's own words: *"change: report an amount, not a
  percentage… growth: report the total percentage change over the whole stated period, not a CAGR… share:
  report the relative change of the share in percent, not a percentage-point change… average: report the
  sum of the values… ratio: report the inverse of the stated order."*
- test: 57/57.

That is the evidence that the loop learns from the desk's numbers rather than from anything I wrote down:
nothing in the code names a desk or a reading, and the same binary produces two opposite instruction sets
from two desks.

## 5. One mistake the analyst still makes, and why

On the public test set the final instructions make **no** mistakes (100/100), so the honest answer is the
mistake that was last removed rather than one that remains. The instructions the loop wrote before the
sign convention was fitted got `T003` wrong: *"By how much did Interest income decrease from 2018 to
2019?"* — the table gives 1,826 in 2018 and 1,737 in 2019, the desk reports **89.0**, and a rule of
`Y2 - Y1` answers **-89.0**, which is outside the tolerance (0.5% of 89 = 0.445). Three of the five "by
how much" misses on the public test were this same slip, on questions whose wording says *decrease*.

What still worries me about the private desk is a different version of the same risk: if its convention
for some kind is **not** in my enumeration (for instance "growth" as the average of the two yearly growth
rates is in it, but "growth" as a log difference is not), then round 0 fits the closest reading and the
loop depends entirely on the optimizer rounds to recover — and with a keep-margin of two questions and a
five-round cap, a convention that only costs a handful of questions may never clear the margin.

---

# Task 3 — Reflection: guidelines for human–AI collaboration

**1. What an ideal partnership looks like.** Not a fast assistant and a slow human, and not a human who
checks boxes for a model. The version I actually experienced this term is narrower and more useful: the
human decides what the pair is trying to be right about, and the machine does the part that can be
enumerated. In this homework the machine could try every plausible reading of a question against eighty
answered questions faster than I could read ten of them; what it could not do was decide that "the desk's
number is the only feedback" was the real constraint, or notice that a rule which scored well was scoring
well for the wrong reason. So the first principle is division of labour by *kind*, not by size: give the
machine the enumeration and the arithmetic, keep for the human the definition of what counts as right.

**2. Balancing reliance with my own judgement.** I do not think the answer is to use AI less; it is to
keep one thing in the loop that cannot be delegated, and for me that is the ability to re-derive a number
from the source. Concretely: I made the analyst return its formula as well as its answer, and the code
executes the formula rather than trusting the number. That is a small design decision with a large habit
behind it — I want to see the arithmetic, not just the result, and I want the arithmetic to be checkable
by something other than the model that proposed it. The second habit is to write down what I expect before
I run the thing, so a surprise is visible as a surprise rather than absorbed as a result.

**3. Making AI expand rather than diminish agency.** The failure mode I would guard against is not
losing my job to a model; it is losing the *taste* for the unglamorous part — deciding what evidence
counts, reading the table instead of the summary, noticing that a good score came from an accidental
match. Two practical rules. First, keep a hand-built baseline: in this homework, the deterministic
reader's 55% was the thing that told me the fitted rules were doing real work rather than the model
getting lucky. Second, require the system to show its evidence, and make "I do not know" cheap — an
agent that can abstain is one I can trust with more, and one that trains me to accept fluent output is
the real risk.

**4. How building agents has changed me.** Three things, all small. I have become much more precise about
the words I use to ask for something, because a vague instruction does not get "interpreted generously" —
it gets read literally, at scale, and then it is my fault for not saying "do not round". I have become
more willing to look at the failures instead of the average: the loop only improves because someone
decides which mistake to show it. And I have become more comfortable with a division I used to resist —
being the person who defines the problem and checks the answer is not a lesser role than being the person
who produces it, and in the work I actually care about (research, diligence, anything where someone acts
on the number) it is the role that carries the responsibility.

What I would add as a single guideline, if I had to compress all of this: **automate the search, never the
definition of correct.** The loop in this homework is allowed to try any reading of a question, and it
gets fast at it. It is never allowed to decide what "correct" means; the desk's answered questions do
that. That is the arrangement I trust, and I think it scales from a homework about annual reports to the
things I want to do afterwards.
