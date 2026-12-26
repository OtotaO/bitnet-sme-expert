# Eval receipts

> Receipts are per **grader** as well as per model. `math-miprov2.json` below was
> produced with the sympy-equality math grader. There is no receipt yet for the
> execution-graded code set (`--domain code_exec`) — when one is produced it is
> committed as-is, win or loss.

Committed proof artifacts from the optimizer. Each `scripts/optimize.py` run
writes `<domain>-<optimizer>.json` here with the **held-out** baseline and
compiled scores, the delta, the LM used, and the split sizes; receipts written
since 2026-12-26 also carry the date, 95% Wilson intervals, and how many model calls
failed during compilation. The current
`math-miprov2.json` (verbatim) — **+0.18** held-out, from one run:

```json
{
  "domain": "math",
  "optimizer": "miprov2",
  "auto": "light",
  "lm": "openai/gpt-4o-mini",
  "split": "train->holdout",
  "baseline": 0.62,
  "optimized": 0.8,
  "delta": 0.18000000000000005,
  "n_train": 50,
  "n_holdout": 50
}
```

The honesty bit: the *first* committed receipt for this domain was a **−0.13**
on a 15-item holdout — MIPROv2 looked like it hurt. We kept that negative
receipt as-is while it stood, and replaced it when a larger 50/50 split gave
+0.18. That is also a single run, whose intervals (0.48–0.74 and 0.67–0.89)
overlap. Commit whatever the run
produces — a recorded loss is data, a massaged win is not.

Because the score is measured on `holdout` (data the optimizer never trained
on, see `tests/eval/loader.py`), the `delta` is an honest generalization number
rather than a memorization artifact.

## How to produce one

```bash
# Requires a provider key (OPENAI_API_KEY) or a local bitnet.cpp server.
make optimize-math           # MIPROv2 light
make optimize-math-gepa      # GEPA
```

Then commit the resulting `eval/receipts/math-miprov2.json` alongside the
README receipt table. **Commit whatever the run produces — including a
non-positive delta.** A committed "no improvement yet" is a real result; a
doctored positive one is not.

> The first receipt committed as `math-miprov2.json` (2026-06-04, `gpt-4o-mini`)
> was a **−0.13 holdout delta**. The file now holds the later measurement; the
> original is in git history.
