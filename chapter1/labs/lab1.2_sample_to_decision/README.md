# Lab 1.2 — From Sample to Decision

**Tool:** Python (numpy, pandas, scipy) · **groups of 3–5** (same groups as Lab 1.1) · start in Session 4 (~60 min), finish before the next session

**Goal:** simulate the Central Limit Theorem, estimate with uncertainty and choose the right test.

**Data:** [`Datasets/diabetes.csv`](../../../Datasets/) — the same data as Lab 1.1.

## Your tasks
| # | Step | How | Time |
|---|---|---|---|
| 1 | See the CLT | 2 000 sample means for n = 2, 10, 50 → row 1 | 10 min |
| 2 | Confidence interval | `stats.t.interval` for mean BMI → row 2 | 8 min |
| 3 | t-test | Welch: bp and progression by sex → row 3 | 10 min |
| 4 | ANOVA | `pd.cut` BMI groups + `stats.f_oneway` → row 4 | 10 min |
| 5 | Correlation | `stats.pearsonr` bmi ↔ progression → row 5 | 7 min |
| 6 | One question, one test | Question → Test → Result → Meaning → Limitation → row 6 | 8 min |
| ⭐7 | Challenge | `stats.mannwhitneyu` (optional) | — |

Report **every test** as statistic, p-value and one plain-language sentence. “p > 0.05” means *no evidence of a difference* — never *the groups are equal*.

## Files
- `Lab1.2_SampleToDecision.ipynb` — notebook · [open in Colab](https://colab.research.google.com/github/MehrdadJalali-AI/stat-ml-teaching-materials/blob/main/chapter1/labs/lab1.2_sample_to_decision/Lab1.2_SampleToDecision.ipynb)
- `Lab1.2_Results.pptx` — editable results sheet

## What to submit (Moodle)
- **One ZIP per group**: `Lab1.2_Group<Nr>.zip` = notebook + results sheet as PDF
- Deadline: before the next session · a GitHub link alone is not accepted

**Progress check (end of Session 4):** each group reads its row-6 sentence out loud.

[← Back to Chapter 1](../../README.md)
