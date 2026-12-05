# Lab 1.1 — Know Your Data

**Tool:** Python (pandas, seaborn, scipy) · **groups of 3–5** · start in Session 3 (~65 min), finish before Session 4

**Goal:** describe a real medical dataset with numbers and pictures — and judge whether a normal model fits.

**Data:** [`Datasets/diabetes.csv`](../../../Datasets/) — 442 patients, 10 baseline measurements + disease progression after one year.

## Your tasks
| # | Step | How | Time |
|---|---|---|---|
| 1 | Inspect | `shape` · `dtypes` · `isna()` → row 1 | 5 min |
| 2 | Central tendency | mean, median, mode of bmi, bp, progression → row 2 | 8 min |
| 3 | Dispersion | variance, SD, range, IQR + `groupby("sex")` → row 3 | 8 min |
| 4 | Visualize | one figure, three panels (hist · box · scatter) → row 4 | 12 min |
| 5 | Distributions | `skew()` + normal model `stats.norm.cdf` for bp > 110 → row 5 | 10 min |
| 6 | Interpret | three sentences for a doctor → row 6 | 7 min |
| ⭐7 | Challenge | strongest pair of variables (optional) | — |

## Files
- `Lab1.1_KnowYourData.ipynb` — notebook (fill in every `...` / `# TODO` and every **Your answer** cell) · [open in Colab](https://colab.research.google.com/github/MehrdadJalali-AI/stat-ml-teaching-materials/blob/main/chapter1/labs/lab1.1_know_your_data/Lab1.1_KnowYourData.ipynb)
- `Lab1.1_Results.pptx` — editable results sheet (2 slides: numbers + figure)

## What to submit (Moodle)
- **One ZIP per group**, uploaded by one representative: `Lab1.1_Group<Nr>.zip` = notebook (.ipynb) + results sheet as PDF
- Deadline: before Session 4 · a GitHub link alone is not accepted

**Progress check (end of Session 3):** show your figure and say which variable is skewed — and how you know.

[← Back to Chapter 1](../../README.md)
