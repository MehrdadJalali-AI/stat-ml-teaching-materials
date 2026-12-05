"""Build every Chapter 1 notebook (student + instructor versions).

Statistics and Machine Learning · Chapter 1 · Prof. Dr. Mehrdad Jalali

Run from the repository root:
    python3 scripts/build_chapter1_materials.py [--instructor-dir PATH]

Student notebooks go to chapter1/ (published on GitHub).
Instructor notebooks (full solutions) go to --instructor-dir (default: _instructor/chapter1,
which is git-ignored and must NOT be pushed).
"""
import argparse
from pathlib import Path

import nbformat as nbf

ROOT = Path(__file__).resolve().parents[1]
REPO_RAW = "https://raw.githubusercontent.com/MehrdadJalali-AI/stat-ml-teaching-materials/main/Datasets/"
PAGE = "https://mehrdadjalali-ai.github.io/stat-ml-teaching-materials/interactive/Chapter1_Statistical_Foundations_Inference.html"
COLAB = "https://colab.research.google.com/github/MehrdadJalali-AI/stat-ml-teaching-materials/blob/main/"
FOOT = "**Statistics and Machine Learning · Chapter 1 · Prof. Dr. Mehrdad Jalali · SRH University of Applied Sciences Heidelberg**"

LOADER = f'''import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
from pathlib import Path

sns.set_theme(style="whitegrid")
rng = np.random.default_rng(42)          # same random numbers for everybody

def load(name):
    """Find Datasets/<name> in the repository; on Colab read it straight from GitHub."""
    for base in [Path("."), Path("Datasets"), Path("../Datasets"), Path("../../Datasets"), Path("../../../Datasets")]:
        if (base / name).exists():
            return pd.read_csv(base / name)
    return pd.read_csv("{REPO_RAW}" + name)
'''

# A notebook is a list of cells:
#   ("md", text)                    markdown, same in both versions
#   ("code", text)                  code, same in both versions
#   ("todo", student, solution)     code: TODO skeleton for students, full code for instructor
#   ("ans", student, solution)      markdown answer: placeholder for students, model answer for instructor


def build(cells, instructor):
    nb = nbf.v4.new_notebook()
    nb.metadata["kernelspec"] = {"name": "python3", "display_name": "Python 3", "language": "python"}
    out = []
    for c in cells:
        kind = c[0]
        if kind == "md":
            out.append(nbf.v4.new_markdown_cell(c[1].strip()))
        elif kind == "code":
            out.append(nbf.v4.new_code_cell(c[1].strip()))
        elif kind == "todo":
            out.append(nbf.v4.new_code_cell((c[2] if instructor else c[1]).strip()))
        elif kind == "ans":
            txt = ("**Model answer:** " + c[2]) if instructor else ("**Your answer:** " + c[1])
            out.append(nbf.v4.new_markdown_cell(txt.strip()))
    nb.cells = out
    return nb


def header(title, goal, data, who, extra="", colab_path=""):
    colab = f"[![Open in Colab](https://colab.research.google.com/assets/colab-badge.svg)]({COLAB}{colab_path})  \n" if colab_path else ""
    return ("md", f"""# {title}

{colab}**Goal:** {goal}

**Dataset:** {data}

**Who:** {who}

{extra}

{FOOT}  ·  [Interactive study guide]({PAGE})
""")


# ---------------------------------------------------------------------------------------------
# SESSION 3 · LIVE DEMOS · DESCRIPTIVE STATISTICS (penguins)
# ---------------------------------------------------------------------------------------------
DEMO_S3 = [
    header("Session 3 · Live Demos 1.1–1.4 · Describe Your Data in Python",
           "follow the lecturer through four short demos, then solve each **Your turn** cell yourself.",
           "`penguins.csv` — 344 penguins from 3 islands in Antarctica (Palmer Station): species, island, bill, flipper, body mass, sex.",
           "Lecturer codes the demo cells live · you solve the **Your turn** cells individually (5–10 min each). Not graded — this is practice for Lab 1.1.",
           "> **How to use:** run the demo cells while the lecturer explains them. When you see **🟠 Your turn**, stop and write the code yourself.",
           "chapter1/demos/C1_S3_Demos_Descriptive.ipynb"),
    ("md", "## 0 · Setup\nRun this once. `load()` finds the `Datasets/` folder by itself — on Google Colab it reads the file from GitHub."),
    ("code", LOADER + '\ndf = load("penguins.csv")\ndf["sex"] = df["sex"].str.title()        # MALE/FEMALE → Male/Female\nprint("ready:", df.shape)'),

    # Demo 1.1
    ("md", f"""---
## Demo 1.1 · Load and inspect ([study guide]({PAGE}#types))
Before any statistic: **how big is the data, what type is each column, what is missing?**"""),
    ("code", """df.head()"""),
    ("code", """print(df.shape)          # (rows, columns)
df.info()                 # dtypes + non-null counts"""),
    ("code", """# Missing values per column — never skip this line
df.isna().sum()"""),
    ("code", """# Which columns are categorical, which numerical?
categorical = df.select_dtypes(exclude="number").columns.tolist()
numerical   = df.select_dtypes(include="number").columns.tolist()
print("categorical (nominal):", categorical)
print("numerical (continuous):", numerical)
df["species"].value_counts()"""),
    ("md", """### 🟠 Your turn 1.1 (5 min, individual)
1. How many penguins live on each **island**?
2. Which column has the **most missing values** — and how many rows are complete (no missing value at all)?"""),
    ("todo", """# 1. penguins per island
...
# 2. missing values and complete rows
...""",
     """# 1. penguins per island
print(df["island"].value_counts())
# 2. missing values and complete rows
print(df.isna().sum().idxmax(), df.isna().sum().max())
print("complete rows:", len(df.dropna()))"""),

    # Demo 1.2
    ("md", f"""---
## Demo 1.2 · Center and spread ([study guide]({PAGE}#center))
Mean, median, mode → **where** is the data. Variance, SD, range, IQR → **how spread** is it."""),
    ("code", """mass = df["body_mass_g"].dropna()
print(f"mean   = {mass.mean():.1f} g")
print(f"median = {mass.median():.1f} g")
print(f"mode   = {mass.mode().iloc[0]:.1f} g")"""),
    ("code", """print(f"variance = {mass.var():.0f} g²   (unit is squared!)")
print(f"std      = {mass.std():.0f} g")
print(f"range    = {mass.max() - mass.min():.0f} g")
print(f"IQR      = {mass.quantile(.75) - mass.quantile(.25):.0f} g")
df.describe().round(1)"""),
    ("code", """# Summaries per group: the most-used line in data analysis
df.groupby("species")["body_mass_g"].agg(["count", "mean", "median", "std"]).round(1)"""),
    ("code", """# What one wrong value does: a typing error 50 000 g instead of 5 000 g
typo = pd.concat([mass, pd.Series([50000])])
print(f"mean:   {mass.mean():7.1f} → {typo.mean():7.1f}")
print(f"median: {mass.median():7.1f} → {typo.median():7.1f}")
print(f"std:    {mass.std():7.1f} → {typo.std():7.1f}")
print(f"IQR:    {mass.quantile(.75)-mass.quantile(.25):7.1f} → {typo.quantile(.75)-typo.quantile(.25):7.1f}")"""),
    ("md", """### 🟠 Your turn 1.2 (8 min, individual)
1. Compute mean, median, std and IQR of `flipper_length_mm` **per sex**.
2. Which of the four measures would you report if the data might contain typing errors — and why?"""),
    ("todo", """# 1. flipper length per sex
...""",
     """iqr = lambda s: s.quantile(.75) - s.quantile(.25)
df.groupby("sex")["flipper_length_mm"].agg(["mean", "median", "std", iqr]).round(1)"""),
    ("ans", "...", "median and IQR — they are robust: one extreme value barely moves them, while mean and std jump (see the typo demo)."),

    # Demo 1.3
    ("md", f"""---
## Demo 1.3 · Visualize ([study guide]({PAGE}#viz))
Histogram → shape · boxplot → median, IQR, outliers per group · scatter → relationship · bar → categories."""),
    ("code", """fig, axes = plt.subplots(1, 4, figsize=(18, 4))
sns.histplot(df, x="body_mass_g", bins=25, ax=axes[0])
axes[0].axvline(mass.mean(), color="#D9480F", lw=2, label="mean")
axes[0].axvline(mass.median(), color="#0B5E45", lw=2, ls="--", label="median"); axes[0].legend()
sns.boxplot(df, x="species", y="body_mass_g", hue="species", ax=axes[1])
sns.scatterplot(df, x="flipper_length_mm", y="body_mass_g", hue="species", alpha=.7, ax=axes[2])
sns.countplot(df, x="island", hue="species", ax=axes[3])
axes[0].set_title("Histogram"); axes[1].set_title("Boxplot by group")
axes[2].set_title("Scatter"); axes[3].set_title("Counts")
plt.tight_layout(); plt.show()"""),
    ("md", """**Read the figure out loud:** the body-mass histogram has a long right side · Gentoo are clearly heavier · flipper length and body mass rise together · Gentoo live only on Biscoe."""),
    ("md", """### 🟠 Your turn 1.3 (8 min, individual)
Plot a histogram of `bill_length_mm` — first for **all** penguins, then coloured by `species` (`hue=`). What do you see in the first plot that the second one explains?"""),
    ("todo", """fig, axes = plt.subplots(1, 2, figsize=(12, 4))
# TODO: left = all penguins, right = hue="species"
...
plt.tight_layout(); plt.show()""",
     """fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df, x="bill_length_mm", bins=30, ax=axes[0]); axes[0].set_title("all penguins: two peaks")
sns.histplot(df, x="bill_length_mm", hue="species", bins=30, ax=axes[1]); axes[1].set_title("by species")
plt.tight_layout(); plt.show()"""),
    ("ans", "...", "The overall histogram has two peaks (bimodal). Colouring by species shows why: Adelie have short bills, Chinstrap and Gentoo long ones — a mixture of groups, not one population."),

    # Demo 1.4
    ("md", f"""---
## Demo 1.4 · Distributions, skewness and probabilities ([study guide]({PAGE}#dist))
`scipy.stats` gives every distribution the same methods: `.pmf / .pdf` (shape), `.cdf` (P(X ≤ x)), `.rvs` (random numbers)."""),
    ("code", """# Skewness of every numerical column: > 0 long right tail, < 0 long left tail
df.select_dtypes("number").skew().round(3)"""),
    ("code", """# Is a normal model good enough for Gentoo body mass?
g = df.loc[df.species == "Gentoo", "body_mass_g"].dropna()
mu, sigma = g.mean(), g.std()
p_model = 1 - stats.norm.cdf(5500, mu, sigma)
p_data  = (g > 5500).mean()
print(f"P(mass > 5500 g): normal model = {p_model:.3f}   data = {p_data:.3f}")

x = np.linspace(g.min() - 300, g.max() + 300, 300)
plt.hist(g, bins=20, density=True, alpha=.6, label="data")
plt.plot(x, stats.norm.pdf(x, mu, sigma), lw=2.5, label="normal model")
plt.legend(); plt.title("Gentoo body mass vs normal model"); plt.show()"""),
    ("code", """# Discrete distributions — counting things
# Binomial: a nest has 2 eggs, each hatches with p = 0.7 → P(both hatch)?
print("Binomial P(X = 2) =", round(stats.binom.pmf(2, n=2, p=0.7), 3))
# Poisson: a ranger sees on average 3 seals per hour → P(at least 5 in one hour)?
print("Poisson P(X >= 5) =", round(1 - stats.poisson.cdf(4, mu=3), 3))"""),
    ("md", """### 🟠 Your turn 1.4 (8 min, individual)
1. Which numerical column is the **most skewed**? Is that visible in a histogram?
2. A colony loses on average **2 chicks per week** (Poisson). What is P(no chick lost in a week)? And P(more than 4)?"""),
    ("todo", """# 1.
...
# 2.
...""",
     """# 1.
sk = df.select_dtypes("number").skew()
print(sk.idxmax(), round(sk.max(), 3))
# 2.
print("P(X = 0) =", round(stats.poisson.pmf(0, mu=2), 3))
print("P(X > 4) =", round(1 - stats.poisson.cdf(4, mu=2), 3))"""),
    ("md", f"""---
## ✅ Done — next: **Lab 1.1 · Know Your Data** (group work)
Open `chapter1/labs/lab1.1_know_your_data/`. Everything you need is in the four demos above.

Need a refresher? [Interactive study guide]({PAGE})"""),
]

# ---------------------------------------------------------------------------------------------
# SESSION 4 · LIVE DEMOS · INFERENCE (penguins + simulation)
# ---------------------------------------------------------------------------------------------
DEMO_S4 = [
    header("Session 4 · Live Demos 1.5–1.8 · From Sample to Decision in Python",
           "follow the lecturer through sampling, the CLT, confidence intervals, tests and correlation — then solve each **Your turn** cell.",
           "`penguins.csv` (same as Session 3) plus simulated data.",
           "Lecturer codes the demo cells live · you solve the **Your turn** cells individually. Not graded — this is practice for Lab 1.2 and the individual exercise.",
           "> **The one sentence of this session:** a sample tells us about the population — but always with uncertainty, and the tools below put a number on it.",
           "chapter1/demos/C1_S4_Demos_Inference.ipynb"),
    ("md", "## 0 · Setup"),
    ("code", LOADER + '\ndf = load("penguins.csv").dropna()\ndf["sex"] = df["sex"].str.title()\nprint("ready:", df.shape)'),

    # Demo 1.5
    ("md", f"""---
## Demo 1.5 · Sampling and the Central Limit Theorem ([study guide]({PAGE}#clt))"""),
    ("code", """# Simple random vs stratified sample of 30 penguins
srs = df.sample(30, random_state=1)
strat = df.groupby("species", group_keys=False).sample(frac=30 / len(df), random_state=1)
pd.DataFrame({"population": df.species.value_counts(normalize=True),
              "random":     srs.species.value_counts(normalize=True),
              "stratified": strat.species.value_counts(normalize=True)}).round(2)"""),
    ("code", """# CLT: a strongly skewed population (waiting times, exponential)
population = rng.exponential(scale=10, size=100_000)
fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
axes[0].hist(population, bins=60, color="grey"); axes[0].set_title("population (skewed)")
for ax, n in zip(axes[1:], [2, 10, 50]):
    means = rng.choice(population, size=(5000, n)).mean(axis=1)
    ax.hist(means, bins=50, density=True)
    ax.set_title(f"means of n = {n}   SD = {means.std():.2f}   σ/√n = {population.std()/np.sqrt(n):.2f}")
plt.tight_layout(); plt.show()"""),
    ("md", """### 🟠 Your turn 1.5 (5 min, individual)
Repeat the CLT plot with a **uniform** population (`rng.uniform(0, 1, 100_000)`). From which n does the histogram of the means look normal?"""),
    ("todo", """population = ...
# TODO: same loop as above
...""",
     """population = rng.uniform(0, 1, 100_000)
fig, axes = plt.subplots(1, 4, figsize=(18, 3.8))
axes[0].hist(population, bins=60, color="grey"); axes[0].set_title("population (uniform)")
for ax, n in zip(axes[1:], [2, 5, 30]):
    means = rng.choice(population, size=(5000, n)).mean(axis=1)
    ax.hist(means, bins=50, density=True); ax.set_title(f"n = {n}")
plt.tight_layout(); plt.show()"""),

    # Demo 1.6
    ("md", f"""---
## Demo 1.6 · Confidence intervals ([study guide]({PAGE}#ci))
estimate ± t × standard error  →  `stats.t.interval(0.95, df=n-1, loc=mean, scale=sem)`"""),
    ("code", """g = df.loc[df.species == "Gentoo", "body_mass_g"]
m, se = g.mean(), stats.sem(g)
lo, hi = stats.t.interval(0.95, df=len(g) - 1, loc=m, scale=se)
print(f"Gentoo: mean = {m:.0f} g, SE = {se:.0f} g, 95% CI = [{lo:.0f}, {hi:.0f}] g")"""),
    ("code", """# What does "95 %" mean? Draw 100 samples of 20 penguins → 100 intervals
true_mean = df.body_mass_g.mean()
hits = 0
fig, ax = plt.subplots(figsize=(9, 5))
for i in range(100):
    s = df.body_mass_g.sample(20, random_state=i)
    lo, hi = stats.t.interval(0.95, 19, loc=s.mean(), scale=stats.sem(s))
    ok = lo <= true_mean <= hi; hits += ok
    ax.plot([lo, hi], [i, i], color="#2E8B6A" if ok else "#D9480F")
ax.axvline(true_mean, color="black", ls="--")
ax.set_title(f"{hits} of 100 intervals contain the true mean"); plt.show()"""),
    ("md", """### 🟠 Your turn 1.6 (5 min, individual)
Compute the 95 % CI for **Adelie** body mass. Is it wider or narrower than Gentoo's — and why?"""),
    ("todo", """a = ...
...""",
     """a = df.loc[df.species == "Adelie", "body_mass_g"]
lo, hi = stats.t.interval(0.95, len(a) - 1, loc=a.mean(), scale=stats.sem(a))
print(f"Adelie: n = {len(a)}, mean = {a.mean():.0f}, 95% CI = [{lo:.0f}, {hi:.0f}], width = {hi - lo:.0f}")"""),
    ("ans", "...", "Width depends on SD and n: SE = SD/√n. Compare both and explain the difference with these two numbers."),

    # Demo 1.7
    ("md", f"""---
## Demo 1.7 · Hypothesis tests: t-test and ANOVA ([study guide]({PAGE}#tests))
**Recipe:** question → H₀ / H₁ → choose test → statistic + p-value → decision at α = 0.05 → sentence in plain language."""),
    ("code", """# 2 groups → Welch t-test. Q: Are male penguins heavier than female penguins?
male = df.loc[df.sex == "Male", "body_mass_g"]
female = df.loc[df.sex == "Female", "body_mass_g"]
t, p = stats.ttest_ind(male, female, equal_var=False)
print(f"means: male {male.mean():.0f} g, female {female.mean():.0f} g")
print(f"Welch t = {t:.2f}, p = {p:.2e}")
print("decision:", "reject H0" if p < 0.05 else "no evidence against H0")"""),
    ("code", """# 3+ groups → one-way ANOVA. Q: Does flipper length differ between the three species?
groups = [g["flipper_length_mm"] for _, g in df.groupby("species")]
F, p = stats.f_oneway(*groups)
print(df.groupby("species")["flipper_length_mm"].mean().round(1))
print(f"ANOVA F = {F:.1f}, p = {p:.2e}")
sns.boxplot(df, x="species", y="flipper_length_mm", hue="species"); plt.show()"""),
    ("code", """# A result with NO effect looks like this — report it honestly
ad = df[df.species == "Adelie"]
t, p = stats.ttest_ind(ad.loc[ad.island == "Dream", "bill_length_mm"],
                       ad.loc[ad.island == "Torgersen", "bill_length_mm"], equal_var=False)
print(f"Adelie bill length, Dream vs Torgersen: t = {t:.2f}, p = {p:.3f}")
print("→ no evidence of a difference (this does NOT prove they are equal)")"""),
    ("md", """### 🟠 Your turn 1.7 (10 min, individual)
Do **Adelie** and **Chinstrap** penguins differ in `flipper_length_mm`? Write H₀ and H₁, run the right test, and write one sentence."""),
    ("todo", """# H0: ...   H1: ...
...""",
     """# H0: equal mean flipper length   H1: different
a = df.loc[df.species == "Adelie", "flipper_length_mm"]
c = df.loc[df.species == "Chinstrap", "flipper_length_mm"]
t, p = stats.ttest_ind(a, c, equal_var=False)
print(f"Adelie {a.mean():.1f} mm, Chinstrap {c.mean():.1f} mm, t = {t:.2f}, p = {p:.2e}")"""),

    # Demo 1.8
    ("md", f"""---
## Demo 1.8 · Correlation — and a trap ([study guide]({PAGE}#tests))"""),
    ("code", """r, p = stats.pearsonr(df.flipper_length_mm, df.body_mass_g)
rho, p_s = stats.spearmanr(df.flipper_length_mm, df.body_mass_g)
print(f"Pearson r = {r:.3f} (p = {p:.1e})   Spearman ρ = {rho:.3f}")
sns.heatmap(df.select_dtypes("number").corr(), annot=True, fmt=".2f", cmap="RdBu_r", vmin=-1, vmax=1)
plt.show()"""),
    ("code", """# The trap: bill depth vs bill length
r_all, _ = stats.pearsonr(df.bill_length_mm, df.bill_depth_mm)
print(f"all penguins: r = {r_all:.2f}")
sns.lmplot(df, x="bill_length_mm", y="bill_depth_mm", hue="species", height=4, aspect=1.4)
plt.title(f"overall r = {r_all:.2f} — but inside every species?"); plt.show()"""),
    ("md", """### 🟠 Your turn 1.8 (5 min, individual)
Compute r between bill length and bill depth **inside each species**. What happened? (Name: *Simpson's paradox*.)"""),
    ("todo", """for sp, g in df.groupby("species"):
    ...""",
     """for sp, g in df.groupby("species"):
    r, p = stats.pearsonr(g.bill_length_mm, g.bill_depth_mm)
    print(f"{sp:10s} r = {r:.2f}  p = {p:.1e}")"""),
    ("ans", "...", "Overall r is negative, but inside every species it is positive: species is a hidden third variable (confounder). Always look at groups before trusting one correlation."),
    ("md", f"""---
## ✅ Done — next: **Lab 1.2 · From Sample to Decision** (group work) and **Individual Exercise 1**
Open `chapter1/labs/`.  Refresher: [Interactive study guide]({PAGE})"""),
]

# ---------------------------------------------------------------------------------------------
# LAB 1.1 · KNOW YOUR DATA (group)
# ---------------------------------------------------------------------------------------------
LAB11 = [
    header("Lab 1.1 · Know Your Data: Descriptive Statistics & Distributions",
           "describe a real medical dataset with numbers *and* pictures, and judge whether a normal model fits.",
           "`diabetes.csv` — 442 patients, 10 baseline measurements + disease progression after one year (see `Datasets/README.md`).",
           "**Group work (3–5 students)** · start in Session 3 (~60 min) · finish before Session 4.",
           """> **Rules:** replace every `...` / `# TODO` · write every **Your answer** cell in full sentences · at the end *Kernel › Restart & Run All* must work.
>
> **Submit on Moodle (one representative per group):** `Lab1.1_Group<Nr>.zip` = this notebook (.ipynb) + `Lab1.1_Results.pdf` (filled results sheet). A GitHub link alone is **not** accepted.""",
           "chapter1/labs/lab1.1_know_your_data/Lab1.1_KnowYourData.ipynb"),
    ("md", "## 0 · Setup"),
    ("code", LOADER + '''\ndf = load("diabetes.csv")
df["sex"] = df["sex"].astype("category")   # 1 / 2 are labels, not numbers
GROUP_NR = ...                             # TODO: your group number
MEMBERS = ["...", "..."]                   # TODO: all names'''),
    ("md", "## Task 1 · Inspect the data (5 min) → results row 1\nHow many rows and columns? Which variables are **categorical** and which **numerical**? Any missing values?"),
    ("todo", """# TODO: shape, dtypes, missing values, first rows
...""",
     """print(df.shape)
print(df.dtypes)
print("missing values:", df.isna().sum().sum())
df.head()"""),
    ("ans", "...", "442 patients × 11 columns, no missing values. `sex` is categorical (nominal, codes 1/2); the other 10 columns are numerical (continuous)."),
    ("md", "## Task 2 · Central tendency (8 min) → row 2\nCompute mean, median and mode of `bmi`, `bp` and `progression`. For which variable do mean and median differ most — and what does that tell you?"),
    ("todo", """cols = ["bmi", "bp", "progression"]
# TODO: one table with mean, median, mode for each column
...""",
     """cols = ["bmi", "bp", "progression"]
central = pd.DataFrame({
    "mean":   df[cols].mean(),
    "median": df[cols].median(),
    "mode":   df[cols].mode().iloc[0],
}).round(2)
central["mean - median"] = (central["mean"] - central["median"]).round(2)
central"""),
    ("ans", "...", "`progression`: mean 152.1 vs median 140.5 (gap 11.6). A mean above the median means a long right tail — a few patients with very high progression pull the mean up; the median is the better 'typical' value."),
    ("md", "## Task 3 · Dispersion (8 min) → row 3\nCompute variance, standard deviation, range and IQR. Then compare `bp` between the two `sex` groups."),
    ("todo", """# TODO: variance, std, range, IQR for cols
...
# TODO: mean and std of bp per sex group
...""",
     """spread = pd.DataFrame({
    "variance": df[cols].var(),
    "std":      df[cols].std(),
    "range":    df[cols].max() - df[cols].min(),
    "IQR":      df[cols].quantile(0.75) - df[cols].quantile(0.25),
}).round(2)
display(spread)
df.groupby("sex", observed=True)["bp"].agg(["mean", "std", "count"]).round(2)"""),
    ("ans", "...", "Progression varies a lot (SD 77, IQR 124.5); bp has SD 13.8 mmHg. Group 2 has a higher mean bp (98.2 vs 91.5) with a similar spread — whether that gap is real is a question for Lab 1.2."),
    ("md", "## Task 4 · Visualize (12 min) → row 4\nOne figure with three panels: histogram of `progression` (with mean and median lines), boxplot of `bp` by `sex`, scatter of `bmi` vs `progression`. Save it — you need it for the results sheet."),
    ("todo", """fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
# TODO: histogram + mean/median lines on axes[0]
# TODO: boxplot bp by sex on axes[1]
# TODO: scatter bmi vs progression on axes[2]
plt.tight_layout(); plt.savefig("Lab1.1_figure.png", dpi=150); plt.show()""",
     """fig, axes = plt.subplots(1, 3, figsize=(15, 4.2))
sns.histplot(df["progression"], bins=25, ax=axes[0], color="#9FC5B3")
axes[0].axvline(df["progression"].mean(), color="#D9480F", lw=2, label=f"mean = {df['progression'].mean():.1f}")
axes[0].axvline(df["progression"].median(), color="#0B5E45", lw=2, ls="--", label=f"median = {df['progression'].median():.1f}")
axes[0].set_title("Progression: right-skewed"); axes[0].legend()
sns.boxplot(data=df, x="sex", y="bp", ax=axes[1], palette=["#9FC5B3", "#F4B183"], hue="sex", legend=False)
axes[1].set_title("Blood pressure by sex group")
sns.regplot(data=df, x="bmi", y="progression", ax=axes[2], scatter_kws=dict(alpha=.45, color="#1F5AA6"), line_kws=dict(color="#D9480F"))
axes[2].set_title("BMI vs progression")
plt.tight_layout(); plt.savefig("Lab1.1_figure.png", dpi=150); plt.show()"""),
    ("ans", "...", "Histogram: right tail, mean > median. Boxplot: group 2 shifted up, a few outliers. Scatter: higher BMI goes with higher progression, but with large scatter."),
    ("md", "## Task 5 · Distributions & skewness (10 min) → row 5\n(a) Skewness of every numerical column. (b) Assume `bp` is normal with the sample mean and SD: what is P(bp > 110)? Compare with the real share of patients with bp > 110."),
    ("todo", """num = df.select_dtypes("number")
# TODO (a): skewness per column, sorted
...
# TODO (b): normal model vs data for bp > 110
mu, sigma = ..., ...
p_normal = ...
p_data = ...
print(f"normal model: {p_normal:.3f}   data: {p_data:.3f}")""",
     """num = df.select_dtypes("number")
display(num.skew().sort_values(ascending=False).round(3))
mu, sigma = df["bp"].mean(), df["bp"].std()
p_normal = 1 - stats.norm.cdf(110, mu, sigma)
p_data = (df["bp"] > 110).mean()
print(f"normal model: {p_normal:.3f}   data: {p_data:.3f}")"""),
    ("ans", "...", "Most skewed: hdl (0.80). For bp the normal model gives 13.3 % above 110 mmHg, the data 16.3 % — close but it underestimates the upper tail, because bp is slightly right-skewed (0.29)."),
    ("md", "## Task 6 · Interpret (7 min) → row 6\nWrite **three sentences** for a doctor: what is a typical patient, how much do patients vary, and which variable would you be careful with — and why?"),
    ("ans", "...", "A typical patient has BMI ≈ 25.7, blood pressure ≈ 93 mmHg and a progression score ≈ 140 (medians). Patients differ strongly in progression (IQR ≈ 125 points), much less in BMI. Be careful with averages of progression and HDL: both are right-skewed, so the mean overstates the typical patient."),
    ("md", "## ⭐ Task 7 · Challenge (optional, +bonus in participation)\nFind the **two** numerical variables with the strongest relationship (scatter + `df.corr()`), and show them in one plot coloured by `sex`."),
    ("todo", """# TODO (optional)
...""",
     """c = df.select_dtypes("number").corr().abs()
c = c.where(~np.eye(len(c), dtype=bool), 0)       # ignore r = 1 on the diagonal
a, b = c.stack().idxmax(); print(a, b, round(c.loc[a, b], 3))
sns.scatterplot(df, x=a, y=b, hue="sex", alpha=.6); plt.show()"""),
    ("md", """---
### ✔ Before you upload
☐ group number and all names in the setup cell · ☐ *Restart & Run All* works · ☐ every **Your answer** filled · ☐ results sheet filled from your output and exported as PDF · ☐ one ZIP `Lab1.1_Group<Nr>.zip` uploaded on **Moodle** by one representative"""),
]

# ---------------------------------------------------------------------------------------------
# LAB 1.2 · FROM SAMPLE TO DECISION (group)
# ---------------------------------------------------------------------------------------------
LAB12 = [
    header("Lab 1.2 · From Sample to Decision: CLT, Confidence Intervals & Tests",
           "move from describing data to drawing conclusions — simulate the CLT, estimate with uncertainty, and choose the right test.",
           "the same `diabetes.csv` as Lab 1.1.",
           "**Group work (3–5 students)** · start in Session 4 (~60 min) · finish before the next session.",
           """> **Rules:** replace every `...` / `# TODO` · report every test as **statistic, p-value and one plain-language sentence** · *Restart & Run All* must work.
>
> **Submit on Moodle (one representative per group):** `Lab1.2_Group<Nr>.zip` = this notebook + `Lab1.2_Results.pdf`. A GitHub link alone is **not** accepted.""",
           "chapter1/labs/lab1.2_sample_to_decision/Lab1.2_SampleToDecision.ipynb"),
    ("md", "## 0 · Setup"),
    ("code", LOADER + '''\ndf = load("diabetes.csv")
df["sex"] = df["sex"].astype("category")
GROUP_NR = ...                             # TODO
MEMBERS = ["...", "..."]                   # TODO'''),
    ("md", "## Task 1 · See the CLT happen (10 min) → row 1\nTreat the 442 `progression` values as the **population**. Draw 2,000 random samples of size n = 2, 10 and 50, keep each sample mean, and plot the histograms. What happens to the shape and the spread?"),
    ("todo", """population = df["progression"].to_numpy()
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
axes[0].hist(population, bins=25); axes[0].set_title("population")
for ax, n in zip(axes[1:], [2, 10, 50]):
    means = ...   # TODO: 2000 sample means of size n
    ax.hist(means, bins=30); ax.set_title(f"n = {n}, SD = {means.std():.1f}")
plt.tight_layout(); plt.savefig("Lab1.2_clt.png", dpi=150); plt.show()""",
     """population = df["progression"].to_numpy()
fig, axes = plt.subplots(1, 4, figsize=(16, 3.6))
axes[0].hist(population, bins=25, color="grey"); axes[0].set_title("population (skewed)")
for ax, n in zip(axes[1:], [2, 10, 50]):
    means = rng.choice(population, size=(2000, n)).mean(axis=1)
    ax.hist(means, bins=30, density=True)
    ax.set_title(f"n = {n}, SD = {means.std():.1f}  (σ/√n = {population.std()/np.sqrt(n):.1f})")
plt.tight_layout(); plt.savefig("Lab1.2_clt.png", dpi=150); plt.show()"""),
    ("ans", "...", "The population is right-skewed, but the sample means become more symmetric and bell-shaped as n grows, and their spread shrinks like σ/√n (≈ 54 → 24 → 11)."),
    ("md", "## Task 2 · Confidence interval (8 min) → row 2\nCompute a 95 % confidence interval for the mean `bmi`. Write it as one sentence — and say what it does **not** mean."),
    ("todo", """x = df["bmi"]
# TODO: mean, standard error, 95% CI with stats.t.interval
...""",
     """x = df["bmi"]
m, se = x.mean(), stats.sem(x)
lo, hi = stats.t.interval(0.95, df=len(x) - 1, loc=m, scale=se)
print(f"mean BMI = {m:.2f}, SE = {se:.3f}, 95% CI = [{lo:.2f}, {hi:.2f}]")"""),
    ("ans", "...", "We are 95 % confident that the mean BMI of patients like these lies between 25.96 and 26.79. It does not mean that 95 % of patients have a BMI in this range — individual BMIs vary much more (SD 4.4)."),
    ("md", "## Task 3 · t-test: two groups (10 min) → row 3\nDo the two `sex` groups differ in (a) `bp` and (b) `progression`? Write H₀ and H₁, run a Welch t-test for each, report t and p."),
    ("todo", """g1 = df[df["sex"] == 1]; g2 = df[df["sex"] == 2]
# H0: ...   H1: ...
# TODO: stats.ttest_ind(..., equal_var=False) for bp and for progression
...""",
     """g1 = df[df["sex"] == 1]; g2 = df[df["sex"] == 2]
# H0: the two group means are equal   H1: they differ
for col in ["bp", "progression"]:
    t, p = stats.ttest_ind(g2[col], g1[col], equal_var=False)
    print(f"{col:12s} mean1 = {g1[col].mean():6.1f}  mean2 = {g2[col].mean():6.1f}  t = {t:5.2f}  p = {p:.4f}")"""),
    ("ans", "...", "bp: t = 5.25, p < 0.001 → group 2 has higher blood pressure (≈ 6.7 mmHg). progression: t = 0.90, p = 0.37 → no evidence of a difference — which is not the same as proving the groups are equal."),
    ("md", "## Task 4 · ANOVA: three groups (10 min) → row 4\nGroup patients by BMI: normal (< 25), overweight (25–30), obese (≥ 30). Does mean `progression` differ? Show a boxplot and run a one-way ANOVA."),
    ("todo", """df["bmi_group"] = pd.cut(df["bmi"], bins=[0, 25, 30, 100], labels=["normal", "overweight", "obese"], right=False)
# TODO: group means, boxplot, stats.f_oneway(...)
...""",
     """df["bmi_group"] = pd.cut(df["bmi"], bins=[0, 25, 30, 100], labels=["normal", "overweight", "obese"], right=False)
display(df.groupby("bmi_group", observed=True)["progression"].agg(["count", "mean", "std"]).round(1))
groups = [g["progression"] for _, g in df.groupby("bmi_group", observed=True)]
F, p = stats.f_oneway(*groups)
print(f"ANOVA: F = {F:.2f}, p = {p:.2e}")
sns.boxplot(data=df, x="bmi_group", y="progression", hue="bmi_group", legend=False)
plt.title(f"Progression by BMI group (F = {F:.1f})"); plt.savefig("Lab1.2_anova.png", dpi=150); plt.show()"""),
    ("ans", "...", "Mean progression rises from 109 (normal) to 165 (overweight) to 213 (obese); ANOVA F = 86.7, p < 0.001 → at least one group mean differs. ANOVA does not say which pair — a post-hoc test would."),
    ("md", "## Task 5 · Correlation (7 min) → row 5\nPearson's r between `bmi` and `progression` (with p-value and r²). Does a strong r prove that BMI *causes* progression?"),
    ("todo", """# TODO: stats.pearsonr(...)
...""",
     """r, p = stats.pearsonr(df["bmi"], df["progression"])
print(f"r = {r:.3f}, p = {p:.2e}, r² = {r**2:.2f}")"""),
    ("ans", "...", "r = 0.59 (p < 0.001): a moderate-to-strong positive linear relationship; BMI alone accounts for about 34 % of the variance in progression. Correlation is not causation — age, lifestyle or other lab values can drive both."),
    ("md", "## Task 6 · One question, one test, one interpretation (8 min) → row 6\nPick the result you find most useful for a clinic. Write: **Question → Test → Result (numbers) → Meaning → Limitation.**"),
    ("ans", "...", "Question: does disease progression differ by BMI group? → Test: one-way ANOVA (3 independent groups, numerical outcome) → Result: F = 86.7, p < 0.001, means 109 / 165 / 213 → Meaning: patients with higher BMI progress faster on average → Limitation: observational data, no causal claim; group SDs differ (52–75), so a Welch ANOVA would be a useful check."),
    ("md", "## ⭐ Task 7 · Challenge (optional)\nRun Task 3 again with a **non-parametric** test (`stats.mannwhitneyu`). Does your decision change?"),
    ("todo", """# TODO (optional)
...""",
     """for col in ["bp", "progression"]:
    U, p = stats.mannwhitneyu(g2[col], g1[col])
    print(f"{col:12s} U = {U:.0f}, p = {p:.4f}")"""),
    ("md", """---
### ✔ Before you upload
☐ group number and names · ☐ *Restart & Run All* works · ☐ every test reported as statistic + p + sentence · ☐ results sheet as PDF · ☐ one ZIP `Lab1.2_Group<Nr>.zip` on **Moodle**"""),
]

# ---------------------------------------------------------------------------------------------
# INDIVIDUAL EXERCISE 1 (tips)
# ---------------------------------------------------------------------------------------------
EX1 = [
    header("Individual Exercise 1 · One Dataset, One Question, One Test",
           "apply the whole Chapter 1 workflow **on your own** to a new dataset: inspect → describe → visualize → one hypothesis → one test → interpretation.",
           "`tips.csv` — 244 restaurant bills: total bill, tip, sex of payer, smoker, day, time, party size.",
           "**Individual work** · introduced at the end of Session 4 · deadline: before Chapter 2 starts.",
           """> **Submit on Moodle (every student):** `Ex1_<Lastname>_<StudentID>.ipynb` **and** the same notebook exported as HTML or PDF.
> You may also add your GitHub link in the Moodle comment — but the **files must be uploaded**; a link alone is not accepted.
>
> **Grading (part of class participation & activity):** inspection 15 % · descriptive statistics 20 % · figures 20 % · hypothesis + correct test 25 % · interpretation 20 %.""",
           "chapter1/labs/ex1_individual/Ex1_OneQuestionOneTest.ipynb"),
    ("md", "## 0 · Setup"),
    ("code", LOADER + '''\ndf = load("tips.csv")
df["tip_pct"] = 100 * df["tip"] / df["total_bill"]   # tip as % of the bill
NAME, STUDENT_ID = "...", "..."                       # TODO'''),
    ("md", "## Part A · Inspect (15 %)\nShape, data types, missing values. Classify **every** column: nominal, ordinal, discrete or continuous?"),
    ("todo", """# TODO
...""",
     """print(df.shape); df.info(); print(df.isna().sum().sum())"""),
    ("ans", "| column | type |\n|---|---|\n| total_bill | ... |\n| ... | ... |",
     "total_bill, tip, tip_pct: continuous · size: discrete · sex, smoker, time: nominal · day: ordinal (Thu → Sun) or nominal."),
    ("md", "## Part B · Describe (20 %)\nCenter and spread of `tip_pct`, overall and per one categorical column of your choice. Is `tip_pct` skewed?"),
    ("todo", """# TODO
...""",
     """display(df["tip_pct"].describe().round(2))
print("skew:", round(df["tip_pct"].skew(), 2))
df.groupby("smoker")["tip_pct"].agg(["count", "mean", "median", "std"]).round(2)"""),
    ("ans", "...", "Median tip ≈ 15.5 %, mean ≈ 16.1 %; strongly right-skewed (skew ≈ 3.4) because of a few very large tips (max ≈ 71 %); smokers vary much more (SD 8.5 vs 4.0)."),
    ("md", "## Part C · Visualize (20 %)\nAt least **two** figures that support your question (e.g. histogram + boxplot by group). Give each a title."),
    ("todo", """# TODO
...""",
     """fig, axes = plt.subplots(1, 2, figsize=(12, 4))
sns.histplot(df, x="tip_pct", bins=30, ax=axes[0]); axes[0].set_title("Tip % — right-skewed")
sns.boxplot(df, x="day", y="tip_pct", hue="day", order=["Thur", "Fri", "Sat", "Sun"], ax=axes[1]); axes[1].set_title("Tip % by day")
plt.tight_layout(); plt.show()"""),
    ("md", """## Part D · One question, one test (25 %)
Choose **one** question (or ask your own):
1. Do smokers and non-smokers tip a different percentage? → 2 groups
2. Does the tip percentage differ between the days of the week? → 3+ groups
3. Is a larger bill related to a larger tip (in € and in %)? → relationship

Write H₀ and H₁, justify **why** this test fits, run it."""),
    ("md", "**My question:** ...  \n**H₀:** ...  \n**H₁:** ...  \n**Test and why:** ..."),
    ("todo", """# TODO
...""",
     """groups = [g["tip_pct"] for _, g in df.groupby("day")]
F, p = stats.f_oneway(*groups)
print(f"ANOVA tip_pct by day: F = {F:.2f}, p = {p:.3f}")
H, p_k = stats.kruskal(*groups)
print(f"Kruskal–Wallis (robust to skew): H = {H:.2f}, p = {p_k:.3f}")"""),
    ("md", "## Part E · Interpret (20 %)\nFive sentences for a restaurant manager: **Question → Result (numbers) → Meaning → Limitation → Next step.**"),
    ("ans", "...", "Question: does tip % depend on the day? Result: ANOVA F = 0.85, p = 0.47 (Kruskal–Wallis p = 0.61) — no evidence of a difference. Meaning: staffing or menu decisions should not assume weekend guests tip more generously in %. Limitation: 244 bills from one waiter, few Friday bills (19), skewed outcome. Next step: collect more weeks of data and test again."),
    ("md", """---
### ✔ Before you upload
☐ name + student ID in the setup cell · ☐ *Restart & Run All* works · ☐ all five parts done · ☐ `.ipynb` **and** HTML/PDF uploaded on **Moodle**"""),
]

NOTEBOOKS = {
    "chapter1/demos/C1_S3_Demos_Descriptive.ipynb": DEMO_S3,
    "chapter1/demos/C1_S4_Demos_Inference.ipynb": DEMO_S4,
    "chapter1/labs/lab1.1_know_your_data/Lab1.1_KnowYourData.ipynb": LAB11,
    "chapter1/labs/lab1.2_sample_to_decision/Lab1.2_SampleToDecision.ipynb": LAB12,
    "chapter1/labs/ex1_individual/Ex1_OneQuestionOneTest.ipynb": EX1,
}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--instructor-dir", default=str(ROOT / "_instructor"))
    a = ap.parse_args()
    for rel, cells in NOTEBOOKS.items():
        stu = ROOT / rel
        stu.parent.mkdir(parents=True, exist_ok=True)
        nbf.write(build(cells, instructor=False), stu)
        ins = Path(a.instructor_dir) / rel.replace(".ipynb", "_INSTRUCTOR.ipynb")
        ins.parent.mkdir(parents=True, exist_ok=True)
        nbf.write(build(cells, instructor=True), ins)
        print("wrote", rel, "+ instructor version")
