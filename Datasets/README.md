# Datasets

| File | Rows × columns | Used in | Source |
|---|---|---|---|
| `penguins.csv` | 344 × 7 | Chapter 1 · lecturer demos 1.1–1.8 | Palmer Station penguins (Gorman, Williams & Fraser 2014), via the `seaborn-data` repository |
| `diabetes.csv` | 442 × 11 | Chapter 1 · group labs 1.1 and 1.2 | Efron et al. (2004), *Annals of Statistics*; distributed with scikit-learn as `load_diabetes` (unscaled values) |
| `tips.csv` | 244 × 7 | Chapter 1 · Individual Exercise 1 | Bryant & Smith (1995), via the `seaborn-data` repository |

## diabetes.csv — columns

| column | meaning | unit |
|---|---|---|
| age | age | years |
| sex | sex, coded 1 / 2 (the source does not say which is which) — **categorical** | category |
| bmi | body-mass index | kg/m² |
| bp | average blood pressure | mmHg |
| tc · ldl · hdl | total cholesterol, low- and high-density lipoproteins | mg/dL |
| tch | total cholesterol / HDL | ratio |
| ltg | log of serum triglycerides | log |
| glucose | blood sugar | mg/dL |
| progression | disease progression one year after baseline | score 25–346 |

## penguins.csv — columns
`species` (Adelie, Chinstrap, Gentoo) · `island` (Biscoe, Dream, Torgersen) · `bill_length_mm` · `bill_depth_mm` · `flipper_length_mm` · `body_mass_g` · `sex` (MALE / FEMALE; 11 missing). Two penguins have no measurements at all.

## tips.csv — columns
`total_bill` (US $) · `tip` (US $) · `sex` of the payer · `smoker` · `day` (Thur–Sun) · `time` (Lunch / Dinner) · `size` (party size).

Every notebook loads these files with `load("<name>.csv")`: it finds this folder from anywhere inside the repository, and on Google Colab it reads the file directly from GitHub.
