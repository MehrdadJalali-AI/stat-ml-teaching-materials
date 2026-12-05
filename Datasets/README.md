# Datasets

| File | Rows × columns | Used in | Source |
|---|---|---|---|
| `penguins.csv` | 344 × 7 | Chapter 1 · lecturer demos 1.1–1.8 | Palmer Station penguins (Gorman, Williams & Fraser 2014), via the `seaborn-data` repository |
| `diabetes.csv` | 442 × 11 | Chapter 1 · group labs 1.1 and 1.2 | Efron et al. (2004), *Annals of Statistics*; distributed with scikit-learn as `load_diabetes` (unscaled values) |
| `tips.csv` | 244 × 7 | Chapter 1 · Individual Exercise 1 | Bryant & Smith (1995), via the `seaborn-data` repository |
| `mpg.csv` | 398 × 9 | Chapter 2 · lecturer demos 2.1–2.8 | Auto MPG (Quinlan 1993, UCI Machine Learning Repository), via the `seaborn-data` repository |
| `house_energy.csv` | 152 × 8 | Chapter 2 · group labs 2.1 and 2.2 | synthetic teaching data, messy on purpose (gaps, duplicates, impossible records) |
| `diamonds_5k.csv` | 5 000 × 10 | Chapter 2 · Individual Exercise 2 | random sample (seed 42) of the `diamonds` data from the `seaborn-data` repository |
| `titanic.csv` | 891 × 15 | Chapter 3 · lecturer demos 3.1–3.8 | Titanic passenger list, via the `seaborn-data` repository |
| `customer_churn.csv` | 1 500 × 10 | Chapter 3 · group labs 3.1 and 3.2 | synthetic teaching data (telecom churn, ~25 % positive, a few gaps) |
| `breast_cancer.csv` | 569 × 31 | Chapter 3 · Individual Exercise 3 | Breast Cancer Wisconsin (Diagnostic), Wolberg et al. (1995); distributed with scikit-learn |
| `wine.csv` | 178 × 14 | Chapter 4 · demos 4.1–4.4 | UCI Wine data (Forina et al.); distributed with scikit-learn |
| `air_passengers.csv` | 144 × 2 | Chapter 4 · demos 4.5–4.8 | Box & Jenkins airline passengers 1949–1960, via the `seaborn-data` repository (`flights`) |
| `customers.csv` | 600 × 8 | Chapter 4 · group lab 4.1 | synthetic teaching data (retail customers, no labels) |
| `energy_demand.csv` | 120 × 3 | Chapter 4 · group lab 4.2 | synthetic teaching data (monthly city electricity demand 2016–2025) |
| `shop_sales.csv` | 96 × 3 | Chapter 4 · Individual Exercise 4 | synthetic teaching data (monthly online-shop sales 2018–2025) |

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

## mpg.csv — columns
`mpg` (target, miles per gallon) · `cylinders` · `displacement` (cu. in.) · `horsepower` (6 missing) · `weight` (lbs) · `acceleration` (s, 0–60 mph) · `model_year` (70–82) · `origin` (usa / europe / japan) · `name` (identifier, never a feature).

## house_energy.csv — columns
`house_size_m2` · `bedrooms` · `building_age_years` · `city` (5 German cities) · `heating_type` · `insulation_grade` (A best … D worst) · `average_temperature_c` · `energy_consumption_kwh` (target, kWh per year).

## diamonds_5k.csv — columns
`carat` · `cut` (Fair < Good < Very Good < Premium < Ideal) · `color` (J worst … D best) · `clarity` (I1 < SI2 < SI1 < VS2 < VS1 < VVS2 < VVS1 < IF) · `depth` · `table` · `price` (target, US $) · `x` · `y` · `z` (mm).

## titanic.csv — columns
`survived` (target, 0/1) · `pclass` · `sex` · `age` (177 missing) · `sibsp` · `parch` · `fare` · `embarked` · and derived or leaky columns that must **not** be features: `class`, `who`, `adult_male`, `deck`, `embark_town`, `alive` (= the target), `alone`.

## customer_churn.csv — columns
`customer_id` (identifier, never a feature) · `senior` (0/1) · `tenure_months` · `contract` (month-to-month / one-year / two-year) · `internet_service` (DSL / Fiber / no internet) · `payment_method` · `monthly_charge` (€) · `total_charges` (€) · `support_calls` · `churn` (target, yes/no).

## breast_cancer.csv — columns
`diagnosis` (target: malignant / benign) · 30 measurements of the cell nuclei: mean, standard error and worst value of radius, texture, perimeter, area, smoothness, compactness, concavity, concave points, symmetry and fractal dimension.

## wine.csv — columns
13 chemical measurements (alcohol, malic_acid, ash, alcalinity_of_ash, magnesium, total_phenols, flavanoids, nonflavanoid_phenols, proanthocyanins, color_intensity, hue, od280_od315_of_diluted_wines, proline) · `cultivar` (A/B/C — hidden from the clustering, used only to check it).

## air_passengers.csv · energy_demand.csv · shop_sales.csv — columns
`month` (YYYY-MM) plus `passengers` (thousands) · `demand_mwh`, `avg_temp_c` · `sales_k_eur`, `marketing_k_eur`.

## customers.csv — columns
`customer_id` (identifier) · `age` · `income_k` (k€, 7 missing) · `visits_per_month` · `online_share` (0–1) · `avg_basket_eur` · `days_since_last_purchase` · `annual_spend_eur`.

Every notebook loads these files with `load("<name>.csv")`: it finds this folder from anywhere inside the repository, and on Google Colab it reads the file directly from GitHub.
