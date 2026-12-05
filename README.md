# Statistics and Machine Learning

A clean academic repository for the **Statistics and Machine Learning** course.

## Interactive study guides

Open these in your browser. Each page explains the chapter's concepts with worked examples, simulations you can play with, links to the course notebooks and a self-check quiz.

| Chapter | Topic | Open |
|---|---|---|
| 1 | Statistical Foundations & Inference | [Open page](https://mehrdadjalali-ai.github.io/stat-ml-teaching-materials/interactive/Chapter1_Statistical_Foundations_Inference.html) |
| 2 | Machine Learning Foundations & Regression | [Open page](https://mehrdadjalali-ai.github.io/stat-ml-teaching-materials/interactive/Chapter2_ML_Foundations_Regression.html) |
| 3 | Classification, Evaluation & Regularization | [Open page](https://mehrdadjalali-ai.github.io/stat-ml-teaching-materials/interactive/Chapter3_Classification_Evaluation.html) |
| 4 | Unsupervised Learning, Time Series & Reporting | [Open page](https://mehrdadjalali-ai.github.io/stat-ml-teaching-materials/interactive/Chapter4_Unsupervised_TimeSeries_Reporting.html) |

All four: <https://mehrdadjalali-ai.github.io/stat-ml-teaching-materials/interactive/>

Offline: download the `.html` files from the [`interactive/`](interactive/) folder and open them in any browser.

## Repository Goals

- Organize the course material chapter by chapter.
- Provide complete and beginner-friendly (master's level) learning resources for every chapter.
- Separate lecture-support materials from practical lab activities.

## Course Structure

| Chapter | Folder |
|---|---|
| 1 · Statistical Foundations & Inference | [`chapter1/`](chapter1/) — `demos/`, `labs/lab1.1_know_your_data/`, `labs/lab1.2_sample_to_decision/`, `labs/ex1_individual/` |
| 2 · Machine Learning Foundations & Regression | `Week_02_Machine_Learning_Foundations_and_Regression/Lecture_Support/` |
| 3 · Classification, Evaluation & Regularization | `Week_03_Classification_Evaluation_and_Regularization/Lecture_Support/` |
| 4 · Unsupervised Learning, Time Series & Reporting | `Week_04_Unsupervised_Learning_Time_Series_and_Reporting/Lecture_Support/` |
| Interactive study guides | `interactive/` |

Datasets: Chapter 1 uses [`Datasets/`](Datasets/) (penguins, diabetes, tips); Chapters 2–4 still use `data/`. The previous Week 1 notebooks are kept in [`archive/`](archive/).

## How each chapter runs

Every chapter has **two theory sessions** (lecture + short in-class activities, theory slides on Moodle) and **two practical sessions** (lecturer demo → *Your turn* → group lab → Moodle upload).

| Chapter 1 work | Who | Submit on Moodle |
|---|---|---|
| [Lab 1.1 · Know Your Data](chapter1/labs/lab1.1_know_your_data/) | group 3–5 | `Lab1.1_Group<Nr>.zip` |
| [Lab 1.2 · From Sample to Decision](chapter1/labs/lab1.2_sample_to_decision/) | group 3–5 | `Lab1.2_Group<Nr>.zip` |
| [Exercise 1 · One Question, One Test](chapter1/labs/ex1_individual/) | individual | `Ex1_<Lastname>_<StudentID>.ipynb` + HTML/PDF |

All work is submitted **on Moodle as files**; a GitHub link alone is not a submission.

## Chapter 1 Learning Outcomes

1. Distinguish variable types and perform dataset inspection.
2. Compute and interpret descriptive statistics.
3. Use visualizations to understand distributions and outliers.
4. Explain sampling behavior and the Central Limit Theorem.
5. Perform and interpret correlation, t-tests, and ANOVA.

## Environment

Install dependencies:

```bash
pip install -r requirements.txt
```

All notebooks are designed to run in both **Jupyter Notebook** and **Google Colab**.
