# Chapter 1 — Statistical Foundations & Inference · Practical Materials

**Statistics and Machine Learning** — Prof. Dr. Mehrdad Jalali, SRH University of Applied Sciences Heidelberg

Chapter 1 runs over **four sessions of 3 hours**:

| Session | Type | Content | Material |
|---|---|---|---|
| 1 | Theory + in-class activities | Understand your data: types, center, spread, plots, probability | Theory slides (Moodle) |
| 2 | Theory + in-class activities | Make data-driven decisions: distributions, sampling, CLT, CI, tests | Theory slides (Moodle) |
| 3 | **Practical** | Describe your data in Python → **Lab 1.1** (group) | [`demos/C1_S3_Demos_Descriptive.ipynb`](demos/) · [`labs/lab1.1_know_your_data/`](labs/lab1.1_know_your_data/) |
| 4 | **Practical** | From sample to decision in Python → **Lab 1.2** (group) + **Exercise 1** (individual) | [`demos/C1_S4_Demos_Inference.ipynb`](demos/) · [`labs/lab1.2_sample_to_decision/`](labs/lab1.2_sample_to_decision/) · [`labs/ex1_individual/`](labs/ex1_individual/) |

Interactive study guide (one section per concept and per demo): [Chapter 1 page](https://mehrdadjalali-ai.github.io/stat-ml-teaching-materials/interactive/Chapter1_Statistical_Foundations_Inference.html)

## How a practical session works
1. **Demo** — the lecturer codes and explains (you follow in the demo notebook).
2. **Your turn** — the same idea on a new question, alone, 5–10 min (cells marked 🟠).
3. **Lab** — in your group of 3–5, about 60 minutes in class, finished at home.
4. **Moodle** — upload before the deadline.

## Live demos — [`demos/`](demos/)
| Notebook | Demos | Data | Open |
|---|---|---|---|
| `C1_S3_Demos_Descriptive.ipynb` | 1.1 load & inspect · 1.2 center & spread · 1.3 visualize · 1.4 distributions | `penguins.csv` | [Colab](https://colab.research.google.com/github/MehrdadJalali-AI/stat-ml-teaching-materials/blob/main/chapter1/demos/C1_S3_Demos_Descriptive.ipynb) |
| `C1_S4_Demos_Inference.ipynb` | 1.5 sampling & CLT · 1.6 confidence intervals · 1.7 t-test & ANOVA · 1.8 correlation trap | `penguins.csv` | [Colab](https://colab.research.google.com/github/MehrdadJalali-AI/stat-ml-teaching-materials/blob/main/chapter1/demos/C1_S4_Demos_Inference.ipynb) |

## Graded work
| | Who | Data | Files | Submit on Moodle | Deadline |
|---|---|---|---|---|---|
| [Lab 1.1 · Know Your Data](labs/lab1.1_know_your_data/) | group 3–5 | `diabetes.csv` | notebook + `Lab1.1_Results.pptx` | `Lab1.1_Group<Nr>.zip` | before Session 4 |
| [Lab 1.2 · From Sample to Decision](labs/lab1.2_sample_to_decision/) | group 3–5 | `diabetes.csv` | notebook + `Lab1.2_Results.pptx` | `Lab1.2_Group<Nr>.zip` | before the next session |
| [Exercise 1 · One Question, One Test](labs/ex1_individual/) | **individual** | `tips.csv` | notebook | `Ex1_<Lastname>_<StudentID>.ipynb` + HTML/PDF | before Chapter 2 |

## Submission rules
- **Everything is uploaded on Moodle as files.** You may add your GitHub link in the comment field, but a link alone is **not** a submission.
- Group labs: **one representative uploads one ZIP per group** (notebook + results sheet as PDF).
- Individual exercise: **every student** uploads the notebook **and** an HTML/PDF export.
- *Kernel › Restart & Run All* must work; names / group number in the first cell.

## How to work
- **Google Colab:** click a Colab link above, then *File › Save a copy in Drive*. The data are read from GitHub automatically.
- **Jupyter / VS Code:** clone the repository, `pip install -r requirements.txt`, keep the folder structure — `load()` finds `Datasets/` by itself.

[← Back to the course](../README.md)
