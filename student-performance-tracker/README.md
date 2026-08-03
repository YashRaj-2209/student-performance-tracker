# Student Performance Tracker

| Field | Value |
|---|---|
| **Intern ID** | CITS7066 |
| **Full Name** | Yash Raj Singh |
| **No. of Weeks** | 4 |
| **Project Name** | Student Performance Tracker |
| **Project Scope** | Beginner-to-intermediate — Data Science & Analytics track |

## Objective

Analyze student demographic, family, and lifestyle factors to understand what
drives academic performance, and build models that (a) predict a student's
final grade and (b) flag students at risk of failing, so performance can be
**tracked** across the year and interventions planned early.

## Dataset

**Student Performance Data Set** (Mathematics course) — Cortez, P. & Silva, A.
(2008), UCI Machine Learning Repository. 395 students, 30 demographic/family/
school/social attributes, plus three grades on a 0–20 scale (`G1`, `G2`, `G3`
for the 1st period, 2nd period, and final grade). This is a real, publicly
available research dataset, not synthetic data.

Source: https://archive.ics.uci.edu/dataset/320/student+performance

## Folder Structure

```
student-performance-tracker/
├── README.md
├── data/
│   └── student-mat.csv          # raw UCI dataset (semicolon-delimited)
├── notebook/
│   ├── student_performance_tracker.ipynb   # full analysis, pre-run with outputs
│   └── build_notebook.py                   # script that generated the notebook
└── images/
    ├── 01_grade_distributions.png
    ├── 02_grade_progression.png
    ├── 03_correlation_heatmap.png
    ├── 04_studytime_absences.png
    ├── 05_medu_walc.png
    ├── 06_actual_vs_predicted.png
    ├── 07_feature_importance.png
    ├── 08_early_warning_importance.png
    └── 09_confusion_matrix.png
```

## How to Run

1. Open `notebook/student_performance_tracker.ipynb` in Jupyter, VS Code, or
   upload it to Google Colab (upload `data/student-mat.csv` alongside it, or
   adjust the path in the first data-loading cell).
2. Run all cells top to bottom (`Kernel → Restart & Run All`). Requires
   `pandas`, `numpy`, `matplotlib`, `seaborn`, and `scikit-learn`.
3. The notebook already contains real output from a prior run — re-running
   it will simply reproduce the same numbers (all random seeds are fixed).
4. Take screenshots of the notebook running end-to-end and of the key
   charts/output for your submission, per Codtech's guidelines.

## Methodology

1. **Load & inspect** — 395 rows, 33 columns, zero missing values.
2. **EDA** — grade distributions, grade progression G1→G2→G3, a correlation
   heatmap, and how study time / absences / parental education / alcohol use
   relate to final grade.
3. **Preprocessing** — binary/ordinal columns label-encoded, remaining
   nominal columns (`Mjob`, `Fjob`, `reason`, `guardian`) one-hot encoded.
4. **Regression** — Linear Regression vs. Random Forest to predict `G3`.
5. **Early-warning model** — the same Random Forest approach with `G1`/`G2`
   removed, to test whether performance can be predicted *before* any grades
   exist.
6. **At-risk classification** — Logistic Regression flags `G3 < 10` (out of
   20) as "at risk."
7. **Try-it helper** — a small function that takes a new student's raw
   details and returns a predicted grade and risk estimate.

## Key Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Linear Regression (with G1/G2) | 1.65 | 2.38 | 0.72 |
| Random Forest (with G1/G2) | **1.17** | **1.94** | **0.82** |
| Random Forest — early warning (no G1/G2) | 3.05 | 3.84 | 0.28 |

- **At-risk classifier accuracy: 94.9%** (33% of students were below the
  passing threshold in this dataset).
- With prior grades available, `G2` dominates feature importance (~79%);
  without them, **absences and past failures** are the strongest signals —
  the two most actionable levers a school has before any grade is recorded.

Full discussion is in the notebook's final "Conclusions" section.

## Documentation

See the notebook itself — every section has a markdown explanation directly
above the code that produces it, and the Conclusions section at the end
summarizes findings in plain language.
