import io, json, base64, contextlib, glob, sys, os

CELLS = []

def md(text):
    CELLS.append(('markdown', text))

def code(text):
    CELLS.append(('code', text))

# ---------------------------------------------------------------- Section 0
md("""# Student Performance Tracker

**Domain:** Data Science & Analytics — Machine Learning Internship (Codtech IT Solutions)

**Goal:** Analyze student demographic, family, and lifestyle data to understand what
drives academic performance, and build models that (a) predict a student's final
grade and (b) flag students who are at risk of failing — so performance can be
tracked and early interventions planned.

**Dataset:** UCI Machine Learning Repository — *Student Performance Data Set*
(Cortez & Silva, 2008), Mathematics course. 395 students, 30 predictor attributes
(demographic, family, school, and social factors) plus three grades on a 0-20
scale: G1 (1st period), G2 (2nd period), G3 (final grade).

**Citation:** P. Cortez and A. Silva. *Using Data Mining to Predict Secondary
School Student Performance.* UCI Machine Learning Repository, 2008.

**Scope level:** Beginner-to-intermediate — clean pandas/EDA workflow plus two
regression models, a no-prior-grades early-warning model, and a simple
classifier, all with plain scikit-learn (no deep learning / hyperparameter
search, kept intentionally simple and readable).""")

code("""import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import (mean_absolute_error, mean_squared_error, r2_score,
                              accuracy_score, classification_report, confusion_matrix)

sns.set_style('whitegrid')
plt.rcParams['figure.figsize'] = (8, 5)
pd.set_option('display.max_columns', None)
pd.set_option('display.width', 120)
""")

# ---------------------------------------------------------------- Section 1
md("## 1. Load & Inspect the Data")

code("""df = pd.read_csv('../data/student-mat.csv', sep=';')
print("Shape:", df.shape)
print()
print(df.head())
""")

code("""print(df.info())
""")

code("""print("Total missing values:", df.isnull().sum().sum())
print()
print(df[['age','studytime','failures','absences','G1','G2','G3']].describe())
""")

# ---------------------------------------------------------------- Section 2
md("## 2. Exploratory Data Analysis")

md("### 2.1 Distribution of grades across the three periods")
code("""fig, axes = plt.subplots(1, 3, figsize=(15, 4))
for ax, col in zip(axes, ['G1', 'G2', 'G3']):
    ax.hist(df[col], bins=15, color='#4C72B0', edgecolor='white')
    ax.set_title(f'Distribution of {col}')
    ax.set_xlabel('Grade (0-20)')
    ax.set_ylabel('Number of students')
plt.tight_layout()
plt.savefig('../images/01_grade_distributions.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close('all')
""")

md("""### 2.2 Grade progression (G1 -> G2 -> G3)

This is the core "tracker" view — how do grades move across the year for
individual students versus the class average?""")
code("""fig, ax = plt.subplots(figsize=(6, 5))
sample = df.sample(40, random_state=42).reset_index(drop=True)
for i in range(len(sample)):
    ax.plot(['G1', 'G2', 'G3'], sample.loc[i, ['G1', 'G2', 'G3']], color='gray', alpha=0.3)
avg = df[['G1', 'G2', 'G3']].mean()
ax.plot(['G1', 'G2', 'G3'], avg, color='#C44E52', linewidth=3, marker='o', label='Class average')
ax.set_ylabel('Grade (0-20)')
ax.set_title('Grade progression across the year (40-student sample)')
ax.legend()
plt.tight_layout()
plt.savefig('../images/02_grade_progression.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close('all')
""")

md("### 2.3 Correlation heatmap of numeric features")
code("""numeric_df = df.select_dtypes(include=[np.number])
plt.figure(figsize=(12, 10))
sns.heatmap(numeric_df.corr(), annot=True, fmt='.2f', cmap='coolwarm', center=0,
            square=True, cbar_kws={'shrink': .7})
plt.title('Correlation heatmap (numeric features)')
plt.tight_layout()
plt.savefig('../images/03_correlation_heatmap.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close('all')
""")

md("### 2.4 Study time and absences vs final grade")
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 5))
sns.boxplot(x='studytime', y='G3', data=df, ax=axes[0], hue='studytime',
            palette='viridis', legend=False)
axes[0].set_title('Weekly study time vs Final Grade')
axes[0].set_xlabel('Study time (1=<2h, 2=2-5h, 3=5-10h, 4=>10h)')

sns.scatterplot(x='absences', y='G3', data=df, ax=axes[1], alpha=0.6)
axes[1].set_title('Absences vs Final Grade')
plt.tight_layout()
plt.savefig('../images/04_studytime_absences.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close('all')
""")

md("### 2.5 Parental education and weekend alcohol consumption")
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 5))
parent_edu = df.groupby('Medu')['G3'].mean()
axes[0].bar(parent_edu.index, parent_edu.values, color='#55A868')
axes[0].set_title("Mother's education level vs avg Final Grade")
axes[0].set_xlabel('Medu (0=none .. 4=higher education)')
axes[0].set_ylabel('Average G3')

alc = df.groupby('Walc')['G3'].mean()
axes[1].bar(alc.index, alc.values, color='#C44E52')
axes[1].set_title('Weekend alcohol consumption vs avg Final Grade')
axes[1].set_xlabel('Walc (1=very low .. 5=very high)')
plt.tight_layout()
plt.savefig('../images/05_medu_walc.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close('all')
""")

# ---------------------------------------------------------------- Section 3
md("""## 3. Data Preprocessing

Binary yes/no columns and simple two-level categoricals are label-encoded;
the remaining nominal columns (`Mjob`, `Fjob`, `reason`, `guardian`) are
one-hot encoded so every model input is numeric.""")

code("""model_df = df.copy()

binary_cols = ['schoolsup', 'famsup', 'paid', 'activities', 'nursery', 'higher', 'internet', 'romantic']
for col in binary_cols:
    model_df[col] = model_df[col].map({'yes': 1, 'no': 0})

model_df['school'] = model_df['school'].map({'GP': 0, 'MS': 1})
model_df['sex'] = model_df['sex'].map({'M': 0, 'F': 1})
model_df['address'] = model_df['address'].map({'U': 0, 'R': 1})
model_df['famsize'] = model_df['famsize'].map({'LE3': 0, 'GT3': 1})
model_df['Pstatus'] = model_df['Pstatus'].map({'T': 0, 'A': 1})

nominal_cols = ['Mjob', 'Fjob', 'reason', 'guardian']
model_df = pd.get_dummies(model_df, columns=nominal_cols, drop_first=True)

print("Encoded feature set shape:", model_df.shape)
print(model_df.dtypes.value_counts())
""")

# ---------------------------------------------------------------- Section 4
md("""## 4. Predicting Final Grades (Regression)

We compare a simple **Linear Regression** against a **Random Forest Regressor**
to predict `G3` using every available feature, including `G1` and `G2`.""")

code("""X = model_df.drop(columns=['G3'])
y = model_df['G3']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

lr = LinearRegression()
lr.fit(X_train, y_train)
lr_pred = lr.predict(X_test)

rf = RandomForestRegressor(n_estimators=200, random_state=42)
rf.fit(X_train, y_train)
rf_pred = rf.predict(X_test)

def report(name, y_true, y_pred):
    mae = mean_absolute_error(y_true, y_pred)
    rmse = mean_squared_error(y_true, y_pred) ** 0.5
    r2 = r2_score(y_true, y_pred)
    print(f"{name:20s}  MAE={mae:5.2f}   RMSE={rmse:5.2f}   R2={r2:5.3f}")

print("Model performance on the held-out test set (20% of students):")
report("Linear Regression", y_test, lr_pred)
report("Random Forest", y_test, rf_pred)
""")

md("### 4.1 Actual vs predicted grades")
code("""fig, axes = plt.subplots(1, 2, figsize=(13, 5))
for ax, pred, name in zip(axes, [lr_pred, rf_pred], ['Linear Regression', 'Random Forest']):
    ax.scatter(y_test, pred, alpha=0.6, color='#4C72B0')
    ax.plot([0, 20], [0, 20], color='red', linestyle='--', label='Perfect prediction')
    ax.set_xlabel('Actual G3')
    ax.set_ylabel('Predicted G3')
    ax.set_title(name)
    ax.legend()
plt.tight_layout()
plt.savefig('../images/06_actual_vs_predicted.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close('all')
""")

md("### 4.2 Which features matter most?")
code("""importances = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(8, 6))
importances.sort_values().plot(kind='barh', color='#55A868')
plt.title('Top 10 most important features (Random Forest, with G1 & G2)')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('../images/07_feature_importance.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close('all')
print(importances)
""")

# ---------------------------------------------------------------- Section 5
md("""## 5. Early-Warning Model (No Prior Grades)

The model above leans heavily on `G1`/`G2` — but by the time a student has two
grades in, a teacher often already knows how they're doing. The more useful
"tracker" question is: **can we flag a student at the very start of the year,
before any grades exist?** Here we drop `G1` and `G2` entirely.""")

code("""X_early = model_df.drop(columns=['G3', 'G1', 'G2'])
y_early = model_df['G3']

X_train2, X_test2, y_train2, y_test2 = train_test_split(X_early, y_early, test_size=0.2, random_state=42)

rf_early = RandomForestRegressor(n_estimators=200, random_state=42)
rf_early.fit(X_train2, y_train2)
early_pred = rf_early.predict(X_test2)

print("Early-warning model (no prior grades available):")
report("RF (no G1/G2)", y_test2, early_pred)
""")

code("""importances_early = pd.Series(rf_early.feature_importances_, index=X_early.columns).sort_values(ascending=False).head(10)
plt.figure(figsize=(8, 6))
importances_early.sort_values().plot(kind='barh', color='#8172B2')
plt.title('Top 10 features for the early-warning model (no grades used)')
plt.xlabel('Importance')
plt.tight_layout()
plt.savefig('../images/08_early_warning_importance.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close('all')
print(importances_early)
""")

# ---------------------------------------------------------------- Section 6
md("""## 6. At-Risk Classification

Beyond predicting an exact grade, a tracker is often more useful as a simple
flag: is this student **at risk of failing** (`G3 < 10` out of 20)? We frame
this as a binary classification problem with Logistic Regression.""")

code("""model_df['at_risk'] = (model_df['G3'] < 10).astype(int)
print("Share of students at risk (G3 < 10):", round(model_df['at_risk'].mean(), 3))

X_clf = model_df.drop(columns=['G3', 'at_risk'])
y_clf = model_df['at_risk']

X_train3, X_test3, y_train3, y_test3 = train_test_split(
    X_clf, y_clf, test_size=0.2, random_state=42, stratify=y_clf)

logreg = LogisticRegression(max_iter=3000)
logreg.fit(X_train3, y_train3)
clf_pred = logreg.predict(X_test3)

print("At-risk classification accuracy:", round(accuracy_score(y_test3, clf_pred), 3))
print()
print(classification_report(y_test3, clf_pred, target_names=['Pass', 'At risk']))
""")

code("""cm = confusion_matrix(y_test3, clf_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=['Pass', 'At risk'], yticklabels=['Pass', 'At risk'])
plt.title('Confusion Matrix - At-risk classifier')
plt.ylabel('Actual')
plt.xlabel('Predicted')
plt.tight_layout()
plt.savefig('../images/09_confusion_matrix.png', dpi=120, bbox_inches='tight')
plt.show()
plt.close('all')
""")

# ---------------------------------------------------------------- Section 7
md("""## 7. Try It: Predict a New Student

A small helper function that wraps the trained models so a new student's raw
details can be typed in directly, the way a real tracker tool would be used.""")

code("""def predict_performance(new_student: dict):
    \"\"\"Given a dict of raw feature values (same columns as the original
    dataset, minus G3), returns the predicted final grade and estimated
    risk of failing using the models trained above.\"\"\"
    input_df = pd.DataFrame([new_student])

    for col in binary_cols:
        input_df[col] = input_df[col].map({'yes': 1, 'no': 0})
    input_df['school'] = input_df['school'].map({'GP': 0, 'MS': 1})
    input_df['sex'] = input_df['sex'].map({'M': 0, 'F': 1})
    input_df['address'] = input_df['address'].map({'U': 0, 'R': 1})
    input_df['famsize'] = input_df['famsize'].map({'LE3': 0, 'GT3': 1})
    input_df['Pstatus'] = input_df['Pstatus'].map({'T': 0, 'A': 1})
    input_df = pd.get_dummies(input_df, columns=nominal_cols, drop_first=True)

    grade_input = input_df.reindex(columns=X.columns, fill_value=0)
    risk_input = input_df.reindex(columns=X_clf.columns, fill_value=0)

    pred_grade = rf.predict(grade_input)[0]
    risk_prob = logreg.predict_proba(risk_input)[0][1]

    print(f"Predicted final grade (G3): {pred_grade:.1f} / 20")
    print(f"Estimated risk of failing: {risk_prob * 100:.1f}%")
    return pred_grade, risk_prob


# Example: an existing student's profile, but with low study time and high absences
example_student = df.drop(columns=['G3']).iloc[0].to_dict()
example_student['studytime'] = 1
example_student['absences'] = 20
print("Example student (low study time, high absences):")
_ = predict_performance(example_student)
""")

# ---------------------------------------------------------------- run + build
namespace = {}
notebook_cells = []
exec_count = 0
all_stdout = []

os.makedirs('../images', exist_ok=True)

for kind, content in CELLS:
    if kind == 'markdown':
        notebook_cells.append({
            "cell_type": "markdown",
            "metadata": {},
            "source": content.splitlines(keepends=True)
        })
        continue

    exec_count += 1
    existing_imgs = set(glob.glob('../images/*.png'))
    buf = io.StringIO()
    outputs = []
    try:
        with contextlib.redirect_stdout(buf):
            exec(content, namespace)
    except Exception as e:
        import traceback
        tb = traceback.format_exc()
        outputs.append({
            "output_type": "error",
            "ename": type(e).__name__,
            "evalue": str(e),
            "traceback": [tb]
        })
        print(f"!!! ERROR in cell {exec_count}: {e}", file=sys.stderr)
        print(tb, file=sys.stderr)

    stdout_text = buf.getvalue()
    if stdout_text:
        outputs.append({
            "output_type": "stream",
            "name": "stdout",
            "text": stdout_text.splitlines(keepends=True)
        })
        all_stdout.append(f"--- Cell {exec_count} ---\n{stdout_text}")

    new_imgs = sorted(set(glob.glob('../images/*.png')) - existing_imgs)
    for img_path in new_imgs:
        with open(img_path, 'rb') as f:
            img_b64 = base64.b64encode(f.read()).decode('ascii')
        outputs.append({
            "output_type": "display_data",
            "data": {"image/png": img_b64},
            "metadata": {}
        })

    notebook_cells.append({
        "cell_type": "code",
        "execution_count": exec_count,
        "metadata": {},
        "outputs": outputs,
        "source": content.splitlines(keepends=True)
    })

notebook = {
    "cells": notebook_cells,
    "metadata": {
        "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"},
        "language_info": {"name": "python", "version": "3.11", "mimetype": "text/x-python",
                           "file_extension": ".py"}
    },
    "nbformat": 4,
    "nbformat_minor": 5
}

with open('student_performance_tracker.ipynb', 'w') as f:
    json.dump(notebook, f, indent=1)

with open('../run_log.txt', 'w') as f:
    f.write('\n'.join(all_stdout))

print("DONE. Notebook cells:", len(notebook_cells), " | code cells executed:", exec_count)
