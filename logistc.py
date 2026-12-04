"""
Multiclass Logistic Regression + GridSearch on PC1..PC20.

Reads  : train.csv, val.csv, test.csv  (current folder, made by nf_pipeline.py)
Method : the grid search fits on train and scores on val (PredefinedSplit),
         so the natural-distribution validation set picks the hyperparameters.
         The best model is then refit on train only and evaluated once on test.

pip install pandas numpy scikit-learn
"""
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, recall_score)
from sklearn.model_selection import GridSearchCV, PredefinedSplit

# ----------------------------- CONFIG ---------------------------------
FEATURES = [f"PC{i}" for i in range(1, 21)]
LABEL = "Attack"
CLASS_ORDER = ["benign", "scanning", "dos", "injection", "ddos",
               "password", "xss", "ransomware", "backdoor", "mitm"]

PARAM_GRID = {
    "C": [0.01, 0.1, 1],
    "class_weight": [None, "balanced"],
}
MAX_ITER = 1000
N_JOBS = 2          # raise if you have spare RAM/cores
SEED = 42
# -----------------------------------------------------------------------

# ---- load -------------------------------------------------------------
dtypes = {c: "float32" for c in FEATURES}
train = pd.read_csv("train.csv", dtype=dtypes)
val = pd.read_csv("val.csv", dtype=dtypes)
test = pd.read_csv("test.csv", dtype=dtypes)

# match the requested class names to the exact spelling in the data
actual = {str(c).lower(): c for c in train[LABEL].unique()}
missing = [c for c in CLASS_ORDER if c not in actual]
if missing:
    print(f"WARNING: classes not found in the data: {missing}")
class_names = [actual[c] for c in CLASS_ORDER if c in actual]

X_train, y_train = train[FEATURES], train[LABEL].astype(str)
X_val, y_val = val[FEATURES], val[LABEL].astype(str)
X_test, y_test = test[FEATURES], test[LABEL].astype(str)
print(f"train {X_train.shape}, val {X_val.shape}, test {X_test.shape}")
print("Train class counts:\n", y_train.value_counts(), "\n")

# ---- grid search: fit on train, score on val --------------------------
X_all = pd.concat([X_train, X_val], ignore_index=True)
y_all = pd.concat([y_train, y_val], ignore_index=True)
fold = np.r_[np.full(len(X_train), -1), np.zeros(len(X_val), dtype=int)]

grid = GridSearchCV(
    LogisticRegression(solver="lbfgs", max_iter=MAX_ITER, random_state=SEED),
    param_grid=PARAM_GRID,
    scoring="f1_macro",             # macro-F1 treats every attack type equally
    cv=PredefinedSplit(fold),       # -1 = always train, 0 = validation
    n_jobs=N_JOBS,
    refit=False,                    # we refit on train only, below
    verbose=2,
)
grid.fit(X_all, y_all)
del X_all, y_all

results = pd.DataFrame(grid.cv_results_)[
    ["param_C", "param_class_weight", "mean_test_score", "rank_test_score"]
].sort_values("rank_test_score")
print("\nGrid search results (validation macro-F1):")
print(results.to_string(index=False))
print("\nBest params:", grid.best_params_)

# ---- refit best model on train only -----------------------------------
model = LogisticRegression(solver="lbfgs", max_iter=MAX_ITER,
                           random_state=SEED, **grid.best_params_)
model.fit(X_train, y_train)

# ---- evaluate ---------------------------------------------------------
for name, X, y in (("VALIDATION", X_val, y_val), ("TEST", X_test, y_test)):
    pred = model.predict(X)
    print(f"\n==================== {name} ====================")
    print(classification_report(y, pred, labels=class_names,
                                target_names=class_names, digits=4,
                                zero_division=0))
    print("Macro-F1   :", round(f1_score(y, pred, average="macro"), 4))
    print("Weighted-F1:", round(f1_score(y, pred, average="weighted"), 4))
    print("Per-class recall:")
    print(pd.Series(recall_score(y, pred, labels=class_names, average=None,
                                 zero_division=0), index=class_names).round(4))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(confusion_matrix(y, pred, labels=class_names),
                       index=class_names, columns=class_names))
