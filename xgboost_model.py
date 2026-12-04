"""
XGBoost + GridSearchCV on PC1..PC20 (multiclass network-attack detection).

Reads  : train.csv, val.csv, test.csv  (current folder; made by nf_pipeline.py)
Method : the grid search fits every candidate on train and scores it on val
         (PredefinedSplit, scoring = macro-F1). The best parameters are then
         refit on train ONLY and evaluated once on test. Val is never used
         for training and val/test keep their natural class distribution.
Output : everything is printed to the console, no files are written.

pip install pandas numpy scikit-learn xgboost
"""
import numpy as np
import pandas as pd
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, recall_score)
from sklearn.model_selection import GridSearchCV, PredefinedSplit
from sklearn.preprocessing import LabelEncoder

# ----------------------------- CONFIG ---------------------------------
FEATURES = [f"PC{i}" for i in range(1, 21)]
LABEL = "Attack"
CLASS_ORDER = ["benign", "scanning", "dos", "injection", "ddos",
               "password", "xss", "ransomware", "backdoor", "mitm"]
SEED = 42
N_JOBS = -1   # threads used by XGBoost (-1 = all cores)

PARAM_GRID = {                      # 2*2*2*1*2 = 16 fits
    "n_estimators": [150, 300],
    "max_depth": [6, 10],
    "learning_rate": [0.1, 0.2],
    "subsample": [0.8],
    "colsample_bytree": [0.8, 1.0],
}
# -----------------------------------------------------------------------


def make_model(**params):
    return XGBClassifier(tree_method="hist", objective="multi:softprob",
                         eval_metric="mlogloss", random_state=SEED,
                         n_jobs=N_JOBS, **params)


# ---- load -------------------------------------------------------------
dtypes = {c: "float32" for c in FEATURES}
train = pd.read_csv("train.csv", dtype=dtypes)
val = pd.read_csv("val.csv", dtype=dtypes)
test = pd.read_csv("test.csv", dtype=dtypes)

# match the requested class names to the exact spelling in the data
actual = {str(c).lower(): c for c in train[LABEL].unique()}
missing = [c for c in CLASS_ORDER if c not in actual]
if missing:
    print(f"WARNING: classes not found in train.csv: {missing}")
class_names = [actual[c] for c in CLASS_ORDER if c in actual]

# integer-encode labels (required by XGBoost/LightGBM, harmless for the rest)
le = LabelEncoder().fit(train[LABEL].astype(str))
X_train, y_train = train[FEATURES], le.transform(train[LABEL].astype(str))
X_val, y_val = val[FEATURES], le.transform(val[LABEL].astype(str))
X_test, y_test = test[FEATURES], le.transform(test[LABEL].astype(str))
del train, val, test
print(f"train {X_train.shape}, val {X_val.shape}, test {X_test.shape}")
print("Train class counts:\n",
      pd.Series(le.inverse_transform(y_train), name=LABEL).value_counts(), "\n")

# balanced sample weights (computed from train only); val rows get weight 1
# but are never used for fitting because they are the validation fold
w_train = compute_sample_weight("balanced", y_train)
FIT_KW_ALL = {"sample_weight": np.r_[w_train, np.ones(len(X_val))]}
FIT_KW_TRAIN = {"sample_weight": w_train}

# ---- grid search: fit on train, score on val --------------------------
X_all = pd.concat([X_train, X_val], ignore_index=True)
y_all = np.r_[y_train, y_val]
fold = np.r_[np.full(len(X_train), -1), np.zeros(len(X_val), dtype=int)]

grid = GridSearchCV(
    make_model(),
    param_grid=PARAM_GRID,
    scoring="f1_macro",           # every attack type counts equally
    cv=PredefinedSplit(fold),     # -1 = always train, 0 = validation
    n_jobs=1,
    refit=False,                  # refit on train only, below
    verbose=2,
)
grid.fit(X_all, y_all, **FIT_KW_ALL)
del X_all, y_all

cols = ["rank_test_score", "mean_test_score"] + [f"param_{k}" for k in PARAM_GRID]
results = pd.DataFrame(grid.cv_results_)[cols].sort_values("rank_test_score")
print("\nGrid search results (validation macro-F1):")
print(results.to_string(index=False))
print("\nBest params:", grid.best_params_)

# ---- refit best model on train only -----------------------------------
model = make_model(**grid.best_params_)
model.fit(X_train, y_train, **FIT_KW_TRAIN)

# ---- evaluation (same output format as logistic_regression.py) -------- -------------------------------------------------------
def evaluate(title, X, y_enc):
    y_true = le.inverse_transform(y_enc)
    y_pred = le.inverse_transform(np.asarray(model.predict(X)).astype(int))
    print(f"\n==================== {title} ====================")
    print(classification_report(y_true, y_pred, labels=class_names,
                                target_names=class_names, digits=4,
                                zero_division=0))
    print("Macro-F1   :", round(f1_score(y_true, y_pred, average="macro"), 4))
    print("Weighted-F1:", round(f1_score(y_true, y_pred, average="weighted"), 4))
    print("Per-class recall:")
    print(pd.Series(recall_score(y_true, y_pred, labels=class_names,
                                 average=None, zero_division=0),
                    index=class_names).round(4))
    print("Confusion matrix (rows = true, columns = predicted):")
    print(pd.DataFrame(confusion_matrix(y_true, y_pred, labels=class_names),
                       index=class_names, columns=class_names))


evaluate("VALIDATION", X_val, y_val)
evaluate("TEST", X_test, y_test)

# ---- feature importance -----------------------------------------------
print("\nFeature importance (sorted):")
print(pd.Series(model.feature_importances_, index=FEATURES)
      .sort_values(ascending=False).round(4))
