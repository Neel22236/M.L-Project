"""
Soft-voting ensemble: Random Forest + XGBoost + LightGBM on PC1..PC20.

Reads  : train.csv, val.csv, test.csv  (current folder; made by nf_pipeline.py)
Method : each model is trained on train ONLY with the best parameters from its
         own grid-search script (edit BEST_PARAMS below). Soft voting averages
         the predicted class probabilities (optionally weighted) and takes the
         class with the highest average. Val and test are never used for
         training and keep their natural class distribution.
Output : everything is printed to the console, no files are written.

pip install pandas numpy scikit-learn xgboost lightgbm
"""
import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (classification_report, confusion_matrix,
                             f1_score, recall_score)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier

# ----------------------------- CONFIG ---------------------------------
FEATURES = [f"PC{i}" for i in range(1, 21)]
LABEL = "Attack"
CLASS_ORDER = ["benign", "scanning", "dos", "injection", "ddos",
               "password", "xss", "ransomware", "backdoor", "mitm"]
SEED = 42
N_JOBS = -1   # threads used by each model (-1 = all cores)

# Vote weights: 1/1/1 = plain soft voting. Change to e.g. 0.2/0.5/0.3 to
# favour a model (tune on the VALIDATION macro-F1 only, never on test).
WEIGHTS = {"Random Forest": 1.0, "XGBoost": 1.0, "LightGBM": 1.0}

# EDIT these after running each grid-search script ("Best params:" line).
BEST_PARAMS = {
    "Random Forest": {"n_estimators": 100, "max_depth": 25,
                      "min_samples_leaf": 2, "max_features": "sqrt",
                      "class_weight": None},
    "XGBoost": {"n_estimators": 300, "max_depth": 10, "learning_rate": 0.1,
                "subsample": 0.8, "colsample_bytree": 0.8},
    "LightGBM": {"n_estimators": 400, "num_leaves": 63, "learning_rate": 0.1,
                 "min_child_samples": 20, "class_weight": None},
}
# -----------------------------------------------------------------------

BUILDERS = {
    "Random Forest": lambda p: RandomForestClassifier(
        random_state=SEED, n_jobs=N_JOBS, **p),
    "XGBoost": lambda p: XGBClassifier(
        tree_method="hist", objective="multi:softprob", eval_metric="mlogloss",
        random_state=SEED, n_jobs=N_JOBS, **p),
    "LightGBM": lambda p: LGBMClassifier(
        random_state=SEED, n_jobs=N_JOBS, verbose=-1, **p),
}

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

# integer-encode labels (required by XGBoost/LightGBM)
le = LabelEncoder().fit(train[LABEL].astype(str))
X_train, y_train = train[FEATURES], le.transform(train[LABEL].astype(str))
X_val, y_val = val[FEATURES], le.transform(val[LABEL].astype(str))
X_test, y_test = test[FEATURES], le.transform(test[LABEL].astype(str))
del train, val, test
print(f"train {X_train.shape}, val {X_val.shape}, test {X_test.shape}")
print("Train class counts:\n",
      pd.Series(le.inverse_transform(y_train), name=LABEL).value_counts(), "\n")

# ---- train each model on train only, keep only its probabilities ------
proba_val, proba_test, importances = {}, {}, {}
for name, params in BEST_PARAMS.items():
    print(f"Training {name} ...")
    model = BUILDERS[name](params)
    if name == "XGBoost":   # balanced sample weights, same as its grid script
        model.fit(X_train, y_train,
                  sample_weight=compute_sample_weight("balanced", y_train))
    else:
        model.fit(X_train, y_train)
    proba_val[name] = model.predict_proba(X_val)
    proba_test[name] = model.predict_proba(X_test)
    imp = pd.Series(model.feature_importances_, index=FEATURES, dtype=float)
    importances[name] = imp / imp.sum()          # normalise so models compare
    del model                                    # free RAM before the next one


# ---- soft voting ------------------------------------------------------
def vote(proba_by_model):
    total = sum(WEIGHTS[n] * p for n, p in proba_by_model.items())
    return total / sum(WEIGHTS.values())


def to_names(proba):
    return le.inverse_transform(np.argmax(proba, axis=1))


# ---- evaluation (same output format as the single-model scripts) ------
def evaluate(title, y_enc, proba):
    y_true = le.inverse_transform(y_enc)
    y_pred = to_names(proba)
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


evaluate("ENSEMBLE VALIDATION", y_val, vote(proba_val))
evaluate("ENSEMBLE TEST", y_test, vote(proba_test))

# ---- does the ensemble beat its members? (macro-F1) -------------------
rows = []
for set_name, y_enc, probas in (("val", y_val, proba_val),
                                ("test", y_test, proba_test)):
    y_true = le.inverse_transform(y_enc)
    scores = {n: f1_score(y_true, to_names(p), average="macro")
              for n, p in probas.items()}
    scores["Soft voting"] = f1_score(y_true, to_names(vote(probas)),
                                     average="macro")
    rows.append(pd.Series(scores, name=f"{set_name} macro-F1"))
print("\nMacro-F1: single models vs soft voting")
print(pd.DataFrame(rows).T.round(4))

# ---- feature importance (mean of the models' normalised importances) --
print("\nFeature importance (mean of the three models, sorted):")
print(pd.DataFrame(importances).mean(axis=1)
      .sort_values(ascending=False).round(4))
