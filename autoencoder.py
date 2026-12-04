"""
Neural-network autoencoder (reconstruction error) trained on benign flows only.

Reads  : unsup_train.csv (BENIGN flows only), unsup_val.csv, unsup_test.csv
         (made by unsup_prep.py). Attack labels are NEVER used for training.
Scores : every flow gets an anomaly score (higher = more anomalous).
         The decision threshold is the (1 - TARGET_FPR) quantile of the BENIGN
         validation scores, so it needs no attack labels. Labels are only used
         to measure ROC-AUC / PR-AUC / precision / recall and per-attack rates.
Output : everything is printed to the console, no files are written.

pip install pandas numpy scikit-learn
"""
import numpy as np
import pandas as pd
from sklearn.neural_network import MLPRegressor
from sklearn.metrics import (average_precision_score, confusion_matrix,
                             f1_score, precision_recall_curve,
                             precision_score, recall_score, roc_auc_score)
from sklearn.model_selection import ParameterGrid

# ----------------------------- CONFIG ---------------------------------
LABEL = "Attack"
CLASS_ORDER = ["benign", "scanning", "dos", "injection", "ddos",
               "password", "xss", "ransomware", "backdoor", "mitm"]
SEED = 42
N_JOBS = -1            # threads where the model supports it
TARGET_FPR = 0.05      # share of benign val flows allowed to be flagged
TUNE_ROWS = 200_000    # val rows used to compare hyperparameters (speed)
AE_TRAIN_ROWS = 500_000     # benign rows used for training
MAX_ITER = 100               # max epochs (early stopping usually ends sooner)
PARAM_GRID = {                       # 2*2 = 4 fits; the small middle layer is the bottleneck
    "hidden_layer_sizes": [(32, 16, 32), (32, 16, 8, 16, 32)],
    "alpha": [1e-5, 1e-3],           # L2 penalty
}
# -----------------------------------------------------------------------

# ---- load -------------------------------------------------------------
cols = pd.read_csv("unsup_train.csv", nrows=0).columns
FEATURES = [c for c in cols if c != LABEL]
dtypes = {c: "float32" for c in FEATURES}
X_train = pd.read_csv("unsup_train.csv", dtype=dtypes)[FEATURES]
val = pd.read_csv("unsup_val.csv", dtype=dtypes)
test = pd.read_csv("unsup_test.csv", dtype=dtypes)
X_val, att_val = val[FEATURES], val[LABEL].astype(str).values
X_test, att_test = test[FEATURES], test[LABEL].astype(str).values
del val, test

actual = {str(c).lower(): c for c in np.unique(att_val)}
class_names = [actual[c] for c in CLASS_ORDER if c in actual]
benign_name = actual["benign"]
is_att_val = att_val != benign_name
is_att_test = att_test != benign_name
print(f"train (benign only) {X_train.shape}, val {X_val.shape}, test {X_test.shape}")
print(f"attack share: val {is_att_val.mean():.1%}, test {is_att_test.mean():.1%}\n")

rng = np.random.default_rng(SEED)
tune_idx = rng.choice(len(X_val), min(TUNE_ROWS, len(X_val)), replace=False)


# ---- helpers ----------------------------------------------------------
def batched(fn, X, size=200_000):
    """Apply fn to X in row batches (keeps RAM low) and join the results."""
    return np.concatenate([fn(X.iloc[i:i + size]) for i in range(0, len(X), size)])


def print_binary(tag, y, s, thr):
    pred = s > thr
    fpr = (pred & ~y).sum() / max((~y).sum(), 1)
    print(f"{tag}: precision {precision_score(y, pred, zero_division=0):.4f} | "
          f"recall {recall_score(y, pred, zero_division=0):.4f} | "
          f"F1 {f1_score(y, pred, zero_division=0):.4f} | FPR {fpr:.4f}")
    print(pd.DataFrame(confusion_matrix(y, pred, labels=[False, True]),
                       index=["true benign", "true attack"],
                       columns=["pred benign", "pred attack"]))


def evaluate_scores(title, s_val, s_test):
    """Anomaly-detection report (benign vs attack, plus per-attack rates)."""
    print(f"\n==================== {title} ====================")
    for tag, y, s in (("VALIDATION", is_att_val, s_val), ("TEST", is_att_test, s_test)):
        print(f"{tag}: ROC-AUC {roc_auc_score(y, s):.4f} | "
              f"PR-AUC {average_precision_score(y, s):.4f}")

    # 1) threshold from BENIGN validation scores only (fully unsupervised)
    thr = np.quantile(s_val[~is_att_val], 1 - TARGET_FPR)
    print(f"\nThreshold = {1 - TARGET_FPR:.0%} quantile of benign validation "
          f"scores = {thr:.6g}")
    print_binary("VALIDATION", is_att_val, s_val, thr)
    print_binary("TEST      ", is_att_test, s_test, thr)

    # 2) best-F1 threshold chosen on validation LABELS (oracle, for reference)
    prec, rec, thrs = precision_recall_curve(is_att_val, s_val)
    f1s = 2 * prec * rec / np.maximum(prec + rec, 1e-12)
    best_thr = thrs[np.argmax(f1s[:-1])]
    print(f"\nBest-F1 threshold picked on validation labels = {best_thr:.6g}")
    print_binary("TEST      ", is_att_test, s_test, best_thr)

    # 3) how many flows of each attack type are caught at threshold 1
    rows = []
    for c in class_names:
        if c == benign_name:
            continue
        m = att_test == c
        rows.append({"attack": c, "test rows": int(m.sum()),
                     "detected %": round(100 * (s_test[m] > thr).mean(), 2),
                     "mean score": round(float(s_test[m].mean()), 4)})
    print("\nPer-attack detection rate on TEST (threshold 1):")
    print(pd.DataFrame(rows).to_string(index=False))
    m = att_test == benign_name
    print(f"Benign flows wrongly flagged on TEST: {100 * (s_test[m] > thr).mean():.2f}%")


# ---- benign subsample for training (MLP early stopping holds out 10%) ---
ae_idx = rng.choice(len(X_train), min(AE_TRAIN_ROWS, len(X_train)), replace=False)
X_ae = X_train.iloc[ae_idx]


def make_model(**p):
    return MLPRegressor(activation="relu", solver="adam", learning_rate_init=1e-3,
                        batch_size=1024, max_iter=MAX_ITER, early_stopping=True,
                        validation_fraction=0.1, n_iter_no_change=5,
                        random_state=SEED, **p)


def recon_error(model, X):               # mean squared reconstruction error
    return batched(lambda b: ((b.values - model.predict(b)) ** 2).mean(axis=1),
                   X, size=100_000)


# ---- tune architecture on val (labels used only to compare settings) ---
all_params = list(ParameterGrid(PARAM_GRID))
rows, models = [], {}
for i, params in enumerate(all_params):
    ae = make_model(**params).fit(X_ae, X_ae)      # input = target: autoencoder
    s = recon_error(ae, X_val.iloc[tune_idx])
    rows.append({**{k: str(v) for k, v in params.items()},
                 "epochs": ae.n_iter_,
                 "inner_val_r2": round(float(ae.best_validation_score_), 4)
                 if ae.best_validation_score_ is not None else None,
                 "val_roc_auc": round(roc_auc_score(is_att_val[tune_idx], s), 4)})
    models[i] = ae
    print(f"[{i + 1}/{len(all_params)}]", rows[-1])
results = pd.DataFrame(rows).sort_values("val_roc_auc", ascending=False)
print("\nGrid results (validation ROC-AUC on a val subsample):")
print(results.to_string(index=False))
best_i = int(results.index[0])
print("\nBest params:", all_params[best_i])

ae = models[best_i]
evaluate_scores("AUTOENCODER (reconstruction error)",
                recon_error(ae, X_val), recon_error(ae, X_test))

