"""
K-Means: benign-distance anomaly detection + cluster-structure analysis.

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
from sklearn.cluster import MiniBatchKMeans
from sklearn.metrics import (adjusted_rand_score, classification_report,
                             normalized_mutual_info_score, silhouette_score)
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
K_LIST = [10, 20, 30, 50]   # candidate k for the benign model (anomaly detection)
K_STRUCT = 30               # k for the cluster-structure analysis (part B)
CLUSTER_ROWS = 300_000      # val rows used to fit the part-B clusters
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


# ======================================================================
# PART A: anomaly detection. Fit on BENIGN train; the score of a flow is its
#         distance to the nearest benign cluster centre.
# ======================================================================
def distance_score(km, X):
    return batched(lambda b: km.transform(b).min(axis=1), X, size=100_000)


rows, models = [], {}
for k in K_LIST:
    km = MiniBatchKMeans(n_clusters=k, batch_size=10_000, n_init=3,
                         random_state=SEED).fit(X_train)
    sil = silhouette_score(X_train, km.labels_, sample_size=20_000, random_state=SEED)
    s = distance_score(km, X_val.iloc[tune_idx])
    rows.append({"k": k, "inertia": round(float(km.inertia_), 1),
                 "silhouette": round(float(sil), 4),
                 "val_roc_auc": round(roc_auc_score(is_att_val[tune_idx], s), 4)})
    models[k] = km
    print(rows[-1])
results = pd.DataFrame(rows)
print("\nElbow / silhouette / validation ROC-AUC per k:")
print(results.to_string(index=False))
best_k = int(results.sort_values("val_roc_auc", ascending=False).iloc[0]["k"])
print("\nBest k (validation ROC-AUC):", best_k)

km = models[best_k]
evaluate_scores(f"K-MEANS ANOMALY DETECTION (k={best_k})",
                distance_score(km, X_val), distance_score(km, X_test))
del models

# ======================================================================
# PART B: cluster structure. Cluster the UNLABELLED mixed val data, then see
#         how the clusters line up with the real attack types on test.
# ======================================================================
def purity(clusters, labels):
    ct = pd.crosstab(clusters, labels)
    return ct.max(axis=1).sum() / ct.values.sum()


v_idx = rng.choice(len(X_val), min(CLUSTER_ROWS, len(X_val)), replace=False)
km_s = MiniBatchKMeans(n_clusters=K_STRUCT, batch_size=10_000, n_init=3,
                       random_state=SEED).fit(X_val.iloc[v_idx])
val_clusters = km_s.labels_
test_clusters = batched(km_s.predict, X_test, size=100_000)

print(f"\n==================== K-MEANS CLUSTER STRUCTURE (k={K_STRUCT}) ====================")
print("Clusters fitted on unlabelled val, assigned to test, compared with TEST labels")
print("Purity :", round(purity(test_clusters, att_test), 4))
print("NMI    :", round(normalized_mutual_info_score(att_test, test_clusters), 4))
print("ARI    :", round(adjusted_rand_score(att_test, test_clusters), 4))
print("\nTest rows per cluster (rows) and attack type (columns):")
print(pd.crosstab(test_clusters, att_test)[class_names])

# SEMI-SUPERVISED: name each cluster by its majority attack in val, then
# classify test flows by their cluster. This uses val labels, so it is not
# purely unsupervised.
cluster_name = pd.crosstab(val_clusters, att_val[v_idx]).idxmax(axis=1)
pred = pd.Series(test_clusters).map(cluster_name).fillna(benign_name).values
print("\n--- Semi-supervised cluster naming (val labels name the clusters) ---")
print(classification_report(att_test, pred, labels=class_names,
                            target_names=class_names, digits=4, zero_division=0))
print("Macro-F1:", round(f1_score(att_test, pred, labels=class_names,
                                  average="macro", zero_division=0), 4))

