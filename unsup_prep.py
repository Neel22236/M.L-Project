"""
Data preparation for UNSUPERVISED models (Isolation Forest, K-Means, autoencoder).

Reads  : NF-ToN-IoT-v3.csv   (current folder)
Writes : unsup_train.csv  -> BENIGN flows only (real rows, no SMOTE, no label use)
         unsup_val.csv    -> natural mixed distribution (benign + all attacks)
         unsup_test.csv   -> natural mixed distribution (benign + all attacks)

Key differences from nf_pipeline.py:
  * train = benign only; the scaler / PCA / filters are fit on benign train only
  * no SMOTE, no undersampling of the attacks, no label-based feature selection
  * heavy-tailed columns get log1p + percentile clipping before scaling
  * coded columns (protocol, L7 protocol) are one-hot encoded
  * the same stratified 70/15/15 split and deduplication as before
Only the "Attack" column is kept as a label, for evaluation (never a feature).

Memory (16 GB RAM): the CSV is read twice in chunks (labels first, rows second).

pip install pandas numpy scikit-learn
"""
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ----------------------------- CONFIG ---------------------------------
CSV = "NF-ToN-IoT-v3.csv"
CHUNK = 500_000
SEED = 42

LABEL = "Attack"
BIN_LABEL = "Label"     # dropped (it is the binary target)
DROP = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT",
        "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS", "DNS_QUERY_ID"]
ONEHOT_COLS = ["PROTOCOL", "L7_PROTO"]   # coded columns -> one-hot
MAX_CATEGORIES = 15      # keep the most frequent values per coded column

MIN_CLASS_COUNT = 10     # classes rarer than this cannot be split 70/15/15
BENIGN_CAP = 1_000_000   # max benign rows kept for training
SKEW_THRESHOLD = 2.0     # non-negative columns with skew above this get log1p
CLIP_QUANTILE = 0.999    # clip every feature at this train percentile
CORR_THRESHOLD = 0.95
USE_PCA = False          # set True to feed PCA components instead
PCA_COMPONENTS = 20
# -----------------------------------------------------------------------


def read_clean_chunks():
    """Yield cleaned chunks; identical in both passes so row order matches."""
    for chunk in pd.read_csv(CSV, chunksize=CHUNK, low_memory=False):
        chunk.columns = chunk.columns.str.strip()
        chunk = chunk.drop(columns=[c for c in DROP if c in chunk.columns])
        yield chunk.replace([np.inf, -np.inf], np.nan)


# ======================================================================
# PASS 1: labels + row hashes only -> dedup, stratified split, benign train
# ======================================================================
hashes, codes = [], []
class_ids = {}
for i, chunk in enumerate(read_clean_chunks()):
    hashes.append(pd.util.hash_pandas_object(chunk, index=False).values)
    lab = chunk[LABEL].astype(str)
    for v in lab.unique():
        class_ids.setdefault(v, len(class_ids))
    codes.append(lab.map(class_ids).values.astype(np.int16))
    print(f"pass 1: chunk {i} ({len(chunk):,} rows)")

hashes = np.concatenate(hashes)
codes = np.concatenate(codes)
names = list(class_ids)
total_rows = len(codes)

benign_code = [c for n, c in class_ids.items() if n.lower() == "benign"]
if not benign_code:
    raise SystemExit(f"No 'benign' class found in column {LABEL}: {names}")
benign_code = benign_code[0]

keep = ~pd.Series(hashes).duplicated().values
del hashes
counts = np.bincount(codes[keep], minlength=len(names))
for c, n in enumerate(counts):
    if 0 < n < MIN_CLASS_COUNT:
        print(f"WARNING: dropping class '{names[c]}' (only {n} rows)")
keep &= counts[codes] >= MIN_CLASS_COUNT
idx = np.flatnonzero(keep)
y = codes[idx]

idx_tr, idx_tmp, y_tr, y_tmp = train_test_split(
    idx, y, test_size=0.30, stratify=y, random_state=SEED)
idx_val, idx_te, _, _ = train_test_split(
    idx_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

# TRAIN = benign rows of the train split only (attacks are never trained on)
idx_tr = idx_tr[y_tr == benign_code]
if len(idx_tr) > BENIGN_CAP:
    idx_tr = np.random.default_rng(SEED).choice(idx_tr, BENIGN_CAP, replace=False)

split_id = np.full(total_rows, -1, dtype=np.int8)
split_id[idx_tr], split_id[idx_val], split_id[idx_te] = 0, 1, 2

summary = pd.DataFrame({
    "train": np.bincount(codes[split_id == 0], minlength=len(names)),
    "val": np.bincount(codes[split_id == 1], minlength=len(names)),
    "test": np.bincount(codes[split_id == 2], minlength=len(names)),
}, index=names)
print("\nRows per class in each split (train = benign only):")
print(summary, "\n")
del codes, idx, y, idx_tr, idx_tmp, y_tr, y_tmp, idx_val, idx_te, keep

# ======================================================================
# PASS 2: re-read CSV, keep the selected rows
# ======================================================================
parts = {0: [], 1: [], 2: []}
offset = 0
for i, chunk in enumerate(read_clean_chunks()):
    s = split_id[offset:offset + len(chunk)]
    offset += len(chunk)
    chunk = chunk.drop(columns=[BIN_LABEL], errors="ignore")
    chunk[LABEL] = chunk[LABEL].astype(str)
    feat_cols = [c for c in chunk.columns if c != LABEL]
    for c in feat_cols:
        chunk[c] = pd.to_numeric(chunk[c], errors="coerce").astype("float32")
    for k in parts:
        sub = chunk[s == k]
        if len(sub):
            parts[k].append(sub)
    print(f"pass 2: chunk {i}")

train = pd.concat(parts[0], ignore_index=True)
val = pd.concat(parts[1], ignore_index=True)
test = pd.concat(parts[2], ignore_index=True)
del parts, split_id

# ======================================================================
# FIT every transformation on BENIGN TRAIN only
# ======================================================================
onehot_cols = [c for c in ONEHOT_COLS if c in feat_cols]
num_cols = [c for c in feat_cols if c not in onehot_cols]
medians = train[feat_cols].median()

# most frequent values of each coded column (unseen values -> all zeros)
categories = {c: train[c].value_counts().head(MAX_CATEGORIES).index.tolist()
              for c in onehot_cols}

# log1p only for non-negative, strongly skewed columns
tmp = train[num_cols].fillna(medians[num_cols])
skew = tmp.skew()
log_cols = [c for c in num_cols if tmp[c].min() >= 0 and skew[c] > SKEW_THRESHOLD]
print(f"log1p applied to {len(log_cols)} of {len(num_cols)} numeric columns")
del tmp


def base_numeric(df):
    X = df[num_cols].fillna(medians[num_cols]).astype("float32")
    if log_cols:
        X[log_cols] = np.log1p(X[log_cols].clip(lower=0))
    return X


upper = base_numeric(train).quantile(CLIP_QUANTILE)   # clip limits (train only)


def prepare(df):
    """Raw rows -> numeric frame (log, clip, one-hot) with fixed column order."""
    X = base_numeric(df).clip(upper=upper, axis=1)
    for c in onehot_cols:
        for v in categories[c]:
            X[f"{c}_{int(v)}"] = (df[c] == v).astype("float32").values
    return X


Xtr = prepare(train)
all_cols = Xtr.columns.tolist()

# drop constant and highly correlated columns (no labels involved)
kept = Xtr.columns[Xtr.var() > 1e-8].tolist()
corr = Xtr[kept].corr().abs()
upper_tri = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
kept = [c for c in kept if not (upper_tri[c] > CORR_THRESHOLD).any()]
print(f"{len(kept)} features kept out of {len(all_cols)}")

scaler = StandardScaler()
Xs = scaler.fit_transform(Xtr[kept]).astype("float32")
pca = None
if USE_PCA:
    pca = PCA(n_components=PCA_COMPONENTS, random_state=SEED)
    Xs = pca.fit_transform(Xs).astype("float32")
    print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")
out_cols = [f"PC{i + 1}" for i in range(Xs.shape[1])] if USE_PCA else kept

# ======================================================================
# WRITE the three CSVs
# ======================================================================
FLOAT_FMT = "%.6g"

out = pd.DataFrame(Xs, columns=out_cols)
out[LABEL] = train[LABEL].values
out.to_csv("unsup_train.csv", index=False, float_format=FLOAT_FMT)
print(f"unsup_train.csv written ({len(out):,} rows, benign only)")
del out, Xs, Xtr, train


def transform_and_write(df, path):
    for i in range(0, len(df), CHUNK):
        part = df.iloc[i:i + CHUNK]
        Xp = scaler.transform(prepare(part)[kept])
        if pca is not None:
            Xp = pca.transform(Xp)
        o = pd.DataFrame(Xp.astype("float32"), columns=out_cols)
        o[LABEL] = part[LABEL].values
        o.to_csv(path, mode="w" if i == 0 else "a", header=(i == 0),
                 index=False, float_format=FLOAT_FMT)
    print(f"{path} written ({len(df):,} rows)")


transform_and_write(val, "unsup_val.csv")
transform_and_write(test, "unsup_test.csv")
