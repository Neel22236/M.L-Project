"""
NF-ToN-IoT-v3 pipeline: single script, no intermediate files.

Reads  : NF-ToN-IoT-v3.csv   (current folder)
Writes : train.csv, val.csv, test.csv   (current folder)

Memory strategy (16 GB RAM): the CSV is read twice in chunks.
  Pass 1 keeps only labels + row hashes -> dedup + stratified split + undersampling.
  Pass 2 keeps only the rows that were selected (train is already undersampled).

pip install pandas numpy scikit-learn imbalanced-learn
"""
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE
from sklearn.decomposition import IncrementalPCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ----------------------------- CONFIG ---------------------------------
CSV = "NF-ToN-IoT-v3.csv"
CHUNK = 500_000
SEED = 42

LABEL = "Attack"        # multiclass target (kept in the output files)
BIN_LABEL = "Label"     # binary label (dropped: it leaks the target)
DROP = ["IPV4_SRC_ADDR", "IPV4_DST_ADDR", "L4_SRC_PORT",
        "FLOW_START_MILLISECONDS", "FLOW_END_MILLISECONDS"]

MIN_CLASS_COUNT = 10     # classes rarer than this cannot be split 70/15/15
TRAIN_CAP = 200_000      # max rows per class in TRAIN (undersampling)
SMOTE_TARGET_FRAC = 0.30 # rare classes oversampled up to 30% of TRAIN_CAP
CORR_THRESHOLD = 0.95
TOP_K_FEATURES = 30
USE_PCA = True           # feature extraction (set False to keep original features)
PCA_COMPONENTS = 20
# -----------------------------------------------------------------------


def read_clean_chunks():
    """Yield cleaned chunks; identical in both passes so row order matches."""
    for chunk in pd.read_csv(CSV, chunksize=CHUNK, low_memory=False):
        chunk.columns = chunk.columns.str.strip()
        chunk = chunk.drop(columns=[c for c in DROP if c in chunk.columns])
        yield chunk.replace([np.inf, -np.inf], np.nan)


# ======================================================================
# PASS 1: labels + row hashes only -> dedup, stratified split, undersample
# ======================================================================
hashes, codes = [], []
class_ids = {}                                   # attack name -> integer code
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

# remove exact duplicate rows, and classes too small to split
keep = ~pd.Series(hashes).duplicated().values
del hashes
counts = np.bincount(codes[keep], minlength=len(names))
for c, n in enumerate(counts):
    if 0 < n < MIN_CLASS_COUNT:
        print(f"WARNING: dropping class '{names[c]}' (only {n} rows)")
keep &= counts[codes] >= MIN_CLASS_COUNT
idx = np.flatnonzero(keep)
y = codes[idx]
print("\nClass counts after dedup:")
print(pd.Series(np.bincount(y, minlength=len(names)), index=names), "\n")

# stratified 70 / 15 / 15 on the attack type
idx_tr, idx_tmp, y_tr, y_tmp = train_test_split(
    idx, y, test_size=0.30, stratify=y, random_state=SEED)
idx_val, idx_te, _, _ = train_test_split(
    idx_tmp, y_tmp, test_size=0.50, stratify=y_tmp, random_state=SEED)

# undersample big classes (TRAIN only; val/test keep the natural distribution)
rng = np.random.default_rng(SEED)
kept = []
for c in np.unique(y_tr):
    ids = idx_tr[y_tr == c]
    if len(ids) > TRAIN_CAP:
        ids = rng.choice(ids, TRAIN_CAP, replace=False)
    kept.append(ids)
idx_tr = np.concatenate(kept)

split_id = np.full(total_rows, -1, dtype=np.int8)   # -1 = discarded
split_id[idx_tr], split_id[idx_val], split_id[idx_te] = 0, 1, 2

summary = pd.DataFrame({
    "train": np.bincount(codes[split_id == 0], minlength=len(names)),
    "val": np.bincount(codes[split_id == 1], minlength=len(names)),
    "test": np.bincount(codes[split_id == 2], minlength=len(names)),
}, index=names)
print("Rows per class in each split (train is after undersampling):")
print(summary, "\n")
del codes, idx, y, idx_tr, idx_tmp, y_tr, y_tmp, idx_val, idx_te, keep

# ======================================================================
# PASS 2: re-read CSV, keep only selected rows, route to train/val/test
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
# FIT everything on TRAIN only
# ======================================================================
y_train = train[LABEL]
X = train[feat_cols]

# 1) missing values: train medians
medians = X.median()
X = X.fillna(medians)

# 2) drop constant / near-constant columns
X = X.loc[:, X.var() > 1e-8]

# 3) drop highly correlated columns
corr = X.corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
X = X.drop(columns=[c for c in upper.columns if (upper[c] > CORR_THRESHOLD).any()])
print(f"{X.shape[1]} features after variance + correlation filtering")

# 4) random-forest importance -> keep top K
sample = X.sample(min(len(X), 200_000), random_state=SEED).index
rf = RandomForestClassifier(n_estimators=100, max_depth=20, n_jobs=-1,
                            class_weight="balanced_subsample", random_state=SEED)
rf.fit(X.loc[sample], y_train.loc[sample])
importance = pd.Series(rf.feature_importances_, index=X.columns)
selected = importance.sort_values(ascending=False).head(TOP_K_FEATURES).index.tolist()
print("Selected features:", selected)
X = X[selected]

# 5) scale
scaler = StandardScaler()
Xs = scaler.fit_transform(X).astype("float32")

# 6) SMOTE on rare classes only
cls_counts = y_train.value_counts()
target = int(TRAIN_CAP * SMOTE_TARGET_FRAC)
strategy = {c: target for c, n in cls_counts.items() if 5 < n < target}
if strategy:
    k = min(5, min(cls_counts[c] for c in strategy) - 1)
    Xs, y_res = SMOTE(sampling_strategy=strategy, k_neighbors=k,
                      random_state=SEED).fit_resample(Xs, y_train.values)
else:
    y_res = y_train.values
print("Train class counts after SMOTE:")
print(pd.Series(y_res).value_counts(), "\n")

# 7) feature extraction (IncrementalPCA, fitted in batches)
pca = None
if USE_PCA:
    pca = IncrementalPCA(n_components=PCA_COMPONENTS, batch_size=50_000)
    for i in range(0, len(Xs), 50_000):
        pca.partial_fit(Xs[i:i + 50_000])
    Xs = pca.transform(Xs).astype("float32")
    print(f"PCA explained variance: {pca.explained_variance_ratio_.sum():.3f}")

out_cols = [f"PC{i + 1}" for i in range(Xs.shape[1])] if USE_PCA else selected

# ======================================================================
# WRITE the three CSVs (val/test are transformed and written in batches)
# ======================================================================
FLOAT_FMT = "%.6g"

out = pd.DataFrame(Xs, columns=out_cols)
out[LABEL] = y_res
out.to_csv("train.csv", index=False, float_format=FLOAT_FMT)
print(f"train.csv written ({len(out):,} rows)")
del out, Xs, X, train


def transform_and_write(df, path):
    for i in range(0, len(df), CHUNK):
        part = df.iloc[i:i + CHUNK]
        Xp = part[feat_cols].fillna(medians)[selected]
        Xp = scaler.transform(Xp)
        if pca is not None:
            Xp = pca.transform(Xp)
        o = pd.DataFrame(Xp.astype("float32"), columns=out_cols)
        o[LABEL] = part[LABEL].values
        o.to_csv(path, mode="w" if i == 0 else "a", header=(i == 0),
                 index=False, float_format=FLOAT_FMT)
    print(f"{path} written ({len(df):,} rows)")


transform_and_write(val, "val.csv")
transform_and_write(test, "test.csv")
