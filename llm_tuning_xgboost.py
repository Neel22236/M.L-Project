"""
LLM-guided hyperparameter tuning of XGBoost with a LOCAL model (Ollama + qwen3:4b).

Reads  : train.csv, val.csv, test.csv  (current folder; PC1..PC20 + Attack)
Writes : tuning_log.jsonl (one JSON line per event, set LOG_FILE = None to disable)

How the loop works
  * Python owns the loop, the data, the metrics and every rule. The LLM never sees
    raw data or test labels; it only reads a short metric summary and picks ONE
    action from a fixed menu (e.g. MORE_REGULARIZATION). Python turns the action
    into concrete parameter values, checks them and trains the model.
  * Each round: train on TRAIN -> score on TRAIN and VALIDATION -> print metrics ->
    ask the LLM what to change -> repeat. The TEST set is never used while tuning.
  * Stop: MAX_ITERS, no validation gain for PATIENCE rounds, or the LLM asks to
    stop (Python accepts it only after MIN_ITERS rounds).
  * TEST protocol (at most 2 runs):
      run 1 = best validation configuration, final verification.
      Good result -> done. Bad result (big drop vs validation) -> the LLM gets ONE
      retry: it only learns that the test failed (never the test numbers) and picks
      one pre-approved, validated, simpler candidate. That candidate must still be
      within RETRY_VAL_MARGIN of the best validation score. Then test run 2 = final.
  * If Ollama or the model is unavailable, or its answer is invalid, a rule-based
    fallback picks the action, so the loop never stalls.

Setup:  ollama pull qwen3:4b      (Ollama server must be running)
        pip install pandas numpy scikit-learn xgboost ollama   (ollama brings pydantic)
"""
import numpy as np
import pandas as pd
from sklearn.metrics import (accuracy_score, f1_score,
                             precision_recall_fscore_support)
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from pydantic import BaseModel      # installed automatically with the ollama package
from xgboost import XGBClassifier

try:
    import ollama
except ImportError:          # the script still runs, using the rule-based fallback
    ollama = None

# ----------------------------- CONFIG ---------------------------------
FEATURES = [f"PC{i}" for i in range(1, 21)]
LABEL = "Attack"
CLASS_ORDER = ["benign", "scanning", "dos", "injection", "ddos",
               "password", "xss", "ransomware", "backdoor", "mitm"]
SEED = 42
N_JOBS = -1

OLLAMA_MODEL = "qwen3:4b"
NUM_CTX = 4096               # context window given to the model
LOG_FILE = "tuning_log.jsonl"

MAX_ITERS = 10               # tuning rounds on train/validation
MIN_ITERS = 3                # the LLM may only ask to stop after this many rounds
PATIENCE = 3                 # stop after this many rounds without a real gain
MIN_IMPROVEMENT = 0.002      # validation macro-F1 gain that counts as real
TUNE_FRACTION = 1.0          # <1 tunes on a stratified part of train (faster);
                             # the best config is then refit on the full train set
TRAIN_EVAL_ROWS = 300_000    # train rows used for the TRAIN score (speed)

TEST_GAP_TOL = 0.03          # bad test if macro-F1 falls this far below validation
CLASS_DROP_TOL = 0.10        # bad test if any class F1 falls this far below validation
RETRY_VAL_MARGIN = 0.005     # retry config must be this close to the best val score
OVERFIT_GAP = 0.05           # train - validation macro-F1 above this = overfitting
UNDERFIT_TRAIN_F1 = 0.80     # train macro-F1 below this = underfitting

START_PARAMS = {"n_estimators": 200, "max_depth": 8, "learning_rate": 0.1,
                "subsample": 0.8, "colsample_bytree": 0.8, "min_child_weight": 1.0,
                "reg_lambda": 1.0, "reg_alpha": 0.0, "gamma": 0.0}
BOUNDS = {                   # (min, max, type): nothing outside this is ever trained
    "n_estimators": (50, 800, int), "max_depth": (3, 14, int),
    "learning_rate": (0.02, 0.3, float), "subsample": (0.5, 1.0, float),
    "colsample_bytree": (0.5, 1.0, float), "min_child_weight": (1.0, 50.0, float),
    "reg_lambda": (0.0, 20.0, float), "reg_alpha": (0.0, 10.0, float),
    "gamma": (0.0, 5.0, float),
}
# -----------------------------------------------------------------------


# ======================================================================
# ACTION MENU: the LLM picks a name, Python applies the numbers
# ======================================================================
def a_more_regularization(p):
    q = dict(p)
    q["max_depth"] -= 1
    q["reg_lambda"] = max(2 * q["reg_lambda"], 2.0)
    q["min_child_weight"] = max(2 * q["min_child_weight"], 2.0)
    return q


def a_more_capacity(p):
    q = dict(p)
    q["max_depth"] += 2
    q["n_estimators"] = q["n_estimators"] * 1.5
    return q


def a_slower_learning(p):
    q = dict(p)
    q["learning_rate"] *= 0.5
    q["n_estimators"] *= 2
    return q


def a_faster_learning(p):
    q = dict(p)
    q["learning_rate"] *= 1.5
    q["n_estimators"] *= 0.7
    return q


def a_more_randomness(p):
    q = dict(p)
    q["subsample"] -= 0.1
    q["colsample_bytree"] -= 0.1
    return q


def a_less_randomness(p):
    q = dict(p)
    q["subsample"] += 0.1
    q["colsample_bytree"] += 0.1
    return q


ACTIONS = {
    "MORE_REGULARIZATION": ("use when OVERFITTING: depth -1, reg_lambda x2, "
                            "min_child_weight x2", a_more_regularization),
    "MORE_CAPACITY": ("use when UNDERFITTING: depth +2, n_estimators x1.5",
                      a_more_capacity),
    "SLOWER_LEARNING": ("learning_rate x0.5, n_estimators x2 (smoother, slower)",
                        a_slower_learning),
    "FASTER_LEARNING": ("learning_rate x1.5, n_estimators x0.7 (quicker)",
                        a_faster_learning),
    "MORE_RANDOMNESS": ("subsample -0.1, colsample_bytree -0.1 (reduces overfitting)",
                        a_more_randomness),
    "LESS_RANDOMNESS": ("subsample +0.1, colsample_bytree +0.1 (more signal per tree)",
                        a_less_randomness),
}
FALLBACK_ORDER = {
    "OVERFITTING": ["MORE_REGULARIZATION", "MORE_RANDOMNESS", "SLOWER_LEARNING",
                    "FASTER_LEARNING", "MORE_CAPACITY", "LESS_RANDOMNESS"],
    "UNDERFITTING": ["MORE_CAPACITY", "FASTER_LEARNING", "LESS_RANDOMNESS",
                     "SLOWER_LEARNING", "MORE_REGULARIZATION", "MORE_RANDOMNESS"],
    "BALANCED": ["SLOWER_LEARNING", "MORE_RANDOMNESS", "MORE_CAPACITY",
                 "MORE_REGULARIZATION", "FASTER_LEARNING", "LESS_RANDOMNESS"],
}


def clip_params(p):
    out = {}
    for k, v in p.items():
        lo, hi, typ = BOUNDS[k]
        v = min(max(v, lo), hi)
        out[k] = int(round(v)) if typ is int else round(float(v), 4)
    return out


def fmt(p):
    """Parameters as readable text, e.g. max_depth=8, learning_rate=0.1."""
    return ", ".join(f"{k}={v}" for k, v in p.items())


def pkey(p):
    return tuple(sorted((k, round(float(v), 6)) for k, v in p.items()))


def diff_str(old, new):
    ch = [f"{k} {old[k]}->{new[k]}" for k in new if old.get(k) != new[k]]
    return ", ".join(ch) if ch else "no change"


def complexity(p):
    return p["max_depth"] * p["n_estimators"]


def apply_action(base, name, tried):
    """Return new params, or None if the action is a no-op or a repeat."""
    new = clip_params(ACTIONS[name][1](base))
    if pkey(new) == pkey(base) or pkey(new) in tried:
        return None
    return new


# ======================================================================
# DATA
# ======================================================================
dtypes = {c: "float32" for c in FEATURES}
train = pd.read_csv("train.csv", dtype=dtypes)
val = pd.read_csv("val.csv", dtype=dtypes)
test = pd.read_csv("test.csv", dtype=dtypes)

actual = {str(c).lower(): c for c in train[LABEL].unique()}
class_names = [actual[c] for c in CLASS_ORDER if c in actual]
le = LabelEncoder().fit(train[LABEL].astype(str))

X_train, y_train = train[FEATURES], le.transform(train[LABEL].astype(str))
X_val, yv_names = val[FEATURES], val[LABEL].astype(str).values
X_test, yt_names = test[FEATURES], test[LABEL].astype(str).values
del train, val, test

rng = np.random.default_rng(SEED)
tr_eval_idx = rng.choice(len(X_train), min(TRAIN_EVAL_ROWS, len(X_train)), replace=False)
X_tr_eval = X_train.iloc[tr_eval_idx]
ytr_eval_names = le.inverse_transform(y_train[tr_eval_idx])

if TUNE_FRACTION < 1.0:        # stratified subsample of train for the tuning rounds
    sel = np.concatenate([
        rng.choice(np.flatnonzero(y_train == c),
                   max(1, int(TUNE_FRACTION * (y_train == c).sum())), replace=False)
        for c in np.unique(y_train)])
    X_fit, y_fit = X_train.iloc[sel], y_train[sel]
else:
    X_fit, y_fit = X_train, y_train
w_fit = compute_sample_weight("balanced", y_fit)

print("=" * 72)
print("LLM-GUIDED XGBOOST TUNING   (LLM: %s via Ollama)" % OLLAMA_MODEL)
print(f"TRAIN {len(X_train):,} rows (tuning on {len(X_fit):,}) | "
      f"VALIDATION {len(X_val):,} rows | TEST {len(X_test):,} rows (untouched until the end)")
print("Tuning metric: macro-F1 on VALIDATION")
print("=" * 72)


def log(event, **data):
    if LOG_FILE:
        with open(LOG_FILE, "a") as f:
            f.write(pd.Series({"event": event, **data}).to_json(default_handler=str) + "\n")


# ======================================================================
# TRAIN / EVALUATE
# ======================================================================
def make_model(p):
    return XGBClassifier(tree_method="hist", objective="multi:softprob",
                         eval_metric="mlogloss", random_state=SEED,
                         n_jobs=N_JOBS, **p)


def fit_model(p, X, y, w):
    t0 = pd.Timestamp.now()
    model = make_model(p)
    model.fit(X, y, sample_weight=w)
    return model, (pd.Timestamp.now() - t0).total_seconds()


def evaluate(model, X, y_names):
    pred = le.inverse_transform(np.asarray(model.predict(X)).astype(int))
    pr, rc, f1, sup = precision_recall_fscore_support(
        y_names, pred, labels=class_names, zero_division=0)
    return {
        "macro": f1_score(y_names, pred, labels=class_names, average="macro", zero_division=0),
        "weighted": f1_score(y_names, pred, labels=class_names, average="weighted", zero_division=0),
        "acc": accuracy_score(y_names, pred),
        "f1": pd.Series(f1, index=class_names),
        "table": pd.DataFrame({"precision": pr, "recall": rc, "f1": f1, "rows": sup},
                              index=class_names).round(4),
    }


def show(dataset, res, n_rows, per_class=False):
    print(f"[{dataset}] ({n_rows:,} rows)  macro-F1 {res['macro']:.4f} | "
          f"weighted-F1 {res['weighted']:.4f} | accuracy {res['acc']:.4f}")
    if per_class:
        print(res["table"].to_string())


# ======================================================================
# LLM (local Ollama): one action per round, JSON enforced by a schema
# ======================================================================
SYSTEM_PROMPT = (
    "You are a machine-learning tuning assistant for an XGBoost multiclass "
    "network-attack classifier. You only see metric summaries, never raw data. "
    "Reply with JSON only. Choose exactly one allowed action. Tuning hints: "
    "if the train score is much higher than the validation score the model overfits, "
    "so regularize; if both scores are low it underfits, so add capacity; do not "
    "chase tiny changes; do not choose an action marked FAILED for the same "
    "parameters. The action is applied to the BEST parameters so far."
)


class ActionAnswer(BaseModel):
    action: str
    reason: str = ""


class CandidateAnswer(BaseModel):
    candidate: str
    reason: str = ""


def ask_llm(user_msg, schema, answer_cls):
    if ollama is None:
        raise RuntimeError("python package 'ollama' is not installed")
    kwargs = dict(
        model=OLLAMA_MODEL,
        messages=[{"role": "system", "content": SYSTEM_PROMPT},
                  {"role": "user", "content": user_msg + "\n/no_think"}],
        format=schema,
        options={"temperature": 0, "seed": SEED, "num_ctx": NUM_CTX},
        keep_alive=0,           # unload the model right away so XGBoost gets the RAM
    )
    try:
        resp = ollama.chat(think=False, **kwargs)    # newer clients: no thinking text
    except TypeError:
        resp = ollama.chat(**kwargs)
    text = resp["message"]["content"]
    if "</think>" in text:                    # drop any thinking text before the JSON
        text = text.split("</think>")[-1]
    return answer_cls.model_validate_json(text.strip())


ACTION_SCHEMA = {
    "type": "object",
    "properties": {"action": {"type": "string", "enum": list(ACTIONS) + ["STOP"]},
                   "reason": {"type": "string"}},
    "required": ["action", "reason"],
}


def diagnose(train_f1, val_f1):
    gap = train_f1 - val_f1
    if gap > OVERFIT_GAP:
        return "OVERFITTING", gap
    if train_f1 < UNDERFIT_TRAIN_F1:
        return "UNDERFITTING", gap
    return "BALANCED", gap


def build_prompt(it, best, history):
    diag, gap = diagnose(best["train"]["macro"], best["val"]["macro"])
    weakest = best["val"]["f1"].sort_values().head(3)
    lines = [
        "GOAL: maximise macro-F1 on the VALIDATION set.",
        f"ROUND {it} of {MAX_ITERS}. Best validation macro-F1 so far: "
        f"{best['val']['macro']:.4f} (round {best['iter']}).",
        f"BEST PARAMETERS: {fmt(best['params'])}",
        "DIAGNOSIS (computed by Python on the best configuration):",
        f"- train macro-F1 {best['train']['macro']:.4f}, validation macro-F1 "
        f"{best['val']['macro']:.4f}, gap {gap:+.4f} -> {diag}",
        "- weakest validation classes: " + ", ".join(
            f"{c} F1 {v:.2f}" for c, v in weakest.items()),
        "HISTORY (action | validation macro-F1 | outcome):",
    ]
    for h in history[-8:]:
        outcome = h["outcome"]
        lines.append(f"- round {h['iter']}: {h['action']} | {h['val_f1']:.4f} | {outcome}")
    lines.append("ALLOWED ACTIONS:")
    lines += [f"- {k}: {v[0]}" for k, v in ACTIONS.items()]
    lines.append("- STOP: only if more tuning will not help")
    lines.append('Answer as JSON: {"action": "<ACTION>", "reason": "<one short sentence>"}')
    return "\n".join(lines), diag


def propose_next(it, best, history, tried):
    """Ask the LLM; validate; fall back to rules. Returns (params, action, source, reason)."""
    prompt, diag = build_prompt(it, best, history)
    print(f"\n>>> Asking {OLLAMA_MODEL} (local) what to change next ...")
    print("PROMPT SENT TO THE LLM (metrics only):")
    print("   " + prompt.replace("\n", "\n   "))
    note = ""
    for attempt in range(2):
        try:
            ans = ask_llm(prompt + note, ACTION_SCHEMA, ActionAnswer)
            action, reason = ans.action, ans.reason[:200]
            print(f"<<< LLM ANSWER: action={action} | reason: {reason}")
            if action == "STOP":
                if it >= MIN_ITERS:
                    return None, "STOP", "LLM", reason
                note = (f"\nSTOP is not allowed before round {MIN_ITERS}. "
                        "Choose another action.")
                print("    rejected: STOP is too early")
                continue
            if action not in ACTIONS:
                raise ValueError(f"unknown action {action}")
            new = apply_action(best["params"], action, tried)
            if new is None:
                note = (f"\nThe action {action} gives parameters that were already "
                        "tried or hit a limit. Choose a different action.")
                print("    rejected: repeats earlier parameters or hits a limit")
                continue
            return new, action, "LLM", reason
        except Exception as e:                      # connection, JSON, schema, ...
            print(f"<<< LLM unavailable or invalid answer ({type(e).__name__}: {e})")
            break
    for action in FALLBACK_ORDER[diag]:             # rule-based fallback
        new = apply_action(best["params"], action, tried)
        if new is not None:
            print(f"--- FALLBACK rule ({diag}) chose: {action}")
            return new, action, "FALLBACK", f"rule-based ({diag})"
    return None, "STOP", "FALLBACK", "no untried action left"


# ======================================================================
# TUNING LOOP (TRAIN -> VALIDATION only; the TEST set is not touched here)
# ======================================================================
params, action, source, reason = dict(START_PARAMS), "DEFAULT", "start", "starting point"
tried, history, best, patience = set(), [], None, 0

for it in range(1, MAX_ITERS + 1):
    print("\n" + "=" * 72)
    print(f"ROUND {it}/{MAX_ITERS}   action: {action}  (chosen by: {source})")
    if best is not None:
        print(f"Parameters (applied to best of round {best['iter']}): "
              f"{diff_str(best['params'], params)}")
    print(f"Parameters used: {fmt(params)}")
    tried.add(pkey(params))

    print(f"Training XGBoost on the TRAIN set ({len(X_fit):,} rows) ...")
    model, secs = fit_model(params, X_fit, y_fit, w_fit)
    print(f"Training finished in {secs:.1f}s\n")
    tr = evaluate(model, X_tr_eval, ytr_eval_names)
    va = evaluate(model, X_val, yv_names)
    show("TRAIN set      ", tr, len(X_tr_eval))
    show("VALIDATION set ", va, len(X_val), per_class=True)
    gap = tr["macro"] - va["macro"]
    print(f"Gap (TRAIN - VALIDATION macro-F1): {gap:+.4f}")

    prev_best = best["val"]["macro"] if best else None
    if best is None or va["macro"] > best["val"]["macro"]:
        gain = None if best is None else va["macro"] - prev_best
        patience = 0 if (gain is None or gain > MIN_IMPROVEMENT) else patience + 1
        best = {"iter": it, "params": dict(params), "train": tr, "val": va, "model": model}
        outcome = "NEW BEST" + ("" if gain is None else f" ({gain:+.4f})")
    else:
        patience += 1
        outcome = f"FAILED (best stays {prev_best:.4f})"
    print(f"Result: {outcome} | best validation macro-F1 = {best['val']['macro']:.4f} "
          f"(round {best['iter']}) | rounds without real gain: {patience}/{PATIENCE}")

    history.append({"iter": it, "action": action, "source": source, "reason": reason,
                    "params": dict(params), "train_f1": tr["macro"], "val_f1": va["macro"],
                    "gap": gap, "secs": secs, "outcome": outcome})
    log("round", dataset="train+validation", **{k: v for k, v in history[-1].items()})
    if model is not best["model"]:
        del model

    if it == MAX_ITERS:
        print("\nStop: maximum number of rounds reached.")
        break
    if patience >= PATIENCE:
        print(f"\nStop: no real validation gain for {PATIENCE} rounds.")
        break
    new_params, new_action, new_source, new_reason = propose_next(it, best, history, tried)
    if new_params is None:
        print(f"\nStop requested ({new_source}): {new_reason}")
        break
    params, action, source, reason = new_params, new_action, new_source, new_reason
    print(f"Next parameters: {diff_str(best['params'], params)}")

# ======================================================================
# SUMMARY OF THE TUNING ROUNDS
# ======================================================================
print("\n" + "=" * 72)
print("TUNING SUMMARY (TRAIN and VALIDATION only)")
print(pd.DataFrame(history)[["iter", "action", "source", "train_f1", "val_f1", "gap",
                             "secs", "outcome"]].round(4).to_string(index=False))
print(f"\nBest configuration: round {best['iter']}  {fmt(best['params'])}")

# ======================================================================
# FINAL CHECKS ON FULL TRAIN, THEN THE TEST SET (at most 2 runs)
# ======================================================================
def refit_full_if_needed(b):
    """If tuning used a train subsample, refit the winner on the full train set."""
    if TUNE_FRACTION >= 1.0:
        return b
    print(f"\nRefitting the best configuration on the FULL train set ({len(X_train):,} rows) ...")
    model, _ = fit_model(b["params"], X_train, y_train,
                         compute_sample_weight("balanced", y_train))
    tr, va = evaluate(model, X_tr_eval, ytr_eval_names), evaluate(model, X_val, yv_names)
    show("TRAIN set      ", tr, len(X_tr_eval))
    show("VALIDATION set ", va, len(X_val))
    return {**b, "train": tr, "val": va, "model": model}


def judge(val_res, test_res):
    gap = val_res["macro"] - test_res["macro"]
    drops = val_res["f1"] - test_res["f1"]
    print(f"VALIDATION macro-F1 {val_res['macro']:.4f} -> TEST macro-F1 "
          f"{test_res['macro']:.4f} (drop {gap:+.4f}, limit {TEST_GAP_TOL})")
    print(f"Largest single-class F1 drop: {drops.idxmax()} {drops.max():+.4f} "
          f"(limit {CLASS_DROP_TOL})")
    if gap > TEST_GAP_TOL:
        return "OVERALL_DROP"
    if drops.max() > CLASS_DROP_TOL:
        return "CLASS_DROP"
    return None


best = refit_full_if_needed(best)
best_val = best["val"]["macro"]

print("\n" + "=" * 72)
print("TEST SET - RUN 1 of 2 (final verification of the best validation configuration)")
print("=" * 72)
print(f"Parameters: {fmt(best['params'])}")
test1 = evaluate(best["model"], X_test, yt_names)
show("TEST set       ", test1, len(X_test), per_class=True)
flag = judge(best["val"], test1)
log("test_run_1", dataset="test", params=best["params"], macro_f1=test1["macro"], flag=flag)

final_label, final_params, final_test, test_runs = "run 1", best["params"], test1, 1

if flag is None:
    print("\nTest result is GOOD: the second test run is not needed.")
else:
    print(f"\nTest result is BAD ({flag}). The LLM gets ONE retry.")
    print("(It is told only that the test failed, never the test numbers.)")
    seen = {pkey(best["params"])}
    cands = []
    for h in sorted(history, key=lambda h: complexity(h["params"])):
        if pkey(h["params"]) in seen or h["val_f1"] < best_val - RETRY_VAL_MARGIN:
            continue
        seen.add(pkey(h["params"]))
        cands.append({"params": h["params"], "val": h["val_f1"], "origin": f"round {h['iter']}",
                      "model": None})
        if len(cands) == 2:
            break
    reg = clip_params(a_more_regularization(best["params"]))
    if pkey(reg) not in seen:       # extra, simpler candidate, validated on VALIDATION first
        print(f"\nChecking an extra regularized candidate on VALIDATION: {diff_str(best['params'], reg)}")
        m, _ = fit_model(reg, X_train, y_train, compute_sample_weight("balanced", y_train))
        vr = evaluate(m, X_val, yv_names)
        show("VALIDATION set ", vr, len(X_val))
        if vr["macro"] >= best_val - RETRY_VAL_MARGIN:
            cands.append({"params": reg, "val": vr["macro"], "origin": "regularized variant",
                          "model": m})
        else:
            print("Extra candidate dropped: validation score too low.")
    for i, c in enumerate(cands):
        c["id"] = "ABC"[i]

    if not cands:
        print("\nNo validated candidate is available, so there is no retry. "
              "Run 1 stays the final result.")
    else:
        schema = {"type": "object",
                  "properties": {"candidate": {"type": "string", "enum": [c["id"] for c in cands]},
                                 "reason": {"type": "string"}},
                  "required": ["candidate", "reason"]}
        lines = [f"The final TEST check failed ({flag}); no test numbers are shown. "
                 "Choose ONE candidate for the single retry. All were validated and are "
                 "within a small margin of the best validation score. Prefer the simpler "
                 "(lower complexity) model, because the best one probably overfitted validation.",
                 "CANDIDATES:"]
        for c in cands:
            lines.append(f"- {c['id']}: validation macro-F1 {c['val']:.4f}, complexity "
                         f"{complexity(c['params'])}, origin {c['origin']}, "
                         f"params {fmt(c['params'])}")
        lines.append('Answer as JSON: {"candidate": "<id>", "reason": "<one short sentence>"}')
        prompt = "\n".join(lines)
        print(f"\n>>> Asking {OLLAMA_MODEL} to pick the retry candidate ...")
        print("PROMPT SENT TO THE LLM:\n   " + prompt.replace("\n", "\n   "))
        chosen = None
        try:
            ans = ask_llm(prompt, schema, CandidateAnswer)
            chosen = next(c for c in cands if c["id"] == ans.candidate)
            print(f"<<< LLM ANSWER: candidate={chosen['id']} | reason: {ans.reason[:200]}")
        except Exception as e:
            chosen = min(cands, key=lambda c: complexity(c["params"]))
            print(f"<<< LLM unavailable or invalid ({type(e).__name__}: {e})")
            print(f"--- FALLBACK rule: simplest candidate {chosen['id']}")

        print(f"\nRetry candidate {chosen['id']}: {fmt(chosen['params'])}")
        model = chosen["model"]
        if model is None:
            print(f"Refitting on the FULL train set ({len(X_train):,} rows) ...")
            model, _ = fit_model(chosen["params"], X_train, y_train,
                                 compute_sample_weight("balanced", y_train))
        tr, va = evaluate(model, X_tr_eval, ytr_eval_names), evaluate(model, X_val, yv_names)
        show("TRAIN set      ", tr, len(X_tr_eval))
        show("VALIDATION set ", va, len(X_val), per_class=True)
        if va["macro"] < best_val - RETRY_VAL_MARGIN:
            print("Retry candidate rejected on VALIDATION (too far below the best). "
                  "Run 1 stays the final result.")
        else:
            print("\n" + "=" * 72)
            print("TEST SET - RUN 2 of 2 (last allowed run; this is the FINAL result)")
            print("=" * 72)
            test2 = evaluate(model, X_test, yt_names)
            show("TEST set       ", test2, len(X_test), per_class=True)
            judge(va, test2)
            log("test_run_2", dataset="test", params=chosen["params"], macro_f1=test2["macro"])
            final_label, final_params, final_test, test_runs = "run 2", chosen["params"], test2, 2

print("\n" + "=" * 72)
print("FINAL RESULT")
print(f"Test set used {test_runs} time(s) (limit 2); reported result = TEST {final_label}")
print(f"Final parameters : {fmt(final_params)}")
print(f"TEST macro-F1 {final_test['macro']:.4f} | weighted-F1 {final_test['weighted']:.4f} "
      f"| accuracy {final_test['acc']:.4f}")
if test_runs == 2:
    print(f"(TEST run 1 macro-F1 was {test1['macro']:.4f}; report both numbers)")
print(final_test["table"].to_string())
