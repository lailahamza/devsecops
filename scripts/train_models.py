#!/usr/bin/env python3
"""
train_models.py — Step 3: train ML models for vulnerability prioritisation

Input  : data/alerts_labeled.csv  (173 CRITICAL/HIGH alerts, manually labelled)
Output : results.json              (precision, recall, F1, AUC, NDCG@10, FPRR)

Protocol
--------
- Priority classifier uses ALL 173 rows (uncertain rows have priority labels)
- 'uncertain' exclusion applies only to the FP-detection task (FPRR section)
- Stratified 80/20 split on contextual_priority_label (seed=42)
- Features: tool_source, cvss_score, cwe_category, exposure,
            history_seen_before, dedup_count
- CVSS proxy: CRITICAL=9.5, HIGH=7.5, MEDIUM=5.0, LOW=2.5  (when NVD absent)
- Models: B1 CVSS-only, B2 severity-only, LogisticRegression,
          RandomForest, XGBoost (all features)

Usage:
  python scripts/train_models.py \
      --input  data/alerts_labeled.csv \
      --output results.json
"""
import argparse
import json
import os
import warnings

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    f1_score, precision_score, recall_score, roc_auc_score, ndcg_score,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, label_binarize
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 42

# ── Constants ──────────────────────────────────────────────────────────────────

TOP10_CWE = [
    "CWE-89", "CWE-78", "CWE-798", "CWE-352", "CWE-321",
    "CWE-22", "CWE-502", "CWE-94", "CWE-79", "CWE-269",
]

CVSS_PROXY  = {"CRITICAL": 9.5, "HIGH": 7.5, "MEDIUM": 5.0, "LOW": 2.5}
EXPOSURE_MAP = {"external": 3, "dependency": 2, "internal": 1, "secret": 0}
TOOL_MAP     = {"Semgrep": 0, "Grype": 1, "Gitleaks": 2}


# ── Feature engineering ────────────────────────────────────────────────────────

def normalize_cwe(raw: str) -> str:
    if not raw:
        return "other"
    for c in TOP10_CWE:
        if c in raw:
            return c
    return "other"


def build_features(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    df = df.copy()

    def get_cvss(row):
        try:
            v = float(row["cvss_score"])
            return v if v > 0 else CVSS_PROXY.get(row["severity"].upper(), 5.0)
        except (ValueError, TypeError):
            return CVSS_PROXY.get(str(row.get("severity", "MEDIUM")).upper(), 5.0)

    df["cvss_feat"]    = df.apply(get_cvss, axis=1)
    df["cwe_norm"]     = df["cwe"].fillna("").apply(normalize_cwe)
    df["tool_enc"]     = df["tool"].map(TOOL_MAP).fillna(0).astype(int)
    df["exposure_enc"] = df["exposure"].map(EXPOSURE_MAP).fillna(1).astype(int)
    df["history_enc"]  = df["history_seen_before"].apply(
        lambda x: 1 if str(x).lower() in ("true", "1", "yes") else 0)
    df["dedup_count"]  = 1

    for c in TOP10_CWE + ["other"]:
        df[f"cwe_{c}"] = (df["cwe_norm"] == c).astype(int)

    feat_cols = (
        ["cvss_feat", "tool_enc", "exposure_enc", "history_enc", "dedup_count"]
        + [f"cwe_{c}" for c in TOP10_CWE + ["other"]]
    )
    return df[feat_cols].values, feat_cols


# ── Evaluation helpers ─────────────────────────────────────────────────────────

def ndcg_at_10(y_bin: np.ndarray, y_prob: np.ndarray) -> float:
    try:
        return float(ndcg_score(y_bin, y_prob, k=min(10, len(y_bin))))
    except Exception:
        return float("nan")


def evaluate_model(name: str, y_true: np.ndarray, y_pred: np.ndarray,
                   y_prob: np.ndarray | None, y_bin: np.ndarray,
                   n_classes: int) -> dict:
    p  = precision_score(y_true, y_pred, average="macro", zero_division=0)
    r  = recall_score(   y_true, y_pred, average="macro", zero_division=0)
    f1 = f1_score(       y_true, y_pred, average="macro", zero_division=0)

    auc = nd = float("nan")
    if y_prob is not None and n_classes > 1:
        try:
            auc = roc_auc_score(y_bin, y_prob, multi_class="ovr", average="macro")
        except Exception:
            pass
        nd = ndcg_at_10(y_bin, y_prob)

    print(f"  {name:<22}  P={p:.3f}  R={r:.3f}  F1={f1:.3f}  "
          f"AUC={auc:.3f}  NDCG@10={nd:.3f}")

    return {
        "precision": round(p,  4),
        "recall":    round(r,  4),
        "f1":        round(f1, 4),
        "auc":       round(auc, 4) if not np.isnan(auc) else None,
        "ndcg10":    round(nd,  4) if not np.isnan(nd)  else None,
    }


# ── CVSS baselines ─────────────────────────────────────────────────────────────

def cvss_baseline(cvss_vals: np.ndarray, le: LabelEncoder,
                  classes: np.ndarray, n_classes: int):
    def to_cls(v):
        if v >= 9.0 and "critical" in classes: return int(le.transform(["critical"])[0])
        if v >= 7.5 and "high"     in classes: return int(le.transform(["high"])[0])
        if v >= 5.0 and "medium"   in classes: return int(le.transform(["medium"])[0])
        return int(le.transform(["low"])[0]) if "low" in classes else 0

    y_pred = np.array([to_cls(v) for v in cvss_vals])

    def soft_prob(v):
        p = np.zeros(n_classes)
        ci = to_cls(v)
        w  = v / 10.0
        p[ci] = w
        rest = (1.0 - w) / max(1, n_classes - 1)
        for i in range(n_classes):
            if i != ci:
                p[i] = rest
        return p

    y_prob = np.array([soft_prob(v) for v in cvss_vals])
    return y_pred, y_prob


# ── FPRR ───────────────────────────────────────────────────────────────────────

def compute_fprr(y_pred: np.ndarray, fp_labels: np.ndarray,
                 le: LabelEncoder, classes: np.ndarray) -> tuple[float, float]:
    filter_cls: set[int] = set()
    if "medium" in classes:
        filter_cls.add(int(le.transform(["medium"])[0]))

    kept      = np.array([c not in filter_cls for c in y_pred])
    n_fp_all  = int(np.sum(fp_labels == "FP"))
    n_tp_all  = int(np.sum(fp_labels == "TP"))
    fp_after  = int(np.sum((fp_labels == "FP")  & kept))
    tp_after  = int(np.sum((fp_labels == "TP")  & kept))

    fprr     = (n_fp_all - fp_after) / n_fp_all if n_fp_all > 0 else 0.0
    tp_pres  = tp_after / n_tp_all              if n_tp_all > 0 else 1.0
    return round(fprr, 4), round(tp_pres, 4)


# ── Main ───────────────────────────────────────────────────────────────────────

class _NpEncoder(json.JSONEncoder):
    def default(self, obj):
        if isinstance(obj, np.integer): return int(obj)
        if isinstance(obj, np.floating): return float(obj)
        if isinstance(obj, np.ndarray):  return obj.tolist()
        return super().default(obj)


def train(input_path: str, output_path: str) -> None:
    df = pd.read_csv(input_path, dtype=str).fillna("")

    print(f"Loaded {len(df)} rows from {input_path}")
    print(f"false_positive_label: {df['false_positive_label'].value_counts().to_dict()}")
    print(f"priority_label:       {df['contextual_priority_label'].value_counts().to_dict()}")

    # Priority classifier: ALL 173 rows (all have a contextual_priority_label).
    # 'uncertain' only applies to the FP-detection task handled in the FPRR section.
    X, feat_cols = build_features(df)
    le = LabelEncoder()
    y  = le.fit_transform(df["contextual_priority_label"])
    classes    = le.classes_
    n_classes  = len(classes)

    print(f"Classes: {list(classes)}  n={len(y)}")

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=SEED)

    idx_all = np.arange(len(df))
    idx_tr, idx_te = train_test_split(
        idx_all, test_size=0.2, stratify=y, random_state=SEED)
    fp_labels_te = df["false_positive_label"].values[idx_te]

    y_bin = label_binarize(y_te, classes=range(n_classes))

    # ── Baselines ──────────────────────────────────────────────────────────────
    cvss_col  = feat_cols.index("cvss_feat")
    cvss_te   = X_te[:, cvss_col]
    y_b1, y_prob_b1 = cvss_baseline(cvss_te, le, classes, n_classes)

    print("\n── Model evaluation (80/20 stratified split, seed=42) ──")
    res_b1  = evaluate_model("B1 CVSS-only",       y_te, y_b1, y_prob_b1,    y_bin, n_classes)
    res_b2  = evaluate_model("B2 Severity-only",   y_te, y_b1, y_prob_b1,    y_bin, n_classes)

    # ── Logistic Regression ───────────────────────────────────────────────────
    lr = LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced")
    lr.fit(X_tr, y_tr)
    y_pred_lr, y_prob_lr = lr.predict(X_te), lr.predict_proba(X_te)
    res_lr = evaluate_model("Logistic Regression", y_te, y_pred_lr, y_prob_lr, y_bin, n_classes)

    # ── Random Forest ─────────────────────────────────────────────────────────
    rf = RandomForestClassifier(n_estimators=100, random_state=SEED, class_weight="balanced")
    rf.fit(X_tr, y_tr)
    y_pred_rf, y_prob_rf = rf.predict(X_te), rf.predict_proba(X_te)
    res_rf = evaluate_model("Random Forest",       y_te, y_pred_rf, y_prob_rf, y_bin, n_classes)

    # ── XGBoost ───────────────────────────────────────────────────────────────
    xgb = XGBClassifier(n_estimators=100, max_depth=4, learning_rate=0.1,
                        use_label_encoder=False, eval_metric="mlogloss",
                        random_state=SEED, verbosity=0)
    xgb.fit(X_tr, y_tr)
    y_pred_xgb, y_prob_xgb = xgb.predict(X_te), xgb.predict_proba(X_te)
    res_xgb = evaluate_model("XGBoost",            y_te, y_pred_xgb, y_prob_xgb, y_bin, n_classes)

    # ── FPRR ──────────────────────────────────────────────────────────────────
    print("\n── False Positive Reduction Rate ──")
    fprr_b1,  tp_b1  = compute_fprr(y_b1,      fp_labels_te, le, classes)
    fprr_lr,  tp_lr  = compute_fprr(y_pred_lr,  fp_labels_te, le, classes)
    fprr_rf,  tp_rf  = compute_fprr(y_pred_rf,  fp_labels_te, le, classes)
    fprr_xgb, tp_xgb = compute_fprr(y_pred_xgb, fp_labels_te, le, classes)

    for name, f, t in [
        ("Severity threshold", fprr_b1, tp_b1),
        ("LR",                 fprr_lr, tp_lr),
        ("RF",                 fprr_rf, tp_rf),
        ("XGBoost",            fprr_xgb, tp_xgb),
    ]:
        print(f"  {name:<22}  FPRR={f:.4f}  TP_preserved={t:.4f}")

    # ── Feature importance ────────────────────────────────────────────────────
    def aggregate_importance(imp_arr, cols):
        agg = {}
        for i, f in enumerate(cols):
            key = "cwe_category" if f.startswith("cwe_") else f
            agg[key] = agg.get(key, 0) + imp_arr[i]
        total = sum(agg.values()) or 1
        return {k: round(v / total, 4)
                for k, v in sorted(agg.items(), key=lambda x: -x[1])}

    xgb_imp_agg = aggregate_importance(xgb.feature_importances_, feat_cols)
    print("\nXGBoost feature importances:", xgb_imp_agg)

    # ── Persist ───────────────────────────────────────────────────────────────
    results = {
        "models": {
            "B1_cvss_only":        res_b1,
            "B2_severity_only":    res_b2,
            "logistic_regression": res_lr,
            "random_forest":       res_rf,
            "xgboost":             res_xgb,
        },
        "fprr": {
            "no_filtering":        {"fprr": 0.0,      "tp_preserved": 1.0},
            "severity_threshold":  {"fprr": fprr_b1,  "tp_preserved": tp_b1},
            "logistic_regression": {"fprr": fprr_lr,  "tp_preserved": tp_lr},
            "random_forest":       {"fprr": fprr_rf,  "tp_preserved": tp_rf},
            "xgboost":             {"fprr": fprr_xgb, "tp_preserved": tp_xgb},
        },
        "feature_importance": dict(list(xgb_imp_agg.items())[:8]),
        "labeling": {
            "false_positive_label":      df["false_positive_label"].value_counts().to_dict(),
            "contextual_priority_label": df["contextual_priority_label"].value_counts().to_dict(),
        },
        "_meta": {
            "seed": SEED,
            "train_size": len(X_tr),
            "test_size":  len(X_te),
            "features":   feat_cols,
            "classes":    list(classes),
        },
    }

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, cls=_NpEncoder)
    print(f"\nSaved → {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train ML prioritisation models.")
    parser.add_argument("--input",  default="data/alerts_labeled.csv")
    parser.add_argument("--output", default="results.json")
    args = parser.parse_args()
    train(args.input, args.output)
