#!/usr/bin/env python3
"""
run_pipeline.py — end-to-end replication pipeline

Runs all four steps in sequence and measures wall-clock time per step:
  Step 1 — normalize.py   : dedup CSV → data/alerts_enriched.csv
  Step 2 — enrich.py      : NVD API enrichment  (skipped by default)
  Step 3 — train_models.py: LR / RF / XGBoost  → results.json
  Step 4 — evaluate.py    : bootstrap CI / LOPO / ablation / figures

Usage:
  # Replication from provided CSVs (no scanning, no NVD calls)
  python scripts/run_pipeline.py

  # Full pipeline including NVD enrichment
  python scripts/run_pipeline.py --enrich [--nvd-key YOUR_KEY]

  # Verify results against paper-reported values
  python scripts/run_pipeline.py --verify
"""
import argparse
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

# Allow importing sibling scripts without installation
_SCRIPTS = Path(__file__).parent
sys.path.insert(0, str(_SCRIPTS))


# ── Target values from the paper ─────────────────────────────────────────────

PAPER_TARGETS = {
    "raw_alerts":           889,
    "dedup_alerts":         392,
    "dedup_reduction_pct":  55.9,
    "xgboost_f1":           0.956,
    "xgboost_auc":          0.956,
    "lopo_mean_f1":         0.9156,
    "bootstrap_ci_lower":   0.8205,
    "bootstrap_ci_upper":   1.0,
    "tool_source_importance": 0.333,
    "total_overhead_s":     67.03,
}


# ── Step runner ───────────────────────────────────────────────────────────────

def run_step(label: str, fn, *args, **kwargs) -> float:
    print(f"\n{'='*60}")
    print(f"  {label}")
    print(f"{'='*60}")
    t0 = time.perf_counter()
    fn(*args, **kwargs)
    elapsed = time.perf_counter() - t0
    print(f"  ✓ {label} completed in {elapsed:.2f}s")
    return elapsed


# ── Verification ──────────────────────────────────────────────────────────────

def verify_results() -> None:
    print("\n" + "=" * 60)
    print("  Verification against paper-reported values")
    print("=" * 60)

    ok = fail = 0

    def check(name: str, actual, target, tol: float = 0.01) -> None:
        nonlocal ok, fail
        if actual is None:
            print(f"  [SKIP]  {name}: not available")
            return
        diff = abs(actual - target)
        status = "✓" if diff <= tol else "✗"
        flag = "" if diff <= tol else f"  ← expected {target}"
        print(f"  {status}  {name:<40} {actual:.4f}{flag}")
        if diff <= tol:
            ok += 1
        else:
            fail += 1

    # Deduplication
    enriched_path = "data/alerts_enriched.csv"
    if os.path.exists(enriched_path):
        import pandas as pd
        n = len(pd.read_csv(enriched_path))
        reduction = (1 - n / PAPER_TARGETS["raw_alerts"]) * 100
        check("dedup_alerts (should be 392)", n, 392, tol=0)
        check("dedup_reduction_%", reduction, 55.9, tol=0.5)
    else:
        print(f"  [SKIP]  {enriched_path} not found")

    # ML metrics
    if os.path.exists("results.json"):
        with open("results.json") as f:
            r = json.load(f)
        check("XGBoost F1",  r["models"]["xgboost"]["f1"],  0.956, tol=0.005)
        check("XGBoost AUC", r["models"]["xgboost"]["auc"] or 0, 0.956, tol=0.01)
        imp = r.get("feature_importance", {})
        tool_imp = imp.get("tool_enc", imp.get("tool_source", None))
        check("tool_source importance", tool_imp, 0.333, tol=0.01)
    else:
        print("  [SKIP]  results.json not found — run pipeline first")

    # Ablation / LOPO / Bootstrap
    if os.path.exists("ablation_results.json"):
        with open("ablation_results.json") as f:
            a = json.load(f)
        check("LOPO mean F1",           a["lopo"].get("mean"), 0.9156, tol=0.01)
        ci = a.get("bootstrap_ci_95", [None, None])
        check("Bootstrap CI lower",     ci[0], 0.8205, tol=0.02)
        check("Bootstrap CI upper",     ci[1], 1.0,    tol=0.02)
    else:
        print("  [SKIP]  ablation_results.json not found — run pipeline first")

    print(f"\n  Passed: {ok}  Failed: {fail}")
    if fail:
        print("  NOTE: small deviations may occur due to RNG seeding across environments.")


# ── Summary printer ───────────────────────────────────────────────────────────

def print_summary(timings: dict[str, float]) -> None:
    print("\n" + "=" * 60)
    print("  PIPELINE SUMMARY")
    print("=" * 60)

    total = sum(timings.values())
    for step, t in timings.items():
        pct = t / total * 100 if total > 0 else 0
        print(f"  {step:<35} {t:7.2f}s  ({pct:5.1f}%)")
    print(f"  {'Total (pipeline scripts)':<35} {total:7.2f}s")
    print(f"\n  Note: scan overhead (Semgrep 45.2s + Grype 12.1s + Gitleaks 3.0s)")
    print(f"        not measured here — see data collection section in the paper.")

    if os.path.exists("results.json"):
        with open("results.json") as f:
            r = json.load(f)
        m = r["models"]["xgboost"]
        print(f"\n  XGBoost  F1={m['f1']:.4f}  AUC={m['auc']:.4f}  P={m['precision']:.4f}  R={m['recall']:.4f}")

    if os.path.exists("ablation_results.json"):
        with open("ablation_results.json") as f:
            a = json.load(f)
        ci = a.get("bootstrap_ci_95", ["?", "?"])
        print(f"  Bootstrap CI 95%: [{ci[0]}, {ci[1]}]   "
              f"LOPO mean F1: {a['lopo'].get('mean','?')}")


# ── Entry point ───────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(description="End-to-end replication pipeline.")
    parser.add_argument("--enrich",  action="store_true",
                        help="Run NVD API enrichment (requires internet; ~67 CVEs × 6.5s)")
    parser.add_argument("--nvd-key", default=None, metavar="KEY",
                        help="NVD API key for higher rate limit (50 req/30 s)")
    parser.add_argument("--verify",  action="store_true",
                        help="After running, verify results against paper targets")
    parser.add_argument("--scan-dir", default=None, metavar="DIR",
                        help="Directory of raw JSON scan files (skips --from-csv shortcut)")
    args = parser.parse_args()

    timings: dict[str, float] = {}

    # ── Step 1: Normalise + dedup ─────────────────────────────────────────────
    import normalize as norm_mod
    if args.scan_dir:
        t = run_step("Step 1 — Normalize (from scan JSON)",
                     norm_mod.normalize_from_scan_dir,
                     args.scan_dir, "data/alerts_enriched.csv")
    else:
        t = run_step("Step 1 — Normalize (replication shortcut)",
                     norm_mod.normalize_from_csv,
                     "data/alerts_enriched.csv", "data/alerts_enriched.csv")
    timings["normalize"] = t

    # ── Step 2: NVD enrichment (optional) ────────────────────────────────────
    if args.enrich:
        import enrich as enr_mod
        t = run_step("Step 2 — NVD Enrichment",
                     enr_mod.enrich,
                     "data/alerts_enriched.csv",
                     "data/alerts_enriched.csv",
                     args.nvd_key, False)
        timings["enrich"] = t
    else:
        print("\n[Step 2 — NVD Enrichment skipped]")
        print("  Pass --enrich to query the NVD API (adds ~67 × 6.5s ≈ 7 min).")

    # ── Step 3: Train models ──────────────────────────────────────────────────
    import train_models as tm_mod
    t = run_step("Step 3 — Train Models",
                 tm_mod.train,
                 "data/alerts_labeled.csv", "results.json")
    timings["train_models"] = t

    # ── Step 4: Evaluate ──────────────────────────────────────────────────────
    import evaluate as ev_mod
    t = run_step("Step 4 — Evaluate (bootstrap / LOPO / ablation / figures)",
                 ev_mod.evaluate,
                 "data/alerts_labeled.csv", "results.json")
    timings["evaluate"] = t

    print_summary(timings)

    if args.verify:
        verify_results()


if __name__ == "__main__":
    main()
