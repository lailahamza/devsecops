# Replication Package — AI-Augmented Alert Normalization and Vulnerability Prioritization in Multi-Tool DevSecOps Pipelines

IEEE Conference Paper · LTI Lab, Chouaib Doukkali University & L2IS Lab, Cadi Ayyad University

---

## Overview

This repository contains the complete replication package for the paper. The pipeline ingests raw security alerts from three tools (Semgrep, Grype, Gitleaks), normalises and deduplicates them into a unified 20-field schema, enriches alerts via the NVD API, then applies ML classifiers for vulnerability prioritisation and false-positive reduction.

**Key results:**
- Deduplication: 889 → 392 alerts (−55.9%, rule-based, no ML)
- XGBoost: F1 = 0.956, AUC = 0.993 vs. CVSS-only baseline F1 = 0.529
- Bootstrap 95% CI on macro-F1: [0.8205, 1.0000] (B = 1 000)
- LOPO cross-project mean F1 = 0.9156
- Total pipeline overhead: 67.03 s (scan-inclusive)

---

## Repository Structure

```
.
├── README.md                    # this file
├── Dockerfile                   # reproducible environment
├── requirements.txt             # Python dependencies (pip)
├── environment.yml              # Python dependencies (conda)
│
├── pipeline_ml.py               # Steps 1–7: labelling → models → results.json
├── run_analyses.py              # Steps R20/R22/R23: bootstrap CI, ablation, LOPO, overhead
│
├── alerts_labeled.csv           # 173 CRITICAL/HIGH alerts with TP/FP/uncertain labels
├── alerts_enriched.csv          # 392 deduplicated alerts (full normalised schema, 20 fields)
├── results.json                 # ML metrics: F1, AUC, NDCG@10, FPRR, overhead
├── ablation_results.json        # Ablation + LOPO + Bootstrap CI
│
├── fig1_architecture.png        # Pipeline architecture (4-stage)
├── fig2_dedup.png               # Deduplication bar chart by project
├── fig3_normalization.png       # Normalisation pipeline (5 steps)
├── fig4_feature_importance.png  # XGBoost feature importances
├── fig5_confusion_matrix.png    # XGBoost confusion matrix (test set, N=35)
│
└── ieee_devsecops_ai_final.tex  # Final LaTeX source (IEEEtran)
```

---

## Reproducing the Experiments

### 1 — Install security scanning tools

```bash
# Semgrep v1.163.0
pip install semgrep==1.163.0

# Grype v0.112.0  (macOS / Linux)
curl -sSfL https://raw.githubusercontent.com/anchore/grype/main/install.sh \
  | sh -s -- -b /usr/local/bin v0.112.0

# Gitleaks v8.30.1
# macOS
brew install gitleaks
# Linux
wget https://github.com/gitleaks/gitleaks/releases/download/v8.30.1/gitleaks_8.30.1_linux_x64.tar.gz \
  && tar -xzf gitleaks_8.30.1_linux_x64.tar.gz -C /usr/local/bin gitleaks
```

### 2 — Install Python dependencies

```bash
# Option A — pip
pip install -r requirements.txt

# Option B — conda
conda env create -f environment.yml
conda activate devsecops-paper
```

### 3 — Run security scans (on target projects)

All six target projects were scanned at commit HEAD in January 2025.

```bash
# Semgrep — SAST (auto ruleset, ~4 000 rules)
semgrep --config auto --json \
        -o semgrep_<project>.json <project_path>

# Grype — SCA (update DB first)
grype db update
grype dir:<project_path> -o json > grype_<project>.json

# Gitleaks — secrets (full history)
gitleaks detect --source <project_path> \
                --report-format json \
                --report-path gitleaks_<project>.json
```

Target projects scanned (GitHub):

| Project | Language | Alerts (raw) |
|---|---|---|
| WebGoat | Java | — |
| PyGoat | Python | — |
| DVWA | PHP | — |
| Juice-Shop | JavaScript | 311 (Grype) |
| NodeGoat | JavaScript | — |
| Vuln. Flask | Python | 96 (Gitleaks) |

Total raw output: **889 alerts** across all tools and projects.

### 4 — Run normalisation + ML pipeline

```bash
# Full pipeline: labelling, model training, FPRR, feature importance, results.json
python pipeline_ml.py

# Bootstrap CI, ablation (tool_source), LOPO, overhead table
python run_analyses.py
```

Expected outputs:
- `alerts_labeled.csv` — 173 labelled alerts (TP/FP/uncertain)
- `results.json` — all ML metrics
- `ablation_results.json` — ablation + LOPO + bootstrap CI
- `fig4_feature_importance.png` — updated feature importance plot
- `fig5_confusion_matrix.png` — confusion matrix (test set)

### 5 — Reproduce individual metrics

```python
import json

with open("results.json") as f:
    r = json.load(f)

print("XGBoost F1 :", r["models"]["xgboost"]["f1"])          # 0.9562
print("XGBoost AUC:", r["models"]["xgboost"]["auc"])          # 0.9930
print("CVSS-only F1:", r["models"]["B1_cvss_only"]["f1"])     # 0.5290

with open("ablation_results.json") as f:
    a = json.load(f)

print("Bootstrap CI:", a["bootstrap_ci_95"])                  # [0.8205, 1.0]
print("LOPO mean F1:", a["lopo"]["mean"])                     # 0.9156
```

---

## Tool Versions

| Tool | Version | Role |
|---|---|---|
| Semgrep | 1.163.0 | SAST — static analysis |
| Grype | 0.112.0 | SCA — dependency vulnerabilities |
| Gitleaks | 8.30.1 | Secret / credential detection |
| Python | 3.10 | ML pipeline |
| XGBoost | 1.7.x | Primary classifier |
| scikit-learn | 1.3.x | LR, RF, evaluation |
| NVD API | v2.0 | CVE enrichment (scan date: 2025-01-15) |

---

## Dataset Description

### `alerts_labeled.csv` (N = 173)

Subset of CRITICAL/HIGH severity alerts manually labelled by two domain experts (Cohen κ = 0.71).

| Column | Description |
|---|---|
| `alert_id` | Unique identifier |
| `tool` | Semgrep / Grype / Gitleaks |
| `tool_version` | Tool version string |
| `project` | Target project name |
| `scan_date` | ISO date of scan (2025-01-xx) |
| `severity` | CRITICAL / HIGH / MEDIUM / LOW |
| `cvss_score` | CVSS v3.1 score (NaN for non-CVE alerts) |
| `cvss_vector` | CVSS v3.1 vector string |
| `cwe` | CWE identifier (e.g. CWE-89) |
| `cve` | CVE identifier if applicable |
| `file` | Source file path |
| `line` | Line number |
| `component` | Affected package/component |
| `dependency_version` | Vulnerable version |
| `exposure` | external / internal / dependency / secret |
| `description` | Alert description |
| `remediation_hint` | Suggested fix |
| `history_seen_before` | Boolean — alert seen in previous scans |
| `false_positive_label` | **TP** (30) / **FP** (17) / **uncertain** (126) |
| `contextual_priority_label` | critical / high / medium / low |

**Label distribution:** TP = 30 (17.3%), uncertain = 126 (72.8%), FP = 17 (9.8%).  
Uncertain alerts are **excluded from ML training** — only TP/FP used.

### `alerts_enriched.csv` (N = 392)

Full deduplicated dataset (889 raw → 392 after rule-based dedup, −55.9%). Same 20-field schema. The `false_positive_label` and `contextual_priority_label` columns are null for this file — labelling was applied only to the 173 CRITICAL/HIGH subset in `alerts_labeled.csv`.

---

## Annotation Protocol

Two annotators (one security engineer, one DevSecOps practitioner) independently labelled alerts using four criteria:

1. **Reachability** — is the vulnerable code path reachable from an entry point?
2. **Exploitability** — CVSS exploitability sub-score ≥ 2.0 or known exploit (CISA KEV)?
3. **Context** — does the file/component belong to production code (not test/mock)?
4. **Deduplication** — is this a novel occurrence (not a known recurring alert)?

Disagreements resolved by majority vote; borderline cases labelled *uncertain* and excluded from training.

---

## Experimental Notes

- **Data leakage prevention:** the 80/20 train/test split uses `random_state=42`; all preprocessing (label encoding, feature engineering) is fit on the training set only and applied to test.
- **FPRR calculation:** 17 confirmed FPs all fall in the training set; FPRR on the held-out test set is not computable (0 FPs in test) — this is documented in the paper (Table VIII).
- **RAG / Remediation Generator:** designed as a future component; **not evaluated** in this paper.
- **NVD enrichment:** 67 of 392 alerts have a CVE cross-reference; enrichment latency (6.71 s) includes network round-trips to `services.nvd.nist.gov`.

---

## Citation

```bibtex
@inproceedings{hamza2025devsecops,
  title     = {AI-Augmented Alert Normalization and Vulnerability Prioritization
               in Multi-Tool DevSecOps Pipelines},
  author    = {Hamza, Laila and Lachgar, Mohamed and Zouani, Younes and Errattahi, Rahhal},
  booktitle = {Proceedings of the IEEE International Conference},
  year      = {2025},
  note      = {LTI Lab, Chouaib Doukkali University;
               L2IS Lab, Cadi Ayyad University}
}
```

---

## Authors

| Name | Affiliation | Email |
|---|---|---|
| Laila Hamza | LTI Lab, Chouaib Doukkali University | laila.h003@ucd.ac.ma |
| Mohamed Lachgar | L2IS Lab, Cadi Ayyad University | m.lachgar@uca.ac.ma |
| Younes Zouani | LTI Lab, Chouaib Doukkali University | y.zouani@ucd.ac.ma |
| Rahhal Errattahi | LTI Lab, Chouaib Doukkali University | errattahi.r@ucd.ac.ma |

---

## License

Data and code released for academic replication purposes.
