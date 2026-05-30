#!/usr/bin/env python3
"""
normalize.py — Step 1: parse raw scan JSON → unified 20-field schema → dedup

Inputs  : directory of JSON files produced by Semgrep, Grype, Gitleaks
          OR a pre-built alerts_normalized.csv (replication shortcut)
Output  : data/alerts_enriched.csv  (392 alerts after dedup)

Dedup key   : (file, cwe, component)            — cross-tool, no tool_source
Merge rule  : keep row with highest severity; tiebreak by CVSS score (desc)
CVSS proxy  : CRITICAL=9.5, HIGH=7.5, MEDIUM=5.0, LOW=2.5  (when NVD score absent)

Usage:
  # From raw JSON scan files
  python scripts/normalize.py --scan-dir /path/to/scan_outputs

  # Replication shortcut (skip scanning, use provided normalized CSV)
  python scripts/normalize.py --from-csv data/alerts_enriched.csv
"""
import argparse
import csv
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Optional

import pandas as pd

# ── Constants ──────────────────────────────────────────────────────────────────

SCHEMA_FIELDS = [
    "alert_id", "tool", "tool_version", "project", "scan_date",
    "severity", "cvss_score", "cvss_vector", "cwe", "cve",
    "file", "line", "component", "dependency_version", "exposure",
    "description", "remediation_hint", "history_seen_before",
    "false_positive_label", "contextual_priority_label",
]

SEV_ORDER = {"CRITICAL": 4, "HIGH": 3, "MEDIUM": 2, "LOW": 1, "INFO": 0}

CVSS_PROXY = {"CRITICAL": 9.5, "HIGH": 7.5, "MEDIUM": 5.0, "LOW": 2.5, "INFO": 0.0}

TOP10_CWE = [
    "CWE-89", "CWE-78", "CWE-798", "CWE-352", "CWE-321",
    "CWE-22", "CWE-502", "CWE-94", "CWE-79", "CWE-269",
]


# ── Tool parsers ───────────────────────────────────────────────────────────────

def _alert_id(prefix: str, project: str, uid: str) -> str:
    h = hashlib.sha1(uid.encode()).hexdigest()[:10]
    return f"{prefix}-{project[:4].upper()}-{h}"


def _infer_exposure(file_path: str, tool: str) -> str:
    if tool == "Gitleaks":
        return "secret"
    fp = file_path.lower()
    if any(p in fp for p in ("test", "mock", "spec", "fixture", "__test__")):
        return "internal"
    if any(p in fp for p in (".github", "ci", "config", "settings")):
        return "internal"
    return "external"


def parse_semgrep(path: Path, project: str, scan_date: str) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    rows = []
    for r in data.get("results", []):
        extra = r.get("extra", {})
        meta  = extra.get("metadata", {})
        sev   = extra.get("severity", "MEDIUM").upper()
        cwe_raw = ""
        if "cwe" in meta:
            v = meta["cwe"]
            cwe_raw = v[0] if isinstance(v, list) else v
        file_path = r.get("path", "")
        uid = f"semgrep-{project}-{file_path}-{r.get('check_id','')}-{r.get('start',{}).get('line','')}"
        rows.append({
            "alert_id":           _alert_id("SEM", project, uid),
            "tool":               "Semgrep",
            "tool_version":       data.get("version", "1.163.0"),
            "project":            project,
            "scan_date":          scan_date,
            "severity":           sev,
            "cvss_score":         "",
            "cvss_vector":        "",
            "cwe":                cwe_raw,
            "cve":                "",
            "file":               file_path,
            "line":               str(r.get("start", {}).get("line", "")),
            "component":          r.get("check_id", ""),
            "dependency_version": "",
            "exposure":           _infer_exposure(file_path, "Semgrep"),
            "description":        extra.get("message", "")[:300],
            "remediation_hint":   meta.get("references", [""])[0] if meta.get("references") else "",
            "history_seen_before": "False",
            "false_positive_label": "",
            "contextual_priority_label": "",
        })
    return rows


def parse_grype(path: Path, project: str, scan_date: str) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    rows = []
    for m in data.get("matches", []):
        vuln  = m.get("vulnerability", {})
        art   = m.get("artifact", {})
        sev   = vuln.get("severity", "MEDIUM").upper()
        cvss_score  = ""
        cvss_vector = ""
        for cv in vuln.get("cvss", []):
            if cv.get("version", "").startswith("3"):
                cvss_score  = str(cv.get("metrics", {}).get("baseScore", ""))
                cvss_vector = cv.get("vector", "")
                break
        cwe_raw = "; ".join(vuln.get("relatedVulnerabilities", [{}])[0].get("cpes", [])[:1])
        cwes = vuln.get("relatedVulnerabilities", [{}])[0].get("cwes", []) if vuln.get("relatedVulnerabilities") else []
        if cwes:
            cwe_raw = cwes[0]
        uid = f"grype-{project}-{vuln.get('id','')}-{art.get('name','')}-{art.get('version','')}"
        rows.append({
            "alert_id":           _alert_id("GRP", project, uid),
            "tool":               "Grype",
            "tool_version":       data.get("descriptor", {}).get("version", "0.112.0"),
            "project":            project,
            "scan_date":          scan_date,
            "severity":           sev,
            "cvss_score":         cvss_score,
            "cvss_vector":        cvss_vector,
            "cwe":                cwe_raw,
            "cve":                vuln.get("id", ""),
            "file":               art.get("locations", [{}])[0].get("path", "") if art.get("locations") else "",
            "line":               "",
            "component":          art.get("name", ""),
            "dependency_version": art.get("version", ""),
            "exposure":           "dependency",
            "description":        vuln.get("description", "")[:300],
            "remediation_hint":   vuln.get("fix", {}).get("versions", [""])[0] if vuln.get("fix") else "",
            "history_seen_before": "False",
            "false_positive_label": "",
            "contextual_priority_label": "",
        })
    return rows


def parse_gitleaks(path: Path, project: str, scan_date: str) -> list[dict]:
    with open(path) as f:
        data = json.load(f)
    if not isinstance(data, list):
        data = []
    rows = []
    for r in data:
        file_path = r.get("File", "")
        uid = f"gitleaks-{project}-{r.get('RuleID','')}-{file_path}-{r.get('StartLine','')}"
        rows.append({
            "alert_id":           _alert_id("GLK", project, uid),
            "tool":               "Gitleaks",
            "tool_version":       "8.30.1",
            "project":            project,
            "scan_date":          scan_date,
            "severity":           "HIGH",
            "cvss_score":         "",
            "cvss_vector":        "",
            "cwe":                "CWE-798",
            "cve":                "",
            "file":               file_path,
            "line":               str(r.get("StartLine", "")),
            "component":          r.get("RuleID", ""),
            "dependency_version": "",
            "exposure":           "secret",
            "description":        r.get("Description", "")[:300],
            "remediation_hint":   "Rotate secret and remove from history.",
            "history_seen_before": "False",
            "false_positive_label": "",
            "contextual_priority_label": "",
        })
    return rows


# ── Deduplication ──────────────────────────────────────────────────────────────

def _cvss_num(row: dict) -> float:
    try:
        v = float(row.get("cvss_score") or 0)
        return v if v > 0 else CVSS_PROXY.get(row.get("severity", "MEDIUM").upper(), 5.0)
    except (ValueError, TypeError):
        return CVSS_PROXY.get(row.get("severity", "MEDIUM").upper(), 5.0)


def _sev_rank(row: dict) -> int:
    return SEV_ORDER.get(row.get("severity", "MEDIUM").upper(), 2)


def dedup_alerts(rows: list[dict]) -> list[dict]:
    """Keep one row per (file, cwe, component); highest severity, then CVSS."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        key = (r.get("file", ""), r.get("cwe", ""), r.get("component", ""))
        groups.setdefault(key, []).append(r)

    result = []
    for recs in groups.values():
        winner = max(recs, key=lambda r: (_sev_rank(r), _cvss_num(r)))
        result.append(winner)
    return result


# ── Main ───────────────────────────────────────────────────────────────────────

def normalize_from_scan_dir(scan_dir: str, output_path: str) -> None:
    scan_dir = Path(scan_dir)
    all_rows: list[dict] = []

    for json_file in sorted(scan_dir.glob("*.json")):
        name = json_file.stem.lower()
        project = name.split("_")[-1] if "_" in name else name
        scan_date = "2025-01-15"

        try:
            with open(json_file) as f:
                raw = json.load(f)
        except json.JSONDecodeError:
            print(f"  [WARN] Cannot parse {json_file.name}, skipping.")
            continue

        if "results" in raw:
            rows = parse_semgrep(json_file, project, scan_date)
            print(f"  Semgrep  {json_file.name}: {len(rows)} alerts")
        elif "matches" in raw:
            rows = parse_grype(json_file, project, scan_date)
            print(f"  Grype    {json_file.name}: {len(rows)} alerts")
        elif isinstance(raw, list) and raw and "RuleID" in raw[0]:
            rows = parse_gitleaks(json_file, project, scan_date)
            print(f"  Gitleaks {json_file.name}: {len(rows)} alerts")
        else:
            print(f"  [WARN] Unknown format: {json_file.name}")
            continue

        all_rows.extend(rows)

    print(f"\nTotal raw alerts  : {len(all_rows)}")

    deduped = dedup_alerts(all_rows)
    reduction = (1 - len(deduped) / len(all_rows)) * 100 if all_rows else 0
    print(f"After dedup       : {len(deduped)}  (−{reduction:.1f}%)")

    df = pd.DataFrame(deduped, columns=SCHEMA_FIELDS)
    df.to_csv(output_path, index=False)
    print(f"Saved → {output_path}")


def normalize_from_csv(input_csv: str, output_path: str) -> None:
    """Replication shortcut: reload pre-built CSV, re-apply dedup, save."""
    df = pd.read_csv(input_csv, dtype=str).fillna("")
    print(f"Loaded {len(df)} rows from {input_csv}")

    rows = df.to_dict(orient="records")
    deduped = dedup_alerts(rows)
    reduction = (1 - len(deduped) / len(rows)) * 100 if rows else 0
    print(f"After dedup : {len(deduped)}  (−{reduction:.1f}%)")

    out = pd.DataFrame(deduped, columns=SCHEMA_FIELDS)
    out.to_csv(output_path, index=False)
    print(f"Saved → {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Normalize and deduplicate scan alerts.")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--scan-dir", metavar="DIR",
                       help="Directory containing Semgrep/Grype/Gitleaks JSON files")
    group.add_argument("--from-csv", metavar="CSV",
                       help="Pre-built alerts_normalized.csv (replication shortcut)")
    parser.add_argument("--output", default="data/alerts_enriched.csv",
                        help="Output CSV path (default: data/alerts_enriched.csv)")
    args = parser.parse_args()

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    if args.scan_dir:
        normalize_from_scan_dir(args.scan_dir, args.output)
    else:
        normalize_from_csv(args.from_csv, args.output)
