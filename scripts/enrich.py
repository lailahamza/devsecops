#!/usr/bin/env python3
"""
enrich.py — Step 2: NVD API v2 enrichment for CVE-bearing alerts

For each alert where `cve` starts with "CVE-", queries the NVD REST API v2
to retrieve CVSS v3.1 base score, vector string, and CWE identifiers.
Merges results back into alerts_enriched.csv.

API endpoint : https://services.nvd.nist.gov/rest/json/cves/2.0
Rate limit   : 5 requests/30 s (unauthenticated); 50/30 s with API key
NVD DB date  : 2025-01-15 (paper scan date)

Usage:
  python scripts/enrich.py \
      --input  data/alerts_enriched.csv \
      --output data/alerts_enriched.csv   # overwrites in-place by default

  # With NVD API key (recommended for >67 CVEs)
  python scripts/enrich.py --api-key YOUR_KEY

  # Dry run — print what would be enriched
  python scripts/enrich.py --dry-run
"""
import argparse
import time
import os

import pandas as pd
import requests

# ── NVD API ────────────────────────────────────────────────────────────────────

NVD_URL    = "https://services.nvd.nist.gov/rest/json/cves/2.0"
SLEEP_ANON = 6.5   # seconds between requests (unauthenticated: 5 req/30 s)
SLEEP_AUTH = 0.7   # seconds with API key

MAX_RETRIES = 3
TIMEOUT     = 15


def fetch_nvd(cve_id: str, api_key: str | None = None) -> dict | None:
    """Return NVD CVE item dict or None on failure."""
    headers = {"apiKey": api_key} if api_key else {}
    params  = {"cveId": cve_id}

    for attempt in range(1, MAX_RETRIES + 1):
        try:
            r = requests.get(NVD_URL, params=params, headers=headers,
                             timeout=TIMEOUT)
            if r.status_code == 200:
                data = r.json()
                vulns = data.get("vulnerabilities", [])
                return vulns[0].get("cve") if vulns else None
            if r.status_code == 404:
                return None
            print(f"  [WARN] {cve_id}: HTTP {r.status_code} (attempt {attempt})")
        except requests.RequestException as e:
            print(f"  [WARN] {cve_id}: {e} (attempt {attempt})")
        time.sleep(SLEEP_ANON * attempt)
    return None


def extract_cvss31(cve_item: dict) -> tuple[str, str]:
    """Return (score, vector) for CVSS v3.1; fallback to v3.0 then ''."""
    metrics = cve_item.get("metrics", {})
    for key in ("cvssMetricV31", "cvssMetricV30"):
        entries = metrics.get(key, [])
        if entries:
            d = entries[0].get("cvssData", {})
            return str(d.get("baseScore", "")), d.get("vectorString", "")
    return "", ""


def extract_cwe(cve_item: dict) -> str:
    """Return first CWE identifier from weaknesses list."""
    for w in cve_item.get("weaknesses", []):
        for desc in w.get("description", []):
            val = desc.get("value", "")
            if val.startswith("CWE-") and not val.endswith("noinfo"):
                return val
    return ""


# ── Main ───────────────────────────────────────────────────────────────────────

def enrich(input_path: str, output_path: str, api_key: str | None,
           dry_run: bool) -> None:
    df = pd.read_csv(input_path, dtype=str).fillna("")

    cve_mask  = df["cve"].str.startswith("CVE-", na=False)
    cve_rows  = df[cve_mask]
    cve_ids   = cve_rows["cve"].unique().tolist()

    print(f"Alerts total      : {len(df)}")
    print(f"CVE-bearing alerts: {len(cve_rows)}  ({len(cve_ids)} unique CVEs)")

    if dry_run:
        print("\n[DRY RUN] CVEs that would be queried:")
        for c in cve_ids:
            print(f"  {c}")
        return

    sleep_sec = SLEEP_AUTH if api_key else SLEEP_ANON
    cache: dict[str, dict | None] = {}

    for i, cve_id in enumerate(cve_ids, 1):
        print(f"  [{i:3d}/{len(cve_ids)}] {cve_id} ...", end=" ", flush=True)
        item = fetch_nvd(cve_id, api_key)
        cache[cve_id] = item
        if item:
            score, vec = extract_cvss31(item)
            cwe         = extract_cwe(item)
            print(f"CVSS={score or '—'}  CWE={cwe or '—'}")
        else:
            print("not found")
        if i < len(cve_ids):
            time.sleep(sleep_sec)

    enriched = 0
    for idx, row in df.iterrows():
        cve_id = row.get("cve", "")
        if not cve_id.startswith("CVE-"):
            continue
        item = cache.get(cve_id)
        if not item:
            continue
        score, vec = extract_cvss31(item)
        cwe         = extract_cwe(item)
        if score and not row["cvss_score"]:
            df.at[idx, "cvss_score"] = score
        if vec and not row["cvss_vector"]:
            df.at[idx, "cvss_vector"] = vec
        if cwe and not row["cwe"]:
            df.at[idx, "cwe"] = cwe
        enriched += 1

    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    df.to_csv(output_path, index=False)
    print(f"\nEnriched {enriched} alerts.")
    print(f"Saved → {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NVD API v2 enrichment.")
    parser.add_argument("--input",   default="data/alerts_enriched.csv")
    parser.add_argument("--output",  default="data/alerts_enriched.csv")
    parser.add_argument("--api-key", default=None,
                        help="NVD API key (faster rate limit: 50 req/30 s)")
    parser.add_argument("--dry-run", action="store_true",
                        help="List CVEs without querying the API")
    args = parser.parse_args()

    enrich(args.input, args.output, args.api_key, args.dry_run)
