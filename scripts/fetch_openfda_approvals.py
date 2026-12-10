"""Reproducible FDA CDER + openFDA Novel Drug Approvals fetcher.

Scrapes FDA's official Novel Drug Approvals tables (2025, 2026, or future years)
and enriches each drug with verbatim prescribing information sections from the
openFDA Drug Label API (`https://api.fda.gov/drug/label.json`).

Usage:
    python scripts/fetch_openfda_approvals.py --years 2025 2026 --out data/fda_2025_2026_approvals.json
"""

from __future__ import annotations

import argparse
import html
import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import requests

FDA_URL_TEMPLATE = (
    "https://www.fda.gov/drugs/novel-drug-approvals-fda/novel-drug-approvals-{year}"
)
OPENFDA_LABEL_URL = "https://api.fda.gov/drug/label.json"


def _clean_html(text: str) -> str:
    text = html.unescape(text or "")
    text = re.sub(r"<[^>]+>", " ", text)
    text = text.replace("\u00a0", " ")
    text = re.sub(r"\bDrug Trials Snapshot\b", "", text, flags=re.I)
    text = re.sub(r"\bPress Release\b", "", text, flags=re.I)
    return re.sub(r"\s+", " ", text).strip()


def _truncate(text: str, max_len: int = 650) -> str:
    text = re.sub(r"\s+", " ", (text or "")).strip()
    if len(text) <= max_len:
        return text
    return text[:max_len].rstrip() + "..."


def fetch_fda_year_table(year: int) -> list[dict[str, Any]]:
    url = FDA_URL_TEMPLATE.format(year=year)
    resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=30)
    resp.raise_for_status()
    rows = re.findall(r"<tr[^>]*>([\s\S]*?)</tr>", resp.text, flags=re.I)

    drugs: list[dict[str, Any]] = []
    for row in rows:
        cells = [
            _clean_html(m)
            for m in re.findall(r"<t[dh][^>]*>([\s\S]*?)</t[dh]>", row, flags=re.I)
        ]
        if len(cells) >= 5 and re.match(r"^\d+\.?$", cells[0]):
            num = int(cells[0].rstrip("."))
            drugs.append(
                {
                    "id": f"fda_{year}_{num}",
                    "approval_year": year,
                    "fda_number": num,
                    "brand_name": cells[1],
                    "active_ingredient": cells[2],
                    "approval_date": cells[3],
                    "fda_approved_use": cells[4],
                    "pharm_class": [],
                    "mechanism_of_action": "",
                    "dosage_and_administration": "",
                    "indications_and_usage": "",
                    "contraindications": "",
                    "warnings_summary": "",
                    "openfda_verified": False,
                }
            )
    return drugs


def enrich_with_openfda(drugs: list[dict[str, Any]], batch_size: int = 10) -> int:
    matched = 0
    for i in range(0, len(drugs), batch_size):
        chunk = drugs[i : i + batch_size]
        terms = []
        for d in chunk:
            clean_brand = re.sub(r"[^A-Za-z0-9 \-]", "", d["brand_name"]).strip()
            if clean_brand:
                terms.append(f'openfda.brand_name:"{clean_brand}"')
        if not terms:
            continue
        try:
            r = requests.get(
                OPENFDA_LABEL_URL,
                params={"search": " OR ".join(terms), "limit": 50},
                timeout=25,
            )
            if r.status_code != 200:
                continue
            results = r.json().get("results", [])
        except Exception:
            continue

        for d in chunk:
            b_lower = d["brand_name"].lower().strip()
            hit = None
            for res in results:
                brands = [x.lower().strip() for x in res.get("openfda", {}).get("brand_name", [])]
                if any(b == b_lower or b_lower in b for b in brands):
                    hit = res
                    break
            if hit:
                d["openfda_verified"] = True
                matched += 1
                ofda = hit.get("openfda", {})
                d["pharm_class"] = ofda.get("pharm_class_epc") or ofda.get("pharm_class_moa") or []
                d["mechanism_of_action"] = _truncate(" ".join(hit.get("mechanism_of_action", [])), 500)
                d["dosage_and_administration"] = _truncate(" ".join(hit.get("dosage_and_administration", [])), 650)
                d["indications_and_usage"] = _truncate(" ".join(hit.get("indications_and_usage", [])), 500)
                d["contraindications"] = _truncate(" ".join(hit.get("contraindications", [])), 400)
                d["warnings_summary"] = _truncate(" ".join(hit.get("warnings_and_cautions", [])), 400)
        time.sleep(0.3)
    return matched


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch FDA CDER novel drug approvals + openFDA labels.")
    parser.add_argument("--years", nargs="+", type=int, default=[2025, 2026])
    parser.add_argument("--out", type=str, default="data/fda_2025_2026_approvals.json")
    args = parser.parse_args()

    all_drugs: list[dict[str, Any]] = []
    for yr in args.years:
        print(f"Fetching FDA CDER novel approvals for {yr}...")
        all_drugs.extend(fetch_fda_year_table(yr))
    print(f"Parsed {len(all_drugs)} official FDA approvals. Enriching via openFDA...")
    matched = enrich_with_openfda(all_drugs)
    print(f"Matched openFDA package inserts for {matched}/{len(all_drugs)} drugs.")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "source": "Official FDA CDER Novel Drug Approvals enriched with openFDA Drug Label API",
            "fetched_utc": datetime.now(timezone.utc).isoformat(),
            "years": args.years,
            "total_drugs": len(all_drugs),
            "openfda_label_matches": matched,
        },
        "drugs": all_drugs,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"Saved -> {out_path}")


if __name__ == "__main__":
    main()
