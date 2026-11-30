"""Read-only streaming audit. Run from the project root with Python 3."""

import csv
import json
import math
from collections import Counter
from datetime import date, datetime, timezone
from functools import lru_cache
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "857911_bundle_2/tranall_link_26122024.csv"
OUTPUT = ROOT / "reports/phase1"
MISSING = {"", "NA", "N/A", "nan", "NaN", "NULL", "NO DATA!", "INVALID!", "Not recorded"}
IDENTIFIERS = {"transactionid", "LMK_KEY", "BUILDING_REFERENCE_NUMBER", "UPRN", "paon", "saon"}
METADATA = {"recordstatus", "categorytype", "classt", "UPRN_SOURCE", "TRANSACTION_TYPE"}
DATES = {"dateoftransfer", "INSPECTION_DATE", "LODGEMENT_DATE", "LODGEMENT_DATETIME"}
LOCATION = {"postcode", "street", "locality", "towncity", "district", "county", "lad23cd", "LOCAL_AUTHORITY", "CONSTITUENCY", "COUNTY", "LOCAL_AUTHORITY_LABEL", "CONSTITUENCY_LABEL", "POSTTOWN"}


@lru_cache(maxsize=50000)
def parse_date(value):
    try:
        return date.fromisoformat(value[:10])
    except ValueError:
        return None


def role(name):
    if name == "price":
        return "target"
    if name == "priceper":
        return "exclude_target_leakage"
    if name in IDENTIFIERS:
        return "identity_or_matching"
    if name in METADATA:
        return "audit_metadata_review"
    if name in DATES:
        return "time_validation_or_engineering"
    if name in LOCATION:
        return "location_candidate_review_vintage"
    return "property_candidate_requires_available_EPC"


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    years = Counter()
    eligible_years = Counter()
    types = Counter()
    categories = Counter()
    missing = Counter()
    distinct = {}
    min_date = None
    max_date = None
    started = datetime.now(timezone.utc).isoformat()
    with SOURCE.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, strict=True)
        columns = next(reader)
        indexes = {name: columns.index(name) for name in columns}
        distinct = {name: set() for name in columns}
        for number, row in enumerate(reader, 1):
            counts["rows"] += 1
            if len(row) != len(columns):
                counts["wrong_width"] += 1
                continue
            sale = parse_date(row[indexes["dateoftransfer"]])
            lodged = parse_date(row[indexes["LODGEMENT_DATE"]])
            inspected = parse_date(row[indexes["INSPECTION_DATE"]])
            try:
                price = float(row[indexes["price"]])
                positive_price = math.isfinite(price) and price > 0
            except ValueError:
                positive_price = False
            counts["invalid_or_nonpositive_price"] += not positive_price
            counts["invalid_sale_date"] += sale is None
            counts["invalid_lodgement_date"] += lodged is None
            counts["invalid_inspection_date"] += inspected is None
            property_type = row[indexes["propertytype"]]
            types[property_type] += 1
            categories[row[indexes["categorytype"]]] += 1
            counts["missing_postcode"] += row[indexes["postcode"]] in MISSING
            counts["missing_uprn"] += row[indexes["UPRN"]] in MISSING
            if sale:
                years[sale.year] += 1
                min_date = min(min_date or sale, sale)
                max_date = max(max_date or sale, sale)
            if sale and lodged:
                counts["epc_lodged_after_sale"] += lodged > sale
            date_eligible = bool(sale and lodged and inspected and inspected <= lodged <= sale)
            eligible = date_eligible and positive_price and property_type in {"D", "S", "T", "F"}
            if eligible:
                counts["preliminary_eligible_rows"] += 1
                eligible_years[sale.year] += 1
            # Systematic coverage diagnostic, not the final modeling sample.
            if eligible and counts["preliminary_eligible_rows"] % 500 == 1:
                counts["profile_sample_rows"] += 1
                for name, value in zip(columns, row):
                    if value.strip() in MISSING:
                        missing[name] += 1
                    elif len(distinct[name]) < 64:
                        distinct[name].add(value)
            if number % 2000000 == 0:
                print(f"Audited {number:,} rows, {counts['preliminary_eligible_rows']:,} preliminarily eligible", flush=True)

    sample_size = counts["profile_sample_rows"]
    profile = []
    for name in columns:
        profile.append({
            "column": name,
            "provisional_role": role(name),
            "sample_missing_percent": round(100 * missing[name] / sample_size, 3) if sample_size else None,
            "distinct_count_capped_at_64": len(distinct[name]),
        })
    with (OUTPUT / "column_audit.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(profile[0]))
        writer.writeheader()
        writer.writerows(profile)
    report = {
        "started_utc": started,
        "completed_utc": datetime.now(timezone.utc).isoformat(),
        "source": str(SOURCE.relative_to(ROOT)),
        "source_bytes": SOURCE.stat().st_size,
        "column_count": len(columns),
        "counts": dict(counts),
        "min_sale_date": str(min_date),
        "max_sale_date": str(max_date),
        "rows_by_sale_year": dict(sorted(years.items())),
        "preliminary_eligible_by_year": dict(sorted(eligible_years.items())),
        "property_types": dict(types),
        "transaction_categories": dict(categories),
        "varying_property_candidates_under_50_percent_missing": sum(
            p["provisional_role"] == "property_candidate_requires_available_EPC"
            and p["distinct_count_capped_at_64"] > 1
            and p["sample_missing_percent"] < 50 for p in profile
        ),
        "limitations": [
            "Preliminary eligibility does not establish unique sales or match validity.",
            "Availability uses calendar dates; same-day time ordering remains unresolved.",
            "Field missingness uses every 500th eligible row, not a random representative sample.",
            "Missingness excludes listed placeholders; further field-specific sentinel checks remain.",
            "No imputation, deduplication, matching recovery, or model training is performed.",
        ],
    }
    (OUTPUT / "audit.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
