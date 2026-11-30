"""Reproducible, disk-backed Phase 2 audit and cleaning.

Run .venv/bin/python scripts/phase2.py. Checkpoints are keyed by SQL and
source file size/mtime. No target-informed fitting or sampling is performed.
"""

import argparse
import csv
import hashlib
import json
import re
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
CACHE = ROOT / "data/phase2_cache"
OUT = ROOT / "data/processed"
REPORT = ROOT / "reports/phase2"
SOURCES = {
    "linked": ROOT / "857911_bundle_2/tranall_link_26122024.csv",
    "epc": ROOT / "857911_bundle_1/epc_2024.csv",
    "ppd": ROOT / "857911_bundle_2/LRPPD_26122024.csv",
}
CHECKPOINTS = {}
NUMERIC = {
    "CURRENT_ENERGY_EFFICIENCY", "POTENTIAL_ENERGY_EFFICIENCY",
    "ENVIRONMENT_IMPACT_CURRENT", "ENVIRONMENT_IMPACT_POTENTIAL",
    "ENERGY_CONSUMPTION_CURRENT", "ENERGY_CONSUMPTION_POTENTIAL",
    "CO2_EMISSIONS_CURRENT", "CO2_EMISS_CURR_PER_FLOOR_AREA", "CO2_EMISSIONS_POTENTIAL",
    "LIGHTING_COST_CURRENT", "LIGHTING_COST_POTENTIAL", "HEATING_COST_CURRENT", "HEATING_COST_POTENTIAL",
    "HOT_WATER_COST_CURRENT", "HOT_WATER_COST_POTENTIAL", "TOTAL_FLOOR_AREA",
    "FLAT_STOREY_COUNT", "MULTI_GLAZE_PROPORTION", "EXTENSION_COUNT", "NUMBER_HABITABLE_ROOMS",
    "NUMBER_HEATED_ROOMS", "LOW_ENERGY_LIGHTING", "NUMBER_OPEN_FIREPLACES", "WIND_TURBINE_COUNT",
    "UNHEATED_CORRIDOR_LENGTH", "FLOOR_HEIGHT", "PHOTO_SUPPLY", "FIXED_LIGHTING_OUTLETS_COUNT",
    "LOW_ENERGY_FIXED_LIGHT_COUNT",
}
PERCENTAGES = {"MULTI_GLAZE_PROPORTION", "LOW_ENERGY_LIGHTING", "PHOTO_SUPPLY"}
COUNTS = {"FLAT_STOREY_COUNT", "EXTENSION_COUNT", "NUMBER_HABITABLE_ROOMS", "NUMBER_HEATED_ROOMS",
          "NUMBER_OPEN_FIREPLACES", "WIND_TURBINE_COUNT", "FIXED_LIGHTING_OUTLETS_COUNT", "LOW_ENERGY_FIXED_LIGHT_COUNT"}
AUDIT_EPC = {"LMK_KEY", "BUILDING_REFERENCE_NUMBER", "UPRN", "UPRN_SOURCE", "INSPECTION_DATE",
    "LODGEMENT_DATE", "LODGEMENT_DATETIME", "TRANSACTION_TYPE", "LOCAL_AUTHORITY", "CONSTITUENCY", "COUNTY",
    "LOCAL_AUTHORITY_LABEL", "CONSTITUENCY_LABEL", "POSTTOWN"}


def literal(value):
    return "'" + str(value).replace("'", "''") + "'"


def identifier(value):
    return '"' + value.replace('"', '""') + '"'


def headers(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return next(csv.reader(stream))


def normalized_name(name):
    return "epc_" + name.lower() if name.isupper() else name


def connect():
    for directory in (CACHE, OUT, REPORT):
        directory.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect(str(CACHE / "working.duckdb"))
    con.execute("SET memory_limit='1500MB'")
    con.execute("SET threads=2")
    con.execute("SET preserve_insertion_order=false")
    con.execute(f"SET temp_directory={literal(CACHE / 'spill')}")
    return con


def checkpoint(con, name, sql, directory=CACHE):
    destination = directory / f"{name}.parquet"
    metadata = destination.with_suffix(".json")
    inputs = {k: [p.stat().st_size, p.stat().st_mtime_ns] for k, p in SOURCES.items()}
    dependencies = {k: v for k, v in CHECKPOINTS.items() if re.search(r"\b" + k + r"\b", sql)}
    signature_text = sql + json.dumps(inputs, sort_keys=True)
    if dependencies:
        signature_text += json.dumps(dependencies, sort_keys=True)
    signature = hashlib.sha256(signature_text.encode()).hexdigest()
    if destination.exists() and metadata.exists() and json.loads(metadata.read_text()).get("signature") == signature:
        print(f"Reusing {name}", flush=True)
    else:
        started = time.monotonic()
        print(f"Building {name}", flush=True)
        partial = destination.with_suffix(".partial.parquet")
        partial.unlink(missing_ok=True)
        con.execute(f"COPY ({sql}) TO {literal(partial)} (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 50000)")
        partial.replace(destination)
        metadata.write_text(json.dumps({"signature": signature, "seconds": round(time.monotonic()-started, 2), "source_files": inputs}, indent=2)+"\n")
    con.execute(f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM read_parquet({literal(destination)})")
    CHECKPOINTS[name] = signature


def csv_source(path):
    names = [normalized_name(n) for n in headers(path)]
    names_sql = "[" + ",".join(map(literal, names)) + "]"
    return f"read_csv({literal(path)}, header=true, all_varchar=true, names={names_sql}, delim=',', quote='\"', escape='\"', strict_mode=true, null_padding=false)"


def stage_sources(con):
    linked = headers(SOURCES["linked"])
    anchor = linked[:19] + ["BUILDING_REFERENCE_NUMBER", "UPRN", "INSPECTION_DATE", "LODGEMENT_DATE", "LODGEMENT_DATETIME", "PROPERTY_TYPE", "TENURE", "LOCAL_AUTHORITY_LABEL", "POSTTOWN"]
    select = ",".join(identifier(normalized_name(n)) for n in anchor)
    checkpoint(con, "linked", f"SELECT {select} FROM {csv_source(SOURCES['linked'])}")
    checkpoint(con, "epc_raw", f"SELECT * FROM {csv_source(SOURCES['epc'])}")
    checkpoint(con, "ppd", f"SELECT * FROM {csv_source(SOURCES['ppd'])}")


def report_query(con, name, sql):
    cursor = con.execute(sql)
    columns = [c[0] for c in cursor.description]
    rows = cursor.fetchall()
    with (REPORT / f"{name}.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(columns)
        writer.writerows(rows)
    return [dict(zip(columns, row)) for row in rows]


def run_cleaning(con):
    con.execute("""CREATE OR REPLACE MACRO text_value(x) AS
        CASE WHEN lower(trim(x)) IN ('','na','n/a','nan','null','no data!','invalid!','not recorded','unknown')
        THEN NULL ELSE trim(x) END""")
    con.execute("""CREATE OR REPLACE MACRO postcode_value(x) AS
        regexp_replace(upper(trim(x)), '\\s+', '', 'g')""")
    con.execute("""CREATE OR REPLACE MACRO history_key(brn,uprn,lmk) AS
        CASE WHEN try_cast(brn AS BIGINT)>0 THEN 'B:'||cast(try_cast(brn AS BIGINT) AS VARCHAR)
        WHEN try_cast(uprn AS BIGINT)>0 THEN 'U:'||cast(try_cast(uprn AS BIGINT) AS VARCHAR)
        ELSE 'C:'||lmk END""")

    checkpoint(con, "linked_ids", """
        SELECT transactionid, count(*) AS occurrences,
          count(DISTINCT (price,dateoftransfer,postcode,propertytype,oldnew,duration,paon,saon,street,towncity)) AS sale_versions,
          count(DISTINCT history_key(epc_building_reference_number,epc_uprn,epc_lmk_key)) AS identity_versions,
          count(DISTINCT epc_lmk_key) AS certificate_versions
        FROM linked GROUP BY transactionid
    """)
    checkpoint(con, "epc_ids", """
        SELECT epc_lmk_key, count(*) AS occurrences FROM epc_raw GROUP BY epc_lmk_key
    """)
    checkpoint(con, "epc_history", """
        SELECT r.epc_lmk_key, history_key(epc_building_reference_number,epc_uprn,r.epc_lmk_key) AS history_id,
          try_cast(epc_uprn AS BIGINT) AS uprn,
          try_cast(epc_lodgement_date AS DATE) AS lodged,
          try_cast(epc_inspection_date AS DATE) AS inspected,
          try_cast(epc_lodgement_datetime AS TIMESTAMPTZ) AS lodged_at,
          epc_property_type,epc_tenure,epc_local_authority_label,epc_posttown,
          i.occurrences AS certificate_id_occurrences
        FROM epc_raw r JOIN epc_ids i USING(epc_lmk_key)
        WHERE i.occurrences=1 AND text_value(r.epc_lmk_key) IS NOT NULL
    """)
    checkpoint(con, "identity_audit", """
        SELECT history_id,count(*) AS certificates,count(DISTINCT uprn) FILTER(WHERE uprn>0) AS uprn_versions,
          min(lodged) AS first_lodged,max(lodged) AS last_lodged
        FROM epc_history GROUP BY history_id
    """)
    checkpoint(con, "sales", """
        SELECT l.* EXCLUDE(price,dateoftransfer,postcode),try_cast(price AS DOUBLE) AS price,
          try_cast(dateoftransfer AS DATE) AS sale_date,postcode_value(postcode) AS postcode,
          history_key(epc_building_reference_number,epc_uprn,epc_lmk_key) AS history_id,
          i.occurrences AS source_occurrences,i.sale_versions,i.identity_versions,
          sha256(concat_ws('|',postcode_value(postcode),upper(trim(coalesce(paon,''))),
            upper(trim(coalesce(saon,''))),upper(trim(coalesce(street,''))))) AS address_key
        FROM linked l JOIN linked_ids i USING(transactionid)
        QUALIFY row_number() OVER(PARTITION BY transactionid ORDER BY epc_lmk_key,epc_building_reference_number)=1
    """)
    # Latest certificate first, including invalid chronology. Invalid latest records
    # are rejected downstream instead of silently falling back to superseded EPCs.
    checkpoint(con, "history_daily", """
        SELECT h.* FROM epc_history h
        WHERE lodged IS NOT NULL
        QUALIFY row_number() OVER(PARTITION BY history_id,lodged ORDER BY lodged_at DESC NULLS LAST,epc_lmk_key)=1
    """)
    checkpoint(con, "selected", """
        SELECT s.*,h.epc_lmk_key AS selected_lmk_key,h.lodged AS selected_lodged,
          h.inspected AS selected_inspected,h.uprn AS selected_uprn,
          h.epc_property_type AS selected_property_type,h.epc_tenure AS selected_tenure,
          h.epc_local_authority_label AS selected_district,h.epc_posttown AS selected_town,
          a.uprn_versions,
          date_diff('day',h.lodged,s.sale_date) AS certificate_age_days
        FROM sales s ASOF LEFT JOIN history_daily h
          ON s.history_id=h.history_id AND s.sale_date>h.lodged
        LEFT JOIN identity_audit a ON s.history_id=a.history_id
    """)
    checkpoint(con, "decisions", """
        SELECT *,
          CASE
            WHEN transactionid IS NULL OR sale_date IS NULL OR price IS NULL OR NOT isfinite(price) OR price<=0 THEN 'invalid_sale'
            WHEN categorytype<>'A' OR propertytype NOT IN ('D','S','T','F') THEN 'outside_residential_scope'
            WHEN sale_versions>1 OR identity_versions>1 THEN 'ambiguous_transaction'
            WHEN coalesce(uprn_versions,0)>1 THEN 'ambiguous_property_identity'
            WHEN selected_lmk_key IS NULL THEN 'no_prior_certificate'
            WHEN selected_inspected IS NULL OR selected_inspected>selected_lodged THEN 'invalid_certificate_chronology'
            WHEN selected_lodged < sale_date - INTERVAL 10 YEAR THEN 'certificate_older_than_10_years'
            WHEN try_cast(epc_uprn AS BIGINT)>0 AND selected_uprn>0 AND try_cast(epc_uprn AS BIGINT)<>selected_uprn THEN 'uprn_conflict'
            WHEN (propertytype='F' AND lower(selected_property_type) IN ('house','bungalow','park home'))
              OR (propertytype IN ('D','S','T') AND lower(selected_property_type) IN ('flat','maisonette','park home')) THEN 'property_class_conflict'
            WHEN NOT regexp_full_match(postcode,'[A-Z]{1,2}[0-9][A-Z0-9]?[0-9][A-Z]{2}') THEN 'invalid_postcode'
            ELSE 'keep' END AS decision,
          coalesce(selected_lmk_key<>epc_lmk_key,false) AS certificate_replaced,
          coalesce(try_cast(epc_lodgement_date AS DATE)>=sale_date,false) AS original_certificate_not_prior,
          CASE WHEN duration='F' AND lower(selected_tenure) LIKE '%leasehold%' THEN true
            WHEN duration='L' AND lower(selected_tenure) LIKE '%freehold%' THEN true ELSE false END AS tenure_disagreement,
          upper(trim(coalesce(district,'')))<>upper(trim(coalesce(selected_district,''))) AS district_label_disagreement,
          upper(trim(coalesce(towncity,'')))<>upper(trim(coalesce(selected_town,''))) AS town_label_disagreement,
          price<1000 OR price>10000000 AS unusual_price_flag
        FROM selected
    """)
    create_clean_dataset(con)
    create_reports(con)


def clean_expression(name):
    column = "e." + identifier(normalized_name(name))
    text = f"text_value({column})"
    if name in NUMERIC:
        value = f"try_cast({text} AS DOUBLE)"
        valid = f"isfinite({value})"
        if name in PERCENTAGES:
            valid += f" AND {value} BETWEEN 0 AND 100"
        elif name in COUNTS:
            valid += f" AND {value}>=0 AND {value}=floor({value})"
            if name == "NUMBER_HABITABLE_ROOMS":
                valid += f" AND {value}>0"
        elif name in {"TOTAL_FLOOR_AREA", "FLOOR_HEIGHT"}:
            valid += f" AND {value}>0"
        elif "COST" in name or name == "UNHEATED_CORRIDOR_LENGTH":
            valid += f" AND {value}>=0"
        return f"CASE WHEN {valid} THEN {value} END"
    if name in {"INSPECTION_DATE", "LODGEMENT_DATE"}:
        return f"try_cast({text} AS DATE)"
    if name == "LODGEMENT_DATETIME":
        return f"try_cast({text} AS TIMESTAMPTZ)"
    if name in {"CURRENT_ENERGY_RATING", "POTENTIAL_ENERGY_RATING"}:
        return f"CASE WHEN upper({text}) IN ('A','B','C','D','E','F','G') THEN upper({text}) END"
    return text


def create_clean_dataset(con):
    fields = headers(SOURCES["epc"])
    cleaned = ",".join(f"{clean_expression(n)} AS {identifier(normalized_name(n))}" for n in fields)
    base = """d.transactionid,d.price,d.sale_date,d.postcode,d.propertytype,d.oldnew,d.duration,
        upper(trim(d.street)) AS street,upper(trim(d.locality)) AS locality,
        upper(trim(d.towncity)) AS towncity,upper(trim(d.district)) AS district,
        upper(trim(d.county)) AS county,d.address_key,d.history_id AS property_group,
        d.certificate_age_days,d.certificate_replaced,d.tenure_disagreement,
        d.district_label_disagreement,d.town_label_disagreement,d.unusual_price_flag"""
    checkpoint(con, "clean_sales", f"""
        SELECT {base},{cleaned}
        FROM decisions d JOIN epc_raw e ON d.selected_lmk_key=e.epc_lmk_key
        WHERE d.decision='keep'
    """, OUT)
    checks = con.execute("""
        SELECT count(*) AS rows,count(DISTINCT transactionid) AS unique_transactions,
          count(*) FILTER(WHERE epc_lodgement_date>=sale_date OR epc_inspection_date>epc_lodgement_date
            OR epc_lodgement_date<sale_date-INTERVAL 10 YEAR) AS invalid_chronology,
          count(*) FILTER(WHERE price<=0 OR NOT isfinite(price)) AS invalid_target
        FROM clean_sales
    """).fetchone()
    assert checks[0] == checks[1] and checks[0] >= 100000, checks
    assert checks[2] == checks[3] == 0, checks
    assert "priceper" not in [r[0] for r in con.execute("DESCRIBE clean_sales").fetchall()]
    (REPORT / "validation.json").write_text(json.dumps(dict(zip(
        ["clean_rows", "unique_transactions", "invalid_chronology", "invalid_target"], checks)), indent=2)+"\n")


def create_reports(con):
    print("Writing full-population audit reports", flush=True)
    summary = {}
    summary["duplicates"] = report_query(con, "duplicate_audit", """
        SELECT 'linked_transaction_id' AS key_type,count(*) AS unique_keys,
          sum(occurrences) AS source_rows,sum(occurrences-1) AS extra_rows,
          count(*) FILTER(WHERE occurrences>1) AS duplicate_keys FROM linked_ids
        UNION ALL SELECT 'raw_epc_lmk_key',count(*),sum(occurrences),sum(occurrences-1),
          count(*) FILTER(WHERE occurrences>1) FROM epc_ids
    """)
    # Duplicate transaction keys are inspected against every original field.
    duplicate_count = summary["duplicates"][0]["duplicate_keys"]
    if duplicate_count:
        original = csv_source(SOURCES["linked"])
        report_query(con, "exact_duplicate_audit", f"""
            WITH duplicate_rows AS (SELECT r.* FROM {original} r JOIN linked_ids i USING(transactionid) WHERE i.occurrences>1),
            distinct_rows AS (SELECT DISTINCT * FROM duplicate_rows)
            SELECT (SELECT count(*) FROM duplicate_rows)-(SELECT count(*) FROM distinct_rows) AS exact_duplicate_excess
        """)
    else:
        report_query(con, "exact_duplicate_audit", "SELECT 0 AS exact_duplicate_excess")
    summary["decisions"] = report_query(con, "exclusion_waterfall", """
        SELECT decision,count(*) AS transactions FROM decisions GROUP BY decision ORDER BY transactions DESC
    """)
    report_query(con, "exclusions_by_segment", """
        SELECT year(sale_date) AS sale_year,coalesce(district,'MISSING') AS district,propertytype,
          CASE WHEN price<100000 THEN 'under_100k' WHEN price<250000 THEN '100k_to_250k'
               WHEN price<500000 THEN '250k_to_500k' WHEN price<1000000 THEN '500k_to_1m'
               ELSE '1m_plus' END AS nominal_price_band,decision,count(*) AS transactions
        FROM decisions GROUP BY ALL
    """)
    report_query(con, "repeat_properties", """
        SELECT 'property_group' AS key_type,count(*) AS groups,count(*) FILTER(WHERE n>1) AS repeated_groups,
          sum(n) FILTER(WHERE n>1) AS transactions_in_repeated_groups,max(n) AS max_sales
        FROM (SELECT property_group,count(*) n FROM clean_sales GROUP BY property_group)
        UNION ALL SELECT 'normalized_address',count(*),count(*) FILTER(WHERE n>1),sum(n) FILTER(WHERE n>1),max(n)
        FROM (SELECT address_key,count(*) n FROM clean_sales GROUP BY address_key)
    """)
    summary["recovery"] = report_query(con, "certificate_recovery", """
        SELECT decision,certificate_replaced,original_certificate_not_prior,count(*) AS transactions,
          min(certificate_age_days) AS min_age_days,median(certificate_age_days) AS median_age_days,
          max(certificate_age_days) AS max_age_days
        FROM decisions GROUP BY ALL
    """)
    report_query(con, "conflicts_and_flags", """
        SELECT count(*) AS retained_rows,sum(tenure_disagreement::INT) AS tenure_disagreements,
          sum(district_label_disagreement::INT) AS district_label_disagreements,
          sum(town_label_disagreement::INT) AS town_label_disagreements,
          sum(unusual_price_flag::INT) AS unusual_prices,
          count(*) FILTER(WHERE epc_total_floor_area<10 OR epc_total_floor_area>1000) AS unusual_area,
          count(*) FILTER(WHERE epc_number_habitable_rooms>30) AS unusual_room_count,
          count(*) FILTER(WHERE epc_number_heated_rooms>epc_number_habitable_rooms) AS heated_more_than_habitable,
          count(*) FILTER(WHERE epc_floor_height<1.5 OR epc_floor_height>6) AS unusual_floor_height,
          count(*) FILTER(WHERE epc_potential_energy_efficiency<epc_current_energy_efficiency) AS potential_below_current,
          count(*) FILTER(WHERE certificate_age_days>1826) AS certificates_over_five_years
        FROM clean_sales
    """)
    report_query(con, "source_categories", """
        SELECT 'classt' AS field,classt AS value,count(*) AS rows FROM linked GROUP BY classt
        UNION ALL SELECT 'propertytype',propertytype,count(*) FROM linked GROUP BY propertytype
        UNION ALL SELECT 'duration',duration,count(*) FROM linked GROUP BY duration
        UNION ALL SELECT 'oldnew',oldnew,count(*) FROM linked GROUP BY oldnew
        UNION ALL SELECT 'epc_property_type',epc_property_type,count(*) FROM epc_raw GROUP BY epc_property_type
        UNION ALL SELECT 'epc_tenure',epc_tenure,count(*) FROM epc_raw GROUP BY epc_tenure
    """)
    report_query(con, "identity_quality", """
        SELECT count(*) AS property_histories,count(*) FILTER(WHERE uprn_versions>1) AS histories_with_multiple_uprns,
          count(*) FILTER(WHERE uprn_versions=0) AS histories_without_uprn,
          count(*) FILTER(WHERE certificates>1) AS histories_with_multiple_certificates
        FROM identity_audit
    """)
    report_query(con, "coverage_by_year_type_district", """
        WITH original AS (
          SELECT year(try_cast(dateoftransfer AS DATE)) AS sale_year,propertytype,district,count(*) AS original_sales
          FROM ppd WHERE categorytype='A' AND propertytype IN ('D','S','T','F') GROUP BY ALL
        ), linked_coverage AS (
          SELECT year(sale_date) AS sale_year,propertytype,district,count(*) AS linked_sales,
            count(*) FILTER(WHERE decision='keep') AS retained_sales FROM decisions GROUP BY ALL
        ) SELECT o.*,coalesce(l.linked_sales,0) AS linked_sales,coalesce(l.retained_sales,0) AS retained_sales,
          coalesce(l.linked_sales,0)*1.0/o.original_sales AS linked_fraction,
          coalesce(l.retained_sales,0)*1.0/o.original_sales AS retained_fraction
        FROM original o LEFT JOIN linked_coverage l USING(sale_year,propertytype,district)
    """)
    numeric_names = sorted(NUMERIC)
    expressions = []
    for name in numeric_names:
        column = normalized_name(name)
        expressions.extend([
            f"count(*) FILTER(WHERE text_value(e.{column}) IS NOT NULL AND ({clean_expression(name)}) IS NULL)",
            f"min(c.{column})", f"max(c.{column})", f"count(*) FILTER(WHERE c.{column} IS NULL)",
        ])
    values = con.execute("SELECT " + ",".join(expressions) +
        " FROM clean_sales c JOIN epc_raw e ON c.epc_lmk_key=e.epc_lmk_key").fetchone()
    numeric_quality = []
    for index, name in enumerate(numeric_names):
        row = values[index*4:index*4+4]
        numeric_quality.append({"column":normalized_name(name),"invalid_values_set_null":row[0],
            "min_clean":row[1],"max_clean":row[2],"missing_clean":row[3]})
    write_rows("numeric_quality", numeric_quality)
    columns = [r[0] for r in con.execute("DESCRIBE clean_sales").fetchall()]
    # One pass per group keeps aggregate state bounded; approximate cardinality is
    # diagnostic only. Unique transaction validation above is exact.
    profile = []
    for start in range(0,len(columns),16):
        group = columns[start:start+16]
        expressions = ",".join(f"count({identifier(n)}),approx_count_distinct({identifier(n)})" for n in group)
        result = con.execute(f"SELECT {expressions} FROM clean_sales").fetchone()
        for index,name in enumerate(group):
            profile.append({"column":name,"nonmissing":result[2*index],"approx_distinct":result[2*index+1]})
    write_rows("clean_column_profile",profile)
    write_dictionary(profile)
    summary["validation"] = json.loads((REPORT / "validation.json").read_text())
    (REPORT / "summary.json").write_text(json.dumps(summary,indent=2,default=str)+"\n")
    print(json.dumps(summary["validation"],indent=2),flush=True)


def write_rows(name, rows):
    with (REPORT / f"{name}.csv").open("w",newline="") as stream:
        writer=csv.DictWriter(stream,fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_dictionary(profile):
    # The official dictionary is newer than this source snapshot. Historical
    # identifier names and legacy efficiency scores are described explicitly.
    with (REPORT / "sources/official_epc_dictionary.csv").open(encoding="utf-8-sig") as stream:
        definitions={r['Field name - highlighted terms defined'].strip():r['Definitions for Assessment'] for r in csv.DictReader(stream)}
    definitions.update({
        "LMK_KEY":"Unique certificate lodgement key in this 2024 snapshot.",
        "BUILDING_REFERENCE_NUMBER":"Register building identifier used to group certificate histories.",
        "COUNTY":"County text recorded in the EPC; historical and frequently missing.",
        "CURRENT_ENERGY_EFFICIENCY":"Legacy current energy-efficiency score. Treat as a score, not a measured energy bill.",
        "POTENTIAL_ENERGY_EFFICIENCY":"Legacy modeled energy-efficiency score after recommended improvements.",
    })
    ppd_definitions={
        "transactionid":"Unique registered sale identifier.","price":"Sale price in GBP, prediction target.",
        "dateoftransfer":"Sale completion date; prediction date and chronological split key.",
        "postcode":"Postcode at the recorded sale; normalize for geographic joins.",
        "propertytype":"D detached, S semi-detached, T terraced, F flat/maisonette, O other.",
        "oldnew":"Y newly built, N established property.","duration":"F freehold, L leasehold; other codes require review.",
        "paon":"Primary addressable object, usually building name or number.",
        "saon":"Secondary addressable object, usually a flat/unit identifier.",
        "street":"Recorded street.","locality":"Recorded locality.","towncity":"Recorded town or city.",
        "district":"Recorded district.","county":"Recorded county.",
        "categorytype":"A standard transaction, B additional transaction category.",
        "recordstatus":"Administrative record action A/C/D; not a property characteristic.",
        "classt":"11 one sale matched one EPC; 12 one sale matched multiple EPCs. Not a confidence score.",
        "lad23cd":"2023 local-authority code assigned using the November 2024 postcode lookup.",
        "priceper":"Sale price divided by area, GBP per square metre; leaks the price target.",
    }
    profile_map={r['column']:r for r in profile}
    dictionary=[]
    for name in headers(SOURCES['linked']):
        output=normalized_name(name)
        disposition='candidate_predictor'
        reason='Recorded property or location characteristic; use only available information and train-only encoders.'
        if name=='price': disposition,reason='target','Never include the label among predictors.'
        elif name=='priceper': disposition,reason='excluded','Direct target-derived price per area.'
        elif name in AUDIT_EPC or name in {'transactionid','paon','saon','categorytype','recordstatus','classt','lad23cd'}:
            disposition,reason='audit_or_linkage_only','Identity, administration, match selection, or later geographic vintage; excluded from predictor allowlist.'
        elif name=='dateoftransfer':
            output='sale_date';disposition,reason='time_engineering','Use valuation calendar features and chronological splitting.'
        elif name.isupper(): reason='Rebuilt from latest eligible prior certificate; conditional on certificate selection and quality rules.'
        units='category or text'
        valid='Documented categorical values; missing/unknown preserved as null.'
        if name in NUMERIC:
            units='numeric score or quantity; see definition'
            valid='Finite numeric; field-specific physical constraints applied by clean_expression.'
        if name=='TOTAL_FLOOR_AREA':units='m²'
        elif name in {'FLOOR_HEIGHT','UNHEATED_CORRIDOR_LENGTH'}:units='metres'
        elif name in COUNTS:units='integer count'
        elif name in PERCENTAGES:units='percent, 0–100'
        elif 'COST_' in name:units='GBP/year, modeled at certificate assessment'
        elif name.startswith('ENERGY_CONSUMPTION'):units='kWh/m²/year, modeled'
        elif name in {'CO2_EMISSIONS_CURRENT','CO2_EMISSIONS_POTENTIAL'}:units='tonnes CO2/year, modeled'
        elif name=='CO2_EMISS_CURR_PER_FLOOR_AREA':units='kg CO2/m²/year, modeled'
        elif name in {'CURRENT_ENERGY_EFFICIENCY','POTENTIAL_ENERGY_EFFICIENCY','ENVIRONMENT_IMPACT_CURRENT','ENVIRONMENT_IMPACT_POTENTIAL'}:units='legacy assessment score'
        elif name in {'INSPECTION_DATE','LODGEMENT_DATE','LODGEMENT_DATETIME','dateoftransfer'}:units='date or timestamp'
        elif name=='price':units='GBP'
        elif name=='priceper':units='GBP/m²'
        item={'source_column':name,'clean_column':output if output in profile_map else '',
            'source':'Domestic EPC' if name.isupper() else ('Authors/NSPL' if name in {'classt','priceper','lad23cd'} else 'Land Registry'),
            'definition':definitions.get(name,ppd_definitions.get(name,'')),
            'units':units,'validation':valid,'role':disposition,'leakage_decision':reason,
            'nonmissing_clean':profile_map.get(output,{}).get('nonmissing',''),
            'approx_distinct_clean':profile_map.get(output,{}).get('approx_distinct','')}
        dictionary.append(item)
    write_rows('data_dictionary',dictionary)
    candidates=[r['clean_column'] for r in dictionary if r['role']=='candidate_predictor'
                and r['clean_column'] and int(r['approx_distinct_clean'] or 0)>1]
    manifest={'target':'price','candidate_predictors':candidates,'time_engineering':['sale_date'],
        'grouping_only':['property_group','address_key','transactionid','epc_uprn'],
        'candidate_count':len(candidates),
        'note':'Pre-imputation candidate allowlist. Phase 4 must fit transformations on training data and validate feature selection.'}
    assert len(candidates)>=50,manifest
    (REPORT/'feature_manifest.json').write_text(json.dumps(manifest,indent=2)+'\n')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-only", action="store_true")
    args = parser.parse_args()
    with connect() as con:
        stage_sources(con)
        if not args.stage_only:
            run_cleaning(con)


if __name__ == "__main__":
    main()
