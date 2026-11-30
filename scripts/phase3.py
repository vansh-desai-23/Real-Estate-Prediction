"""Full-population EDA and audited postcode mapping; no model fitting."""
import csv
import json
import math
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'reports/phase3'
OUT.mkdir(parents=True, exist_ok=True)
con = duckdb.connect()
con.execute("SET memory_limit='2GB'")
con.execute("SET threads=2")
con.execute("SET preserve_insertion_order=false")
con.execute(f"SET temp_directory='{ROOT}/data/phase3_temp'")
con.execute(f"CREATE VIEW sales AS SELECT * FROM read_parquet('{ROOT}/data/processed/clean_sales.parquet')")


def report(name, sql):
    print(name, flush=True)
    result = con.execute(sql)
    names = [c[0] for c in result.description]
    rows = result.fetchall()
    with (OUT / f'{name}.csv').open('w', newline='') as f:
        writer = csv.writer(f)
        writer.writerow(names)
        writer.writerows(rows)
    return [dict(zip(names, row)) for row in rows]


def main():
    report('price_summary', """SELECT count(*) AS rows,min(sale_date) AS first_sale,max(sale_date) AS last_sale,
      min(price) AS min_price,max(price) AS max_price,avg(price) AS mean_price,median(price) AS median_price,
      quantile_cont(price,[0.01,0.05,0.25,0.75,0.95,0.99]) AS price_quantiles,
      skewness(price) AS raw_skew,skewness(ln(price)) AS log_skew,
      count(*) FILTER(WHERE unusual_price_flag) AS unusual_prices FROM sales""")
    report('monthly', """SELECT date_trunc('month',sale_date)::DATE AS month, count(*) AS sales,
      median(price) AS median_price,avg(ln(price)) AS mean_log_price,
      median(epc_total_floor_area) AS median_area FROM sales GROUP BY 1 ORDER BY 1""")
    report('quarterly', """SELECT year(sale_date) AS year,quarter(sale_date) AS quarter,
      count(*) AS sales,median(price) AS median_price FROM sales GROUP BY ALL ORDER BY 1,2""")
    report('year_type', """SELECT year(sale_date) AS year,propertytype,count(*) AS sales,
      median(price) AS median_price,median(epc_total_floor_area) AS median_area
      FROM sales GROUP BY ALL ORDER BY 1,2""")
    report('log_price_histogram', """SELECT floor(log10(price)*20)/20 AS log10_bin,
      count(*) AS sales FROM sales GROUP BY 1 ORDER BY 1""")
    report('raw_price_histogram', """SELECT least(floor(price/25000)*25000,2000000) AS price_bin,
      count(*) AS sales FROM sales GROUP BY 1 ORDER BY 1""")
    # Within district/type/year contrasts control broad mix and annual trend.
    # Only complete years and cells represented in all 12 months enter.
    con.execute("""CREATE TEMP TABLE seasonal_cells AS
      WITH m AS (SELECT district,propertytype,year(sale_date) AS year,month(sale_date) AS month,
        count(*) AS n,avg(ln(price)) AS mean_log FROM sales
        WHERE year(sale_date) BETWEEN 2011 AND 2023 GROUP BY ALL)
      SELECT *,avg(mean_log) OVER(PARTITION BY district,propertytype,year) AS annual_mean_log
      FROM m QUALIFY count(*) OVER(PARTITION BY district,propertytype,year)=12
        AND min(n) OVER(PARTITION BY district,propertytype,year)>=5""")
    report('seasonality', """SELECT month,count(*) AS district_type_year_cells,
      avg(mean_log-annual_mean_log) AS adjusted_log_deviation,
      100*(exp(avg(mean_log-annual_mean_log))-1) AS adjusted_percent,
      avg(n) AS mean_cell_sales FROM seasonal_cells GROUP BY month ORDER BY month""")
    report('seasonality_by_year', """SELECT year,month,100*(exp(avg(mean_log-annual_mean_log))-1) AS adjusted_percent
      FROM seasonal_cells GROUP BY ALL ORDER BY 1,2""")
    candidates=json.loads((ROOT/'reports/phase2/feature_manifest.json').read_text())['candidate_predictors']
    for dimension,expr in [('year','cast(year(sale_date) as varchar)'),('county','county'),('type','propertytype'),
        ('price_band',"CASE WHEN price<100000 THEN 'under_100k' WHEN price<250000 THEN '100k_to_250k' WHEN price<500000 THEN '250k_to_500k' WHEN price<1000000 THEN '500k_to_1m' ELSE '1m_plus' END")]:
        missing=','.join(f'100.0*count(*) FILTER(WHERE "{n}" IS NULL)/count(*) AS "{n}"' for n in candidates)
        report('missingness_by_'+dimension,f'SELECT {expr} AS segment,count(*) AS sales,{missing} FROM sales GROUP BY 1 ORDER BY 1')
    report('structural_missingness', """SELECT propertytype,count(*) AS sales,
      100.0*count(*) FILTER(WHERE epc_flat_top_storey IS NULL)/count(*) AS top_storey_missing_pct,
      100.0*count(*) FILTER(WHERE epc_flat_storey_count IS NULL)/count(*) AS flat_storeys_missing_pct,
      100.0*count(*) FILTER(WHERE epc_number_habitable_rooms IS NULL)/count(*) AS rooms_missing_pct,
      100.0*count(*) FILTER(WHERE epc_total_floor_area IS NULL)/count(*) AS area_missing_pct
      FROM sales GROUP BY 1""")
    report('numeric_outliers', """SELECT count(*) FILTER(WHERE epc_total_floor_area<10 OR epc_total_floor_area>1000) AS unusual_area,
      count(*) FILTER(WHERE epc_number_habitable_rooms>30) AS unusual_rooms,
      count(*) FILTER(WHERE epc_floor_height<1.5 OR epc_floor_height>6) AS unusual_height,
      count(*) FILTER(WHERE epc_number_heated_rooms>epc_number_habitable_rooms) AS heated_exceeds_rooms,
      count(*) FILTER(WHERE epc_current_energy_efficiency>100) AS scores_over_100 FROM sales""")
    numeric=['epc_total_floor_area','epc_number_habitable_rooms','epc_number_heated_rooms',
      'epc_current_energy_efficiency','epc_potential_energy_efficiency','epc_environment_impact_current',
      'epc_energy_consumption_current','epc_co2_emissions_current','epc_heating_cost_current',
      'epc_hot_water_cost_current','epc_lighting_cost_current','epc_multi_glaze_proportion']
    expressions=[];pairs=[]
    for i,left in enumerate(numeric):
        for right in numeric[i+1:]:
            pairs.append((left,right))
            expressions.extend([f'corr({left},{right})',f'count(*) FILTER(WHERE {left} IS NOT NULL AND {right} IS NOT NULL)'])
    values=con.execute('SELECT '+','.join(expressions)+' FROM sales').fetchone()
    with (OUT/'correlations.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow(['left','right','pearson_r','pairwise_rows'])
        for i,pair in enumerate(pairs):w.writerow([*pair,*values[i*2:i*2+2]])
    report('target_correlations','SELECT '+','.join(f'corr(ln(price),{n}) AS {n}' for n in numeric)+' FROM sales')
    report('area_relationship', """SELECT floor(epc_total_floor_area/20)*20 AS area_band,
      propertytype,count(*) AS sales,median(price) AS median_price FROM sales
      WHERE epc_total_floor_area BETWEEN 10 AND 500 GROUP BY ALL ORDER BY 1,2""")
    for field in ['epc_construction_age_band','epc_current_energy_rating','duration','propertytype']:
        report('price_by_'+field,f'SELECT {field} AS category,count(*) AS sales,median(price) AS median_price FROM sales GROUP BY 1 ORDER BY 1')
    geographic_audit()
    validate()
    print('Phase 3 tables and geography complete',flush=True)


def geographic_audit():
    path=ROOT/'857911_bundle_2/NSPL21_NOV_2024_UK.csv'
    con.execute(f"""CREATE TEMP TABLE postcodes AS SELECT regexp_replace(upper(trim(pcds)),'\\s+','','g') AS postcode,
      try_cast(lat AS DOUBLE) AS latitude,try_cast(long AS DOUBLE) AS longitude,ctry,rgn,laua,lsoa21,msoa21,
      try_cast(dointr AS INTEGER) AS introduced_yyyymm,try_cast(doterm AS INTEGER) AS terminated_yyyymm
      FROM read_csv('{path}',all_varchar=true)""")
    audit=report('postcode_lookup_audit',"""SELECT count(*) AS lookup_rows,count(DISTINCT postcode) AS unique_postcodes,
      count(*) FILTER(WHERE latitude IS NULL OR longitude IS NULL OR NOT isfinite(latitude) OR NOT isfinite(longitude)
        OR latitude NOT BETWEEN 49 AND 61 OR longitude NOT BETWEEN -9 AND 3) AS invalid_coordinates
      FROM postcodes""")[0]
    con.execute("""CREATE TEMP TABLE geo AS SELECT *,
      coalesce(isfinite(latitude) AND isfinite(longitude) AND latitude BETWEEN 49 AND 56
        AND longitude BETWEEN -7 AND 2 AND ctry IN ('E92000001','W92000004'),false) AS coordinate_valid
      FROM postcodes QUALIFY count(*) OVER(PARTITION BY postcode)=1""")
    dest=ROOT/'data/processed/postcode_coordinates.parquet'
    partial=dest.with_suffix('.partial.parquet')
    partial.unlink(missing_ok=True)
    con.execute(f"COPY geo TO '{partial}' (FORMAT PARQUET,COMPRESSION ZSTD)")
    partial.replace(dest)
    con.execute("""CREATE TEMP VIEW mapped AS SELECT s.*,g.latitude,g.longitude,g.coordinate_valid,g.rgn,g.ctry,
      g.postcode AS matched_postcode,g.introduced_yyyymm,g.terminated_yyyymm,
      year(sale_date)*100+month(sale_date) AS sale_yyyymm FROM sales s LEFT JOIN geo g USING(postcode)""")
    report('geo_summary', """SELECT count(*) AS sales,count(*) FILTER(WHERE matched_postcode IS NULL) AS unmatched,
      count(*) FILTER(WHERE coordinate_valid) AS valid_coordinates,
      count(*) FILTER(WHERE matched_postcode IS NOT NULL AND NOT coordinate_valid) AS invalid_matched_coordinates,
      count(*) FILTER(WHERE sale_yyyymm<introduced_yyyymm) AS sale_before_postcode_introduction,
      count(*) FILTER(WHERE terminated_yyyymm>0) AS sales_with_now_terminated_postcode,
      count(*) FILTER(WHERE terminated_yyyymm>0 AND sale_yyyymm>terminated_yyyymm) AS sale_after_postcode_termination
      FROM mapped""")
    report('geo_by_year_region_type', """SELECT year(sale_date) AS year,coalesce(rgn,'UNMATCHED') AS region_code,
      propertytype,count(*) AS sales,count(*) FILTER(WHERE coordinate_valid) AS mapped_sales,
      median(price) AS median_price FROM mapped GROUP BY ALL ORDER BY 1,2,3""")
    candidates=json.loads((ROOT/'reports/phase2/feature_manifest.json').read_text())['candidate_predictors']
    missing=','.join(f'100.0*count(*) FILTER(WHERE "{n}" IS NULL)/count(*) AS "{n}"' for n in candidates)
    report('missingness_by_region',f"SELECT coalesce(rgn,'UNMATCHED') AS region_code,count(*) AS sales,{missing} FROM mapped GROUP BY 1 ORDER BY 1")
    report('unmatched_postcodes', """SELECT postcode,count(*) AS sales,min(sale_date) AS first_sale,max(sale_date) AS last_sale
      FROM mapped WHERE matched_postcode IS NULL GROUP BY postcode ORDER BY sales DESC""")
    report('postcode_map', """SELECT postcode,latitude,longitude,count(*) AS sales,median(price) AS median_price,
      median(sale_date) AS median_sale_date FROM mapped WHERE coordinate_valid
      AND year(sale_date) BETWEEN 2021 AND 2023 GROUP BY 1,2,3""")
    report('spatial_density', """SELECT round(latitude,2) AS latitude,round(longitude,2) AS longitude,
      count(*) AS sales,median(price) AS median_price FROM mapped WHERE coordinate_valid GROUP BY 1,2""")


def validate():
    def read(name):
        with (OUT/f'{name}.csv').open() as f:return list(csv.DictReader(f))
    total=int(read('price_summary')[0]['rows'])
    assert total==10722890
    assert sum(int(r['sales']) for r in read('monthly'))==total
    assert sum(int(r['sales']) for r in read('quarterly'))==total
    assert sum(int(r['sales']) for r in read('geo_by_year_region_type'))==total
    g=read('geo_summary')[0]
    assert sum(int(g[k]) for k in ['unmatched','valid_coordinates','invalid_matched_coordinates'])==total
    assert len(read('seasonality'))==12
    (OUT/'validation.json').write_text(json.dumps({'rows':total,'monthly_quarterly_geographic_counts_reconcile':True,
      'seasonality_months':12,'geography_uses_postcode_representative_coordinates':True},indent=2)+'\n')


if __name__=='__main__':
    main()
