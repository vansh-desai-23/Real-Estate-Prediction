"""Freeze cohort, construct past-only features, and fit reusable preprocessing."""
import csv
import json
import os
from pathlib import Path
os.environ.setdefault('OPENBLAS_NUM_THREADS','2')
import duckdb
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'reports/phase4'
DATA=ROOT/'data/phase4'
for p in [OUT,DATA]:p.mkdir(parents=True,exist_ok=True)
c=duckdb.connect()
c.execute("SET memory_limit='2GB'")
c.execute("SET threads=2")
c.execute(f"SET temp_directory='{DATA}/spill'")
c.execute(f"CREATE VIEW raw AS SELECT * FROM '{ROOT}/data/processed/clean_sales.parquet'")


def report(name,sql):
    cursor=c.execute(sql)
    with (OUT/f'{name}.csv').open('w',newline='') as f:
        w=csv.writer(f);w.writerow([x[0] for x in cursor.description]);w.writerows(cursor.fetchall())


def build():
    print('Freezing cohort and history',flush=True)
    c.execute("""CREATE TEMP VIEW population AS SELECT *,left(postcode,length(postcode)-3) AS postcode_district,
      regexp_extract(postcode,'^[A-Z]+') AS postcode_area,
      CASE WHEN hash(left(postcode,length(postcode)-3)||'geo-2026')%20=0 THEN 'geographic'
           WHEN year(sale_date)<=2020 THEN 'train' WHEN year(sale_date)=2021 THEN 'validation' ELSE 'test' END AS split
      FROM raw WHERE year(sale_date) BETWEEN 2011 AND 2023""")
    c.execute("""CREATE TEMP TABLE history AS WITH monthly AS (
      SELECT postcode_district,date_trunc('month',sale_date)::DATE AS month,count(*) AS n,sum(ln(price)) AS log_sum
      FROM population WHERE split='train' GROUP BY ALL)
      SELECT postcode_district,month,
      sum(n) OVER(PARTITION BY postcode_district ORDER BY month) AS prior_count,
      sum(log_sum) OVER(PARTITION BY postcode_district ORDER BY month)/sum(n) OVER(PARTITION BY postcode_district ORDER BY month) AS prior_log_price
      FROM monthly""")
    c.execute("""CREATE TEMP TABLE centres AS SELECT district,avg(g.latitude) AS centre_lat,avg(g.longitude) AS centre_lon
      FROM population s JOIN read_parquet('data/processed/postcode_coordinates.parquet') g USING(postcode)
      WHERE split='train' AND g.coordinate_valid AND year(sale_date)*100+month(sale_date)>=g.introduced_yyyymm
        AND (coalesce(g.terminated_yyyymm,0)=0 OR year(sale_date)*100+month(sale_date)<=g.terminated_yyyymm)
      GROUP BY district""")
    c.execute("""CREATE TEMP VIEW sample AS SELECT * FROM population
      WHERE hash(property_group||'sample-2026')%10=0""")
    sql="""WITH located AS (
      SELECT s.*,CASE WHEN g.coordinate_valid AND year(sale_date)*100+month(sale_date)>=g.introduced_yyyymm
        AND (coalesce(g.terminated_yyyymm,0)=0 OR year(sale_date)*100+month(sale_date)<=g.terminated_yyyymm)
        THEN g.latitude END AS latitude,
      CASE WHEN g.coordinate_valid AND year(sale_date)*100+month(sale_date)>=g.introduced_yyyymm
        AND (coalesce(g.terminated_yyyymm,0)=0 OR year(sale_date)*100+month(sale_date)<=g.terminated_yyyymm)
        THEN g.longitude END AS longitude,
      h.month AS history_last_month,h.prior_count,h.prior_log_price,
      year(s.sale_date) AS sale_year,month(s.sale_date) AS sale_month,
      date_diff('day',DATE '2011-01-01',s.sale_date)/365.25 AS time_years,
      sin(2*pi()*month(s.sale_date)/12) AS month_sin,cos(2*pi()*month(s.sale_date)/12) AS month_cos,
      CASE WHEN epc_total_floor_area BETWEEN 10 AND 1000 AND epc_number_habitable_rooms BETWEEN 1 AND 30
        THEN epc_total_floor_area/epc_number_habitable_rooms END AS area_per_room,
      date_diff('day',epc_inspection_date,s.sale_date)/365.25 AS inspection_age_years
      FROM sample s LEFT JOIN read_parquet('data/processed/postcode_coordinates.parquet') g USING(postcode)
      ASOF LEFT JOIN history h ON s.postcode_district=h.postcode_district
        AND date_trunc('month',s.sale_date)-INTERVAL 4 MONTH>=h.month)
      SELECT l.*,CASE WHEN latitude IS NOT NULL AND z.centre_lat IS NOT NULL THEN
        6371.0088*2*asin(sqrt(least(1.0,greatest(0.0,
        pow(sin(radians(latitude-z.centre_lat)/2),2)+cos(radians(latitude))*cos(radians(z.centre_lat))*
        pow(sin(radians(longitude-z.centre_lon)/2),2))))) END AS district_centre_distance_km
      FROM located l LEFT JOIN centres z USING(district)"""
    # The filtered training population alone contributes prices to history.
    dest=DATA/'features.parquet';partial=DATA/'features.partial.parquet';partial.unlink(missing_ok=True)
    c.execute(f"COPY ({sql}) TO '{partial}' (FORMAT PARQUET,COMPRESSION ZSTD)")
    partial.replace(dest)
    c.execute(f"CREATE VIEW features AS SELECT * FROM '{dest}'")
    c.execute(f"COPY history TO '{DATA}/training_price_history.parquet' (FORMAT PARQUET,COMPRESSION ZSTD)")
    c.execute(f"COPY centres TO '{DATA}/training_district_centres.parquet' (FORMAT PARQUET,COMPRESSION ZSTD)")
    report('split_counts',"SELECT split,count(*) AS rows,min(sale_date) AS start,max(sale_date) AS end FROM features GROUP BY split")
    report('sampling_coverage',"""WITH p AS (SELECT year(sale_date) AS year,county,propertytype,
      CASE WHEN price<100000 THEN 'under100k' WHEN price<500000 THEN '100k-500k' ELSE '500kplus' END AS price_band,count(*) AS population
      FROM population GROUP BY ALL),s AS (SELECT year(sale_date) AS year,county,propertytype,
      CASE WHEN price<100000 THEN 'under100k' WHEN price<500000 THEN '100k-500k' ELSE '500kplus' END AS price_band,count(*) AS sampled
      FROM sample GROUP BY ALL) SELECT p.*,coalesce(s.sampled,0) AS sampled FROM p LEFT JOIN s USING(year,county,propertytype,price_band)""")
    report('repeat_overlap',"""SELECT a.split AS split_a,b.split AS split_b,count(DISTINCT a.property_group) AS shared_properties
      FROM features a JOIN features b ON a.property_group=b.property_group AND a.split<b.split GROUP BY ALL""")
    report('feature_availability',"""SELECT split,count(*) AS rows,count(*) FILTER(WHERE latitude IS NULL) AS masked_coordinates,
      count(*) FILTER(WHERE prior_log_price IS NULL) AS no_local_history FROM features GROUP BY split""")
    n,bad=c.execute("SELECT count(*),count(*) FILTER(WHERE history_last_month+INTERVAL 1 MONTH-INTERVAL 1 DAY+INTERVAL 90 DAY>sale_date) FROM features").fetchone()
    assert n>=100000 and bad==0


def load(where,limit=''):
    return c.execute(f'SELECT * FROM features WHERE {where} ORDER BY transactionid {limit}').fetchnumpy()


def numeric(x):
    if np.ma.isMaskedArray(x):return x.astype(float).filled(np.nan)
    return np.asarray(x,dtype=float)


def values(x):
    x=np.ma.filled(x,'') if np.ma.isMaskedArray(x) else x
    return np.array([str(v).strip().lower().replace('rented (', 'rental (') if v is not None else '' for v in x])


def fit(data,fields):
    model={}
    groups=values(data['propertytype'])
    for name in fields:
        x=data[name]
        if x.dtype.kind in 'fi':
            x=numeric(x);finite=x[np.isfinite(x)]
            if not len(finite):continue
            lower,upper=np.quantile(finite,[.001,.999])
            if name in ['time_years','sale_year']:lower,upper=float('-inf'),float('inf')
            med=float(np.median(finite));std=float(np.std(np.clip(finite,lower,upper))) or 1.0
            model[name]={'kind':'numeric','median':med,'scale':std,'lower':float(lower),'upper':float(upper),
              'groups':{g:float(np.nanmedian(x[groups==g])) if np.isfinite(x[groups==g]).any() else med for g in np.unique(groups)}}
        else:
            v=values(x);labels,counts=np.unique(v,return_counts=True)
            model[name]={'kind':'category','frequencies':dict(zip(labels,(counts/len(v)).tolist())),
              'levels':labels.tolist() if len(labels)<=16 else []}
    return model


def transform(data,model,method='group'):
    cols=[];names=[];groups=values(data['propertytype'])
    for name,m in model.items():
        if m['kind']=='numeric':
            x=numeric(data[name]);missing=~np.isfinite(x)
            fill=np.array([m['groups'].get(g,m['median']) for g in groups]) if method=='group' else m['median']
            filled=np.clip(np.where(missing,fill,x),m['lower'],m['upper'])
            cols.extend([(filled-m['median'])/m['scale'],missing.astype(float)])
            names.extend([name,name+'_missing'])
        else:
            v=values(data[name])
            if m['levels']:
                for level in m['levels']:cols.append((v==level).astype(float));names.append(name+'='+level)
            else:
                cols.append(np.array([m['frequencies'].get(t,0) for t in v]));names.append(name+'_frequency')
    return np.column_stack([np.nan_to_num(a,copy=False).astype('float32') for a in cols]),names


def fit_sql(fields):
    """Fit one feature at a time in DuckDB, avoiding a full in-memory frame."""
    schema={r[0]:r[1] for r in c.execute('DESCRIBE features').fetchall()}
    model={}
    c.execute("CREATE OR REPLACE TEMP VIEW training AS SELECT * FROM features WHERE split='train'")
    for name in fields:
        if schema[name] in ['DOUBLE','BIGINT','INTEGER','FLOAT']:
            med,lower,upper=c.execute(f'SELECT median({name}),quantile_cont({name},.001),quantile_cont({name},.999) FROM training').fetchone()
            if med is None:continue
            if name in ['time_years','sale_year']:lower,upper=-1e30,1e30
            scale=c.execute(f'SELECT stddev_pop(least({upper},greatest({lower},{name}))) FROM training WHERE {name} IS NOT NULL').fetchone()[0] or 1.0
            groups=c.execute(f'SELECT lower(propertytype),median({name}) FROM training GROUP BY 1').fetchall()
            model[name]={'kind':'numeric','median':med,'scale':scale,'lower':lower,'upper':upper,
                'groups':{g:(v if v is not None else med) for g,v in groups}}
        else:
            rows=c.execute(f"SELECT replace(lower(trim(coalesce({name},''))),'rented (','rental (') AS value,count(*) FROM training GROUP BY 1 ORDER BY 1").fetchall()
            total=sum(n for _,n in rows)
            model[name]={'kind':'category','frequencies':{v:n/total for v,n in rows},'levels':[v for v,_ in rows] if len(rows)<=16 else []}
    return model


def encode_batches(split,model,method):
    from numpy.lib.format import open_memmap
    count=c.execute(f"SELECT count(*) FROM features WHERE split='{split}'").fetchone()[0]
    fields=list(model)
    audit=['price','transactionid','property_group','sale_date']
    cursor=c.execute(f"SELECT {','.join(fields+audit)} FROM features WHERE split='{split}' ORDER BY transactionid")
    destination=DATA/split
    destination.mkdir(exist_ok=True)
    arrays={};offset=0;names=[]
    while rows:=cursor.fetchmany(5000):
        data={}
        for j,name in enumerate(fields+audit):
            column=[row[j] for row in rows]
            dtype=float if name=='price' or model.get(name,{}).get('kind')=='numeric' else object
            data[name]=np.array(column,dtype=dtype)
        x,names=transform(data,model,method)
        if not arrays:
            arrays['X']=open_memmap(destination/'X.partial.npy',mode='w+',dtype='float32',shape=(count,x.shape[1]))
            for name,dtype in [('y','float64'),('transactionid','U40'),('property_group','U128'),('sale_date','datetime64[D]')]:
                arrays[name]=open_memmap(destination/f'{name}.partial.npy',mode='w+',dtype=dtype,shape=(count,))
        end=offset+len(rows);assert np.isfinite(x).all()
        arrays['X'][offset:end]=x
        arrays['y'][offset:end]=data['price']
        for name in ['transactionid','property_group','sale_date']:arrays[name][offset:end]=data[name]
        offset=end
    assert offset==count and count>0
    for name,array in arrays.items():array.flush()
    arrays.clear()
    for name in ['X','y','transactionid','property_group','sale_date']:
        (destination/f'{name}.partial.npy').replace(destination/f'{name}.npy')
    return names


def experiments(fields):
    print('Internal chronological preprocessing experiments',flush=True)
    train=load("split='train' AND sale_year<=2019 AND hash(transactionid||'probe')%10=0",'LIMIT 50000')
    val=load("split='train' AND sale_year=2020",'LIMIT 20000')
    # Recalculate target-derived history using only pre-2020 training sales.
    # Existing histories for 2020 contain only months before each query, but probe
    # evaluation uses frozen histories to avoid observing any 2020 labels.
    for data in [val]:
        data['prior_log_price']=np.full(len(data['price']),np.nan)
        data['prior_count']=np.full(len(data['price']),np.nan)
    # Spatial centre is not used by the probe: it was fitted through 2020.
    probe_fields=[f for f in fields if f not in ['prior_log_price','prior_count','district_centre_distance_km']]
    model=fit(train,probe_fields)
    results=[]
    for method in ['median','group']:
        x,names=transform(train,model,method);z,_=transform(val,model,method)
        for label,excluded in [('all',[]),('without_cycle',['month_sin','month_cos']),
            ('without_time',['month_sin','month_cos','sale_month','sale_year','time_years']),
            ('without_missing',[n for n in names if n.endswith('_missing')])]:
            keep=[i for i,n in enumerate(names) if not any(n==e or n.startswith(e+'=') or n==e+'_missing' for e in excluded)]
            a=np.column_stack([np.ones(len(x)),x[:,keep]]).astype(float)
            b=np.column_stack([np.ones(len(z)),z[:,keep]]).astype(float)
            y=np.log(numeric(train['price']));ridge=np.eye(a.shape[1])*100;ridge[0,0]=0
            beta=np.linalg.solve(a.T@a+ridge,a.T@y)
            pred=np.exp(np.clip(b@beta,0,25));actual=numeric(val['price'])
            results.append({'imputation':method,'features':label,'train_rows':len(a),'validation_rows':len(b),
                'mae_gbp':float(np.mean(abs(pred-actual))),'rmse_gbp':float(np.sqrt(np.mean((pred-actual)**2)))})
    with (OUT/'preprocessing_experiments.csv').open('w',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(results[0]));w.writeheader();w.writerows(results)
    return min([r for r in results if r['features']=='all'],key=lambda r:r['mae_gbp'])['imputation']


def preprocess():
    fields=json.loads((ROOT/'reports/phase2/feature_manifest.json').read_text())['candidate_predictors']
    fields += ['postcode_district','postcode_area','latitude','longitude','sale_year','sale_month','time_years',
        'month_sin','month_cos','area_per_room','inspection_age_years','prior_count','prior_log_price','district_centre_distance_km']
    method=experiments(fields)
    print('Fitting final training-only preprocessing',flush=True)
    model=fit_sql(fields)
    assert len(model)>=50
    (DATA/'preprocessing.json').write_text(json.dumps({'method':method,'fields':model},indent=2)+'\n')
    for split in ['train','validation','test','geographic']:
        print('Encoding '+split,flush=True)
        names=encode_batches(split,model,method)
    (OUT/'feature_manifest.json').write_text(json.dumps({'raw_feature_count':len(model),'encoded_feature_count':len(names),
        'features':names,'imputation':method},indent=2)+'\n')
    print('Phase 4 completed',flush=True)


def verify():
    counts={}
    manifest=json.loads((OUT/'feature_manifest.json').read_text())
    for split in ['train','validation','test','geographic']:
        x=np.load(DATA/split/'X.npy',mmap_mode='r')
        y=np.load(DATA/split/'y.npy',mmap_mode='r')
        ids=np.load(DATA/split/'transactionid.npy',mmap_mode='r')
        assert len(x)==len(y)==len(ids) and x.shape[1]==manifest['encoded_feature_count']
        assert all(np.isfinite(x[i:i+5000]).all() for i in range(0,len(x),5000))
        assert (y>0).all()
        counts[split]=len(x)
    total,unique,bad=c.execute("""SELECT count(*),count(DISTINCT transactionid),
      count(*) FILTER(WHERE history_last_month+INTERVAL 1 MONTH-INTERVAL 1 DAY+INTERVAL 90 DAY>sale_date)
      FROM features""").fetchone()
    assert total==unique==sum(counts.values()) and bad==0
    report('sampling_regions',"""WITH p AS (SELECT g.rgn,count(*) AS population FROM raw s
      JOIN read_parquet('data/processed/postcode_coordinates.parquet') g USING(postcode)
      WHERE year(sale_date) BETWEEN 2011 AND 2023 GROUP BY 1), a AS (
      SELECT g.rgn,count(*) AS sampled FROM features s
      JOIN read_parquet('data/processed/postcode_coordinates.parquet') g USING(postcode) GROUP BY 1)
      SELECT * FROM p LEFT JOIN a USING(rgn)""")
    with (OUT/'sampling_regions.csv').open() as f:
        assert all(int(r['sampled'])>0 for r in csv.DictReader(f))
    (OUT/'validation.json').write_text(json.dumps({'split_rows':counts,'total_rows':total,
      'unique_transactions':unique,'history_lag_violations':bad,'raw_features':manifest['raw_feature_count'],
      'encoded_features':manifest['encoded_feature_count'],'all_encoded_values_finite':True},indent=2)+'\n')


if __name__=='__main__':
    import sys
    if '--preprocess-only' in sys.argv:
        c.execute(f"CREATE VIEW features AS SELECT * FROM '{DATA}/features.parquet'")
    else:
        build()
    preprocess()
    verify()
