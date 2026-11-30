"""Read-only access to frozen historical valuation artifacts."""
import sys,json,hashlib
from functools import lru_cache
from pathlib import Path
import numpy as np
import duckdb,joblib
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'scripts'))
from phase5 import predict_bundle
RUN=ROOT/'runs/phase5/1e9965a91cdf6c52'
FEATURES=ROOT/'data/phase4/features.parquet'
PHASE6=ROOT/'runs/phase6/4bc096eda246'
MODELS={'XGBoost (selected)':'train/original/xgboost-raw-0','LightGBM':'train/original/lightgbm-log-0','XGBoost (log target)':'train/original/xgboost-log-0','Random Forest':'train/original/forest-raw-0','Decision Tree':'train/original/tree-raw-0','AdaBoost':'train/original/adaboost-log-0','Gradient Boosting':'train/original/gradient_boosting-log-0','CatBoost':'train/original/catboost-log-0','Ridge':'train/original/ridge-log-0'}
TYPE_NAMES={'D':'Detached','S':'Semi-detached','T':'Terraced','F':'Flat'}


def query(sql,params=()):
    with duckdb.connect() as con:
        con.execute("SET threads=2");con.execute("SET memory_limit='1GB'")
        con.read_parquet(str(FEATURES)).create_view('features')
        return con.execute(sql,params).fetchdf()


@lru_cache(maxsize=1)
def preprocessing():return json.loads((ROOT/'data/phase4/preprocessing.json').read_text())


def encode(record):
    values=[];names=[];missing=[];unknown=[];clipped=[]
    for name,m in preprocessing()['fields'].items():
        value=record.get(name)
        if m['kind']=='numeric':
            try:v=float(value)
            except (ValueError,TypeError):v=float('nan')
            absent=not np.isfinite(v)
            if absent:missing.append(name);v=m['median']
            bounded=np.clip(v,m['lower'],m['upper'])
            if v!=bounded:clipped.append(name)
            values.extend([(bounded-m['median'])/m['scale'],float(absent)]);names.extend([name,name+'_missing'])
        else:
            v='' if value is None else str(value).strip().lower().replace('rented (','rental (')
            if v not in m['frequencies']:unknown.append(name)
            if m['levels']:
                values.extend([float(v==level) for level in m['levels']]);names.extend([name+'='+level for level in m['levels']])
            else:values.append(m['frequencies'].get(v,0));names.append(name+'_frequency')
    expected=json.loads((ROOT/'reports/phase4/feature_manifest.json').read_text())['features']
    if names!=expected:raise ValueError('Preprocessing does not match trained feature order')
    return np.asarray([values],dtype=np.float32),{'imputed':missing,'unseen_categories':unknown,'clipped':clipped}


@lru_cache(maxsize=3)
def load_model(label):
    path=RUN/MODELS[label]/'model.joblib'
    if label=='XGBoost (selected)':
        frozen=json.loads((RUN/'frozen.json').read_text())
        if frozen['job']!=MODELS[label] or hashlib.sha256(path.read_bytes()).hexdigest()!=frozen['model_sha256']:raise ValueError('Frozen model verification failed')
    bundle=joblib.load(path)
    if 'n_jobs' in bundle['model'].get_params():bundle['model'].set_params(n_jobs=2)
    return bundle


def predictions(record,labels):
    x,audit=encode(record)
    return {label:float(predict_bundle(load_model(label),x)[0]) for label in labels},audit


def search(county,year,kind,prefix,area_range=(10,1000),room_range=(1,30)):
    prefix=''.join(prefix.upper().split())
    if prefix and (not prefix.isalnum() or len(prefix)>8):raise ValueError('Use letters and numbers for a postcode prefix')
    if year not in (None,2022,2023):raise ValueError('Search is limited to the 2022–2023 holdout')
    amin,amax=area_range;rmin,rmax=room_range
    if not (np.isfinite([amin,amax,rmin,rmax]).all() and 0<amin<=amax and 1<=rmin<=rmax):raise ValueError('Invalid search ranges')
    return query('''SELECT transactionid,postcode,sale_date,propertytype,epc_total_floor_area,
        epc_number_habitable_rooms,split FROM features WHERE county=?
        AND split IN ('test','geographic') AND year(sale_date) BETWEEN 2022 AND 2023
        AND (? IS NULL OR year(sale_date)=?)
        AND propertytype=? AND starts_with(postcode,?)
        AND epc_total_floor_area BETWEEN ? AND ? AND epc_number_habitable_rooms BETWEEN ? AND ?
        ORDER BY sale_date,transactionid''',[county,year,year,kind,prefix,amin,amax,rmin,rmax])


def record(transactionid):
    frame=query('SELECT * FROM features WHERE transactionid=?',[transactionid])
    if len(frame)!=1:raise ValueError('Property record not found')
    return frame.iloc[0].to_dict()


def comparables(row,radius_km=5,tolerance=.3):
    lat=float(row['latitude']);lon=float(row['longitude'])
    if not np.isfinite([lat,lon]).all():return None
    area=row.get('epc_total_floor_area');area=float(area) if area is not None else np.nan
    lon_delta=radius_km/(110*np.cos(np.radians(abs(lat)+radius_km/110)))
    # Same completed-month availability convention as Phase 4; training cohort only.
    return query('''WITH candidates AS (SELECT postcode,sale_date,price,epc_total_floor_area,
        latitude,longitude,6371.0088*2*asin(sqrt(least(1.0,greatest(0.0,
        pow(sin(radians(latitude-?)/2),2)+cos(radians(?))*cos(radians(latitude))*
        pow(sin(radians(longitude-?)/2),2))))) AS distance_km
        FROM features WHERE split='train' AND propertytype=? AND property_group<>?
        AND sale_date<date_trunc('month',cast(? AS DATE))-INTERVAL 3 MONTH
        AND latitude BETWEEN ? AND ? AND longitude BETWEEN ? AND ?
        AND (? OR epc_total_floor_area BETWEEN ? AND ?))
        SELECT * FROM candidates WHERE distance_km<=? ORDER BY distance_km,sale_date DESC LIMIT 30''',
        [lat,lat,lon,row['propertytype'],row['property_group'],str(row['sale_date'])[:10],lat-radius_km/110,lat+radius_km/110,lon-lon_delta,lon+lon_delta,not np.isfinite(area),area*(1-tolerance),area*(1+tolerance),radius_km])


def local_explanation(row):
    import xgboost as xgb
    x,_=encode(row);model=load_model('XGBoost (selected)')['model']
    contributions=model.get_booster().predict(xgb.DMatrix(x),pred_contribs=True)[0]
    if not np.isclose(contributions.sum(),model.predict(x)[0],rtol=1e-4,atol=1):raise ValueError('Explanation does not reconcile')
    names=json.loads((ROOT/'reports/phase4/feature_manifest.json').read_text())['features'];aggregated={}
    for name,value in zip(names,contributions[:-1]):
        key=name.split('=')[0].removesuffix('_missing').removesuffix('_frequency')
        aggregated[key]=aggregated.get(key,0)+float(value)
    top=sorted(aggregated,key=lambda k:abs(aggregated[k]),reverse=True)[:10]
    return {k:aggregated[k] for k in top},float(contributions[-1])


def nearest_flats(row,label):
    lat,lon=float(row['latitude']),float(row['longitude'])
    if not np.isfinite([lat,lon]).all():return None
    rows=query('''SELECT *,6371.0088*2*asin(sqrt(least(1.0,greatest(0.0,
      pow(sin(radians(latitude-?)/2),2)+cos(radians(?))*cos(radians(latitude))*
      pow(sin(radians(longitude-?)/2),2))))) AS distance_km
      FROM features WHERE split IN ('test','geographic') AND year(sale_date) BETWEEN 2022 AND 2023
      AND propertytype='F' AND property_group<>? AND latitude IS NOT NULL AND longitude IS NOT NULL
      QUALIFY row_number() OVER(PARTITION BY property_group ORDER BY sale_date DESC,transactionid)=1
      ORDER BY distance_km,transactionid LIMIT 1000''',[lat,lat,lon,row['property_group']])
    if rows.empty:return rows
    x=np.concatenate([encode(r)[0] for r in rows.to_dict('records')])
    result=rows[['postcode','sale_date','latitude','longitude','epc_total_floor_area','epc_number_habitable_rooms','distance_km']].copy()
    result['estimated_price']=predict_bundle(load_model(label),x)
    return result
