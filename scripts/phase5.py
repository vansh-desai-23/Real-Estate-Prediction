"""Local, restartable Phase 5 jobs. No training runs on import."""
import argparse
import csv
import hashlib
import importlib.metadata
import json
import logging
import os
from pathlib import Path
import shutil
import sys
import time
import traceback

ROOT=Path(__file__).resolve().parents[1]
DATA=ROOT/'data/phase4'
OUTPUT=ROOT/'runs/phase5'


def save_json(path,value):
    temporary=path.with_suffix(path.suffix+'.tmp')
    temporary.write_text(json.dumps(value,indent=2,allow_nan=False)+'\n')
    temporary.replace(path)


def versions():
    result={}
    for name in ['numpy','scikit-learn','joblib','duckdb','xgboost','lightgbm','catboost']:
        try:result[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:result[name]=None
    return result


def signature(config):
    files=[*DATA.glob('*/*.npy'),DATA/'features.parquet',DATA/'preprocessing.json',ROOT/'reports/phase4/feature_manifest.json']
    manifest={str(p.relative_to(ROOT)):[p.stat().st_size,p.stat().st_mtime_ns] for p in sorted(files)}
    code=''.join((ROOT/'scripts'/n).read_text() for n in ['phase5.py','phase5_core.py'])
    value=json.dumps({'config':config,'inputs':manifest,'versions':versions()},sort_keys=True)+code
    return hashlib.sha256(value.encode()).hexdigest()[:16],manifest


def array(split,name):
    import numpy as np
    return np.load(DATA/split/f'{name}.npy',mmap_mode='r',allow_pickle=False)


def indices(split,limit,seed):
    import numpy as np
    n=len(array(split,'y'))
    if limit is None or limit>=n:return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n,limit,replace=False))


def check(config):
    import numpy as np
    required=['numpy','scikit-learn','joblib','duckdb']
    required += [n for n in ['xgboost','lightgbm','catboost'] if n in config['models']]
    missing=[n for n in required if versions()[n] is None]
    if missing:raise RuntimeError('Install requirements-phase5.txt. Missing '+', '.join(missing))
    names=json.loads((ROOT/'reports/phase4/feature_manifest.json').read_text())['features']
    for split in ['train','validation','test','geographic']:
        x,y=array(split,'X'),array(split,'y')
        if x.ndim!=2 or x.shape!=(len(y),len(names)):raise ValueError(f'Misaligned {split} matrix')
        for key in ['transactionid','property_group','sale_date']:
            if len(array(split,key))!=len(y):raise ValueError(f'Misaligned {split}/{key}')
        for start in range(0,len(y),config['batch_rows']):
            if not np.isfinite(x[start:start+config['batch_rows']]).all():raise ValueError('Nonfinite inputs')
        if not np.isfinite(y).all() or np.any(y<=0):raise ValueError('Invalid price target')
    logging.info('Input schema, alignment, values, and dependencies checked')


def projection_for(folder,config,train_indices,representation):
    import joblib
    from phase5_core import fit_pca
    if representation=='original':return None
    path=folder/'projection.joblib'
    if path.exists():return joblib.load(path)
    logging.info('Fitting training-only incremental PCA')
    started=time.monotonic()
    x=array('train','X')[train_indices]
    projection=fit_pca(x,config['pca_variance'],config['batch_rows'])
    projection['fit_seconds']=time.monotonic()-started
    joblib.dump(projection,path.with_suffix('.tmp'))
    path.with_suffix('.tmp').replace(path)
    save_json(folder/'pca_variance.json',{k:projection[k] for k in ['components','variance','thresholds','fit_seconds']})
    return projection


def neighbourhood_predictions(split,selected,config):
    """Exact past-only district median with past-only global fallback.

    Uses the full Phase 4 training split; only run during final train/evaluate.
    No prediction from validation/test prices participates in the calculation.
    """
    import numpy as np
    import duckdb
    con=duckdb.connect()
    con.execute(f"SET memory_limit='{max(.25,config['ram_gb']/3)}GB'")
    con.execute(f"SET threads={config['threads']}")
    con.execute(f"CREATE VIEW f AS SELECT * FROM read_parquet('{DATA}/features.parquet')")
    ids=array(split,'transactionid')[selected]
    dates=array(split,'sale_date')[selected]
    months=np.unique(dates.astype('datetime64[M]'))
    lookup={}
    for month in months:
        cutoff=con.execute("SELECT cast(? AS DATE)-INTERVAL 3 MONTH",[str(month)+'-01']).fetchone()[0]
        stats=con.execute("SELECT postcode_district,median(price) FROM f WHERE split='train' AND sale_date<? GROUP BY postcode_district",[cutoff]).fetchall()
        medians=dict(stats)
        fallback=con.execute("SELECT median(price) FROM f WHERE split='train' AND sale_date<?",[cutoff]).fetchone()[0]
        if fallback is None:raise ValueError('No historical global median for this prediction period')
        rows=con.execute("SELECT transactionid,postcode_district FROM f WHERE split=? AND date_trunc('month',sale_date)=cast(? AS DATE)",[split,str(month)+'-01']).fetchall()
        lookup.update({key:medians.get(district,fallback) for key,district in rows})
    con.close()
    return np.array([lookup[key] for key in ids],dtype=float)


def predict_bundle(bundle,x):
    import numpy as np
    from phase5_core import project,invert
    if bundle['name']=='median':return np.full(len(x),bundle['median'])
    x=x[:,bundle['columns']] if bundle['columns'] is not None else project(x,bundle['projection'])
    return invert(bundle['model'].predict(x),bundle['target'])


def predict_split(bundle,split,selected,config):
    import numpy as np
    from phase5_core import batches
    if bundle['name']=='neighbourhood':return neighbourhood_predictions(split,selected,config)
    x=array(split,'X');result=np.empty(len(selected))
    for block in batches(len(selected),config['batch_rows']):
        result[block]=predict_bundle(bundle,x[selected[block]])
    return result


def write_predictions(path,split,selected,prediction):
    ids=array(split,'transactionid');y=array(split,'y')
    with path.open('w',newline='') as stream:
        writer=csv.writer(stream);writer.writerow(['transactionid','actual_gbp','predicted_gbp'])
        writer.writerows((str(ids[i]),float(y[i]),float(p)) for i,p in zip(selected,prediction))


def run_job(folder,stage,name,representation,target,params,config,train_idx,val_idx,projection):
    import joblib
    import numpy as np
    from phase5_core import estimator,project,metrics
    if (folder/'complete.json').exists():
        logging.info('Resume skips %s',folder.name)
        return json.loads((folder/'complete.json').read_text())
    folder.mkdir(parents=True,exist_ok=True)
    logging.info('Starting %s with %s training rows and parameters %s',folder.name,len(train_idx),params)
    started=time.monotonic()
    save_json(folder/'state.json',{'status':'running','started':time.time()})
    try:
        bundle={'name':name,'target':target,'projection':projection,'columns':None,'model':None,'params':params}
        y=np.asarray(array('train','y')[train_idx])
        if name=='median':bundle['median']=float(np.median(y))
        elif name!='neighbourhood':
            x=array('train','X')[train_idx]
            if name=='ols':
                features=json.loads((ROOT/'reports/phase4/feature_manifest.json').read_text())['features']
                core=['epc_total_floor_area','epc_number_habitable_rooms','latitude','longitude','time_years']
                bundle['columns']=[i for i,n in enumerate(features) if n in core or n.startswith('propertytype=') or n.startswith('duration=')]
                x=x[:,bundle['columns']]
            else:x=project(x,projection)
            bundle['model']=estimator(name,params,config['seed'],config['threads'])
            bundle['model'].fit(x,np.log(y) if target=='log' else y)
            del x
        training_seconds=time.monotonic()-started
        beginning=time.monotonic()
        prediction=predict_split(bundle,'validation',val_idx,config)
        prediction_seconds=time.monotonic()-beginning
        scores=metrics(np.asarray(array('validation','y')[val_idx]),prediction)
        temporary=folder/'model.tmp'
        joblib.dump(bundle,temporary,compress=3)
        temporary.replace(folder/'model.joblib')
        write_predictions(folder/'validation_predictions.csv','validation',val_idx,prediction)
        result={'stage':stage,'name':name,'representation':representation,'target':target,'params':params,
          'training_rows':len(train_idx),'training_seconds':training_seconds,'prediction_seconds':prediction_seconds,
          'shared_pca_fit_seconds':projection['fit_seconds'] if projection is not None else 0,
          'milliseconds_per_prediction':1000*prediction_seconds/len(val_idx),'model_bytes':(folder/'model.joblib').stat().st_size,
          **scores}
        save_json(folder/'complete.json',result)
        save_json(folder/'state.json',{'status':'complete'})
        logging.info('Completed %s MAE £%.0f',folder.name,scores['mae_gbp'])
        return result
    except BaseException:
        (folder/'error.txt').write_text(traceback.format_exc())
        save_json(folder/'state.json',{'status':'interrupted_or_failed'})
        raise


def execute(stage,run,config):
    import numpy as np
    from phase5_core import GRIDS
    limits={'pilot':(config['pilot_rows'],config['validation_rows_pilot']),
            'tune':(config['tune_rows'],config['validation_rows_tune']),'train':(None,None)}
    train_limit,val_limit=limits[stage]
    train_idx=indices('train',train_limit,config['seed'])
    val_idx=indices('validation',val_limit,config['seed']+1)
    # Planning guard, not an OS-enforced bound on third-party model allocations.
    estimated=4*len(train_idx)*array('train','X').shape[1]*4/(1024**3)
    if estimated>config['ram_gb']:
        raise MemoryError(f'Estimated working-array budget {estimated:.1f} GiB exceeds ram_gb={config["ram_gb"]}. Increase budget or reduce tuning rows. Final training uses all rows.')
    stage_dir=run/stage;stage_dir.mkdir(exist_ok=True)
    np.save(stage_dir/'training_indices.npy',train_idx)
    np.save(stage_dir/'validation_indices.npy',val_idx)
    failures=[]
    for representation in config['representations']:
        repdir=stage_dir/representation;repdir.mkdir(exist_ok=True)
        projection=projection_for(repdir,config,train_idx,representation)
        for name in config['models']:
            if name in ['median','neighbourhood','ols'] and representation!='original':continue
            if name=='neighbourhood' and stage!='train':continue
            targets=['raw'] if name in ['median','neighbourhood'] else config['targets']
            for target in targets:
                params_list=GRIDS[name]
                if stage=='pilot':
                    p=dict(params_list[0])
                    for key in ['n_estimators','iterations']:
                        if key in p:p[key]=min(p[key],20)
                    params_list=[p]
                if stage=='train':
                    completed=list((run/'tune'/representation).glob(f'{name}-{target}-*/complete.json'))
                    if name not in ['median','neighbourhood','ols'] and not completed:
                        raise RuntimeError(f'Run tune first for {name}/{target}/{representation}')
                    params_list=[min((json.loads(p.read_text()) for p in completed),key=lambda r:r['mae_gbp'])['params']] if completed else [{}]
                for index,params in enumerate(params_list):
                    job=repdir/f'{name}-{target}-{index}'
                    try:run_job(job,stage,name,representation,target,params,config,train_idx,val_idx,projection)
                    except KeyboardInterrupt:raise
                    except Exception:
                        logging.exception('Job failed; continuing independent jobs: %s',job)
                        failures.append(str(job))
    leaderboard(run)
    if failures:raise RuntimeError(f'{len(failures)} jobs failed. Inspect error.txt and rerun the same command to retry them.')


def leaderboard(run):
    rows=[]
    for path in run.glob('*/*/*/complete.json'):
        row=json.loads(path.read_text());row['job']=str(path.parent.relative_to(run));row['params']=json.dumps(row['params'],sort_keys=True);rows.append(row)
    if rows:
        rows.sort(key=lambda r:(r['stage'],r['mae_gbp']))
        with (run/'leaderboard.csv').open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    return rows


def freeze(run,job,config=None):
    candidates=[r for r in leaderboard(run) if r['stage']=='train']
    if not candidates:raise RuntimeError('No completed final training jobs')
    if config is not None:
        expected=set()
        for name in config['models']:
            for representation in config['representations']:
                if name in ['median','neighbourhood','ols'] and representation!='original':continue
                for target in (['raw'] if name in ['median','neighbourhood'] else config['targets']):
                    expected.add((name,representation,target))
        actual={(r['name'],r['representation'],r['target']) for r in candidates}
        if expected-actual:raise RuntimeError(f'Finish final training before freezing. Missing {sorted(expected-actual)}')
    chosen=min(candidates,key=lambda r:r['mae_gbp']) if job=='best' else next((r for r in candidates if r['job']==job),None)
    if chosen is None:raise ValueError('Choose a completed train job from leaderboard.csv')
    frozen={'job':chosen['job'],'selection_metric':'2021 validation MAE','validation_mae':chosen['mae_gbp'],
      'model_sha256':hashlib.sha256((run/chosen['job']/'model.joblib').read_bytes()).hexdigest()}
    path=run/'frozen.json'
    if path.exists() and json.loads(path.read_text())!=frozen:raise RuntimeError('Selection already frozen. Use a new experiment configuration for a new selection; report repeated test use.')
    save_json(path,frozen)
    logging.info('Frozen %s',chosen['job'])


def evaluate(run,config):
    import joblib
    import numpy as np
    from phase5_core import metrics
    path=run/'frozen.json'
    if not path.exists():raise RuntimeError('Run freeze explicitly before evaluation')
    frozen=json.loads(path.read_text());model_path=run/frozen['job']/'model.joblib'
    if hashlib.sha256(model_path.read_bytes()).hexdigest()!=frozen['model_sha256']:raise RuntimeError('Frozen model has changed')
    output=run/'evaluation';output.mkdir(exist_ok=True)
    if (output/'complete.json').exists():logging.info('Evaluation already complete');return
    bundle=joblib.load(model_path);results={}
    for split in ['test','geographic']:
        selected=np.flatnonzero(array(split,'sale_date')>=np.datetime64('2022-01-01'))
        prediction=predict_split(bundle,split,selected,config)
        results[split]=metrics(np.asarray(array(split,'y')[selected]),prediction)
        write_predictions(output/f'{split}_predictions.csv',split,selected,prediction)
    save_json(output/'complete.json',results)
    logging.info('Final evaluation saved')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['check','pilot','tune','train','status','freeze','evaluate'])
    parser.add_argument('--config',default=str(ROOT/'phase5_config.json'))
    parser.add_argument('--job',default='best',help='freeze choice, or best by validation MAE')
    args=parser.parse_args()
    config=json.loads(Path(args.config).read_text())
    from phase5_core import GRIDS
    if set(config['models'])-set(GRIDS):raise ValueError('Unknown model in config')
    if set(config['representations'])-{'original','pca'} or set(config['targets'])-{'raw','log'}:raise ValueError('Invalid representation/target')
    if not config['models'] or not config['representations'] or not config['targets']:raise ValueError('Empty experiment selection')
    if config['threads']<1 or config['ram_gb']<=0 or config['batch_rows']<2 or not 0<config['pca_variance']<1:raise ValueError('Invalid resource/PCA settings')
    OUTPUT.mkdir(parents=True,exist_ok=True)
    identity,inputs=signature(config);run=OUTPUT/identity;run.mkdir(exist_ok=True)
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(run/'run.log')])
    logging.info('Experiment %s',run)
    # Linux advisory lock prevents concurrent workers mutating one experiment.
    import fcntl
    if args.command=='status':
        states={str(p.parent.relative_to(run)):json.loads(p.read_text())['status'] for p in run.glob('*/*/*/state.json')}
        with (run/'run.lock').open('a+') as lock:
            try:fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB);active=False
            except BlockingIOError:active=True
        print(json.dumps({'active_runner':active,'job_states':states,'frozen':(run/'frozen.json').exists()},indent=2));return
    with (run/'run.lock').open('w') as lock:
        try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        except BlockingIOError:raise RuntimeError('This experiment already has an active runner')
        save_json(run/'manifest.json',{'config':config,'versions':versions(),'inputs':inputs,'experiment':identity})
        if args.command=='freeze':freeze(run,args.job,config);return
        if args.command=='evaluate':
            from threadpoolctl import threadpool_limits
            with threadpool_limits(limits=config['threads']):evaluate(run,config)
            return
        check(config)
        if args.command=='check':return
        from threadpoolctl import threadpool_limits
        with threadpool_limits(limits=config['threads']):execute(args.command,run,config)


if __name__=='__main__':
    try:main()
    except KeyboardInterrupt:print('Interrupted. Rerun the same command to resume completed jobs.',file=sys.stderr);sys.exit(130)
    except Exception:traceback.print_exc();sys.exit(1)
