"""Phase 6 offline analyses. Heavy stages run only through explicit commands."""
import argparse, csv, hashlib, json, math, time, fcntl
from pathlib import Path
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
from phase5 import ROOT, DATA, array, predict_split, predict_bundle, save_json
from phase5_core import metrics, estimator


def conformal_radius(errors, alpha=.1):
    errors=np.asarray(errors)
    if not len(errors) or not 0<alpha<1 or not np.isfinite(errors).all():raise ValueError('Invalid calibration')
    rank=math.ceil((len(errors)+1)*(1-alpha))
    if rank>len(errors):raise ValueError('Too few calibration observations')
    return float(np.partition(errors,rank-1)[rank-1])


def groups(names):
    result={k:[] for k in ['location','property','epc','history','time']}
    for i,n in enumerate(names):
        if n.startswith('prior_'):g='history'
        elif n.startswith(('postcode','street','locality','towncity','district','county','latitude','longitude')):g='location'
        elif n.startswith(('sale_','time_','month_')):g='time'
        elif n.startswith('epc_') and not n.startswith(('epc_total_floor','epc_number_habitable','epc_number_heated','epc_property_type','epc_built_form','epc_construction_age')):g='epc'
        else:g='property'
        result[g].append(i)
    return result


def scored(y,p):
    return dict(metrics(y,p),bias_gbp=float(np.mean(p-y)))


def sample(split,n,seed):
    return np.sort(np.random.default_rng(seed).choice(len(array(split,'y')),min(n,len(array(split,'y'))),replace=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('stage',choices=['check','evaluate','ablate','explain','uncertainty','report','all'])
    parser.add_argument('--run',default='runs/phase5/1e9965a91cdf6c52')
    parser.add_argument('--sample',type=int,default=50000)
    parser.add_argument('--threads',type=int,default=2)
    args=parser.parse_args()
    if args.sample<100 or args.threads<1:raise ValueError('sample >=100 and threads >=1 required')
    run=(ROOT/args.run).resolve();frozen=json.loads((run/'frozen.json').read_text())
    modelpath=run/frozen['job']/'model.joblib'
    assert hashlib.sha256(modelpath.read_bytes()).hexdigest()==frozen['model_sha256'],'Frozen model changed'
    records=[]
    for p in sorted(run.glob('train/*/*/complete.json')):
        r=json.loads(p.read_text());r['job']=str(p.parent.relative_to(run));records.append(r)
    names=json.loads((ROOT/'reports/phase4/feature_manifest.json').read_text())['features']
    cfg=json.loads((ROOT/'phase5_config.json').read_text());cfg['threads']=args.threads
    identity=hashlib.sha256(Path(__file__).read_bytes()+json.dumps([frozen,args.sample,args.threads]).encode()).hexdigest()[:12]
    out=ROOT/'runs/phase6'/identity;out.mkdir(parents=True,exist_ok=True)
    print('Output:',out,flush=True)
    lock=(out/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    save_json(out/'manifest.json',{'source_run':str(run),'frozen':frozen,'sample':args.sample,'threads':args.threads,'groups':{k:[names[i] for i in v] for k,v in groups(names).items()}})
    def cached(name,fn):
        path=out/(name+'.json')
        if path.exists():print('Skip',name,flush=True);return json.loads(path.read_text())
        print('Start',name,flush=True);value=fn();save_json(path,value);print('Complete',name,flush=True);return value
    winner=joblib.load(modelpath)
    def evaluate():
        import duckdb
        result={};con=duckdb.connect()
        thresholds=np.quantile(array('train','y'),[.1,.9])
        for r in records:
            key=r['job'].replace('/','_')
            def task(r=r):
                bundle=joblib.load(run/r['job']/'model.joblib');scores={}
                for split in ['test','geographic']:
                    ids=np.flatnonzero(array(split,'sale_date')>=np.datetime64('2022-01-01'))
                    y=np.asarray(array(split,'y')[ids]);t=time.monotonic();p=predict_split(bundle,split,ids,cfg)
                    score=scored(y,p);score['prediction_seconds']=time.monotonic()-t
                    transactions=np.asarray(array(split,'transactionid')[ids]);joined=con.execute('SELECT transactionid,propertytype,county FROM read_parquet(?) WHERE split=?',[str(DATA/'features.parquet'),split]).fetchall();lookup={v[0]:v[1:] for v in joined}
                    labels={'year':array(split,'sale_date')[ids].astype('datetime64[Y]').astype(str),'price_band':np.where(y<thresholds[0],'low',np.where(y>thresholds[1],'high','middle')),'property_type':np.array([lookup[i][0] for i in transactions]),'county':np.array([str(lookup[i][1]) for i in transactions])}
                    slices={}
                    for name,values in labels.items():
                        slices[name]={str(v):scored(y[values==v],p[values==v]) for v in np.unique(values) if np.sum(values==v)>=30}
                    score['slices']=slices;scores[split]=score
                    np.savez_compressed(out/(key+'_'+split+'.npz'),transactionid=transactions,actual=y,predicted=p)
                return scores
            result[r['job']]=cached('eval_'+key,task)
        con.close();return result
    def ablate():
        ti=sample('train',args.sample,2026);vi=sample('validation',20000,2026)
        x=np.asarray(array('train','X')[ti]);y=np.asarray(array('train','y')[ti]);v=np.asarray(array('validation','X')[vi]);vy=np.asarray(array('validation','y')[vi]);result={}
        # Original-feature representatives only; each comparison uses identical rows/settings.
        for name in ['ridge','tree','forest','adaboost','gradient_boosting','xgboost','lightgbm','catboost']:
            r=min((r for r in records if r['name']==name and r['representation']=='original'),key=lambda r:r['mae_gbp'])
            for removed in ['none',*groups(names)]:
                keep=[i for i in range(len(names)) if i not in groups(names).get(removed,[])]
                def task(r=r,keep=keep):
                    m=estimator(r['name'],r['params'],2026,args.threads);t=time.monotonic();m.fit(x[:,keep],np.log(y) if r['target']=='log' else y)
                    p=m.predict(v[:,keep]);p=np.exp(p) if r['target']=='log' else p
                    return dict(scored(vy,p),fit_seconds=time.monotonic()-t,columns=len(keep),target=r['target'],params=r['params'])
                result[name+'_'+removed]=cached('ablation_'+name+'_'+removed,task)
        return result
    def explain():
        ids=sample('validation',1000,2026);x=np.asarray(array('validation','X')[ids]);y=np.asarray(array('validation','y')[ids]);rng=np.random.default_rng(2026)
        base=float(np.mean(abs(predict_bundle(winner,x)-y)));importance={}
        for name,cols in groups(names).items():
            changes=[]
            for _ in range(3):
                altered=x.copy();altered[:,cols]=altered[rng.permutation(len(x))][:,cols];changes.append(float(np.mean(abs(predict_bundle(winner,altered)-y)))-base)
            importance[name]=changes
        # XGBoost's native TreeSHAP: no additional SHAP package required.
        import xgboost as xgb
        if winner['name']!='xgboost' or winner['projection'] is not None:raise ValueError('Native SHAP stage expects frozen original-feature XGBoost')
        shap=winner['model'].get_booster().predict(xgb.DMatrix(x),pred_contribs=True)
        np.testing.assert_allclose(shap.sum(axis=1),winner['model'].predict(x),rtol=1e-4,atol=1)
        np.savez_compressed(out/'shap.npz',values=shap,transactionid=array('validation','transactionid')[ids],features=np.array(names))
        pdp={}
        for feature in ['epc_total_floor_area','latitude','longitude','time_years']:
            j=names.index(feature);grid=np.quantile(array('train','X')[sample('train',10000,2026),j],np.linspace(.05,.95,10));values=[]
            for value in grid:
                altered=x.copy();altered[:,j]=value;values.append(float(np.mean(predict_bundle(winner,altered))))
            pdp[feature]={'encoded_grid':grid.tolist(),'mean_prediction_gbp':values}
        robustness={}
        for sigma in [.05,.2]:
            altered=x.copy();cols=[i for i,n in enumerate(names) if '=' not in n and not n.endswith(('_missing','_frequency'))];altered[:,cols]+=rng.normal(0,sigma,(len(x),len(cols)))
            robustness[str(sigma)]=scored(y,predict_bundle(winner,altered))
        return {'group_permutation_mae_increases':importance,'mean_abs_shap':dict(zip(names,np.mean(abs(shap[:,:-1]),axis=0).astype(float))),'pdp':pdp,'encoded_numeric_noise':robustness,'note':'Associations, not causal effects. SHAP in raw GBP. PDP grids in encoded units; may form implausible combinations.'}
    def uncertainty():
        # 2021 was used for selection, so it is NOT an independent calibration set.
        dates=array('test','sale_date');cal=np.flatnonzero((dates>=np.datetime64('2022-01-01'))&(dates<np.datetime64('2023-01-01')))
        y=np.asarray(array('test','y')[cal]);p=predict_split(winner,'test',cal,cfg);q=conformal_radius(abs(y-p))
        result={'alpha':.1,'radius_gbp':q,'calibration_rows':len(cal),'calibration_period':'2022 temporal holdout; no longer an untouched interval-test set','warning':'Time/spatial shift violates exchangeability; nominal 90% coverage is not guaranteed.'}
        for split in ['test','geographic']:
            ids=np.flatnonzero(array(split,'sale_date')>=np.datetime64('2023-01-01'));y=np.asarray(array(split,'y')[ids]);p=predict_split(winner,split,ids,cfg);lo=np.maximum(0,p-q);hi=p+q;covered=(y>=lo)&(y<=hi)
            def stats(mask):return {'rows':int(mask.sum()),'coverage':float(covered[mask].mean()),'mean_width_gbp':float((hi-lo)[mask].mean())}
            bands=np.digitize(y,np.quantile(array('train','y'),[.1,.9]));result[split]=dict(stats(np.ones(len(y),dtype=bool)),price_bands={str(b):stats(bands==b) for b in np.unique(bands)})
            np.savez_compressed(out/('intervals_'+split+'.npz'),transactionid=array(split,'transactionid')[ids],actual=y,predicted=p,lower=lo,upper=hi,flag=np.where(y<lo,'below_model_interval',np.where(y>hi,'above_model_interval','within_interval')))
        return result
    def report():
        completed={k:(out/(k+'.json')).exists() for k in ['evaluate','ablate','explain','uncertainty']}
        (out/'README.md').write_text('# Phase 6 outputs\n\n'+json.dumps(completed,indent=2)+'\n\nTest comparisons are descriptive: the Phase 5 winner remains frozen. Do not select a new winner using these scores. Ablations use bounded samples and fixed tuned parameters, not full-data retraining. Efficiency measures for all 36 pipelines are in the source leaderboard; PCA fit time is shared. SHAP and PDP currently cover the winner only, so broader cross-model explainability and feature-selection/recent-window sensitivity remain follow-up work. Interval calibration consumes 2022 temporal holdout; interval evaluation uses 2023 only. Market-value flags are residual diagnostics, not investment recommendations.\n')
        return completed
    if args.stage=='check':print('Frozen hash verified;',len(records),'completed models; no dataset-scale work performed');return
    with threadpool_limits(limits=args.threads):
        for stage in (['evaluate','ablate','explain','uncertainty','report'] if args.stage=='all' else [args.stage]):
            cached(stage,{'evaluate':evaluate,'ablate':ablate,'explain':explain,'uncertainty':uncertainty,'report':report}[stage])

if __name__=='__main__':main()
