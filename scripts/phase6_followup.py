"""Bounded feature-selection and robustness experiments; no final-test access."""
import argparse, hashlib, json, fcntl, time
from pathlib import Path
import numpy as np
from threadpoolctl import threadpool_limits
from phase5 import ROOT, DATA, array, save_json, versions
from phase5_core import estimator, invert
from phase6 import scored


def select_columns(x,y,names,fraction=.5):
    """Rank source-feature blocks by maximum absolute training correlation."""
    blocks={}
    for i,name in enumerate(names):
        base=name.split('=')[0]
        for suffix in ['_missing','_frequency']:
            if base.endswith(suffix):base=base[:-len(suffix)]
        blocks.setdefault(base,[]).append(i)
    centered=x.astype(float)-np.mean(x,axis=0);target=y-np.mean(y)
    denom=np.sqrt(np.sum(centered**2,axis=0)*np.sum(target**2))
    corr=np.divide(abs(centered.T@target),denom,out=np.zeros(x.shape[1]),where=denom>0)
    ranking=sorted(blocks,key=lambda k:(-float(max(corr[blocks[k]])),k))
    selected=ranking[:max(1,int(np.ceil(len(ranking)*fraction)))]
    return sorted(i for k in selected for i in blocks[k]),selected


def mask_numeric(x,names,fields,rate,seed):
    """Simulate unavailable numeric EPC fields and reapply fitted median encoding."""
    if not 0<=rate<=1:raise ValueError('rate must be between zero and one')
    result=x.copy();rng=np.random.default_rng(seed);masks={};count=0
    for name,m in fields.items():
        if not name.startswith('epc_') or m['kind']!='numeric' or name not in names:continue
        j=names.index(name);flag=names.index(name+'_missing')
        mask=(rng.random(len(x))<rate)&(x[:,flag]==0);masks[name]=mask;count+=int(mask.sum())
        result[mask,j]=(np.clip(m['median'],m['lower'],m['upper'])-m['median'])/m['scale'];result[mask,flag]=1
    # Remove derived information when its floor-area/room input is made unavailable.
    for derived,parents in {'area_per_room':['epc_total_floor_area','epc_number_habitable_rooms']}.items():
        if derived in names:
            mask=np.zeros(len(x),dtype=bool)
            for parent in parents:mask|=masks.get(parent,False)
            m=fields[derived];result[mask,names.index(derived)]=(np.clip(m['median'],m['lower'],m['upper'])-m['median'])/m['scale'];result[mask,names.index(derived+'_missing')]=1
    return result,count


def choose(pool,n,seed):
    return np.sort(np.random.default_rng(seed).choice(pool,min(n,len(pool)),replace=False))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--rows',type=int,default=50000)
    parser.add_argument('--threads',type=int,default=2)
    parser.add_argument('--models',nargs='+',default=['ridge','forest','xgboost'],choices=['ridge','forest','xgboost'])
    parser.add_argument('--run',default='runs/phase5/1e9965a91cdf6c52')
    args=parser.parse_args()
    if args.rows<100 or args.threads<1:raise ValueError('rows >=100 and threads >=1 required')
    run=ROOT/args.run;frozen=json.loads((run/'frozen.json').read_text())
    if hashlib.sha256((run/frozen['job']/'model.joblib').read_bytes()).hexdigest()!=frozen['model_sha256']:raise ValueError('Frozen model changed')
    names=json.loads((ROOT/'reports/phase4/feature_manifest.json').read_text())['features']
    fields=json.loads((DATA/'preprocessing.json').read_text())['fields']
    sources=[*run.glob('train/original/*/complete.json'),DATA/'preprocessing.json',ROOT/'reports/phase4/feature_manifest.json',*DATA.glob('train/*.npy'),*DATA.glob('validation/*.npy')]
    identity={'args':vars(args),'frozen':frozen,'versions':versions(),'inputs':{str(p):[p.stat().st_size,p.stat().st_mtime_ns] for p in sources}}
    code=b''.join((ROOT/'scripts'/n).read_bytes() for n in ['phase6_followup.py','phase6.py','phase5.py','phase5_core.py'])
    digest=hashlib.sha256(code+json.dumps(identity,sort_keys=True).encode()).hexdigest()[:12]
    out=ROOT/'runs/phase6_followup'/digest;out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    print('Output:',out,flush=True);save_json(out/'manifest.json',identity)
    dates=array('train','sale_date');pool=np.arange(len(dates));recent=np.flatnonzero(dates>=np.datetime64('2018-01-01'))
    if len(recent)<100:raise ValueError('Insufficient recent-window training records')
    n=min(args.rows,len(recent),len(pool));full=choose(pool,n,2026);short=choose(recent,n,2026);small=choose(pool,max(100,n//2),2026)
    vi=choose(np.arange(len(array('validation','y'))),20000,2026)
    v=np.asarray(array('validation','X')[vi]);vy=np.asarray(array('validation','y')[vi]);results={}
    with threadpool_limits(limits=args.threads):
        for name in args.models:
            candidates=[json.loads(p.read_text()) for p in run.glob('train/original/'+name+'-*/complete.json')]
            r=min(candidates,key=lambda r:r['mae_gbp'])
            for variant,ids in [('full_features',full),('selected_features',full),('recent_2018_2020',short),('half_sample',small)]:
                key=name+'_'+variant;path=out/(key+'.json')
                if path.exists():results[key]=json.loads(path.read_text());print('Skip',key,flush=True);continue
                print('Start',key,flush=True);x=np.asarray(array('train','X')[ids]);y=np.asarray(array('train','y')[ids]);target=np.log(y) if r['target']=='log' else y
                cols=list(range(len(names)));selected=None
                if variant=='selected_features':cols,selected=select_columns(x,target,names)
                m=estimator(name,r['params'],2026,args.threads);t=time.monotonic();m.fit(x[:,cols],target);elapsed=time.monotonic()-t
                prediction=invert(m.predict(v[:,cols]),r['target']);value={'metrics':scored(vy,prediction),'fit_seconds':elapsed,'training_rows':len(ids),'target':r['target'],'params':r['params'],'columns':[names[i] for i in cols],'selected_source_blocks':selected}
                if variant=='full_features':
                    value['missingness']={}
                    for rate in [.1,.3]:
                        trials=[]
                        for seed in [2026,2027,2028]:
                            altered,count=mask_numeric(v,names,fields,rate,seed);p=invert(m.predict(altered),r['target']);trials.append(dict(scored(vy,p),masked_cells=count,seed=seed))
                        value['missingness'][str(rate)]=trials
                save_json(path,value);results[key]=value;print('Complete',key,flush=True)
    save_json(out/'complete.json',results)
    lines=['# Phase 6 follow-up results','', '| Model | Variant | MAE (£) | Delta vs full (£) | Fit seconds |','|---|---|---:|---:|---:|']
    for key,r in results.items():
        name=key.split('_')[0];baseline=results[name+'_full_features']['metrics']['mae_gbp'];mae=r['metrics']['mae_gbp'];lines.append(f"| {name} | {key[len(name)+1:]} | {mae:,.0f} | {mae-baseline:+,.0f} | {r['fit_seconds']:.1f} |")
    lines+=['','Missingness: 10%/30% of observed numeric EPC cells are independently masked using three seeds, with fitted train-median imputation, missing flags and area-per-room dependency propagation. This is a synthetic MCAR stress test, not all real missingness mechanisms. Detailed trial metrics are in complete.json.','', 'Selection: top half of source-feature blocks by maximum absolute training-only target correlation. Category dummy blocks and missing flags remain together. All-feature and selected comparisons share identical training/validation rows and settings. This simple filter can miss nonlinear signals.','', 'Recent window: 2018–2020 versus 2011–2020 at equal sampled row count; half-sample control isolates a smaller sample. Existing 2011–2020 preprocessing and price-history features stay fixed, so this tests estimator training recency, not a fully rebuilt recent-only pipeline.','', 'Only 2021 validation is scored; no final holdout is read or winner replaced. Target/settings were previously selected with this validation set: these are descriptive sensitivity experiments, not independent generalization estimates. Cross-model explanations remain a separate outstanding item.']
    (out/'findings.md').write_text('\n'.join(lines)+'\n');print('All follow-up experiments complete',flush=True)

if __name__=='__main__':main()
