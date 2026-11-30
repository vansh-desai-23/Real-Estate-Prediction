"""Comparable group explanations of saved pipelines; no fitting or test labels."""
import argparse, json, hashlib, fcntl
from pathlib import Path
import numpy as np
import joblib
from threadpoolctl import threadpool_limits
from phase5 import ROOT,array,predict_bundle,save_json
from phase6 import groups,sample


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True,help='Full Phase 5 run directory; website model copies are insufficient')
    args=parser.parse_args()
    run=(ROOT/args.run).resolve()
    if not (run/'frozen.json').is_file():parser.error('Missing frozen.json. This full-pipeline analysis requires Phase 5 run outputs; see docs/guides/ANALYSIS_INPUTS.md.')
    frozen=json.loads((run/'frozen.json').read_text())
    if hashlib.sha256((run/frozen['job']/'model.joblib').read_bytes()).hexdigest()!=frozen['model_sha256']:raise ValueError('Frozen model hash mismatch')
    records=[]
    for path in run.glob('train/*/*/complete.json'):
        r=json.loads(path.read_text());r['job']=str(path.parent.relative_to(run));records.append(r)
    selected=[]
    for name in ['ridge','tree','forest','adaboost','gradient_boosting','xgboost','lightgbm','catboost']:
        for representation in ['original','pca']:
            selected.append(min((r for r in records if r['name']==name and r['representation']==representation),key=lambda r:r['mae_gbp']))
    identity=hashlib.sha256(Path(__file__).read_bytes()+json.dumps([frozen,selected],sort_keys=True).encode()).hexdigest()[:12]
    out=ROOT/'runs/phase6_explanations'/identity;out.mkdir(parents=True,exist_ok=True)
    lock=(out/'run.lock').open('w');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    names=json.loads((ROOT/'reports/phase4/feature_manifest.json').read_text())['features']
    ids=sample('validation',300,2026);x=np.asarray(array('validation','X')[ids]);y=np.asarray(array('validation','y')[ids])
    save_json(out/'manifest.json',{'selected_jobs':[r['job'] for r in selected],'rows':300,'seeds':[2026,2027,2028],'selection':'Lowest 2021 validation MAE target per family/representation','groups':{k:[names[i] for i in cols] for k,cols in groups(names).items()},'frozen':frozen})
    np.save(out/'validation_indices.npy',ids)
    result={}
    with threadpool_limits(limits=2):
        for r in selected:
            key=r['job'].replace('/','_');path=out/(key+'.json')
            if path.exists():result[r['job']]=json.loads(path.read_text());continue
            print('Explain',r['job'],flush=True);bundle=joblib.load(run/r['job']/'model.joblib')
            # Override saved thread counts for bounded inference where supported.
            params=bundle['model'].get_params()
            if 'n_jobs' in params:bundle['model'].set_params(n_jobs=2)
            base=float(np.mean(abs(predict_bundle(bundle,x)-y)));scores={}
            for group,cols in groups(names).items():
                changes=[]
                for seed in [2026,2027,2028]:
                    z=x.copy();order=np.random.default_rng(seed).permutation(len(x));z[:,cols]=x[order][:,cols]
                    changes.append(float(np.mean(abs(predict_bundle(bundle,z)-y)))-base)
                scores[group]={'mean_mae_increase_gbp':float(np.mean(changes)),'std_across_permutations_gbp':float(np.std(changes)),'trials':changes}
            pdp={}
            for feature in ['epc_total_floor_area','time_years']:
                j=names.index(feature);grid=np.quantile(array('train','X')[sample('train',10000,2026),j],np.linspace(.05,.95,8));values=[]
                for value in grid:
                    z=x.copy();z[:,j]=value;values.append(float(np.mean(predict_bundle(bundle,z))))
                pdp[feature]={'encoded_grid':grid.tolist(),'mean_prediction_gbp':values}
            value={'job':r['job'],'target':r['target'],'sample_mae_gbp':base,'groups':scores,'pdp':pdp}
            save_json(path,value);result[r['job']]=value
    save_json(out/'complete.json',result)
    lines=['# Cross-model explanations','', 'Shared 300-row 2021 validation sample, three identical permutation seeds. Each family/representation uses its previously validation-selected target; 16 saved pipelines, no retraining. Perturbations occur in original encoded input space before any PCA transform.','', '| Pipeline | Target | Location ΔMAE | Property ΔMAE | EPC ΔMAE | History ΔMAE | Time ΔMAE |','|---|---|---:|---:|---:|---:|---:|']
    for job,r in result.items():lines.append('| '+job+' | '+r['target']+' | '+' | '.join(f"£{r['groups'][g]['mean_mae_increase_gbp']:,.0f}" for g in groups(names))+' |')
    lines+=['','Group permutation and two PDP curves per pipeline complement the existing winner TreeSHAP and four winner PDP curves. Higher permutation loss indicates greater reliance on the group. Values are model associations, not causal effects; correlated groups can substitute for one another. Jointly shuffling groups preserves within-group dependence but can break relationships between groups. PDP grids use encoded units and can form implausible feature combinations. Three permutation deviations are not confidence intervals. The shared small sample is diagnostic, not a replacement for full validation rankings. No final-test labels were used and the frozen model remains unchanged.']
    (out/'findings.md').write_text('\n'.join(lines)+'\n');print('Complete:',out,flush=True)

if __name__=='__main__':main()
