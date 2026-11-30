"""Model construction and small independently testable training operations."""
import time
import numpy as np
from sklearn.decomposition import IncrementalPCA
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


GRIDS = {
    'median': [{}], 'neighbourhood': [{}], 'ols': [{}],
    'ridge': [{'alpha': a} for a in [10, 100, 1000]],
    'tree': [{'max_depth': d, 'min_samples_leaf': 20} for d in [8, 14, 20]],
    'forest': [{'n_estimators': 150, 'max_depth': d, 'min_samples_leaf': 10, 'max_features': .7} for d in [12, 20, None]],
    'adaboost': [{'n_estimators': 100, 'learning_rate': lr, 'depth': d} for lr,d in [(.05,3),(.1,4),(.2,6)]],
    'gradient_boosting': [{'n_estimators': 200, 'learning_rate': lr, 'max_depth': d, 'subsample': .7} for lr,d in [(.05,2),(.05,3),(.1,3)]],
    'xgboost': [{'n_estimators': 400, 'learning_rate': .05, 'max_depth': d, 'subsample': .8, 'colsample_bytree': .8, 'reg_lambda': 5} for d in [4,6,8]],
    'lightgbm': [{'n_estimators': 400, 'learning_rate': .05, 'num_leaves': n, 'min_child_samples': 50} for n in [15,31,63]],
    'catboost': [{'iterations': 400, 'learning_rate': .05, 'depth': d, 'l2_leaf_reg': 5} for d in [4,6,8]],
}


def estimator(name, params, seed, threads):
    from sklearn.linear_model import Ridge, LinearRegression
    from sklearn.tree import DecisionTreeRegressor
    from sklearn.ensemble import RandomForestRegressor, AdaBoostRegressor, GradientBoostingRegressor
    p=dict(params)
    if name=='ols':return LinearRegression(n_jobs=threads)
    if name=='ridge':return Ridge(**p)
    if name=='tree':return DecisionTreeRegressor(random_state=seed,**p)
    if name=='forest':return RandomForestRegressor(random_state=seed,n_jobs=threads,**p)
    if name=='adaboost':
        base=DecisionTreeRegressor(max_depth=p.pop('depth'),min_samples_leaf=10,random_state=seed)
        return AdaBoostRegressor(estimator=base,random_state=seed,**p)
    if name=='gradient_boosting':return GradientBoostingRegressor(random_state=seed,**p)
    if name=='xgboost':
        from xgboost import XGBRegressor
        return XGBRegressor(tree_method='hist',objective='reg:squarederror',random_state=seed,n_jobs=threads,**p)
    if name=='lightgbm':
        from lightgbm import LGBMRegressor
        return LGBMRegressor(random_state=seed,n_jobs=threads,verbosity=-1,**p)
    if name=='catboost':
        from catboost import CatBoostRegressor
        return CatBoostRegressor(random_seed=seed,thread_count=threads,verbose=False,allow_writing_files=False,**p)
    raise ValueError(name)


def batches(length, size, minimum=1):
    start=0
    while start<length:
        end=min(start+size,length)
        if length-end<minimum:end=length
        yield slice(start,end)
        start=end


def fit_pca(x, fraction, batch_rows):
    scaler=StandardScaler()
    for s in batches(len(x),batch_rows):scaler.partial_fit(x[s])
    keep=np.flatnonzero(scaler.var_>1e-12)
    if not len(keep):raise ValueError('PCA has no varying training columns')
    components=min(len(keep),len(x)-1)
    pca=IncrementalPCA(n_components=components)
    for s in batches(len(x),max(batch_rows,components),components):
        pca.partial_fit(scaler.transform(x[s])[:,keep])
    cumulative=np.cumsum(pca.explained_variance_ratio_)
    k=min(components,int(np.searchsorted(cumulative,fraction)+1))
    return {'scaler':scaler,'keep':keep,'pca':pca,'components':k,
        'variance':pca.explained_variance_ratio_.tolist(),
        'thresholds':{str(f):min(components,int(np.searchsorted(cumulative,f)+1)) for f in [.9,.95,.99]}}


def project(x, projection):
    if projection is None:return x
    z=projection['scaler'].transform(x)[:,projection['keep']]
    return projection['pca'].transform(z)[:,:projection['components']].astype('float32')


def invert(prediction,target):
    if target=='log':
        # Fail visibly rather than hiding an unstable model with clipped prices.
        with np.errstate(over='ignore'):prediction=np.exp(prediction)
    if not np.isfinite(prediction).all():raise ValueError('Model produced nonfinite prices')
    return prediction


def metrics(y,p):
    if len(y)==0 or not np.isfinite(p).all():raise ValueError('Invalid evaluation predictions')
    result={'rows':len(y),'mae_gbp':float(mean_absolute_error(y,p)),
      'rmse_gbp':float(np.sqrt(mean_squared_error(y,p))),'r2':float(r2_score(y,p)),
      'median_ape_percent':float(100*np.median(abs((y-p)/y))),
      'nonpositive_predictions':int(np.sum(p<=0))}
    positive=p>0
    result['log_rmse']=float(np.sqrt(np.mean((np.log(y)-np.log(p))**2))) if positive.all() else None
    return result
