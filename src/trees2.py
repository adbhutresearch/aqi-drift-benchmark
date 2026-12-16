"""Static tree models (LightGBM, XGBoost) and ridge for both rolling origins; LightGBM also for AQI-only and target-weather bound."""
import sys, time, json, os
import pandas as pd, numpy as np, lightgbm as lgb, xgboost as xgb
from sklearn.linear_model import Ridge
from common2 import *
os.makedirs('models', exist_ok=True)
F = pd.read_parquet('features2.parquet')
LGBP = dict(objective='huber', alpha=30.0, learning_rate=0.05, num_leaves=63, max_depth=8, min_data_in_leaf=50,
            feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=0, verbose=-1, num_threads=1)
XGBP = dict(objective='reg:pseudohubererror', huber_slope=30.0, eta=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=20, tree_method='hist', nthread=1, seed=0)
preds, info = [], {}
def keep(rows, pred, model, h, stage, origin):
    p = F.loc[rows, ['ts', 'City', 'aqi', f'y{h}']].rename(columns={f'y{h}': 'y'}).copy()
    p['pred'] = p.aqi.values + pred; p['model'], p['h'], p['stage'], p['origin'] = model, h, stage, origin; preds.append(p)
for origin in ['A', 'B']:
    for h in H:
        F['tgt'] = F[f'y{h}'] - F.aqi
        tr, va, tv, te = split_masks(F, h, origin)
        # ridge on full features (pooled)
        X = feat_cols('full'); Xr = pd.get_dummies(F[X].assign(city=F.City), columns=['city'], dtype=float); med = Xr[tr].median(); Z = Xr.fillna(med)
        for stage, fm, pm in [('val', tr, va), ('test', tv, te)]:
            r = Ridge(alpha=1.0).fit(Z[fm], F.tgt[fm]); keep(pm, r.predict(Z[pm]), 'Ridge', h, stage, origin)
        for c in CITIES:
            cm = F.City == c; t0 = time.time(); rec = {}
            for kind, name in [('full', 'LightGBM'), ('aqi_only', 'LightGBM-AQIonly'), ('bound', 'LightGBM-bound')]:
                X = feat_cols(kind, h)
                m = lgb.train(LGBP, lgb.Dataset(F.loc[tr & cm, X], F.tgt[tr & cm]), 1000,
                              valid_sets=[lgb.Dataset(F.loc[va & cm, X], F.tgt[va & cm])], callbacks=[lgb.early_stopping(50, verbose=False)])
                bi = m.best_iteration; keep(va & cm, m.predict(F.loc[va & cm, X], num_iteration=bi), name, h, 'val', origin)
                m2 = lgb.train(LGBP, lgb.Dataset(F.loc[tv & cm, X], F.tgt[tv & cm]), bi)
                keep(te & cm, m2.predict(F.loc[te & cm, X]), name, h, 'test', origin)
                if kind == 'full':
                    m1 = lgb.train(LGBP, lgb.Dataset(F.loc[tr & cm, X], F.tgt[tr & cm]), bi)   # val-stage model for adaptation tuning
                    m1.save_model(f'models/lgb_{origin}_val_{c}_{h}.txt'); m2.save_model(f'models/lgb_{origin}_test_{c}_{h}.txt')
                rec[name] = bi
            X = feat_cols('full')
            dtr = xgb.DMatrix(F.loc[tr & cm, X], F.tgt[tr & cm]); dva = xgb.DMatrix(F.loc[va & cm, X], F.tgt[va & cm])
            b = xgb.train(XGBP, dtr, 1000, evals=[(dva, 'va')], early_stopping_rounds=50, verbose_eval=False); bx = b.best_iteration + 1
            keep(va & cm, b.predict(dva, iteration_range=(0, bx)), 'XGBoost', h, 'val', origin)
            b1 = xgb.train(XGBP, dtr, bx); b1.save_model(f'models/xgb_{origin}_val_{c}_{h}.json')
            b2 = xgb.train(XGBP, xgb.DMatrix(F.loc[tv & cm, X], F.tgt[tv & cm]), bx); b2.save_model(f'models/xgb_{origin}_test_{c}_{h}.json')
            keep(te & cm, b2.predict(xgb.DMatrix(F.loc[te & cm, X])), 'XGBoost', h, 'test', origin)
            rec['XGBoost'] = bx; rec['seconds'] = round(time.time() - t0, 1); info[f'{origin}|{c}|{h}'] = rec
            print(origin, h, c, rec, flush=True)
pd.concat(preds).to_parquet('preds_trees2.parquet'); json.dump(info, open('tree_info2.json', 'w'), indent=1)
