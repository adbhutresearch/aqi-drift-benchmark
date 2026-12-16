import sys, json
import pandas as pd, numpy as np, lightgbm as lgb
from common2 import *
F = pd.read_parquet('features2.parquet')
P = dict(objective='huber', alpha=30.0, learning_rate=0.05, num_leaves=63, max_depth=8, min_data_in_leaf=50,
         feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=0, verbose=-1, num_threads=1)
full = feat_cols('full')
sets = {'all features': full, 'no weather': feat_cols('aqi_only'),
        'no boundary-layer and ventilation': [x for x in full if x not in ('blh', 'blh_min24', 'vent', 'vent24')],
        'no rain and humidity': [x for x in full if x not in ('rain1', 'rain24', 'rh', 'dewdep', 'cloud')],
        'no wind': [x for x in full if x not in ('wind', 'wind6', 'wdsin', 'wdcos')],
        'no lag/rolling features': [x for x in full if x not in AQI_FEATS[1:]],
        'no calendar features': [x for x in full if x not in CAL_FEATS]}
out = {}
for h in H:
    F['tgt'] = F[f'y{h}'] - F.aqi; tr, va, tv, te = split_masks(F, h, 'B')
    for name, cols in sets.items():
        ys, ps = [], []
        for c in CITIES:
            cm = F.City == c
            m = lgb.train(P, lgb.Dataset(F.loc[tr & cm, cols], F.tgt[tr & cm]), 1000, valid_sets=[lgb.Dataset(F.loc[va & cm, cols], F.tgt[va & cm])],
                          callbacks=[lgb.early_stopping(50, verbose=False)])
            m2 = lgb.train(P, lgb.Dataset(F.loc[tv & cm, cols], F.tgt[tv & cm]), m.best_iteration)
            ys.append(F.loc[te & cm, f'y{h}'].values); ps.append(F.loc[te & cm, 'aqi'].values + m2.predict(F.loc[te & cm, cols]))
        out[f'{h}|{name}'] = {k: float(v) for k, v in metrics(np.concatenate(ys), np.concatenate(ps)).items()}
        print(h, name, {k: round(v, 3) for k, v in out[f'{h}|{name}'].items()}, flush=True)
json.dump(out, open('ablation2.json', 'w'), indent=1)
