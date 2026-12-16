import sys, json
import pandas as pd, numpy as np, lightgbm as lgb
from common2 import *
F = pd.read_parquet('features2.parquet'); X = feat_cols('full'); res = {}
for o in 'AB':
    for h in H:
        acc = []
        for c in CITIES:
            m = lgb.Booster(model_file=f'models/lgb_{o}_test_{c}_{h}.txt')
            te = F[(F.City == c) & split_masks(F, h, o)[3]]
            sv = m.predict(te[X], pred_contrib=True, num_threads=1)[:, :-1]
            acc.append(pd.DataFrame(np.abs(sv), columns=X).assign(City=c))
        A = pd.concat(acc); imp = A[X].mean()
        grp = {'AQI history': imp[AQI_FEATS].sum(), 'Weather': imp[WX_FEATS].sum(), 'Calendar': imp[CAL_FEATS].sum(), 'Other': imp[OTHER].sum()}
        res[f'{o}|{h}'] = dict(pooled=imp.sort_values(ascending=False).round(3).to_dict(), groups={k: float(v) for k, v in grp.items()},
                              wx_rank={k: int(list(imp.sort_values(ascending=False).index).index(k)) + 1 for k in WX_FEATS})
        print(o, h, list(res[f'{o}|{h}']['pooled'].items())[:8], {k: round(v, 2) for k, v in grp.items()}, flush=True)
json.dump(res, open('shap_global2.json', 'w'), indent=1)
