"""Streaming evaluation with drift detection and model maintenance (v2: weather features, rolling origins,
validation-tuned adaptation, blend and regime-gated modes)."""
import sys, time, json, glob, itertools
import pandas as pd, numpy as np, lightgbm as lgb, xgboost as xgb
from scipy.optimize import nnls
from scipy.stats import spearmanr
from river import drift
from river.drift import binary
from common2 import *

F = pd.read_parquet('features2.parquet'); X = feat_cols('full')
TI = json.load(open('tree_info2.json'))
LGBP = dict(objective='huber', alpha=30.0, learning_rate=0.05, num_leaves=63, max_depth=8, min_data_in_leaf=50,
            feature_fraction=0.8, bagging_fraction=0.8, bagging_freq=1, seed=0, verbose=-1, num_threads=1)
XGBP = dict(objective='reg:pseudohubererror', huber_slope=30.0, eta=0.05, max_depth=8, subsample=0.8, colsample_bytree=0.8,
            min_child_weight=20, tree_method='hist', nthread=1, seed=0)

def convex_weights(Y, Pm):
    w, _ = nnls(Pm, Y); s = w.sum()
    return w / s if s > 0 else np.ones(Pm.shape[1]) / Pm.shape[1]

def make_detectors(kind):
    D = {}
    if kind in ('ADWIN', 'ADWIN+KSWIN'): D['adwin'] = drift.ADWIN(delta=0.002)
    if kind in ('KSWIN', 'ADWIN+KSWIN'): D['kswin'] = drift.KSWIN(alpha=0.001, window_size=336, stat_size=168, seed=0)
    if kind == 'PageHinkley': D['ph'] = drift.PageHinkley(min_instances=48, delta=0.05, threshold=50.0, mode='up')
    if kind == 'DDM': D['ddm'] = binary.DDM()
    if kind == 'EDDM': D['eddm'] = binary.EDDM()
    return D

def load_rnn(origin, seed):
    P = []
    for f in glob.glob(f'preds_*_{origin}_s{seed}_*.parquet'): P.append(pd.read_parquet(f))
    return pd.concat(P) if P else pd.DataFrame()

def run(origin, stage, c, h, strategy, detector='ADWIN+KSWIN', rounds=50, window=30, mode='replace', seed=0, PT=None, PR=None):
    """stage='val': stream over the validation year with val-stage trees, equal weights (used only for tuning).
       stage='test': stream over the test year with test-stage trees + recurrent members and validation-fitted weights."""
    tr_end, va_end, te_end = ORIGINS[origin]
    start, end = (tr_end, va_end) if stage == 'val' else (va_end, te_end)
    hist_end = tr_end if stage == 'val' else va_end
    F_c = F[F.City == c].copy(); F_c['tgt'] = F_c[f'y{h}'] - F_c.aqi
    known = F_c.aqi.notna() & F_c[f'y{h}'].notna()
    te = F_c[known & (F_c.ts > start) & (F_c.ts + pd.Timedelta(hours=h) <= end)].sort_values('ts').reset_index(drop=True)
    ts = te.ts.values; n = len(te); Y = te[f'y{h}'].values
    lm0 = lgb.Booster(model_file=f'models/lgb_{origin}_{stage}_{c}_{h}.txt'); xm0 = xgb.Booster(); xm0.load_model(f'models/xgb_{origin}_{stage}_{c}_{h}.json')
    lm, xm = lm0, xm0
    if stage == 'test':
        RNN = sorted(set(PR.model)) if PR is not None and len(PR) else []
        MEM = ['LightGBM', 'XGBoost'] + RNN
        rnn_te = {m: PR[(PR.model == m) & (PR.h == h) & (PR.stage == 'test') & (PR.City == c)].set_index('ts').pred.reindex(te.ts).values for m in RNN}
        v = pd.concat([PT[(PT.h == h) & (PT.stage == 'val') & (PT.City == c) & PT.model.isin(['LightGBM', 'XGBoost'])],
                       PR[(PR.h == h) & (PR.stage == 'val') & (PR.City == c)]]).pivot_table(index='ts', columns='model', values='pred')
        yv = PT[(PT.h == h) & (PT.stage == 'val') & (PT.City == c) & (PT.model == 'LightGBM')].set_index('ts').y.reindex(v.index)
        vv = v[MEM].dropna(); w = convex_weights(yv.loc[vv.index].values, vv.values)
        ev = np.abs(vv.values @ w - yv.loc[vv.index].values)
    else:
        RNN, MEM = [], ['LightGBM', 'XGBoost']; w = np.array([0.5, 0.5])
        # error scale from the last training year (val-stage models were not validated on it -> use in-sample proxy)
        ref = F_c[known & (F_c.ts > tr_end - pd.Timedelta(days=365)) & (F_c.ts + pd.Timedelta(hours=h) <= tr_end)]
        ev = np.abs(0.5 * (lm0.predict(ref[X]) + xm0.predict(xgb.DMatrix(ref[X]))) + ref.aqi.values - ref[f'y{h}'].values)
    w0 = w.copy(); scale = ev.mean(); q90 = np.quantile(ev, 0.9)
    thr = np.nanquantile(F_c.loc[F_c.ts <= hist_end, 'aqi'], 0.9)          # high-pollution regime threshold (city-specific)
    high = (te.rmean24.values >= thr)
    M0 = np.full((n, len(MEM)), np.nan)                                    # static member predictions
    M0[:, 0] = te.aqi.values + lm0.predict(te[X]); M0[:, 1] = te.aqi.values + xm0.predict(xgb.DMatrix(te[X]))
    for j, m in enumerate(RNN): M0[:, 2 + j] = rnn_te[m]
    M = M0.copy()                                                          # members actually used
    events, cost, shap_rho = [], 0.0, []
    def combine(lo):
        A = M[lo:].copy()
        if mode == 'blend': A[:, :2] = 0.5 * M[lo:, :2] + 0.5 * M0[lo:, :2]
        elif mode == 'regime': A[:, :2] = np.where(high[lo:, None], M[lo:, :2], M0[lo:, :2])
        return A
    def tree_pred(lo):
        M[lo:, 0] = te.aqi.values[lo:] + lm.predict(te.loc[lo:, X]); M[lo:, 1] = te.aqi.values[lo:] + xm.predict(xgb.DMatrix(te.loc[lo:, X]))
    def reweight(T):
        nonlocal w
        if stage == 'val': return
        m = ((te.ts + pd.Timedelta(hours=h) <= T) & (te.ts > T - pd.Timedelta(days=30))).values & ~np.isnan(M).any(1)
        if m.sum() >= 72: w = convex_weights(Y[m], combine(0)[m])
    def full_retrain(T):
        nonlocal lm, xm, cost
        t0 = time.time(); m = known & (F_c.ts + pd.Timedelta(hours=h) <= T)
        it = TI[f'{origin}|{c}|{h}']
        lm = lgb.train(LGBP, lgb.Dataset(F_c.loc[m, X], F_c.tgt[m]), it['LightGBM'])
        xm = xgb.train(XGBP, xgb.DMatrix(F_c.loc[m, X], F_c.tgt[m]), it['XGBoost'])
        cost += time.time() - t0
    def selective_retrain(T):
        nonlocal lm, xm, cost
        t0 = time.time(); m = known & (F_c.ts + pd.Timedelta(hours=h) <= T) & (F_c.ts > T - pd.Timedelta(days=window))
        if m.sum() < 72: return
        lm = lgb.train(LGBP, lgb.Dataset(F_c.loc[m, X], F_c.tgt[m]), rounds, init_model=lm, keep_training_booster=True)
        xm = xgb.train(XGBP, xgb.DMatrix(F_c.loc[m, X], F_c.tgt[m]), rounds, xgb_model=xm)
        cost += time.time() - t0
    ens = combine(0) @ w
    if strategy == 'periodic':
        starts = [s for s in pd.date_range(pd.Timestamp(start) + pd.Timedelta(hours=1), end, freq='MS') if s > pd.Timestamp(start) + pd.Timedelta(days=1)]
        for s in starts:
            i = int(np.searchsorted(ts, np.datetime64(s)))
            if i >= n: break
            full_retrain(s); reweight(s); tree_pred(i); ens[i:] = combine(i) @ w; events.append(str(s))
    elif strategy in ('drift_selective', 'drift_full'):
        D = make_detectors(detector); feed = 0; cool_until = np.datetime64('NaT', 'ns'); i = 0
        R24 = te.rmean24.values; HH = np.timedelta64(h, 'h')
        while i < n:
            t = ts[i]
            if not np.isnat(cool_until) and t < cool_until:
                while feed < n and ts[feed] + HH <= t: feed += 1
                i += 1; continue
            fired = False
            while feed < n and ts[feed] + HH <= t:
                e = abs(ens[feed] - Y[feed])
                for k, d in D.items():
                    if k == 'kswin': continue
                    d.update((e > q90) if k in ('ddm', 'eddm') else min(e / scale, 10.0)); fired |= d.drift_detected
                feed += 1
            if 'kswin' in D and not np.isnan(R24[i]):
                D['kswin'].update(float(R24[i])); fired |= D['kswin'].drift_detected
            if fired:
                T = pd.Timestamp(t); old = lm
                (selective_retrain if strategy == 'drift_selective' else full_retrain)(T)
                nxt = te.loc[i + 1:].loc[lambda q: q.ts <= T + pd.Timedelta(days=7), X]
                if len(nxt) >= 24 and stage == 'test':
                    a = np.abs(old.predict(nxt, pred_contrib=True)[:, :-1]).mean(0); b = np.abs(lm.predict(nxt, pred_contrib=True)[:, :-1]).mean(0)
                    shap_rho.append(float(spearmanr(a, b)[0]))
                reweight(T); tree_pred(i + 1); ens[i + 1:] = combine(i + 1) @ w
                events.append(str(T)); D = make_detectors(detector); cool_until = t + np.timedelta64(48, 'h')
            i += 1
    out = te[['ts', 'City', 'aqi']].copy(); out['y'] = Y; out['pred'] = ens
    for k, v in dict(origin=origin, stage=stage, h=h, strategy=strategy, detector=detector if strategy.startswith('drift') else '-',
                     rounds=rounds, window=window, mode=mode, seed=seed).items(): out[k] = v
    for j, m in enumerate(MEM): out['m_' + m] = combine(0)[:, j] if j < 2 else M[:, j]
    return out, dict(origin=origin, stage=stage, city=c, h=h, strategy=strategy, detector=detector, rounds=rounds, window=window, mode=mode,
                     seed=seed, n_events=len(events), events=events, cost_s=round(cost, 2), shap_rho=shap_rho, thr=float(thr),
                     share_high=float(high.mean()), w0=dict(zip(MEM, np.round(w0, 3).tolist())))

def run_plan(tag, plan, origin, stage, seed=0, cities=CITIES, hs=H):
    PT = pd.read_parquet('preds_trees2.parquet'); PT = PT[PT.origin == origin]
    PR = load_rnn(origin, seed) if stage == 'test' else None
    outs, logs = [], []
    for h in hs:
        for c in cities:
            for kw in plan:
                t0 = time.time(); o, info = run(origin, stage, c, h, seed=seed, PT=PT, PR=PR, **kw)
                info['wall_s'] = round(time.time() - t0, 1); outs.append(o); logs.append(info)
                print(tag, origin, stage, h, c, kw, info['n_events'], info['cost_s'], info['wall_s'], flush=True)
    pd.concat(outs).to_parquet(f'stream2_{tag}.parquet'); json.dump(logs, open(f'stream2_{tag}.json', 'w'), indent=1, default=str)

if __name__ == '__main__':
    job = sys.argv[1]
    if job == 'tune':            # validation-year tuning of the adaptation step (trees only)
        origin = sys.argv[2]
        plan = [dict(strategy='static')] + [dict(strategy='drift_selective', rounds=r, window=wd, mode=md)
                for r, wd, md in itertools.product([10, 50], [14, 90], ['replace', 'blend', 'regime'])] + \
               [dict(strategy='drift_selective', rounds=50, window=30, mode='replace')]
        run_plan(f'tune_{origin}', plan, origin, 'val', hs=[24, 72])
    elif job == 'test':
        origin, seed = sys.argv[2], int(sys.argv[3]); tuned = json.loads(sys.argv[4]); full = len(sys.argv) > 5 and sys.argv[5] == 'full'
        plan = [dict(strategy='static'), dict(strategy='periodic'), dict(strategy='drift_selective', rounds=50, window=30, mode='replace'),
                dict(strategy='drift_selective', **tuned)]
        if full:
            plan += [dict(strategy='drift_full')] + [dict(strategy='drift_selective', detector=d, **tuned) for d in ['ADWIN', 'KSWIN', 'PageHinkley', 'DDM', 'EDDM']]
        import os
        sub = os.environ.get('CITY_SUB'); cs = sub.split(',') if sub else CITIES
        run_plan(f'test_{origin}_s{seed}' + ('_full' if full else '') + (f'_part{os.environ.get("PART")}' if sub else ''), plan, origin, 'test', seed=seed, cities=cs)
    elif job == 'extra':         # detector comparison and full retraining at the 24-hour horizon
        origin, seed = sys.argv[2], int(sys.argv[3]); tuned = json.loads(sys.argv[4])
        plan = [dict(strategy='drift_full')] + [dict(strategy='drift_selective', detector=d, **tuned) for d in ['ADWIN', 'KSWIN', 'PageHinkley', 'DDM', 'EDDM']]
        run_plan(f'extra_{origin}_s{seed}', plan, origin, 'test', seed=seed, hs=[24])
