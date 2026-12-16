import sys, json, glob
import pandas as pd, numpy as np, statsmodels.api as sm
from common2 import *
from config import CPCB_CSV

R = {}
city = pd.read_parquet('city_hourly.parquet'); R['prep'] = json.load(open('prep_info.json'))
st_ = pd.read_csv(CPCB_CSV, usecols=['City', 'Station Name'])
nst = st_[st_.City.isin(CITIES)].groupby('City')['Station Name'].nunique()
R['dataset'] = [dict(City=c, Stations=int(nst[c]), Start=str(city[city.City == c].ts.min().date()), Valid=round(100 * city[city.City == c].AQI.notna().mean(), 1),
                     MeanAQI=round(city[city.City == c].AQI.mean(), 1), Mean2022=round(city[(city.City == c) & (city.ts.dt.year == 2022)].AQI.mean(), 1),
                     Mean2023=round(city[(city.City == c) & (city.ts.dt.year == 2023)].AQI.mean(), 1), Share300=round(100 * (city[city.City == c].AQI > 300).mean(), 1)) for c in CITIES]
def m_of(y, p, base=None): return {k: float(v) for k, v in metrics(np.asarray(y), np.asarray(p), None if base is None else np.asarray(base)).items()}
def dm_test(y, p1, p2, ts, lag=7):
    d = pd.Series(np.abs(p1 - y) - np.abs(p2 - y), index=pd.to_datetime(ts)).groupby(lambda x: x.date()).mean()
    r = sm.OLS(d.values, np.ones((len(d), 1))).fit(cov_type='HAC', cov_kwds={'maxlags': lag})
    return dict(t=float(r.tvalues[0]), p=float(r.pvalues[0]), days=int(len(d)))
TUNED = json.load(open('tuned.json'))
sel = lambda s, o: (s.strategy == 'drift_selective') & (s.detector == 'ADWIN+KSWIN') & (s.rounds == TUNED[o]['rounds']) & (s.window == TUNED[o]['window']) & (s['mode'] == TUNED[o]['mode'])
dflt = lambda s: (s.strategy == 'drift_selective') & (s.detector == 'ADWIN+KSWIN') & (s.rounds == 50) & (s.window == 30) & (s['mode'] == 'replace')
PT = pd.read_parquet('preds_trees2.parquet'); PT = PT[PT.stage == 'test']
SF = lambda o: f'stream2_test_{o}_s0.parquet'
def load_S(o):
    S = pd.read_parquet(SF(o)); L = json.load(open(SF(o).replace('.parquet', '.json')))
    if o == 'B':
        S = pd.concat([S, pd.read_parquet('stream2_extra_B_s0.parquet')]); L += json.load(open('stream2_extra_B_s0.json'))
    return S, L

# ---- tuning summary ----
tune = {}
for o in 'AB':
    T = pd.read_parquet(f'stream2_tune_{o}.parquet')
    g = T.assign(ae=(T.pred - T.y).abs()).groupby(['strategy', 'rounds', 'window', 'mode']).ae.mean().reset_index()
    st = g[g.strategy == 'static'].ae.iloc[0]
    g['rel'] = g.ae / st - 1
    tune[o] = dict(static=float(st), grid=g[g.strategy != 'static'].sort_values('ae').to_dict('records'))
R['tuning'] = tune; R['tuned'] = TUNED

# ---- overall per origin ----
overall, robust = {}, {}
for o in 'AB':
    S, _ = load_S(o)
    overall[o] = {}
    for h in H:
        s = S[S.h == h]; b = s[s.strategy == 'static']; y, a = b.y.values, b.aqi.values
        rows = {'Persistence': m_of(y, a, a)}
        if h == 1:
            Fh = pd.read_parquet('features2.parquet', columns=['City', 'ts', 'aqi']); Fh['ts'] = Fh.ts + pd.Timedelta(hours=23)
            sn = Fh.set_index(Fh.City + '|' + Fh.ts.astype(str)).aqi.reindex(b.City + '|' + b.ts.astype(str)).values; ok = ~np.isnan(sn)
            rows['Seasonal naive'] = m_of(y[ok], sn[ok], a[ok])
        pt = PT[(PT.origin == o) & (PT.h == h)]
        key = b.City + '|' + b.ts.astype(str)
        for m in ['Ridge', 'LightGBM-AQIonly', 'LightGBM-bound']:
            q = pt[pt.model == m]; rows[m] = m_of(y, q.set_index(q.City + '|' + q.ts.astype(str)).pred.reindex(key).values, a)
        for m in [c[2:] for c in b.columns if c.startswith('m_')]: rows[m] = m_of(y, b['m_' + m].values, a)
        rows['Static ensemble'] = m_of(y, b.pred.values, a)
        rows['Static ensemble']['DM_vs_persistence'] = dm_test(y, b.pred.values, a, b.ts.values)
        rows['Static ensemble']['DM_vs_LightGBM'] = dm_test(y, b.pred.values, b['m_LightGBM'].values, b.ts.values)
        q = pt[pt.model == 'LightGBM-AQIonly']; aq = q.set_index(q.City + '|' + q.ts.astype(str)).pred.reindex(key).values
        rows['LightGBM']['DM_vs_AQIonly'] = dm_test(y, b['m_LightGBM'].values, aq, b.ts.values)
        for lab, cond in [('Monthly retraining', s.strategy == 'periodic'), ('Drift-triggered full retraining', s.strategy == 'drift_full'),
                          ('Drift-triggered selective (default)', dflt(s)), ('Drift-triggered selective (tuned)', sel(s, o))]:
            q = s[cond]
            if len(q) == 0: continue
            assert (q.ts.values == b.ts.values).all(), lab
            rows[lab] = m_of(y, q.pred.values, a); rows[lab]['DM_vs_static'] = dm_test(y, q.pred.values, b.pred.values, b.ts.values)
        rows['_n'] = int(len(b)); overall[o][h] = rows
R['overall'] = overall

# ---- seeds (origin B) ----
seeds = {}
for f in sorted(glob.glob('preds_*_B_s*_*.parquet')):
    q = pd.read_parquet(f); q = q[q.stage == 'test']
    for (m, h, sd), g in q.groupby(['model', 'h', 'seed']): seeds.setdefault(f'{m}|{h}', {})[int(sd)] = m_of(g.y, g.pred, g.aqi)
for f in sorted(glob.glob('stream2_test_B_s*.parquet')):
    q = pd.read_parquet(f); sd = int(q.seed.iloc[0])
    for h in H:
        s = q[q.h == h]; b = s[s.strategy == 'static']
        for lab, cond in [('static', s.strategy == 'static'), ('periodic', s.strategy == 'periodic'), ('tuned', sel(s, 'B')), ('default', dflt(s))]:
            g = s[cond]; seeds.setdefault(f'{lab}|{h}', {})[sd] = m_of(g.y, g.pred, g.aqi)
            if lab in ('tuned', 'default'): robust[f'{lab}|{sd}|{h}'] = dm_test(g.y.values, g.pred.values, b.pred.values, b.ts.values)
R['seeds'] = {k: {'n': len(v), **{m: dict(mean=float(np.mean([x[m] for x in v.values()])), sd=float(np.std([x[m] for x in v.values()], ddof=1)) if len(v) > 1 else None)
                                  for m in ['MAE', 'RMSE', 'R2']}} for k, v in seeds.items()}
R['robust'] = robust

# ---- detectors / costs / shap rho / episodes / city ----
EVENTS = {'A': {'Holi': ('2022-03-18', CITIES), 'Monsoon onset (Delhi)': ('2022-06-30', ['Delhi']), 'Monsoon onset (Mumbai)': ('2022-06-11', ['Mumbai']),
                'Burning season start (Delhi)': ('2022-10-15', ['Delhi']), 'Diwali': ('2022-10-24', CITIES)},
          'B': {'Holi': ('2023-03-08', CITIES), 'Monsoon onset (Delhi, Mumbai)': ('2023-06-25', ['Delhi', 'Mumbai']),
                'Burning season start (Delhi)': ('2023-10-15', ['Delhi']), 'Diwali': ('2023-11-12', CITIES)}}
det, cost, rho, ep, cw = {}, {}, {}, {}, {}
for o in 'AB':
    S, L = load_S(o)
    tu = TUNED[o]
    for h in H:
        s = S[S.h == h]; st_mae = overall[o][h]['Static ensemble']['MAE']
        for d in (['ADWIN+KSWIN', 'ADWIN', 'KSWIN', 'PageHinkley', 'DDM', 'EDDM'] if o == 'B' else ['ADWIN+KSWIN']):
            f = lambda x: x['strategy'] == 'drift_selective' and x['detector'] == d and x['rounds'] == tu['rounds'] and x['window'] == tu['window'] and x['mode'] == tu['mode']
            q = s[(s.strategy == 'drift_selective') & (s.detector == d) & (s.rounds == tu['rounds']) & (s.window == tu['window']) & (s['mode'] == tu['mode'])]
            lg = [x for x in L if x['h'] == h and f(x)]
            if len(q) == 0 or not lg: continue
            ev = [(x['city'], pd.Timestamp(e)) for x in lg for e in x['events']]
            hits, lags, tot = 0, [], 0
            for name, (day, cs) in EVENTS[o].items():
                day = pd.Timestamp(day)
                for c in cs:
                    tot += 1; cand = [t for (cc, t) in ev if cc == c and day - pd.Timedelta(days=1) <= t <= day + pd.Timedelta(days=3)]
                    if cand: hits += 1; lags.append((min(cand) - day).total_seconds() / 3600)
            near = sum(any(pd.Timestamp(dy) - pd.Timedelta(days=1) <= t <= pd.Timestamp(dy) + pd.Timedelta(days=3) for (dy, cs) in EVENTS[o].values() if c in cs) for (c, t) in ev)
            mm = m_of(q.y, q.pred)
            det[f'{o}|{h}|{d}'] = dict(n_events=len(ev), per_city_month=len(ev) / 72, event_hits=hits, event_total=tot, mean_lag_h=float(np.mean(lags)) if lags else None,
                                      share_near=near / max(1, len(ev)), MAE=mm['MAE'], dMAE=mm['MAE'] / st_mae - 1)
        for lab, f in [('periodic', lambda x: x['strategy'] == 'periodic'), ('drift_full', lambda x: x['strategy'] == 'drift_full'),
                       ('default', lambda x: x['strategy'] == 'drift_selective' and x['detector'] == 'ADWIN+KSWIN' and x['rounds'] == 50 and x['window'] == 30 and x['mode'] == 'replace'),
                       ('tuned', lambda x: x['strategy'] == 'drift_selective' and x['detector'] == 'ADWIN+KSWIN' and x['rounds'] == tu['rounds'] and x['window'] == tu['window'] and x['mode'] == tu['mode'])]:
            lg = [x for x in L if x['h'] == h and f(x)]
            if not lg: continue
            n_ev = sum(x['n_events'] for x in lg); secs = sum(x['cost_s'] for x in lg)
            cost[f'{o}|{h}|{lab}'] = dict(retrains=n_ev, seconds=secs, per=secs / max(1, n_ev))
            v = [r for x in lg for r in x['shap_rho'] if r == r]
            if lab in ('drift_full', 'default', 'tuned'):
                rho[f'{o}|{h}|{lab}'] = dict(n=len(v), mean=float(np.mean(v)) if v else None, min=float(np.min(v)) if v else None, below09=float(np.mean(np.array(v) < 0.9)) if v else None)
        dw = {'A': ('2022-10-21', '2022-10-27 23:00'), 'B': ('2023-11-09', '2023-11-15 23:00')}[o]
        yr = {'A': '2022', 'B': '2023'}[o]
        for lab, cond in [('Delhi burning season', lambda q: (q.City == 'Delhi') & (q.ts >= f'{yr}-10-15') & (q.ts <= f'{yr}-11-30 23:00')),
                          ('Diwali week, all cities', lambda q: (q.ts >= dw[0]) & (q.ts <= dw[1])),
                          ('Winter (Dec-Feb), all cities', lambda q: q.ts.dt.month.isin([12, 1, 2])),
                          ('Monsoon (Jun-Sep), all cities', lambda q: q.ts.dt.month.isin([6, 7, 8, 9]))]:
            out = {}
            for name, c2 in [('persistence', s.strategy == 'static'), ('static', s.strategy == 'static'), ('periodic', s.strategy == 'periodic'), ('tuned', sel(s, o)), ('default', dflt(s))]:
                q = s[c2]; q = q[cond(q)]
                out[name] = m_of(q.y, q.aqi if name == 'persistence' else q.pred)
                if name in ('tuned', 'periodic'):
                    b = s[s.strategy == 'static']; b = b[cond(b)]
                    out[name]['DM_vs_static'] = dm_test(q.y.values, q.pred.values, b.pred.values, q.ts.values, lag=3)
            out['n'] = int(len(q)); ep[f'{o}|{h}|{lab}'] = out
        for c in CITIES:
            b = s[(s.strategy == 'static') & (s.City == c)]; t = s[sel(s, o) & (s.City == c)]; p = s[(s.strategy == 'periodic') & (s.City == c)]
            w0 = next(x['w0'] for x in L if x['h'] == h and x['city'] == c and x['strategy'] == 'static')
            cw[f'{o}|{h}|{c}'] = dict(persistence=m_of(b.y, b.aqi), static=m_of(b.y, b.pred), periodic=m_of(p.y, p.pred), tuned=m_of(t.y, t.pred), weights=w0,
                                     thr=next(x['thr'] for x in L if x['h'] == h and x['city'] == c and x['strategy'] == 'static'), n=int(len(b)))
R.update(detectors=det, cost=cost, shap_rho=rho, episodes=ep, citywise=cw)
R['shap_global'] = json.load(open('shap_global2.json'))
R['ablation'] = json.load(open('ablation2.json'))
R['tree_info'] = json.load(open('tree_info2.json'))
R['rnn_info'] = {f: json.load(open(f)) for f in glob.glob('rnn_*.json')}
json.dump(R, open('results2.json', 'w'), indent=1, default=float)
for o in 'AB':
    for h in H:
        print(o, h, {k: (round(v['MAE'], 2), round(v['R2'], 3), round(v.get('DM_vs_static', {}).get('t', 0), 2)) for k, v in overall[o][h].items() if k != '_n'})
