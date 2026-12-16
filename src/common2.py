"""Version 2: AQI + ERA5 weather features, rolling-origin splits."""
import pandas as pd, numpy as np
CITIES = ['Delhi', 'Mumbai', 'Bengaluru', 'Kolkata', 'Hyderabad', 'Chennai']
H = [1, 24, 72]
DIWALI = ['2017-10-19', '2018-11-07', '2019-10-27', '2020-11-14', '2021-11-04', '2022-10-24', '2023-11-12']
HOLI = ['2017-03-13', '2018-03-02', '2019-03-21', '2020-03-10', '2021-03-29', '2022-03-18', '2023-03-08']
BHOGI = ['2017-01-13', '2018-01-13', '2019-01-14', '2020-01-14', '2021-01-13', '2022-01-13', '2023-01-14']
LAGS = [1, 2, 3, 6, 12, 24, 48, 72, 168]
# rolling origins: (train_end, val_end, test_end)
ORIGINS = {'A': ('2020-12-31 23:00', '2021-12-31 23:00', '2022-12-31 23:00'),
           'B': ('2021-12-31 23:00', '2022-12-31 23:00', '2023-12-31 23:00')}
ORIGINS = {k: tuple(pd.Timestamp(x) for x in v) for k, v in ORIGINS.items()}
WX = ['temperature_2m', 'relative_humidity_2m', 'dew_point_2m', 'precipitation', 'surface_pressure', 'cloud_cover',
      'wind_speed_10m', 'wind_direction_10m', 'shortwave_radiation', 'boundary_layer_height']

def day_flags(ts):
    dd = ts.normalize(); fest = np.zeros(len(ts), bool)
    for lst, lo, hi in [(DIWALI, -2, 2), (HOLI, -1, 1), (BHOGI, 0, 0)]:
        for x in lst:
            x = pd.Timestamp(x); fest |= (dd >= x + pd.Timedelta(days=lo)) & (dd <= x + pd.Timedelta(days=hi))
    return fest

def weather_block(w):
    """Issue-time weather features from hourly ERA5 (all known at time t)."""
    f = pd.DataFrame(index=w.index)
    ws = w.wind_speed_10m / 3.6                                   # m/s
    f['temp'] = w.temperature_2m; f['rh'] = w.relative_humidity_2m; f['dewdep'] = w.temperature_2m - w.dew_point_2m
    f['rain1'] = w.precipitation; f['rain24'] = w.precipitation.rolling(24, min_periods=1).sum()
    f['pres'] = w.surface_pressure; f['dpres24'] = w.surface_pressure - w.surface_pressure.shift(24)
    f['cloud'] = w.cloud_cover; f['wind'] = ws; f['wind6'] = ws.rolling(6, min_periods=1).mean()
    f['wdsin'], f['wdcos'] = np.sin(np.deg2rad(w.wind_direction_10m)), np.cos(np.deg2rad(w.wind_direction_10m))
    f['rad'] = w.shortwave_radiation
    f['blh'] = w.boundary_layer_height; f['blh_min24'] = w.boundary_layer_height.rolling(24, min_periods=1).min()
    vc = w.boundary_layer_height * ws
    f['vent'] = vc; f['vent24'] = vc.rolling(24, min_periods=1).mean()
    f['dtemp24'] = w.temperature_2m - w.temperature_2m.shift(24)
    return f

def target_weather_block(w, h):
    """Observed weather at the target time t+h (upper bound only; NOT known at issue time)."""
    ws = w.wind_speed_10m / 3.6
    f = pd.DataFrame(index=w.index)
    f['T_blh'] = w.boundary_layer_height.shift(-h); f['T_wind'] = ws.shift(-h)
    f['T_rain24'] = w.precipitation.rolling(24, min_periods=1).sum().shift(-h)
    f['T_vent'] = (w.boundary_layer_height * ws).shift(-h); f['T_temp'] = w.temperature_2m.shift(-h)
    f['T_rh'] = w.relative_humidity_2m.shift(-h)
    return f

def features(city_df, wx):
    rows = []
    for ci, c in enumerate(CITIES):
        g = city_df[city_df.City == c].set_index('ts').sort_index(); y = g.AQI
        w = wx[wx.city == c].set_index('time').sort_index().reindex(g.index)
        f = pd.DataFrame(index=g.index); f['aqi'] = y
        for l in LAGS: f[f'lag{l}'] = y.shift(l)
        for k in [6, 24, 168]: f[f'rmean{k}'] = y.rolling(k, min_periods=max(2, k // 2)).mean()
        f['rstd24'] = y.rolling(24, min_periods=12).std(); f['rmax24'] = y.rolling(24, min_periods=12).max(); f['rmin24'] = y.rolling(24, min_periods=12).min()
        f['d1'] = y - y.shift(1); f['d24'] = y - y.shift(24)
        hr, doy = f.index.hour, f.index.dayofyear
        f['hsin'], f['hcos'] = np.sin(2 * np.pi * hr / 24), np.cos(2 * np.pi * hr / 24)
        f['dsin'], f['dcos'] = np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)
        f['dow'] = f.index.dayofweek; f['festival'] = day_flags(f.index).astype(int)
        m, dd = f.index.month, f.index.day
        f['burn'] = (((m == 10) & (dd >= 15)) | (m == 11)).astype(int) * int(c == 'Delhi')
        f['monsoon'] = m.isin([6, 7, 8, 9]).astype(int); f['n_st'] = g.n_st; f['city'] = ci
        f = f.join(weather_block(w))
        for h in H:
            f[f'y{h}'] = y.shift(-h)
            tw = target_weather_block(w, h); tw.columns = [f'{x}_h{h}' for x in tw.columns]; f = f.join(tw)
        f['City'] = c; rows.append(f.reset_index())
    return pd.concat(rows, ignore_index=True)

AQI_FEATS = ['aqi'] + [f'lag{l}' for l in LAGS] + ['rmean6', 'rmean24', 'rmean168', 'rstd24', 'rmax24', 'rmin24', 'd1', 'd24']
CAL_FEATS = ['hsin', 'hcos', 'dsin', 'dcos', 'dow', 'festival', 'burn', 'monsoon']
OTHER = ['n_st', 'city']
WX_FEATS = ['temp', 'rh', 'dewdep', 'rain1', 'rain24', 'pres', 'dpres24', 'cloud', 'wind', 'wind6', 'wdsin', 'wdcos', 'rad', 'blh', 'blh_min24', 'vent', 'vent24', 'dtemp24']
def feat_cols(kind='full', h=None):
    base = AQI_FEATS + CAL_FEATS + OTHER
    if kind == 'aqi_only': return base
    if kind == 'full': return base + WX_FEATS
    if kind == 'bound': return base + WX_FEATS + [f'{x}_h{h}' for x in ['T_blh', 'T_wind', 'T_rain24', 'T_vent', 'T_temp', 'T_rh']]
    raise ValueError(kind)

def split_masks(F, h, origin):
    tr_end, va_end, te_end = ORIGINS[origin]
    ok = F.aqi.notna() & F[f'y{h}'].notna()
    tgt_t = F.ts + pd.Timedelta(hours=h)
    tr = ok & (tgt_t <= tr_end)
    va = ok & (F.ts > tr_end) & (tgt_t <= va_end)
    tv = ok & (tgt_t <= va_end)
    te = ok & (F.ts > va_end) & (tgt_t <= te_end)
    return tr, va, tv, te

def metrics(y, p, base=None):
    e = p - y
    out = dict(MAE=np.mean(np.abs(e)), RMSE=np.sqrt(np.mean(e ** 2)), MAPE=100 * np.mean(np.abs(e) / y),
               R2=1 - np.sum(e ** 2) / np.sum((y - y.mean()) ** 2))
    if base is not None: out['Skill'] = 1 - np.mean(e ** 2) / np.mean((base - y) ** 2)
    return out
