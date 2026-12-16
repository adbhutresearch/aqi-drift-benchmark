import pandas as pd, numpy as np
from config import CPCB_CSV
d = pd.read_csv(CPCB_CSV)
cities = ['Delhi','Mumbai','Bengaluru','Kolkata','Hyderabad','Chennai']
s = d[d.City.isin(cities)]
hrs = [c for c in d.columns if c.endswith(':00:00')]
L = s.melt(id_vars=['City','Station Name','Date'], value_vars=hrs, var_name='h', value_name='AQI')
L['ts'] = pd.to_datetime(L.Date + ' ' + L.h)
raw_n = L.AQI.notna().sum()
L.loc[(L.AQI < 1) | (L.AQI > 500), 'AQI'] = np.nan          # outside CPCB AQI scale
rng_n = raw_n - L.AQI.notna().sum()
# frozen feed: same value for >= 24 consecutive valid hours at a station
L = L.sort_values(['Station Name','ts'])
def frozen(g):
    v = g.AQI.values; run = np.zeros(len(v), int)
    grp = (pd.Series(v).ne(pd.Series(v).shift())).cumsum().values
    cnt = pd.Series(grp).map(pd.Series(grp).value_counts()).values
    return pd.Series((cnt >= 24) & ~np.isnan(v), index=g.index)
fz = L.groupby('Station Name', group_keys=False).apply(frozen)
frz_n = int(fz.sum()); L.loc[fz, 'AQI'] = np.nan
st = L.dropna(subset=['AQI'])
city = st.groupby(['City','ts']).agg(AQI=('AQI','mean'), n_st=('AQI','size')).reset_index()
# complete hourly grid per city
out = []
for c, g in city.groupby('City'):
    idx = pd.date_range(g.ts.min(), '2023-12-31 23:00', freq='h')
    g = g.set_index('ts').reindex(idx); g['City'] = c; g.index.name = 'ts'
    out.append(g.reset_index())
city = pd.concat(out)
city.to_parquet('city_hourly.parquet')
info = dict(stations=int(st['Station Name'].nunique()), station_hours_valid=int(len(st)), removed_range=int(rng_n), removed_frozen=frz_n,
            city_hours=int(len(city)), city_hours_valid=int(city.AQI.notna().sum()))
print(info)
print(city.groupby('City').agg(start=('ts','min'), hours=('ts','size'), valid=('AQI', lambda x: x.notna().mean()), mean=('AQI','mean'), st_mean=('n_st','mean'), st_max=('n_st','max')))
print(st.groupby('City')['Station Name'].nunique())
pd.Series(info).to_json('prep_info.json')
