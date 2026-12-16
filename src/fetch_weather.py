"""Download hourly ERA5 weather for the six city centres from the Open-Meteo historical weather API
and save it as data/era5_hourly_6cities_2017_2023.csv.gz (columns: city, time, <10 variables>)."""
import json, time, urllib.parse, urllib.request
import pandas as pd
from config import WX_CSV
from common2 import WX

POINTS = {'Delhi': (28.61, 77.21), 'Mumbai': (19.08, 72.88), 'Bengaluru': (12.97, 77.59),
          'Kolkata': (22.57, 88.36), 'Hyderabad': (17.39, 78.49), 'Chennai': (13.08, 80.27)}
URL = 'https://archive-api.open-meteo.com/v1/archive'

def fetch(city, lat, lon, start='2016-12-24', end='2023-12-31'):
    q = dict(latitude=lat, longitude=lon, start_date=start, end_date=end, hourly=','.join(WX), timezone='Asia/Kolkata')
    for attempt in range(5):
        try:
            with urllib.request.urlopen(URL + '?' + urllib.parse.urlencode(q), timeout=120) as r:
                d = json.load(r)['hourly']
            df = pd.DataFrame(d); df.insert(0, 'city', city)
            return df
        except Exception as e:
            print(f'{city}: attempt {attempt + 1} failed ({e}); retrying'); time.sleep(10 * (attempt + 1))
    raise RuntimeError(f'could not download weather for {city}')

if __name__ == '__main__':
    out = pd.concat([fetch(c, *p) for c, p in POINTS.items()], ignore_index=True)
    missing = out[WX].isna().sum().sum()
    out.to_csv(WX_CSV, index=False)
    print(f'saved {len(out):,} rows to {WX_CSV} ({missing} missing values)')
