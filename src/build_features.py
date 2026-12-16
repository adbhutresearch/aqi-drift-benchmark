"""Join city-hourly AQI (from prep.py) with ERA5 weather and build all model inputs -> features2.parquet."""
import pandas as pd
from common2 import features
from config import WX_CSV

city = pd.read_parquet('city_hourly.parquet')
wx = pd.read_csv(WX_CSV, parse_dates=['time'])
F = features(city, wx)
F.to_parquet('features2.parquet')
print(f'features2.parquet: {len(F):,} rows, {F.shape[1]} columns')
