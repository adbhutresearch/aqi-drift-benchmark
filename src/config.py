"""Paths to the two input datasets. Override with environment variables if your files are elsewhere."""
import os
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CPCB_CSV = os.environ.get('CPCB_CSV', os.path.join(REPO, 'data', 'cpcb-aqi.csv.gz'))
WX_CSV = os.environ.get('WX_CSV', os.path.join(REPO, 'data', 'era5_hourly_6cities_2017_2023.csv.gz'))
