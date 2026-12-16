# When Does Drift-Aware Retraining Help? A Weather-Informed Benchmark of Hourly AQI Forecasting in Six Indian Cities

Code and results for the paper

> A. P. Dwivedi and R. Singh, "When Does Drift-Aware Retraining Help? A Weather-Informed Benchmark of Hourly AQI Forecasting in Six Indian Cities," accepted at the *International Conference on Emerging Technologies and Innovation for Sustainability (EmergIN 2027)*, NIET, Greater Noida, India, 2027.

The study forecasts hourly AQI 1, 24 and 72 hours ahead in Delhi, Mumbai, Bengaluru, Kolkata, Hyderabad and Chennai with a static weather-informed ensemble (LightGBM, XGBoost, LSTM, GRU), and tests whether drift-triggered retraining (ADWIN/KSWIN, with replace, blend and regime-gated updates) or monthly retraining improves it over two full test years (2022 and 2023).

## Repository layout

| Path | Contents |
|---|---|
| `src/` | All code (see the pipeline below) |
| `src/tuned.json` | Adaptation setting selected on the validation years (10 rounds, 90-day window, regime-gated) |
| `results/results2.json` | Every number reported in the paper |
| `results/figures/` | The paper's figures |
| `data/` | Put the two input datasets here (not included; see below) |
| `work/` | Intermediate files are written here by `run_all.sh` |

## Data

Both datasets are public.

1. **CPCB hourly AQI** from the open compilation [Vonter/india-cpcb-aqi](https://github.com/Vonter/india-cpcb-aqi) (Open Database License). Download it into this repository's `data/` folder:
   ```bash
   curl -L -o data/cpcb-aqi.csv.gz https://raw.githubusercontent.com/Vonter/india-cpcb-aqi/main/data/cpcb-aqi.csv.gz
   ```
2. **ERA5 hourly weather** for the six city centres from the [Open-Meteo historical weather API](https://open-meteo.com/en/docs/historical-weather-api), 24 Dec 2016 – 31 Dec 2023, Asia/Kolkata time, 10 variables (temperature, humidity, dew point, precipitation, surface pressure, cloud cover, wind speed and direction, shortwave radiation, boundary-layer height):
   ```bash
   cd src && python fetch_weather.py
   ```
   This writes `data/era5_hourly_6cities_2017_2023.csv.gz`. The city coordinates are listed in `src/fetch_weather.py`.

Other file locations can be set with the environment variables `CPCB_CSV` and `WX_CSV` (see `src/config.py`).

## Installation

Python 3.13 was used for the paper.
```bash
pip install -r requirements.txt
```
No GPU is needed; all results were produced on a two-core CPU.

## Reproducing the paper

Run everything with
```bash
bash run_all.sh
```
or step by step from the `work/` folder:

| Step | Command | Output |
|---|---|---|
| 1. Clean station data (range check 1–500, frozen-sensor runs of ≥ 24 h) and compute city averages | `python ../src/prep.py` | `city_hourly.parquet`, `prep_info.json` |
| 2. Build the 46 inputs and the upper-bound weather inputs | `python ../src/build_features.py` | `features2.parquet` |
| 3. LightGBM, XGBoost, ridge, no-weather and upper-bound models, origins A (test 2022) and B (test 2023) | `python ../src/trees2.py` | `preds_trees2.parquet`, `tree_info2.json` |
| 4. LSTM and GRU members (`KIND SEED ORIGIN`) | `python ../src/rnn2.py LSTM 0 B`, etc. | `preds_*`, `rnn_*.json` |
| 5. Validation-year tuning of the adaptation step | `python ../src/stream2.py tune A`, `tune B` | `stream2_tune_*` |
| 6. Test-year streams (static, monthly, drift-triggered) and detector comparison | `python ../src/stream2.py test B 0 '<setting>'`, `extra B 0 '<setting>'` | `stream2_test_*`, `stream2_extra_*` |
| 7. Exact TreeSHAP, input-group ablation, statistics (Diebold–Mariano with Newey–West errors) and figures | `shap_global2.py`, `ablation2.py`, `analyze2.py`, `figures2.py` | `results2.json`, `fig*.png` |

`run_all.sh` lists the exact arguments for every run, including random seeds 0, 1 and 2 for the recurrent networks. The whole pipeline takes about one to two days on a two-core CPU.

### Expected results

- Step 1 reproduces the data counts in the paper exactly: 121 stations, 3,920,423 valid station-hours (10,104 frozen-sensor hours removed) and 344,101 valid city-hours.
- Later steps should reproduce `results/results2.json`. Small differences can arise from library versions, thread scheduling in the recurrent networks, and revisions of the ERA5 data served by Open-Meteo.

Key 2023 results (MAE in AQI points at 1 / 24 / 72 h): persistence 8.14 / 22.65 / 30.56; static ensemble 6.65 / 19.95 / 25.40; validation-tuned drift-aware update 6.68 / 20.28 / 25.68.

## Citation

If you use this code, please cite the paper (see `CITATION.cff`).

## License

Code: MIT License (see `LICENSE`). The input datasets keep their own licences (CPCB data compilation: Open Database License; ERA5 via Open-Meteo: see their terms).

## Contact

Adbhut Prakash Dwivedi (corresponding author), Department of Computer Science and Engineering, Harcourt Butler Technical University, Kanpur, India. Email: adbhutprakashdwivedi@gmail.com
