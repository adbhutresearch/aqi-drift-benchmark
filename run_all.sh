#!/usr/bin/env bash
# Reproduce every result of the paper. Intermediate files are written to work/.
# Runtime on a 2-core CPU: roughly 1-2 days in total (the streaming runs and recurrent networks dominate).
set -euo pipefail
cd "$(dirname "$0")/work"
S=../src
TUNED_A=$(python -c "import json;print(json.dumps(json.load(open('$S/tuned.json'))['A']))")
TUNED_B=$(python -c "import json;print(json.dumps(json.load(open('$S/tuned.json'))['B']))")

python $S/prep.py                       # 1. clean CPCB station data -> city_hourly.parquet, prep_info.json
python $S/build_features.py             # 2. AQI + weather features -> features2.parquet
python $S/trees2.py                     # 3. LightGBM, XGBoost, ridge, no-weather and upper-bound models (origins A and B)
for O in A B; do                        # 4. recurrent members, seed 0 for both origins ...
  python $S/rnn2.py LSTM 0 $O; python $S/rnn2.py GRU 0 $O
done
for SEED in 1 2; do                     #    ... and seeds 1 and 2 for origin B
  python $S/rnn2.py LSTM $SEED B; python $S/rnn2.py GRU $SEED B
done
python $S/stream2.py tune A             # 5. validation-year tuning of the adaptation step
python $S/stream2.py tune B             #    (the selected settings are stored in src/tuned.json)
python $S/stream2.py test A 0 "$TUNED_A"   # 6. test-year streams
for SEED in 0 1 2; do python $S/stream2.py test B $SEED "$TUNED_B"; done
python $S/stream2.py extra B 0 "$TUNED_B"  #    detector comparison and drift-triggered full retraining (24 h)
python $S/shap_global2.py               # 7. explanations, ablation, all statistics and figures
python $S/ablation2.py
python $S/analyze2.py                   #    -> results2.json (compare with results/results2.json)
python $S/figures2.py
