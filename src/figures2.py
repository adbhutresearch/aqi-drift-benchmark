import sys, json
import pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from common2 import *

C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
GRAY, INK, INK2 = '#8a8984', '#0b0b0b', '#52514e'
plt.rcParams.update({'font.family': 'DejaVu Serif', 'font.size': 9, 'axes.edgecolor': INK2, 'axes.labelcolor': INK,
                     'xtick.color': INK2, 'ytick.color': INK2, 'axes.spines.top': False, 'axes.spines.right': False,
                     'axes.grid': True, 'grid.color': '#e6e5e0', 'grid.linewidth': 0.6, 'axes.axisbelow': True,
                     'savefig.dpi': 600, 'legend.frameon': False})
R = json.load(open('results2.json'))
S = pd.read_parquet('stream2_test_B_s0.parquet')
L = json.load(open('stream2_test_B_s0.json'))
TU = R['tuned']['B']

# ---------- Fig 1: framework ----------
fig, ax = plt.subplots(figsize=(7.2, 3.0)); ax.axis('off'); ax.set_xlim(0, 100); ax.set_ylim(3, 42)
def box(x, y, w, h, title, body, col):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle='round,pad=0.4,rounding_size=1.2', fc=col + '22', ec=col, lw=1.2))
    ax.text(x + w / 2, y + h - 2.2, title, ha='center', va='top', fontsize=8, weight='bold', color=INK)
    ax.text(x + w / 2, y + h - 6.8, body, ha='center', va='top', fontsize=6.6, color=INK2, linespacing=1.35)
box(1, 14, 20, 26, '1. Data', 'CPCB hourly AQI\n121 stations, 6 cities\nERA5 hourly weather\n2017–2023\nlags, rolling stats,\ncalendar flags', C[0])
box(26, 14, 22, 26, '2. Ensemble', 'h = 1, 24, 72 h\nLightGBM, XGBoost\n(per city)\nLSTM, GRU (pooled)\nconvex weights fitted\non validation year', C[1])
box(53, 14, 22, 26, '3. Drift layer', 'ADWIN on delayed\n|residuals|\nKSWIN on\n24-h mean AQI\n→ selective update\nused only in\nhigh-AQI regime', C[2])
box(80, 14, 19, 26, '4. Explanation', 'exact TreeSHAP\nglobal & per-forecast\npre/post-retraining\nrank correlation', C[6])
for x0, x1 in [(21.6, 25.4), (48.6, 52.4), (75.6, 79.4)]:
    ax.annotate('', xy=(x1, 27), xytext=(x0, 27), arrowprops=dict(arrowstyle='->', color=INK2, lw=1.1))
ax.annotate('', xy=(37, 13.2), xytext=(64, 13.2), arrowprops=dict(arrowstyle='->', color=C[2], lw=1.1, connectionstyle='arc3,rad=0.35'))
ax.text(50.5, 6.5, 'update tree members and re-estimate ensemble weights', ha='center', fontsize=7.2, color=INK2)
fig.savefig('fig1_framework.png', bbox_inches='tight'); plt.close(fig)

# ---------- Fig 2: MAE by horizon ----------
models = ['Persistence', 'Ridge', 'LightGBM', 'XGBoost', 'LSTM', 'GRU', 'Static ensemble', 'Drift-triggered selective (tuned)']
labels = ['Persistence', 'Ridge', 'LightGBM', 'XGBoost', 'LSTM', 'GRU', 'Static ensemble', 'Drift-aware (proposed)']
cols = [GRAY] + C[:7]
fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
for k, h in enumerate(H):
    v = [R['overall']['B'][str(h)][m]['MAE'] for m in models]
    axs[k].bar(range(len(v)), v, color=cols, width=0.72, edgecolor='white', linewidth=1.0)
    axs[k].set_title(f'({"abc"[k]}) {h}-hour horizon', fontsize=9, color=INK, loc='left')
    axs[k].set_xticks(range(len(v))); axs[k].set_xticklabels(labels, rotation=55, ha='right', fontsize=7)
    axs[k].set_ylim(0, max(v) * 1.15); axs[k].grid(axis='x', visible=False)
    for i, val in enumerate(v):
        if i in (0, 6, 7): axs[k].text(i, val + max(v) * 0.015, f'{val:.1f}', ha='center', fontsize=6.5, color=INK2)
axs[0].set_ylabel('MAE (AQI points)')
fig.tight_layout(); fig.savefig('fig2_mae_horizon.png', bbox_inches='tight'); plt.close(fig)

# ---------- Fig 3: Delhi 2023, 24 h ----------
s = S[(S.h == 24) & (S.City == 'Delhi')]
st = s[s.strategy == 'static'].set_index('ts'); dr = s[(s.strategy == 'drift_selective') & (s.detector == 'ADWIN+KSWIN') & (s.rounds == TU['rounds']) & (s.window == TU['window']) & (s['mode'] == TU['mode'])].set_index('ts')
pe = s[s.strategy == 'periodic'].set_index('ts')
ev = [pd.Timestamp(e) for x in L if x['h'] == 24 and x['city'] == 'Delhi' and x['strategy'] == 'drift_selective' and x['detector'] == 'ADWIN+KSWIN' and x['rounds'] == TU['rounds'] and x['window'] == TU['window'] and x['mode'] == TU['mode'] for e in x['events']]
fig, axs = plt.subplots(2, 1, figsize=(7.2, 4.2), sharex=True, gridspec_kw={'height_ratios': [1.1, 1]})
obs = (st.aqi).resample('D').mean()
axs[0].plot(obs.index, obs.values, color=INK2, lw=1.2, label='Observed daily mean AQI')
for e in ev: axs[0].axvline(e, color=C[2], lw=0.9, alpha=0.8)
axs[0].plot([], [], color=C[2], lw=0.9, label='Drift detection (ADWIN+KSWIN)')
for d, lab, ha in [('2023-03-08', 'Holi', 'center'), ('2023-06-25', 'Monsoon onset', 'center'), ('2023-10-15', 'Burning season', 'right'), ('2023-11-12', 'Diwali', 'left')]:
    axs[0].plot([pd.Timestamp(d)] * 2, [505, 525], color=INK, lw=1.0)
    axs[0].text(pd.Timestamp(d), 532, lab, fontsize=6.8, color=INK, ha=ha, va='bottom')
axs[0].set_ylabel('AQI'); axs[0].legend(loc='lower right', bbox_to_anchor=(1, 1.10), fontsize=7, ncol=2); axs[0].set_ylim(0, 570)
axs[0].set_title('(a) Delhi, 2023 test year', fontsize=9, loc='left', color=INK)
for q, lab, col in [(st, 'Static ensemble', C[6]), (pe, 'Monthly retraining', C[3]), (dr, 'Regime-gated adaptation', C[0])]:
    r = (q.pred - q.y).abs().rolling('14D', min_periods=24 * 7).mean()
    axs[1].plot(r.index, r.values, color=col, lw=1.4, label=lab)
axs[1].set_ylabel('14-day rolling MAE'); axs[1].legend(loc='lower right', bbox_to_anchor=(1, 1.0), fontsize=7, ncol=3)
axs[1].set_title('(b) 24-hour forecast error', fontsize=9, loc='left', color=INK)
fig.tight_layout(); fig.savefig('fig4_delhi_drift.png', bbox_inches='tight'); plt.close(fig)

# ---------- Fig 4: SHAP ----------
NAMES = {'aqi': 'AQI now', 'lag1': 'AQI t−1', 'lag2': 'AQI t−2', 'lag3': 'AQI t−3', 'lag6': 'AQI t−6', 'lag12': 'AQI t−12', 'lag24': 'AQI t−24',
         'lag48': 'AQI t−48', 'lag72': 'AQI t−72', 'lag168': 'AQI t−168', 'rmean6': '6-h mean', 'rmean24': '24-h mean', 'rmean168': '7-day mean',
         'rstd24': '24-h std', 'rmax24': '24-h max', 'rmin24': '24-h min', 'd1': '1-h change', 'd24': '24-h change', 'hsin': 'hour (sin)',
         'hcos': 'hour (cos)', 'dsin': 'day of year (sin)', 'dcos': 'day of year (cos)', 'dow': 'day of week', 'festival': 'festival flag',
         'burn': 'burning season', 'monsoon': 'monsoon flag', 'n_st': 'stations reporting', 'city': 'city', 'temp': 'temperature', 'rh': 'humidity', 'dewdep': 'dew-point depression', 'rain1': 'rain (1 h)', 'rain24': 'rain (24 h)', 'pres': 'pressure', 'dpres24': '24-h pressure change', 'cloud': 'cloud cover', 'wind': 'wind speed', 'wind6': '6-h mean wind', 'wdsin': 'wind dir. (sin)', 'wdcos': 'wind dir. (cos)', 'rad': 'solar radiation', 'blh': 'boundary-layer height', 'blh_min24': '24-h min. BLH', 'vent': 'ventilation coef.', 'vent24': '24-h ventilation', 'dtemp24': '24-h temp. change'}
WXS = set(WX_FEATS)
fig, axs = plt.subplots(1, 3, figsize=(7.2, 3.2))
for k, h in enumerate(H):
    imp = list(R['shap_global'][f'B|{h}']['pooled'].items())[:10][::-1]
    axs[k].barh([NAMES[a] for a, _ in imp], [b for _, b in imp], color=[C[2] if a in WXS else C[0] for a, _ in imp], height=0.66)
    axs[k].set_title(f'({"abc"[k]}) {h}-hour', fontsize=9, loc='left', color=INK); axs[k].tick_params(axis='y', labelsize=7)
    axs[k].grid(axis='y', visible=False); axs[k].set_xlabel('mean |SHAP| (AQI points)', fontsize=7)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=C[0], label='AQI history / calendar'), Patch(color=C[2], label='weather')], loc='lower center', ncol=2, fontsize=7, bbox_to_anchor=(0.5, -0.02))
fig.tight_layout(rect=(0, 0.05, 1, 1)); fig.savefig('fig5_shap.png', bbox_inches='tight'); plt.close(fig)
# ---------- Fig 5: validation tuning ----------
fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.8), sharey=True)
for k, o in enumerate('AB'):
    g = pd.DataFrame(R['tuning'][o]['grid'])
    g['lab'] = g.apply(lambda r: f"{r['mode']}, {int(r['rounds'])} rnd, {int(r['window'])} d", axis=1)
    g = g.sort_values('rel', ascending=False)
    col = [C[2] if m == 'regime' else (C[3] if m == 'blend' else C[1]) for m in g['mode']]
    axs[k].barh(g.lab, 100 * g.rel, color=col, height=0.66); axs[k].axvline(0, color=INK2, lw=0.8)
    axs[k].set_title(f"({'ab'[k]}) validation year {'2021' if o == 'A' else '2022'}", fontsize=9, loc='left', color=INK)
    axs[k].set_xlabel('MAE change vs static (%)', fontsize=7.5); axs[k].tick_params(axis='y', labelsize=6.5); axs[k].grid(axis='y', visible=False)
from matplotlib.patches import Patch
fig.legend(handles=[Patch(color=C[1], label='replace'), Patch(color=C[3], label='blend'), Patch(color=C[2], label='regime-gated')], loc='lower center', ncol=3, fontsize=7, bbox_to_anchor=(0.55, -0.03))
fig.tight_layout(rect=(0, 0.06, 1, 1)); fig.savefig('fig3_tuning.png', bbox_inches='tight'); plt.close(fig)
print('figures done')
