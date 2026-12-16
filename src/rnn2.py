import sys, time, json
import pandas as pd, numpy as np, torch, torch.nn as nn
from common2 import *
import os; torch.set_num_threads(int(os.environ.get("TT","2")))
KIND, SEED, ORIGIN = sys.argv[1], int(sys.argv[2]), sys.argv[3]; HS = [int(x) for x in sys.argv[4].split(',')] if len(sys.argv) > 4 else H
SEQ = 48
F = pd.read_parquet('features2.parquet')
# per-city arrays
seqs, ctxs, meta = [], [], []
for ci, c in enumerate(CITIES):
    g = F[F.City == c].reset_index(drop=True)
    y = g.aqi.values; mask = ~np.isnan(y)
    yf = pd.Series(y).ffill().fillna(0).values / 500.0
    hs, hc = g.hsin.values, g.hcos.values
    S = np.stack([yf, mask.astype(float), hs, hc, np.nan_to_num(g.blh.values) / 1000, np.nan_to_num(g.wind.values) / 10,
                  np.clip(np.nan_to_num(g.rain1.values), 0, 20) / 5, np.nan_to_num(g.temp.values) / 40], 1).astype(np.float32)
    W = np.lib.stride_tricks.sliding_window_view(S, (SEQ, 8))[:, 0]   # (n-SEQ+1, SEQ, 8)
    oh = np.zeros((len(g), 6), np.float32); oh[:, ci] = 1
    C = np.concatenate([oh, g[['dsin','dcos','festival','burn','monsoon']].values.astype(np.float32),
                        np.stack([np.sin(2*np.pi*g.dow/7), np.cos(2*np.pi*g.dow/7), g.n_st.fillna(0)/40, np.nan_to_num(g.aqi.values)/500,
                              np.nan_to_num(g.blh_min24.values)/1000, np.nan_to_num(g.vent24.values)/5000, np.clip(np.nan_to_num(g.rain24.values),0,100)/20,
                              np.nan_to_num(g.rh.values)/100, np.nan_to_num(g.dpres24.values)/10, np.nan_to_num(g.wind6.values)/10], 1).astype(np.float32)], 1)
    idx = np.arange(SEQ - 1, len(g))
    seqs.append(W); ctxs.append(C[idx]); meta.append(g.loc[idx, ['ts','City','aqi'] + [f'y{h}' for h in H]].reset_index(drop=True))
SEQA = np.concatenate(seqs); CTX = np.concatenate(ctxs); M = pd.concat(meta, ignore_index=True)

class Net(nn.Module):
    def __init__(s, kind, nctx):
        super().__init__(); R = nn.LSTM if kind == 'LSTM' else nn.GRU
        s.r1, s.r2 = R(8, 64, batch_first=True), R(64, 32, batch_first=True); s.do = nn.Dropout(0.2)
        s.head = nn.Sequential(nn.Linear(32 + nctx, 32), nn.ReLU(), nn.Linear(32, 1))
    def forward(s, x, c):
        o, _ = s.r1(x); o, _ = s.r2(s.do(o)); return s.head(torch.cat([o[:, -1], c], 1)).squeeze(1)

def run(train_m, n_ep, val_m=None):
    torch.manual_seed(SEED); np.random.seed(SEED)
    net = Net(KIND, CTX.shape[1]); opt = torch.optim.Adam(net.parameters(), 1e-3); lossf = nn.HuberLoss(delta=0.3)
    ti = np.where(train_m)[0][::2]; best, best_ep, best_state = 1e9, 0, None
    Xs, Xc, Yt = torch.from_numpy(SEQA), torch.from_numpy(CTX), torch.from_numpy(TGT)
    for ep in range(n_ep):
        net.train(); np.random.shuffle(ti)
        for b in range(0, len(ti), 512):
            j = ti[b:b+512]; opt.zero_grad(); l = lossf(net(Xs[j], Xc[j]), Yt[j]); l.backward(); opt.step()
        if val_m is not None:
            v = predict(net, val_m); vl = np.mean(np.abs(v - TGT[val_m]))
            print(KIND, SEED, h, 'ep', ep + 1, 'val MAE(delta/100)', round(float(vl), 4), flush=True)
            if vl < best: best, best_ep, best_state = vl, ep + 1, {k: x.clone() for k, x in net.state_dict().items()}
            elif ep + 1 - best_ep >= 2: break
    if best_state is not None: net.load_state_dict(best_state)
    return net, best_ep

def predict(net, m):
    net.eval(); out = []
    i = np.where(m)[0]
    with torch.no_grad():
        for b in range(0, len(i), 4096):
            j = i[b:b+4096]; out.append(net(torch.from_numpy(SEQA[j]), torch.from_numpy(CTX[j])).numpy())
    return np.concatenate(out)

preds, info = [], {}
for h in HS:
    t0 = time.time()
    TGT = np.nan_to_num(((M[f'y{h}'] - M.aqi) / 100).values).astype(np.float32)
    tr, va, tv, te = [x.values for x in split_masks(M, h, ORIGIN)]
    net, be = run(tr, 8, va)
    p = M.loc[va, ['ts','City','aqi',f'y{h}']].copy(); p['pred'] = p.aqi + 100 * predict(net, va); p['stage'] = 'val'; preds.append((h, p))
    net2, _ = run(tv, be)
    torch.save(net2.state_dict(), f'models/{KIND}_{ORIGIN}_{h}_s{SEED}.pt')
    p = M.loc[te, ['ts','City','aqi',f'y{h}']].copy(); p['pred'] = p.aqi + 100 * predict(net2, te); p['stage'] = 'test'; preds.append((h, p))
    info[h] = dict(best_epochs=be, seconds=round(time.time() - t0))
    print(KIND, ORIGIN, SEED, h, info[h], flush=True)
out = []
for h, p in preds:
    p = p.rename(columns={f'y{h}': 'y'}); p['model'], p['h'], p['seed'] = KIND, h, SEED; out.append(p)
pd.concat(out).assign(origin=ORIGIN).to_parquet(f'preds_{KIND}_{ORIGIN}_s{SEED}_{"-".join(map(str,HS))}.parquet'); json.dump(info, open(f'rnn_{KIND}_{ORIGIN}_s{SEED}.json','w'))
