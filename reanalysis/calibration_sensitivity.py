"""Sensitivity of the conclusions to the unknown calibration, and internal consistency checks.

The dust signal is uncalibrated and referred to a slowly tracked baseline that starts at power-on, so its true scale and background are unknown. This script
repeats the leakage-free comparison under plausible calibrations C = s * PM + o of the PM2.5-equivalent value
(scale s; background o added back after the power-on zeroing) and runs checks that need no reference instrument:
noise floor and detection limit of the dust signal, its resolution, and whether the optical dust sensor and the
MQ-135 responded to the same episodes.

Usage: python calibration_sensitivity.py --data data/Sensor_Dataset.csv --out results
Writes results/sensitivity.json.
"""
import argparse
import json
import os
import time

import numpy as np
import pandas as pd

import aerosense_reanalysis as A

SCENARIOS = [  # (name, scale s, background o in ug/m3)
    ('firmware scale (main analysis)', 1.0, 0.0),
    ('one-tenth scale (s = 0.1)', 0.1, 0.0),
    ('half scale (s = 0.5)', 0.5, 0.0),
    ('double scale (s = 2)', 2.0, 0.0),
    ('scale of a later firmware version (s = 10)', 10.0, 0.0),
    ('background 5 ug/m3', 1.0, 5.0),
    ('background 10 ug/m3', 1.0, 10.0),
]
MODELS = ['LR', 'RF', 'XGBoost']


def log(m):
    print(time.strftime('%H:%M:%S'), m, flush=True)


def scenario(rec, s, o):
    ch = A.channels(rec)
    ch['pm25'] = s * ch['pm25'] + o
    pm = s * rec['PM2.5'].astype(float).to_numpy() + o
    cat = A.epa_cat(pm)
    n0 = len(rec)
    labels = [k for k in range(6) if (cat == k).sum() > 0]
    t_full = np.arange(A.W - 1, n0)
    from numpy.lib.stride_tricks import sliding_window_view
    valid = ~np.isnan(sliding_window_view(ch[['pm25', 'temp', 'rh', 'm']].to_numpy(float).sum(1), A.W)).any(1)
    out = {'category_counts': {A.CATS[k]: int((cat == k).sum()) for k in range(6)},
           'label_set': [A.CATS[k] for k in labels], 'horizons': {}}
    beat = below = nodiff = 0
    for h in A.HORIZONS:
        t_ok = t_full[(t_full + h <= n0 - 1) & valid[:len(t_full)]]
        y, pers = cat[t_ok + h], cat[t_ok]
        blocks = t_ok // A.BLOCK
        ub = np.unique(blocks)
        fold = np.array([{b: i % A.K for i, b in enumerate(ub)}[b] for b in blocks])
        X = A.window_features(ch, A.FEATURE_SETS['F_full'], t_ok)[0]
        preds = {'Persistence': pers}
        for mdl in MODELS:
            p = np.empty(len(y), int)
            for k in range(A.K):
                te = fold == k
                tr = A.purge_train(t_ok, h, te, blocks)
                p[te] = A.fit_predict_tab(mdl, X[tr], y[tr], X[te])
            preds[mdl] = p
        b = A.block_boot(y, preds, blocks, labels)
        hres = {m: {'macro_f1': v['macro_f1'], 'ci': v['ci'],
                    'diff': v.get('diff_vs_Persistence'), 'diff_ci': v.get('diff_ci')} for m, v in b.items()}
        for m in MODELS:
            lo, hi = b[m]['diff_ci']
            beat += lo > 0
            below += hi < 0
            nodiff += not (lo > 0 or hi < 0)
        if h == 60:
            from sklearn.model_selection import train_test_split
            strat = y if min(np.bincount(y)[np.bincount(y) > 0]) >= 2 else None
            Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=strat, random_state=A.SEED)
            pr = A.fit_predict_tab('XGBoost', Xtr, ytr, Xte)
            hres['random_split_XGBoost'] = {'macro_f1': A.macro_f1_fast(yte, pr, labels)}
        out['horizons'][str(h)] = hres
    out.update({'n_comparisons': beat + below + nodiff, 'n_beat_persistence': int(beat),
                'n_below_persistence': int(below), 'n_not_distinguishable': int(nodiff)})
    return out


def internal_checks(rec, cat):
    x = rec.astype(float).reset_index(drop=True)
    dust = x['Dust'].to_numpy()
    ch = A.channels(rec)
    m = ch['m'].to_numpy()
    # noise floor: robust SD of first differences in low-signal readings (0 < dust < 10, i.e. not clipped at
    # zero by the baseline subtraction), divided by sqrt(2)
    d = np.diff(dust)
    low = (dust[:-1] > 0) & (dust[1:] > 0) & (dust[:-1] < 10) & (dust[1:] < 10)
    mad = np.median(np.abs(d[low] - np.median(d[low])))
    sigma = 1.4826 * mad / np.sqrt(2)
    nz = dust[(dust > 0) & (dust < 10)]
    lsb_v = 3.3 / 4095
    # episodes: runs at or above USG
    ge = (cat >= 2).astype(int)
    starts = np.flatnonzero(np.diff(np.r_[0, ge]) == 1)
    ends = np.flatnonzero(np.diff(np.r_[ge, 0]) == -1)
    runs = []
    m_noise = 1.4826 * np.nanmedian(np.abs(np.diff(m) - np.nanmedian(np.diff(m)))) / np.sqrt(2)
    for a_, z in zip(starts, ends):
        pre = m[max(0, a_ - 60):a_]
        dur = m[a_:min(len(m), z + 61)]
        if len(pre) < 10 or np.all(np.isnan(dur)):
            continue
        base = np.nanmedian(pre)
        drop = base - np.nanmin(dur)
        # lead/lag: first reading after a_-60 where m falls below base - 5 noise, relative to a_
        thr = base - max(5 * m_noise, 0.02)
        seg = m[max(0, a_ - 60):min(len(m), z + 61)]
        idx = np.flatnonzero(seg < thr)
        lag = (idx[0] + max(0, a_ - 60) - a_) if len(idx) else None
        runs.append({'start': int(a_), 'length': int(z - a_ + 1), 'dust_peak': float(dust[a_:z + 1].max()),
                     'm_drop': float(drop), 'm_responded': bool(drop > max(5 * m_noise, 0.02)),
                     'm_onset_minus_dust_onset_s': None if lag is None else int(lag)})
    rho = pd.Series(dust).corr(pd.Series(-m), method='spearman')
    return {'dust_noise_sd': float(sigma), 'dust_lod_3sd': float(3 * sigma),
            'dust_min_nonzero': float(nz.min()) if len(nz) else None,
            'share_dust_zero': float(np.mean(dust == 0)),
            'adc_lsb_mV': 1000 * lsb_v, 'dust_per_adc_count': 200 * lsb_v,  # k = 200 ug m-3 V-1 in the recording firmware
            'm_noise_sd': float(m_noise), 'episodes': runs,
            'episodes_with_m_response': int(sum(r['m_responded'] for r in runs)),
            'n_episodes': len(runs), 'spearman_dust_vs_minus_m': float(rho),
            'median_m_drop': float(np.median([r['m_drop'] for r in runs])) if runs else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--data', required=True)
    ap.add_argument('--out', default='results')
    ap.add_argument('--n-boot', type=int, default=1000)
    ap.add_argument('--internal-only', action='store_true', help='recompute only the internal checks')
    a = ap.parse_args()
    A.N_BOOT = a.n_boot
    raw = pd.read_csv(a.data, dtype=str)
    _, prov = A.provenance(raw)
    rec = raw.iloc[:prov['recorded_series_rows']][A.FEATURE_COLS_ORIG]
    cat = A.epa_cat(rec['PM2.5'].astype(float).to_numpy())
    if a.internal_only:
        fn = os.path.join(a.out, 'sensitivity.json')
        res = json.load(open(fn, encoding='utf-8'))
        res['internal'] = internal_checks(rec, cat)
        json.dump(res, open(fn, 'w', encoding='utf-8'), indent=1, default=float)
        print(json.dumps({k: v for k, v in res['internal'].items() if k != 'episodes'}, indent=1))
        return
    res = {'n_boot': a.n_boot, 'models': MODELS, 'feature_set': 'F_full', 'scenarios': []}
    log('internal checks')
    res['internal'] = internal_checks(rec, cat)
    for name, s, o in SCENARIOS:
        log(f'scenario {name}')
        r = scenario(rec, s, o)
        r.update({'name': name, 'scale': s, 'background': o})
        res['scenarios'].append(r)
    with open(os.path.join(a.out, 'sensitivity.json'), 'w', encoding='utf-8') as f:
        json.dump(res, f, indent=1, default=float)
    for r in res['scenarios']:
        h60 = r['horizons']['60']
        print(f"{r['name']:32s} beat {r['n_beat_persistence']:2d} below {r['n_below_persistence']:2d} "
              f"nodiff {r['n_not_distinguishable']:2d} | h60 pers {h60['Persistence']['macro_f1']:.2f} "
              f"XGB {h60['XGBoost']['macro_f1']:.2f} random {h60['random_split_XGBoost']['macro_f1']:.2f} | "
              f"labels {r['label_set']}")
    i = res['internal']
    print('noise sd', round(i['dust_noise_sd'], 2), 'LOD', round(i['dust_lod_3sd'], 2), 'zero share',
          round(i['share_dust_zero'], 3), '| episodes with m response', i['episodes_with_m_response'], '/',
          i['n_episodes'], '| rho', round(i['spearman_dust_vs_minus_m'], 3), '| lags',
          [e['m_onset_minus_dust_onset_s'] for e in i['episodes']])
    log('done')


if __name__ == '__main__':
    main()
