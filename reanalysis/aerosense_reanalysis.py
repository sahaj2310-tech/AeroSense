"""AeroSense re-analysis of the recorded data in data/Sensor_Dataset.csv (GitHub repository).

Usage:
    python aerosense_reanalysis.py --data Sensor_Dataset.csv --out results [--no-tf] [--quick]

What it does (all results are written to results/results.json):
  1. Provenance: separates the rows written by the firmware (its print precision: 2 decimals for
     temperature, humidity and the gas columns, 1 decimal for dust, PM2.5 and PM10) from rows with
     more decimals, which can only come from oversampling (SMOTE). The leading contiguous run of
     firmware-consistent rows is the recorded time series (1 reading per loop, about 1 s).
  2. Signal checks: PM2.5 and PM10 are fixed multiples of the dust reading; the seven gas "ppm"
     columns are power functions of one MQ-135 ratio Rs/R0, which is recovered exactly.
  3. Labels: 2024 U.S. EPA PM2.5 AQI breakpoints applied to every reading (nominal, instantaneous
     categories of an uncalibrated, baseline-subtracted dust signal).
  4. Leaky reproductions of the previous evaluation (random splits, SMOTE before splitting).
  5. Leakage-free evaluation: category forecasts h = 10, 30, 60 and 300 s ahead from the past
     60 s, blocked cross-validation over contiguous 600-s blocks with a purge gap, persistence
     baseline, three feature sets, block-bootstrap 95% CIs and paired differences.
  6. int8 TensorFlow Lite version of a small MLP (needs TensorFlow): host accuracy and a C array
     for the compile-time footprint (firmware_footprint/).
"""
from __future__ import annotations

import argparse
import json
import os
import time
import warnings

import numpy as np
import pandas as pd
from numpy.lib.stride_tricks import sliding_window_view
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier

warnings.filterwarnings("ignore", category=RuntimeWarning)
warnings.filterwarnings("ignore", category=UserWarning)

SEED = 42
# XGBoost (tree_method='hist') gives slightly different trees for different thread counts; the published
# results were computed with 8 threads, so the thread count is fixed for exact reproduction on any machine.
N_JOBS = 8
GAS_COLS = ["CO2_ppm", "NH3_ppm", "NOX_ppm", "Alcohol_ppm", "Benzene_ppm", "Toluene_ppm",
            "Smoke_ppm", "MQ135_ppm_raw"]
FEATURE_COLS_ORIG = ["Humidity", "Temperature"] + GAS_COLS + ["Dust", "PM2.5", "PM10"]
PRINT_DECIMALS = {**{c: 2 for c in ["Humidity", "Temperature"] + GAS_COLS},
                  "Dust": 1, "PM2.5": 1, "PM10": 1}
# firmware gas curves ppm = A * (Rs/R0)^B (firmware_recording/AeroSense_recording_firmware.ino)
GAS_CURVES = {"CO2_ppm": (110.47, -2.862), "NH3_ppm": (102.2, -2.473), "NOX_ppm": (90.0, -2.5),
              "Alcohol_ppm": (170.0, -2.8), "Benzene_ppm": (150.0, -3.0),
              "Toluene_ppm": (130.0, -2.95), "Smoke_ppm": (100.0, -2.6)}
CATS = ["Good", "Moderate", "USG", "Unhealthy", "Very Unhealthy", "Hazardous"]
# 2024 EPA PM2.5 breakpoints (upper bounds, ug/m3, truncated to 0.1)
PM25_UPPER = [9.0, 35.4, 55.4, 125.4, 225.4]
W = 60                      # window length (readings, about 1 s each)
HORIZONS = [10, 30, 60, 300]
BLOCK = 600                 # block length for cross-validation and bootstrap (readings)
K = 5
N_BOOT = 2000
STATS = ["last", "mean", "min", "max", "std", "slope"]
FEATURE_SETS = {"F_PM": ["pm25"], "F_PM+TRH": ["pm25", "temp", "rh"],
                "F_full": ["pm25", "temp", "rh", "m"]}


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------ 1. provenance
def n_decimals(s: str) -> int:
    s = s.strip()
    return len(s.split(".")[1].rstrip("0")) if "." in s else 0


def provenance(raw: pd.DataFrame) -> tuple[np.ndarray, dict]:
    ok = np.ones(len(raw), bool)
    for c, d in PRINT_DECIMALS.items():
        ok &= raw[c].map(n_decimals).to_numpy() <= d
    first_bad = int(np.argmax(~ok)) if (~ok).any() else len(raw)
    later_ok = np.flatnonzero(ok[first_bad:]) + first_bad
    lead = raw.iloc[:first_bad]
    key = lead[FEATURE_COLS_ORIG].astype(str).agg("|".join, axis=1)
    later_keys = raw.iloc[later_ok][FEATURE_COLS_ORIG].astype(str).agg("|".join, axis=1)
    dup_of_recorded = int(later_keys.isin(set(key)).sum())
    lab = raw["Air_Quality_Level"]
    per_class = (pd.crosstab(lab, pd.Series(np.where(ok, "firmware-consistent", "oversampled"),
                                            index=raw.index))
                 .reindex(columns=["firmware-consistent", "oversampled"], fill_value=0))
    info = {"rows_total": int(len(raw)), "rows_firmware_consistent": int(ok.sum()),
            "rows_oversampled": int((~ok).sum()), "recorded_series_rows": first_bad,
            "firmware_consistent_rows_after_series": int(len(later_ok)),
            "of_which_exact_copies_of_series_rows": dup_of_recorded,
            "per_original_class": {k: {kk: int(vv) for kk, vv in v.items()}
                                   for k, v in per_class.to_dict("index").items()},
            "series_original_class_counts": lead["Air_Quality_Level"].value_counts().to_dict()}
    return ok, info


# ------------------------------------------------------------------ 2. signal checks
def signal_checks(rec: pd.DataFrame) -> dict:
    x = rec.astype(float)
    big = x["Dust"] >= 5
    r25, r10 = x["PM2.5"] / x["Dust"], x["PM10"] / x["Dust"]
    co2 = x["CO2_ppm"]
    with np.errstate(divide="ignore", invalid="ignore"):
        lr_co2 = np.log10(co2 / 110.47) / -2.862          # log10(Rs/R0)
        dev = {}
        for c, (a, b) in GAS_CURVES.items():
            if c == "CO2_ppm":
                continue
            v = x[c]
            sel = (v >= 1) & (co2 >= 1)
            lr = np.log10(v[sel] / a) / b
            dev[c] = float(np.nanmax(np.abs(lr - lr_co2[sel]))) if sel.any() else None
    sp = x[GAS_COLS].corr(method="spearman")
    clean = x["Dust"] <= 1.0
    return {"pm25_over_dust_median": float(r25[big].median()),
            "pm25_over_dust_p01_p99": [float(r25[big].quantile(.01)), float(r25[big].quantile(.99))],
            "pm10_over_dust_median": float(r10[big].median()),
            "pm10_over_dust_p01_p99": [float(r10[big].quantile(.01)), float(r10[big].quantile(.99))],
            "n_readings_dust_ge_5": int(big.sum()),
            "gas_spearman_min": float(sp.values[np.triu_indices(len(GAS_COLS), 1)].min()),
            "co2_equals_mq135raw_share": float((x["CO2_ppm"] == x["MQ135_ppm_raw"]).mean()),
            "max_abs_dev_log10_rs_r0_vs_co2_curve": dev,
            "co2_ppm_median_all": float(co2.median()),
            "co2_ppm_median_when_dust_le_1": float(co2[clean].median()),
            "dust_median": float(x["Dust"].median()), "dust_p95": float(x["Dust"].quantile(.95)),
            "dust_max": float(x["Dust"].max()),
            "dht_failures_both_zero": int(((x["Humidity"] == 0) & (x["Temperature"] == 0)).sum())}


# ------------------------------------------------------------------ 3. labels
def epa_cat(pm25: np.ndarray) -> np.ndarray:
    c = np.floor(np.asarray(pm25, float) * 10 + 1e-9) / 10
    return np.searchsorted(np.array(PM25_UPPER), c, side="left").astype(int)


# ------------------------------------------------------------------ fast metrics
def macro_f1_fast(y, p, labels) -> float:
    f = []
    for k in labels:
        tp = np.sum((y == k) & (p == k))
        fp = np.sum((y != k) & (p == k))
        fn = np.sum((y == k) & (p != k))
        d = 2 * tp + fp + fn
        f.append(2 * tp / d if d else 0.0)
    return float(np.mean(f))


def block_boot(y, preds: dict, blocks, labels, ref="Persistence", n=N_BOOT):
    """Point estimate, 95% percentile CI and paired difference vs ``ref`` (block bootstrap)."""
    rng = np.random.default_rng(SEED)
    ub = np.unique(blocks)
    idx_of = {b: np.flatnonzero(blocks == b) for b in ub}
    out = {k: {"macro_f1": macro_f1_fast(y, p, labels)} for k, p in preds.items()}
    reps = {k: np.empty(n) for k in preds}
    for i in range(n):
        sel = np.concatenate([idx_of[b] for b in rng.choice(ub, len(ub), replace=True)])
        for k, p in preds.items():
            reps[k][i] = macro_f1_fast(y[sel], p[sel], labels)
    for k in preds:
        out[k]["ci"] = [float(np.percentile(reps[k], 2.5)), float(np.percentile(reps[k], 97.5))]
        if ref in preds and k != ref:
            d = reps[k] - reps[ref]
            out[k]["diff_vs_" + ref] = out[k]["macro_f1"] - out[ref]["macro_f1"]
            out[k]["diff_ci"] = [float(np.percentile(d, 2.5)), float(np.percentile(d, 97.5))]
    return out


def elevated_scores(y, p):
    t, q = y >= 2, p >= 2
    tp = int(np.sum(t & q))
    return {"recall_ge_usg": tp / max(int(t.sum()), 1), "precision_ge_usg": tp / max(int(q.sum()), 1),
            "n_true_ge_usg": int(t.sum())}


# ------------------------------------------------------------------ 5. windows
def channels(rec: pd.DataFrame) -> pd.DataFrame:
    x = rec.astype(float).reset_index(drop=True)
    fail = (x["Humidity"] == 0) & (x["Temperature"] == 0)
    temp = x["Temperature"].mask(fail)
    rh = x["Humidity"].mask(fail)
    with np.errstate(divide="ignore", invalid="ignore"):
        m = np.log10(x["CO2_ppm"].where(x["CO2_ppm"] > 0) / 110.47) / -2.862
    ch = pd.DataFrame({"pm25": x["PM2.5"], "temp": temp, "rh": rh, "m": m})
    return ch.ffill()                    # causal: only past readings fill gaps


def window_features(ch: pd.DataFrame, cols, t_idx):
    feats, names = [], []
    xs = np.arange(W) - (W - 1) / 2
    for c in cols:
        v = sliding_window_view(ch[c].to_numpy(float), W)[t_idx - W + 1]
        slope = (v - v.mean(axis=1, keepdims=True)) @ xs / (xs @ xs)
        f = np.column_stack([v[:, -1], v.mean(1), v.min(1), v.max(1), v.std(1), slope])
        feats.append(f)
        names += [f"{c}_{s}" for s in STATS]
    return np.hstack(feats), names


def purge_train(t_all, h, test_mask, blocks_t):
    """Training issue times whose readings (t-W+1 .. t+h) do not overlap any test block span."""
    train = ~test_mask
    for b in np.unique(blocks_t[test_mask]):
        tt = t_all[test_mask & (blocks_t == b)]
        a, z = tt.min() - W + 1, tt.max() + h
        train &= ~((t_all + h >= a) & (t_all - W + 1 <= z))
    return train


def balanced_weights(y):
    cls, cnt = np.unique(y, return_counts=True)
    w = {c: len(y) / (len(cls) * n) for c, n in zip(cls, cnt)}
    return np.array([w[v] for v in y])


def fit_predict_tab(model, Xtr, ytr, Xte, weighted=True):
    cls = np.unique(ytr)
    if len(cls) == 1:
        return np.full(len(Xte), cls[0])
    if model == "LR":
        clf = make_pipeline(SimpleImputer(strategy="median"), StandardScaler(),
                            LogisticRegression(max_iter=3000, class_weight="balanced", C=1.0))
        clf.fit(Xtr, ytr)
        return clf.predict(Xte)
    if model == "RF":
        clf = make_pipeline(SimpleImputer(strategy="median"),
                            RandomForestClassifier(n_estimators=300, min_samples_leaf=5,
                                                   class_weight="balanced_subsample",
                                                   n_jobs=N_JOBS, random_state=SEED))
        clf.fit(Xtr, ytr)
        return clf.predict(Xte)
    enc = {c: i for i, c in enumerate(cls)}
    clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8,
                        colsample_bytree=0.8, tree_method="hist", random_state=SEED, n_jobs=N_JOBS,
                        objective="multi:softprob" if len(cls) > 2 else "binary:logistic")
    clf.fit(Xtr, np.array([enc[v] for v in ytr]),
            sample_weight=balanced_weights(ytr) if weighted else None)
    return cls[clf.predict(Xte)]


# ------------------------------------------------------------------ TensorFlow models
def tf_models(tf):
    def lstm(n_ch, n_cls):
        m = tf.keras.Sequential([tf.keras.layers.Input((W, n_ch)), tf.keras.layers.LSTM(32),
                                 tf.keras.layers.Dense(n_cls, activation="softmax")])
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
        return m

    def mlp(n_in, n_cls):
        m = tf.keras.Sequential([tf.keras.layers.Input((n_in,)),
                                 tf.keras.layers.Dense(16, activation="relu"),
                                 tf.keras.layers.Dense(8, activation="relu"),
                                 tf.keras.layers.Dense(n_cls, activation="softmax")])
        m.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss="sparse_categorical_crossentropy")
        return m
    return lstm, mlp


def tf_fit(tf, model, Xtr, ytr, epochs):
    n_val = max(int(0.15 * len(Xtr)), 1)            # last 15% (time order) for early stopping
    cw = {int(c): float(w) for c, w in zip(*np.unique(ytr, return_counts=True))}
    tot = sum(cw.values())
    cw = {c: tot / (len(cw) * n) for c, n in cw.items()}
    stop = tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True)
    model.fit(Xtr[:-n_val], ytr[:-n_val], validation_data=(Xtr[-n_val:], ytr[-n_val:]),
              epochs=epochs, batch_size=64, class_weight=cw, callbacks=[stop], verbose=0,
              shuffle=True)
    return model


def to_int8(tf, model, rep):
    conv = tf.lite.TFLiteConverter.from_keras_model(model)
    conv.optimizations = [tf.lite.Optimize.DEFAULT]

    def gen():
        for i in range(min(len(rep), 500)):
            yield [rep[i:i + 1].astype(np.float32)]
    conv.representative_dataset = gen
    conv.target_spec.supported_ops = [tf.lite.OpsSet.TFLITE_BUILTINS_INT8]
    conv.inference_input_type = tf.int8
    conv.inference_output_type = tf.int8
    return conv.convert()


def int8_predict(tf, tfl, X):
    it = tf.lite.Interpreter(model_content=tfl)
    it.allocate_tensors()
    i, o = it.get_input_details()[0], it.get_output_details()[0]
    s_in, z_in = i["quantization"]
    out = np.empty((len(X), o["shape"][-1]), np.int8)
    for k in range(len(X)):
        q = np.clip(np.round(X[k] / s_in + z_in), -128, 127).astype(np.int8)[None, :]
        it.set_tensor(i["index"], q)
        it.invoke()
        out[k] = it.get_tensor(o["index"])[0]
    return out.argmax(1)


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--no-tf", action="store_true")
    ap.add_argument("--quick", action="store_true", help="fewer bootstrap resamples (testing)")
    a = ap.parse_args()
    global N_BOOT
    if a.quick:
        N_BOOT = 200
    os.makedirs(a.out, exist_ok=True)
    np.random.seed(SEED)
    R = {"settings": {"W": W, "horizons_s": HORIZONS, "block": BLOCK, "K": K, "n_boot": N_BOOT,
                      "seed": SEED, "pm25_upper_bounds": PM25_UPPER, "categories": CATS}}

    raw = pd.read_csv(a.data, dtype=str)
    ok, prov = provenance(raw)
    R["provenance"] = prov
    n0 = prov["recorded_series_rows"]
    rec = raw.iloc[:n0][FEATURE_COLS_ORIG]
    log(f"recorded series: {n0} rows; firmware-consistent {prov['rows_firmware_consistent']}, "
        f"oversampled {prov['rows_oversampled']}")
    R["signals"] = signal_checks(rec)

    # ---------------- labels
    pm = rec["PM2.5"].astype(float).to_numpy()
    cat = epa_cat(pm)
    orig = raw.iloc[:n0]["Air_Quality_Level"].to_numpy()
    R["labels"] = {
        "epa_counts": {CATS[k]: int((cat == k).sum()) for k in range(6)},
        "orig_vs_epa_agreement": float(np.mean(
            [o == {"USG": "Unhealthy for Sensitive Groups"}.get(CATS[c], CATS[c])
             for o, c in zip(orig, cat)])),
        "crosstab_orig_x_epa": pd.crosstab(pd.Series(orig, name="original"),
                                           pd.Series([CATS[c] for c in cat], name="EPA"))
        .to_dict("index"),
        "runs_ge_usg": int(np.sum(np.diff((cat >= 2).astype(int)) == 1) + int(cat[0] >= 2))}
    label_set = [k for k in range(6) if (cat == k).sum() > 0]
    R["labels"]["label_set"] = [CATS[k] for k in label_set]

    # ---------------- 4. leaky reproductions
    log("leaky reproductions")
    leaky = {}
    Xall = raw[FEATURE_COLS_ORIG].astype(float).to_numpy()
    yall = raw["Air_Quality_Level"].to_numpy()
    cls_all = np.unique(yall)
    enc = {c: i for i, c in enumerate(cls_all)}
    yi = np.array([enc[v] for v in yall])
    Xtr, Xte, ytr, yte = train_test_split(Xall, yi, test_size=0.2, stratify=yi, random_state=SEED)
    xgb = XGBClassifier(n_estimators=400, max_depth=6, learning_rate=0.1, tree_method="hist",
                        random_state=SEED, n_jobs=N_JOBS)
    xgb.fit(Xtr, ytr)
    p = xgb.predict(Xte)
    leaky["L1_original_protocol"] = {
        "description": "all 24,269 rows incl. oversampled, original 7 labels, stratified random "
                       "80/20, XGBoost on the 13 columns",
        "accuracy": accuracy_score(yte, p), "macro_f1": f1_score(yte, p, average="macro"),
        "n_test": int(len(yte)), "test_rows_oversampled": int((~ok[
            train_test_split(np.arange(len(raw)), test_size=0.2, stratify=yi,
                             random_state=SEED)[1]]).sum())}
    Xr = rec.astype(float).to_numpy()
    yr = np.array([enc[v] for v in orig])
    Xtr, Xte, ytr, yte = train_test_split(Xr, yr, test_size=0.2, stratify=yr, random_state=SEED)
    cl = np.unique(ytr)
    e2 = {c: i for i, c in enumerate(cl)}
    xgb.fit(Xtr, np.array([e2[v] for v in ytr]))
    p = cl[xgb.predict(Xte)]
    leaky["L2_recorded_random_split_original_labels"] = {
        "accuracy": accuracy_score(yte, p), "macro_f1": f1_score(yte, p, average="macro"),
        "n_test": int(len(yte))}
    Xtr, Xte, ytr, yte = train_test_split(Xr, cat, test_size=0.2, stratify=cat, random_state=SEED)
    cl = np.unique(ytr)
    e3 = {c: i for i, c in enumerate(cl)}
    xgb.fit(Xtr, np.array([e3[v] for v in ytr]))
    p = cl[xgb.predict(Xte)]
    leaky["L3_recorded_random_split_current_EPA_category"] = {
        "accuracy": accuracy_score(yte, p), "macro_f1": f1_score(yte, p, average="macro",
                                                                 labels=label_set),
        "note": "the label is a deterministic function of the PM2.5 input column"}
    R["leaky"] = leaky

    # ---------------- 5. forecasting
    ch = channels(rec)
    t_all_full = np.arange(W - 1, n0)
    valid_hist = ~np.isnan(sliding_window_view(ch[["pm25", "temp", "rh", "m"]].to_numpy(float)
                                               .sum(1), W)).any(1)
    res, oof_store = {}, {}
    use_tf = not a.no_tf
    tf = None
    if use_tf:
        try:
            import tensorflow as tf  # noqa: F811
            tf.random.set_seed(SEED)
            tf.config.threading.set_inter_op_parallelism_threads(4)
            lstm_f, mlp_f = tf_models(tf)
            R["tensorflow"] = tf.__version__
        except Exception as exc:   # noqa: BLE001
            log(f"TensorFlow not available: {exc}")
            use_tf = False
            R["tensorflow"] = f"not available: {exc}"
    int8_cv = {}
    for h in HORIZONS:
        t_ok = t_all_full[(t_all_full + h <= n0 - 1) & valid_hist[: len(t_all_full)]]
        y = cat[t_ok + h]
        pers = cat[t_ok]
        blocks_t = t_ok // BLOCK
        ub = np.unique(blocks_t)
        fold_of_block = {b: i % K for i, b in enumerate(ub)}
        fold = np.array([fold_of_block[b] for b in blocks_t])
        preds = {"Persistence": pers}
        Xs = {fs: window_features(ch, cols, t_ok)[0] for fs, cols in FEATURE_SETS.items()}
        for fs, X in Xs.items():
            for mdl in ["LR", "RF", "XGBoost"]:
                p = np.empty(len(y), int)
                for k in range(K):
                    te = fold == k
                    tr = purge_train(t_ok, h, te, blocks_t)
                    p[te] = fit_predict_tab(mdl, X[tr], y[tr], X[te])
                preds[f"{mdl} {fs}"] = p
            if fs in ("F_PM", "F_full"):          # sensitivity: no class weights
                p = np.empty(len(y), int)
                for k in range(K):
                    te = fold == k
                    tr = purge_train(t_ok, h, te, blocks_t)
                    p[te] = fit_predict_tab("XGBoost", X[tr], y[tr], X[te], weighted=False)
                preds[f"XGBoost {fs} (unweighted)"] = p
            log(f"h={h}s {fs}: LR/RF/XGBoost done")
        if use_tf:
            seq_all = sliding_window_view(ch[["pm25", "temp", "rh", "m"]].to_numpy(float), W,
                                          axis=0)[t_ok - W + 1].transpose(0, 2, 1)
            p_l, p_m, p_q = (np.empty(len(y), int) for _ in range(3))
            Xf = Xs["F_full"]
            for k in range(K):
                te = fold == k
                tr = purge_train(t_ok, h, te, blocks_t)
                mu = seq_all[tr].reshape(-1, 4).mean(0)
                sd = seq_all[tr].reshape(-1, 4).std(0) + 1e-9
                ml = tf_fit(tf, lstm_f(4, 6), (seq_all[tr] - mu) / sd, y[tr], 25)
                p_l[te] = ml.predict((seq_all[te] - mu) / sd, verbose=0).argmax(1)
                fm, fs_ = Xf[tr].mean(0), Xf[tr].std(0) + 1e-9
                mm = tf_fit(tf, mlp_f(Xf.shape[1], 6), (Xf[tr] - fm) / fs_, y[tr], 60)
                p_m[te] = mm.predict((Xf[te] - fm) / fs_, verbose=0).argmax(1)
                tfl = to_int8(tf, mm, ((Xf[tr] - fm) / fs_).astype(np.float32))
                p_q[te] = int8_predict(tf, tfl, ((Xf[te] - fm) / fs_).astype(np.float32))
            preds["LSTM F_full"] = p_l
            preds["MLP F_full (float32)"] = p_m
            preds["MLP F_full (int8)"] = p_q
            int8_cv[h] = float(np.mean(p_m == p_q))
            log(f"h={h}s LSTM/MLP/int8 done")
        b = block_boot(y, preds, blocks_t, label_set)
        for k, p in preds.items():
            b[k].update(elevated_scores(y, p))
            b[k]["accuracy"] = float(np.mean(y == p))
        # feature-set comparisons (paired) for XGBoost
        fsd = {}
        for m in ["LR", "RF", "XGBoost"]:
            pair = {"A": preds[f"{m} F_full"], "B": preds[f"{m} F_PM+TRH"], "C": preds[f"{m} F_PM"]}
            bb = block_boot(y, {"F_full": pair["A"], "F_PM+TRH": pair["B"], "F_PM": pair["C"]},
                            blocks_t, label_set, ref="F_PM+TRH")
            bc = block_boot(y, {"F_PM+TRH": pair["B"], "F_PM": pair["C"]}, blocks_t, label_set,
                            ref="F_PM")
            fsd[m] = {"F_full_minus_F_PM+TRH": [bb["F_full"]["diff_vs_F_PM+TRH"],
                                                *bb["F_full"]["diff_ci"]],
                      "F_PM+TRH_minus_F_PM": [bc["F_PM+TRH"]["diff_vs_F_PM"],
                                              *bc["F_PM+TRH"]["diff_ci"]]}
        res[h] = {"n_windows": int(len(y)), "n_blocks": int(len(ub)),
                  "target_counts": {CATS[k]: int((y == k).sum()) for k in range(6)},
                  "models": b, "feature_set_differences": fsd}
        oof_store[h] = (t_ok, y, preds)
    R["forecast_blocked_cv"] = {str(h): v for h, v in res.items()}
    R["int8_vs_float_agreement_cv"] = {str(h): v for h, v in int8_cv.items()}

    # ---------------- leaky variants of the forecasting task (h = 60 s, F_full, XGBoost)
    h = 60
    t_ok, y, preds = oof_store[h]
    X = window_features(ch, FEATURE_SETS["F_full"], t_ok)[0]
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, stratify=y, random_state=SEED)
    p = fit_predict_tab("XGBoost", Xtr, ytr, Xte)
    leaky["L4_forecast_h60_random_split"] = {"macro_f1": macro_f1_fast(yte, p, label_set),
                                             "accuracy": float(np.mean(p == yte))}
    try:
        from imblearn.over_sampling import SMOTE
        Xs_, ys_ = SMOTE(random_state=SEED, k_neighbors=3).fit_resample(X, y)
        Xtr, Xte, ytr, yte = train_test_split(Xs_, ys_, test_size=0.2, stratify=ys_,
                                              random_state=SEED)
        p = fit_predict_tab("XGBoost", Xtr, ytr, Xte)
        leaky["L5_forecast_h60_smote_then_random_split"] = {
            "macro_f1": macro_f1_fast(yte, p, label_set), "accuracy": float(np.mean(p == yte))}
    except Exception as exc:   # noqa: BLE001
        leaky["L5_forecast_h60_smote_then_random_split"] = {"error": str(exc)}
    leaky["blocked_cv_reference_h60_XGBoost_F_full"] = res[60]["models"]["XGBoost F_full"]
    leaky["blocked_cv_reference_h60_Persistence"] = res[60]["models"]["Persistence"]
    R["leaky"] = leaky

    # ---------------- 6. deployment int8 model (h = 60 s, F_full)
    if use_tf:
        fm, fs_ = X.mean(0), X.std(0) + 1e-9
        Z = ((X - fm) / fs_).astype(np.float32)
        mm = tf_fit(tf, mlp_f(X.shape[1], 6), Z, y, 60)
        tfl = to_int8(tf, mm, Z)
        pf = mm.predict(Z, verbose=0).argmax(1)
        pq = int8_predict(tf, tfl, Z)
        with open(os.path.join(a.out, "mlp_int8.tflite"), "wb") as f:
            f.write(tfl)
        with open(os.path.join(a.out, "model_data.h"), "w") as f:
            f.write("// int8 MLP (F_full, h = 60 s) generated by aerosense_reanalysis.py\n")
            f.write("#pragma once\n#include <stdint.h>\n")
            f.write(f"const unsigned int g_model_len = {len(tfl)};\n")
            f.write("alignas(16) const unsigned char g_model[] = {\n")
            for i in range(0, len(tfl), 16):
                f.write("  " + ", ".join(f"0x{v:02x}" for v in tfl[i:i + 16]) + ",\n")
            f.write("};\n")
        np.savetxt(os.path.join(a.out, "mlp_standardization.csv"), np.vstack([fm, fs_]),
                   delimiter=",", header="row 1 = means, row 2 = SDs of the 24 F_full features")
        R["tinyml"] = {"tflite_bytes": len(tfl), "n_params": int(mm.count_params()),
                       "n_inputs": int(X.shape[1]),
                       "float_int8_agreement_all_windows": float(np.mean(pf == pq)),
                       "note": "deployment model trained on all windows; footprint compiled "
                               "separately (firmware_footprint/); latency measured on the device separately "
                               "(device_benchmark/, results/device_benchmark.json)"}

    # ---------------- figures and tables
    try:
        make_figures(a.out, rec, ch, cat, R)
    except Exception as exc:   # noqa: BLE001
        log(f"figures failed: {exc}")
    with open(os.path.join(a.out, "results.json"), "w", encoding="utf-8") as f:
        json.dump(R, f, indent=1, default=float)
    rows = []
    for hh, v in R["forecast_blocked_cv"].items():
        for m, s in v["models"].items():
            rows.append({"horizon_s": int(hh), "model": m, "macro_f1": s["macro_f1"],
                         "ci_lo": s["ci"][0], "ci_hi": s["ci"][1],
                         "diff_vs_persistence": s.get("diff_vs_Persistence"),
                         "diff_lo": (s.get("diff_ci") or [None, None])[0],
                         "diff_hi": (s.get("diff_ci") or [None, None])[1],
                         "accuracy": s["accuracy"], "recall_ge_usg": s["recall_ge_usg"],
                         "precision_ge_usg": s["precision_ge_usg"]})
    pd.DataFrame(rows).to_csv(os.path.join(a.out, "table_forecast_blocked_cv.csv"), index=False)
    log("done")


def make_figures(out, rec, ch, cat, R):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.family": "Arial", "font.size": 8, "savefig.dpi": 600})
    x = rec.astype(float).reset_index(drop=True)
    t = np.arange(len(x)) / 60.0
    cols = ["#2E7D32", "#F9A825", "#EF6C00", "#C62828", "#6A1B9A", "#4E342E"]
    fig, ax = plt.subplots(3, 1, figsize=(6.7, 5.2), sharex=True,
                           gridspec_kw={"height_ratios": [2, 1.2, 1.2]})
    for k in range(6):
        sel = cat == k
        ax[0].scatter(t[sel], x["PM2.5"][sel], s=1.2, color=cols[k], label=CATS[k], lw=0)
    ax[0].set_yscale("symlog", linthresh=1)
    ax[0].set_ylabel("PM$_{2.5}$-equivalent\n(µg/m³, dust × 0.65)")
    ax[0].legend(markerscale=6, fontsize=6.5, ncol=6, loc="lower center", bbox_to_anchor=(0.5, 1.0),
                 frameon=False, handletextpad=0.2, columnspacing=0.9)
    ax[1].plot(t, ch["m"], lw=0.5, color="#1565C0")
    ax[1].set_ylabel("MQ-135\nlog$_{10}$(R$_S$/R$_0$)")
    ax[2].plot(t, ch["temp"], lw=0.6, color="#B71C1C", label="T (°C)")
    ax[2].plot(t, ch["rh"], lw=0.6, color="#0D47A1", label="RH (%)")
    ax[2].legend(fontsize=6.5, frameon=False, ncol=2)
    ax[2].set_xlabel("Reading index / 60 (≈ minutes of recording)")
    for a_ in ax:
        a_.grid(alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_series.png"))
    plt.close(fig)

    fig, ax = plt.subplots(1, 2, figsize=(6.7, 2.8))
    co2 = x["CO2_ppm"]
    for c, mk in zip(["NH3_ppm", "Alcohol_ppm", "Benzene_ppm", "Smoke_ppm"], "os^d"):
        ax[0].loglog(co2, x[c], mk, ms=1.5, alpha=0.5, label=c.replace("_ppm", ""))
    ax[0].set_xlabel("CO$_2$ \"ppm\" column")
    ax[0].set_ylabel("other gas \"ppm\" columns")
    ax[0].legend(markerscale=3, fontsize=6.5, frameon=False)
    ax[0].set_title("(a) MQ-135 columns", fontsize=8)
    ax[1].plot(x["Dust"], x["PM2.5"], ".", ms=1.5, label="PM$_{2.5}$")
    ax[1].plot(x["Dust"], x["PM10"], ".", ms=1.5, label="PM$_{10}$")
    ax[1].set_xlabel("Dust column (µg/m³)")
    ax[1].set_ylabel("PM columns (µg/m³)")
    ax[1].legend(markerscale=4, fontsize=6.5, frameon=False)
    ax[1].set_title("(b) particle columns", fontsize=8)
    for a_ in ax:
        a_.grid(alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_redundancy.png"))
    plt.close(fig)

    fc = R["forecast_blocked_cv"]
    hs = [int(h) for h in fc]
    fig, ax = plt.subplots(figsize=(4.6, 3.0))
    for m, st in [("Persistence", "k-o"), ("LR F_full", "-s"), ("RF F_full", "-^"),
                  ("XGBoost F_full", "-D"), ("LSTM F_full", "-v"), ("MLP F_full (int8)", "--x")]:
        if m not in fc[str(hs[0])]["models"]:
            continue
        v = [fc[str(h)]["models"][m]["macro_f1"] for h in hs]
        lo = [fc[str(h)]["models"][m]["ci"][0] for h in hs]
        hi = [fc[str(h)]["models"][m]["ci"][1] for h in hs]
        ax.errorbar(hs, v, yerr=[np.subtract(v, lo), np.subtract(hi, v)], fmt=st, ms=3.5,
                    lw=1, capsize=2, label=m.replace(" F_full", ""))
    ax.set_xscale("log")
    ax.set_xticks(hs)
    ax.set_xticklabels([str(h) for h in hs])
    ax.set_xlabel("Forecast horizon h (s)")
    ax.set_ylabel("Macro-F1 (blocked CV, 95% CI)")
    ax.legend(fontsize=6.5, frameon=False)
    ax.grid(alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_horizon.png"))
    plt.close(fig)

    L = R["leaky"]
    names = ["Previous protocol\n(oversampled, random split,\ncurrent class)",
             "Recorded rows,\nrandom split,\ncurrent class",
             "Forecast h = 60 s,\nSMOTE + random split",
             "Forecast h = 60 s,\nrandom split",
             "Forecast h = 60 s,\nblocked CV (XGBoost)",
             "Forecast h = 60 s,\nblocked CV (persistence)"]
    vals = [L["L1_original_protocol"]["macro_f1"],
            L["L2_recorded_random_split_original_labels"]["macro_f1"],
            L["L5_forecast_h60_smote_then_random_split"].get("macro_f1", np.nan),
            L["L4_forecast_h60_random_split"]["macro_f1"],
            L["blocked_cv_reference_h60_XGBoost_F_full"]["macro_f1"],
            L["blocked_cv_reference_h60_Persistence"]["macro_f1"]]
    fig, ax = plt.subplots(figsize=(6.7, 2.8))
    bars = ax.bar(range(len(vals)), vals, color=["#9E9E9E"] * 4 + ["#1565C0", "#424242"])
    for b_, v in zip(bars, vals):
        ax.text(b_.get_x() + b_.get_width() / 2, v + 0.01, f"{v:.2f}", ha="center", fontsize=7)
    ax.set_xticks(range(len(vals)))
    ax.set_xticklabels(names, fontsize=6.3)
    ax.set_ylabel("Macro-F1")
    ax.set_ylim(0, 1.08)
    ax.grid(axis="y", alpha=0.3, lw=0.4)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fig_inflation.png"))
    plt.close(fig)


def figures_only(data, out):
    """Redraw the figures from an existing results.json (no re-fitting)."""
    raw = pd.read_csv(data, dtype=str)
    R = json.load(open(os.path.join(out, "results.json"), encoding="utf-8"))
    rec = raw.iloc[:R["provenance"]["recorded_series_rows"]][FEATURE_COLS_ORIG]
    make_figures(out, rec, channels(rec), epa_cat(rec["PM2.5"].astype(float).to_numpy()), R)


if __name__ == "__main__":
    import sys
    if "--figures-only" in sys.argv:
        figures_only(sys.argv[sys.argv.index("--data") + 1], sys.argv[sys.argv.index("--out") + 1])
    else:
        main()
