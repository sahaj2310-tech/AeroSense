"""XGBoost (hist) gives different results for different thread counts: python thread_count_check.py 1 8 16"""
import sys, numpy as np, pandas as pd
import aerosense_reanalysis as A
from numpy.lib.stride_tricks import sliding_window_view
from xgboost import XGBClassifier

raw = pd.read_csv("data/Sensor_Dataset.csv", dtype=str)
_, prov = A.provenance(raw)
rec = raw.iloc[:prov["recorded_series_rows"]][A.FEATURE_COLS_ORIG]
ch = A.channels(rec)
cat = A.epa_cat(rec["PM2.5"].astype(float).to_numpy())
n0 = len(rec); h = 60
labels = [k for k in range(6) if (cat == k).sum() > 0]
t_full = np.arange(A.W - 1, n0)
valid = ~np.isnan(sliding_window_view(ch[["pm25", "temp", "rh", "m"]].to_numpy(float).sum(1), A.W)).any(1)
t_ok = t_full[(t_full + h <= n0 - 1) & valid[:len(t_full)]]
y = cat[t_ok + h]; blocks = t_ok // A.BLOCK; ub = np.unique(blocks)
fold = np.array([{b: i % A.K for i, b in enumerate(ub)}[b] for b in blocks])
X = A.window_features(ch, A.FEATURE_SETS["F_full"], t_ok)[0]

def run(nj):
    p = np.empty(len(y), int)
    for k in range(A.K):
        te = fold == k; tr = A.purge_train(t_ok, h, te, blocks)
        cls = np.unique(y[tr]); enc = {c: i for i, c in enumerate(cls)}
        clf = XGBClassifier(n_estimators=300, max_depth=4, learning_rate=0.1, subsample=0.8, colsample_bytree=0.8,
                            tree_method="hist", random_state=A.SEED, n_jobs=nj, objective="multi:softprob")
        clf.fit(X[tr], np.array([enc[v] for v in y[tr]]), sample_weight=A.balanced_weights(y[tr]))
        p[te] = cls[clf.predict(X[te])]
    return A.macro_f1_fast(y, p, labels), p

for nj in [int(a) for a in sys.argv[1:]]:
    f, p = run(nj)
    print(f"n_jobs={nj}: macro-F1 {f:.4f}  hash {hash(p.tobytes()) % 10**8}")
import numpy, sklearn, xgboost, pandas
print("numpy", numpy.__version__, "pandas", pandas.__version__, "sklearn", sklearn.__version__, "xgboost", xgboost.__version__, "py", sys.version.split()[0])
