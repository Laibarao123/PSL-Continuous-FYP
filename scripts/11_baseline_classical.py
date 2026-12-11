"""
11_baseline_classical.py - Classical baseline: 40 sentences ki classification (Phase 3, Step 1)

Ye script kya karti hai:
  1. data_loader se 636 include=True videos (trimmed, hand-shape clipped, pose z ke saath).
  2. Har video ko ek fixed-length vector banati hai: har feature (392 columns) ka time par
     mean, std, min, max -> 392 x 4 = 1568 numbers. (Waqt ki tarteeb ka pata nahi chalta,
     is liye ye "sequence model" ke muqable ka simple baseline hai.)
  3. Do models (random_state=42, hyper-parameters default; test data par koi tuning nahi):
       - SVM (RBF kernel), StandardScaler ke saath Pipeline mein: scaler sirf training data
         par fit hota hai, is liye test signer ki maloomat leak nahi hoti.
       - Random Forest, 500 trees.
  4. Do evaluation settings:
       - LOSO (Leave-One-Signer-Out): 4 folds, har dafa ek signer (S03/S04/S07/S08) test,
         baqi 3 train. Ye "naye signer" par performance batata hai (asal maqsad).
       - Signer-dependent: sab signers ke T1-T3 train, T4 test.
  5. Results reports/results/phase3/svm/ aur rf/ mein (results_utils), aur comparison.md.
  Deterministic hai, is liye ek hi "seed" (std = 0).

Chalane ka tareeqa:  venv\\Scripts\\python.exe scripts\\11_baseline_classical.py
"""
import sys
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from data_loader import load_dataset, loso_folds, take_split
from results_utils import evaluate, RESULTS_DIR

sys.stdout.reconfigure(encoding="utf-8")
SEED = 42


def stats_features(X):
    return np.stack([np.concatenate([a.mean(0), a.std(0), a.min(0), a.max(0)]) for a in X])


def make_models():
    return {"svm": ("SVM (RBF, stats)", lambda: make_pipeline(StandardScaler(), SVC(kernel="rbf", random_state=SEED))),
            "rf": ("Random Forest (500, stats)",
                   lambda: RandomForestClassifier(n_estimators=500, random_state=SEED, n_jobs=-1))}


def main():
    t0 = time.time()
    ds = load_dataset(drop_pose_z=False)
    F = stats_features(ds.X)
    y, signers, meta = ds.y, ds.signers, ds.meta
    print(f"{len(y)} videos, {len(ds.sentences)} classes, stats features {F.shape}")
    for key, (title, build) in make_models().items():
        rows = []
        for test_signer, tr, te in loso_folds(signers):
            m = build().fit(F[tr], y[tr])
            p = m.predict(F[te])
            print(f"  {key} LOSO test {test_signer}: acc {100 * (p == y[te]).mean():.2f}%", flush=True)
            rows += [{"video_id": v, "setting": "LOSO", "seed": SEED, "test_signer": test_signer,
                      "y_true": a, "y_pred": b} for v, a, b in zip(meta["video_id"][te], y[te], p)]
        tr, te = take_split(meta)
        m = build().fit(F[tr], y[tr])
        p = m.predict(F[te])
        print(f"  {key} signer-dependent (T4 test): acc {100 * (p == y[te]).mean():.2f}%", flush=True)
        rows += [{"video_id": v, "setting": "signer_dep_T4", "seed": SEED, "test_signer": s,
                  "y_true": a, "y_pred": b}
                 for v, s, a, b in zip(meta["video_id"][te], signers[te], y[te], p)]
        txt = evaluate(pd.DataFrame(rows), ds, key, title)
        print(txt.split("\n\nPer test signer")[0])
    print(f"\nWaqt: {time.time() - t0:.0f}s | results: {RESULTS_DIR}")


if __name__ == "__main__":
    main()
