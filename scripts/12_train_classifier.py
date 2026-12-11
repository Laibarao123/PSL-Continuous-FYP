"""
12_train_classifier.py - BiGRU sentence classifier, 40 classes (Phase 3, Step 2)

Ye script kya karti hai:
  INPUT
   - data_loader se 636 include=True videos (trimmed, hand-shape clipped; --drop-pose-z par
     pose z columns hat jate hain).
   - Har trimmed sequence ko 64 frames par linear interpolation se resample kiya jata hai
     (SIRF is classifier ke liye; CTC model ke liye variable length hi rahegi).
   - Velocity features: frame-to-frame farq (x[t] - x[t-1]) -> input = [position, velocity].
   - Standardization (mean/std) SIRF training data se nikalti hai aur val/test par wahi lagti hai.
     Std ka floor (positions 0.01, velocity 0.001) aur +-10 clip: lagbhag constant columns
     (maslan haath ke wrist ka z) chhote std se divide ho kar bohat bare na ho jayein.
  AUGMENTATION (sirf training samples par, har epoch naya):
   - frame drop (~10% frames hata kar resample), time-warp (random smooth speed change),
   - rotation +-10 deg (x-y plane, shoulder center ke gird), scale 0.9-1.1, shift +-0.05,
   - Gaussian noise (0.01) sirf position features par; velocity noise se pehle nikalti hai
     (warna noise velocity ko dhak leta hai aur model nahi seekhta). Missing (zero) points
     zero hi rehte hain.
   - Mirror NAHI: left/right haath ka farq sign ka hissa hai.
  MODEL
   - Linear(D -> 128) + LayerNorm + ReLU + Dropout -> BiGRU (2 layers, hidden 128, dropout 0.3)
     -> time par mean + max pooling -> Dropout -> Linear(40). Loss: cross-entropy + label
     smoothing 0.1, optimizer AdamW.
  PROTOCOL (LOSO, test signer kabhi model chunne mein use nahi hota)
   - Har fold: test signer = S03/S04/S07/S08. Baqi 3 mein se 1 validation signer (cyclic:
     test S03 -> val S04, S04 -> S07, S07 -> S08, S08 -> S03), 2 signers par train.
     Early stopping (patience 25) validation accuracy par -> best epoch.
   - Phir naya model (same seed) 3 signers par best epoch tak retrain, aur test signer par
     sirf EK dafa test.
   - --no-val ("train/test only, fixed epochs" setting): validation signer NAHI. Har fold mein
     3 signers par train, 1 par test; early stopping nahi, training --epochs (default 60) tak
     fixed chalti hai aur AAKHRI epoch ka model test hota hai. Test signer kisi faisle (epoch
     chunna waghera) mein use nahi hota. Results: bigru_noval/ (ya bigru_noval_no_pose_z/).
   - Har (seed, fold) ek "job" hai; jobs parallel processes mein chalte hain (--workers).
     Har job ka result jobs/ folder mein save hota hai (resume: dobara chalane par bane hue
     jobs skip).
  RESULTS: reports/results/phase3/bigru/ (ya bigru_no_pose_z/), comparison.md update.

Chalane ka tareeqa:
  venv\\Scripts\\python.exe scripts\\12_train_classifier.py                 (3 seeds, pose z ke saath)
  venv\\Scripts\\python.exe scripts\\12_train_classifier.py --drop-pose-z
  venv\\Scripts\\python.exe scripts\\12_train_classifier.py --no-val [--epochs 60] [--drop-pose-z]
  --seeds N  --max-epochs N  --workers N  --quick (1 seed, 10 epochs, sirf test; alag folder)
"""
import argparse
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

import numpy as np
import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
SEQ_LEN = 64
PATIENCE = 25
BATCH = 32
LR = 1e-3
WD = 1e-2
SD_FLOOR_POS, SD_FLOOR_VEL, CLIP_Z = 1e-2, 1e-3, 10.0
VAL_OF = {"S03": "S04", "S04": "S07", "S07": "S08", "S08": "S03"}


# ---------------------------------------------------------------- data helpers
def coord_groups(names):
    """(x_idx, y_idx, is_body) per point: body = pose/hands/face (shift lagta hai); hand-shape = sirf rotate/scale."""
    xs, ys, body = [], [], []
    col = {n: i for i, n in enumerate(names)}
    for n in names:
        if n.endswith("_x"):
            base = n[:-2]
            xs.append(col[n])
            ys.append(col[base + "_y"])
            body.append(not n.startswith(("lhshape_", "rhshape_")))
    return np.array(xs), np.array(ys), np.array(body)


def resample(a, n=SEQ_LEN, positions=None):
    """(T, D) -> (n, D) linear interpolation. positions (0..1) di hon to unhi par sample."""
    T = len(a)
    if positions is None:
        positions = np.linspace(0, 1, n)
    t = positions * (T - 1)
    i0 = np.floor(t).astype(int)
    i1 = np.minimum(i0 + 1, T - 1)
    w = (t - i0)[:, None]
    out = (1 - w) * a[i0] + w * a[i1]
    # flags/missing parts: jahan dono taraf ke frames mein se koi zero ho, nearest frame lo
    nearest = a[np.where(w[:, 0] < 0.5, i0, i1)]
    zero_mix = (a[i0] == 0) | (a[i1] == 0)
    out[zero_mix] = nearest[zero_mix]
    return out.astype(np.float32)


def augment(a, rng, gx, gy, body):
    """a: trimmed (T, D) raw sequence -> augmented (SEQ_LEN, D)."""
    T = len(a)
    if T > 10 and rng.random() < 0.5:                          # frame drop
        keep = rng.random(T) > 0.1
        keep[0] = keep[-1] = True
        a = a[keep]
    u = np.linspace(0, 1, SEQ_LEN)                              # time-warp
    amp = rng.uniform(-0.25, 0.25) / math.pi                    # |amp| < 1/pi -> monotonic
    pos = np.clip(u + amp * np.sin(math.pi * u), 0, 1)
    x = resample(a, positions=pos)
    present = (x[:, gx] != 0) | (x[:, gy] != 0)
    th = np.deg2rad(rng.uniform(-10, 10))                       # rotation
    s = rng.uniform(0.9, 1.1)                                   # scale
    c, sn = math.cos(th), math.sin(th)
    px, py = x[:, gx].copy(), x[:, gy].copy()
    nx, ny = s * (c * px - sn * py), s * (sn * px + c * py)
    shift = rng.uniform(-0.05, 0.05, 2)                         # shift (sirf body points)
    nx[:, body] += shift[0]
    ny[:, body] += shift[1]
    x[:, gx] = np.where(present, nx, 0)
    x[:, gy] = np.where(present, ny, 0)
    return x


def fit_scaler(train_seqs):
    """Training data se mean/std. Std ka floor: positions 0.01, velocity 0.001.
    Wajah: kuch columns lagbhag constant hain (maslan haath ke wrist ka z hamesha ~0, std ~1e-6);
    floor ke baghair 0.01 ka augmentation noise /1e-6 = hazaron ban jata hai aur training
    tabah ho jati hai (ye bug test mein pakra gaya)."""
    f = train_seqs.reshape(-1, train_seqs.shape[-1])
    D = f.shape[1] // 2
    floor = np.r_[np.full(D, SD_FLOOR_POS), np.full(D, SD_FLOOR_VEL)]
    return f.mean(0), np.maximum(f.std(0), floor)


def with_velocity(x):
    v = np.zeros_like(x)
    v[1:] = x[1:] - x[:-1]
    return np.concatenate([x, v], axis=-1)


def augmented_input(a, rng, gx, gy, body):
    """Augment -> velocity -> noise SIRF position half par (non-zero values).
    Velocity noise se PEHLE nikalti hai, taake per-frame noise ka farq velocity ke chhote
    signal (std ~0.005-0.02) ko na dhake."""
    xv = with_velocity(augment(a, rng, gx, gy, body))
    D = xv.shape[1] // 2
    pos = xv[:, :D]
    noise = rng.normal(0, 0.01, pos.shape).astype(np.float32)
    xv[:, :D] = np.where(pos != 0, pos + noise, pos)
    return xv


# ---------------------------------------------------------------- model
def build_model(d_in, n_cls):
    import torch.nn as nn
    import torch

    class BiGRU(nn.Module):
        def __init__(self):
            super().__init__()
            self.proj = nn.Sequential(nn.Linear(d_in, 128), nn.LayerNorm(128), nn.ReLU(), nn.Dropout(0.2))
            self.gru = nn.GRU(128, 128, num_layers=2, batch_first=True, bidirectional=True, dropout=0.3)
            self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, n_cls))

        def forward(self, x):
            h, _ = self.gru(self.proj(x))
            return self.head(torch.cat([h.mean(1), h.amax(1)], dim=-1))

    return BiGRU()


def train_job(job):
    """Ek (seed, test signer) job: val se best epoch -> 3 signers par retrain -> test."""
    import torch
    import torch.nn as nn
    torch.set_num_threads(job["threads"])
    from data_loader import load_dataset

    t0 = time.time()
    seed, test_s, max_ep = job["seed"], job["test_signer"], job["max_epochs"]
    ds = load_dataset(drop_pose_z=job["drop_pose_z"])
    signers, y = ds.signers, ds.y
    gx, gy, body = coord_groups(ds.feature_names)
    val_s = VAL_OF[test_s]
    tr_idx = np.where((signers != test_s) & (signers != val_s))[0]
    val_idx = np.where(signers == val_s)[0]
    full_idx = np.where(signers != test_s)[0]
    te_idx = np.where(signers == test_s)[0]
    clean = np.stack([with_velocity(resample(a)) for a in ds.X])      # (N, 64, 2D), augmentation ke baghair

    def run(train_idx, eval_idx, epochs, early_stop):
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        mu, sd = fit_scaler(clean[train_idx])
        norm = lambda z: torch.from_numpy(np.clip((z - mu) / sd, -CLIP_Z, CLIP_Z).astype(np.float32))
        model = build_model(clean.shape[-1], len(ds.sentences))
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=WD)
        lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
        Xe = norm(clean[eval_idx]) if eval_idx is not None else None
        best = (-1, 1e9, 0)  # (acc, loss, epoch)
        bad = 0
        for ep in range(1, epochs + 1):
            model.train()
            order = rng.permutation(train_idx)
            for b in range(0, len(order), BATCH):
                ids = order[b:b + BATCH]
                xb = norm(np.stack([augmented_input(ds.X[i], rng, gx, gy, body) for i in ids]))
                loss = lossf(model(xb), torch.from_numpy(y[ids]))
                opt.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step()
            if early_stop:
                model.eval()
                with torch.no_grad():
                    lo = model(Xe)
                    vl = lossf(lo, torch.from_numpy(y[eval_idx])).item()
                    va = (lo.argmax(1).numpy() == y[eval_idx]).mean()
                if va > best[0] or (va == best[0] and vl < best[1]):
                    best, bad = (va, vl, ep), 0
                else:
                    bad += 1
                    if bad >= PATIENCE:
                        break
        return model, norm, best, ep

    if job["no_val"]:
        # train/test only, fixed epochs: 3 signers par max_ep epochs, AAKHRI epoch ka model test.
        # Koi validation nahi; test signer kisi faisle mein use nahi hota.
        val_s, best, best_ep = "-", (float("nan"), None, max_ep), max_ep
        model, norm, _, stopped = run(full_idx, None, max_ep, False)
    else:
        _, _, best, stopped = run(tr_idx, val_idx, max_ep, True)
        best_ep = max(best[2], 1)
        model, norm, _, _ = run(full_idx, None, best_ep, False)
    model.eval()
    with torch.no_grad():
        pred = model(norm(clean[te_idx])).argmax(1).numpy()
    acc = (pred == y[te_idx]).mean()
    rows = pd.DataFrame({"video_id": ds.meta["video_id"].to_numpy()[te_idx], "setting": "LOSO", "seed": seed,
                         "test_signer": test_s, "y_true": y[te_idx], "y_pred": pred})
    rows.to_csv(job["out"], index=False)
    return {"seed": seed, "test": test_s, "val": val_s, "val_acc": best[0], "best_epoch": best_ep,
            "stopped": stopped, "test_acc": acc, "secs": time.time() - t0}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--max-epochs", type=int, default=150)
    ap.add_argument("--drop-pose-z", action="store_true")
    ap.add_argument("--quick", action="store_true", help="1 seed, 10 epochs (sirf test)")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--threads", type=int, default=1, help="torch threads per job")
    ap.add_argument("--no-val", action="store_true",
                    help="train/test only, fixed epochs: validation signer nahi, early stopping nahi")
    ap.add_argument("--epochs", type=int, default=60, help="--no-val mein fixed epochs")
    args = ap.parse_args()
    if args.quick:
        args.seeds, args.max_epochs, args.epochs = 1, 10, 10
    if args.no_val:
        args.max_epochs = args.epochs        # job ke andar yehi fixed epochs hain

    from results_utils import RESULTS_DIR, evaluate
    from data_loader import load_dataset
    key = "bigru_no_pose_z" if args.drop_pose_z else "bigru"
    title = "BiGRU (without pose z)" if args.drop_pose_z else "BiGRU (with pose z)"
    if args.no_val:
        key = key.replace("bigru", "bigru_noval")
        title = title.replace("BiGRU", f"BiGRU no-val, fixed {args.epochs} ep")
    if args.quick:
        key, title = key + "_quick", title + " [QUICK TEST]"
    job_dir = RESULTS_DIR / key / "jobs"
    job_dir.mkdir(parents=True, exist_ok=True)

    jobs, done = [], []
    for seed in range(args.seeds):
        for s in ["S03", "S04", "S07", "S08"]:
            out = job_dir / f"seed{seed}_{s}_ep{args.max_epochs}.csv"
            if out.exists():
                done.append(out)
                continue
            jobs.append({"seed": seed, "test_signer": s, "max_epochs": args.max_epochs,
                         "drop_pose_z": args.drop_pose_z, "threads": args.threads, "out": out,
                         "no_val": args.no_val})
    total = len(jobs) + len(done)
    print(f"{title}: {total} jobs ({len(done)} pehle se bane), {args.workers} workers, "
          + (f"fixed {args.epochs} epochs, no validation" if args.no_val else f"max {args.max_epochs} epochs"),
          flush=True)
    t0 = time.time()
    log = []
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(train_job, j) for j in jobs]
        for i, f in enumerate(as_completed(futs), 1):
            r = f.result()
            log.append(r)
            el = time.time() - t0
            print(f"[{i + len(done)}/{total}] seed {r['seed']} test {r['test']} (val {r['val']}): "
                  f"val_acc {100 * r['val_acc']:.1f}% best_ep {r['best_epoch']} (stopped {r['stopped']}) "
                  f"-> TEST {100 * r['test_acc']:.1f}% | {r['secs'] / 60:.1f} min | guzra {el / 60:.1f} min, "
                  f"baqi ~{el / i * (len(jobs) - i) / 60:.1f} min", flush=True)
    if log:
        pd.DataFrame(log).to_csv(RESULTS_DIR / key / f"training_log_{int(time.time())}.csv", index=False)

    files = sorted(job_dir.glob(f"seed*_ep{args.max_epochs}.csv"))
    pred = pd.concat([pd.read_csv(f) for f in files])
    ds = load_dataset(drop_pose_z=args.drop_pose_z)
    txt = evaluate(pred, ds, key, title)
    print("\n" + txt.split("\n\nPer test signer")[0])
    print(f"\nTotal waqt: {(time.time() - t0) / 60:.1f} min | results: {RESULTS_DIR / key}")


if __name__ == "__main__":
    main()
