"""
13_train_bigru_fixed_split.py - BiGRU sentence classifier, FIXED split (Phase 3, extra)

Ye script kya karti hai:
  SPLIT (fixed; koi LOSO ya combinations nahi)
   - Train: S04, S07, S08 (sirf include=True videos)   - Test: S03
   - Validation NAHI. Training fixed --epochs (default 60) tak chalti hai aur AAKHRI epoch ka
     model test par sirf ek dafa chalta hai. Test signer kisi faisle (epoch, hyper-parameter)
     mein use nahi hota.
  PREPROCESSING / MODEL: bilkul script 12 jaisa (us ke functions import hote hain, copy nahi):
   - trimmed sequence -> 64 frames resample -> [position, velocity]
   - standardization (mu, sd) SIRF training data se (std floor + +-10 clip, 12 wala fit_scaler)
   - augmentation SIRF training par (frame drop, time-warp, rotation, scale, shift, noise;
     mirror nahi)
   - Linear -> LayerNorm -> BiGRU (2 layers, hidden 128) -> mean+max pooling -> Linear(40)
  SAVE
   - models/<run_name>.pt: model state_dict, scaler (mu, sd), feature_names, sentence labels,
     config, training history, training time, test accuracy.
     run_name = bigru_trainS04S07S08_testS03_seed{N}[_nopz]
   - reports/results/fixed_split/<run_name>/: predictions.csv (top-3 + probabilities),
     metrics.txt, confusion.png, training_curve.png, training_log.csv
     (training_log ki train loss/accuracy augmented training batches par hai.)
  CACHING
   - Model file pehle se ho to training NAHI hoti: model load -> test par predict -> nateeja
     seconds mein. --retrain par hi dobara training.

Chalane ka tareeqa:
  venv\\Scripts\\python.exe scripts\\13_train_bigru_fixed_split.py [--epochs 60] [--seed 0] [--drop-pose-z] [--retrain]
"""
import argparse
import importlib
import sys
import time

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

from common import ROOT, REPORTS_DIR  # noqa: E402
from data_loader import load_dataset  # noqa: E402
from results_utils import plot_confusion  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
c12 = importlib.import_module("12_train_classifier")      # same preprocessing/model functions

TRAIN_SIGNERS, TEST_SIGNER = ["S04", "S07", "S08"], "S03"
MODELS_DIR = ROOT / "models"
OUT_ROOT = REPORTS_DIR / "results" / "fixed_split"
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
LOSS_C, ACC_C = "#257de0", "#f47230"


def run_name(seed, drop_pose_z):
    return f"bigru_train{''.join(TRAIN_SIGNERS)}_test{TEST_SIGNER}_seed{seed}" + ("_nopz" if drop_pose_z else "")


def train(ds, tr_idx, clean, epochs, seed):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    gx, gy, body = c12.coord_groups(ds.feature_names)
    mu, sd = c12.fit_scaler(clean[tr_idx])
    norm = lambda z: torch.from_numpy(np.clip((z - mu) / sd, -c12.CLIP_Z, c12.CLIP_Z).astype(np.float32))
    y = ds.y
    model = c12.build_model(clean.shape[-1], len(ds.sentences))
    opt = torch.optim.AdamW(model.parameters(), lr=c12.LR, weight_decay=c12.WD)
    lossf = nn.CrossEntropyLoss(label_smoothing=0.1)
    hist, t0 = [], time.time()
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(tr_idx)
        tot_loss = correct = 0
        for b in range(0, len(order), c12.BATCH):
            ids = order[b:b + c12.BATCH]
            xb = norm(np.stack([c12.augmented_input(ds.X[i], rng, gx, gy, body) for i in ids]))
            yb = torch.from_numpy(y[ids])
            out = model(xb)
            loss = lossf(out, yb)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tot_loss += loss.item() * len(ids)
            correct += (out.argmax(1) == yb).sum().item()
        hist.append({"epoch": ep, "train_loss": tot_loss / len(tr_idx), "train_acc": correct / len(tr_idx),
                     "elapsed_s": round(time.time() - t0, 1)})
        if ep % 5 == 0 or ep == epochs:
            h = hist[-1]
            print(f"  epoch {ep}/{epochs}: loss {h['train_loss']:.3f}, train acc {100 * h['train_acc']:.1f}% "
                  f"| guzra {h['elapsed_s'] / 60:.1f} min", flush=True)
    return model, mu, sd, hist, time.time() - t0


def predict(model, mu, sd, X):
    model.eval()
    with torch.no_grad():
        x = torch.from_numpy(np.clip((X - mu) / sd, -c12.CLIP_Z, c12.CLIP_Z).astype(np.float32))
        return torch.softmax(model(x), dim=1).numpy()


def write_results(out_dir, ds, te_idx, prob, hist, title):
    out_dir.mkdir(parents=True, exist_ok=True)
    y = ds.y[te_idx]
    pred = prob.argmax(1)
    top3 = np.argsort(-prob, axis=1)[:, :3]
    meta = ds.meta.iloc[te_idx]
    df = pd.DataFrame({"video_id": meta["video_id"].to_numpy(),
                       "true": [ds.sentences[i] for i in y], "predicted": [ds.sentences[i] for i in pred],
                       "correct": pred == y})
    for k in range(3):
        df[f"top{k + 1}"] = [ds.sentences[i] for i in top3[:, k]]
        df[f"top{k + 1}_prob"] = prob[np.arange(len(y)), top3[:, k]].round(4)
    df.to_csv(out_dir / "predictions.csv", index=False)

    acc = (pred == y).mean()
    f1 = f1_score(y, pred, average="macro")
    dom_ok = ds.sent_domain[y] == ds.sent_domain[pred]
    top3_acc = np.any(top3 == y[:, None], axis=1).mean()
    trunc = meta["truncated_start"].to_numpy()
    per_dom = pd.DataFrame({"domain": meta["domain"].to_numpy(), "ok": pred == y, "dom_ok": dom_ok}) \
        .groupby("domain")[["ok", "dom_ok"]].mean().mul(100).round(2)
    per_dom.columns = ["acc_%", "domain_acc_%"]
    rec = pd.Series(pred == y).groupby(y).mean().mul(100).round(1)
    rec.index = [ds.sentences[i] for i in rec.index]
    lines = [title, "=" * 60,
             f"Train: {', '.join(TRAIN_SIGNERS)} | Test: {TEST_SIGNER} ({len(y)} videos)",
             f"Accuracy        : {100 * acc:.2f} %",
             f"Macro-F1        : {100 * f1:.2f} %",
             f"Top-3 accuracy  : {100 * top3_acc:.2f} %",
             f"Domain accuracy : {100 * dom_ok.mean():.2f} %  (predicted sentence ka domain sahi)",
             f"truncated_start : {100 * (pred == y)[trunc].mean():.2f} % (n={trunc.sum()}) | "
             f"baqi: {100 * (pred == y)[~trunc].mean():.2f} %",
             "", "Per domain:", per_dom.to_string(),
             "", "Per sentence recall (%):", rec.to_string()]
    (out_dir / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    cm = confusion_matrix(y, pred, labels=range(len(ds.sentences)))
    plot_confusion(cm, ds.sentences, title, out_dir / "confusion.png")

    h = pd.DataFrame(hist)
    h.to_csv(out_dir / "training_log.csv", index=False)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), facecolor="white")
    for ax, col, c, lab in ((a1, "train_loss", LOSS_C, "train loss"), (a2, "train_acc", ACC_C, "train accuracy")):
        ax.plot(h["epoch"], h[col] * (100 if col == "train_acc" else 1), color=c, linewidth=2)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.tick_params(colors=TEXT2, labelsize=8, length=0)
        ax.set_xlabel("epoch", color=TEXT2, fontsize=9)
        ax.set_title(lab + (" (%)" if col == "train_acc" else ""), loc="left", fontsize=10, color=TEXT)
    fig.suptitle(f"{title} - training (augmented batches)", x=0.06, ha="left", fontsize=11, color=TEXT)
    fig.savefig(out_dir / "training_curve.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return acc, f1, dom_ok.mean(), top3_acc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--drop-pose-z", action="store_true")
    ap.add_argument("--retrain", action="store_true", help="model file ho tab bhi dobara train karo")
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)

    name = run_name(args.seed, args.drop_pose_z)
    model_path = MODELS_DIR / f"{name}.pt"
    out_dir = OUT_ROOT / name
    t0 = time.time()
    ds = load_dataset(drop_pose_z=args.drop_pose_z)
    signers = ds.signers
    tr_idx = np.where(np.isin(signers, TRAIN_SIGNERS))[0]
    te_idx = np.where(signers == TEST_SIGNER)[0]
    clean = np.stack([c12.with_velocity(c12.resample(a)) for a in ds.X])
    title = f"BiGRU fixed split, seed {args.seed}" + (" (without pose z)" if args.drop_pose_z else " (with pose z)")
    print(f"{name}: train {len(tr_idx)} videos ({', '.join(TRAIN_SIGNERS)}), test {len(te_idx)} ({TEST_SIGNER})")

    if model_path.exists() and not args.retrain:
        ck = torch.load(model_path, weights_only=True)
        if ck["feature_names"] != ds.feature_names or ck["sentences"] != ds.sentences:
            sys.exit("Saved model ke features/labels mojooda data se match nahi karte. --retrain chalayein.")
        model = c12.build_model(clean.shape[-1], len(ds.sentences))
        model.load_state_dict(ck["state_dict"])
        mu, sd, hist = ck["mu"].numpy(), ck["sd"].numpy(), ck["history"]
        print(f"Saved model load hua ({model_path.name}; trained {ck['config']['epochs']} epochs, "
              f"{ck['train_seconds'] / 60:.1f} min). Training nahi hui.")
        train_secs = ck["train_seconds"]
    else:
        print(f"Training: {args.epochs} epochs, seed {args.seed}, validation nahi", flush=True)
        model, mu, sd, hist, train_secs = train(ds, tr_idx, clean, args.epochs, args.seed)

    prob = predict(model, mu, sd, clean[te_idx])
    acc, f1, dacc, top3 = write_results(out_dir, ds, te_idx, prob, hist, title)

    if not (model_path.exists() and not args.retrain):
        MODELS_DIR.mkdir(exist_ok=True)
        torch.save({"state_dict": model.state_dict(),
                    "mu": torch.from_numpy(mu.astype(np.float32)), "sd": torch.from_numpy(sd.astype(np.float32)),
                    "feature_names": ds.feature_names, "sentences": ds.sentences,
                    "config": {"epochs": args.epochs, "seed": args.seed, "drop_pose_z": args.drop_pose_z,
                               "train_signers": TRAIN_SIGNERS, "test_signer": TEST_SIGNER,
                               "seq_len": c12.SEQ_LEN, "proj_dim": 128, "gru_hidden": 128, "gru_layers": 2,
                               "bidirectional": True, "dropout": 0.3, "batch": c12.BATCH, "lr": c12.LR,
                               "weight_decay": c12.WD, "label_smoothing": 0.1,
                               "input_dim": int(clean.shape[-1])},
                    "history": hist, "train_seconds": float(train_secs), "test_accuracy": float(acc)},
                   model_path)
        print(f"Model save: {model_path}")
    print(f"\nTEST {TEST_SIGNER}: accuracy {100 * acc:.2f}% | macro-F1 {100 * f1:.2f}% | top-3 {100 * top3:.2f}% "
          f"| domain acc {100 * dacc:.2f}%")
    print(f"Results: {out_dir} | waqt {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
