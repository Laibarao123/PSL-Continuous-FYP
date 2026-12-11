"""
14_train_ctc.py - Continuous gloss recognition, CTC model (Phase 4)

Maqsad: video se poori gloss sequence pehchanna (sirf sentence class nahi), maslan
"ME CHAHTA NAYA BANK ACCOUNT KHULWANA". CTC (Connectionist Temporal Classification) ko frame-level
alignment nahi chahiye: model har (downsampled) time step par 99 classes (98 signs + blank) ki
probability deta hai, aur CTC loss saare mumkin alignments par jor kar sahi sequence ki probability
barhata hai.

SPLIT (script 13 jaisa, fixed): Train S04, S07, S08 | Test S03 | validation NAHI. Fixed --epochs,
AAKHRI epoch ka model test par ek dafa. Test signer kisi faisle mein use nahi hota.

DATA
 - data_loader.load_dataset(): include=True videos, trimmed (25 FPS), D=392. Resample NAHI:
   poori variable-length sequence. Batch mein zero padding + asli lengths saath.
 - Label = annotations/dataset_index.csv ka gloss_ids (blank = 0; 98 signs + blank = 99 classes).
 - Input = [position, velocity] = 784. Standardization SIRF train data se (script 12 ka fit_scaler:
   std floor, +-10 clip).
 - Augmentation SIRF train par: time-stretch (speed 0.8-1.2, linear interpolation), rotation +-10 deg,
   scale 0.9-1.1, shift +-0.05 (script 12 jaisa), noise 0.01 sirf position half par (velocity noise
   se pehle). Mirror NAHI.

MODEL
 - Linear(784->192) + LayerNorm + ReLU + Dropout 0.3
 - 2x Conv1d(kernel 5, stride 2, padding 2) + ReLU -> time /4. Length formula har conv ke liye:
   L_out = floor((L + 2*2 - 5) / 2) + 1
 - BiGRU 2 layers, hidden 192, dropout 0.3 (pack_padded_sequence: padding GRU mein nahi jati)
 - Linear(384->99) -> log_softmax ; nn.CTCLoss(blank=0, zero_infinity=True)
 - AdamW lr 1e-3, wd 1e-2, batch 16, cosine LR schedule, grad clip 5.0

DECODING aur METRICS (test S03)
 - Greedy: har step ki sab se zyada probability wali class -> lagatar repeats ek -> blank hatao.
 - WER = (S + D + I) / N (poore test set ke reference signs N); S, D, I alag bhi.
 - SER = jin videos mein koi bhi ghalti ho un ka %.
 - Sentence accuracy (BiGRU classifier se muqable ke liye): decoded gloss ko TRAIN set ki unique
   gloss sequences mein se edit distance se sab se qareeb wali se match; us ka sentence_id = prediction.
   Test labels is matching mein use nahi hote (sirf aakhir mein sahi/ghalat check ke liye).
 - Per-domain WER.

SAVE / CACHING (script 13 jaisa)
 - models/ctc_trainS04S07S08_testS03_seed{N}.pt ; reports/results/fixed_split/<run_name>/
 - Model file maujood ho to training NAHI: load -> evaluate (seconds). --retrain par dobara training.
 - --quick: 2 epochs, ~40 train videos, sirf code check; naam ke aakhir mein _quick.

V2 OPTIONS (default par sab band; purana behaviour aur purane saved models bilkul same)
 - --signer-norm : standardization har signer ke APNE frames ke mean/std se (train signers apne apne;
                   test S03 apne unlabeled frames se - labels use nahi hote). Std floor/+-10 clip wahi.
                   Maqsad: signer ke jism/andaaz ka farq kam karna.
 - --warmup N    : pehle N epochs linear LR warmup, phir cosine.
 - --time-mask   : augmentation mein 2 time masks (har ek 0-10 frames zero) aur 30% chance par poora
                   face group (93 face position + 93 face velocity columns) zero (raw space = "detect nahi hua").
 - --dropout P   : dropout (default 0.3).
 - --sent-head W : BiGRU output ka (masked) mean+max pool -> Linear(768 -> 40) sentence classifier;
                   loss = CTC + W * CE (label smoothing 0.1). Test par sentence head accuracy bhi.
 - --v2          : = --signer-norm --warmup 5 --time-mask --dropout 0.5 --sent-head 0.5
 - --rnn lstm    : BiGRU ki jagah BiLSTM (same hidden 192, 2 layers, dropout; baqi sab same).
                   Default gru. Run name mein _lstm (maslan ..._seed0_v2_lstm); config mein "rnn" save.
 - --test-signer S : test signer (S03/S04/S07/S08, default S03); train = baqi teeno. Naam mein
                   ctc_train<train>_test<test>_... khud aata hai. Signer-norm, nearest-sentence ke train
                   sequences, sab naye train signers se; test signer ka koi label training/faisle mein nahi.
 - --test-take T : SIGNER-DEPENDENT split. Test = take T ki videos (--test-signer S04 = sirf S04 ki,
                   ALL = sab signers ki); train = baqi SAB videos (test signer ki baqi takes samait).
                   Signer-norm: har signer ka mean/std sirf us ki TRAIN videos se. Naam:
                   ctc_dep_test{SIGNER}{TAKE}_seed{N}... (maslan ctc_dep_testS04T4_seed0_v2_lstm).
                   Bina --test-take: purana signer-independent split.
 Run name mein suffix (maslan _v2) lagta hai, taake purane models overwrite na hon.

Chalane ka tareeqa:
  venv\\Scripts\\python.exe scripts\\14_train_ctc.py [--epochs 100] [--seed 0] [--threads 4] [--retrain] [--quick]
  venv\\Scripts\\python.exe scripts\\14_train_ctc.py --v2 [--seed N]
"""
import argparse
import importlib
import math
import sys
import time
from collections import Counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
import torch.nn as nn  # noqa: E402
from torch.nn.utils.rnn import pack_padded_sequence, pad_packed_sequence  # noqa: E402

from common import ANN_DIR, REPORTS_DIR, ROOT  # noqa: E402
from data_loader import load_dataset  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
c12 = importlib.import_module("12_train_classifier")   # resample, with_velocity, fit_scaler, coord_groups

TRAIN_SIGNERS, TEST_SIGNER = ["S04", "S07", "S08"], "S03"
TEST_TAKE = None          # None = signer-independent (purana); "T4" waghera = signer-dependent split
ALL_SIGNERS = ["S03", "S04", "S07", "S08"]
MODELS_DIR = ROOT / "models"
OUT_ROOT = REPORTS_DIR / "results" / "fixed_split"
CFG = {"proj_dim": 192, "conv_kernel": 5, "conv_stride": 2, "n_conv": 2, "gru_hidden": 192,
       "gru_layers": 2, "dropout": 0.3, "batch": 16, "lr": 1e-3, "weight_decay": 1e-2,
       "grad_clip": 5.0, "speed_range": [0.8, 1.2], "rot_deg": 10, "scale": [0.9, 1.1],
       "shift": 0.05, "noise": 0.01}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"
LOSS_C, WER_C = "#257de0", "#f47230"


# ------------------------------------------------------------------ data
def load_labels(ds):
    idx = pd.read_csv(ANN_DIR / "dataset_index.csv", encoding="utf-8-sig").set_index("video_id")
    vocab = pd.read_csv(ANN_DIR / "gloss_vocab.csv", encoding="utf-8-sig").sort_values("gloss_id")
    id2g = vocab["gloss_roman"].tolist()            # index 0 = <blank>
    labels = [[int(t) for t in str(idx.loc[v, "gloss_ids"]).split()] for v in ds.meta["video_id"]]
    return labels, id2g


def geometric(x, rng, gx, gy, body):
    """Script 12 ke augment wala geometric hissa: rotation, scale, shift (missing points zero rehte hain)."""
    x = x.copy()
    present = (x[:, gx] != 0) | (x[:, gy] != 0)
    th = np.deg2rad(rng.uniform(-CFG["rot_deg"], CFG["rot_deg"]))
    s = rng.uniform(*CFG["scale"])
    c, sn = math.cos(th), math.sin(th)
    px, py = x[:, gx].copy(), x[:, gy].copy()
    nx, ny = s * (c * px - sn * py), s * (sn * px + c * py)
    shift = rng.uniform(-CFG["shift"], CFG["shift"], 2)
    nx[:, body] += shift[0]
    ny[:, body] += shift[1]
    x[:, gx] = np.where(present, nx, 0)
    x[:, gy] = np.where(present, ny, 0)
    return x


def augmented(a, rng, gx, gy, body, time_mask=False, face_cols=None):
    speed = rng.uniform(*CFG["speed_range"])                   # time-stretch
    n = max(8, int(round(len(a) / speed)))
    x = geometric(c12.resample(a, n=n), rng, gx, gy, body)
    xv = c12.with_velocity(x)
    D = xv.shape[1] // 2
    pos = xv[:, :D]
    noise = rng.normal(0, CFG["noise"], pos.shape).astype(np.float32)
    xv[:, :D] = np.where(pos != 0, pos + noise, pos)
    if time_mask:   # v2: 2 time masks (0-10 frames) + 30% chance poora face group zero (raw space = "detect nahi hua")
        T = len(xv)
        for _ in range(2):
            w = int(rng.integers(0, 11))
            if w:
                s = int(rng.integers(0, max(T - w, 0) + 1))
                xv[s:s + w] = 0
        if rng.random() < 0.3:
            xv[:, face_cols] = 0
    return xv


def pick(v, ids):
    """Scaler: global array ho to wahi; signer-norm mein per-video list -> sirf ye ids."""
    return v if isinstance(v, np.ndarray) else [v[i] for i in ids]


def make_batch(seqs, labels, mu, sd):
    """mu/sd: ek global array, ya har seq ka apna (signer-norm) list."""
    lens = torch.tensor([len(s) for s in seqs])
    D = seqs[0].shape[1]
    X = torch.zeros(len(seqs), int(lens.max()), D)
    for i, s in enumerate(seqs):
        m_, s_ = (mu, sd) if isinstance(mu, np.ndarray) else (mu[i], sd[i])
        X[i, :len(s)] = torch.from_numpy(np.clip((s - m_) / s_, -c12.CLIP_Z, c12.CLIP_Z).astype(np.float32))
    tgt = torch.tensor([t for l in labels for t in l], dtype=torch.long)
    tlen = torch.tensor([len(l) for l in labels])
    return X, lens, tgt, tlen


# ------------------------------------------------------------------ model
def conv_len(L):
    for _ in range(CFG["n_conv"]):
        L = torch.div(L + 2 * (CFG["conv_kernel"] // 2) - CFG["conv_kernel"], CFG["conv_stride"],
                      rounding_mode="floor") + 1
    return L


class CTCModel(nn.Module):
    def __init__(self, d_in, n_cls, n_sent=0, rnn="gru"):
        super().__init__()
        p, h, dr, k = CFG["proj_dim"], CFG["gru_hidden"], CFG["dropout"], CFG["conv_kernel"]
        self.proj = nn.Sequential(nn.Linear(d_in, p), nn.LayerNorm(p), nn.ReLU(), nn.Dropout(dr))
        self.conv = nn.Sequential(*[m for _ in range(CFG["n_conv"]) for m in
                                    (nn.Conv1d(p, p, k, stride=CFG["conv_stride"], padding=k // 2), nn.ReLU())])
        # --rnn: gru (default) ya lstm; dono same hidden 192, 2 layers, bidirectional, dropout.
        # Attribute ka naam "gru" hi rakha taake purane saved models ki state_dict keys same rahen.
        rnn_cls = {"gru": nn.GRU, "lstm": nn.LSTM}[rnn]
        self.gru = rnn_cls(p, h, num_layers=CFG["gru_layers"], batch_first=True, bidirectional=True, dropout=dr)
        self.out = nn.Linear(2 * h, n_cls)
        # v2 --sent-head: BiGRU output ka (masked) mean+max pool -> Linear(4h = 768 -> 40). n_sent=0 par
        # ye layer banti hi nahi, taake purane saved models ka state_dict bilkul same rahe.
        self.sent_head = nn.Linear(4 * h, n_sent) if n_sent else None

    def sentence_logits(self, h, olens):
        valid = (torch.arange(h.shape[1])[None, :] < olens[:, None]).unsqueeze(-1)
        mean = (h * valid).sum(1) / olens[:, None].clamp(min=1)
        mx = h.masked_fill(~valid, float("-inf")).amax(1)
        return self.sent_head(torch.cat([mean, mx], dim=-1))

    def forward(self, x, lens, return_sent=False):
        z = self.proj(x)                                                 # (B, T, p)
        # padding frames zero: proj ka bias/LayerNorm padding ko non-zero bana deta hai, jo conv ke
        # zariye asli frames ke kinaron mein ghus jata
        mask = (torch.arange(z.shape[1], device=z.device)[None, :] < lens[:, None].to(z.device))
        z = z * mask.unsqueeze(-1).to(z.dtype)                           # (B, T, 1) mask
        z = self.conv(z.transpose(1, 2)).transpose(1, 2)                 # (B, T/4, p)
        olens = conv_len(lens)
        packed = pack_padded_sequence(z, olens.cpu(), batch_first=True, enforce_sorted=False)
        h, _ = self.gru(packed)
        h, _ = pad_packed_sequence(h, batch_first=True, total_length=z.shape[1])
        if return_sent:
            return self.out(h).log_softmax(-1), olens, self.sentence_logits(h, olens)
        return self.out(h).log_softmax(-1), olens                       # (B, T', C)


# ------------------------------------------------------------------ decoding / metrics
def greedy_decode(logp, olens):
    best = logp.argmax(-1).numpy()
    out = []
    for b, L in zip(best, olens.tolist()):
        seq, prev = [], None
        for t in b[:L]:
            if t != prev and t != 0:
                seq.append(int(t))
            prev = t
        out.append(seq)
    return out


def edit_ops(ref, hyp):
    """Levenshtein alignment -> (S, D, I)."""
    n, m = len(ref), len(hyp)
    d = np.zeros((n + 1, m + 1), int)
    d[:, 0], d[0, :] = np.arange(n + 1), np.arange(m + 1)
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i, j] = min(d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1, j] + 1, d[i, j - 1] + 1)
    i, j, S, D, I = n, m, 0, 0, 0
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i, j] == d[i - 1, j - 1] + (ref[i - 1] != hyp[j - 1]):
            S += ref[i - 1] != hyp[j - 1]
            i, j = i - 1, j - 1
        elif i > 0 and d[i, j] == d[i - 1, j] + 1:
            D, i = D + 1, i - 1
        else:
            I, j = I + 1, j - 1
    return S, D, I


def wer_of(refs, hyps):
    S = D = I = N = 0
    for r, h in zip(refs, hyps):
        s, d, i = edit_ops(r, h)
        S, D, I, N = S + s, D + d, I + i, N + len(r)
    return (S + D + I) / max(N, 1), S, D, I, N


def nearest_sentence(hyp, train_seqs):
    """train_seqs: list of (gloss_ids tuple, sentence_id, count). Min edit distance; tie -> zyada aam sequence."""
    best = min(train_seqs, key=lambda t: (sum(edit_ops(list(t[0]), hyp)), -t[2]))
    return best[1], list(best[0])


def run_model(model, X_list, mu, sd, bs=32):
    model.eval()
    hyps = []
    with torch.no_grad():
        for b in range(0, len(X_list), bs):
            seqs = X_list[b:b + bs]
            ids = range(b, b + len(seqs))
            X, lens, _, _ = make_batch(seqs, [[1]] * len(seqs), pick(mu, ids), pick(sd, ids))
            logp, ol = model(X, lens)
            hyps += greedy_decode(logp, ol)
    return hyps


def sentence_head_predict(model, X_list, mu, sd, bs=32):
    """v2: sentence head ki predictions (class index)."""
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(X_list), bs):
            seqs = X_list[b:b + bs]
            ids = range(b, b + len(seqs))
            X, lens, _, _ = make_batch(seqs, [[1]] * len(seqs), pick(mu, ids), pick(sd, ids))
            out += model(X, lens, return_sent=True)[2].argmax(1).tolist()
    return out


# ------------------------------------------------------------------ train
def make_scheduler(opt, steps, warmup_steps):
    if warmup_steps <= 0:          # purana default: sirf cosine
        return torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=steps)

    def f(step):                   # v2: linear warmup, phir cosine (0 tak)
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = (step - warmup_steps) / max(1, steps - warmup_steps)
        return 0.5 * (1 + math.cos(math.pi * min(prog, 1.0)))
    return torch.optim.lr_scheduler.LambdaLR(opt, f)


def train(model, Xtr_raw, Ytr, clean_tr, mu, sd, epochs, seed, gx, gy, body, opts=None):
    """opts (v2): warmup (epochs), time_mask, face_cols, sent_w, Str (sentence labels)."""
    opts = opts or {}
    rng = np.random.default_rng(seed)
    opt = torch.optim.AdamW(model.parameters(), lr=CFG["lr"], weight_decay=CFG["weight_decay"])
    per_ep = math.ceil(len(Xtr_raw) / CFG["batch"])
    steps = epochs * per_ep
    sched = make_scheduler(opt, steps, opts.get("warmup", 0) * per_ep)
    ctc = nn.CTCLoss(blank=0, zero_infinity=True)
    sent_w = opts.get("sent_w", 0.0)
    ce = nn.CrossEntropyLoss(label_smoothing=0.1)
    hist, t0, bad_loss = [], time.time(), 0
    for ep in range(1, epochs + 1):
        model.train()
        order = rng.permutation(len(Xtr_raw))
        tot, nb = 0.0, 0
        for b in range(0, len(order), CFG["batch"]):
            ids = order[b:b + CFG["batch"]]
            seqs = [augmented(Xtr_raw[i], rng, gx, gy, body, opts.get("time_mask", False), opts.get("face_cols"))
                    for i in ids]
            X, lens, tgt, tlen = make_batch(seqs, [Ytr[i] for i in ids], pick(mu, ids), pick(sd, ids))
            if sent_w:
                logp, olens, slog = model(X, lens, return_sent=True)
                loss = ctc(logp.transpose(0, 1), tgt, olens, tlen) + \
                    sent_w * ce(slog, torch.tensor([opts["Str"][i] for i in ids]))
            else:
                logp, olens = model(X, lens)
                loss = ctc(logp.transpose(0, 1), tgt, olens, tlen)
            if not torch.isfinite(loss) or loss.item() == 0.0:
                bad_loss += 1
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), CFG["grad_clip"])
            opt.step()
            sched.step()
            tot += loss.item()
            nb += 1
        h = {"epoch": ep, "train_loss": float(tot / nb), "lr": float(sched.get_last_lr()[0]),
             "train_wer": float("nan"), "elapsed_s": round(time.time() - t0, 1)}
        if ep % 5 == 0 or ep == epochs:
            h["train_wer"] = float(wer_of(Ytr, run_model(model, clean_tr, mu, sd))[0])
            print(f"  epoch {ep}/{epochs}: loss {h['train_loss']:.3f}, train WER {100 * h['train_wer']:.1f}% "
                  f"(greedy, clean train) | guzra {h['elapsed_s'] / 60:.1f} min", flush=True)
        hist.append(h)
    if bad_loss:
        print(f"  WARNING: {bad_loss} batches mein loss inf/0 (zero_infinity) - input length < label?")
    return hist, time.time() - t0


# ------------------------------------------------------------------ results
def evaluate_and_save(out_dir, ds, te, Yte, hyps, id2g, train_seqs, hist, title):
    out_dir.mkdir(parents=True, exist_ok=True)
    meta = ds.meta.iloc[te].reset_index(drop=True)
    wer, S, D, I, N = wer_of(Yte, hyps)
    rows = []
    for k, (r, h) in enumerate(zip(Yte, hyps)):
        s, d, i = edit_ops(r, h)
        sent, _ = nearest_sentence(h, train_seqs)
        rows.append({"video_id": meta.loc[k, "video_id"], "domain": meta.loc[k, "domain"],
                     "ref_gloss": " ".join(id2g[t] for t in r), "hyp_gloss": " ".join(id2g[t] for t in h),
                     "wer": round((s + d + i) / len(r), 4), "errors": s + d + i, "ref_len": len(r),
                     "nearest_sentence": sent, "true_sentence": meta.loc[k, "sentence_id"],
                     "sentence_correct": sent == meta.loc[k, "sentence_id"],
                     "truncated_start": bool(meta.loc[k, "truncated_start"])})
    df = pd.DataFrame(rows)
    df.drop(columns=["errors", "ref_len"]).to_csv(out_dir / "predictions.csv", index=False)
    ser = (df["errors"] > 0).mean()
    sacc = df["sentence_correct"].mean()
    dom = df.groupby("domain").apply(lambda g: pd.Series({
        "videos": len(g), "WER_%": 100 * g["errors"].sum() / g["ref_len"].sum(),
        "SER_%": 100 * (g["errors"] > 0).mean(), "sentence_acc_%": 100 * g["sentence_correct"].mean()}),
        include_groups=False).round(2)
    tr = df["truncated_start"]
    # plain Python numbers (torch.load weights_only=True numpy types load nahi karta)
    m = {"wer": float(wer), "S": int(S), "D": int(D), "I": int(I), "N": int(N), "ser": float(ser),
         "sentence_acc": float(sacc), "avg_hyp_len": float(np.mean([len(h) for h in hyps])),
         "avg_ref_len": float(np.mean([len(r) for r in Yte]))}
    split_txt = (f"Train: {', '.join(TRAIN_SIGNERS)} | Test: {TEST_SIGNER}" if TEST_TAKE is None else
                 f"Signer-dependent | Train: baqi sab videos | Test: {TEST_SIGNER} {TEST_TAKE}")
    lines = [title, "=" * 60, f"{split_txt} ({len(df)} videos, {N} signs)",
             f"WER               : {100 * wer:.2f} %   (S={S}, D={D}, I={I}, N={N})",
             f"  substitution {100 * S / N:.2f}% | deletion {100 * D / N:.2f}% | insertion {100 * I / N:.2f}%",
             f"SER               : {100 * ser:.2f} %   (koi bhi ghalti wali videos)",
             f"Sentence accuracy : {100 * sacc:.2f} %   (nearest TRAIN gloss sequence se)",
             f"Avg length: hyp {m['avg_hyp_len']:.2f} vs ref {m['avg_ref_len']:.2f} signs",
             f"truncated_start WER: {100 * df.loc[tr, 'errors'].sum() / max(df.loc[tr, 'ref_len'].sum(), 1):.2f}% "
             f"(n={int(tr.sum())}) | baqi: {100 * df.loc[~tr, 'errors'].sum() / df.loc[~tr, 'ref_len'].sum():.2f}%",
             "", "Per domain:", dom.to_string(),
             "", "Misalein (pehli 8):"]
    lines += [f"  {r.video_id}: REF [{r.ref_gloss}]  HYP [{r.hyp_gloss}]" for r in df.head(8).itertuples()]
    (out_dir / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")

    h = pd.DataFrame(hist)
    h.to_csv(out_dir / "training_log.csv", index=False)
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.8), facecolor="white")
    a1.plot(h["epoch"], h["train_loss"], color=LOSS_C, linewidth=2)
    hw = h.dropna(subset=["train_wer"])
    a2.plot(hw["epoch"], 100 * hw["train_wer"], color=WER_C, linewidth=2, marker="o", markersize=4)
    for ax, t in ((a1, "train CTC loss (augmented batches)"), (a2, "train WER % (greedy, clean train data)")):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
        for s in ("left", "bottom"):
            ax.spines[s].set_color(GRID)
        ax.grid(axis="y", color=GRID, linewidth=0.6)
        ax.tick_params(colors=TEXT2, labelsize=8, length=0)
        ax.set_xlabel("epoch", color=TEXT2, fontsize=9)
        ax.set_title(t, loc="left", fontsize=10, color=TEXT)
    fig.suptitle(f"{title} - training", x=0.06, ha="left", fontsize=11, color=TEXT)
    fig.savefig(out_dir / "training_curve.png", dpi=100, bbox_inches="tight")
    plt.close(fig)
    return m, "\n".join(lines[:8])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--retrain", action="store_true")
    ap.add_argument("--quick", action="store_true", help="2 epochs, ~40 train videos (sirf code check)")
    # ---- v2 options (default par sab band = purana behaviour) ----
    ap.add_argument("--signer-norm", action="store_true", help="har signer ke apne frames se mean/std")
    ap.add_argument("--warmup", type=int, default=0, help="linear LR warmup epochs, phir cosine")
    ap.add_argument("--time-mask", action="store_true", help="2 time masks + 30%% face group drop")
    ap.add_argument("--dropout", type=float, default=CFG["dropout"])
    ap.add_argument("--sent-head", type=float, default=0.0, metavar="W", help="loss = CTC + W * sentence CE")
    ap.add_argument("--v2", action="store_true",
                    help="= --signer-norm --warmup 5 --time-mask --dropout 0.5 --sent-head 0.5")
    ap.add_argument("--rnn", choices=["gru", "lstm"], default="gru", help="recurrent layer (default gru)")
    ap.add_argument("--test-signer", choices=ALL_SIGNERS + ["ALL"], default="S03",
                    help="test signer; train = baqi teeno (default S03 = purana split). "
                         "--test-take ke saath: us signer ki take test (ALL = sab signers)")
    ap.add_argument("--test-take", choices=["T1", "T2", "T3", "T4"], default=None,
                    help="signer-dependent split: test = ye take, train = baqi SAB videos")
    args = ap.parse_args()
    # split: module-level constants yahan set hote hain (evaluate_and_save bhi inhi ko use karta hai).
    # Script 15 sirf import karti hai (main nahi chalti), us ke liye default S03 split hi rehta hai.
    global TRAIN_SIGNERS, TEST_SIGNER, TEST_TAKE
    TEST_SIGNER, TEST_TAKE = args.test_signer, args.test_take
    if TEST_TAKE is None:
        if TEST_SIGNER == "ALL":
            sys.exit("--test-signer ALL sirf --test-take ke saath chalta hai.")
        TRAIN_SIGNERS = [s for s in ALL_SIGNERS if s != TEST_SIGNER]
    else:
        TRAIN_SIGNERS = list(ALL_SIGNERS)          # dependent: chaaron signers train mein (test take ke ilawa)
    if args.v2:
        args.signer_norm, args.warmup, args.time_mask, args.dropout, args.sent_head = True, 5, True, 0.5, 0.5
    if args.quick:
        args.epochs = 2
    torch.set_num_threads(args.threads)
    CFG["dropout"] = args.dropout

    if args.v2:
        suffix = "_v2"
    else:
        suffix = "".join([("_sn" if args.signer_norm else ""), (f"_wu{args.warmup}" if args.warmup else ""),
                          ("_tm" if args.time_mask else ""),
                          (f"_do{args.dropout:g}" if args.dropout != 0.3 else ""),
                          (f"_sh{args.sent_head:g}" if args.sent_head else "")])
    if args.rnn == "lstm":
        suffix += "_lstm"
    if TEST_TAKE is None:
        name = f"ctc_train{''.join(TRAIN_SIGNERS)}_test{TEST_SIGNER}_seed{args.seed}{suffix}"
    else:
        name = f"ctc_dep_test{TEST_SIGNER}{TEST_TAKE}_seed{args.seed}{suffix}"
    name += "_quick" if args.quick else ""
    model_path, out_dir = MODELS_DIR / f"{name}.pt", OUT_ROOT / name
    title = f"CTC Bi{args.rnn.upper()}{suffix}, seed {args.seed}" + (" [QUICK TEST]" if args.quick else "")
    v2opts = {"signer_norm": args.signer_norm, "warmup": args.warmup, "time_mask": args.time_mask,
              "dropout": args.dropout, "sent_head": args.sent_head, "rnn": args.rnn}
    t0 = time.time()
    ds = load_dataset(drop_pose_z=False)
    labels, id2g = load_labels(ds)
    sig = ds.signers
    if TEST_TAKE is None:                                              # signer-independent (purana)
        tr = np.where(np.isin(sig, TRAIN_SIGNERS))[0]
        te = np.where(sig == TEST_SIGNER)[0]
    else:                                                              # signer-dependent
        take = ds.meta["take"].to_numpy()
        test_sig = ALL_SIGNERS if TEST_SIGNER == "ALL" else [TEST_SIGNER]
        is_te = (take == TEST_TAKE) & np.isin(sig, test_sig)
        tr, te = np.where(~is_te)[0], np.where(is_te)[0]
    tr_full = tr                                                       # signer-norm ke liye (quick se pehle)
    print(f"Split: train {len(tr)} videos, test {len(te)} videos"
          + (f" (signer-dependent, test {TEST_SIGNER} {TEST_TAKE})" if TEST_TAKE else ""))
    if args.quick:
        tr = np.random.default_rng(args.seed).choice(tr, 40, replace=False)
    clean = [c12.with_velocity(a) for a in ds.X]                       # augmentation ke baghair
    Ytr, Yte = [labels[i] for i in tr], [labels[i] for i in te]
    gx, gy, body = c12.coord_groups(ds.feature_names)
    d_in = clean[0].shape[1]

    # nearest-sentence matching ke liye SIRF train ki gloss sequences
    cnt = Counter((tuple(labels[i]), ds.meta["sentence_id"].iloc[i]) for i in tr)
    train_seqs = [(g, s, c) for (g, s), c in cnt.items()]
    print(f"{name}: train {len(tr)} videos ({', '.join(TRAIN_SIGNERS)}), test {len(te)} ({TEST_SIGNER}), input D={d_in}, "
          f"classes={len(id2g)}, unique train gloss seqs={len(train_seqs)}")

    n_sent = len(ds.sentences) if args.sent_head else 0
    y_sent = ds.y                                                       # sentence index 0..39

    def scalers_from(table):
        """signer -> (mu, sd) table se train/test ke per-video lists."""
        return ([table[sig[i]][0] for i in tr], [table[sig[i]][1] for i in tr],
                [table[sig[i]][0] for i in te], [table[sig[i]][1] for i in te])

    torch.manual_seed(args.seed)
    model = CTCModel(d_in, len(id2g), n_sent, args.rnn)
    if model_path.exists() and not args.retrain:
        ck = torch.load(model_path, weights_only=True)
        if ck["vocab"] != id2g or ck["feature_names"] != ds.feature_names:
            sys.exit("Saved model ka vocab/features mojooda data se match nahi karta. --retrain chalayein.")
        if (ck["config"].get("train_signers") != TRAIN_SIGNERS or ck["config"].get("test_signer") != TEST_SIGNER
                or ck["config"].get("test_take") != TEST_TAKE):
            sys.exit("Saved model ka train/test split is run se match nahi karta. --retrain chalayein.")
        # model class saved config se (purane models mein "rnn" nahi = gru)
        model = CTCModel(d_in, len(id2g), ck["config"].get("n_sent", 0), ck["config"].get("rnn", "gru"))
        model.load_state_dict(ck["state_dict"])
        mu, sd, hist, train_secs = ck["mu"].numpy(), ck["sd"].numpy(), ck["history"], ck["train_seconds"]
        mu_te, sd_te = mu, sd
        if "signer_scalers" in ck:
            table = {s: (v["mu"].numpy(), v["sd"].numpy()) for s, v in ck["signer_scalers"].items()}
            mu, sd, mu_te, sd_te = scalers_from(table)
        print(f"Saved model load hua ({model_path.name}, {ck['config']['epochs']} epochs, "
              f"{train_secs / 60:.1f} min). Training nahi hui.")
        trained = False
    else:
        mu, sd = c12.fit_scaler(np.concatenate([clean[i] for i in tr])[None])   # SIRF train frames
        mu_glob, sd_glob, table = mu, sd, None
        mu_te, sd_te = mu, sd
        if args.signer_norm:
            # har signer apne frames se (test signer: apne UNLABELED frames; labels use nahi hote)
            if TEST_TAKE is None:
                table = {s: c12.fit_scaler(np.concatenate([clean[i] for i in np.where(sig == s)[0]])[None])
                         for s in TRAIN_SIGNERS + [TEST_SIGNER]}
            else:
                # signer-dependent: har signer ka mean/std SIRF us ki TRAIN videos ke frames se
                table = {s: c12.fit_scaler(np.concatenate([clean[i] for i in tr_full if sig[i] == s])[None])
                         for s in ALL_SIGNERS}
            mu, sd, mu_te, sd_te = scalers_from(table)
        # shape/loss sanity check (ek batch)
        X, lens, tgt, tlen = make_batch([clean[i] for i in tr[:4]], Ytr[:4], pick(mu, range(4)), pick(sd, range(4)))
        res = model(X, lens, return_sent=bool(n_sent))
        lp, ol = res[0], res[1]
        l0 = nn.CTCLoss(blank=0, zero_infinity=True)(lp.transpose(0, 1), tgt, ol, tlen)
        print(f"Sanity: input {tuple(X.shape)} -> output {tuple(lp.shape)}, lengths {lens.tolist()} -> "
              f"{ol.tolist()} (labels {tlen.tolist()}), initial CTC loss {l0.item():.3f} "
              f"({'finite' if torch.isfinite(l0) else 'NOT FINITE'})"
              + (f", sentence head {tuple(res[2].shape)}" if n_sent else ""))
        print(f"Training: {args.epochs} epochs, batch {CFG['batch']}, threads {args.threads}, validation nahi"
              f" | options {v2opts}", flush=True)
        face_cols = None
        if args.time_mask:
            D0 = len(ds.feature_names)
            fc = [i for i, n in enumerate(ds.feature_names) if n.startswith("face_")]
            face_cols = np.array(fc + [i + D0 for i in fc])               # face position + face velocity
        opts = {"warmup": args.warmup, "time_mask": args.time_mask, "face_cols": face_cols,
                "sent_w": args.sent_head, "Str": [int(y_sent[i]) for i in tr]}
        hist, train_secs = train(model, [ds.X[i] for i in tr], Ytr, [clean[i] for i in tr], mu, sd,
                                 args.epochs, args.seed, gx, gy, body, opts)
        trained = True

    hyps = run_model(model, [clean[i] for i in te], mu_te, sd_te)
    m, head = evaluate_and_save(out_dir, ds, te, Yte, hyps, id2g, train_seqs, hist, title)
    if n_sent:
        sp = sentence_head_predict(model, [clean[i] for i in te], mu_te, sd_te)
        m["sentence_head_acc"] = float(np.mean(np.array(sp) == y_sent[te]))
        line = f"Sentence HEAD accuracy: {100 * m['sentence_head_acc']:.2f} %   (40-class head, test {TEST_SIGNER})"
        with open(out_dir / "metrics.txt", "a", encoding="utf-8") as f:
            f.write("\n" + line + "\n")
        head += "\n" + line
    if trained:
        MODELS_DIR.mkdir(exist_ok=True)
        save = {"state_dict": model.state_dict(),
                "mu": torch.from_numpy(mu_glob.astype(np.float32)), "sd": torch.from_numpy(sd_glob.astype(np.float32)),
                "vocab": id2g, "feature_names": ds.feature_names,
                "config": {**CFG, "epochs": args.epochs, "seed": args.seed, "threads": args.threads,
                           "input_dim": d_in, "n_classes": len(id2g), "train_signers": TRAIN_SIGNERS,
                           "test_signer": TEST_SIGNER, "test_take": TEST_TAKE,
                           "split": "independent" if TEST_TAKE is None else "dependent", "quick": args.quick, **v2opts, "n_sent": n_sent},
                "history": hist, "train_seconds": float(train_secs), "test_metrics": m}
        if table is not None:   # signer-norm: per-signer scalers (mu/sd upar global train wale, reference ke liye)
            save["signer_scalers"] = {s: {"mu": torch.from_numpy(a.astype(np.float32)),
                                          "sd": torch.from_numpy(b.astype(np.float32))} for s, (a, b) in table.items()}
        torch.save(save, model_path)
        print(f"Model save: {model_path}")
    print("\n" + head)
    print(f"Results: {out_dir} | waqt {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
