"""
15_decode_ctc.py - Saved CTC models par decoding ke 3 tareeqe (Phase 4, koi training nahi)

Models: models/ctc_trainS04S07S08_testS03_seed{N}.pt (script 14). Model class, data, scaler,
edit_ops, wer_of, nearest_sentence sab script 14 se import hote hain (preprocessing bilkul same).
Test signer S03; TRAIN = S04, S07, S08.

Decoding ke tareeqe:
 1) GREEDY (baseline, script 14 jaisa): har time step ki top class -> repeats collapse -> blank hatao.
 2) BEAM SEARCH (beam 10) + gloss BIGRAM language model:
    - Bigram SIRF TRAIN ki gloss sequences se (har video ek sequence), <s> aur </s> ke saath,
      add-k smoothing (k = 0.1): P(b|a) = (count(a,b) + k) / (count(a) + k * V).
    - CTC prefix beam search: har prefix ke liye P(blank par khatam) aur P(non-blank par khatam)
      rakhe jate hain. Naya sign judne par score mein lm_weight * log P_lm(new | pichla) +
      len_bonus jurta hai; aakhir mein lm_weight * log P_lm(</s> | aakhri).
      Score = log P_ctc + lm_weight * log P_lm + len_bonus * (signs ki ginti)
    - lm_weight [0, 0.3, 0.5, 1.0] x len_bonus [0, 0.5, 1.0] ki grid SIRF TRAIN videos par try;
      jo train par sab se kam WER de wahi test par lagta hai (test par koi tuning nahi).
      Note: model inhi train videos par train hua hai, is liye train WER kam hota hai aur ye
      grid LM ka faida kam aank sakti hai.
 3) SENTENCE-CONSTRAINED: TRAIN ki unique gloss sequences (93) mein se har ek ka CTC loss
    (nn.CTCLoss, reduction='none') test video par; sab se kam loss wali sequence = prediction.
    Output hamesha ek "jaani pehchani" sentence hoti hai.

Har tareeqe ke liye: WER (S/D/I alag), SER, sentence accuracy (nearest TRAIN sequence, script 14 jaisa;
tareeqa 3 mein chuni hui sequence ka apna sentence_id).
Output: reports/results/fixed_split/ctc_decode_seed{N}/metrics.txt, predictions.csv
        --seeds 0 1 2 par: reports/results/fixed_split/ctc_decode_summary.md (mean +- std)

Chalane ka tareeqa:
  venv\\Scripts\\python.exe scripts\\15_decode_ctc.py --seeds 0            (ek seed)
  venv\\Scripts\\python.exe scripts\\15_decode_ctc.py --seeds 0 1 2        (teeno + summary)
"""
import argparse
import importlib
import math
import sys
import time
from collections import Counter, defaultdict

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

from data_loader import load_dataset

sys.stdout.reconfigure(encoding="utf-8")
m14 = importlib.import_module("14_train_ctc")
c12 = m14.c12

BEAM = 10
LM_K = 0.1
LM_WEIGHTS = [0, 0.3, 0.5, 1.0]
LEN_BONUS = [0, 0.5, 1.0]
PRUNE = -12.0          # beam search mein har step par sirf wo classes jin ka log-prob > -12 (speed)
OUT_ROOT = m14.OUT_ROOT
METHODS = ["greedy", "beam_lm", "constrained"]


# ------------------------------------------------------------------ bigram LM
class BigramLM:
    """Add-k bigram. Tokens = gloss ids (1..98); BOS/EOS alag ids."""

    def __init__(self, seqs, vocab_size, k=LM_K):
        self.BOS, self.EOS = -1, -2
        self.k, self.V = k, vocab_size + 1              # 98 signs + </s> agle token ke options
        self.bi, self.uni = defaultdict(Counter), Counter()
        for s in seqs:
            toks = [self.BOS] + list(s) + [self.EOS]
            for a, b in zip(toks, toks[1:]):
                self.bi[a][b] += 1
                self.uni[a] += 1
        self.cache = {}

    def logp(self, a, b):
        key = (a, b)
        if key not in self.cache:
            self.cache[key] = math.log((self.bi[a][b] + self.k) / (self.uni[a] + self.k * self.V))
        return self.cache[key]


# ------------------------------------------------------------------ decoding
def logaddexp(a, b):
    if a == -math.inf:
        return b
    if b == -math.inf:
        return a
    m = max(a, b)
    return m + math.log1p(math.exp(-abs(a - b)))


def beam_decode(lp, lm, lm_w, len_b, beam=BEAM):
    """CTC prefix beam search. lp: (T, C) numpy log-probs. Returns best gloss id list."""
    NEG = -math.inf
    # prefix -> [p_blank, p_nonblank, lm_score_total]
    beams = {(): [0.0, NEG, 0.0]}
    for t in range(lp.shape[0]):
        row = lp[t]
        cands = np.where(row > PRUNE)[0]
        nxt = defaultdict(lambda: [NEG, NEG, 0.0])
        for prefix, (pb, pnb, lms) in beams.items():
            tot = logaddexp(pb, pnb)
            for c in cands:
                p = float(row[c])
                if c == 0:                                         # blank
                    e = nxt[prefix]
                    e[0] = logaddexp(e[0], tot + p)
                    e[2] = lms
                    continue
                last = prefix[-1] if prefix else None
                newp = prefix + (int(c),)
                e = nxt[newp]
                add = lm_w * lm.logp(last if last is not None else lm.BOS, int(c)) + len_b
                if c == last:
                    # repeat: sirf blank ke baad naya token; warna same prefix extend
                    e[1] = logaddexp(e[1], pb + p)
                    s = nxt[prefix]
                    s[1] = logaddexp(s[1], pnb + p)
                    s[2] = lms
                else:
                    e[1] = logaddexp(e[1], tot + p)
                e[2] = lms + add
        beams = dict(sorted(nxt.items(), key=lambda kv: -(logaddexp(kv[1][0], kv[1][1]) + kv[1][2]))[:beam])

    def final(kv):
        pre, (pb, pnb, lms) = kv
        end = lm_w * lm.logp(pre[-1] if pre else lm.BOS, lm.EOS)
        return logaddexp(pb, pnb) + lms + end

    return list(max(beams.items(), key=final)[0])


def greedy(lp):
    out, prev = [], None
    for t in lp.argmax(-1):
        if t != prev and t != 0:
            out.append(int(t))
        prev = t
    return out


def constrained(lp, cand_seqs):
    """Har candidate gloss sequence ka CTC loss; sab se kam = prediction (index)."""
    n = len(cand_seqs)
    x = torch.from_numpy(lp).unsqueeze(1).expand(-1, n, -1)        # (T, n, C)
    tgt = torch.tensor([t for s in cand_seqs for t in s])
    tl = torch.tensor([len(s) for s in cand_seqs])
    il = torch.full((n,), lp.shape[0], dtype=torch.long)
    loss = nn.CTCLoss(blank=0, reduction="none", zero_infinity=False)(x, tgt, il, tl)
    return int(torch.argmin(loss)), loss


# ------------------------------------------------------------------ per seed
def log_probs(model, X_list, mu, sd, bs=32):
    model.eval()
    out = []
    with torch.no_grad():
        for b in range(0, len(X_list), bs):
            seqs = X_list[b:b + bs]
            X, lens, _, _ = m14.make_batch(seqs, [[1]] * len(seqs), mu, sd)
            lp, ol = model(X, lens)
            out += [lp[i, :ol[i]].numpy() for i in range(len(seqs))]
    return out


def score(refs, hyps):
    wer, S, D, I, N = m14.wer_of(refs, hyps)
    ser = np.mean([sum(m14.edit_ops(r, h)) > 0 for r, h in zip(refs, hyps)])
    return {"WER": wer, "S": S, "D": D, "I": I, "N": N, "SER": ser}


def run_seed(seed, data):
    ds, labels, id2g, tr, te, clean = data
    path = m14.MODELS_DIR / f"ctc_train{''.join(m14.TRAIN_SIGNERS)}_test{m14.TEST_SIGNER}_seed{seed}.pt"
    if not path.exists():
        print(f"seed {seed}: model nahi mila ({path.name}), skip")
        return None
    t0 = time.time()
    ck = torch.load(path, weights_only=True)
    if ck["vocab"] != id2g or ck["feature_names"] != ds.feature_names:
        sys.exit(f"{path.name}: vocab/features match nahi karte")
    torch.manual_seed(0)
    model = m14.CTCModel(clean[0].shape[1], len(id2g))
    model.load_state_dict(ck["state_dict"])
    mu, sd = ck["mu"].numpy(), ck["sd"].numpy()

    Ytr, Yte = [labels[i] for i in tr], [labels[i] for i in te]
    lp_tr = log_probs(model, [clean[i] for i in tr], mu, sd)
    lp_te = log_probs(model, [clean[i] for i in te], mu, sd)
    lm = BigramLM(Ytr, len(id2g) - 1)
    cnt = Counter((tuple(labels[i]), ds.meta["sentence_id"].iloc[i]) for i in tr)
    train_seqs = [(g, s, c) for (g, s), c in cnt.items()]

    # --- LM grid SIRF train par
    grid = []
    for w in LM_WEIGHTS:
        for b in LEN_BONUS:
            hyp = [beam_decode(lp, lm, w, b) for lp in lp_tr]
            grid.append({"lm_weight": w, "len_bonus": b, "train_WER": m14.wer_of(Ytr, hyp)[0]})
    gdf = pd.DataFrame(grid)
    best = gdf.sort_values(["train_WER", "lm_weight", "len_bonus"]).iloc[0]
    bw, bb = float(best["lm_weight"]), float(best["len_bonus"])
    print(f"  seed {seed}: LM grid (train) done, best lm_weight={bw}, len_bonus={bb} "
          f"(train WER {100 * best['train_WER']:.2f}%) | {time.time() - t0:.0f}s", flush=True)

    # --- test decoding
    hyps = {"greedy": [greedy(lp) for lp in lp_te],
            "beam_lm": [beam_decode(lp, lm, bw, bb) for lp in lp_te]}
    cand = [list(g) for g, _, _ in train_seqs]
    picks = [constrained(lp, cand)[0] for lp in lp_te]
    hyps["constrained"] = [cand[p] for p in picks]

    meta = ds.meta.iloc[te].reset_index(drop=True)
    true_sent = meta["sentence_id"].tolist()
    res, pred = {}, pd.DataFrame({"video_id": meta["video_id"], "domain": meta["domain"],
                                  "true_sentence": true_sent,
                                  "ref_gloss": [" ".join(id2g[t] for t in r) for r in Yte]})
    for mth in METHODS:
        h = hyps[mth]
        sc = score(Yte, h)
        if mth == "constrained":
            ns = [train_seqs[p][1] for p in picks]
        else:
            ns = [m14.nearest_sentence(x, train_seqs)[0] for x in h]
        sc["sentence_acc"] = float(np.mean([a == b for a, b in zip(ns, true_sent)]))
        res[mth] = sc
        pred[f"{mth}_hyp"] = [" ".join(id2g[t] for t in x) for x in h]
        pred[f"{mth}_wer"] = [round(sum(m14.edit_ops(r, x)) / len(r), 4) for r, x in zip(Yte, h)]
        pred[f"{mth}_sentence"] = ns
        pred[f"{mth}_sentence_correct"] = [a == b for a, b in zip(ns, true_sent)]

    out = OUT_ROOT / f"ctc_decode_seed{seed}"
    out.mkdir(parents=True, exist_ok=True)
    pred.to_csv(out / "predictions.csv", index=False)
    lines = [f"CTC decoding comparison - seed {seed} (test {m14.TEST_SIGNER}, {len(te)} videos, "
             f"{res['greedy']['N']} signs)", "=" * 70,
             f"Bigram LM: TRAIN ki {len(Ytr)} sequences, add-k={LM_K}. Beam={BEAM}.",
             f"Chuna gaya (sirf TRAIN WER se): lm_weight={bw}, len_bonus={bb}", "",
             f"{'method':<12} {'WER%':>7} {'S':>5} {'D':>5} {'I':>5} {'SER%':>7} {'SentAcc%':>9}"]
    for mth in METHODS:
        r = res[mth]
        lines.append(f"{mth:<12} {100 * r['WER']:7.2f} {r['S']:5d} {r['D']:5d} {r['I']:5d} "
                     f"{100 * r['SER']:7.2f} {100 * r['sentence_acc']:9.2f}")
    lines += ["", "LM grid (TRAIN videos par WER %):",
              gdf.assign(train_WER=lambda d: (100 * d["train_WER"]).round(2))
              .pivot(index="lm_weight", columns="len_bonus", values="train_WER").to_string()]
    (out / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines[:9 + len(METHODS)]))
    print(f"  seed {seed}: {time.time() - t0:.0f}s\n", flush=True)
    return {"seed": seed, "lm_weight": bw, "len_bonus": bb,
            **{f"{m}_{k}": v for m in METHODS for k, v in res[m].items()}}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    t0 = time.time()
    ds = load_dataset(drop_pose_z=False)
    labels, id2g = m14.load_labels(ds)
    sig = ds.signers
    tr = np.where(np.isin(sig, m14.TRAIN_SIGNERS))[0]
    te = np.where(sig == m14.TEST_SIGNER)[0]
    clean = [c12.with_velocity(a) for a in ds.X]
    data = (ds, labels, id2g, tr, te, clean)

    rows = [r for s in args.seeds if (r := run_seed(s, data)) is not None]
    if len(rows) > 1:
        df = pd.DataFrame(rows)
        fmt = lambda c, pct=True: f"{(100 if pct else 1) * df[c].mean():.2f} ± {(100 if pct else 1) * df[c].std(ddof=0):.2f}"
        md = [f"# CTC decoding - test {m14.TEST_SIGNER}, seeds {', '.join(map(str, df['seed']))}", "",
              "Mean ± std over seeds. LM settings har seed ke liye sirf TRAIN WER se chuni gayin "
              f"({', '.join(f's{r.seed}: w={r.lm_weight}, b={r.len_bonus}' for r in df.itertuples())}).", "",
              "| Method | WER % | S | D | I | SER % | Sentence acc % |", "|---|---|---|---|---|---|---|"]
        for m in METHODS:
            md.append(f"| {m} | {fmt(f'{m}_WER')} | {fmt(f'{m}_S', False)} | {fmt(f'{m}_D', False)} | "
                      f"{fmt(f'{m}_I', False)} | {fmt(f'{m}_SER')} | {fmt(f'{m}_sentence_acc')} |")
        (OUT_ROOT / "ctc_decode_summary.md").write_text("\n".join(md) + "\n", encoding="utf-8")
        print("\n".join(md))
    print(f"\nTotal waqt: {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
