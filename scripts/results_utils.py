"""
results_utils.py - Phase 3 ke results ka shared hissa (scripts 11 aur 12 isay import karti hain)

Har model ki predictions (video_id, setting, seed, test_signer, y_true, y_pred) se ye banata hai
(reports/results/phase3/<model>/ mein):
  - metrics.txt         : accuracy aur macro-F1 (mean +- std seeds par), per-fold accuracy,
                          domain accuracy (predicted sentence ka domain sahi hai ya nahi),
                          truncated_start videos vs baqi ki accuracy
  - per_signer.csv      : har test signer ki accuracy / macro-F1 / domain accuracy
  - per_domain.csv      : har domain ki accuracy aur domain accuracy
  - per_sentence_recall.csv
  - top_confusions.csv  : sab se zyada confuse hone wale 10 sentence pairs (dono taraf mila kar)
  - confusion.png       : 40x40 confusion matrix (row-normalized = recall), saare seeds mila kar
Aur reports/results/phase3/comparison.md + comparison.csv: saare maujood models ka muqabla.
Accuracy ek seed ke andar chaaron folds ki saari test videos mila kar (pooled) nikalti hai;
phir seeds par mean +- std.
"""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from sklearn.metrics import confusion_matrix, f1_score  # noqa: E402

from common import REPORTS_DIR  # noqa: E402

RESULTS_DIR = REPORTS_DIR / "results" / "phase3"
# comparison table ka order: (folder key, dikhane wala naam)
MODELS = [("svm", "SVM (RBF, stats)"), ("rf", "Random Forest (500, stats)"),
          ("bigru", "BiGRU (with pose z)"), ("bigru_no_pose_z", "BiGRU (without pose z)"),
          ("bigru_noval", "BiGRU no-val, fixed epochs (with pose z)"),
          ("bigru_noval_no_pose_z", "BiGRU no-val, fixed epochs (without pose z)")]
TEXT, TEXT2 = "#191919", "#666666"


def _fmt(vals):
    vals = np.asarray(vals, float)
    return f"{100 * vals.mean():.2f} +- {100 * vals.std():.2f}" if len(vals) > 1 else f"{100 * vals.mean():.2f}"


def _add_cols(pred, ds):
    m = ds.meta.set_index("video_id")
    pred = pred.copy()
    pred["domain"] = pred["video_id"].map(m["domain"])
    pred["truncated_start"] = pred["video_id"].map(m["truncated_start"])
    pred["correct"] = pred["y_true"] == pred["y_pred"]
    pred["domain_correct"] = ds.sent_domain[pred["y_true"]] == ds.sent_domain[pred["y_pred"]]
    return pred


def per_seed(pred):
    rows = []
    for seed, g in pred.groupby("seed"):
        rows.append({"seed": seed, "acc": g["correct"].mean(),
                     "f1": f1_score(g["y_true"], g["y_pred"], average="macro"),
                     "domain_acc": g["domain_correct"].mean(),
                     "acc_trunc": g.loc[g["truncated_start"], "correct"].mean(),
                     "acc_rest": g.loc[~g["truncated_start"], "correct"].mean()})
    return pd.DataFrame(rows)


def evaluate(pred, ds, model_key, title):
    """pred: video_id, setting, seed, test_signer, y_true, y_pred. Har setting alag evaluate."""
    out_dir = RESULTS_DIR / model_key
    out_dir.mkdir(parents=True, exist_ok=True)
    pred = _add_cols(pred, ds)
    pred.to_csv(out_dir / "predictions.csv", index=False)
    lines = [f"{title}", "=" * 70]
    for setting, P in pred.groupby("setting", sort=False):
        s = per_seed(P)
        lines += [f"\n### Setting: {setting}  (seeds: {sorted(P['seed'].unique())}, "
                  f"test videos per seed: {len(P) // P['seed'].nunique()})",
                  f"Accuracy        : {_fmt(s['acc'])} %",
                  f"Macro-F1        : {_fmt(s['f1'])} %",
                  f"Domain accuracy : {_fmt(s['domain_acc'])} %  (predicted sentence ka domain sahi)",
                  f"truncated_start videos: {_fmt(s['acc_trunc'])} %  (n={int(P['truncated_start'].sum() // P['seed'].nunique())})"
                  f" | baqi: {_fmt(s['acc_rest'])} %"]
        tag = "" if setting == "LOSO" else f"_{setting}"
        sig = P.groupby(["test_signer", "seed"]).apply(lambda g: pd.Series({
            "acc": g["correct"].mean(), "f1": f1_score(g["y_true"], g["y_pred"], average="macro"),
            "domain_acc": g["domain_correct"].mean()}), include_groups=False).groupby("test_signer").agg(["mean", "std"])
        sig.columns = [f"{a}_{b}" for a, b in sig.columns]
        (100 * sig).round(2).to_csv(out_dir / f"per_signer{tag}.csv")
        lines += ["", "Per test signer (%, mean / std over seeds):", (100 * sig).round(2).to_string()]
        dom = P.groupby("domain")[["correct", "domain_correct"]].mean().mul(100).round(2)
        dom.columns = ["acc", "domain_acc"]
        dom.to_csv(out_dir / f"per_domain{tag}.csv")
        lines += ["", "Per domain (%, saare seeds):", dom.to_string()]
        rec = P.groupby("y_true")["correct"].mean().mul(100).round(1)
        rec.index = [ds.sentences[i] for i in rec.index]
        rec.rename("recall_pct").to_csv(out_dir / f"per_sentence_recall{tag}.csv", index_label="sentence_id")
        lines += ["", "Sab se kam recall wale 8 sentences: " + ", ".join(
            f"{k} {v:.0f}%" for k, v in rec.nsmallest(8).items())]
        cm = confusion_matrix(P["y_true"], P["y_pred"], labels=range(len(ds.sentences)))
        sym = cm + cm.T
        np.fill_diagonal(sym, 0)
        iu = np.triu_indices(len(ds.sentences), 1)
        order = np.argsort(-sym[iu])[:10]
        top = pd.DataFrame([{"sentence_a": ds.sentences[iu[0][k]], "sentence_b": ds.sentences[iu[1][k]],
                             "a_as_b": cm[iu[0][k], iu[1][k]], "b_as_a": cm[iu[1][k], iu[0][k]],
                             "total": sym[iu][k]} for k in order if sym[iu][k] > 0])
        top.to_csv(out_dir / f"top_confusions{tag}.csv", index=False)
        lines += ["", "Top confused pairs (saare seeds mila kar):",
                  top.to_string(index=False) if len(top) else "  koi nahi"]
        plot_confusion(cm, ds.sentences, f"{title} - {setting}", out_dir / f"confusion{tag}.png")
    (out_dir / "metrics.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    write_comparison(ds)
    return "\n".join(lines)


def plot_confusion(cm, labels, title, path):
    rown = cm / np.maximum(cm.sum(1, keepdims=True), 1)
    fig, ax = plt.subplots(figsize=(13, 12), facecolor="white")
    im = ax.imshow(rown, cmap="Blues", vmin=0, vmax=1)
    ax.set_xticks(range(len(labels)), labels, rotation=90, fontsize=7, color=TEXT2)
    ax.set_yticks(range(len(labels)), labels, fontsize=7, color=TEXT2)
    for b in range(10, len(labels), 10):  # domain boundaries
        ax.axhline(b - 0.5, color="#9c9c9c", linewidth=0.8)
        ax.axvline(b - 0.5, color="#9c9c9c", linewidth=0.8)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.tick_params(length=0)
    ax.set_xlabel("predicted sentence", color=TEXT2)
    ax.set_ylabel("true sentence", color=TEXT2)
    ax.set_title(f"{title}\n(row-normalized: har row = us sentence ki recall; lines = domain boundaries)",
                 loc="left", fontsize=11, color=TEXT)
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.outline.set_visible(False)
    cb.ax.tick_params(labelsize=8, colors=TEXT2, length=0)
    fig.savefig(path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def write_comparison(ds):
    rows = []
    for key, name in MODELS:
        f = RESULTS_DIR / key / "predictions.csv"
        if not f.exists():
            continue
        pred = pd.read_csv(f)
        for setting, P in pred.groupby("setting", sort=False):
            s = per_seed(P)
            row = {"model": name, "setting": setting, "seeds": P["seed"].nunique(),
                   "accuracy_%": _fmt(s["acc"]), "macro_f1_%": _fmt(s["f1"]),
                   "domain_acc_%": _fmt(s["domain_acc"]),
                   "acc_truncated_%": _fmt(s["acc_trunc"]), "acc_rest_%": _fmt(s["acc_rest"])}
            if setting == "LOSO":
                for sg, g in P.groupby("test_signer"):
                    row[f"acc_{sg}_%"] = round(100 * g["correct"].mean(), 2)
            rows.append(row)
    if not rows:
        return
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "comparison.csv", index=False)
    md = ["# Phase 3 - 40-sentence classification comparison", "",
          "LOSO = Leave-One-Signer-Out (4 folds, pooled 636 test videos per seed). "
          "signer_dep_T4 = T1-T3 train, T4 test (sab signers). Values: mean +- std over seeds.", "",
          "| " + " | ".join(df.columns) + " |", "|" + "---|" * len(df.columns)]
    md += ["| " + " | ".join("" if pd.isna(v) else str(v) for v in r) + " |" for r in df.itertuples(index=False)]
    missing = [n for k, n in MODELS if not (RESULTS_DIR / k / "predictions.csv").exists()]
    if missing:
        md += ["", "Abhi tak nahi chale: " + ", ".join(missing)]
    (RESULTS_DIR / "comparison.md").write_text("\n".join(md) + "\n", encoding="utf-8")
