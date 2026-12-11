"""
10_plot_trimming.py - Trimming aur normalization ka visual check (Phase 2b, Step 2)

Ye script kya karti hai:
  1. reports/figures/trimming_check.png
     12 random videos (har signer se 3, include=True, seed=42) ke liye do panels:
       - upar: dono wrists ki height (shoulder center se, shoulder-width units mein;
         upar = haath upar). Dashed line = us signer ki rest height, dotted = rest + 0.25
         (is se upar wrist "active" maana jata hai).
       - neeche: dono wrists ki smoothed speed (shoulder-width/frame), dotted = 0.12 threshold.
     Gray shaded hissa = jo trim hua (trim_start se pehle, trim_end ke baad). Aankh se
     dekha ja sakta hai ke signing ka shuru/aakhir sahi pakra gaya.
  2. reports/figures/normalized_skeleton.png
     Ek video (S04_BANK01_T1) ke normalized features (features/processed) se 3 frames
     (trimmed hisse ka shuru, beech, aakhir) ka skeleton: pose, dono haath, face points.
     Origin (0,0) = shoulders ka center; ek unit = shoulder width. Check: shoulders
     takreeban (+-0.5, 0) par hon, jism ki shakal sahi ho, haath kalai se jude hon.
  Data sirf parha jata hai (features/processed, annotations/dataset_index.csv).

Pehle 09_preprocess_features.py chalayein.
Chalane ka tareeqa:  venv\\Scripts\\python.exe scripts\\10_plot_trimming.py
"""
import importlib
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from common import ANN_DIR, REPORTS_DIR, ROOT, SIGNERS  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
pp = importlib.import_module("09_preprocess_features")
PROC = ROOT / "features" / "processed"
FIG_DIR = REPORTS_DIR / "figures"

LEFT_C, RIGHT_C = "#257de0", "#f47230"          # categorical slot 1, 2 (validated pair)
POSE_C, FACE_C = "#00b894", "#9c9c9c"
TEXT, TEXT2, GRID, TRIM_BG = "#191919", "#666666", "#e6e6e6", "#efefef"
SKELETON_VIDEO = "S04_BANK01_T1"

NAMES = (ROOT / "features" / "processed" / "feature_names.txt").read_text(encoding="utf-8").split()
COL = {n: i for i, n in enumerate(NAMES)}


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=TEXT2, labelsize=7, length=0)
    ax.grid(axis="y", color=GRID, linewidth=0.6)
    ax.set_axisbelow(True)


def wrist_series(x):
    lw = x[:, [COL["pose_l_wrist_x"], COL["pose_l_wrist_y"]]]
    rw = x[:, [COL["pose_r_wrist_x"], COL["pose_r_wrist_y"]]]
    sp = np.zeros(len(x))
    sp[1:] = np.linalg.norm(np.diff(lw, axis=0), axis=1) + np.linalg.norm(np.diff(rw, axis=0), axis=1)
    sp = np.convolve(sp, np.ones(3) / 3, mode="same")
    return -lw[:, 1], -rw[:, 1], sp                # minus: upar = positive


def trimming_figure(idx, rest):
    rng = np.random.default_rng(42)
    picks = []
    for s in SIGNERS:
        pool = idx[(idx["signer"] == s) & idx["include"]]["video_id"].tolist()
        picks += list(rng.choice(pool, 3, replace=False))
    fig = plt.figure(figsize=(15, 17), facecolor="white")
    gs = fig.add_gridspec(8, 3, height_ratios=[2, 1] * 4, hspace=0.25, wspace=0.18)
    for n, vid in enumerate(picks):
        r = idx.set_index("video_id").loc[vid]
        x = np.load(PROC / f"{vid}.npy")
        hl, hr, sp = wrist_series(x)
        t = np.arange(len(x))
        row, col = 2 * (n // 3), n % 3
        ax1 = fig.add_subplot(gs[row, col])
        ax2 = fig.add_subplot(gs[row + 1, col], sharex=ax1)
        rl, rr = rest[r["signer"]]
        rest_h = -min(rl, rr)
        for ax in (ax1, ax2):
            style(ax)
            ax.axvspan(-0.5, r["trim_start"] - 0.5, color=TRIM_BG, zorder=0, linewidth=0)
            ax.axvspan(r["trim_end"] - 0.5, len(x) - 0.5, color=TRIM_BG, zorder=0, linewidth=0)
            for b in (r["trim_start"] - 0.5, r["trim_end"] - 0.5):
                ax.axvline(b, color=TEXT, linewidth=1)
            ax.set_xlim(-0.5, len(x) - 0.5)
        ax1.axhline(rest_h, color=TEXT2, linestyle="--", linewidth=0.8)
        ax1.axhline(rest_h + pp.RAISE_THR, color=TEXT2, linestyle=":", linewidth=0.8)
        ax1.plot(t, hl, color=LEFT_C, linewidth=2, label="left wrist")
        ax1.plot(t, hr, color=RIGHT_C, linewidth=2, label="right wrist")
        ax2.axhline(pp.SPEED_THR, color=TEXT2, linestyle=":", linewidth=0.8)
        ax2.plot(t, sp, color=TEXT, linewidth=1.5)
        ax2.set_ylim(0, max(0.4, sp.max() * 1.1))
        plt.setp(ax1.get_xticklabels(), visible=False)
        trimmed = 100 * (1 - (r["trim_end"] - r["trim_start"]) / len(x))
        ax1.set_title(f"{vid}   trim [{r['trim_start']}, {r['trim_end']})  -{trimmed:.0f}%",
                      fontsize=9, color=TEXT, loc="left")
        if col == 0:
            ax1.set_ylabel("wrist height\n(shoulder-widths)", fontsize=8, color=TEXT2)
            ax2.set_ylabel("speed", fontsize=8, color=TEXT2)
        if row == 6:
            ax2.set_xlabel("frame (25 fps)", fontsize=8, color=TEXT2)
    h = [plt.Line2D([], [], color=LEFT_C, lw=2), plt.Line2D([], [], color=RIGHT_C, lw=2),
         plt.Line2D([], [], color=TEXT, lw=1.5), plt.Line2D([], [], color=TEXT2, ls="--", lw=0.8),
         plt.Line2D([], [], color=TEXT2, ls=":", lw=0.8), plt.Rectangle((0, 0), 1, 1, color=TRIM_BG)]
    fig.legend(h, ["left wrist height", "right wrist height", "wrist speed (both, smoothed)",
                   "signer rest height", "active threshold", "trimmed (idle)"],
               loc="upper center", ncol=6, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.955))
    fig.suptitle("Idle trimming check - 12 random videos (3 per signer)", fontsize=14,
                 color=TEXT, x=0.125, ha="left", y=0.975)
    out = FIG_DIR / "trimming_check.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out, picks


POSE_EDGES = [("l_shoulder", "r_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_wrist"),
              ("r_shoulder", "r_elbow"), ("r_elbow", "r_wrist"), ("l_shoulder", "l_hip"),
              ("r_shoulder", "r_hip"), ("l_hip", "r_hip")]
HAND_EDGES = [(0, 1), (1, 2), (2, 3), (3, 4), (0, 5), (5, 6), (6, 7), (7, 8), (5, 9), (9, 10),
              (10, 11), (11, 12), (9, 13), (13, 14), (14, 15), (15, 16), (13, 17), (0, 17),
              (17, 18), (18, 19), (19, 20)]


def pt(x, prefix):
    return np.array([x[COL[f"{prefix}_x"]], x[COL[f"{prefix}_y"]]])


def skeleton_figure(idx):
    r = idx.set_index("video_id").loc[SKELETON_VIDEO]
    x = np.load(PROC / f"{SKELETON_VIDEO}.npy")
    s, e = int(r["trim_start"]), int(r["trim_end"])
    frames = [s, (s + e) // 2, e - 1]
    fig, axes = plt.subplots(1, 3, figsize=(14, 6.2), facecolor="white")
    for ax, f, lab in zip(axes, frames, ["start (trim_start)", "middle", "end (trim_end - 1)"]):
        v = x[f]
        style(ax)
        ax.grid(color=GRID, linewidth=0.6)
        ax.axhline(0, color=TEXT2, linewidth=0.6)
        ax.axvline(0, color=TEXT2, linewidth=0.6)
        for a, b in POSE_EDGES:
            p, q = pt(v, f"pose_{a}"), pt(v, f"pose_{b}")
            ax.plot([p[0], q[0]], [p[1], q[1]], color=POSE_C, linewidth=2)
        for nm in ("nose", "l_shoulder", "r_shoulder", "l_elbow", "r_elbow", "l_wrist", "r_wrist",
                   "l_hip", "r_hip"):
            p = pt(v, f"pose_{nm}")
            ax.scatter(*p, s=22, color=POSE_C, zorder=3, edgecolor="white", linewidth=1)
        face = [n[:-2] for n in NAMES if n.startswith("face_") and n.endswith("_x")]
        fx = np.array([pt(v, n) for n in face])
        ax.scatter(fx[:, 0], fx[:, 1], s=8, color=FACE_C, zorder=3)
        for pre, c, flag in (("lh", LEFT_C, "left_hand_present"), ("rh", RIGHT_C, "right_hand_present")):
            if v[COL[flag]] < 0.5:
                continue
            h = np.array([pt(v, f"{pre}_{j}") for j in range(21)])
            for a, b in HAND_EDGES:
                ax.plot(h[[a, b], 0], h[[a, b], 1], color=c, linewidth=1.5)
            ax.scatter(h[:, 0], h[:, 1], s=10, color=c, zorder=4)
        ax.set_aspect("equal")
        ax.set_xlim(-1.6, 1.6)
        ax.set_ylim(2.6, -1.6)                     # image jaisa: y neeche ki taraf
        lh, rh = v[COL["left_hand_present"]] > 0.5, v[COL["right_hand_present"]] > 0.5
        ax.set_title(f"frame {f}  ({lab})   L={'yes' if lh else 'no'}  R={'yes' if rh else 'no'}",
                     fontsize=10, color=TEXT, loc="left")
        ax.set_xlabel("x (shoulder-widths)", fontsize=8, color=TEXT2)
    axes[0].set_ylabel("y (shoulder-widths, down = +)", fontsize=8, color=TEXT2)
    h = [plt.Line2D([], [], color=POSE_C, lw=2), plt.Line2D([], [], color=LEFT_C, lw=1.5),
         plt.Line2D([], [], color=RIGHT_C, lw=1.5),
         plt.Line2D([], [], color=FACE_C, marker="o", ls="", ms=4)]
    fig.legend(h, ["pose (upper body)", "left hand", "right hand", "face (31 points)"],
               loc="upper center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, 0.93))
    fig.suptitle(f"Normalized skeleton - {SKELETON_VIDEO}  (origin = shoulder center, "
                 "1 unit = shoulder width; image ke hisaab se: signer ka left = image ka right)",
                 fontsize=12, color=TEXT, x=0.06, ha="left", y=0.99)
    out = FIG_DIR / "normalized_skeleton.png"
    fig.savefig(out, dpi=110, bbox_inches="tight")
    plt.close(fig)
    return out, frames


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    idx = pd.read_csv(ANN_DIR / "dataset_index.csv", encoding="utf-8-sig")
    vids = pd.read_csv(ANN_DIR / "videos.csv", encoding="utf-8-sig")
    rest = pp.signer_rest_levels(vids, lambda v: 1920 / 1080)
    # wrist height plot mein y ko ulta (upar = +) dikhaya hai, is liye rest bhi isi hisaab se
    out1, picks = trimming_figure(idx, rest)
    print(f"{out1.name}: {picks}")
    out2, frames = skeleton_figure(idx)
    print(f"{out2.name}: {SKELETON_VIDEO} frames {frames}")


if __name__ == "__main__":
    main()
