"""
07_validate_features.py - Extracted features ka quality check (Phase 2a, Step 2)

Ye script kya karti hai:
  1. annotations/videos.csv ki har video ke liye features/raw/<video_id>.npy check karti hai:
       - file maujood hai?
       - shape 2D aur 1662 columns?  dtype float32?
       - koi NaN / Inf to nahi?
       - poori array zeros to nahi (yaani kuch bhi detect nahi hua)?
       - frames == round(duration * 25)?  (duration Phase 1 ki video_properties.csv se)
  2. Hand detection summary (har frame mein left/right haath mila ya nahi, zeros se pata
     chalta hai): overall, signer-wise, domain-wise aur sentence-wise.
  3. Wo videos list karti hai jin mein koi bhi haath 50% se kam frames mein mila
     (yaani "kam az kam ek haath" wale frames 50% se kam). Ye warning hai, FAIL nahi.
  4. Report: reports/feature_validation_report.txt, aakhir mein PASS / FAIL.
     FAIL tab jab koi file missing/kharab ho, NaN/Inf ho, all-zero ho ya frames ka farq ho.
  Sirf .npy parhi jati hain; videos nahi kholi jatin.

Chalane ka tareeqa:  venv\\Scripts\\python.exe scripts\\07_validate_features.py
"""
import sys
from datetime import datetime

import numpy as np
import pandas as pd

from common import REPORTS_DIR, VIDEOS_CSV
from feature_utils import FEATURES_DIR, DIM, load_durations, expected_frames, presence_stats

sys.stdout.reconfigure(encoding="utf-8")
LOW_HAND_THRESHOLD = 50.0


def main():
    vids = pd.read_csv(VIDEOS_CSV, encoding="utf-8-sig")
    durations = load_durations()
    rows = []
    for r in vids.itertuples():
        p = FEATURES_DIR / f"{r.video_id}.npy"
        row = {"video_id": r.video_id, "signer": r.signer, "domain": r.domain,
               "sentence_id": r.sentence_id, "include": bool(r.include), "problems": []}
        if not p.exists():
            row["problems"].append("missing")
            rows.append(row)
            continue
        try:
            a = np.load(p)
        except Exception as e:  # noqa: BLE001
            row["problems"].append(f"load error {e!r}")
            rows.append(row)
            continue
        exp = expected_frames(durations[r.video_id]) if r.video_id in durations else None
        row.update(frames=a.shape[0] if a.ndim else 0, expected=exp, dtype=str(a.dtype))
        if a.ndim != 2 or a.shape[1] != DIM:
            row["problems"].append(f"shape {a.shape}")
        if a.dtype != np.float32:
            row["problems"].append(f"dtype {a.dtype}")
        if not np.isfinite(a).all():
            row["problems"].append("NaN/Inf")
        if a.size == 0 or not np.any(a):
            row["problems"].append("all-zero")
        if exp is None:
            row["problems"].append("duration nahi mili")
        elif a.ndim == 2 and a.shape[0] != exp:
            row["problems"].append(f"frames {a.shape[0]} != expected {exp}")
        if a.ndim == 2 and a.shape[1] == DIM and a.shape[0] > 0:
            row.update(presence_stats(a))
            zero_frames = int((~np.any(a != 0, axis=1)).sum())
            row["all_zero_frames"] = zero_frames
        rows.append(row)

    df = pd.DataFrame(rows)
    bad = df[df["problems"].str.len() > 0]
    ok = df.dropna(subset=["any_hand_pct"]) if "any_hand_pct" in df else df.iloc[0:0]
    hand_cols = ["left_hand_pct", "right_hand_pct", "both_hands_pct", "any_hand_pct", "no_hand_pct"]

    def table(col):
        t = ok.groupby(col)[hand_cols + ["face_pct", "pose_pct"]].mean().round(1)
        t.insert(0, "videos", ok.groupby(col).size())
        return t.to_string()

    out = [f"Feature Validation Report - {datetime.now():%Y-%m-%d %H:%M}", "=" * 70,
           f"Videos in videos.csv : {len(df)}",
           f".npy files valid     : {len(df) - len(bad)}",
           f"Masail wali files    : {len(bad)}"]
    if len(bad):
        out += [f"  {r.video_id}: {', '.join(r.problems)}" for r in bad.itertuples()]
    if len(ok):
        fr = ok["frames"]
        out += ["",
                f"Frames per video: mean={fr.mean():.1f} min={fr.min()} max={fr.max()} | "
                f"total={int(fr.sum())} ({fr.sum() / 25 / 60:.1f} min @25fps)",
                f"Frames jahan kuch bhi detect nahi hua (poora vector zero): "
                f"{int(ok['all_zero_frames'].sum())} total, {int((ok['all_zero_frames'] > 0).sum())} videos mein",
                "", "=== HAND DETECTION: OVERALL (average % frames, videos ka average) ===",
                ok[hand_cols + ["face_pct", "pose_pct"]].mean().round(2).to_string(),
                "", "(Frame-weighted, yaani saare frames mila kar:)"]
        w = ok["frames"]
        out.append("  " + ", ".join(f"{c}={(ok[c] * w).sum() / w.sum():.2f}" for c in hand_cols))
        out += ["", "=== SIGNER-WISE ===", table("signer"),
                "", "=== DOMAIN-WISE ===", table("domain"),
                "", "=== SENTENCE-WISE (chaaron signers mila kar) ===", table("sentence_id")]
        low = ok[ok["any_hand_pct"] < LOW_HAND_THRESHOLD].sort_values("any_hand_pct")
        out += ["", f"=== Videos jin mein koi bhi haath < {LOW_HAND_THRESHOLD:.0f}% frames mein mila "
                    f"({len(low)}) ===",
                low[["video_id", "include", "any_hand_pct", "left_hand_pct", "right_hand_pct", "frames"]]
                .to_string(index=False) if len(low) else "  Koi nahi."]
        one = ok[(ok["left_hand_pct"] < LOW_HAND_THRESHOLD) | (ok["right_hand_pct"] < LOW_HAND_THRESHOLD)]
        out += ["", f"=== Videos jin mein left YA right haath (alag alag) < {LOW_HAND_THRESHOLD:.0f}% "
                    f"frames mein mila ({len(one)}) ===",
                one.sort_values("any_hand_pct")[["video_id", "include", "left_hand_pct", "right_hand_pct",
                                                 "any_hand_pct"]].to_string(index=False)
                if len(one) else "  Koi nahi.",
                "  (Note: ek-haath wale signs mein doosra haath neeche/frame se bahar ho sakta hai;"
                " ye zaroori nahi ke detection ghalat ho.)"]
        low2 = ok[(ok["any_hand_pct"] >= LOW_HAND_THRESHOLD) & (ok["any_hand_pct"] < 75)]
        out += ["", f"(Info) 50-75% wali videos: {len(low2)}",
                "", "10 sab se kam hand detection wali videos:",
                ok.nsmallest(10, "any_hand_pct")[["video_id", "any_hand_pct", "left_hand_pct",
                                                   "right_hand_pct"]].to_string(index=False)]
    out += ["", "=" * 70, f"RESULT: {'PASS' if len(bad) == 0 else f'FAIL ({len(bad)} files mein masla)'}"]
    text = "\n".join(out) + "\n"
    (REPORTS_DIR / "feature_validation_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
