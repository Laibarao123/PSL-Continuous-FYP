"""
06_extract_features.py - MediaPipe Holistic se landmark features (Phase 2a, Step 1)

Ye script kya karti hai:
  1. annotations/videos.csv se saari 640 videos leti hai. Excluded 4 videos (S03 TRANS-08)
     bhi extract hoti hain taake baad mein kaam aa sakein; report mein include column
     rehta hai, is liye training mein unhein alag kiya ja sakta hai.
  2. 25 FPS resampling: nayi video file nahi banti. Frames parhte waqt har target
     time t = k/25 ke liye sab se qareeb timestamp wala frame liya jata hai (memory mein).
     Output frames = round(duration * 25); duration Phase 1 ki video_properties.csv se.
     Wajah: videos ka FPS 24.6 se 29.6 tak mukhtalif hai (kuch variable FPS bhi hain);
     ek jaisa 25 FPS hone se har frame barabar waqt (40 ms) ka hota hai.
  3. MediaPipe Holistic (0.10.21): static_image_mode=False, model_complexity=1,
     smooth_landmarks=True, refine_face_landmarks=False, min_detection_confidence=0.5,
     min_tracking_confidence=0.5. Har video ke liye naya Holistic object banta hai, taake
     ek video ki tracking agli video mein na jaye. Frame BGR se RGB kar ke diya jata hai.
  4. Har frame ka vector = 1662 float32 values, is order mein:
        pose 33 x (x, y, z, visibility) = 132
        left hand 21 x (x, y, z)        =  63
        right hand 21 x (x, y, z)       =  63
        face 468 x (x, y, z)            = 1404
     Jo hissa detect na ho uski jagah zeros. x, y image ke hisaab se normalized (0-1) hain.
  5. Output: features/raw/<video_id>.npy, shape (frames, 1662).
  6. Resume: agar .npy pehle se hai aur valid hai (2D, 1662 columns, frames > 0, koi NaN
     nahi) to video skip hoti hai. File pehle .tmp mein likhi jati hai aur phir rename hoti
     hai, is liye beech mein rukne se adhuri .npy nahi bachti.
  7. 4 worker processes (har worker apna Holistic) chalte hain; progress aur andazan baqi
     waqt print hota hai.
  8. Report: reports/feature_extraction_report.csv (har video: src_fps, frames_25fps,
     pose/face/haath detection %, seconds_taken, status, error).
  raw_videos/ sirf parhi jati hain, modify nahi hoti.

Chalane ka tareeqa:
  venv\\Scripts\\python.exe scripts\\06_extract_features.py            (saari videos)
  venv\\Scripts\\python.exe scripts\\06_extract_features.py --limit 2  (test: pehli 2)
  --workers N  (default 4)
"""
import argparse
import os
import sys
import time
from multiprocessing import Pool

import cv2
import numpy as np
import pandas as pd

from common import RAW_DIR, REPORTS_DIR, VIDEOS_CSV
from feature_utils import (FEATURES_DIR, DIM, N_POSE, N_HAND, N_FACE, load_durations,
                           resample_frames, presence_stats, is_valid_npy)

sys.stdout.reconfigure(encoding="utf-8")
REPORT_CSV = REPORTS_DIR / "feature_extraction_report.csv"
COLS = ["video_id", "signer", "domain", "sentence_id", "take", "include", "src_fps",
        "frames_25fps", "pose_pct", "face_pct", "left_hand_pct", "right_hand_pct",
        "both_hands_pct", "no_hand_pct", "seconds_taken", "status", "error"]


def landmarks_to_vector(res):
    """Holistic result -> 1662 float32 vector (jo na mile wo zeros)."""
    v = np.zeros(DIM, dtype=np.float32)
    if res.pose_landmarks:
        v[0:132] = [c for l in res.pose_landmarks.landmark for c in (l.x, l.y, l.z, l.visibility)]
    if res.left_hand_landmarks:
        v[132:195] = [c for l in res.left_hand_landmarks.landmark for c in (l.x, l.y, l.z)]
    if res.right_hand_landmarks:
        v[195:258] = [c for l in res.right_hand_landmarks.landmark for c in (l.x, l.y, l.z)]
    if res.face_landmarks:
        v[258:1662] = [c for l in res.face_landmarks.landmark[:N_FACE] for c in (l.x, l.y, l.z)]
    return v


def process(job):
    """Ek video: resample -> Holistic -> .npy. Worker process mein chalta hai."""
    os.environ.setdefault("GLOG_minloglevel", "2")
    import mediapipe as mp  # worker ke andar import (har process ka apna)

    row = dict(job["meta"])
    out = FEATURES_DIR / f"{row['video_id']}.npy"
    path = RAW_DIR / f"{row['video_id']}.mp4"
    t0 = time.time()
    row.update(src_fps=None, frames_25fps=None, seconds_taken=0.0, status="", error="")
    try:
        cap = cv2.VideoCapture(str(path))
        row["src_fps"] = round(cap.get(cv2.CAP_PROP_FPS), 3)
        cap.release()
        if out.exists() and is_valid_npy(out):
            arr = np.load(out)
            row["status"] = "skipped_existing"
        else:
            feats = []
            last_src, last_vec = None, None
            with mp.solutions.holistic.Holistic(
                    static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                    refine_face_landmarks=False, min_detection_confidence=0.5,
                    min_tracking_confidence=0.5) as holistic:
                for k, frame, src_idx in resample_frames(path, job["duration"]):
                    if src_idx == last_src:      # same source frame dobara chuna gaya
                        feats.append(last_vec.copy())
                        continue
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    vec = landmarks_to_vector(holistic.process(rgb))
                    feats.append(vec)
                    last_src, last_vec = src_idx, vec
            if not feats:
                raise RuntimeError("koi frame nahi mila")
            arr = np.stack(feats).astype(np.float32)
            tmp = out.with_suffix(".tmp")
            with open(tmp, "wb") as f:
                np.save(f, arr)
            os.replace(tmp, out)
            row["status"] = "ok"
        row["frames_25fps"] = int(arr.shape[0])
        st = presence_stats(arr)
        st.pop("any_hand_pct")
        row.update(st)
    except Exception as e:  # noqa: BLE001
        row["status"] = "failed"
        row["error"] = repr(e)[:300]
    row["seconds_taken"] = round(time.time() - t0, 2)
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int, default=0, help="sirf pehli N videos (test)")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()

    FEATURES_DIR.mkdir(parents=True, exist_ok=True)
    vids = pd.read_csv(VIDEOS_CSV, encoding="utf-8-sig")
    durations = load_durations()
    jobs = [{"meta": {"video_id": r.video_id, "signer": r.signer, "domain": r.domain,
                      "sentence_id": r.sentence_id, "take": r.take, "include": bool(r.include)},
             "duration": durations.get(r.video_id)} for r in vids.itertuples()]
    if args.limit:
        jobs = jobs[:args.limit]
    print(f"{len(jobs)} videos, {args.workers} workers, output: {FEATURES_DIR}", flush=True)

    rows, t0 = [], time.time()
    with Pool(args.workers) as pool:
        for i, row in enumerate(pool.imap_unordered(process, jobs), 1):
            rows.append(row)
            el = time.time() - t0
            eta = el / i * (len(jobs) - i)
            print(f"[{i}/{len(jobs)}] {row['video_id']}: {row['status']} "
                  f"{row['frames_25fps']} fr, {row['seconds_taken']}s, "
                  f"hands L/R {row.get('left_hand_pct')}/{row.get('right_hand_pct')}% | "
                  f"guzra {el / 60:.1f} min, baqi ~{eta / 60:.1f} min {row['error']}", flush=True)

    df = pd.DataFrame(rows).reindex(columns=COLS).sort_values("video_id")
    # Test run (--limit) puri report ko overwrite na kare: purani rows ke saath merge
    if REPORT_CSV.exists() and args.limit:
        old = pd.read_csv(REPORT_CSV)
        df = pd.concat([old[~old["video_id"].isin(df["video_id"])], df]).sort_values("video_id")
    df.to_csv(REPORT_CSV, index=False)

    done = df[df["status"].isin(["ok", "skipped_existing"])]
    new = df[df["status"] == "ok"]
    print("\n===== SUMMARY =====")
    print(df["status"].value_counts().to_string())
    print(f"Total waqt: {(time.time() - t0) / 60:.1f} min")
    if len(new):
        print(f"Per video (worker ke andar): avg {new['seconds_taken'].mean():.1f}s, "
              f"{(new['seconds_taken'] / new['frames_25fps']).mean() * 1000:.0f} ms/frame")
    if len(done):
        print(f"Avg detection %: pose {done['pose_pct'].mean():.1f}, face {done['face_pct'].mean():.1f}, "
              f"left {done['left_hand_pct'].mean():.1f}, right {done['right_hand_pct'].mean():.1f}, "
              f"no hand {done['no_hand_pct'].mean():.1f}")
    failed = df[df["status"] == "failed"]
    if len(failed):
        print("FAILED:\n" + failed[["video_id", "error"]].to_string(index=False))


if __name__ == "__main__":
    main()
