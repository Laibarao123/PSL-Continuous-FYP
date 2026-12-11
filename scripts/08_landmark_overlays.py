"""
08_landmark_overlays.py - Saved landmarks ko video par draw kar ke check (Phase 2a, Step 3)

Ye script kya karti hai:
  1. Videos chunti hai (options neeche). Koi option na do to purana tareeqa: har
     signer x domain se 1 video (16 videos), sentence 01 take T1 (agar wo include=False
     ho to us group ki pehli include=True video).
  2. Video ko usi tarah 25 FPS par resample karti hai jaise 06 ne kiya tha (same
     feature_utils.resample_frames), taake frame k aur .npy ki row k ek hi waqt ke hon.
  3. MediaPipe dobara NAHI chalti; features/raw/<video_id>.npy se saved landmarks parh
     kar draw hote hain:
        pose = green, left hand = blue, right hand = orange, face = halka grey dots
     Upar ki patti par: video_id, frame number, gloss_roman (annotations/videos.csv),
     L/R haath mila ya nahi. Excluded videos par laal "EXCLUDED".
  4. Trim bounds (annotations/dataset_index.csv, script 09 ka output): trim_start se pehle
     aur trim_end ke baad wale frames par halka grey parda aur "IDLE (trimmed)" likha hota hai.
  5. Output: reports/landmark_overlays/<signer>/<video_id>_overlay.mp4 (960x540, 25 FPS).
     Purane flat structure (reports/landmark_overlays/<video_id>_overlay.mp4) wali files
     khud signer folders mein move ho jati hain. Ye folder .gitignore mein hai.
  6. Resume: jo overlay pehle se bana ho aur us ke frames .npy ke barabar hon, skip.
     Nayi file pehle .tmp.mp4 naam se likhi jati hai aur poori hone par rename hoti hai.
  7. Shuru karne se pehle disk par khaali jagah check (kam az kam 3 GB); kam ho to ruk jati hai.
  Video wali script hai: akeli chalayein, koi aur video script saath nahi.

Chalane ka tareeqa:
  venv\\Scripts\\python.exe scripts\\08_landmark_overlays.py                 (16 sample videos)
  ... --all                                  (saari 640 videos)
  ... --video S04_TRANS04_T2                 (ek ya zyada, comma se: S04_TRANS04_T2,S04_BANK07_T3)
  ... --signer S04                           (ek signer ki saari videos)
  ... --domain BANK                          (ek domain; --signer ke saath bhi)
  ... --force                                (resume skip band; chuni hui overlays dobara banao)
"""
import argparse
import os
import shutil
import sys
import time

import cv2
import numpy as np
import pandas as pd
from mediapipe.python.solutions.hands_connections import HAND_CONNECTIONS
from mediapipe.python.solutions.pose_connections import POSE_CONNECTIONS

from common import ANN_DIR, RAW_DIR, REPORTS_DIR, VIDEOS_CSV, SIGNERS, DOMAINS
from feature_utils import (FEATURES_DIR, TARGET_FPS, POSE, LH, RH, FACE, load_durations,
                           resample_frames)

sys.stdout.reconfigure(encoding="utf-8")
OUT_DIR = REPORTS_DIR / "landmark_overlays"
INDEX_CSV = ANN_DIR / "dataset_index.csv"
OUT_W, OUT_H = 960, 540
BAR_H = 58
MIN_FREE_GB = 3.0
# BGR colours
GREEN, BLUE, ORANGE, FACE_C = (0, 200, 0), (255, 120, 0), (0, 140, 255), (200, 200, 200)
WHITE, GREY_TXT, RED = (255, 255, 255), (80, 80, 80), (40, 40, 230)
FONT = cv2.FONT_HERSHEY_SIMPLEX


def pts(vec, n, step):
    a = vec.reshape(n, step)
    return [(int(x * OUT_W), int(y * OUT_H)) for x, y in a[:, :2]]


def draw(img, row):
    face = row[FACE]
    if np.any(face):
        for p in pts(face, 468, 3):
            cv2.circle(img, p, 1, FACE_C, -1)
    pose = row[POSE]
    if np.any(pose):
        p = pts(pose, 33, 4)
        vis = pose.reshape(33, 4)[:, 3]
        for a, b in POSE_CONNECTIONS:
            if vis[a] > 0.3 and vis[b] > 0.3:
                cv2.line(img, p[a], p[b], GREEN, 2, cv2.LINE_AA)
        for i, q in enumerate(p):
            if vis[i] > 0.3:
                cv2.circle(img, q, 3, GREEN, -1)
    for sl, col in ((LH, BLUE), (RH, ORANGE)):
        h = row[sl]
        if np.any(h):
            p = pts(h, 21, 3)
            for a, b in HAND_CONNECTIONS:
                cv2.line(img, p[a], p[b], col, 2, cv2.LINE_AA)
            for q in p:
                cv2.circle(img, q, 3, col, -1)


def draw_header(img, vid, k, n, gloss, include, lh, rh, idle):
    if idle:  # trimmed (idle) frame: halka grey parda
        grey = np.full_like(img, 200)
        cv2.addWeighted(img, 0.55, grey, 0.45, 0, dst=img)
        cv2.putText(img, "IDLE (trimmed)", (OUT_W // 2 - 120, OUT_H - 24), FONT, 1.0, (60, 60, 60), 2,
                    cv2.LINE_AA)
    cv2.rectangle(img, (0, 0), (OUT_W, BAR_H), (0, 0, 0), -1)
    cv2.putText(img, f"{vid}   frame {k + 1}/{n}", (10, 22), FONT, 0.6, WHITE, 1, cv2.LINE_AA)
    cv2.putText(img, str(gloss), (10, 47), FONT, 0.6, (180, 230, 255), 1, cv2.LINE_AA)
    if not include:
        cv2.putText(img, "EXCLUDED", (OUT_W - 330, 24), FONT, 0.7, RED, 2, cv2.LINE_AA)
    cv2.putText(img, "L", (OUT_W - 90, 24), FONT, 0.7, BLUE if lh else GREY_TXT, 2, cv2.LINE_AA)
    cv2.putText(img, "R", (OUT_W - 50, 24), FONT, 0.7, ORANGE if rh else GREY_TXT, 2, cv2.LINE_AA)


def default_sample(vids):
    chosen = []
    for s in SIGNERS:
        for d in DOMAINS:
            g = vids[(vids["signer"] == s) & (vids["domain"] == d)].sort_values("video_id")
            pref = g[(g["video_id"] == f"{s}_{d}01_T1") & g["include"]]
            chosen.append((pref if len(pref) else g[g["include"]]).iloc[0]["video_id"])
    return chosen


def select_videos(args, vids):
    if args.video:
        ids = [v.strip() for v in args.video.split(",") if v.strip()]
        unknown = [v for v in ids if v not in set(vids["video_id"])]
        if unknown:
            sys.exit(f"Ye video_id videos.csv mein nahi: {unknown}")
        return ids
    if args.all or args.signer or args.domain:
        sel = vids
        if args.signer:
            sel = sel[sel["signer"] == args.signer.upper()]
        if args.domain:
            sel = sel[sel["domain"] == args.domain.upper()]
        if sel.empty:
            sys.exit("Is filter se koi video nahi mili.")
        return sorted(sel["video_id"])
    return default_sample(vids)


def out_path(vid):
    return OUT_DIR / vid.split("_")[0] / f"{vid}_overlay.mp4"


def migrate_flat_files():
    """Purane flat structure ki files ko signer folders mein le jao."""
    moved = 0
    for f in OUT_DIR.glob("*_overlay.mp4"):
        dst = out_path(f.name.replace("_overlay.mp4", ""))
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            os.replace(f, dst)
            moved += 1
    if moved:
        print(f"{moved} purani overlay files signer folders mein move huin.")


def frame_count(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else -1
    cap.release()
    return n


def make_overlay(vid, meta, trims, durations, force=False):
    npy = FEATURES_DIR / f"{vid}.npy"
    if not npy.exists():
        return "missing_npy", 0
    feats = np.load(npy)
    out = out_path(vid)
    if not force and out.exists() and frame_count(out) == len(feats):
        return "skipped", len(feats)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(out.stem + ".tmp.mp4")
    gloss, include = meta.get(vid, ("?", True))
    t_start, t_end = trims.get(vid, (0, len(feats)))
    wr = cv2.VideoWriter(str(tmp), cv2.VideoWriter_fourcc(*"mp4v"), TARGET_FPS, (OUT_W, OUT_H))
    if not wr.isOpened():
        raise IOError("VideoWriter nahi khula")
    n = 0
    try:
        for k, frame, _ in resample_frames(RAW_DIR / f"{vid}.mp4", durations.get(vid)):
            if k >= len(feats):
                break
            img = cv2.resize(frame, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
            row = feats[k]
            idle = not (t_start <= k < t_end)
            if idle:  # parda pehle, landmarks upar se (taake wo saaf dikhein)
                draw_header(img, vid, k, len(feats), gloss, include, False, False, True)
            draw(img, row)
            draw_header(img, vid, k, len(feats), gloss, include,
                        np.any(row[LH]), np.any(row[RH]), False)
            wr.write(img)
            n += 1
    finally:
        wr.release()
    if n != len(feats):
        tmp.unlink(missing_ok=True)
        raise RuntimeError(f"frames {n} != npy {len(feats)}")
    os.replace(tmp, out)
    return "ok", n


def main():
    ap = argparse.ArgumentParser(description="Landmark overlay videos")
    ap.add_argument("--all", action="store_true", help="saari 640 videos")
    ap.add_argument("--video", help="video_id(s), comma se alag")
    ap.add_argument("--signer", help="maslan S04")
    ap.add_argument("--domain", help="maslan BANK")
    ap.add_argument("--force", action="store_true",
                    help="resume skip na karo; chuni hui overlays dobara banao (purani overwrite)")
    args = ap.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    free_gb = shutil.disk_usage(OUT_DIR).free / 1e9
    print(f"Disk par khaali jagah: {free_gb:.1f} GB")
    if free_gb < MIN_FREE_GB:
        sys.exit(f"RUKA: kam az kam {MIN_FREE_GB} GB chahiye. Jagah khaali kar ke dobara chalayein.")
    migrate_flat_files()

    vids = pd.read_csv(VIDEOS_CSV, encoding="utf-8-sig")
    meta = {r.video_id: (r.gloss_roman, bool(r.include)) for r in vids.itertuples()}
    trims = {}
    if INDEX_CSV.exists():
        idx = pd.read_csv(INDEX_CSV, encoding="utf-8-sig")
        trims = {r.video_id: (int(r.trim_start), int(r.trim_end)) for r in idx.itertuples()}
    else:
        print("NOTE: dataset_index.csv nahi mili (09 chalayein); trim bounds nahi dikhenge.")
    durations = load_durations()
    todo = select_videos(args, vids)
    print(f"{len(todo)} videos -> {OUT_DIR}", flush=True)

    t0, made, counts, errors = time.time(), 0, {}, []
    for i, vid in enumerate(todo, 1):
        t1 = time.time()
        try:
            status, n = make_overlay(vid, meta, trims, durations, args.force)
        except Exception as e:  # noqa: BLE001
            status, n = "error", 0
            errors.append(f"{vid}: {e!r}")
        counts[status] = counts.get(status, 0) + 1
        dt = time.time() - t1
        if status == "ok":
            made += 1
        el = time.time() - t0
        eta = el / i * (len(todo) - i)
        print(f"[{i}/{len(todo)}] {vid}: {status} {n} fr, {dt:.1f}s | guzra {el / 60:.1f} min, "
              f"baqi ~{eta / 60:.1f} min", flush=True)

    size = sum(f.stat().st_size for f in OUT_DIR.rglob("*_overlay.mp4")) / 1e9
    print("\n===== SUMMARY =====")
    print(f"Status: {counts}")
    print(f"Waqt: {(time.time() - t0) / 60:.1f} min | folder size: {size:.2f} GB")
    for e in errors:
        print("ERROR", e)


if __name__ == "__main__":
    main()
