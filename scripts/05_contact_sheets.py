"""
05_contact_sheets.py - Visual check ke liye contact sheets (Phase 1, Step 5)

Ye script kya karti hai:
  1. Har video se 3 frames nikalti hai: START (~5%), MIDDLE (50%), END (~95%).
     (Bilkul pehla/aakhri frame aksar khaali ya blur hota hai, is liye 5%/95%.)
  2. Har signer + domain ke liye ek JPG banati hai (4 x 4 = 16 images):
       har row = ek video (10 sentences x 4 takes = 40 rows), columns = start | middle | end
       Row ke upar video_id aur roman gloss likha hota hai; EXCLUDE wali videos ka
       label laal rang mein.
  3. Is se aankh se jaldi check ho jata hai: sahi signer hai? camera/lighting theek hai?
     video kati hui to nahi? start/end mein signing poori hai? galat file to nahi?
  4. Output: reports/contact_sheets/<SIGNER>_<DOMAIN>.jpg
  Videos sirf parhi jati hain; koi video file modify nahi hoti.

Chalane ka tareeqa:  venv\\Scripts\\python.exe scripts\\05_contact_sheets.py
"""
import sys
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np
import pandas as pd

from common import REPORTS_DIR, VIDEOS_CSV, SIGNERS, DOMAINS, parse_name, list_videos

sys.stdout.reconfigure(encoding="utf-8")
THUMB_H = 200          # thumbnail height (px); width aspect ratio se
LABEL_H = 26
POSITIONS = (0.05, 0.50, 0.95)
OUT_DIR = REPORTS_DIR / "contact_sheets"


def grab_frames(path):
    cap = cv2.VideoCapture(str(path))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for pos in POSITIONS:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(max(n - 1, 0) * pos))
        ok, fr = cap.read()
        frames.append(fr if ok else None)
    cap.release()
    return frames


def thumb(fr, w):
    if fr is None:
        img = np.full((THUMB_H, w, 3), 60, np.uint8)
        cv2.putText(img, "UNREADABLE", (10, THUMB_H // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)
        return img
    return cv2.resize(fr, (w, THUMB_H), interpolation=cv2.INTER_AREA)


def build_sheet(signer, domain, items, meta):
    rows, w = [], None
    for path, frames in items:
        if w is None:
            ref = next((f for f in frames if f is not None), None)
            w = int(THUMB_H * ref.shape[1] / ref.shape[0]) if ref is not None else int(THUMB_H * 16 / 9)
        strip = np.hstack([thumb(f, w) for f in frames])
        label = np.full((LABEL_H, strip.shape[1], 3), 255, np.uint8)
        gloss, include = meta.get(path.stem, ("?", True))
        txt = f"{path.stem}  |  {gloss}" + ("" if include else "  [EXCLUDED]")
        cv2.putText(label, txt, (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0) if include else (0, 0, 220), 1, cv2.LINE_AA)
        rows.append(np.vstack([label, strip]))
    header = np.full((40, rows[0].shape[1], 3), 230, np.uint8)
    cv2.putText(header, f"{signer} - {domain}   (columns: start 5% | middle 50% | end 95%)",
                (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2, cv2.LINE_AA)
    sheet = np.vstack([header] + rows)
    out = OUT_DIR / f"{signer}_{domain}.jpg"
    cv2.imwrite(str(out), sheet, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    meta = {}
    if VIDEOS_CSV.exists():
        v = pd.read_csv(VIDEOS_CSV, encoding="utf-8-sig")
        meta = {r.video_id: (r.gloss_roman, bool(r.include)) for r in v.itertuples()}
    groups = {}
    for p in list_videos():
        info = parse_name(p.name)
        if info:
            groups.setdefault((info["signer"], info["domain"]), []).append(p)
    for s in SIGNERS:
        for d in DOMAINS:
            paths = sorted(groups.get((s, d), []))
            if not paths:
                print(f"{s}_{d}: koi video nahi")
                continue
            with ThreadPoolExecutor(max_workers=6) as ex:
                frames = list(ex.map(grab_frames, paths))
            n_bad = sum(f is None for fr in frames for f in fr)
            out = build_sheet(s, d, list(zip(paths, frames)), meta)
            print(f"{out.name}: {len(paths)} videos, unreadable frames: {n_bad}")


if __name__ == "__main__":
    main()
