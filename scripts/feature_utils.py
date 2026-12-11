"""
feature_utils.py - Phase 2 (feature extraction) ka shared code.

Is mein:
  - Feature vector ka layout (1662 values per frame) aur har hisse ke column slices.
  - resample_frames(): video ko 25 FPS par "memory mein" resample karta hai. Nayi video
    file nahi banti. Har target time t = k/25 sec ke liye wo source frame liya jata hai
    jis ka timestamp (CAP_PROP_POS_MSEC) sab se qareeb ho. Kul output frames =
    round(duration * 25). Agar source FPS 25 se kam ho to kabhi kabhi ek frame do dafa
    aata hai, aur 29.6 FPS wali videos mein kuch frames chhoot jate hain.
  - expected_frames(): Phase 1 ki reports/video_properties.csv se duration le kar
    round(duration * 25).
  - presence_stats(): saved array se pose/face/haath kitne % frames mein mile.
Ye file khud kuch nahi chalati; scripts 06, 07, 08 isay import karti hain.
"""
import cv2
import numpy as np
import pandas as pd

from common import ROOT, REPORTS_DIR

TARGET_FPS = 25
FEATURES_DIR = ROOT / "features" / "raw"
PROPS_CSV = REPORTS_DIR / "video_properties.csv"

# ---- Vector layout: pose 132 | left hand 63 | right hand 63 | face 1404 = 1662 ----
N_POSE, N_HAND, N_FACE = 33, 21, 468
POSE = slice(0, 132)
LH = slice(132, 195)
RH = slice(195, 258)
FACE = slice(258, 1662)
DIM = 1662


def load_durations():
    """video_id -> duration_s (Phase 1 ki video_properties.csv se)."""
    if not PROPS_CSV.exists():
        return {}
    df = pd.read_csv(PROPS_CSV)
    return dict(zip(df["video_id"], df["duration_s"]))


def expected_frames(duration_s):
    return int(round(duration_s * TARGET_FPS))


def resample_frames(path, duration_s=None):
    """
    Generator: (k, frame_bgr, src_index) deta hai, k = 0..N-1, jahan N = round(duration*25).
    Source frames ek ek kar ke parhe jate hain (poori video memory mein nahi aati).
    Har target time k/25 ke liye pichla aur agla frame dekh kar qareeb wala chuna jata hai.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise IOError(f"video nahi khuli: {path}")
    src_fps = cap.get(cv2.CAP_PROP_FPS)
    if duration_s is None or not duration_s > 0:
        duration_s = cap.get(cv2.CAP_PROP_FRAME_COUNT) / src_fps
    n_out = expected_frames(duration_s)
    k = 0
    prev = None  # (timestamp_sec, frame, index)
    idx = 0
    try:
        while k < n_out:
            ok, frame = cap.read()
            if not ok:
                break
            ts = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if ts <= 0 and idx > 0:          # timestamp na mile to FPS se andaza
                ts = idx / src_fps
            cur = (ts, frame, idx)
            # Jab tak target time current frame se pehle ya barabar hai, qareeb wala do
            while k < n_out and k / TARGET_FPS <= ts:
                t = k / TARGET_FPS
                best = prev if (prev is not None and abs(prev[0] - t) < abs(ts - t)) else cur
                yield k, best[1], best[2]
                k += 1
            prev = cur
            idx += 1
        # Video khatam lekin targets baqi (aakhri frame ke baad ka waqt): aakhri frame dohrao
        while k < n_out and prev is not None:
            yield k, prev[1], prev[2]
            k += 1
    finally:
        cap.release()


def presence_stats(arr):
    """Saved (T, 1662) array se har hissa kitne % frames mein detect hua (zeros = nahi mila)."""
    T = max(len(arr), 1)
    pose = np.any(arr[:, POSE] != 0, axis=1)
    face = np.any(arr[:, FACE] != 0, axis=1)
    lh = np.any(arr[:, LH] != 0, axis=1)
    rh = np.any(arr[:, RH] != 0, axis=1)
    pct = lambda m: round(100.0 * m.sum() / T, 2)
    return {"pose_pct": pct(pose), "face_pct": pct(face), "left_hand_pct": pct(lh),
            "right_hand_pct": pct(rh), "both_hands_pct": pct(lh & rh),
            "any_hand_pct": pct(lh | rh), "no_hand_pct": pct(~(lh | rh))}


def is_valid_npy(path):
    """Resume ke liye: file 2D, 1662 columns, frames > 0, koi NaN/Inf nahi."""
    try:
        a = np.load(path)
        return a.ndim == 2 and a.shape[1] == DIM and a.shape[0] > 0 and np.isfinite(a).all()
    except Exception:  # noqa: BLE001
        return False
