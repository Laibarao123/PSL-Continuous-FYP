"""
09_preprocess_features.py - Raw landmarks ko model ke liye tayyar karna (Phase 2b, Step 1)

Input : features/raw/<video_id>.npy (T, 1662), annotations/videos.csv, annotations/gloss_vocab.csv
Output: features/processed/<video_id>.npy (T, D) float32, features/processed/feature_names.txt,
        annotations/dataset_index.csv, reports/preprocessing_report.csv,
        reports/preprocessing_summary.txt
features/raw/ ko sirf parha jata hai, badla nahi jata.

Steps (har video ke liye):
 1. HAND GAP FILLING: MediaPipe kabhi kabhi 1-2 frames ke liye haath kho deta hai (motion
    blur waghera). Har haath ke liye jo gap <= 5 frames ka ho AUR dono taraf haath detect
    hua ho, us ko linear interpolation se bhara jata hai. Lambe gaps aur shuru/aakhir ke
    missing frames zeros hi rehte hain (wahan haath sach mein frame se bahar ho sakta hai).
 2. FEATURE SELECTION: poore 1662 mein se sirf kaam ke points:
       pose upper body 15 points (0 nose, 11-22 shoulders/elbows/wrists/hand points,
       23-24 hips) x (x,y,z); dono haath 21 x (x,y,z); face 31 points (lips 12,
       eyebrows 10, eyes 8, nose tip 1) x (x,y,z). Face ke 468 points mein se zyada tar
       redundant hain; ye 31 points mooh, abru aur aankhon ke non-manual signals pakarte hain.
 3. NORMALIZATION (signer ki jagah aur jism ke size ka asar khatam karne ke liye):
       a) x aur z ko (width/height = 1920/1080) se multiply: MediaPipe x ko width se aur
          y ko height se normalize karta hai, is liye x aur y ki unit barabar karni hai.
       b) Har frame mein shoulders (pose 11, 12) ka midpoint subtract (x, y). Pose ka z bhi
          shoulder-mid z se subtract hota hai (pose z ka reference same hai). Haath/face ka z
          MediaPipe mein apne wrist/face ke relative hota hai, is liye us se kuch subtract nahi.
       c) Video ki median shoulder width se divide -> signer ka size / camera ki doori ka
          asar khatam. Missing part zeros hi rehta hai (shift/scale nahi hota). Agar kisi frame
          mein pose na ho to qareeb wale frame ka center liya jata hai.
 4. HAND-SHAPE FEATURES: har haath ke 21 points wrist (point 0) ke relative, haath ke size
    (wrist se middle finger MCP, point 9, ka faasla) se divide. Ye haath ki shakal batata hai,
    chahe haath jism ke kisi bhi hisse ke paas ho. Haath missing -> zeros.
 5. FLAGS: left_hand_present, right_hand_present (0/1; interpolated frame bhi 1 hai).
 6. IDLE TRIMMING (data nahi kat-ta, sirf bounds save hote hain): rest position mein haath
    kamar ke paas ruke hote hain. Har signer ki rest height (har wrist alag) = us signer ki
    saari videos ke aakhri 3 frames ki median (aakhir mein signer rest par hota hai; har signer
    ka rest posture alag hai, maslan S03/S04 ~0.75 aur S07/S08 ~0.95 shoulder-width neeche).
    Frame "active" hai agar koi wrist rest se > 0.25 shoulder-
    width upar ho, ya dono wrists ki smoothed speed > 0.12 shoulder-width/frame ho. Kam az kam
    3 lagatar active frames se pehla/aakhri active frame milta hai, phir 5 frames ka margin.
    Agar trimmed length asal ke 50% se kam bane to trim nahi hota (full video).
    trim_start inclusive aur trim_end EXCLUSIVE hai: model input = arr[trim_start:trim_end].
    Agar signing frame 0 par hi active ho ya aakhri frame tak chale to video "possibly
    truncated" flag hoti hai (recording der se shuru / jaldi band).
 7. Variable length rakhi jati hai (CTC ko poori sequence chahiye), 64 frames par resample
    nahi. Global standardization (mean/std) yahan NAHI; training mein har fold ke train data
    se hogi, taake test data ki maloomat training mein leak na ho.
 8. CHECKS: NaN/Inf, D sab files mein barabar, CTC feasibility (trimmed frames / 4 >=
    label_len? aur /2 ke saath), aur har feature group ki value range.

Chalane ka tareeqa:  venv\\Scripts\\python.exe scripts\\09_preprocess_features.py
"""
import sys

import numpy as np
import pandas as pd

from common import ANN_DIR, REPORTS_DIR, ROOT, VIDEOS_CSV
from feature_utils import FEATURES_DIR as RAW_DIR

sys.stdout.reconfigure(encoding="utf-8")
OUT_DIR = ROOT / "features" / "processed"
PROPS_CSV = REPORTS_DIR / "video_properties.csv"

# ---------------- Settings ----------------
MAX_GAP = 5
POSE_IDX = [0] + list(range(11, 23)) + [23, 24]                     # 15 points
FACE_GROUPS = {
    "lips": [61, 291, 0, 17, 37, 267, 84, 314, 13, 14, 78, 308],
    "brow": [70, 63, 105, 66, 107, 300, 293, 334, 296, 336],
    "eye": [33, 133, 159, 145, 362, 263, 386, 374],
    "nose": [1],
}
FACE_IDX = [i for g in FACE_GROUPS.values() for i in g]             # 31 points
POSE_NAMES = {0: "nose", 11: "l_shoulder", 12: "r_shoulder", 13: "l_elbow", 14: "r_elbow",
              15: "l_wrist", 16: "r_wrist", 17: "l_pinky", 18: "r_pinky", 19: "l_index",
              20: "r_index", 21: "l_thumb", 22: "r_thumb", 23: "l_hip", 24: "r_hip"}
RAISE_THR = 0.25        # shoulder-widths above rest = active
SPEED_THR = 0.12        # shoulder-widths / frame (smoothed, dono wrists ka jor)
MIN_RUN = 3
MARGIN = 5
MIN_KEEP = 0.5
DOWNSAMPLE = (4, 2)     # CTC feasibility ke liye model ka time reduction


def raw_parts(a):
    """Raw (T,1662) -> pose (T,33,4), lh (T,21,3), rh (T,21,3), face (T,468,3)."""
    T = len(a)
    return (a[:, 0:132].reshape(T, 33, 4).copy(), a[:, 132:195].reshape(T, 21, 3).copy(),
            a[:, 195:258].reshape(T, 21, 3).copy(), a[:, 258:1662].reshape(T, 468, 3).copy())


def present(x):
    return np.any(x.reshape(len(x), -1) != 0, axis=1)


def fill_gaps(h, max_gap=MAX_GAP):
    """Chhote andar ke gaps (<= max_gap, dono taraf haath) linear interpolate. Returns (h, mask, n_filled)."""
    m = present(h)
    out = h.copy()
    filled = 0
    T = len(h)
    t = 0
    while t < T:
        if m[t]:
            t += 1
            continue
        s = t
        while t < T and not m[t]:
            t += 1
        e = t  # gap = [s, e)
        if s > 0 and e < T and (e - s) <= max_gap:
            a, b = h[s - 1], h[e]
            for k in range(s, e):
                w = (k - (s - 1)) / (e - (s - 1))
                out[k] = (1 - w) * a + w * b
            filled += e - s
    return out, present(out), filled


def nearest_fill(values, mask):
    """mask False wale frames ko qareeb tareen valid frame ki value do."""
    if mask.all() or not mask.any():
        return values
    idx = np.where(mask)[0]
    pos = np.arange(len(values))
    j = np.searchsorted(idx, pos)
    j = np.clip(j, 1, len(idx) - 1) if len(idx) > 1 else np.zeros_like(j)
    left, right = idx[np.maximum(j - 1, 0)], idx[j]
    near = np.where(np.abs(pos - left) <= np.abs(right - pos), left, right)
    return values[near]


def hand_shape(h, m):
    """Wrist-relative, hand-size normalized 21x3 points (missing -> zeros)."""
    out = np.zeros_like(h)
    rel = h - h[:, :1, :]
    size = np.linalg.norm(rel[:, 9, :], axis=1)
    ok = m & (size > 1e-6)
    out[ok] = rel[ok] / size[ok, None, None]
    return out


def wrist_heights(a, aspect):
    """Raw array se dono wrists ki y, shoulder-center ke relative, shoulder-width units mein."""
    pose = raw_parts(a)[0]
    pose[..., 0] *= aspect
    m = present(pose)
    c = (pose[:, 11, 1] + pose[:, 12, 1]) / 2
    sw = np.median(np.linalg.norm(pose[m, 11, :2] - pose[m, 12, :2], axis=1))
    return (pose[:, 15, 1] - c) / sw, (pose[:, 16, 1] - c) / sw, m


def signer_rest_levels(vids, aspect_of):
    """
    Har signer ki rest (haath neeche) wrist height: us signer ki saari videos ke aakhri 3 frames
    ki median. (Videos ke aakhir mein signer rest position mein hota hai; har signer ka rest
    posture alag hai, is liye signer-wise.)
    """
    vals = {}
    for r in vids.itertuples():
        ly, ry, m = wrist_heights(np.load(RAW_DIR / f"{r.video_id}.npy"), aspect_of(r.video_id))
        k = np.where(m)[0][-3:]
        vals.setdefault(r.signer, []).append((np.median(ly[k]), np.median(ry[k])))
    return {s: tuple(np.median(np.array(v), axis=0)) for s, v in vals.items()}


def find_trim(pose_n, pose_m, rest):
    """Normalized pose se active (signing) hissa. rest = (left, right) signer ki rest height."""
    T = len(pose_n)
    lw, rw = pose_n[:, 15, :2], pose_n[:, 16, :2]
    ly, ry = lw[:, 1], rw[:, 1]                       # y neeche ki taraf barhta hai
    rest_l, rest_r = rest
    raise_ = np.maximum(rest_l - ly, rest_r - ry)
    sp = np.zeros(T)
    sp[1:] = np.linalg.norm(np.diff(lw, axis=0), axis=1) + np.linalg.norm(np.diff(rw, axis=0), axis=1)
    sp = np.convolve(sp, np.ones(3) / 3, mode="same")
    active = ((raise_ > RAISE_THR) | (sp > SPEED_THR)) & pose_m
    # sirf wo frames jo kam az kam MIN_RUN lagatar active run ka hissa hon
    run_ok = np.zeros(T, bool)
    t = 0
    while t < T:
        if active[t]:
            s = t
            while t < T and active[t]:
                t += 1
            if t - s >= MIN_RUN:
                run_ok[s:t] = True
        else:
            t += 1
    if not run_ok.any():
        return 0, T, False, False, False, raise_, sp
    first, last = np.where(run_ok)[0][[0, -1]]
    start, end = max(0, first - MARGIN), min(T, last + 1 + MARGIN)
    trunc_start, trunc_end = first == 0, last == T - 1
    trimmed = True
    if (end - start) < MIN_KEEP * T:
        start, end, trimmed = 0, T, False
    return start, end, trimmed, trunc_start, trunc_end, raise_, sp


def feature_names():
    names = [f"pose_{POSE_NAMES[i]}_{c}" for i in POSE_IDX for c in "xyz"]
    names += [f"lh_{j}_{c}" for j in range(21) for c in "xyz"]
    names += [f"rh_{j}_{c}" for j in range(21) for c in "xyz"]
    gname = {i: g for g, ids in FACE_GROUPS.items() for i in ids}
    names += [f"face_{gname[i]}_{i}_{c}" for i in FACE_IDX for c in "xyz"]
    names += [f"lhshape_{j}_{c}" for j in range(21) for c in "xyz"]
    names += [f"rhshape_{j}_{c}" for j in range(21) for c in "xyz"]
    names += ["left_hand_present", "right_hand_present"]
    return names


GROUP_PREFIX = {"pose": "pose_", "hands": ("lh_", "rh_"), "face": "face_",
                "hand_shape": ("lhshape_", "rhshape_"), "flags": ("left_hand", "right_hand")}


def process_video(a, aspect, rest):
    pose, lh, rh, face = raw_parts(a)
    T = len(a)
    pose_m, face_m = present(pose), present(face)
    lh_m0, rh_m0 = present(lh), present(rh)
    lh, lh_m, lh_f = fill_gaps(lh)
    rh, rh_m, rh_f = fill_gaps(rh)

    # (a) aspect fix: x, z * width/height
    for arr in (pose, lh, rh, face):
        arr[..., 0] *= aspect
        arr[..., 2] *= aspect

    # hand-shape (aspect-fixed coords par, scale-invariant)
    lhs, rhs = hand_shape(lh, lh_m), hand_shape(rh, rh_m)

    # (b, c) shoulder center + median shoulder width
    if not pose_m.any():
        raise ValueError("poori video mein pose nahi mila")
    center = (pose[:, 11, :3] + pose[:, 12, :3]) / 2          # (T,3)
    center = nearest_fill(center, pose_m)
    sw_all = np.linalg.norm(pose[:, 11, :2] - pose[:, 12, :2], axis=1)
    sw = float(np.median(sw_all[pose_m]))

    pose_xyz = pose[:, :, :3]
    pose_n = np.zeros_like(pose_xyz)
    pose_n[pose_m] = (pose_xyz[pose_m] - center[pose_m][:, None, :]) / sw
    cxy = np.zeros(3, np.float32)

    def norm_part(p, m):
        out = np.zeros_like(p)
        shift = center[:, None, :].copy()
        shift[..., 2] = 0                                      # haath/face z: sirf scale
        out[m] = (p[m] - shift[m]) / sw
        return out

    lh_n, rh_n, face_n = norm_part(lh, lh_m), norm_part(rh, rh_m), norm_part(face, face_m)

    feats = np.concatenate([
        pose_n[:, POSE_IDX].reshape(T, -1),
        lh_n.reshape(T, -1), rh_n.reshape(T, -1),
        face_n[:, FACE_IDX].reshape(T, -1),
        lhs.reshape(T, -1), rhs.reshape(T, -1),
        lh_m[:, None].astype(np.float32), rh_m[:, None].astype(np.float32),
    ], axis=1).astype(np.float32)

    start, end, trimmed, ts, te, _, _ = find_trim(pose_n, pose_m, rest)
    info = {
        "lh_detected_pct": 100 * lh_m0.mean(), "rh_detected_pct": 100 * rh_m0.mean(),
        "lh_filled_frames": lh_f, "rh_filled_frames": rh_f,
        "filled_pct": 100 * (lh_f + rh_f) / (2 * T),
        "lh_after_fill_pct": 100 * lh_m.mean(), "rh_after_fill_pct": 100 * rh_m.mean(),
        "shoulder_width": sw, "pose_missing_frames": int((~pose_m).sum()),
        "trim_start": start, "trim_end": end, "trim_applied": trimmed,
        "trimmed_pct": 100 * (1 - (end - start) / T),
        "active_at_start": ts, "active_at_end": te,
    }
    return feats, info


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    vids = pd.read_csv(VIDEOS_CSV, encoding="utf-8-sig")
    vocab = pd.read_csv(ANN_DIR / "gloss_vocab.csv", encoding="utf-8-sig")
    g2id = dict(zip(vocab["gloss_roman"], vocab["gloss_id"]))
    props = pd.read_csv(PROPS_CSV).set_index("video_id") if PROPS_CSV.exists() else None
    names = feature_names()
    (OUT_DIR / "feature_names.txt").write_text("\n".join(names) + "\n", encoding="utf-8")
    D = len(names)

    idx_rows, rep_rows, errors = [], [], []
    group_stats = {g: [] for g in GROUP_PREFIX}
    col_groups = {g: [i for i, n in enumerate(names) if n.startswith(p)] for g, p in GROUP_PREFIX.items()}

    def aspect_of(vid):
        if props is not None and vid in props.index:
            return float(props.loc[vid, "width"] / props.loc[vid, "height"])
        return 1920 / 1080

    rest_levels = signer_rest_levels(vids, aspect_of)
    print("Signer rest wrist height (left, right) [shoulder-widths neeche]: "
          + ", ".join(f"{s}=({l:.2f}, {r:.2f})" for s, (l, r) in sorted(rest_levels.items())), flush=True)

    for n, r in enumerate(vids.itertuples(), 1):
        try:
            a = np.load(RAW_DIR / f"{r.video_id}.npy")
            feats, info = process_video(a, aspect_of(r.video_id), rest_levels[r.signer])
            if feats.shape[1] != D:
                raise ValueError(f"D {feats.shape[1]} != {D}")
            if not np.isfinite(feats).all():
                raise ValueError("NaN/Inf")
            np.save(OUT_DIR / f"{r.video_id}.npy", feats)
        except Exception as e:  # noqa: BLE001
            errors.append(f"{r.video_id}: {e!r}")
            continue

        tokens = str(r.gloss_roman).split()
        ids = [g2id.get(t) for t in tokens]
        missing_tok = [t for t, i in zip(tokens, ids) if i is None]
        ids_str = " ".join(str(i) for i in ids if i is not None)
        L = len(tokens)
        repeats = sum(1 for x, y in zip(tokens, tokens[1:]) if x == y)
        Tt = info["trim_end"] - info["trim_start"]
        idx_rows.append({"video_id": r.video_id, "signer": r.signer, "domain": r.domain,
                         "sentence_id": r.sentence_id, "take": r.take, "include": bool(r.include),
                         "n_frames": len(feats), "trim_start": info["trim_start"],
                         "trim_end": info["trim_end"], "gloss_roman": r.gloss_roman,
                         "gloss_ids": ids_str, "label_len": L})
        rep = {"video_id": r.video_id, "signer": r.signer, "domain": r.domain,
               "include": bool(r.include), "n_frames": len(feats), "trimmed_frames": Tt}
        rep.update({k: (round(v, 4) if isinstance(v, float) else v) for k, v in info.items()})
        rep.update(label_len=L, label_repeats=repeats, missing_vocab_tokens=" ".join(missing_tok))
        for k in DOWNSAMPLE:
            rep[f"ctc_ok_div{k}"] = (Tt // k) >= L + repeats
        rep_rows.append(rep)
        for g, cols in col_groups.items():
            group_stats[g].append(feats[:, cols])
        if n % 80 == 0:
            print(f"  {n}/{len(vids)} done", flush=True)

    idx = pd.DataFrame(idx_rows)
    idx.to_csv(ANN_DIR / "dataset_index.csv", index=False, encoding="utf-8-sig")
    rep = pd.DataFrame(rep_rows)
    rep.to_csv(REPORTS_DIR / "preprocessing_report.csv", index=False)

    # ---------------- Summary / checks ----------------
    inc = rep[rep["include"]]
    out = ["PREPROCESSING SUMMARY", "=" * 70,
           f"Videos processed: {len(rep)} / {len(vids)} | errors: {len(errors)}",
           *[f"  ERROR {e}" for e in errors],
           f"Feature dimension D = {D}  (pose 45 | left hand 63 | right hand 63 | face 93 | "
           f"lh-shape 63 | rh-shape 63 | flags 2)"]
    dims = {np.load(OUT_DIR / f"{v}.npy", mmap_mode="r").shape[1] for v in rep["video_id"]}
    out.append(f"D sab files mein barabar: {'HAAN' if dims == {D} else f'NAHI {dims}'}")
    out.append("NaN/Inf: koi nahi (har file save se pehle check hui)" if not errors else "NaN/Inf: errors dekhein")
    miss = rep[rep["missing_vocab_tokens"].fillna("") != ""]
    out.append(f"Gloss tokens jo vocab mein nahi: {len(miss)} videos "
               f"{miss[['video_id', 'include', 'missing_vocab_tokens']].values.tolist()}")

    out += ["", "=== GAP FILLING (har haath, frames ka %) ==="]
    gf = rep.groupby("signer").agg(videos=("video_id", "count"), filled_pct=("filled_pct", "mean"),
                                    lh_before=("lh_detected_pct", "mean"), lh_after=("lh_after_fill_pct", "mean"),
                                    rh_before=("rh_detected_pct", "mean"), rh_after=("rh_after_fill_pct", "mean"),
                                    lh_filled_frames=("lh_filled_frames", "sum"),
                                    rh_filled_frames=("rh_filled_frames", "sum"))
    out.append(gf.round(2).to_string())
    out.append(f"Overall: filled {rep['filled_pct'].mean():.2f}% | left {rep['lh_detected_pct'].mean():.2f} -> "
               f"{rep['lh_after_fill_pct'].mean():.2f}% | right {rep['rh_detected_pct'].mean():.2f} -> "
               f"{rep['rh_after_fill_pct'].mean():.2f}% | total frames bhare: "
               f"{int(rep['lh_filled_frames'].sum() + rep['rh_filled_frames'].sum())}")

    out += ["", "=== SHOULDER WIDTH (aspect-fixed, image height units) ===",
            rep.groupby("signer")["shoulder_width"].describe()[["mean", "min", "max"]].round(3).to_string(),
            f"Pose missing frames (center qareeb se liya): {int(rep['pose_missing_frames'].sum())}"]

    out += ["", "=== IDLE TRIMMING ===",
            f"Trim lagaya: {int(rep['trim_applied'].sum())} / {len(rep)} videos "
            f"(baqi: 50% rule ya koi active hissa nahi)",
            f"Average trimmed: {rep['trimmed_pct'].mean():.1f}% frames | "
            f"avg length {rep['n_frames'].mean():.1f} -> {rep['trimmed_frames'].mean():.1f} frames",
            rep.groupby("signer").agg(trimmed_pct=("trimmed_pct", "mean"), frames=("n_frames", "mean"),
                                      trimmed_frames=("trimmed_frames", "mean"),
                                      not_trimmed=("trim_applied", lambda s: int((~s).sum()))).round(1).to_string()]
    nt = rep[~rep["trim_applied"]]
    out.append(f"Trim NAHI hua ({len(nt)}): " + ", ".join(nt["video_id"]))
    tr = rep[rep["active_at_start"] | rep["active_at_end"]]
    out += [f"\nPossibly truncated (signing frame 0 par shuru ya aakhri frame tak) ({len(tr)}):",
            tr[["video_id", "include", "n_frames", "trim_start", "trim_end", "active_at_start",
                "active_at_end"]].to_string(index=False) if len(tr) else "  Koi nahi."]

    out += ["", "=== CTC FEASIBILITY (include=True videos; required = label_len + lagatar repeats) ===",
            f"Label length: avg {inc['label_len'].mean():.2f}, max {inc['label_len'].max()} | "
            f"lagatar repeat wale labels: {int((inc['label_repeats'] > 0).sum())}"]
    for k in DOWNSAMPLE:
        f = inc[~inc[f"ctc_ok_div{k}"]]
        out.append(f"  trimmed_frames / {k} >= required: fail {len(f)} / {len(inc)}"
                   + (f" -> {f['video_id'].tolist()}" if len(f) else ""))
    inc_ratio = (inc["trimmed_frames"] / inc["label_len"])
    out.append(f"  Frames per sign (trimmed): avg {inc_ratio.mean():.1f}, min {inc_ratio.min():.1f} "
               f"({inc.loc[inc_ratio.idxmin(), 'video_id']})")
    out.append(f"  /4 ke baad sab se tight: " + ", ".join(
        f"{r.video_id} ({r.trimmed_frames // 4} vs {r.label_len})"
        for r in inc.assign(m=inc["trimmed_frames"] // 4 - inc["label_len"]).nsmallest(5, "m").itertuples()))

    out += ["", "=== FEATURE VALUE RANGE (saari videos, saare frames) ==="]
    for g, parts in group_stats.items():
        x = np.concatenate(parts)
        nz = x[x != 0]
        out.append(f"  {g:<11} cols={x.shape[1]:>3}  min={x.min():8.3f}  max={x.max():8.3f}  "
                   f"mean={x.mean():7.3f}  std={x.std():6.3f}  | non-zero mean={nz.mean():7.3f} "
                   f"zeros={100 * (x == 0).mean():.1f}%")
    text = "\n".join(out) + "\n"
    (REPORTS_DIR / "preprocessing_summary.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
