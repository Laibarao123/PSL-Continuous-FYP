"""
pipeline.py - Phase 7 demo ka poora pipeline (UI ke baghair). app.py isay import karta hai.

Ye file naya logic kam se kam rakhti hai; purani scripts ke functions reuse hote hain:
  - feature_utils.resample_frames      : video ko 25 FPS par (memory mein) resample  (script 06 jaisa)
  - 06.landmarks_to_vector              : MediaPipe Holistic result -> 1662 values
  - 09.process_video / signer_rest_levels / wrist_heights : D=392 preprocessing + idle trim
  - 08.draw                             : landmark/skeleton overlay (chhoti resolution par)
  - 12.with_velocity, 14.CTCModel/make_batch/edit_ops     : model input, model, WER

Steps:
 1) extract(video)   : MediaPipe Holistic (06 wali settings) + 25 FPS; saath hi overlay video (.webm)
 2) preprocess(raw)  : 09 jaisa D=392. Idle trim ke liye rest height: signer naam se pehchana ho
                       (S03/S04/S07/S08) to us signer ki rest height (09 wala tareeqa, features/raw
                       se), warna isi video ke aakhri 3 frames se. Hand-shape [-3, 3] clip (data_loader).
 3) predict(feats)   : models/ctc_dep_testS04T4_seed{0,1,2}_v2_lstm.pt teeno ka ensemble:
                       CTC log-probs ka average + sentence-head probabilities ka average.
                       Standardization: signer pehchana ho to us ka saved scaler, warna saved
                       signer scalers ka average.
 4) Greedy CTC decode; har sign ka confidence = us sign ke output steps par us class ki average
    probability. Sentence head ke top-3.
 5) compare_truth()  : naam dataset jaisa ho (S04_BANK01_T4) to asal gloss, WER (S/D/I), sentence
                       sahi/ghalat, aur warning agar video training mein thi (S04 T4 ke ilawa sab).
Koi training nahi; raw_videos/, features/ aur models/ sirf parhe jate hain.
Baad mein TTS: run() ka result dict (gloss, sentence text) seedha TTS ko diya ja sakta hai.
"""
import importlib
import os
import re
import sys
import time
from pathlib import Path

os.environ.setdefault("GLOG_minloglevel", "2")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from common import ANN_DIR, GLOSS_XLSX, RAW_DIR, REPORTS_DIR, SIGNERS, VIDEOS_CSV  # noqa: E402
from data_loader import SHAPE_CLIP  # noqa: E402
from feature_utils import FEATURES_DIR as RAW_FEAT_DIR, LH, RH, load_durations, resample_frames  # noqa: E402

m06 = importlib.import_module("06_extract_features")
m08 = importlib.import_module("08_landmark_overlays")
m09 = importlib.import_module("09_preprocess_features")
m12 = importlib.import_module("12_train_classifier")
m14 = importlib.import_module("14_train_ctc")

MODEL_PATHS = [ROOT / "models" / f"ctc_dep_testS04T4_seed{s}_v2_lstm.pt" for s in (0, 1, 2)]
TEST_SIGNER, TEST_TAKE = "S04", "T4"          # in models ka test split (baqi sab training mein tha)
OVERLAY_W, OVERLAY_H = 480, 270
STEP_FRAMES = 4                               # model ka time reduction (2 conv, stride 2)
FPS = 25
NAME_PAT = re.compile(r"(S\d{2})_(HOSP|NADRA|BANK|TRANS)(\d{2})_(T[1-4])", re.I)
SIGNER_PAT = re.compile(r"(?<![A-Z0-9])(S03|S04|S07|S08)(?![0-9])", re.I)


# ------------------------------------------------------------------ resources (ek dafa load)
def load_models():
    """Teeno seeds load. Returns dict: models, scalers, vocab, feature_names, config."""
    models, scalers, cfg = [], [], None
    for p in MODEL_PATHS:
        ck = torch.load(p, weights_only=True)
        c = ck["config"]
        m = m14.CTCModel(c["input_dim"], c["n_classes"], c.get("n_sent", 0), c.get("rnn", "gru"))
        m.load_state_dict(ck["state_dict"])
        m.eval()
        models.append(m)
        scalers.append({s: (v["mu"].numpy(), v["sd"].numpy()) for s, v in ck["signer_scalers"].items()})
        cfg = cfg or {**c, "train_seconds": ck["train_seconds"]}
        vocab, names = ck["vocab"], ck["feature_names"]
    if names != m09.feature_names():
        raise RuntimeError("Model ke feature names 09 ke feature_names() se match nahi karte")
    return {"models": models, "scalers": scalers, "vocab": vocab, "feature_names": names, "config": cfg,
            "paths": [p.name for p in MODEL_PATHS]}


def load_annotations():
    """videos.csv, sentence texts (Urdu + English), signer rest levels (09 wala tareeqa)."""
    vids = pd.read_csv(VIDEOS_CSV, encoding="utf-8-sig")
    vocab = pd.read_csv(ANN_DIR / "gloss_vocab.csv", encoding="utf-8-sig")
    g2id = dict(zip(vocab["gloss_roman"], vocab["gloss_id"]))
    sentences = sorted(vids.loc[vids["include"].astype(bool), "sentence_id"].unique())   # data_loader order
    xl = pd.read_excel(GLOSS_XLSX, sheet_name=0)
    text = {}
    for sid in sentences:
        r = xl[xl["sentence_id"] == sid].iloc[0]
        text[sid] = {"urdu": str(r["urdu_text"]), "english": str(r.get("intent_en", ""))}
    props_csv = REPORTS_DIR / "video_properties.csv"
    props = pd.read_csv(props_csv).set_index("video_id") if props_csv.exists() else None

    def aspect_of(vid):
        if props is not None and vid in props.index:
            return float(props.loc[vid, "width"] / props.loc[vid, "height"])
        return 1920 / 1080

    have = vids[[(RAW_FEAT_DIR / f"{v}.npy").exists() for v in vids["video_id"]]]
    rest = m09.signer_rest_levels(have, aspect_of) if len(have) else {}
    return {"videos": vids.set_index("video_id"), "g2id": g2id, "sentences": sentences, "text": text,
            "rest": rest}


def dataset_videos():
    """Dropdown ke liye raw_videos/ ki mp4 files (sirf naam)."""
    return sorted(p.name for p in RAW_DIR.glob("*.mp4"))


# ------------------------------------------------------------------ naam se maloomat
def parse_video_name(filename):
    """S04_BANK01_T4.mp4 -> dict(video_id, signer, sentence_id, take); signer akela bhi mil sakta hai."""
    stem = Path(filename).stem.upper()
    m = NAME_PAT.search(stem)
    if m:
        s, d, n, t = m.groups()
        return {"video_id": f"{s}_{d}{n}_{t}", "signer": s, "sentence_id": f"{d}-{n}", "take": t}
    m = SIGNER_PAT.search(stem)
    return {"video_id": None, "signer": m.group(1).upper() if m else None, "sentence_id": None, "take": None}


# ------------------------------------------------------------------ 1) extraction (+ overlay)
def extract(video_path, overlay_path=None, duration=None):
    """06 jaisa: 25 FPS resample + Holistic (same settings). Saath mein chhota overlay (08.draw).
    Returns (raw (T,1662), aspect, overlay_path ya None)."""
    import mediapipe as mp

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise IOError(f"video nahi khuli: {video_path}")
    w, h = cap.get(cv2.CAP_PROP_FRAME_WIDTH), cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    cap.release()
    aspect = float(w / h) if h else 1920 / 1080

    wr = None
    if overlay_path is not None:
        m08.OUT_W, m08.OUT_H = OVERLAY_W, OVERLAY_H          # 08.draw inhi globals se scale karta hai
        wr = cv2.VideoWriter(str(overlay_path), cv2.VideoWriter_fourcc(*"VP80"), FPS, (OVERLAY_W, OVERLAY_H))
        if not wr.isOpened():
            wr = None
    feats, last_src, last_vec = [], None, None
    try:
        with mp.solutions.holistic.Holistic(
                static_image_mode=False, model_complexity=1, smooth_landmarks=True,
                refine_face_landmarks=False, min_detection_confidence=0.5,
                min_tracking_confidence=0.5) as holistic:
            for k, frame, src_idx in resample_frames(video_path, duration):
                if src_idx == last_src:                      # same source frame dobara (06 jaisa)
                    vec = last_vec.copy()
                else:
                    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                    rgb.flags.writeable = False
                    vec = m06.landmarks_to_vector(holistic.process(rgb))
                    last_src, last_vec = src_idx, vec
                feats.append(vec)
                if wr is not None:
                    img = cv2.resize(frame, (OVERLAY_W, OVERLAY_H), interpolation=cv2.INTER_AREA)
                    m08.draw(img, vec)
                    wr.write(img)
    finally:
        if wr is not None:
            wr.release()
    if not feats:
        raise RuntimeError("video se koi frame nahi mila")
    return np.stack(feats).astype(np.float32), aspect, (overlay_path if wr is not None else None)


# ------------------------------------------------------------------ 2) preprocessing
def own_rest_level(raw, aspect):
    """Signer pehchana na ho: isi video ke aakhri 3 pose frames ki wrist height (09 ka tareeqa, ek video)."""
    ly, ry, m = m09.wrist_heights(raw, aspect)
    k = np.where(m)[0][-3:]
    if len(k) == 0:
        raise ValueError("video mein pose nahi mila")
    return float(np.median(ly[k])), float(np.median(ry[k]))


def preprocess(raw, aspect, signer, rest_table):
    """09.process_video (D=392) + trim + hand-shape clip. Returns (trimmed feats, info dict)."""
    if signer in rest_table:
        rest, rest_src = rest_table[signer], f"signer {signer} ki rest height"
    else:
        rest, rest_src = own_rest_level(raw, aspect), "isi video ke aakhri frames"
    feats, info = m09.process_video(raw, aspect, rest)
    a = feats[info["trim_start"]:info["trim_end"]].copy()
    names = m09.feature_names()
    shape_cols = np.array([n.startswith(("lhshape_", "rhshape_")) for n in names])
    a[:, shape_cols] = np.clip(a[:, shape_cols], -SHAPE_CLIP, SHAPE_CLIP)
    info = {**info, "rest_source": rest_src, "n_frames": len(feats)}
    return a.astype(np.float32), info


# ------------------------------------------------------------------ 3-4) model + decode
def scaler_for(table, signer):
    if signer in table:
        return table[signer]
    return (np.mean([v[0] for v in table.values()], axis=0), np.mean([v[1] for v in table.values()], axis=0))


def predict(feats, signer, res, sentences):
    """Ensemble: CTC log-probs average + sentence-head probs average, phir greedy decode."""
    x = m12.with_velocity(feats)
    lps, sps = [], []
    with torch.no_grad():
        for model, table in zip(res["models"], res["scalers"]):
            mu, sd = scaler_for(table, signer)
            X, lens, _, _ = m14.make_batch([x], [[1]], mu, sd)
            logp, olens, slog = model(X, lens, return_sent=True)
            lps.append(logp[0, :int(olens[0])])
            sps.append(slog[0].softmax(-1))
    logp = torch.stack(lps).mean(0)                         # (T', C) average log-probs
    probs = logp.softmax(-1)                                # average log-probs ko dobara normalize
    sent_p = torch.stack(sps).mean(0).numpy()               # (40,)

    best = logp.argmax(-1).tolist()
    tokens, prev = [], None
    for t, c in enumerate(best):                            # greedy: repeats ek, blank hatao
        if c != 0 and c != prev:
            tokens.append({"id": int(c), "steps": [t]})
        elif c != 0 and c == prev:
            tokens[-1]["steps"].append(t)
        prev = c
    vocab = res["vocab"]
    for tk in tokens:
        tk["gloss"] = vocab[tk["id"]]
        tk["confidence"] = float(probs[tk["steps"], tk["id"]].mean())
        tk["start_s"] = tk["steps"][0] * STEP_FRAMES / FPS
        tk["end_s"] = (tk["steps"][-1] + 1) * STEP_FRAMES / FPS
    top = np.argsort(-sent_p)[:3]
    return {"tokens": tokens, "gloss": " ".join(t["gloss"] for t in tokens),
            "top3": [(sentences[i], float(sent_p[i])) for i in top], "n_steps": len(best)}


# ------------------------------------------------------------------ 5) asal label se muqabla
def compare_truth(info, pred, ann, vocab):
    vid = info.get("video_id")
    if not vid or vid not in ann["videos"].index:
        return None
    row = ann["videos"].loc[vid]
    ref_tokens = str(row["gloss_roman"]).split()
    g2id = ann["g2id"]
    ref = [g2id.get(t, -1) for t in ref_tokens]
    hyp = [t["id"] for t in pred["tokens"]]
    S, D, I = m14.edit_ops(ref, hyp)
    excluded = not bool(row["include"])
    in_training = not excluded and not (row["signer"] == TEST_SIGNER and row["take"] == TEST_TAKE)
    return {"video_id": vid, "gloss": str(row["gloss_roman"]), "sentence_id": row["sentence_id"],
            "S": int(S), "D": int(D), "I": int(I), "N": len(ref), "wer": (S + D + I) / max(len(ref), 1),
            "exact": hyp == ref, "head_correct": pred["top3"][0]["sentence_id"] == row["sentence_id"],
            "in_training": in_training, "excluded": excluded}


# ------------------------------------------------------------------ poora pipeline
def run(video_path, res, ann, display_name=None, overlay_path=None):
    """Ek video ka poora pipeline. Returns result dict (timings samait)."""
    name = display_name or Path(video_path).name
    info = parse_video_name(name)
    signer = info["signer"] if info["signer"] in SIGNERS else None
    duration = load_durations().get(info["video_id"]) if info["video_id"] and \
        Path(video_path).resolve().parent == RAW_DIR.resolve() else None
    t = {}
    t0 = time.perf_counter()
    raw, aspect, ov = extract(video_path, overlay_path, duration)
    t["extraction"] = time.perf_counter() - t0
    t1 = time.perf_counter()
    feats, pinfo = preprocess(raw, aspect, signer, ann["rest"])
    t["preprocessing"] = time.perf_counter() - t1
    t2 = time.perf_counter()
    pred = predict(feats, signer, res, ann["sentences"])
    t["model"] = time.perf_counter() - t2
    t["total"] = time.perf_counter() - t0
    for i, (sid, p) in enumerate(pred["top3"]):
        pred["top3"][i] = {"sentence_id": sid, "prob": p, **ann["text"].get(sid, {})}
    return {"name": name, "info": info, "signer_known": signer is not None, "aspect": aspect,
            "prep": pinfo, "pred": pred, "truth": compare_truth(info, pred, ann, res["vocab"]),
            "timings": t, "overlay": ov, "raw_frames": len(raw)}


if __name__ == "__main__":                                   # bina UI ke test
    sys.stdout.reconfigure(encoding="utf-8")
    vid = sys.argv[1] if len(sys.argv) > 1 else "S04_BANK01_T4.mp4"
    tl = time.perf_counter()
    R, A = load_models(), load_annotations()
    print(f"Resources load: {time.perf_counter() - tl:.1f}s | rest levels: "
          + ", ".join(f"{s}=({a:.2f},{b:.2f})" for s, (a, b) in sorted(A["rest"].items())))
    out = run(RAW_DIR / vid, R, A, overlay_path=Path(os.environ.get("TEMP", ".")) / "fydpp_overlay_test.webm")
    p, tr, pi = out["pred"], out["truth"], out["prep"]
    print(f"\nVideo: {out['name']} | signer: {out['info']['signer']} (pehchana: {out['signer_known']})")
    print(f"Frames: {out['raw_frames']} @25fps -> trim [{pi['trim_start']}, {pi['trim_end']}) "
          f"({pi['rest_source']}), model steps {p['n_steps']}")
    print("Predicted gloss: " + p["gloss"])
    for tk in p["tokens"]:
        print(f"   {tk['gloss']:<14} {100 * tk['confidence']:5.1f}%   {tk['start_s']:.2f}-{tk['end_s']:.2f}s")
    print("Sentence head top-3:")
    for s in p["top3"]:
        print(f"   {s['sentence_id']:<9} {100 * s['prob']:5.1f}%   {s['english']} | {s['urdu']}")
    if tr:
        print(f"Asal gloss:      {tr['gloss']}")
        print(f"WER {100 * tr['wer']:.1f}% (S={tr['S']}, D={tr['D']}, I={tr['I']}, N={tr['N']}) | exact: "
              f"{tr['exact']} | head sentence sahi: {tr['head_correct']} | training mein thi: {tr['in_training']}")
    print("Waqt: " + ", ".join(f"{k} {v:.2f}s" for k, v in out["timings"].items()))
    print(f"Overlay: {out['overlay']}")
