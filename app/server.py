"""
server.py - Phase 7 demo ka backend (FastAPI). React frontend (frontend/) isay use karta hai.

Pipeline ka logic app/pipeline.py mein hai; ye file usay sirf call karti hai (badalti nahi).
  - Startup par ek dafa: pipeline.load_models(), pipeline.load_annotations().
  - GET  /api/model-info      : architecture, training setup, test nateeje
  - GET  /api/videos          : raw_videos/ ki list; S04 T4 videos par "honest_test": true
                                (ye 40 videos model ne training mein nahi dekhi)
  - GET  /api/video/{name}    : raw video stream (FileResponse range requests support karta hai)
  - POST /api/recognize       : form field "name" (dataset video) YA "file" (upload mp4/mov/avi)
                                -> pipeline.run() -> JSON (signs, top-3, evaluation, timings, urls)
  - GET  /api/overlay/{id}    : landmark overlay (.webm)
  - GET  /api/upload/{id}     : uploaded asal video (player ke liye)
  - Production: frontend/dist maujood ho to FastAPI usay "/" par serve karta hai, yani sirf EK command:
        venv\\Scripts\\python.exe -m uvicorn server:app --app-dir app --port 8000
Upload aur overlay files temp folder (fydpp_demo) mein bante hain; raw_videos/ sirf parhi jati hain.
Ek waqt mein ek hi recognition chalti hai (lock), kyunke MediaPipe CPU par bhaari hai.
"""
import re
import tempfile
import threading
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

import pipeline as P

TMP = Path(tempfile.gettempdir()) / "fydpp_demo"
TMP.mkdir(exist_ok=True)
DIST = P.ROOT / "frontend" / "dist"
ALLOWED_EXT = {".mp4", ".mov", ".avi"}
ID_RE = re.compile(r"^[0-9a-f]{32}$")
MEDIA = {".mp4": "video/mp4", ".mov": "video/quicktime", ".avi": "video/x-msvideo"}
STATE = {}
LOCK = threading.Lock()


@asynccontextmanager
async def lifespan(_app):
    STATE["res"], STATE["ann"] = P.load_models(), P.load_annotations()
    yield


app = FastAPI(title="PSL Recognition Demo", lifespan=lifespan)
app.add_middleware(CORSMiddleware, allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
                   allow_methods=["*"], allow_headers=["*"])


# ------------------------------------------------------------------ info / lists
@app.get("/api/model-info")
def model_info():
    c = STATE["res"]["config"]
    return {
        "name": "CTC BiLSTM v2 (3-seed ensemble)",
        "architecture": [
            f"MediaPipe Holistic landmarks, 25 FPS, D=392 features (+ velocity = {c['input_dim']})",
            "Linear projection 192 + LayerNorm + ReLU",
            "2 x Conv1d (kernel 5, stride 2) - time reduced by 4",
            "BiLSTM, 2 layers, hidden 192",
            f"CTC output: {c['n_classes'] - 1} signs + blank; sentence head: {c.get('n_sent', 40)} sentences",
            "Greedy CTC decoding; ensemble = average of 3 seeds",
        ],
        "training": {
            "videos": 596, "signers": ["S03", "S04", "S07", "S08"], "test": "S04 take T4 (40 videos)",
            "epochs": c["epochs"], "seeds": [0, 1, 2],
            "options": ["signer normalisation", f"LR warmup {c['warmup']} epochs", "time masking",
                        f"dropout {c['dropout']}", f"sentence head loss weight {c['sent_head']}"],
        },
        "results": [
            {"setup": "Signer-dependent (S04 T4)", "wer": 8.1, "sentence_acc": 95.0},
            {"setup": "Unseen signer (signer-independent)", "wer": 54.0, "approx": True},
        ],
        "vocab_size": c["n_classes"] - 1, "n_sentences": 40,
    }


@app.get("/api/videos")
def videos():
    out = []
    for n in P.dataset_videos():
        i = P.parse_video_name(n)
        out.append({"name": n, "signer": i["signer"], "sentence_id": i["sentence_id"], "take": i["take"],
                    "honest_test": i["signer"] == P.TEST_SIGNER and i["take"] == P.TEST_TAKE})
    return out


def _safe_raw(name):
    p = (P.RAW_DIR / Path(name).name)
    if p.suffix.lower() != ".mp4" or not p.is_file():
        raise HTTPException(404, "video nahi mili")
    return p


@app.get("/api/video/{name}")
def video(name: str):
    return FileResponse(_safe_raw(name), media_type="video/mp4")


@app.get("/api/overlay/{rid}")
def overlay(rid: str):
    p = TMP / f"overlay_{rid}.webm"
    if not ID_RE.match(rid) or not p.is_file():
        raise HTTPException(404, "overlay nahi mila")
    return FileResponse(p, media_type="video/webm")


@app.get("/api/upload/{rid}")
def uploaded(rid: str):
    if not ID_RE.match(rid):
        raise HTTPException(404)
    for p in TMP.glob(f"upload_{rid}.*"):
        return FileResponse(p, media_type=MEDIA.get(p.suffix.lower(), "application/octet-stream"))
    raise HTTPException(404, "upload nahi mila")


# ------------------------------------------------------------------ recognize
def _align(ref, hyp):
    """Levenshtein alignment (sirf display ke liye): ops list [{op, ref, hyp}], op = ok/sub/del/ins."""
    n, m = len(ref), len(hyp)
    d = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        d[i][0] = i
    for j in range(m + 1):
        d[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            d[i][j] = min(d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]), d[i - 1][j] + 1, d[i][j - 1] + 1)
    i, j, ops = n, m, []
    while i > 0 or j > 0:
        if i > 0 and j > 0 and d[i][j] == d[i - 1][j - 1] + (ref[i - 1] != hyp[j - 1]):
            ops.append({"op": "ok" if ref[i - 1] == hyp[j - 1] else "sub", "ref": ref[i - 1], "hyp": hyp[j - 1]})
            i, j = i - 1, j - 1
        elif i > 0 and d[i][j] == d[i - 1][j] + 1:
            ops.append({"op": "del", "ref": ref[i - 1], "hyp": None})
            i -= 1
        else:
            ops.append({"op": "ins", "ref": None, "hyp": hyp[j - 1]})
            j -= 1
    return ops[::-1]


@app.post("/api/recognize")
def recognize(name: str | None = Form(None), file: UploadFile | None = File(None)):
    rid = uuid.uuid4().hex
    if file is not None and file.filename:
        ext = Path(file.filename).suffix.lower()
        if ext not in ALLOWED_EXT:
            raise HTTPException(400, "sirf mp4 / mov / avi")
        path = TMP / f"upload_{rid}{ext}"
        with open(path, "wb") as f:
            while chunk := file.file.read(1 << 20):
                f.write(chunk)
        display, video_url = Path(file.filename).name, f"/api/upload/{rid}"
    elif name:
        path = _safe_raw(name)
        display, video_url = path.name, f"/api/video/{path.name}"
    else:
        raise HTTPException(400, "video ka naam ya file dein")

    with LOCK:
        try:
            R = P.run(path, STATE["res"], STATE["ann"], display_name=display,
                      overlay_path=TMP / f"overlay_{rid}.webm")
        except Exception as e:  # noqa: BLE001
            raise HTTPException(422, f"Pipeline failed: {e}") from e

    pred, tr, prep = R["pred"], R["truth"], R["prep"]
    truth = None
    if tr:
        hyp = [t["gloss"] for t in pred["tokens"]]
        truth = {k: tr[k] for k in ("video_id", "gloss", "sentence_id", "S", "D", "I", "N", "exact",
                                    "head_correct", "in_training", "excluded")}
        truth["wer"] = round(100 * tr["wer"], 2)
        truth["alignment"] = _align(tr["gloss"].split(), hyp)
    return _py({
        "id": rid, "name": R["name"], "signer": R["info"]["signer"], "signer_known": R["signer_known"],
        "gloss": pred["gloss"],
        "tokens": [{"sign": t["gloss"], "confidence": round(100 * t["confidence"], 1),
                    "start_s": round(t["start_s"], 2), "end_s": round(t["end_s"], 2)} for t in pred["tokens"]],
        "top3": [{"id": s["sentence_id"], "prob": round(100 * s["prob"], 1), "urdu": s.get("urdu", ""),
                  "english": s.get("english", "")} for s in pred["top3"]],
        "truth": truth,
        "timings": {k: round(v, 3) for k, v in R["timings"].items()},
        "frames": R["raw_frames"], "trim": [prep["trim_start"], prep["trim_end"]],
        "rest_source": prep["rest_source"],
        "video_url": video_url,
        "overlay_url": f"/api/overlay/{rid}" if R["overlay"] else None,
    })


def _py(x):
    """numpy scalars (int64, bool_) -> plain Python, taake JSON ban sake."""
    if isinstance(x, dict):
        return {k: _py(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_py(v) for v in x]
    return x.item() if hasattr(x, "item") and not isinstance(x, (str, bytes)) else x


# ------------------------------------------------------------------ production: React build
if DIST.is_dir():
    app.mount("/", StaticFiles(directory=DIST, html=True), name="frontend")
