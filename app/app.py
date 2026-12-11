"""
app.py - Phase 7 demo interface (Streamlit). Asal kaam app/pipeline.py mein hai; ye sirf UI hai.

Kya karta hai:
  - Video upload (mp4/mov/avi) ya dropdown se raw_videos/ ki koi video.
  - pipeline.run(): MediaPipe extraction (25 FPS) -> 09 jaisa preprocessing (D=392, idle trim)
    -> 3 BiLSTM-CTC models (seed 0/1/2) ka ensemble -> greedy decode.
  - Screen par: asal video + landmark overlay, predicted gloss aur har sign ka confidence,
    sentence head ke top-3 (Urdu/English text ke saath), naam dataset jaisa ho to asal gloss / WER /
    sentence sahi-ghalat (aur warning agar video training mein thi), har step ka waqt.
  - Sidebar: model ki info aur test nateeje.
Models aur annotations @st.cache_resource se sirf ek dafa load hote hain.
Koi training nahi; raw_videos/ aur features/ sirf parhe jate hain. Upload aur overlay files
temp folder mein bante hain.

Chalane ka tareeqa (project folder se):
  venv\\Scripts\\streamlit.exe run app\\app.py
"""
import tempfile
from pathlib import Path

import pandas as pd
import streamlit as st

import pipeline as P

st.set_page_config(page_title="PSL Sign Recognition Demo", layout="wide")
TMP = Path(tempfile.gettempdir()) / "fydpp_demo"
TMP.mkdir(exist_ok=True)


@st.cache_resource(show_spinner="Models load ho rahe hain...")
def get_models():
    return P.load_models()


@st.cache_resource(show_spinner="Annotations aur signer rest levels load ho rahe hain...")
def get_annotations():
    return P.load_annotations()


@st.cache_resource(show_spinner="MediaPipe load ho raha hai...")
def get_mediapipe():
    # MediaPipe module ek dafa import (bhaari). Holistic object har video ke liye naya banta hai
    # (script 06 jaisa), taake ek video ki tracking doosri mein na jaye aur features training jaise hon.
    import mediapipe as mp
    return mp.__version__


res, ann = get_models(), get_annotations()
mp_version = get_mediapipe()

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Model")
    c = res["config"]
    st.markdown(
        f"""
**CTC BiLSTM v2, 3 seeds ka ensemble**
- Input: MediaPipe Holistic {mp_version}, 25 FPS, D=392 (+ velocity = {c['input_dim']})
- Proj 192 → 2× Conv1d (time ÷4) → BiLSTM 2×192 → {c['n_classes'] - 1} signs + blank
- Sentence head: 40 sentences
- v2: signer-norm, warmup {c['warmup']}, time-mask, dropout {c['dropout']}, sentence head W={c['sent_head']}
- Training: **596 videos** (chaaron signers), {c['epochs']} epochs; test = **S04 ki T4** (40 videos)
- Files: {', '.join(res['paths'])}
"""
    )
    st.subheader("Test nateeje")
    st.markdown(
        """
| Setup | WER | Sentence |
|---|---|---|
| Signer-dependent (S04 T4) | **8.1%** | **95%** |
| Naya signer (signer-independent) | ~54% | — |
"""
    )
    st.caption("Naya (unseen) signer par model kaafi kamzor hai; demo ke nateeje is hisaab se dekhein.")

# ------------------------------------------------------------------ input
st.title("Pakistan Sign Language: continuous recognition demo")
src = st.radio("Video kahan se?", ["Dataset (raw_videos/)", "Upload"], horizontal=True)
video_path, display_name = None, None
if src.startswith("Dataset"):
    names = P.dataset_videos()
    default = names.index("S04_BANK01_T4.mp4") if "S04_BANK01_T4.mp4" in names else 0
    display_name = st.selectbox("Video chunein", names, index=default,
                                help="S04 ki T4 videos model ne training mein nahi dekhi")
    video_path = P.RAW_DIR / display_name
else:
    up = st.file_uploader("Video upload karein", type=["mp4", "mov", "avi"])
    if up is not None:
        display_name = up.name
        video_path = TMP / f"upload_{Path(up.name).name}"
        video_path.write_bytes(up.getbuffer())

run = st.button("Recognize", type="primary", disabled=video_path is None)
if run and video_path is not None:
    with st.spinner("Landmarks nikal rahe hain aur model chal raha hai (extraction mein ~30-60 s)..."):
        try:
            st.session_state["result"] = P.run(video_path, res, ann, display_name=display_name,
                                               overlay_path=TMP / f"overlay_{Path(display_name).stem}.webm")
            st.session_state["video"] = str(video_path)
        except Exception as e:  # noqa: BLE001
            st.session_state.pop("result", None)
            st.error(f"Pipeline fail hua: {e}")

R = st.session_state.get("result")
if not R:
    st.info("Video chun kar **Recognize** dabayein.")
    st.stop()

# ------------------------------------------------------------------ results
pred, truth, prep, info = R["pred"], R["truth"], R["prep"], R["info"]
st.subheader(f"Nateeja: {R['name']}")

if truth and truth["in_training"]:
    st.warning("Ye video model ki TRAINING mein thi (sirf S04 ki T4 test thi). Is liye nateeja asal se "
               "achha dikhega; asal performance ke liye S04 ki koi T4 video chunein.")
elif truth and truth["excluded"]:
    st.info("Ye video dataset mein EXCLUDE thi (S03 TRANS-08), training ya test mein nahi.")

v1, v2 = st.columns(2)
with v1:
    st.caption("Asal video")
    st.video(st.session_state["video"])
with v2:
    st.caption("Landmark overlay (25 FPS, 480×270)")
    if R["overlay"] and Path(R["overlay"]).exists():
        st.video(Path(R["overlay"]).read_bytes(), format="video/webm")
    else:
        st.write("Overlay nahi ban saka.")

st.markdown("### Predicted gloss")
st.markdown(f"## {pred['gloss'] or '(koi sign nahi mila)'}")
if pred["tokens"]:
    toks = pd.DataFrame([{"#": i + 1, "sign": t["gloss"], "confidence": 100 * t["confidence"],
                          "waqt (s, trim ke baad)": f"{t['start_s']:.2f}–{t['end_s']:.2f}"}
                         for i, t in enumerate(pred["tokens"])])
    st.dataframe(toks, hide_index=True, use_container_width=True, column_config={
        "confidence": st.column_config.ProgressColumn("confidence %", min_value=0, max_value=100,
                                                      format="%.1f%%")})
    st.caption("Confidence = us sign ke model steps par us sign ki average probability (3 models ka ensemble).")

st.markdown("### Sentence head: top-3")
st.dataframe(pd.DataFrame([{"sentence": s["sentence_id"], "probability": 100 * s["prob"],
                            "English": s.get("english", ""), "Urdu": s.get("urdu", "")}
                           for s in pred["top3"]]),
             hide_index=True, use_container_width=True, column_config={
                 "probability": st.column_config.ProgressColumn("probability %", min_value=0, max_value=100,
                                                                format="%.1f%%")})

if truth:
    st.markdown("### Asal label se muqabla")
    a, b, c3, d = st.columns(4)
    a.metric("WER", f"{100 * truth['wer']:.1f}%")
    b.metric("S / D / I", f"{truth['S']} / {truth['D']} / {truth['I']}", help=f"N = {truth['N']} signs")
    c3.metric("Gloss exact", "Sahi" if truth["exact"] else "Ghalat")
    d.metric("Sentence (head top-1)", "Sahi" if truth["head_correct"] else "Ghalat",
             help=f"Asal: {truth['sentence_id']}")
    st.markdown(f"**Asal gloss:** {truth['gloss']}  \n**Predicted:** {pred['gloss']}")
elif info["video_id"] is None:
    st.caption("Video ka naam dataset jaisa (maslan S04_BANK01_T4) nahi, is liye asal label se muqabla nahi.")

st.markdown("### Waqt")
t = R["timings"]
cols = st.columns(4)
for col, k, lbl in zip(cols, ["extraction", "preprocessing", "model", "total"],
                       ["Extraction (MediaPipe)", "Preprocessing", "Model (3× ensemble)", "Total"]):
    col.metric(lbl, f"{t[k]:.2f} s")
st.caption(f"{R['raw_frames']} frames @25 FPS → trim [{prep['trim_start']}, {prep['trim_end']}) "
           f"({prep['rest_source']}); signer: {info['signer'] or 'pehchana nahi'}"
           + ("" if R["signer_known"] else " → saved signer scalers ka average"))
