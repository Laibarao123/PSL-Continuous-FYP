# PSL Recognition Demo: how to run

The demo has two parts:

- **Backend:** `app/server.py` (FastAPI). It calls `app/pipeline.py`, which does MediaPipe extraction, preprocessing and the 3-model CTC BiLSTM ensemble.
- **Frontend:** `frontend/` (Vite + React + TypeScript + Tailwind).

The older Streamlit app (`app/app.py`) still works on its own: `venv\Scripts\streamlit.exe run app\app.py`.

## What you need

- The Python environment in `venv/`. If it is missing, run `venv\Scripts\python.exe -m pip install -r requirements.txt`.
- Node.js 18 or newer, with npm.
- These model files: `models/ctc_dep_testS04T4_seed{0,1,2}_v2_lstm.pt`.
- The `raw_videos/`, `annotations/` and `features/raw/` folders. `features/raw/` is needed for the signer rest levels used in idle trimming.

Run every command below from the project folder (`FYDPP/`).

## 1) Development (backend and frontend separately)

**Terminal 1, backend** (http://localhost:8000):

```
venv\Scripts\python.exe -m uvicorn server:app --app-dir app --port 8000 --reload
```

**Terminal 2, frontend** (http://localhost:5173, with hot reload):

```
cd frontend
npm install        (first time only)
npm run dev
```

Open **http://localhost:5173**. The Vite dev server forwards `/api` requests to port 8000.

## 2) Viva / demo (one command)

Build the frontend once, and again after any frontend change:

```
cd frontend
npm install
npm run build
cd ..
```

After that, a single command runs the whole app:

```
venv\Scripts\python.exe -m uvicorn server:app --app-dir app --port 8000
```

Open **http://localhost:8000**. FastAPI serves both the API and `frontend/dist`. Node is not needed during the demo.

## Notes

- **Startup time.** The models and annotations load once at startup, which takes a few seconds. Wait for `Application startup complete`.
- **Recognition time.** One video takes about 25–45 s. Almost all of that is MediaPipe landmark extraction on the CPU; the model itself runs in under 0.1 s. Requests are handled one at a time.
- **Honest test.** Only **S04 take T4** videos (marked "honest test") were held out from training. Every other dataset video was in the training set, so its result looks better than real performance, and the app shows a warning for it.
- **Uploads.** MP4, MOV and AVI are accepted. If the file is named like the dataset (for example `S04_BANK01_T4.mp4`), you also get the evaluation against the ground truth.
- **Temporary files.** Uploaded videos and landmark overlays (`.webm`) go to the system temp folder (`%TEMP%\fydpp_demo`). The project data is only read, never changed.
- **MediaPipe needs protobuf 4.25.9.** If you install another package, check afterwards with `venv\Scripts\python.exe -m pip check` and confirm that protobuf is still 4.25.9.

## API (for reference)

| Method | Path | Purpose |
|---|---|---|
| GET | `/api/model-info` | architecture, training setup and results |
| GET | `/api/videos` | dataset videos (`honest_test: true` for S04 T4) |
| GET | `/api/video/{name}` | raw video stream (supports range requests) |
| POST | `/api/recognize` | form field `name` (dataset video) or `file` (upload); returns the result JSON |
| GET | `/api/overlay/{id}` | landmark overlay video (webm) |
| GET | `/api/upload/{id}` | the uploaded original video |
