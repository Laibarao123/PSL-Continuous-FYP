// PSL Recognition Demo - main page.
import { useEffect, useRef, useState } from "react";
import { getModelInfo, getVideos, recognize, type ModelInfo, type RecognizeResult, type VideoItem } from "./api";
import ProcessingSteps, { STEPS } from "./components/ProcessingSteps";
import Results from "./components/Results";
import { AboutModel, HowToUse } from "./components/Sidebar";
import UploadBox from "./components/UploadBox";
import VideoPicker from "./components/VideoPicker";
import { Tabs } from "./components/ui";

type Mode = "dataset" | "upload";
const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));

export default function App() {
  const [info, setInfo] = useState<ModelInfo | null>(null);
  const [videos, setVideos] = useState<VideoItem[]>([]);
  const [mode, setMode] = useState<Mode>("dataset");
  const [name, setName] = useState<string | null>(null);
  const [file, setFile] = useState<File | null>(null);
  const [step, setStep] = useState<number | null>(null);
  const [result, setResult] = useState<RecognizeResult | null>(null);
  const [error, setError] = useState<string | null>(null);
  const resultsRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    getModelInfo().then(setInfo).catch((e) => setError(`Backend not reachable: ${e.message}`));
    getVideos().then((v) => {
      setVideos(v);
      setName((cur) => cur ?? (v.find((x) => x.name === "S04_BANK01_T4.mp4") ?? v[0])?.name ?? null);
    }).catch(() => undefined);
  }, []);

  const busy = step !== null;
  const canRun = !busy && (mode === "dataset" ? !!name : !!file);

  async function run() {
    setError(null);
    setResult(null);
    setStep(0);
    try {
      const r = await recognize(mode === "dataset" ? { name: name! } : { file: file! });
      for (let i = 1; i < STEPS.length; i++) { setStep(i); await sleep(350); }
      setStep(STEPS.length);
      await sleep(250);
      setResult(r);
      setTimeout(() => resultsRef.current?.scrollIntoView({ behavior: "smooth", block: "start" }), 50);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setStep(null);
    }
  }

  return (
    <div className="flex min-h-screen flex-col">
      <header className="border-b border-slate-200 bg-white">
        <div className="mx-auto max-w-7xl px-4 py-6 sm:px-6 lg:px-8">
          <div className="flex items-start gap-4">
            <div className="hidden h-12 w-12 shrink-0 items-center justify-center rounded-2xl bg-brand-700 text-white sm:flex" aria-hidden>
              <svg viewBox="0 0 24 24" className="h-7 w-7" fill="none" stroke="currentColor" strokeWidth="1.8" strokeLinecap="round" strokeLinejoin="round">
                <path d="M7 11V5.5a1.5 1.5 0 0 1 3 0V10m0-5.5V4a1.5 1.5 0 0 1 3 0v6m0-4.5a1.5 1.5 0 0 1 3 0V11m0-3.5a1.5 1.5 0 0 1 3 0V15a6 6 0 0 1-6 6h-1.5a6 6 0 0 1-4.9-2.5L4.3 15a1.6 1.6 0 0 1 2.6-1.8L7 13.5" />
              </svg>
            </div>
            <div>
              <h1 className="text-2xl font-bold tracking-tight text-slate-900 sm:text-3xl">
                Real-Time Continuous Pakistan Sign Language Recognition
              </h1>
              <p className="mt-1 font-medium text-brand-700">CTC + BiLSTM | MediaPipe Holistic | 98 signs, 40 sentences</p>
              <p className="mt-2 text-sm text-slate-500">
                Final Year Project — Team: Shafia Arif, Muneeba, Esha, Laiba | Supervisor: Dr. Mehwish Raza | Co-supervisor: Dr. Majida Kazmi
              </p>
            </div>
          </div>
        </div>
      </header>

      <main className="mx-auto w-full max-w-7xl flex-1 space-y-5 px-4 py-6 sm:px-6 lg:px-8">
        <div className="grid gap-5 lg:grid-cols-3">
          <div className="space-y-5 lg:col-span-2">
            <div className="card">
              <div className="mb-4 flex flex-wrap items-center justify-between gap-3">
                <h2 className="card-title !mb-0">Input</h2>
                <Tabs value={mode} onChange={setMode}
                  options={[{ id: "dataset", label: "Dataset video" }, { id: "upload", label: "Upload video" }]} />
              </div>
              {mode === "dataset" ? (
                <VideoPicker videos={videos} value={name} onChange={setName} />
              ) : (
                <UploadBox file={file} onFile={setFile} />
              )}
              <button onClick={run} disabled={!canRun}
                className="mt-5 flex w-full items-center justify-center gap-2 rounded-xl bg-brand-700 px-6 py-4 text-lg font-semibold text-white shadow-sm transition hover:bg-brand-800 focus:outline-none focus:ring-4 focus:ring-brand-200 disabled:cursor-not-allowed disabled:bg-slate-300">
                {busy ? "Recognizing…" : "Recognize"}
              </button>
              {error && (
                <p className="mt-3 rounded-xl border border-rose-200 bg-rose-50 px-4 py-3 text-sm text-rose-800">{error}</p>
              )}
            </div>
            {busy && <ProcessingSteps active={step!} />}
          </div>
          <aside className="space-y-5">
            <HowToUse />
            <AboutModel info={info} />
          </aside>
        </div>

        <div ref={resultsRef} className="scroll-mt-4">
          {result && <Results r={result} />}
        </div>
      </main>

      <footer className="border-t border-slate-200 bg-white">
        <div className="mx-auto max-w-7xl px-4 py-4 text-center text-sm text-slate-500 sm:px-6 lg:px-8">
          PSL Recognition Demo — for research use
        </div>
      </footer>
    </div>
  );
}
