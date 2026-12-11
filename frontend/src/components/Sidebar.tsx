// "About the model" (backend /api/model-info se) aur "How to use".
import type { ModelInfo } from "../api";

export function AboutModel({ info }: { info: ModelInfo | null }) {
  return (
    <div className="card">
      <h2 className="card-title">About the model</h2>
      {!info ? (
        <p className="text-sm text-slate-500">Loading…</p>
      ) : (
        <div className="space-y-4 text-sm">
          <p className="font-semibold text-slate-900">{info.name}</p>
          <div className="grid grid-cols-1 gap-2">
            {info.results.map((r) => (
              <div key={r.setup} className="rounded-xl bg-slate-50 px-3 py-2">
                <p className="text-xs text-slate-500">{r.setup}</p>
                <p className="text-slate-900">
                  <span className="font-semibold">WER {r.approx ? "~" : ""}{r.wer.toFixed(r.approx ? 0 : 1)}%</span>
                  {r.sentence_acc !== undefined && <span> · Sentence {r.sentence_acc.toFixed(1)}%</span>}
                </p>
              </div>
            ))}
          </div>
          <div>
            <p className="mb-1 text-xs font-medium uppercase tracking-wide text-slate-500">Architecture</p>
            <ul className="list-disc space-y-0.5 pl-5 text-slate-700">
              {info.architecture.map((a) => <li key={a}>{a}</li>)}
            </ul>
          </div>
          <div>
            <p className="mb-1 text-xs font-medium uppercase tracking-wide text-slate-500">Training</p>
            <p className="text-slate-700">
              {info.training.videos} videos from {info.training.signers.length} signers ({info.training.signers.join(", ")}),{" "}
              {info.training.epochs} epochs, seeds {info.training.seeds.join("/")}. Test set: {info.training.test}.
            </p>
            <p className="mt-1 text-slate-600">{info.training.options.join(" · ")}</p>
          </div>
          <p className="text-xs text-slate-500">
            Vocabulary: {info.vocab_size} signs, {info.n_sentences} sentences in 4 domains (hospital, NADRA, bank, transport).
          </p>
        </div>
      )}
    </div>
  );
}

export function HowToUse() {
  const steps = [
    ["Choose a video", "Pick a dataset video (S04 T4 = honest test) or upload your own MP4/MOV/AVI."],
    ["Press Recognize", "Landmarks are extracted with MediaPipe and passed to the CTC model."],
    ["Read the result", "See the recognized signs, the predicted sentence and, for dataset videos, the evaluation."],
  ];
  return (
    <div className="card">
      <h2 className="card-title">How to use</h2>
      <ol className="space-y-3">
        {steps.map(([t, d], i) => (
          <li key={t} className="flex gap-3">
            <span className="flex h-6 w-6 shrink-0 items-center justify-center rounded-full bg-brand-700 text-xs font-semibold text-white">{i + 1}</span>
            <div>
              <p className="text-sm font-medium text-slate-900">{t}</p>
              <p className="text-sm text-slate-600">{d}</p>
            </div>
          </li>
        ))}
      </ol>
    </div>
  );
}
