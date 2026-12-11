// Results: video player (Original | Landmarks), signs, sentence, candidates, evaluation, timings.
import { useState, type ReactNode } from "react";
import type { RecognizeResult } from "../api";
import { Badge, Bar, Tabs, confTone } from "./ui";

function VideoPanel({ r }: { r: RecognizeResult }) {
  const [tab, setTab] = useState<"orig" | "lm">("orig");
  const src = tab === "orig" ? r.video_url : r.overlay_url;
  return (
    <div className="card">
      <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
        <Tabs value={tab} onChange={setTab}
          options={[{ id: "orig", label: "Original" }, { id: "lm", label: "Landmarks" }]} />
        <span className="font-mono text-xs text-slate-500">{r.name}</span>
      </div>
      {src ? (
        <video key={src} src={src} controls autoPlay muted loop playsInline
          className="aspect-video w-full rounded-xl bg-slate-900 object-contain" />
      ) : (
        <div className="flex aspect-video items-center justify-center rounded-xl bg-slate-100 text-sm text-slate-500">
          Landmark video is not available.
        </div>
      )}
      <p className="mt-2 text-xs text-slate-500">
        {r.frames} frames at 25 FPS · signing segment: frames {r.trim[0]}–{r.trim[1] - 1}
        {" · "}signer: {r.signer ?? "unknown"}{!r.signer_known && " (average normalisation used)"}
      </p>
    </div>
  );
}

function Signs({ r }: { r: RecognizeResult }) {
  return (
    <div className="card">
      <h2 className="card-title">Recognized Signs</h2>
      {r.tokens.length === 0 ? (
        <p className="text-sm text-slate-500">No sign was recognized.</p>
      ) : (
        <div className="flex flex-wrap gap-2">
          {r.tokens.map((t, i) => {
            const c = confTone(t.confidence);
            return (
              <span key={i} title={`${t.start_s.toFixed(2)}–${t.end_s.toFixed(2)} s`}
                className={`inline-flex items-baseline gap-1.5 rounded-full px-3.5 py-1.5 ring-1 ${c.chip}`}>
                <span className="text-base font-semibold">{t.sign}</span>
                <span className="text-xs opacity-80">{Math.round(t.confidence)}%</span>
              </span>
            );
          })}
        </div>
      )}
      <div className="mt-3 flex flex-wrap gap-3 text-xs text-slate-500">
        <span className="flex items-center gap-1"><i className="h-2 w-2 rounded-full bg-emerald-500" /> ≥ 80%</span>
        <span className="flex items-center gap-1"><i className="h-2 w-2 rounded-full bg-amber-500" /> 50–80%</span>
        <span className="flex items-center gap-1"><i className="h-2 w-2 rounded-full bg-rose-500" /> &lt; 50%</span>
      </div>
    </div>
  );
}

function Sentence({ r }: { r: RecognizeResult }) {
  const [best, ...others] = r.top3;
  if (!best) return null;
  return (
    <>
      <div className="card border-brand-200">
        <div className="mb-1 flex items-center justify-between">
          <h2 className="card-title !mb-0">Predicted Sentence</h2>
          <Badge>{best.id}</Badge>
        </div>
        <p className="urdu text-3xl text-slate-900 sm:text-4xl" lang="ur">{best.urdu}</p>
        <p className="mt-1 text-lg text-slate-700">{best.english}</p>
        <div className="mt-3 flex items-center gap-3">
          <Bar value={best.prob} />
          <span className="w-14 text-right text-sm font-semibold text-brand-700">{best.prob.toFixed(1)}%</span>
        </div>
      </div>
      {others.length > 0 && (
        <div className="card">
          <h2 className="card-title">Other candidates</h2>
          <ul className="divide-y divide-slate-100">
            {others.map((c, i) => (
              <li key={c.id} className="py-3 first:pt-0 last:pb-0">
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-center gap-2">
                    <span className="text-xs font-semibold text-slate-400">#{i + 2}</span>
                    <span className="text-sm text-slate-700">{c.english}</span>
                    <Badge tone="slate">{c.id}</Badge>
                  </div>
                </div>
                <p className="urdu text-xl text-slate-800" lang="ur">{c.urdu}</p>
                <div className="flex items-center gap-3">
                  <Bar value={c.prob} className="bg-slate-400" />
                  <span className="w-14 text-right text-sm text-slate-600">{c.prob.toFixed(1)}%</span>
                </div>
              </li>
            ))}
          </ul>
        </div>
      )}
    </>
  );
}

function Mark({ ok }: { ok: boolean }) {
  return <span className={ok ? "text-emerald-700" : "text-rose-700"}>{ok ? "✅ Yes" : "❌ No"}</span>;
}

function Evaluation({ r }: { r: RecognizeResult }) {
  const t = r.truth;
  if (!t) return null;
  return (
    <div className="card">
      <h2 className="card-title">Evaluation</h2>
      {t.in_training && (
        <div className="mb-4 rounded-xl border border-amber-200 bg-amber-50 px-4 py-3 text-sm text-amber-900">
          ⚠️ This video was part of the training set, so the result will look better than real performance.
          Choose an S04 T4 video for an honest test.
        </div>
      )}
      {t.excluded && (
        <div className="mb-4 rounded-xl border border-slate-200 bg-slate-50 px-4 py-3 text-sm text-slate-700">
          This video is excluded from the dataset (S03 TRANS-08); it was used for neither training nor testing.
        </div>
      )}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
        <Stat label="WER" value={`${t.wer.toFixed(1)}%`} />
        <Stat label="S / D / I" value={`${t.S} / ${t.D} / ${t.I}`} hint={`N = ${t.N} signs`} />
        <Stat label="Gloss exact" value={<Mark ok={t.exact} />} />
        <Stat label="Sentence correct" value={<Mark ok={t.head_correct} />} hint={t.sentence_id} />
      </div>
      <div className="mt-4 space-y-2 text-sm">
        <div>
          <p className="mb-1 text-xs font-medium uppercase tracking-wide text-slate-500">Ground truth</p>
          <div className="flex flex-wrap gap-1.5">
            {t.alignment.filter((a) => a.ref !== null).map((a, i) => (
              <span key={i} className={`rounded-md px-2 py-0.5 font-medium ${
                a.op === "ok" ? "bg-emerald-50 text-emerald-800"
                  : a.op === "del" ? "bg-rose-50 text-rose-700 line-through decoration-2"
                    : "bg-amber-50 text-amber-800"}`}
                title={a.op === "del" ? "missing" : a.op === "sub" ? `recognized as ${a.hyp}` : "correct"}>
                {a.ref}
              </span>
            ))}
          </div>
        </div>
        <div>
          <p className="mb-1 text-xs font-medium uppercase tracking-wide text-slate-500">Predicted</p>
          <div className="flex flex-wrap gap-1.5">
            {t.alignment.filter((a) => a.hyp !== null).map((a, i) => (
              <span key={i} className={`rounded-md px-2 py-0.5 font-medium ${
                a.op === "ok" ? "bg-emerald-50 text-emerald-800" : "bg-amber-50 text-amber-800"}`}
                title={a.op === "ins" ? "extra sign" : a.op === "sub" ? `should be ${a.ref}` : "correct"}>
                {a.hyp}
              </span>
            ))}
            {r.tokens.length === 0 && <span className="text-slate-500">(nothing)</span>}
          </div>
        </div>
        <p className="text-xs text-slate-500">
          <span className="text-rose-700 line-through">red</span> = missing sign ·{" "}
          <span className="text-amber-800">amber</span> = wrong or extra sign
        </p>
      </div>
    </div>
  );
}

function Stat({ label, value, hint }: { label: string; value: ReactNode; hint?: string }) {
  return (
    <div className="rounded-xl bg-slate-50 px-3 py-2.5">
      <p className="text-xs text-slate-500">{label}</p>
      <p className="mt-0.5 text-lg font-semibold text-slate-900">{value}</p>
      {hint && <p className="text-xs text-slate-400">{hint}</p>}
    </div>
  );
}

function Timings({ r }: { r: RecognizeResult }) {
  const items: [string, number][] = [
    ["Landmark extraction", r.timings.extraction], ["Preprocessing", r.timings.preprocessing],
    ["Model", r.timings.model], ["Total", r.timings.total],
  ];
  return (
    <div className="card">
      <h2 className="card-title">Processing time</h2>
      <div className="grid grid-cols-2 gap-3 lg:grid-cols-4">
        {items.map(([k, v], i) => (
          <div key={k} className={`rounded-xl px-3 py-2.5 ${i === 3 ? "bg-brand-700 text-white" : "bg-slate-50"}`}>
            <p className={`text-xs ${i === 3 ? "text-brand-100" : "text-slate-500"}`}>{k}</p>
            <p className="mt-0.5 font-mono text-lg font-semibold">{v < 1 ? `${(v * 1000).toFixed(0)} ms` : `${v.toFixed(2)} s`}</p>
          </div>
        ))}
      </div>
    </div>
  );
}

export default function Results({ r }: { r: RecognizeResult }) {
  return (
    <section className="space-y-5">
      <div className="grid gap-5 lg:grid-cols-2">
        <div className="space-y-5">
          <VideoPanel r={r} />
          <Evaluation r={r} />
        </div>
        <div className="space-y-5">
          <Signs r={r} />
          <Sentence r={r} />
        </div>
      </div>
      <Timings r={r} />
    </section>
  );
}
