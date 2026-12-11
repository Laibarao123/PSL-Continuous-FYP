// Processing ke dauran animated steps. Backend ek hi request mein sab karta hai, is liye
// "Extracting landmarks" (sab se lamba hissa) request ke dauran active rehta hai; jawab aane par
// baqi steps jaldi complete dikhaye jate hain.
import { useEffect, useState } from "react";

export const STEPS = ["Extracting landmarks", "Preprocessing", "Running model", "Decoding"];

export default function ProcessingSteps({ active }: { active: number }) {
  const [secs, setSecs] = useState(0);
  useEffect(() => {
    const t0 = Date.now();
    const id = setInterval(() => setSecs((Date.now() - t0) / 1000), 200);
    return () => clearInterval(id);
  }, []);

  return (
    <div className="card" aria-live="polite">
      <div className="mb-4 flex items-center justify-between">
        <h2 className="card-title !mb-0">Processing</h2>
        <span className="font-mono text-sm text-slate-500">{secs.toFixed(1)} s</span>
      </div>
      <ol className="grid gap-3 sm:grid-cols-4">
        {STEPS.map((s, i) => {
          const done = i < active, cur = i === active;
          return (
            <li key={s} className={`flex items-center gap-3 rounded-xl border px-3 py-3 transition ${
              cur ? "border-brand-200 bg-brand-50" : done ? "border-emerald-200 bg-emerald-50/60" : "border-slate-200 bg-white"}`}>
              <span className={`flex h-7 w-7 shrink-0 items-center justify-center rounded-full text-xs font-semibold ${
                done ? "bg-emerald-500 text-white" : cur ? "bg-brand-700 text-white" : "bg-slate-200 text-slate-500"}`}>
                {done ? "✓" : cur ? <span className="h-3 w-3 animate-spin rounded-full border-2 border-white border-t-transparent" /> : i + 1}
              </span>
              <span className={`text-sm ${cur ? "font-semibold text-brand-800" : done ? "text-emerald-800" : "text-slate-500"}`}>{s}</span>
            </li>
          );
        })}
      </ol>
      {active === 0 && (
        <p className="mt-3 text-xs text-slate-500">MediaPipe runs on the CPU; landmark extraction usually takes 25–45 s per video.</p>
      )}
    </div>
  );
}
