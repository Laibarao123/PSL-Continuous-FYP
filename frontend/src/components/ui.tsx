// Chhote shared UI pieces.
import type { ReactNode } from "react";

export function confTone(p: number) {
  if (p >= 80) return { chip: "bg-emerald-50 text-emerald-800 ring-emerald-200", bar: "bg-emerald-500", text: "text-emerald-700" };
  if (p >= 50) return { chip: "bg-amber-50 text-amber-800 ring-amber-200", bar: "bg-amber-500", text: "text-amber-700" };
  return { chip: "bg-rose-50 text-rose-800 ring-rose-200", bar: "bg-rose-500", text: "text-rose-700" };
}

export function Bar({ value, className = "bg-brand-700" }: { value: number; className?: string }) {
  return (
    <div className="h-2 w-full overflow-hidden rounded-full bg-slate-100" role="progressbar"
      aria-valuenow={Math.round(value)} aria-valuemin={0} aria-valuemax={100}>
      <div className={`h-full rounded-full transition-all duration-700 ${className}`}
        style={{ width: `${Math.max(2, Math.min(100, value))}%` }} />
    </div>
  );
}

export function Tabs<T extends string>({ value, options, onChange }: {
  value: T; options: { id: T; label: ReactNode }[]; onChange: (v: T) => void;
}) {
  return (
    <div className="inline-flex rounded-xl bg-slate-100 p-1" role="tablist">
      {options.map((o) => (
        <button key={o.id} role="tab" aria-selected={value === o.id} onClick={() => onChange(o.id)}
          className={`rounded-lg px-4 py-1.5 text-sm font-medium transition ${
            value === o.id ? "bg-white text-brand-700 shadow-sm" : "text-slate-600 hover:text-slate-900"
          }`}>
          {o.label}
        </button>
      ))}
    </div>
  );
}

export function Badge({ children, tone = "brand" }: { children: ReactNode; tone?: "brand" | "amber" | "slate" }) {
  const cls = {
    brand: "bg-brand-50 text-brand-700 ring-brand-200",
    amber: "bg-amber-50 text-amber-800 ring-amber-200",
    slate: "bg-slate-100 text-slate-600 ring-slate-200",
  }[tone];
  return <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-xs font-medium ring-1 ${cls}`}>{children}</span>;
}
