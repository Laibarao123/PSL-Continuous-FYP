"""
01_inventory_videos.py - Video inventory aur naam ka check (Phase 1, Step 1)

Ye script kya karti hai:
  1. raw_videos/ ki saari video files dhoondti hai (sub-folders bhi).
  2. Har file ka naam expected format se match karti hai:
         <Signer>_<DOMAIN><NN>_<Take>.mp4      misaal: S03_BANK01_T1.mp4
     Signer = S03/S04/S07/S08, DOMAIN = HOSP/NADRA/BANK/TRANS, NN = 01-10, Take = T1-T4
  3. Jo naam format mein nahi, un ke liye ek "suggested" sahi naam banane ki koshish
     karti hai (case, spaces, hyphen, extension waghera theek kar ke).
  4. Output:
       reports/video_inventory.csv  -> har file: naam, size, format_ok, signer, domain ...
       reports/rename_plan.csv      -> sirf ghalat naam: current_name -> suggested_name
  IMPORTANT: Ye script koi file RENAME / DELETE / OVERWRITE nahi karti. Rename plan
  sirf review ke liye hai; approval ke baad hi alag se apply hoga.

Chalane ka tareeqa:  venv\\Scripts\\python.exe scripts\\01_inventory_videos.py
"""
import csv
import re
from collections import Counter

from common import RAW_DIR, REPORTS_DIR, SIGNERS, DOMAINS, parse_name, list_videos


def suggest_name(name):
    """Ghalat naam se sahi naam ka andaza lagao. Na ho sake to khaali string."""
    stem = name.rsplit(".", 1)[0]
    s = stem.upper().replace(" ", "_").replace("-", "_")
    s = re.sub(r"_+", "_", s)
    m = re.match(r"^S_?0*(\d{1,2})_?(HOSP|NADRA|BANK|TRANS)_?0*(\d{1,2})_?T(?:AKE)?_?0*(\d)$", s)
    if not m:
        return ""
    sig, dom, sent, take = m.groups()
    sig = f"S{int(sig):02d}"
    if sig not in SIGNERS or not (1 <= int(sent) <= 10) or not (1 <= int(take) <= 4):
        return ""
    return f"{sig}_{dom}{int(sent):02d}_T{take}.mp4"


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    videos = list_videos()
    rows, rename = [], []
    for p in videos:
        rel = p.relative_to(RAW_DIR).as_posix()
        info = parse_name(p.name)
        in_root = p.parent == RAW_DIR
        rows.append({
            "file": rel,
            "size_mb": round(p.stat().st_size / 1e6, 2),
            "format_ok": bool(info) and in_root,
            "signer": info["signer"] if info else "",
            "domain": info["domain"] if info else "",
            "sentence": info["sent"] if info else "",
            "take": info["take"] if info else "",
        })
        if not info:
            rename.append({"current_name": rel, "suggested_name": suggest_name(p.name),
                           "reason": "naam format se match nahi"})
        elif not in_root:
            rename.append({"current_name": rel, "suggested_name": p.name,
                           "reason": "sub-folder mein hai; raw_videos/ root mein honi chahiye"})

    fields = ["file", "size_mb", "format_ok", "signer", "domain", "sentence", "take"]
    with open(REPORTS_DIR / "video_inventory.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    with open(REPORTS_DIR / "rename_plan.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["current_name", "suggested_name", "reason"])
        w.writeheader()
        w.writerows(rename)

    ok = [r for r in rows if r["format_ok"]]
    print(f"Total video files      : {len(rows)}")
    print(f"Naam format sahi       : {len(ok)}")
    print(f"Naam ghalat / rename   : {len(rename)}  (reports/rename_plan.csv)")
    print("Signer-wise :", dict(sorted(Counter(r["signer"] for r in ok).items())))
    print("Domain-wise :", {d: sum(r["domain"] == d for r in ok) for d in DOMAINS})
    print(f"Total size  : {sum(r['size_mb'] for r in rows) / 1000:.2f} GB")
    vset = set(videos)
    others = [p.name for p in RAW_DIR.rglob("*") if p.is_file() and p not in vset]
    print(f"raw_videos/ mein non-video files: {others if others else 'koi nahi'}")


if __name__ == "__main__":
    main()
