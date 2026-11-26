"""
03_validate_dataset.py - Dataset completeness check (Phase 1, Step 3)

Ye script kya karti hai:
  1. Expected grid banati hai: 4 signers x 40 sentences (4 domains x 10) x 4 takes
     = 640 video combinations.
  2. raw_videos/ mein asal files se muqabla karti hai:
       - MISSING   : expected combination jis ki file nahi mili
       - DUPLICATE : ek hi combination ki ek se zyada files (maslan sub-folder mein copy)
       - EXTRA     : file jo grid mein fit nahi (ghalat naam, T5, sentence 11, naya signer ...)
     Har (signer, sentence) ke liye takes ki ginti bhi check hoti hai (4 honi chahiyein).
  3. annotations/videos.csv (script 02 ka output) se check karti hai ke har video
     ko gloss mila ya nahi, aur include=True videos ki ginti expected 636 hai ya nahi.
     Excel ki har (signer, sentence) row ke liye videos maujood hain ya nahi.
  4. Report: reports/dataset_validation_report.txt  (aakhir mein PASS / FAIL)

Pehle 02_build_annotations.py chalayein.
Chalane ka tareeqa:  venv\\Scripts\\python.exe scripts\\03_validate_dataset.py
"""
import sys
from collections import defaultdict
from datetime import datetime

import pandas as pd

from common import (RAW_DIR, REPORTS_DIR, VIDEOS_CSV, GLOSS_XLSX, SIGNERS, DOMAINS,
                    SENTENCES, TAKES, parse_name, list_videos)

sys.stdout.reconfigure(encoding="utf-8")
EXPECTED_USABLE = 636


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    out = [f"Dataset Validation Report - {datetime.now():%Y-%m-%d %H:%M}", "=" * 60]
    problems = 0

    expected = {(s, d + n, t) for s in SIGNERS for d in DOMAINS for n in SENTENCES for t in TAKES}
    found = defaultdict(list)
    extra = []
    for p in list_videos():
        info = parse_name(p.name)
        key = (info["signer"], info["domain"] + info["sent"], info["take"]) if info else None
        if key in expected:
            found[key].append(p.relative_to(RAW_DIR).as_posix())
        else:
            extra.append(p.relative_to(RAW_DIR).as_posix())

    missing = sorted(expected - set(found))
    dups = {k: v for k, v in found.items() if len(v) > 1}
    out.append(f"Expected combinations : {len(expected)}  (4 signers x 40 sentences x 4 takes)")
    out.append(f"Found (unique)        : {len(found)}")
    out.append(f"Total files           : {sum(len(v) for v in found.values()) + len(extra)}")
    out.append(f"\nMISSING ({len(missing)}):")
    out += [f"  {s}_{sn}_{t}" for s, sn, t in missing] or ["  Koi nahi."]
    out.append(f"\nDUPLICATE ({len(dups)}):")
    out += [f"  {k}: {v}" for k, v in sorted(dups.items())] or ["  Koi nahi."]
    out.append(f"\nEXTRA / grid se bahar ({len(extra)}):")
    out += [f"  {e}" for e in extra] or ["  Koi nahi."]
    problems += len(missing) + len(dups) + len(extra)

    out.append("\nTakes per (signer, sentence) jahan 4 nahi:")
    bad_takes = []
    for s in SIGNERS:
        for d in DOMAINS:
            for n in SENTENCES:
                ts = [t for t in TAKES if (s, d + n, t) in found]
                if len(ts) != 4:
                    bad_takes.append(f"  {s} {d}{n}: {len(ts)} takes {ts}")
    out += bad_takes or ["  Sab ke 4 takes hain."]

    out.append("\nMatrix (videos per signer x domain, expected 40 each):")
    out.append("        " + "  ".join(f"{d:>5}" for d in DOMAINS))
    for s in SIGNERS:
        cnt = [sum(1 for k in found if k[0] == s and k[1].startswith(d)) for d in DOMAINS]
        out.append(f"  {s}  " + "  ".join(f"{c:>5}" for c in cnt))

    # ---------- Gloss check ----------
    out.append("\n" + "=" * 60 + "\nGLOSS CHECK (annotations/videos.csv)")
    if not VIDEOS_CSV.exists():
        out.append("  videos.csv nahi mili - pehle 02_build_annotations.py chalayein.")
        problems += 1
    else:
        v = pd.read_csv(VIDEOS_CSV, encoding="utf-8-sig", dtype={"include": bool})
        v["gloss_roman"] = v["gloss_roman"].fillna("").astype(str)
        no_gloss = v[v["gloss_roman"].str.strip() == ""]
        on_disk = {p.stem for p in list_videos()}
        not_in_csv = sorted(on_disk - set(v["video_id"]))
        out.append(f"  videos.csv rows        : {len(v)}")
        out.append(f"  Gloss mila             : {len(v) - len(no_gloss)}")
        out.append(f"  Gloss NAHI mila        : {len(no_gloss)} {no_gloss['video_id'].tolist()}")
        out.append(f"  Disk par, CSV mein nahi: {len(not_in_csv)} {not_in_csv[:20]}")
        n_inc = int(v["include"].sum())
        out.append(f"  include=True           : {n_inc}  (expected {EXPECTED_USABLE}) "
                   f"{'OK' if n_inc == EXPECTED_USABLE else 'MISMATCH'}")
        out.append(f"  include=False          : {v.loc[~v['include'], 'video_id'].tolist()}")
        problems += len(no_gloss) + len(not_in_csv) + (n_inc != EXPECTED_USABLE)

        xl = pd.ExcelFile(GLOSS_XLSX)
        g = xl.parse(xl.sheet_names[0], dtype=str)
        g["sid"] = g["sentence_id"].str.strip()
        have = set(zip(v["signer"], v["sentence_id"]))
        no_video = [f"{r.signer_id} {r.sid}" for r in g.itertuples() if (r.signer_id, r.sid) not in have]
        out.append(f"  Excel rows bina video  : {len(no_video)} {no_video}")
        problems += len(no_video)
        ev = g["expert_verified"].fillna("").str.strip()
        out.append(f"  NOTE: Excel 'expert_verified' column bhara hua: {int((ev != '').sum())}/{len(g)} rows "
                   "(khaali hai to sirf column ki baat hai; label par asar nahi)")

    out.append("\n" + "=" * 60)
    out.append(f"RESULT: {'PASS' if problems == 0 else f'FAIL ({problems} masail)'}")
    text = "\n".join(out) + "\n"
    (REPORTS_DIR / "dataset_validation_report.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
