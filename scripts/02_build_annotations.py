"""
02_build_annotations.py - Video-level labels aur gloss vocabulary (Phase 1, Step 2)

Ye script kya karti hai:
  1. annotations/gloss_annotations.xlsx ki PEHLI sheet parhti hai (160 rows =
     4 signers x 40 sentences). Baqi sheets (change_log, gloss_vocab, decisions)
     sirf reference hain; un se label nahi liya jata.
  2. Har video (raw_videos/) ko us ke SIGNER + SENTENCE wali row se jorti hai.
     sentence_id Excel mein "HOSP-01" hai aur video naam mein "HOSP01", is liye
     hyphen hata kar match hota hai. Chaaron takes (T1-T4) ko same gloss milta hai.
     Glosses ko bilkul badla nahi jata (sirf aage/peeche ki space trim hoti hai).
  3. Jis row ke notes "EXCLUDE" se shuru hon (S03 TRANS-08), us ki videos
     include=False hoti hain -> training/evaluation mein nahi aayengi (delete nahi).
  4. Outputs:
       annotations/videos.csv      -> video_id, signer, domain, sentence_id, take,
                                      urdu_text, gloss_roman, gloss_urdu, include
       annotations/gloss_vocab.csv -> naye sire se, SIRF include=True videos se.
                                      gloss_id 0 = <blank> (CTC blank token), baqi signs
                                      alphabetical order mein 1..N. Har sign ka count
                                      (videos mein kitni dafa aaya), n_sentences, n_signers.
       reports/gloss_checks.txt    -> quality checks:
          a) gloss_urdu aur gloss_roman ke tokens ki ginti barabar hai ya nahi
          b) ek hi roman sign ke mukhtalif Urdu spellings (aur ulta)
          c) milte julte roman spellings (ho sakta hai ek hi sign do tarah likha ho)
          d) Excel ki reference gloss_vocab sheet se farq

Chalane ka tareeqa:  venv\\Scripts\\python.exe scripts\\02_build_annotations.py
"""
import sys
from collections import defaultdict
from difflib import SequenceMatcher
from itertools import combinations

import pandas as pd

from common import GLOSS_XLSX, ANN_DIR, REPORTS_DIR, VIDEOS_CSV, parse_name, list_videos

sys.stdout.reconfigure(encoding="utf-8")


def is_excluded(notes):
    return str(notes).strip().upper().startswith("EXCLUDE")


def load_gloss_sheet():
    xl = pd.ExcelFile(GLOSS_XLSX)
    df = xl.parse(xl.sheet_names[0], dtype=str)
    for c in df.columns:
        df[c] = df[c].fillna("").astype(str).str.strip()
    df["sent_key"] = df["sentence_id"].str.replace("-", "", regex=False)  # HOSP-01 -> HOSP01
    return xl, df


def main():
    REPORTS_DIR.mkdir(exist_ok=True)
    xl, g = load_gloss_sheet()
    report = []
    dup = g[g.duplicated(["signer_id", "sent_key"], keep=False)]
    if len(dup):
        report.append(f"WARNING: Excel mein duplicate (signer, sentence) rows: {len(dup)}")
    lookup = {(r.signer_id, r.sent_key): r for r in g.itertuples()}

    # ---------- videos.csv ----------
    rows, unmatched = [], []
    for p in list_videos():
        info = parse_name(p.name)
        r = lookup.get((info["signer"], info["domain"] + info["sent"])) if info else None
        if r is None:
            unmatched.append(p.name)
            continue
        rows.append({
            "video_id": p.stem, "signer": info["signer"], "domain": info["domain"],
            "sentence_id": r.sentence_id, "take": info["take"], "urdu_text": r.urdu_text,
            "gloss_roman": r.gloss_roman, "gloss_urdu": r.gloss_urdu,
            "include": (not is_excluded(r.notes)) and bool(r.gloss_roman),
        })
    vids = pd.DataFrame(rows)
    vids.to_csv(VIDEOS_CSV, index=False, encoding="utf-8-sig")  # utf-8-sig: Excel mein Urdu sahi dikhe

    # ---------- gloss_vocab.csv (sirf include=True) ----------
    inc = vids[vids["include"]]
    count = defaultdict(int)
    sents = defaultdict(set)
    signers = defaultdict(set)
    for r in inc.itertuples():
        for t in r.gloss_roman.split():
            count[t] += 1
            sents[t].add(r.sentence_id)
            signers[t].add(r.signer)
    # Urdu spelling: (signer, sentence) row level par, position-wise (jab token count barabar ho)
    urdu_of = defaultdict(lambda: defaultdict(int))
    for r in g[~g["notes"].map(is_excluded)].itertuples():
        rt, ut = r.gloss_roman.split(), r.gloss_urdu.split()
        if len(rt) == len(ut):
            for a, b in zip(rt, ut):
                urdu_of[a][b] += 1
    vocab = [{"gloss_id": 0, "gloss_roman": "<blank>", "gloss_urdu": "", "count": 0,
              "n_sentences": 0, "n_signers": 0}]
    for i, t in enumerate(sorted(count), start=1):
        u = max(urdu_of[t], key=urdu_of[t].get) if urdu_of[t] else ""
        vocab.append({"gloss_id": i, "gloss_roman": t, "gloss_urdu": u, "count": count[t],
                      "n_sentences": len(sents[t]), "n_signers": len(signers[t])})
    vdf = pd.DataFrame(vocab)
    vdf.to_csv(ANN_DIR / "gloss_vocab.csv", index=False, encoding="utf-8-sig")

    # ---------- Checks ----------
    report.append("=== (a) gloss_urdu vs gloss_roman token count ===")
    mism = [r for r in g.itertuples() if len(r.gloss_roman.split()) != len(r.gloss_urdu.split())]
    report.append(f"Mismatch rows: {len(mism)} / {len(g)}")
    for r in mism:
        report.append(f"  {r.signer_id} {r.sentence_id}: roman={len(r.gloss_roman.split())} "
                      f"urdu={len(r.gloss_urdu.split())} | {r.gloss_roman} | {r.gloss_urdu}")

    report.append("\n=== (b) Ek roman sign -> kai Urdu spellings (ya ulta) ===")
    nb = 0
    for t in sorted(urdu_of):
        if len(urdu_of[t]) > 1:
            nb += 1
            report.append(f"  {t}: {dict(urdu_of[t])}")
    roman_of = defaultdict(set)
    for t, d in urdu_of.items():
        for u in d:
            roman_of[u].add(t)
    for u, ts in sorted(roman_of.items()):
        if len(ts) > 1:
            nb += 1
            report.append(f"  Urdu '{u}' -> kai roman: {sorted(ts)}")
    if nb == 0:
        report.append("  Koi nahi.")

    report.append("\n=== (c) Milte julte roman spellings (review karein; zaroori nahi ghalat hon) ===")
    nc = 0

    def norm(s):
        return s.replace("_", "").replace("OO", "U").replace("EE", "I").replace("AA", "A")

    for a, b in combinations(sorted(count), 2):
        sim = SequenceMatcher(None, a, b).ratio()
        if norm(a) == norm(b) or (sim >= 0.8 and min(len(a), len(b)) >= 4):
            nc += 1
            report.append(f"  {a} ({count[a]})  ~  {b} ({count[b]})  sim={sim:.2f}")
    if nc == 0:
        report.append("  Koi nahi.")

    report.append("\n=== (d) Excel 'gloss_vocab' reference sheet se muqabla ===")
    if "gloss_vocab" in xl.sheet_names:
        ref = set(xl.parse("gloss_vocab")["gloss_roman"].dropna().astype(str).str.strip()) - {"<blank>"}
        new = set(count)
        report.append(f"  Reference signs: {len(ref)} | Naye vocab ke signs: {len(new)}")
        report.append(f"  Sirf reference mein: {sorted(ref - new)}")
        report.append(f"  Sirf naye vocab mein: {sorted(new - ref)}")

    uniq = inc.drop_duplicates(["signer", "sentence_id"])
    lens = uniq["gloss_roman"].str.split().str.len()
    vlens = inc["gloss_roman"].str.split().str.len()
    body = vdf.iloc[1:]
    summary = [
        f"Videos matched      : {len(vids)}  (unmatched: {len(unmatched)} {unmatched[:10]})",
        f"include=True        : {int(vids['include'].sum())}",
        f"include=False       : {int((~vids['include']).sum())} -> {vids.loc[~vids['include'], 'video_id'].tolist()}",
        f"Vocabulary (signs)  : {len(body)}  (+1 blank = {len(vdf)} CTC classes)",
        f"Gloss length (unique signer-sentence rows, n={len(uniq)}): avg={lens.mean():.2f} min={lens.min()} max={lens.max()}",
        f"Gloss length (per video, n={len(inc)}): avg={vlens.mean():.2f}",
        f"Total sign tokens (include videos): {int(body['count'].sum())}",
        f"Signs jo sirf 1 sentence mein: {int((body['n_sentences'] == 1).sum())}",
        f"Signs jo sirf 1 signer ke paas: {int((body['n_signers'] == 1).sum())}",
        f"Signs jo chaaron signers ke paas: {int((body['n_signers'] == 4).sum())}",
        "Top 10 signs: " + ", ".join(f"{r.gloss_roman}({r.count})" for r in body.nlargest(10, 'count').itertuples()),
    ]
    text = "\n".join(summary) + "\n\n" + "\n".join(report) + "\n"
    (REPORTS_DIR / "gloss_checks.txt").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
