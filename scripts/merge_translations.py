"""Step 2: merge the Hindi, Tamil and Telugu questions from Adaption with the English rows.

Put the files you downloaded from Adaption in data/from_adaption/, named:
  train_hi.csv  train_ta.csv  train_te.csv  test_hi.csv  test_ta.csv  test_te.csv
(.jsonl also works). Each file needs the id column and the translated question.

Or, if Adaption gave you one file with every language (its translate download does: a
"target language code" column, with the English rows marked "original"), use:
  python scripts/merge_translations.py --combined-train data/from_adaption/train_adaption.csv --combined-test data/from_adaption/test_adaption.csv
Rows are matched back to the English rows by their SQL when there is no id column.

Every translation is checked: it must be in the right script, keep every number, and
keep the values the SQL depends on (the keep_terms column). Rows that fail go to
data/final/translation_review.csv. To fix one by hand, add it to
data/from_adaption/fixes.csv (columns: id, lang, question) and run this again.

Rows that fail are left out of training. In the test set, a question is kept only if
all four languages pass, so every language is scored on the same questions.

Writes:
  data/final/train.jsonl, data/final/test.jsonl   - every language, tagged with lang
  data/final/train_for_adaption.csv               - upload this to Adaption to clean and train
  data/final/translation_review.csv               - rows that failed a check
  data/final/merge_report.json                    - counts for the dataset card
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from t2sql.prompt import LANGS, build_prompt  # noqa: E402
from t2sql.textchecks import check_translation  # noqa: E402

LANG_ALIASES = {
    "hi": "hi", "hin": "hi", "hindi": "hi", "hi-in": "hi", "हिन्दी": "hi", "हिंदी": "hi",
    "ta": "ta", "tam": "ta", "tamil": "ta", "ta-in": "ta", "தமிழ்": "ta",
    "te": "te", "tel": "te", "telugu": "te", "te-in": "te", "తెలుగు": "te",
}


def read_table(path):
    if path.endswith(".jsonl"):
        with open(path, encoding="utf-8") as f:
            return [json.loads(l) for l in f if l.strip()]
    if path.endswith(".json"):
        with open(path, encoding="utf-8") as f:
            return json.load(f)
    with open(path, encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def find_file(folder, stem):
    for ext in (".csv", ".jsonl", ".json"):
        p = os.path.join(folder, stem + ext)
        if os.path.exists(p):
            return p
    return None


def pick_question_col(rows, forced=None, adaption_layout=False):
    cols = list(rows[0].keys())
    if forced:
        if forced not in cols:
            sys.exit(f"Column '{forced}' not found. Columns are: {cols}")
        return forced
    preferred = ["question_translated", "translated_question", "translation", "translated"]
    if adaption_layout:
        # Adaption's translate output puts the translated question in the prompt column.
        preferred = ["original_prompt", "prompt"] + preferred
    for c in preferred:
        if c in cols:
            return c
    others = [c for c in cols if "question" in c.lower() and c != "question"]
    if len(others) == 1:
        return others[0]
    if "question" in cols:
        return "question"
    sys.exit(f"Can't tell which column holds the translated question. Columns are: {cols}. "
             f"Run again with --question-col NAME.")


def _norm(s):
    return " ".join(str(s or "").split()).lower()


ANSWER_COLS = ["answer", "original_completion", "completion"]

_TOK = re.compile(r"[a-z_]*\d[a-z0-9_.:\-]*|[a-z][a-z0-9_]{2,}")
_STOP = {"select", "from", "where", "and", "count", "table_name", "max", "min", "avg", "sum",
         "distinct", "the", "what", "which", "when", "order", "group", "not"}


def _tokens(text):
    t = str(text or "").lower()
    out = set(_TOK.findall(t)) | {"q:" + v for v in re.findall(r'"([^"]+)"', t)}
    return out - _STOP


def fuzzy_match(rows, pool, qcol, acol):
    """Second pass for rows whose SQL was changed (Adaption sometimes translates the SQL too).

    Compares the Latin-script words, numbers, table names and quoted values left in the row
    with each English row that is still unmatched. A row is matched only when one English row
    clearly fits best; anything unclear is left out rather than risk a wrong pair.
    """
    found = {}
    rows = list(rows)
    pool = {b["id"]: _tokens(b["answer"] + " " + b["question"]) for b in pool}
    while rows and pool:
        df = Counter(t for ts in pool.values() for t in ts)
        best = []
        for i, r in enumerate(rows):
            rt = _tokens(str(r.get(acol, "")) + " " + str(r.get(qcol, "")))
            sc = sorted(((sum(1 / df[t] for t in rt & ts), bid) for bid, ts in pool.items()), reverse=True)
            top, second = sc[0][0], (sc[1][0] if len(sc) > 1 else 0)
            if top >= 1.0 and top >= 2 * second:
                best.append((top - second, i, sc[0][1]))
        if not best:
            break
        best.sort(reverse=True)
        taken_rows, taken_ids = set(), set()
        for _, i, bid in best:
            if bid in taken_ids:
                continue
            found[bid] = str(rows[i].get(qcol, "") or "")
            taken_rows.add(i)
            taken_ids.add(bid)
        rows = [r for i, r in enumerate(rows) if i not in taken_rows]
        for bid in taken_ids:
            pool.pop(bid)
    return found, len(rows)


def match_to_base(rows, base, qcol, label):
    """Map base id -> translated question."""
    by_id = {b["id"]: b for b in base}
    out = {}
    if "id" in rows[0] and any(r.get("id") in by_id for r in rows):
        for r in rows:
            if r["id"] in by_id:
                out[r["id"]] = str(r.get(qcol, "") or "")
        return out
    # No id column: match on the SQL answer (plus the schema when there is one), else on row order.
    acol = next((c for c in ANSWER_COLS if c in rows[0]), None)
    if acol:
        has_ctx = "context" in rows[0]
        key, seen = {}, Counter()
        for b in base:
            k = (_norm(b["context"]) if has_ctx else "", _norm(b["answer"]))
            seen[k] += 1
            key[k] = b["id"]
        leftover = []
        for r in rows:
            k = (_norm(r["context"]) if has_ctx else "", _norm(r[acol]))
            bid = key.get(k) if seen[k] == 1 else None
            if bid and bid not in out:
                out[bid] = str(r.get(qcol, "") or "")
            else:
                leftover.append(r)
        if out:
            how = "schema + SQL" if has_ctx else "SQL"
            exact = len(out)
            pool = [b for b in base if b["id"] not in out]
            extra, unmatched = fuzzy_match(leftover, pool, qcol, acol)
            out.update(extra)
            print(f"  {label}: no id column, matched {exact} of {len(rows)} rows on {how}, "
                  f"{len(extra)} more on names and numbers"
                  + (f", {unmatched} left out (no clear match)" if unmatched else ""))
            return out
    if len(rows) == len(base):
        print(f"  {label}: no id column, matching on row order (check a few rows by hand)")
        return {b["id"]: str(r.get(qcol, "") or "") for b, r in zip(base, rows)}
    sys.exit(f"{label}: no id column and the row count differs from the English file. "
             f"Keep the id column when you translate in Adaption.")


def load_translations(split, base, args):
    trans = {lang: {} for lang in LANGS if lang != "en"}
    combined = getattr(args, f"combined_{split}")
    if combined:
        rows = read_table(combined)
        rows = [{k.strip().lower().replace(" ", "_"): v for k, v in r.items()} for r in rows]
        candidates = [args.lang_col, "target_language_code", "target_language", "language", "lang"]
        lang_col = next((c for c in candidates if c and c in rows[0]), None)
        if not lang_col:
            sys.exit(f"{combined}: no language column. Columns: {list(rows[0])}. Use --lang-col.")
        adaption_layout = lang_col.startswith("target_language")
        qcol = pick_question_col(rows, args.question_col, adaption_layout)
        print(f"  {os.path.basename(combined)}: {len(rows)} rows, language column '{lang_col}', "
              f"question column '{qcol}'")
        groups = {}
        for r in rows:
            lang = LANG_ALIASES.get(str(r[lang_col]).strip().lower())
            if lang:
                groups.setdefault(lang, []).append(r)
        for lang, rs in groups.items():
            trans[lang] = match_to_base(rs, base, qcol, f"{split}/{lang}")
        return trans
    for lang in trans:
        path = find_file(args.inp, f"{split}_{lang}")
        if not path:
            print(f"  missing {split}_{lang} file in {args.inp} - that language is skipped")
            continue
        rows = read_table(path)
        qcol = pick_question_col(rows, args.question_col)
        print(f"  {os.path.basename(path)}: {len(rows)} rows, question column '{qcol}'")
        trans[lang] = match_to_base(rows, base, qcol, f"{split}/{lang}")
    return trans


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--inp", default=None, help="folder with the Adaption files (default data/from_adaption)")
    ap.add_argument("--combined-train")
    ap.add_argument("--combined-test")
    ap.add_argument("--lang-col", default=None, help="language column in a combined file (found by itself)")
    ap.add_argument("--question-col", default=None)
    ap.add_argument("--keep-flagged-test", action="store_true",
                    help="keep test rows that fail a check instead of dropping them")
    ap.add_argument("--strict-values", action="store_true",
                    help="also drop rows where a name or value was written in the new script "
                         "(by default these are kept and only listed for review)")
    args = ap.parse_args()
    args.inp = args.inp or os.path.join(args.data, "from_adaption")

    fixes = {}
    fix_path = os.path.join(args.inp, "fixes.csv")
    if os.path.exists(fix_path):
        for r in read_table(fix_path):
            fixes[(r["id"].strip(), r["lang"].strip())] = r["question"].strip()
        print(f"Applying {len(fixes)} hand fixes from fixes.csv")

    out_dir = os.path.join(args.data, "final")
    os.makedirs(out_dir, exist_ok=True)
    review, report = [], {}
    finals = {}

    for split in ("train", "test"):
        base = read_table(os.path.join(args.data, "base", f"{split}_en.jsonl"))
        print(f"{split}: {len(base)} English rows")
        trans = load_translations(split, base, args)
        rows, bad_ids, counts = [], set(), Counter()
        for b in base:
            rows.append(dict(b, lang="en", question=b["question"]))
            counts["en_ok"] += 1
            for lang, tmap in trans.items():
                q = fixes.get((b["id"], lang), tmap.get(b["id"], ""))
                problems = check_translation(b["question"], q, b["answer"], lang)
                soft = [p for p in problems if p.startswith("value not kept")]
                hard = problems if args.strict_values else [p for p in problems if p not in soft]
                if soft and not hard:
                    counts[f"{lang}_value_transliterated"] += 1
                    review.append({"split": split, "id": b["id"], "lang": lang,
                                   "english": b["question"], "translation": q,
                                   "keep_terms": b.get("keep_terms", ""),
                                   "problems": "kept: " + "; ".join(soft)})
                if hard:
                    counts[f"{lang}_flagged"] += 1
                    bad_ids.add(b["id"])
                    review.append({"split": split, "id": b["id"], "lang": lang,
                                   "english": b["question"], "translation": q,
                                   "keep_terms": b.get("keep_terms", ""),
                                   "problems": "; ".join(hard)})
                    if split == "train":
                        continue  # never train on a doubtful translation
                else:
                    counts[f"{lang}_ok"] += 1
                rows.append(dict(b, lang=lang, question=q))
        if split == "test" and not args.keep_flagged_test:
            rows = [r for r in rows if r["id"] not in bad_ids]
        for r in rows:
            r["base_id"] = r["id"]
            r["id"] = f'{r["base_id"]}-{r["lang"]}'
            r["prompt"] = build_prompt(r["context"], r["question"])
            r["completion"] = " " + r["answer"]
        finals[split] = rows
        per_lang = Counter(r["lang"] for r in rows)
        report[split] = {"rows": len(rows), "per_language": dict(per_lang),
                         "flagged": {k: v for k, v in counts.items() if k.endswith("flagged")},
                         "kept_with_value_in_new_script": {k: v for k, v in counts.items() if k.endswith("transliterated")},
                         "base_questions_dropped_from_test": len(bad_ids) if split == "test" and not args.keep_flagged_test else 0}
        print(f"  -> {len(rows)} rows: {dict(per_lang)}")

    fields = ["id", "base_id", "lang", "question", "context", "answer", "prompt", "completion"]
    for split, rows in finals.items():
        with open(os.path.join(out_dir, f"{split}.jsonl"), "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({k: r[k] for k in fields}, ensure_ascii=False) + "\n")
    with open(os.path.join(out_dir, "train_for_adaption.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for r in finals["train"]:
            w.writerow({k: r[k] for k in fields})
    with open(os.path.join(out_dir, "translation_review.csv"), "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["split", "id", "lang", "english", "translation", "keep_terms", "problems"])
        w.writeheader()
        w.writerows(review)
    with open(os.path.join(out_dir, "merge_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"\n{len(review)} translations listed for review; see {out_dir}/translation_review.csv")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
