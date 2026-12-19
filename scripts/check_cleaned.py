"""Check the file Adaption's "Improve Data Quality" gave back, and build a safe
training file from it.

Run from the project folder:

    python scripts/check_cleaned.py

It reads
  data/final/train_for_adaption.csv   what you uploaded (the reference)
  data/final/train_cleaned.csv        what Adaption gave back (CSV or JSONL)

and checks every cleaned row against the row it came from:
  - SQL answer: same, rewritten but returns the same rows, or changed/broken
  - question: still has the schema and "Question:", same language, same numbers

It writes
  data/final/train_cleaned_checked.csv  prompt + completion for training (3,960 rows):
        the cleaned question where it passed every check, the original question
        otherwise, and always the ORIGINAL SQL answer
  data/final/cleaning_check.csv         one line per row, what changed and why

Use --cleaned / --original to point at other files, and --prompt-col /
--completion-col if the column names it picks are wrong.
"""

import argparse
import csv
import json
import os
import re
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from t2sql.prompt import build_prompt, extract_sql  # noqa: E402
from t2sql.sqlexec import gold_runs, is_safe_select, normalize_sql, score_one  # noqa: E402
from t2sql.textchecks import numbers_in, script_share  # noqa: E402

csv.field_size_limit(2**31 - 1)  # Adaption's file has very long cells

_Q = re.compile(r"Question:\s*(.*?)\s*(?:\n\s*SQL:|$)", re.DOTALL)
_SCHEMA = re.compile(r"Schema:\s*(.*?)\s*\n\s*\n\s*Question:", re.DOTALL)
_WS = re.compile(r"\s+")


def norm(s):
    return _WS.sub(" ", (s or "").strip())


def col_key(name):
    return re.sub(r"[^a-z0-9]+", "_", (name or "").strip().lower()).strip("_")


def read_rows(path):
    if path.lower().endswith((".jsonl", ".json")):
        with open(path, encoding="utf-8") as f:
            text = f.read().strip()
        if text.startswith("["):
            data = json.loads(text)
        else:
            data = [json.loads(line) for line in text.splitlines() if line.strip()]
        return [{col_key(k): ("" if v is None else str(v)) for k, v in r.items()} for r in data]
    with open(path, encoding="utf-8-sig", newline="") as f:
        return [{col_key(k): (v or "") for k, v in r.items()} for r in csv.DictReader(f)]


def pick(cols, forced, prefer, contains, rows=None):
    if not forced and rows:
        for c in cols:  # Adaption puts its own version in enhanced_* columns
            if c.startswith("enhanced_") and contains in c and \
                    sum(bool(r.get(c, "").strip()) for r in rows) > len(rows) / 2:
                return c
    if forced:
        k = col_key(forced)
        if k not in cols:
            sys.exit(f"Column '{forced}' is not in the cleaned file. Columns: {', '.join(cols)}")
        return k
    for c in prefer:
        if c in cols:
            return c
    hits = [c for c in cols if contains in c and "original" not in c]
    if hits:
        return hits[0]
    hits = [c for c in cols if contains in c]
    return hits[0] if hits else None


def question_of(prompt):
    m = _Q.search(prompt or "")
    return m.group(1).strip() if m else ""


def schema_of(prompt):
    m = _SCHEMA.search(prompt or "")
    return norm(m.group(1)) if m else ""


def same_language(text, lang):
    if lang == "en":
        letters = [c for c in text if c.isalpha()]
        return bool(letters) and sum(c.isascii() for c in letters) / len(letters) > 0.9
    return script_share(text, lang) >= 0.15


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cleaned", default="data/final/train_cleaned.csv")
    ap.add_argument("--original", default="data/final/train_for_adaption.csv")
    ap.add_argument("--out-dir", default="data/final")
    ap.add_argument("--prompt-col")
    ap.add_argument("--completion-col")
    args = ap.parse_args()

    for p in (args.cleaned, args.original):
        if not os.path.exists(p):
            sys.exit(f"Can't find {p}. Check the file name and that you are in the project folder.")

    orig = read_rows(args.original)
    cleaned = read_rows(args.cleaned)
    print(f"Original: {len(orig)} rows. Cleaned: {len(cleaned)} rows.")
    if not cleaned:
        sys.exit("The cleaned file has no rows.")

    cols = list(cleaned[0].keys())
    print("\nColumns in the cleaned file (average characters per row):")
    for c in cols:
        avg = sum(len(r.get(c, "")) for r in cleaned) / len(cleaned)
        print(f"  {c:<40} {avg:>10.0f}")

    pcol = pick(cols, args.prompt_col, ["prompt", "adapted_prompt", "improved_prompt", "enhanced_prompt"], "prompt", cleaned)
    ccol = pick(cols, args.completion_col,
                ["completion", "adapted_completion", "improved_completion", "enhanced_completion", "answer", "response"],
                "completion", cleaned)
    if not pcol or not ccol:
        sys.exit("Couldn't tell which columns hold the question and the answer. "
                 "Run again with --prompt-col NAME --completion-col NAME, using names from the list above.")
    ocol_p = "original_prompt" if "original_prompt" in cols and pcol != "original_prompt" else None
    print(f"\nUsing '{pcol}' as the question and '{ccol}' as the SQL answer.")

    by_id = {r["id"]: r for r in orig}
    by_prompt = {}
    for r in orig:
        by_prompt.setdefault(norm(r["prompt"]), []).append(r)
    by_schema_lang = {}
    for r in orig:
        by_schema_lang.setdefault((schema_of(r["prompt"]), r["lang"]), []).append(r)

    def detect_lang(text):
        for lang in ("hi", "ta", "te"):
            if script_share(text, lang) >= 0.15:
                return lang
        return "en"

    by_sql = {}
    for r in orig:
        by_sql.setdefault(normalize_sql(r["answer"]), []).append(r)

    def first_pass(c):
        if c.get("id") in by_id:
            return [by_id[c["id"]]], "id"
        sql = normalize_sql(extract_sql(c.get(ccol)))
        for key, k in ((norm(c.get(pcol)), "same question"),
                       (norm(c.get(ocol_p)) if ocol_p else "", "original question column")):
            cands = by_prompt.get(key, []) if key else []
            if cands:
                same = [x for x in cands if normalize_sql(x["answer"]) == sql]
                return (same or cands), k
        return [], ""

    def second_pass(c):
        q = question_of(c.get(pcol))
        sql = normalize_sql(extract_sql(c.get(ccol)))
        sch = schema_of(c.get(pcol))
        tries = (
            ([r for r in by_sql.get(sql, []) if schema_of(r["prompt"]) == sch], "same schema and SQL"),
            (by_schema_lang.get((sch, detect_lang(q)), []), "same schema and language"),
            (by_sql.get(sql, []), "same SQL"),
        )
        for cands, k in tries:
            cands = [r for r in cands if r["id"] not in used]
            if len(cands) == 1:
                return cands[0], k
        return None, ""

    matched, used = {}, set()
    how = Counter()
    for i, c in enumerate(cleaned):  # exact matches first
        cands, kind = first_pass(c)
        cands = [r for r in cands if r["id"] not in used]
        if cands:
            matched[i] = cands[0]
            used.add(cands[0]["id"])
            how[kind] += 1
    for _ in range(3):  # then the rows whose question was rewritten
        for i, c in enumerate(cleaned):
            if i in matched:
                continue
            hit, kind = second_pass(c)
            if hit:
                matched[i] = hit
                used.add(hit["id"])
                how[kind] += 1

    print(f"\nMatched {len(matched)} of {len(cleaned)} cleaned rows to your rows "
          f"({', '.join(f'{v} by {k}' for k, v in how.items()) or 'none'}).")

    sql_status, q_status = Counter(), Counter()
    report, best_prompt = [], {}
    for i, c in enumerate(cleaned):
        o = matched.get(i)
        if not o:
            continue
        new_sql = extract_sql(c.get(ccol))
        if normalize_sql(new_sql) == normalize_sql(o["answer"]):
            s = "same"
        elif not new_sql:
            s = "empty"
        elif not is_safe_select(new_sql):
            s = "not a single SELECT"
        else:
            res = score_one(o["context"], o["answer"], new_sql, o["id"])
            s = "rewritten, same rows" if res["exec_match"] else (
                "changed, does not run" if not res["valid_sql"] else "changed, different rows")
        sql_status[s] += 1

        new_prompt = c.get(pcol, "")
        new_q = question_of(new_prompt)
        problems = []
        if norm(new_prompt) == norm(o["prompt"]):
            qs = "same"
        else:
            if not new_q:
                problems.append("no 'Question:' part")
            if schema_of(new_prompt) != schema_of(o["prompt"]):
                problems.append("schema changed or missing")
            if new_q and not same_language(new_q, o["lang"]):
                problems.append("language changed")
            if new_q and not numbers_in(o["question"]) <= numbers_in(new_q):
                problems.append("a number changed or went missing")
            qs = "changed, ok" if not problems else "changed, problem"
        q_status[qs] += 1
        if qs == "changed, ok":
            best_prompt[o["id"]] = build_prompt(o["context"], new_q)
        report.append({"id": o["id"], "lang": o["lang"], "sql": s, "question": qs,
                       "problems": "; ".join(problems),
                       "original_question": o["question"], "cleaned_question": new_q,
                       "original_sql": o["answer"], "cleaned_sql": new_sql})

    print("\nSQL answers:")
    for k, v in sql_status.most_common():
        print(f"  {k:<28} {v}")
    print("Questions:")
    for k, v in q_status.most_common():
        print(f"  {k:<28} {v}")

    os.makedirs(args.out_dir, exist_ok=True)
    check_path = os.path.join(args.out_dir, "cleaning_check.csv")
    with open(check_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(report[0].keys()) if report else ["id"])
        w.writeheader()
        w.writerows(report)

    out_path = os.path.join(args.out_dir, "train_cleaned_checked.csv")
    n_clean = 0
    with open(out_path, "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["id", "lang", "prompt", "completion"])
        w.writeheader()
        for o in orig:
            p = best_prompt.get(o["id"])
            n_clean += p is not None
            w.writerow({"id": o["id"], "lang": o["lang"], "prompt": p or o["prompt"],
                        "completion": " " + o["answer"].strip()})

    changed_sql = sum(v for k, v in sql_status.items() if k != "same")
    print(f"\nWrote {out_path}: {len(orig)} rows, {n_clean} with the cleaned question, "
          f"all with your original SQL answer.")
    print(f"Wrote {check_path}: details for every matched row.")
    print(f"\nSummary: {len(matched)} matched, {changed_sql} SQL answers changed by cleaning, "
          f"{q_status.get('changed, problem', 0)} questions changed in a way that broke a check.")
    print("Train on train_cleaned_checked.csv (input = prompt, output = completion).")


if __name__ == "__main__":
    main()
