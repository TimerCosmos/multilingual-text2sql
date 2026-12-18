"""Step 4: score a model's answers, per language.

Usage:
  python scripts/score.py --test data/final/test.jsonl --pred results/base_predictions.jsonl \
      --name "Base model" --out results/base_scores.json

predictions.jsonl has one line per test row: {"id": ..., "prediction": "SELECT ..."}
(generate.py writes this for you).

Metrics, for each language and overall:
  execution accuracy  - same rows as the reference SQL on 3 random databases
  exact match         - same SQL text after lowercasing and tidying spaces
  valid SQL           - runs without an error
  safe SQL            - a single read-only SELECT statement

Compare two runs:
  python scripts/score.py --compare results/base_scores.json results/final_scores.json
"""

import argparse
import json
import os
import sys
from collections import defaultdict

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from t2sql.prompt import LANG_NAMES, LANGS  # noqa: E402
from t2sql.sqlexec import score_one  # noqa: E402

METRICS = ["exec_match", "exact_match", "valid_sql", "safe_sql"]
LABELS = {"exec_match": "Execution accuracy", "exact_match": "Exact match",
          "valid_sql": "Valid SQL", "safe_sql": "Safe SQL"}


def read_jsonl(path):
    with open(path, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def pct(x):
    return f"{100 * x:.1f}%"


def score(test_rows, preds):
    per_row = []
    for r in test_rows:
        pred = preds.get(r["id"], "")
        res = score_one(r["context"], r["answer"], pred, r["id"])
        per_row.append(dict(id=r["id"], lang=r["lang"], prediction=pred, answer=r["answer"], **res))
    groups = defaultdict(list)
    for p in per_row:
        if p["gold_error"]:
            continue
        groups[p["lang"]].append(p)
        groups["all"].append(p)
    summary = {}
    for g, items in groups.items():
        summary[g] = {m: sum(i[m] for i in items) / len(items) for m in METRICS}
        summary[g]["n"] = len(items)
        valid = [i for i in items if i["valid_sql"]]
        summary[g]["both_empty_share"] = (sum(i["all_empty"] for i in valid) / len(valid)) if valid else 0.0
    summary["missing_predictions"] = sum(1 for r in test_rows if r["id"] not in preds)
    summary["gold_errors"] = sum(1 for p in per_row if p["gold_error"])
    return summary, per_row


def table(summary, name):
    order = [l for l in LANGS if l in summary] + ["all"]
    lines = [f"| Language | n | {name}: execution accuracy | Exact match | Valid SQL | Safe SQL |",
             "|---|---|---|---|---|---|"]
    for g in order:
        s = summary[g]
        label = LANG_NAMES.get(g, "All languages")
        lines.append(f"| {label} | {s['n']} | {pct(s['exec_match'])} | {pct(s['exact_match'])} | "
                     f"{pct(s['valid_sql'])} | {pct(s['safe_sql'])} |")
    return "\n".join(lines)


def compare(base_path, final_path):
    a, b = json.load(open(base_path, encoding="utf-8")), json.load(open(final_path, encoding="utf-8"))
    sa, sb = a["summary"], b["summary"]
    order = [l for l in LANGS if l in sa and l in sb] + ["all"]
    lines = [f"| Language | {a['name']}: execution accuracy | {b['name']}: execution accuracy | Change | {b['name']}: valid SQL |",
             "|---|---|---|---|---|"]
    for g in order:
        d = sb[g]["exec_match"] - sa[g]["exec_match"]
        lines.append(f"| {LANG_NAMES.get(g, 'All languages')} | {pct(sa[g]['exec_match'])} | "
                     f"{pct(sb[g]['exec_match'])} | {'+' if d >= 0 else ''}{100 * d:.1f} pts | {pct(sb[g]['valid_sql'])} |")
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--test")
    ap.add_argument("--pred")
    ap.add_argument("--name", default="Model")
    ap.add_argument("--out")
    ap.add_argument("--compare", nargs=2, metavar=("BASE_SCORES", "FINAL_SCORES"))
    args = ap.parse_args()

    if args.compare:
        print(compare(*args.compare))
        return
    if not (args.test and args.pred):
        ap.error("--test and --pred are needed (or use --compare)")

    test_rows = read_jsonl(args.test)
    preds = {p["id"]: p.get("prediction", "") for p in read_jsonl(args.pred)}
    summary, per_row = score(test_rows, preds)
    md = table(summary, args.name)
    print(md)
    if summary["missing_predictions"]:
        print(f"\nWarning: {summary['missing_predictions']} test rows have no prediction (scored as wrong).")
    if args.out:
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        with open(args.out, "w", encoding="utf-8") as f:
            json.dump({"name": args.name, "summary": summary, "table_markdown": md}, f, indent=2, ensure_ascii=False)
        rows_path = args.out.replace(".json", "_rows.jsonl")
        with open(rows_path, "w", encoding="utf-8") as f:
            for p in per_row:
                f.write(json.dumps(p, ensure_ascii=False) + "\n")
        print(f"\nSaved {args.out} and {rows_path}")


if __name__ == "__main__":
    main()
