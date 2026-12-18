"""Step 1: pick the English examples.

Downloads b-mc2/sql-create-context (or reads a local copy), removes duplicates and
rows whose reference SQL doesn't run in SQLite, shuffles with seed 42, and keeps
1,000 training and 200 test rows.

Writes:
  data/base/train_en.jsonl, data/base/test_en.jsonl   - the English rows
  data/for_adaption/train_to_translate.csv            - upload to Adaption, translate
  data/for_adaption/test_to_translate.csv             - upload to Adaption, translate
  data/base/stats.json                                - counts for the dataset card

Usage:
  python scripts/prepare_data.py
  python scripts/prepare_data.py --input sql_create_context_v4.json
"""

import argparse
import csv
import json
import os
import random
import re
import sys
import urllib.request

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from t2sql.sqlexec import gold_runs  # noqa: E402
from t2sql.textchecks import keep_terms  # noqa: E402

DATA_URL = ("https://huggingface.co/datasets/b-mc2/sql-create-context/resolve/main/"
            "sql_create_context_v4.json")


def load_rows(path):
    if path:
        with open(path, encoding="utf-8") as f:
            text = f.read()
    else:
        try:
            print("Downloading sql-create-context from Hugging Face ...")
            with urllib.request.urlopen(DATA_URL, timeout=120) as r:
                text = r.read().decode("utf-8")
        except Exception as e:
            print(f"Direct download failed ({e}); trying the datasets library ...")
            from datasets import load_dataset  # pip install datasets
            ds = load_dataset("b-mc2/sql-create-context", split="train")
            return [dict(r) for r in ds]
    text = text.strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def query_features(sql):
    s = sql.upper()
    return {
        "join": " JOIN " in s,
        "group_by": "GROUP BY" in s,
        "order_by": "ORDER BY" in s,
        "aggregate": bool(re.search(r"\b(COUNT|SUM|AVG|MIN|MAX)\s*\(", s)),
        "nested": s.count("SELECT") > 1,
        "multi_table_schema": None,  # filled in below
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", help="local copy of sql_create_context_v4.json (optional)")
    ap.add_argument("--out", default="data")
    ap.add_argument("--train", type=int, default=1000)
    ap.add_argument("--test", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = load_rows(args.input)
    print(f"Loaded {len(rows):,} rows")

    # 1. drop duplicate questions and overly long rows (cheaper to translate and train)
    seen, uniq = set(), []
    for r in rows:
        q = " ".join(str(r.get("question", "")).split())
        key = q.lower()
        if not q or key in seen:
            continue
        if len(q) > 300 or len(r["answer"]) > 400 or r["context"].count("CREATE TABLE") > 3:
            continue
        seen.add(key)
        uniq.append({"question": q, "context": r["context"].strip(), "answer": r["answer"].strip()})
    print(f"After removing duplicates and long rows: {len(uniq):,}")

    # 2. shuffle, then keep rows whose reference SQL runs, until we have enough
    rng = random.Random(args.seed)
    rng.shuffle(uniq)
    need = args.train + args.test
    kept, dropped = [], 0
    for r in uniq:
        if len(kept) == need:
            break
        if gold_runs(r["context"], r["answer"], row_id=r["question"]):
            kept.append(r)
        else:
            dropped += 1
    if len(kept) < need:
        sys.exit(f"Only {len(kept)} usable rows, need {need}")
    print(f"Dropped {dropped} rows whose SQL doesn't run in SQLite")

    test, train = kept[:args.test], kept[args.test:]
    for split, part in (("test", test), ("train", train)):
        for i, r in enumerate(part):
            r["id"] = f"{split}-{i:04d}"
            r["keep_terms"] = " | ".join(keep_terms(r["question"], r["answer"]))

    base = os.path.join(args.out, "base")
    up = os.path.join(args.out, "for_adaption")
    os.makedirs(base, exist_ok=True)
    os.makedirs(up, exist_ok=True)

    fields = ["id", "question", "context", "answer", "keep_terms"]
    for split, part in (("train", train), ("test", test)):
        with open(os.path.join(base, f"{split}_en.jsonl"), "w", encoding="utf-8") as f:
            for r in part:
                f.write(json.dumps({k: r[k] for k in fields}, ensure_ascii=False) + "\n")
        with open(os.path.join(up, f"{split}_to_translate.csv"), "w", encoding="utf-8-sig", newline="") as f:
            w = csv.DictWriter(f, fieldnames=fields)
            w.writeheader()
            for r in part:
                w.writerow({k: r[k] for k in fields})

    def stats(part):
        feats = [query_features(r["answer"]) for r in part]
        out = {k: sum(1 for f in feats if f[k]) for k in feats[0] if k != "multi_table_schema"}
        out["multi_table_schema"] = sum(1 for r in part if r["context"].count("CREATE TABLE") > 1)
        out["rows"] = len(part)
        out["rows_with_keep_terms"] = sum(1 for r in part if r["keep_terms"])
        return out

    st = {"source": "b-mc2/sql-create-context", "seed": args.seed,
          "dropped_sql_not_running": dropped, "train": stats(train), "test": stats(test)}
    with open(os.path.join(base, "stats.json"), "w", encoding="utf-8") as f:
        json.dump(st, f, indent=2)

    print(f"Wrote {len(train)} training and {len(test)} test rows to {args.out}/")
    print(json.dumps(st, indent=2))


if __name__ == "__main__":
    main()
