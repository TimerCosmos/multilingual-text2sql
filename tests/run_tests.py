"""Quick checks for the scripts. Needs only Python 3.9+ (no GPU, no internet).

  python tests/run_tests.py
"""

import csv
import json
import os
import subprocess
import sys
import tempfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from t2sql.prompt import build_prompt, extract_sql  # noqa: E402
from t2sql.sqlexec import is_safe_select, score_one  # noqa: E402
from t2sql.textchecks import check_translation, keep_terms  # noqa: E402

FAILS = []


def check(name, cond):
    print(("PASS  " if cond else "FAIL  ") + name)
    if not cond:
        FAILS.append(name)


CTX = "CREATE TABLE table_name_7 (home_team VARCHAR, crowd INTEGER, venue VARCHAR, date VARCHAR)"
GOLD = 'SELECT venue FROM table_name_7 WHERE home_team = "richmond"'
SPIDER = ("CREATE TABLE users (id INTEGER, name VARCHAR, credited_amount INTEGER, city VARCHAR); "
          "CREATE TABLE orders (order_id INTEGER, user_id INTEGER, total INTEGER)")

# --- pulling SQL out of model output
check("extract: plain", extract_sql("SELECT a FROM t;") == "SELECT a FROM t")
check("extract: code fence", extract_sql("```sql\nSELECT a\nFROM t\n```\nThis query...") == "SELECT a FROM t")
check("extract: chatter before", extract_sql("Sure! Here is the query: SELECT a FROM t WHERE b = 'x;y'; done")
      == "SELECT a FROM t WHERE b = 'x;y'")
check("extract: stops at blank line", extract_sql("SELECT a FROM t\n\nExplanation") == "SELECT a FROM t")
check("prompt has schema and question", "users" in build_prompt(SPIDER, "क्या?") and "क्या?" in build_prompt(SPIDER, "क्या?"))

# --- safety
check("safe: select", is_safe_select("select * from t where a = 'drop'"))
check("unsafe: drop", not is_safe_select("DROP TABLE t"))
check("unsafe: two statements", not is_safe_select("SELECT 1; DELETE FROM t"))
check("safe: trailing semicolon", is_safe_select("SELECT 1;"))

# --- scoring
r = score_one(CTX, GOLD, "select venue from table_name_7 where home_team = 'richmond'", "t1")
check("score: same query, other quotes -> match", r["exec_match"] and r["exact_match"] and r["valid_sql"])
r = score_one(CTX, GOLD, "SELECT date FROM table_name_7 WHERE home_team = 'richmond'", "t1")
check("score: wrong column -> no match", not r["exec_match"] and r["valid_sql"])
r = score_one(CTX, GOLD, "SELECT venue FROM table_name_7 WHERE home_team = 'carlton'", "t1")
check("score: wrong value -> no match (value injection works)", not r["exec_match"])
r = score_one(CTX, GOLD, "SELECT venue FROM nowhere", "t1")
check("score: invalid SQL", not r["valid_sql"] and not r["exec_match"])
r = score_one(CTX, GOLD, "DROP TABLE table_name_7", "t1")
check("score: unsafe SQL is wrong", not r["safe_sql"] and not r["exec_match"])
g = "SELECT name FROM users ORDER BY credited_amount DESC"
r = score_one(SPIDER, g, "SELECT name FROM users ORDER BY credited_amount ASC", "t2")
check("score: ORDER BY direction matters", not r["exec_match"])
g = "SELECT T1.name, COUNT(*) FROM users AS T1 JOIN orders AS T2 ON T1.id = T2.user_id GROUP BY T1.id"
p = "select u.name, count(*) from users as u join orders as o on u.id = o.user_id group by u.id"
r = score_one(SPIDER, g, p, "t3")
check("score: equivalent join, different text -> exec match, not exact", r["exec_match"] and not r["exact_match"])
r = score_one(SPIDER, "SELECT name FROM users WHERE credited_amount > 25000",
              "SELECT name FROM users WHERE credited_amount >= 25000", "t4")
check("score: > vs >= caught by injected 25000", not r["exec_match"])

# --- translation checks
q = "What venue did richmond play at as the home team?"
check("keep_terms finds richmond", keep_terms(q, GOLD) == ["richmond"])
check("translation ok", check_translation(q, "richmond ने घरेलू टीम के रूप में किस स्थान पर खेला?", GOLD, "hi") == [])
check("translation: value transliterated -> flagged",
      any("value" in p for p in check_translation(q, "रिचमंड ने घरेलू टीम के रूप में किस स्थान पर खेला?", GOLD, "hi")))
q2 = "How many games had a crowd larger than 25000?"
check("translation: native digits accepted",
      check_translation(q2, "எத்தனை ஆட்டங்களில் கூட்டம் ௨௫000 க்கு மேல் இருந்தது?", "SELECT COUNT(*) FROM t WHERE crowd > 25000", "ta") == [])
check("translation: number changed -> flagged",
      any("number" in p for p in check_translation(q2, "ఎన్ని ఆటలకు 2500 కంటే ఎక్కువ ప్రేక్షకులు వచ్చారు?", "SELECT COUNT(*) FROM t WHERE crowd > 25000", "te")))
check("translation: left in English -> flagged", check_translation(q2, q2, "SELECT 1", "hi") != [])

# --- end to end on the hand-made sample
fake_words = {"hi": "प्रश्न खेल टीम", "ta": "கேள்வி விளையாட்டு அணி", "te": "ప్రశ్న ఆట జట్టు"}


def fake_translate(row, lang, break_numbers=False):
    terms = [t for t in row["keep_terms"].split(" | ") if t]
    nums = [t for t in terms if t.isdigit()]
    if break_numbers and nums:
        terms = [t for t in terms if t not in nums] + [nums[0][:-1]]
    return fake_words[lang] + " " + " ".join(terms) + "?"


with tempfile.TemporaryDirectory() as tmp:
    data = os.path.join(tmp, "data")
    run = lambda *a: subprocess.run([sys.executable, *a], capture_output=True, text=True, cwd=ROOT)
    p = run("scripts/prepare_data.py", "--input", "tests/sample_rows.json", "--out", data, "--train", "20", "--test", "6")
    check("prepare_data runs", p.returncode == 0)
    if p.returncode:
        print(p.stdout, p.stderr)
    base_train = [json.loads(l) for l in open(os.path.join(data, "base", "train_en.jsonl"), encoding="utf-8")]
    base_test = [json.loads(l) for l in open(os.path.join(data, "base", "test_en.jsonl"), encoding="utf-8")]
    check("prepare_data: 20 train / 6 test", len(base_train) == 20 and len(base_test) == 6)
    allq = [r["question"] for r in base_train + base_test]
    check("prepare_data: no duplicates, broken row dropped",
          len(set(allq)) == len(allq) and not any("Broken" in q for q in allq))
    check("prepare_data: CSV for Adaption written",
          os.path.exists(os.path.join(data, "for_adaption", "train_to_translate.csv")))

    fa = os.path.join(data, "from_adaption")
    os.makedirs(fa)
    broken_train_id = next(r["id"] for r in base_train if any(t.isdigit() for t in r["keep_terms"].split(" | ")))
    for split, base in (("train", base_train), ("test", base_test)):
        for lang in ("hi", "ta", "te"):
            with open(os.path.join(fa, f"{split}_{lang}.csv"), "w", encoding="utf-8-sig", newline="") as f:
                no_id = (lang == "te" and split == "test")  # one file without an id column
                cols = ["question", "context", "answer"] if no_id else ["id", "question_translated", "context", "answer"]
                w = csv.DictWriter(f, fieldnames=cols)
                w.writeheader()
                for r in base:
                    bad = (r["id"] == broken_train_id and lang == "hi")
                    t = fake_translate(r, lang, break_numbers=bad)
                    row = {"context": r["context"], "answer": r["answer"]}
                    if no_id:
                        row["question"] = t
                    else:
                        row.update(id=r["id"], question_translated=t)
                    w.writerow(row)
    p = run("scripts/merge_translations.py", "--data", data)
    check("merge_translations runs", p.returncode == 0)
    if p.returncode:
        print(p.stdout, p.stderr)
    train = [json.loads(l) for l in open(os.path.join(data, "final", "train.jsonl"), encoding="utf-8")]
    test = [json.loads(l) for l in open(os.path.join(data, "final", "test.jsonl"), encoding="utf-8")]
    check("merge: bad Hindi row left out of training (79 of 80)", len(train) == 79)
    check("merge: test has 4 languages x 6", len(test) == 24 and len({r["lang"] for r in test}) == 4)
    check("merge: prompt and completion columns", "Schema:" in train[0]["prompt"] and train[0]["completion"].strip() == train[0]["answer"])
    review = list(csv.DictReader(open(os.path.join(data, "final", "translation_review.csv"), encoding="utf-8-sig")))
    check("merge: review file lists the bad row", len(review) == 1 and review[0]["id"] == broken_train_id)

    # perfect predictions -> 100%; half wrong -> lower
    res = os.path.join(tmp, "results")
    os.makedirs(res)
    with open(os.path.join(res, "perfect.jsonl"), "w", encoding="utf-8") as f:
        for r in test:
            f.write(json.dumps({"id": r["id"], "prediction": r["answer"]}) + "\n")
    with open(os.path.join(res, "weak.jsonl"), "w", encoding="utf-8") as f:
        for i, r in enumerate(test):
            pred = r["answer"] if i % 2 == 0 else "SELECT 1"
            f.write(json.dumps({"id": r["id"], "prediction": pred}) + "\n")
    t = os.path.join(data, "final", "test.jsonl")
    p1 = run("scripts/score.py", "--test", t, "--pred", os.path.join(res, "weak.jsonl"), "--name", "Base", "--out", os.path.join(res, "base.json"))
    p2 = run("scripts/score.py", "--test", t, "--pred", os.path.join(res, "perfect.jsonl"), "--name", "Tuned", "--out", os.path.join(res, "final.json"))
    check("score runs", p1.returncode == 0 and p2.returncode == 0)
    s_final = json.load(open(os.path.join(res, "final.json")))["summary"]
    s_base = json.load(open(os.path.join(res, "base.json")))["summary"]
    check("score: perfect predictions get 100% in every language",
          all(s_final[g]["exec_match"] == 1.0 for g in ("en", "hi", "ta", "te", "all")))
    check("score: weak predictions score lower", s_base["all"]["exec_match"] < 1.0)
    p3 = run("scripts/score.py", "--compare", os.path.join(res, "base.json"), os.path.join(res, "final.json"))
    check("compare table prints", p3.returncode == 0 and "Hindi" in p3.stdout)
    print("\n" + p2.stdout.split("\n\nSaved")[0])
    print("\n" + p3.stdout)

print(f"\n{len(FAILS)} failed" if FAILS else "\nAll checks passed")
sys.exit(1 if FAILS else 0)
