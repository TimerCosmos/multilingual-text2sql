"""Run SQL against small random SQLite databases built from a CREATE TABLE context.

Execution accuracy: the predicted query counts as correct when it returns the same
rows as the reference query on every one of K random databases. Values that appear
in the reference query (names, numbers) are mixed into the random rows, so WHERE
clauses actually match something and two different queries rarely tie on an empty
result by luck.
"""

import random
import re
import sqlite3
import time
import zlib
from collections import Counter

ROWS_PER_TABLE = 20
NUM_DBS = 3
TIMEOUT_S = 2.0
MAX_ROWS = 5000

_WORDS = (
    "alpha bravo delta echo kilo lima oscar sierra tango victor north south east west "
    "red blue green gold silver london paris delhi chennai hyderabad mumbai united city "
    "rovers athletic final round club team school river lake hill park star sun moon"
).split()

_STR_LIT = re.compile(r"'((?:[^']|'')*)'|\"((?:[^\"]|\"\")*)\"")
_NUM_LIT = re.compile(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w.])")
_FORBIDDEN = re.compile(
    r"\b(INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM|REINDEX|TRUNCATE|GRANT)\b",
    re.IGNORECASE,
)


def literals(sql: str):
    """String and number literals that appear in a query."""
    strings = [a if a else b for a, b in _STR_LIT.findall(sql or "")]
    strings = [s.replace("''", "'").replace('""', '"') for s in strings if s != ""]
    no_strings = _STR_LIT.sub(" ", sql or "")
    numbers = _NUM_LIT.findall(no_strings)
    return strings, numbers


def is_safe_select(sql: str) -> bool:
    """One read-only SELECT (or WITH ... SELECT) statement and nothing else."""
    if not sql or not sql.strip():
        return False
    body = _STR_LIT.sub("''", sql).strip().rstrip(";").strip()
    if ";" in body:
        return False
    if not re.match(r"^(SELECT|WITH)\b", body, re.IGNORECASE):
        return False
    return not _FORBIDDEN.search(body)


def _schema(context: str):
    """Create the tables in a scratch database and read back their columns."""
    con = sqlite3.connect(":memory:")
    try:
        con.executescript(context)
        tables = [r[0] for r in con.execute(
            "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name")]
        cols = {}
        for t in tables:
            info = con.execute(f'PRAGMA table_info("{t}")').fetchall()
            cols[t] = [(c[1], (c[2] or "").upper()) for c in info]
        return cols
    finally:
        con.close()


def _random_value(rng, col_type, str_pool, num_pool):
    numeric = any(k in col_type for k in ("INT", "REAL", "NUM", "FLOA", "DOUB", "DEC"))
    if numeric:
        if num_pool and rng.random() < 0.35:
            v = rng.choice(num_pool)
            return float(v) if "." in v else int(v)
        return rng.randint(0, 100) if rng.random() < 0.7 else rng.randint(100, 100000)
    r = rng.random()
    if str_pool and r < 0.35:
        return rng.choice(str_pool)
    if num_pool and r < 0.45:
        return rng.choice(num_pool)
    if r < 0.65:
        return str(rng.randint(0, 100000))
    return " ".join(rng.choice(_WORDS) for _ in range(rng.randint(1, 2)))


def build_db(context: str, seed: int, gold_sql: str = "", rows: int = ROWS_PER_TABLE):
    """In-memory database with the context's tables, filled with random rows."""
    cols = _schema(context)
    str_pool, num_pool = literals(gold_sql)
    rng = random.Random(seed)
    con = sqlite3.connect(":memory:")
    con.executescript(context)
    for table, columns in cols.items():
        if not columns:
            continue
        names = ", ".join(f'"{c}"' for c, _ in columns)
        marks = ", ".join("?" for _ in columns)
        data = [tuple(_random_value(rng, t, str_pool, num_pool) for _, t in columns)
                for _ in range(rows)]
        con.executemany(f'INSERT INTO "{table}" ({names}) VALUES ({marks})', data)
    con.commit()
    con.execute("PRAGMA query_only = ON")
    return con


def run(con, sql: str, timeout_s: float = TIMEOUT_S):
    """Run a query with a time limit. Returns (rows, error_message)."""
    deadline = time.monotonic() + timeout_s
    con.set_progress_handler(lambda: 1 if time.monotonic() > deadline else 0, 10000)
    try:
        cur = con.execute(sql)
        rows = cur.fetchmany(MAX_ROWS + 1)
        if len(rows) > MAX_ROWS:
            return None, "too many rows"
        return rows, None
    except Exception as e:  # sqlite3.Error, Warning (several statements), etc.
        return None, f"{type(e).__name__}: {e}"
    finally:
        con.set_progress_handler(None, 0)


def _norm_value(v):
    if isinstance(v, float):
        if v.is_integer():
            return int(v)
        return round(v, 6)
    return v


def same_result(gold_rows, pred_rows, ordered: bool) -> bool:
    g = [tuple(_norm_value(v) for v in r) for r in gold_rows]
    p = [tuple(_norm_value(v) for v in r) for r in pred_rows]
    if ordered:
        return g == p
    return Counter(map(repr, g)) == Counter(map(repr, p))


def normalize_sql(sql: str) -> str:
    s = (sql or "").strip().rstrip(";").replace('"', "'").lower()
    s = " ".join(s.split())
    s = re.sub(r"\s*([(),=<>!])\s*", r"\1", s)
    return s


def row_seed(row_id: str, k: int, base_seed: int = 42) -> int:
    return base_seed * 1000 + k * 7919 + zlib.crc32(str(row_id).encode())


def gold_runs(context: str, gold_sql: str, row_id: str = "x", num_dbs: int = NUM_DBS) -> bool:
    """True when the reference query runs on every random database."""
    try:
        for k in range(num_dbs):
            con = build_db(context, row_seed(row_id, k), gold_sql)
            rows, err = run(con, gold_sql)
            con.close()
            if err:
                return False
        return True
    except Exception:
        return False


def score_one(context: str, gold_sql: str, pred_sql: str, row_id: str, num_dbs: int = NUM_DBS):
    """Score one prediction. Returns a dict of booleans and an error note."""
    res = {
        "exec_match": False,
        "exact_match": normalize_sql(pred_sql) == normalize_sql(gold_sql),
        "valid_sql": False,
        "safe_sql": is_safe_select(pred_sql),
        "gold_error": False,
        "all_empty": True,
        "error": "",
    }
    if not pred_sql.strip():
        res["error"] = "empty prediction"
        return res
    ordered = bool(re.search(r"\bORDER\s+BY\b", gold_sql, re.IGNORECASE))
    matches = 0
    for k in range(num_dbs):
        try:
            con = build_db(context, row_seed(row_id, k), gold_sql)
        except Exception as e:
            res["gold_error"], res["error"] = True, f"schema: {e}"
            return res
        g_rows, g_err = run(con, gold_sql)
        if g_err:
            con.close()
            res["gold_error"], res["error"] = True, f"gold: {g_err}"
            return res
        # Unsafe SQL is never run: the database is read-only anyway, but a
        # statement that tries to change data counts as wrong.
        if not res["safe_sql"]:
            con.close()
            res["error"] = "not a single read-only SELECT"
            return res
        p_rows, p_err = run(con, pred_sql)
        con.close()
        if p_err:
            res["error"] = p_err
            return res
        res["valid_sql"] = True
        if g_rows or p_rows:
            res["all_empty"] = False
        if same_result(g_rows, p_rows, ordered):
            matches += 1
    res["exec_match"] = matches == num_dbs
    return res
