"""The one prompt used for training and testing, and a helper that pulls the SQL
out of whatever a model writes back."""

import re

LANGS = ["en", "hi", "ta", "te"]
LANG_NAMES = {"en": "English", "hi": "Hindi", "ta": "Tamil", "te": "Telugu"}

PROMPT_TEMPLATE = (
    "You write one SQLite SELECT query that answers the question, using only the "
    "tables below. The question may be in English, Hindi, Tamil or Telugu.\n\n"
    "Schema:\n{context}\n\n"
    "Question: {question}\n\n"
    "SQL:"
)


def build_prompt(context: str, question: str) -> str:
    """Fill the shared prompt. Each CREATE TABLE goes on its own line."""
    tables = [s.strip() for s in context.split(";") if s.strip()]
    schema = ";\n".join(tables) + ";"
    return PROMPT_TEMPLATE.format(context=schema, question=question.strip())


_FENCE = re.compile(r"```(?:sql|sqlite)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
_START = re.compile(r"\b(SELECT|WITH)\b", re.IGNORECASE)
# a new line that starts with one of these still belongs to the same query
_CONTINUE = re.compile(r"^\s*(FROM|WHERE|AND|OR|NOT|GROUP|ORDER|HAVING|LIMIT|OFFSET|JOIN|INNER|LEFT|RIGHT|"
                       r"CROSS|OUTER|ON|UNION|INTERSECT|EXCEPT|AS|CASE|WHEN|THEN|ELSE|END|IN|LIKE|BETWEEN|"
                       r"SELECT|WITH|[(),*=<>!0-9'\"])", re.IGNORECASE)


def extract_sql(text: str) -> str:
    """Return the first SQL statement in a model's output, without the ending ';'."""
    if text is None:
        return ""
    t = text.strip()
    m = _FENCE.search(t)
    if m:
        t = m.group(1).strip()
    elif t.startswith("```"):  # opening fence with no closing fence
        t = re.sub(r"^```(?:sql|sqlite)?", "", t, flags=re.IGNORECASE).strip()
    t = re.sub(r"^\s*SQL\s*:\s*", "", t, flags=re.IGNORECASE)
    m = _START.search(t)
    if m:
        t = t[m.start():]
    # stop at the first statement end, a blank line, a non-SQL line or a non-ASCII character, ignoring ';' inside quotes
    out, quote = [], None
    for i, ch in enumerate(t):
        if quote:
            if ch == quote:
                quote = None
        elif ch in ("'", '"'):
            quote = ch
        elif ch == ";":
            break
        elif ch == "\ufffd" or ord(ch) > 127:
            # Outside quotes, SQL here is plain ASCII. A non-ASCII character there (a stray
            # emoji or Chinese word where the model's end-of-answer marker should be) ends the query.
            break
        elif ch == "\n":
            nxt = t[i + 1:].split("\n", 1)[0]
            if not nxt.strip() or not _CONTINUE.match(nxt):  # blank line or a line that is not SQL
                break
        out.append(ch)
    return " ".join("".join(out).split())
