"""Checks that a translated question kept what the SQL depends on."""

import re

from .sqlexec import literals

SCRIPT_RANGES = {
    "hi": (0x0900, 0x097F),  # Devanagari
    "ta": (0x0B80, 0x0BFF),  # Tamil
    "te": (0x0C00, 0x0C7F),  # Telugu
}

# Native digits -> ASCII, so "२५" counts the same as "25".
_DIGIT_MAP = {}
for start in (0x0966, 0x0BE6, 0x0C66):  # Devanagari, Tamil, Telugu zero
    for i in range(10):
        _DIGIT_MAP[chr(start + i)] = str(i)
_DIGITS = str.maketrans(_DIGIT_MAP)

_NUM = re.compile(r"\d+(?:[.,]\d+)*")


def to_ascii_digits(text: str) -> str:
    return (text or "").translate(_DIGITS)


def numbers_in(text: str):
    return {n.replace(",", "") for n in _NUM.findall(to_ascii_digits(text))}


def script_share(text: str, lang: str) -> float:
    """Share of letters in the text that belong to the language's script."""
    lo, hi = SCRIPT_RANGES[lang]
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return 0.0
    return sum(lo <= ord(c) <= hi for c in letters) / len(letters)


def keep_terms(question: str, gold_sql: str):
    """Values from the SQL that also appear in the English question. A translation
    has to keep these exactly, or the reference SQL no longer matches the question."""
    strings, numbers = literals(gold_sql)
    q = question.lower()
    terms = [s for s in strings if s.lower() in q]
    terms += [n for n in numbers if n in numbers_in(question)]
    seen, out = set(), []
    for t in terms:
        if t.lower() not in seen:
            seen.add(t.lower())
            out.append(t)
    return out


def check_translation(en_question: str, translated: str, gold_sql: str, lang: str):
    """Return a list of problems (empty list means the row looks fine)."""
    problems = []
    t = (translated or "").strip()
    if not t:
        return ["empty translation"]
    if t.lower() == en_question.strip().lower():
        problems.append("not translated")
    elif script_share(t, lang) < 0.15:  # mixed text like "Team \"Orlando\" का स्कोर" is fine
        problems.append("mostly not in the target script")
    missing_nums = numbers_in(en_question) - numbers_in(t)
    if missing_nums:
        problems.append("number changed or missing: " + ", ".join(sorted(missing_nums)))
    tl = to_ascii_digits(t).lower()
    strings, _ = literals(gold_sql)
    for s in strings:
        if s.lower() in en_question.lower() and s.lower() not in tl:
            problems.append(f"value not kept as written: {s}")
    return problems
