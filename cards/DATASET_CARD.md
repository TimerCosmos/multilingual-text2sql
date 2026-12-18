---
# Paste this whole file into README.md of your Hugging Face dataset repo.
# Replace the CAPITALISED placeholders, then delete these comment lines.
license: cc-by-4.0
language:
- en
- hi
- ta
- te
task_categories:
- text-generation
tags:
- text-to-sql
- sql
- sqlite
- multilingual
- indic
- adaption
size_categories:
- 1K<n<10K
configs:
- config_name: default
  data_files:
  - split: train
    path: train.jsonl
  - split: test
    path: test.jsonl
---

# Indic text-to-SQL (English, Hindi, Tamil, Telugu)

Questions about database tables in four languages, each paired with the SQLite query that answers it. The schema and SQL stay in English; only the question is translated. Few public text-to-SQL sets cover Indian languages, which is why this one exists.

## At a glance

| Split | English | Hindi | Tamil | Telugu | Total |
|---|---|---|---|---|---|
| train | N | N | N | N | N |
| test | N | N | N | N | N |

Fill these from `data/final/merge_report.json`. Every test question appears in all four languages, so per-language scores are directly comparable.

## Columns

| Column | What it holds |
|---|---|
| `id` | row id, e.g. `train-0042-hi` |
| `base_id` | id of the English source row, shared by its four language versions |
| `lang` | `en`, `hi`, `ta` or `te` |
| `question` | the question in that language |
| `context` | the `CREATE TABLE` statements |
| `answer` | the reference SQLite query |
| `prompt` | the full prompt used for training and testing |
| `completion` | the target the model learns to write (the SQL) |

## How it was made

1. **Source:** [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) (78,577 rows, CC BY 4.0, from WikiSQL and Spider).
2. **Sampling:** removed duplicate questions and long rows (over 300 characters, or more than three tables), dropped rows whose SQL does not run in SQLite, shuffled with seed 42, kept 1,000 training and 200 test questions. Script: `scripts/prepare_data.py`.
3. **Translation:** Adaption's Expand translated the questions into Hindi, Tamil and Telugu. Names and numbers the SQL depends on (listed per row in `keep_terms`) were kept exactly as written.
4. **Checks:** `scripts/merge_translations.py` checks every translation: written in the right script, every number kept (native digits accepted), every SQL value kept. N translations failed and were dropped from training; N test questions were dropped from all four languages. HAND-CHECKED: N rows per language read by hand.
5. **Cleaning:** training rows run through Adaption's data-quality tool with these rules: SQLite only; exactly one SELECT statement; only tables and columns from the schema; no INSERT, UPDATE, DELETE, DROP or ALTER. Quality score before: X, after: Y.
6. **Separation:** the test split was never used for training or cleaning.

Query mix (training, from `data/base/stats.json`): N with aggregates, N with GROUP BY, N with ORDER BY, N with JOIN, N with more than one table in the schema.

## Uses

Training and testing small models that write SQL from questions in Indian languages. Scoring code (execution accuracy on random SQLite databases): GITHUB_REPO_URL.

## Limits

- Machine translation, checked automatically and spot-checked, not fully reviewed by native speakers.
- Mostly short, single-table WikiSQL-style questions; few joins.
- Some questions mix scripts on purpose: names and values stay in English letters because the SQL compares against them.

## Credits and license

CC BY 4.0, following the source. Please credit sql-create-context (b-mc2), WikiSQL (Zhong et al., 2017) and Spider (Yu et al., 2018). Translation and cleaning done with Adaption Labs' tools for the Adaptive Intelligence Challenge.
