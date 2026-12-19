---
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
| train | 1,000 | 979 | 986 | 995 | 3,960 |
| test | 196 | 196 | 196 | 196 | 784 |

Every test question appears in all four languages, so per-language scores are directly comparable.

## Columns

| Column | What it holds |
|---|---|
| `id` | row id, e.g. `train-0042-hi` |
| `base_id` | id of the English source row, shared by its language versions |
| `lang` | `en`, `hi`, `ta` or `te` |
| `question` | the question in that language |
| `context` | the `CREATE TABLE` statements |
| `answer` | the reference SQLite query |
| `prompt` | the full prompt used for training and testing |
| `completion` | the target the model learns to write (a space, then the SQL) |

## How it was made

1. **Source:** [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) (78,577 rows, CC BY 4.0, from WikiSQL and Spider).
2. **Sampling:** removed duplicate questions and long rows (over 300 characters, or more than three tables), dropped rows whose SQL does not run in SQLite (25), shuffled with seed 42, kept 1,000 training and 200 test questions. Script: `scripts/prepare_data.py`.
3. **Translation:** Adaption's Expand translated the questions into Hindi, Tamil and Telugu. Table names, column names and SQL were not translated.
4. **Checks:** `scripts/merge_translations.py` checks every translation: written in the right script, every number kept (native digits accepted), and every value the SQL compares against still present. 40 training translations failed (Hindi 21, Tamil 14, Telugu 5) and were dropped. In the test set, 4 questions failed in at least one language and were dropped from all four.
5. **Separation:** the test split was never uploaded to Adaption or used for training.

About half of the translated questions write a name or value in the new script (for example a place name in Telugu letters) while the SQL keeps the English value. That is realistic for how people type, and it is a large part of what makes the non-English questions harder.

Query mix (training, English rows): 273 with aggregates, 8 with GROUP BY, 8 with ORDER BY, 21 with JOIN, 24 with more than one table in the schema.

### Data cleaning check

Adaption's data-quality tool was run on the training set (quality score 8.0 before, 7.9 after). A row-by-row check (`scripts/check_cleaned.py`) found that it changed 1,486 SQL answers so they returned different rows and broke 16, so this dataset keeps the original, verified SQL.

## Uses

Training and testing small models that write SQL from questions in Indian languages. Scoring code (execution accuracy on random SQLite databases): https://github.com/TimerCosmos/multilingual-text2sql

A model trained on it: [Yasaswi77/adaption_multilingual_text_to_sql](https://huggingface.co/Yasaswi77/adaption_multilingual_text_to_sql).

## Limits

- Machine translation, checked automatically, not fully reviewed by native speakers.
- Mostly short, single-table WikiSQL-style questions; few joins.
- Some questions mix scripts: names and values may stay in English letters or be written in the new script.

## Credits and license

CC BY 4.0, following the source. Please credit sql-create-context (b-mc2), WikiSQL (Zhong et al., 2017) and Spider (Yu et al., 2018). Translation done with Adaption Labs' tools for the Adaptive Intelligence Challenge.
