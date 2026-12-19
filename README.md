# Multilingual text-to-SQL (English, Hindi, Tamil, Telugu)

A small open model that turns a question in English, Hindi, Tamil or Telugu into one safe, read-only SQLite query for the tables you give it. Built for the Adaptive Intelligence Challenge by Adaption Labs, with Adaption's data tools and AutoScientist.

- **Model:** https://huggingface.co/Yasaswi77/adaption_multilingual_text_to_sql (LoRA adapter for Qwen/Qwen3-4B-Base)
- **Dataset:** https://huggingface.co/datasets/Yasaswi77/indic-text2sql-4lang
- **Evaluation notebook:** https://www.kaggle.com/code/yasaswikanchibhotla/multilingual-text-to-sql

## Results

784 held-out questions: the same 196 questions in each of the four languages. A query is correct when it returns the same rows as the reference SQL on three random SQLite databases.

<!-- RESULTS_TABLE -->
| Language | Base model: execution accuracy | Fine-tuned: execution accuracy | Change | Fine-tuned: valid SQL |
|---|---|---|---|---|
| English | 51.0% | 74.5% | +23.5 pts | 98.0% |
| Hindi | 35.2% | 56.1% | +20.9 pts | 95.4% |
| Tamil | 28.1% | 54.1% | +26.0 pts | 95.9% |
| Telugu | 29.1% | 61.2% | +32.1 pts | 98.5% |
| All languages | 35.8% | 61.5% | +25.6 pts | 96.9% |
<!-- /RESULTS_TABLE -->

The base model gets the plain prompt; the fine-tuned model gets the same prompt in Qwen3's chat format with an empty thinking block, as AutoScientist trained it. The fine-tuned model writes one stray token after each query where its end-of-turn marker should be, so the scorer ends a query at the first non-ASCII character outside quotes, for both models. Details are in the model card (`cards/MODEL_CARD.md`).

Training used the original SQL: a row-by-row check of Adaption's cleaned training set (`scripts/check_cleaned.py`) found 1,486 answers changed to return different rows and 16 that no longer ran.

## What's in this repo

| Path | What it does |
|---|---|
| `scripts/prepare_data.py` | Picks 1,000 training and 200 test questions from sql-create-context (seed 42) and writes CSVs to translate |
| `scripts/merge_translations.py` | Joins the Hindi, Tamil and Telugu questions to the English rows, checks every translation, writes `data/final/` |
| `scripts/generate.py` | Asks a model (base or fine-tuned adapter) to write SQL for each test question |
| `scripts/score.py` | Execution accuracy, exact match, valid SQL and safe SQL, per language, plus a before/after table |
| `scripts/check_cleaned.py` | Compares Adaption's cleaned training set with the original, row by row, by running both SQL versions |
| `scripts/translate_backup.py` | Backup translator (NLLB) if Adaption's translation can't be used |
| `notebooks/kaggle_eval.ipynb` | Runs generate and score on a free Kaggle GPU |
| `t2sql/` | Shared code: the prompt, SQLite scoring, translation checks |
| `tests/run_tests.py` | Checks for all of the above on a small hand-made sample |
| `cards/` | Model card and dataset card |
| `data/final/` | The final train and test files |
| `results/` | Scores for the base and fine-tuned models |

## Reproduce

Data preparation, merging and scoring need only Python 3.9+ and no extra packages.

```bash
python tests/run_tests.py                     # all checks should pass
python scripts/prepare_data.py                # data/base/ and data/for_adaption/
# translate data/for_adaption/*.csv in Adaption (Expand), save as data/from_adaption/{train,test}_{hi,ta,te}.csv
python scripts/merge_translations.py          # data/final/
```

Generating SQL needs a GPU and `pip install -r requirements.txt`:

```bash
python scripts/generate.py --model Qwen/Qwen3-4B-Base --no-chat-template --out results/base_predictions.jsonl
python scripts/score.py --test data/final/test.jsonl --pred results/base_predictions.jsonl --name "Base model" --out results/base_scores.json

python scripts/generate.py --model Qwen/Qwen3-4B-Base --adapter Yasaswi77/adaption_multilingual_text_to_sql --no-think --out results/final_predictions.jsonl
python scripts/score.py --test data/final/test.jsonl --pred results/final_predictions.jsonl --name "Fine-tuned" --out results/final_scores.json

python scripts/score.py --compare results/base_scores.json results/final_scores.json
```

## How the scoring works

For each test question, `t2sql/sqlexec.py` builds the tables from the schema in an in-memory SQLite database and fills each with 20 random rows. Values from the reference SQL (names, numbers) are mixed into the random rows, so `WHERE` clauses match something. It runs the reference and the predicted SQL and compares the rows (in order when the reference has `ORDER BY`, otherwise as a set). This is repeated on three different random databases, and the prediction counts only if all three match. Anything other than a single read-only `SELECT` is never run and counts as wrong. Each query has a 2-second limit.

## Credits

[sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) by b-mc2 (CC BY 4.0), built from WikiSQL and Spider. Data tools and training by Adaption Labs. Code in this repo: MIT.
