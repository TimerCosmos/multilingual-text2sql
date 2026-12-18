# Multilingual text-to-SQL (English, Hindi, Tamil, Telugu)

A small open model that turns a question in English, Hindi, Tamil or Telugu into one safe, read-only SQLite query for the tables you give it. Built for the Adaptive Intelligence Challenge by Adaption Labs, with Adaption's data tools and AutoScientist.

- **Model:** HF_MODEL_URL (also on Kaggle: KAGGLE_MODEL_URL)
- **Dataset:** HF_DATASET_URL (also on Kaggle: KAGGLE_DATASET_URL)
- **Evaluation notebook:** KAGGLE_NOTEBOOK_URL

## Results

800 held-out questions: the same 200 questions in each of the four languages. A query is correct when it returns the same rows as the reference SQL on three random SQLite databases.

PASTE results/results_table.md HERE

## What's in this repo

| Path | What it does |
|---|---|
| `scripts/prepare_data.py` | Picks 1,000 training and 200 test questions from sql-create-context (seed 42) and writes CSVs to translate |
| `scripts/merge_translations.py` | Joins the Hindi, Tamil and Telugu questions to the English rows, checks every translation, writes `data/final/` |
| `scripts/generate.py` | Asks a model (base or fine-tuned adapter) to write SQL for each test question |
| `scripts/score.py` | Execution accuracy, exact match, valid SQL and safe SQL, per language, plus a before/after table |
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
python scripts/generate.py --model BASE_MODEL_ID --out results/base_predictions.jsonl
python scripts/score.py --test data/final/test.jsonl --pred results/base_predictions.jsonl --name "Base model" --out results/base_scores.json

python scripts/generate.py --model BASE_MODEL_ID --adapter YOUR_HF_NAME/YOUR_MODEL_NAME --out results/final_predictions.jsonl
python scripts/score.py --test data/final/test.jsonl --pred results/final_predictions.jsonl --name "Fine-tuned" --out results/final_scores.json

python scripts/score.py --compare results/base_scores.json results/final_scores.json
```

## How the scoring works

For each test question, `t2sql/sqlexec.py` builds the tables from the schema in an in-memory SQLite database and fills each with 20 random rows. Values from the reference SQL (names, numbers) are mixed into the random rows, so `WHERE` clauses match something. It runs the reference and the predicted SQL and compares the rows (in order when the reference has `ORDER BY`, otherwise as a set). This is repeated on three different random databases, and the prediction counts only if all three match. Anything other than a single read-only `SELECT` is never run and counts as wrong. Each query has a 2-second limit.

## Credits

[sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context) by b-mc2 (CC BY 4.0), built from WikiSQL and Spider. Data tools and training by Adaption Labs. Code in this repo: MIT.
"# multilingual-text2sql" 
