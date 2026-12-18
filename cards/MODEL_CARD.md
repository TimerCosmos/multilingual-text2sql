---
# Paste this whole file into README.md of your Hugging Face model repo.
# Replace every CAPITALISED placeholder, then delete these comment lines.
# license: use the base model's license (Qwen2.5-1.5B-Instruct is apache-2.0;
# check the base model's own page if you picked another one).
license: apache-2.0
base_model: BASE_MODEL_ID
library_name: peft
language:
- en
- hi
- ta
- te
tags:
- text-to-sql
- sql
- sqlite
- multilingual
- indic
- adaption
- autoscientist
datasets:
- YOUR_HF_NAME/indic-text2sql-4lang
- b-mc2/sql-create-context
pipeline_tag: text-generation
---

# Text-to-SQL in English, Hindi, Tamil and Telugu

A small open model that turns a question in **English, Hindi, Tamil or Telugu** into a **single read-only SQLite `SELECT` query** for the tables you give it. Table and column names stay in English, as they would in a real database; only the question changes language.

Built for the Adaptive Intelligence Challenge (Adaption Labs on HackCulture), trained with Adaption's AutoScientist on a dataset translated and cleaned with Adaption's data tools.

## Results

Same 800 held-out questions for both models (200 per language; the same 200 questions in each language), same prompt, greedy decoding. A query counts as correct when it returns the same rows as the reference SQL on three random SQLite databases built from the schema.

PASTE THE TABLE FROM results/results_table.md HERE

| Language | Base model: execution accuracy | Fine-tuned: execution accuracy | Change | Fine-tuned: valid SQL |
|---|---|---|---|---|
| English | X% | Y% | +Z pts | V% |
| Hindi | X% | Y% | +Z pts | V% |
| Tamil | X% | Y% | +Z pts | V% |
| Telugu | X% | Y% | +Z pts | V% |
| All languages | X% | Y% | +Z pts | V% |

Scoring code and the notebook that produced these numbers: GITHUB_REPO_URL and KAGGLE_NOTEBOOK_URL.

## How to use

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "BASE_MODEL_ID"
adapter = "YOUR_HF_NAME/YOUR_MODEL_NAME"
tok = AutoTokenizer.from_pretrained(base)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, adapter)

schema = "CREATE TABLE users (id INTEGER, name VARCHAR, credited_amount INTEGER);"
question = "25000 से ज़्यादा राशि वाले उपयोगकर्ताओं के नाम बताइए"   # Hindi
prompt = (
    "You write one SQLite SELECT query that answers the question, using only the tables below. "
    "The question may be in English, Hindi, Tamil or Telugu.\n\n"
    f"Schema:\n{schema}\n\nQuestion: {question}\n\nSQL:"
)
text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False, add_generation_prompt=True)
ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
out = model.generate(**ids, max_new_tokens=160, do_sample=False)
print(tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True))
# SELECT name FROM users WHERE credited_amount > 25000
```

Use the exact prompt above; it is the one the model was trained and tested with.

## Training data

[YOUR_HF_NAME/indic-text2sql-4lang](https://huggingface.co/datasets/YOUR_HF_NAME/indic-text2sql-4lang):

1. 1,000 training and 200 test questions sampled (seed 42) from [b-mc2/sql-create-context](https://huggingface.co/datasets/b-mc2/sql-create-context), after removing duplicate questions and rows whose SQL does not run in SQLite.
2. Questions translated into Hindi, Tamil and Telugu with Adaption's Expand. Names and numbers the SQL depends on were kept exactly as written.
3. Every translation checked automatically (right script, every number kept, every SQL value kept). Failing rows were dropped from training; in the test set a question was kept only if all four languages passed.
4. Training rows cleaned with Adaption's data-quality tool, with rules: SQLite only, one SELECT statement, only tables and columns from the schema, no data-changing statements. Quality score before: X; after: Y.
5. Training: AutoScientist, base model BASE_MODEL_ID, goal: DESCRIBE THE GOAL YOU SET. Final training rows: N.

## Intended use

Drafting read-only SQL for internal tools and dashboards, so people can ask a database a question in their own language. Always run generated SQL with a read-only database user.

## Limits

- Trained on short WikiSQL- and Spider-style questions over one to three tables. Long, multi-step analytics questions are out of scope.
- Values inside the question (names, numbers) must match how they are stored in the database.
- Translations are machine-made and checked automatically plus spot-checked, not fully reviewed by native speakers.
- Execution accuracy uses small random databases; a wrong query can occasionally return the same rows as the right one.

## Credits

Data: sql-create-context by b-mc2 (CC BY 4.0), built from WikiSQL and Spider. Training and data tools: Adaption Labs.
