---
license: apache-2.0
base_model: Qwen/Qwen3-4B-Base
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
- lora
- adaption
- autoscientist
datasets:
- Yasaswi77/indic-text2sql-4lang
- b-mc2/sql-create-context
pipeline_tag: text-generation
---

# Text-to-SQL in English, Hindi, Tamil and Telugu

A LoRA adapter for [Qwen/Qwen3-4B-Base](https://huggingface.co/Qwen/Qwen3-4B-Base) that turns a question in **English, Hindi, Tamil or Telugu** into a **single read-only SQLite `SELECT` query** for the tables you give it. Table and column names stay in English, as they would in a real database; only the question changes language.

Built for the Adaptive Intelligence Challenge (Adaption Labs on HackCulture). The questions were translated with Adaption's Expand and the model was trained with Adaption's AutoScientist.

## Results

The same 784 held-out questions for both models: 196 questions, each asked in all four languages. Greedy decoding. A query counts as correct when it returns the same rows as the reference SQL on three random SQLite databases built from the schema.

<!-- RESULTS_TABLE -->
| Language | Base model: execution accuracy | Fine-tuned: execution accuracy | Change | Fine-tuned: valid SQL |
|---|---|---|---|---|
| English | 51.0% | 74.5% | +23.5 pts | 98.0% |
| Hindi | 35.2% | 56.1% | +20.9 pts | 95.4% |
| Tamil | 28.1% | 54.1% | +26.0 pts | 95.9% |
| Telugu | 29.1% | 61.2% | +32.1 pts | 98.5% |
| All languages | 35.8% | 61.5% | +25.6 pts | 96.9% |
<!-- /RESULTS_TABLE -->

Training adds 25.6 points overall and at least 20 points in every language. Telugu gains the most (+32.1), and the gap between English and the Indian languages narrows. The base model often copied translated words into the SQL (for example a value written in Hindi, Tamil or Telugu script inside `WHERE`), while the tables store English values.

The base model's scores come from an earlier run of the same notebook on the same test set and scoring code (`results/base_scores.json`). Scoring code and the notebook that produced these numbers: [GitHub](https://github.com/TimerCosmos/multilingual-text2sql) and [Kaggle notebook](https://www.kaggle.com/code/yasaswikanchibhotla/multilingual-text-to-sql).

### How each model was asked

- **Base model:** the plain prompt below, ending in `SQL:`.
- **Fine-tuned model:** the same prompt as the user turn of Qwen3's chat format, with the empty thinking block already written in (`enable_thinking=False`), because AutoScientist trained it in chat format.
- After the SQL, the fine-tuned model writes one stray token (an emoji, a CJK word or a rare symbol) where Qwen3's end-of-turn marker should be. Qwen3-4B-Base never learned that marker, and LoRA does not train the output layer, so it cannot produce it. The scorer ends a query at the first non-ASCII character outside quotes. This rule is applied to both models the same way; quoted Hindi, Tamil or Telugu values are kept.

## How to use

```python
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

base = "Qwen/Qwen3-4B-Base"
adapter = "Yasaswi77/adaption_multilingual_text_to_sql"
tok = AutoTokenizer.from_pretrained(adapter)
model = AutoModelForCausalLM.from_pretrained(base, torch_dtype=torch.float16, device_map="auto")
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()

schema = "CREATE TABLE users (id INTEGER, name VARCHAR, credited_amount INTEGER);"
question = "25000 से ज़्यादा राशि वाले उपयोगकर्ताओं के नाम बताइए"   # Hindi
prompt = (
    "You write one SQLite SELECT query that answers the question, using only the tables below. "
    "The question may be in English, Hindi, Tamil or Telugu.\n\n"
    f"Schema:\n{schema}\n\nQuestion: {question}\n\nSQL:"
)
text = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                               add_generation_prompt=True, enable_thinking=False)
ids = tok(text, return_tensors="pt", add_special_tokens=False).to(model.device)
out = model.generate(**ids, max_new_tokens=160, do_sample=False)
raw = tok.decode(out[0, ids["input_ids"].shape[1]:], skip_special_tokens=True)

def first_query(raw):
    """Keep the SQL; stop at ';', a new line, or a non-ASCII character outside quotes."""
    t, kept, quote = raw[raw.upper().find("SELECT"):], [], None
    for ch in t:
        if quote:
            quote = None if ch == quote else quote
        elif ch in "'\"":
            quote = ch
        elif ch in ";\n" or ord(ch) > 127:
            break
        kept.append(ch)
    return "".join(kept).strip()

print(first_query(raw))
# SELECT name FROM users WHERE credited_amount > 25000
```

The full extraction used for scoring is `extract_sql` in `t2sql/prompt.py` of the GitHub repo.

## Training

- **Data:** [Yasaswi77/indic-text2sql-4lang](https://huggingface.co/datasets/Yasaswi77/indic-text2sql-4lang), train split: 3,960 rows (English 1,000, Hindi 979, Tamil 986, Telugu 995).
- **Method:** Adaption AutoScientist (Tiny), supervised fine-tuning with LoRA in chat format, trained only on the SQL, not on the prompt.
- **Settings:** LoRA rank 64, alpha 128, dropout 0, on the q, k, v, o, gate, up and down projections; 5 epochs; learning rate 1e-5, cosine schedule, warmup 5%, weight decay 0.01, gradient clipping 1.0.

### What changed between training runs

The first AutoScientist run used LoRA rank 32, alpha 64 and 3 epochs and reached 42.2% overall (base 35.8%). Adaption sets the learning rate itself (1e-5, low for LoRA), so the third run changed what could be changed: rank 32 to 64 and alpha 64 to 128 (twice the trainable capacity, same alpha-to-rank ratio), and epochs 3 to 5. That run is the one published here, at 61.5%. A second run with the first run's settings was not scored.

### What the data cleaning showed

Adaption's data-quality tool was also run on the training set (quality score 8.0 before, 7.9 after). Checking its output row by row with `scripts/check_cleaned.py`: 1,861 SQL answers were unchanged and 597 were rewritten but returned the same rows, while 1,486 were changed to return different rows and 16 no longer ran (for example, a value translated into Telugu inside the SQL). The questions were unchanged. So training used the original, verified SQL rather than the cleaned version.

## Intended use

Drafting read-only SQL for internal tools and dashboards, so people can ask a database a question in their own language. Always run generated SQL with a read-only database user.

## Limits

- Trained on short WikiSQL- and Spider-style questions over one to three tables. Long, multi-step analytics questions are out of scope.
- Values inside the question (names, numbers) must match how they are stored in the database.
- Translations are machine-made and checked automatically, not fully reviewed by native speakers.
- The stray token after each answer (see above) means the output needs the small clean-up shown in the example.
- Execution accuracy uses small random databases; a wrong query can occasionally return the same rows as the right one.

## Credits

Data: sql-create-context by b-mc2 (CC BY 4.0), built from WikiSQL and Spider. Base model: Qwen3-4B-Base by the Qwen team (Apache 2.0). Translation and training tools: Adaption Labs.
