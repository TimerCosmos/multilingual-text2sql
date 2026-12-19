# HackCulture submission

## Idea description (paste this)

A small open model that turns questions in English, Hindi, Tamil or Telugu into read-only SQLite queries for the tables you give it, so people can ask a database a question in their own language. Few public text-to-SQL datasets cover Indian languages, so I built one: 1,000 training and 200 test questions from sql-create-context, with the questions translated into Hindi, Tamil and Telugu using Adaption's Expand while tables and SQL stay in English. Every translation was checked automatically for script, numbers and SQL values, leaving 3,960 training rows and 784 test questions (the same 196 in each language). I also ran Adaption's data-quality tool and checked its output row by row: it changed 1,486 SQL answers to return different rows, so I trained on the original, verified SQL. AutoScientist then trained a LoRA adapter on Qwen3-4B-Base. On the held-out test it reaches 42.2% execution accuracy against 36.4% for the untrained base model, with the biggest gains in Hindi (+8.2 points), Telugu (+8.7) and Tamil (+5.1).

<!-- Numbers above are from the rescored second Kaggle run; replace with the final run's table if it differs. -->

## Links

| Field | Link |
|---|---|
| Hugging Face (model) | https://huggingface.co/Yasaswi77/adaption_multilingual_text_to_sql |
| Hugging Face (dataset) | https://huggingface.co/datasets/Yasaswi77/indic-text2sql-4lang |
| Kaggle (notebook) | https://www.kaggle.com/code/yasaswikanchibhotla/multilingual-text-to-sql |
| GitHub | https://github.com/TimerCosmos/multilingual-text2sql |

## Before you press Submit

- Open each link in a private browser window (signed out). Each should load. The Kaggle notebook must be set to Public.
- The results table in the model card and README shows the final numbers.
- The submission can't be changed after it's in.
