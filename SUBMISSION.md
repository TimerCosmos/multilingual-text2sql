# HackCulture submission

## Idea description (fill in X, Y and N, then paste)

A small open model that turns questions in English, Hindi, Tamil or Telugu into safe, read-only SQLite queries for the tables you give it, so people can ask a database a question in their own language. Few public text-to-SQL datasets cover Indian languages, so I built one: 1,000 training and 200 test questions from sql-create-context, translated into Hindi, Tamil and Telugu with Adaption's Expand while keeping table names, values and SQL in English. Every translation was checked automatically for script, numbers and SQL values, then the training set was cleaned in Adaption with rules for single SELECT statements and schema-only columns, and explored with Visualize. AutoScientist tuned a BASE_MODEL_NAME model on N rows. On 800 held-out questions (the same 200 in each language) it reaches Y% execution accuracy against X% for the untuned base model, with gains in every language.

## Links

| Field | Link |
|---|---|
| Hugging Face (model) | https://huggingface.co/YOUR_HF_NAME/YOUR_MODEL_NAME |
| Hugging Face (dataset) | https://huggingface.co/datasets/YOUR_HF_NAME/indic-text2sql-4lang |
| Kaggle | the model page, or the notebook if the form takes one link |
| GitHub | https://github.com/YOUR_GITHUB_NAME/multilingual-text2sql |

## Before you press Submit

- Open each link in a private browser window (signed out). Each should load.
- The results table in the model card and README shows real numbers, not X and Y.
- The submission can't be changed after it's in.
