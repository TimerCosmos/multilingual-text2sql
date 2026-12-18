# Adaption challenge: step-by-step guide

Follow these in order. Each step says where to click and what you should see. The code is already written; you only run it.

**The idea in one line:** you give Adaption 1,000 example questions with their SQL answers, it translates them into Hindi, Tamil and Telugu, cleans them and trains a small model. Then a free Kaggle notebook proves the trained model answers more of 200 held-back questions correctly than the untrained one, in each language.

**The numbers:** 1,000 training and 200 test questions in English. After translation that's up to 4,000 training rows and 800 test rows across the four languages (a few doubtful translations get dropped).

**Deadline:** 19 Dec, 11:59 PM IST. Aim to submit by 9:30 PM.

**Credits:** use only the free Adaption credits. Nothing here costs money.

---

## Tonight (about 1 hour)

### 1. HackCulture
1. Go to the challenge page on HackCulture (https://hackculture.io/hackathons/adaptive-intelligence-challenge) and register.
2. After registering, HackCulture shows a link to sign up for Adaption. Use that link. The rules say this is required.

### 2. Adaption
1. Open Adaption through that link and sign in.
2. Open **Dashboard** and write down your credit balance.
3. Open **Train with AutoScientist** and look at the list of base models. Write down the small ones (about 1B to 3B in size). You'll pick one tomorrow. If it lists Qwen2.5-1.5B-Instruct, that's a good pick: it is small, handles many languages and is licensed for open release.

### 3. Hugging Face
1. Sign up at huggingface.co (free).
2. Click your picture (top right) > **Settings** > **Access Tokens** > **Create new token**.
3. Choose **Write**, name it `adaption`, click **Create token**, and copy it somewhere safe. Adaption's export asks for it tomorrow. Don't share it with anyone.

### 4. Kaggle
1. Sign up at kaggle.com (free).
2. Click your picture > **Settings** > **Phone verification** and verify your number. Without this, notebooks can't use the internet or a GPU.

### 5. GitHub
1. On github.com click **+** (top right) > **New repository**.
2. Name: `multilingual-text2sql`. Choose **Public**. Tick **Add a README file**. Click **Create repository**.
3. Leave it for now. You'll upload the files tomorrow.

### 6. The code on your PC
1. Download `adaption-challenge.zip` from my message and unzip it to `D:\Projects\multilingual-text2sql`.
2. Check Python: open a terminal (Windows key, type `cmd`, Enter) and run `python --version`. Anything 3.9 or newer is fine. If it's missing, install it from python.org and tick **Add Python to PATH**.
3. Run:
   ```
   cd /d D:\Projects\multilingual-text2sql
   python tests\run_tests.py
   ```
   The last line should say **All checks passed**.

---

## Saturday 19 Dec

### 7. Pick the questions (9:00, 5 minutes)
In the same terminal:
```
python scripts\prepare_data.py
```
It downloads the free dataset and creates two files in `data\for_adaption\`:
- `train_to_translate.csv` (1,000 questions)
- `test_to_translate.csv` (200 questions)

Each row has: `id`, `question`, `context` (the tables), `answer` (the SQL) and `keep_terms` (names and numbers that must stay in English).

If the download fails, tell me and I'll give you another way.

### 8. Translate in Adaption (9:15 to 11:00)
1. Open **Expand Your Dataset**.
2. Start with the small file so you see the credit cost: upload `test_to_translate.csv`.
3. Choose **translation**. Translate only the **question** column. Target languages: **Hindi**, **Tamil**, **Telugu**.
4. Keep `id`, `context`, `answer` and `keep_terms` unchanged. The `id` column matters most: the next script uses it to match each translation to its English row.
5. If there's a box for instructions, paste:
   > Translate only the question. Keep every word listed in keep_terms exactly as written in English letters, and keep all numbers as digits. Do not translate table names, column names or SQL.
6. Run it and note how many credits it used. If 200 rows cost a lot, tell me before translating the 1,000 training rows. Two languages instead of three is fine.
7. Do the same for `train_to_translate.csv`.
8. Download each result as CSV and save it in `data\from_adaption\` with these names:
   `test_hi.csv`, `test_ta.csv`, `test_te.csv`, `train_hi.csv`, `train_ta.csv`, `train_te.csv`
   If Adaption gives you one file with all three languages instead, save it as `train_all.csv` / `test_all.csv` and tell me; there's a command for that.

If the screen looks different from these steps, the goal is the same: the question column translated into three languages, with the id column kept.

### 9. Merge and check the translations (11:00, 10 minutes)
```
python scripts\merge_translations.py
```
It prints how many rows it kept per language. It also writes `data\final\translation_review.csv`, listing translations that changed a number or turned a name into Hindi/Tamil/Telugu letters. Those rows are left out of training automatically, so you don't have to fix them.

Then open `translation_review.csv` in Excel, and also read 10 random rows per language in `data\final\test.jsonl` (or ask a friend who reads Tamil or Telugu). Note how many you checked; it goes in the dataset card.

### 10. Clean the training data in Adaption (11:15 to 12:15)
1. Open **Improve Data Quality**.
2. Upload `data\final\train_for_adaption.csv`. **Never upload `test.jsonl` for training or cleaning.** The test must stay unseen.
3. Note the quality score it shows first. Take a screenshot.
4. Find the rules setting (Blueprint) and add these rules:
   - The answer is valid SQLite.
   - The answer is exactly one SELECT statement.
   - The answer uses only tables and columns from the context.
   - The answer never contains INSERT, UPDATE, DELETE, DROP or ALTER.
   - The question keeps the keep_terms values exactly as written.
5. Run the cleaning. Note the new quality score and take a screenshot.
6. Download the cleaned file and keep it in `data\final\` as `train_cleaned.csv`.

### 11. Visualize (12:15, 15 minutes)
Open **Visualize Data** on the cleaned set. Ask two or three questions, for example:
- "How many rows are there per language?"
- "What share of answers use COUNT, MAX, GROUP BY or ORDER BY?"
- "How long are questions in each language?"

Take a screenshot of each chart.

### 12. Put everything on GitHub (12:30, 10 minutes)
1. Open your `multilingual-text2sql` repository on GitHub.
2. Click **Add file** > **Upload files**.
3. Drag in everything inside `D:\Projects\multilingual-text2sql`: the folders `t2sql`, `scripts`, `notebooks`, `cards`, `tests`, `data`, `results`, and the files `README.md`, `requirements.txt`, `SUBMISSION.md`, `STEPS.md`. Yes, include `data\final\test.jsonl`; the notebook needs it.
4. Click **Commit changes**. When GitHub asks whether to replace README.md, say yes.

### 13. Start training in AutoScientist (12:45)
1. Open **Train with AutoScientist**.
2. Data: the cleaned training set from step 10.
3. If it asks which columns are input and output: input = `prompt`, output = `completion`. (If it wants a question and an answer instead: `question` plus `context` in, `answer` out.)
4. Base model: the small model you chose tonight. Write its exact name down; the Kaggle notebook must use the same one.
5. Goal, if it asks: "Generate a single SQLite SELECT query that returns the same rows as the reference answer, for questions in English, Hindi, Tamil and Telugu."
6. Start it and check the credit use every half hour.

### 14. Score the untrained model on Kaggle (while training runs, about 30 minutes)
1. On kaggle.com click **Create** > **New Notebook**.
2. Click **File** > **Import Notebook** and upload `notebooks\kaggle_eval.ipynb`.
3. In the right-hand panel: **Accelerator** = GPU T4 x2, **Internet** = on.
4. In the first code cell, set:
   - `GITHUB_REPO` = your repository's address
   - `BASE_MODEL` = the exact base model from step 13 (for example `Qwen/Qwen2.5-1.5B-Instruct`)
   - leave `MY_MODEL` empty
5. Click **Run All**. It takes about 15 to 30 minutes. At the end you get a table with the base model's score per language. Take a screenshot.

To try it quickly first, set `LIMIT = 20`, run it, then set it back to 0.

### 15. Export the model to Hugging Face (when training ends)
1. In AutoScientist, open the finished run and click the Hugging Face export.
2. Paste the write token from step 3. Name the model `text2sql-indic-1.5b` (or match the size you used).
3. Open the model on huggingface.co and check the files are there (you should see `adapter_config.json`).

### 16. Score your trained model (30 minutes)
1. Back in the Kaggle notebook, set `MY_MODEL` = `your-hf-name/text2sql-indic-1.5b`.
2. Click **Run All** again. The last table shows before and after, per language.
3. Download the `results` folder from the **Output** panel and upload its files to the `results` folder on GitHub.
4. Click **Save Version** > **Save & Run All**, then open the notebook's **Share** settings and make it **Public**.

### 17. Publish the dataset on Hugging Face (20 minutes)
1. On huggingface.co click **New** > **Dataset**. Name: `indic-text2sql-4lang`. Public. License: cc-by-4.0.
2. Click **Files** > **Add file** > **Upload files** and upload `data\final\train.jsonl` and `data\final\test.jsonl`.
3. Open README.md there, click **Edit**, paste the contents of `cards\DATASET_CARD.md`, and fill in the numbers from `data\final\merge_report.json` and `data\base\stats.json`.

### 18. Finish the model card (15 minutes)
On your model's Hugging Face page, edit README.md and paste `cards\MODEL_CARD.md`. Replace the placeholders: base model name, your names, the results table from `results\results_table.md`, and the quality scores from step 10. Do the same in the README on GitHub.

### 19. Publish on Kaggle (30 minutes)
1. **Model:** on kaggle.com go to **Models** > **New Model**. Name it like the Hugging Face one, make it public, and upload the files from your Hugging Face model (download them from its **Files** tab first). Framework: Transformers.
2. **Dataset:** **Datasets** > **New Dataset**, upload `train.jsonl` and `test.jsonl`, make it public, paste the dataset card into the description.

### 20. Check and submit (by 9:30 PM)
1. Open every link in a private browser window (Ctrl+Shift+N) to make sure each one loads while signed out.
2. Open `SUBMISSION.md`, fill in X, Y and N in the idea text.
3. On HackCulture, submit: the idea text, the Hugging Face model link, the Kaggle link and the GitHub link.

The submission can't be changed after you press Submit, so read it once more first.

---

## If something goes wrong

- **Translation costs too many credits:** translate into two languages instead of three, or ask me about `scripts\translate_backup.py`, which translates for free on Kaggle (Adaption's own tool scores better with the judges, so use it if you can).
- **Training is slow or fails by 4 PM:** restart with fewer languages or a smaller model.
- **Nothing has trained by 7 PM:** submit the dataset, the baseline score and an honest note. A late entry scores nothing.
- **A command shows an error:** copy the last few lines into this chat and I'll tell you what to do.
