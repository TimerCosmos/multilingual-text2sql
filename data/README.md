# data/

Made by the scripts; nothing here is typed by hand.

- `base/` - the English rows (`prepare_data.py`)
- `for_adaption/` - CSVs to upload to Adaption for translation (`prepare_data.py`)
- `from_adaption/` - put the translated files from Adaption here, named `train_hi.csv`, `train_ta.csv`, `train_te.csv`, `test_hi.csv`, `test_ta.csv`, `test_te.csv`
- `final/` - the merged four-language files (`merge_translations.py`). Upload `train_for_adaption.csv` to Adaption for cleaning and training. `test.jsonl` is never used for training.
