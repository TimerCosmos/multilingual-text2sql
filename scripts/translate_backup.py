"""Backup only: translate the questions with an open model if Adaption's translation
can't be used (for example, it runs out of credits). Needs a GPU (Kaggle) and internet.

The judges score your use of Adaption's tools, so use Adaption's translation first.

  python scripts/translate_backup.py --data data

Writes data/from_adaption/{train,test}_{hi,ta,te}.csv in the shape
merge_translations.py expects. Values the SQL needs (names, numbers) are swapped for
placeholders before translating and put back afterwards, so they stay in English.
"""

import argparse
import csv
import json
import os
import re

MODEL = "facebook/nllb-200-distilled-600M"
CODES = {"hi": "hin_Deva", "ta": "tam_Taml", "te": "tel_Telu"}


def protect(question, keep_terms):
    """Replace each keep term with [1], [2] ... so the translator leaves it alone."""
    mapping = {}
    q = question
    for i, term in enumerate(sorted([t for t in keep_terms.split(" | ") if t], key=len, reverse=True), 1):
        ph = f"[{i}]"
        pattern = re.compile(re.escape(term), re.IGNORECASE)
        if pattern.search(q):
            q = pattern.sub(ph, q, count=1)
            mapping[ph] = term
    return q, mapping


def restore(text, mapping):
    for ph, term in mapping.items():
        text = text.replace(ph, term)
    return text


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data")
    ap.add_argument("--batch-size", type=int, default=32)
    args = ap.parse_args()

    import torch
    from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL, src_lang="eng_Latn")
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, torch_dtype=torch.float16).to("cuda")
    out_dir = os.path.join(args.data, "from_adaption")
    os.makedirs(out_dir, exist_ok=True)

    for split in ("train", "test"):
        with open(os.path.join(args.data, "base", f"{split}_en.jsonl"), encoding="utf-8") as f:
            rows = [json.loads(l) for l in f if l.strip()]
        prepared = [protect(r["question"], r.get("keep_terms", "")) for r in rows]
        for lang, code in CODES.items():
            outs = []
            for i in range(0, len(rows), args.batch_size):
                batch = [p[0] for p in prepared[i:i + args.batch_size]]
                enc = tok(batch, return_tensors="pt", padding=True, truncation=True, max_length=256).to("cuda")
                with torch.no_grad():
                    gen = model.generate(**enc, forced_bos_token_id=tok.convert_tokens_to_ids(code),
                                         max_new_tokens=256, num_beams=4)
                outs += tok.batch_decode(gen, skip_special_tokens=True)
            path = os.path.join(out_dir, f"{split}_{lang}.csv")
            with open(path, "w", encoding="utf-8-sig", newline="") as f:
                w = csv.DictWriter(f, fieldnames=["id", "question_translated"])
                w.writeheader()
                for r, (_, mapping), t in zip(rows, prepared, outs):
                    w.writerow({"id": r["id"], "question_translated": restore(t, mapping)})
            print(f"Wrote {path}")


if __name__ == "__main__":
    main()
