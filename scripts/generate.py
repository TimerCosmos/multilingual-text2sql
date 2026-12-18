"""Step 3: ask a model to write SQL for every test question (needs a GPU, e.g. Kaggle).

Base model (the "before" number):
  python scripts/generate.py --model Qwen/Qwen2.5-1.5B-Instruct \
      --test data/final/test.jsonl --out results/base_predictions.jsonl

Your trained model (the "after" number). AutoScientist exports adapter weights, so
pass the base model and your Hugging Face repo:
  python scripts/generate.py --model Qwen/Qwen2.5-1.5B-Instruct --adapter YOUR_NAME/YOUR_MODEL \
      --test data/final/test.jsonl --out results/final_predictions.jsonl

If your repo holds full weights instead of an adapter, pass it as --model and leave
out --adapter. The script works out which one it is if you only pass --model.

Both runs use the same prompt (t2sql/prompt.py) and greedy decoding, so the
comparison is fair.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
from t2sql.prompt import build_prompt, extract_sql  # noqa: E402


def load_model(model_id, adapter_id=None, use_chat=True):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    # A repo with adapter_config.json and no full weights is an adapter: find its base.
    if adapter_id is None:
        try:
            from huggingface_hub import list_repo_files
            files = list_repo_files(model_id)
            if "adapter_config.json" in files and not any(f.endswith(".safetensors") and "adapter" not in f for f in files):
                from peft import PeftConfig
                adapter_id, model_id = model_id, PeftConfig.from_pretrained(model_id).base_model_name_or_path
                print(f"{adapter_id} is an adapter; base model is {model_id}")
        except Exception as e:
            print(f"(could not inspect repo files: {e})")

    tok_src = adapter_id if adapter_id else model_id
    try:
        tok = AutoTokenizer.from_pretrained(tok_src)
    except Exception:
        tok = AutoTokenizer.from_pretrained(model_id)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_id, torch_dtype=dtype, device_map="auto")
    if adapter_id:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_id)
        model = model.merge_and_unload()
    model.eval()
    chat = use_chat and getattr(tok, "chat_template", None)
    return tok, model, bool(chat)


def to_input(tok, prompt, chat):
    if chat:
        return tok.apply_chat_template([{"role": "user", "content": prompt}],
                                       tokenize=False, add_generation_prompt=True)
    return prompt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--test", default="data/final/test.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=160)
    ap.add_argument("--limit", type=int, default=0, help="only the first N rows, for a quick try")
    ap.add_argument("--no-chat-template", action="store_true",
                    help="send the raw prompt (use if the model was trained without a chat template)")
    args = ap.parse_args()

    import torch

    with open(args.test, encoding="utf-8") as f:
        rows = [json.loads(l) for l in f if l.strip()]
    if args.limit:
        rows = rows[:args.limit]

    tok, model, chat = load_model(args.model, args.adapter, not args.no_chat_template)
    print(f"Generating {len(rows)} answers (chat template: {chat}) ...")

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as out:
        for i in range(0, len(rows), args.batch_size):
            batch = rows[i:i + args.batch_size]
            texts = [to_input(tok, build_prompt(r["context"], r["question"]), chat) for r in batch]
            enc = tok(texts, return_tensors="pt", padding=True, add_special_tokens=not chat).to(model.device)
            with torch.no_grad():
                gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False,
                                     pad_token_id=tok.pad_token_id)
            new = gen[:, enc["input_ids"].shape[1]:]
            for r, ids in zip(batch, new):
                raw = tok.decode(ids, skip_special_tokens=True)
                out.write(json.dumps({"id": r["id"], "lang": r["lang"], "prediction": extract_sql(raw),
                                      "raw": raw}, ensure_ascii=False) + "\n")
            print(f"  {min(i + args.batch_size, len(rows))}/{len(rows)}")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
