"""Extract the nine fields from one job ad with the fine-tuned adapter.

    python scripts/inference.py --file data/raw/<name>.txt
    python scripts/inference.py --input "paste the ad text here"

Uses the same chat template, system prompt, 4-bit loading and greedy decoding as scripts/evaluate.py,
so what you see here is what was scored.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
from peft import PeftModel  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig  # noqa: E402

from jdx.parsing import parse_lenient  # noqa: E402
from jdx.prompts import build_messages  # noqa: E402


def load_model(base_model: str, adapter: str):
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.float32,
    )
    model = AutoModelForCausalLM.from_pretrained(base_model, quantization_config=bnb, device_map={"": 0})
    model = PeftModel.from_pretrained(model, adapter)
    return model.eval(), AutoTokenizer.from_pretrained(base_model)


def extract(model, tokenizer, jd_text: str, max_new_tokens: int = 1280) -> str:
    text = tokenizer.apply_chat_template(
        build_messages(jd_text), tokenize=False, add_generation_prompt=True)
    enc = tokenizer(text, return_tensors="pt").to(model.device)
    with torch.no_grad():
        out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
    return tokenizer.decode(out[0, enc["input_ids"].shape[1]:], skip_special_tokens=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="Qwen/Qwen2-0.5B-Instruct")
    p.add_argument("--adapter", default="output/jd-extractor-qwen-0.5b-v3")
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", help="ad text")
    src.add_argument("--file", help="path to a text file with the ad")
    args = p.parse_args()

    jd = args.input if args.input else Path(args.file).read_text(encoding="utf-8")
    model, tok = load_model(args.base_model, args.adapter)
    raw = extract(model, tok, jd)
    obj = parse_lenient(raw)
    print(json.dumps(obj, indent=2, ensure_ascii=False) if obj is not None else f"NOT VALID JSON:\n{raw}")


if __name__ == "__main__":
    main()
