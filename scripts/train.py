"""QLoRA fine-tuning of Qwen2-0.5B-Instruct for job-ad extraction (fits a 4 GB GPU).

What it does, in order:
  1. loads the base model in 4-bit NF4 (this is the "Q" in QLoRA: the frozen weights are stored in
     4 bits, so 0.5B parameters take about 0.4 GB instead of 2 GB);
  2. attaches small trainable LoRA matrices to the attention projections (the "LoRA");
  3. trains on data/processed/train.jsonl in Qwen's own chat format, with the loss computed on the
     assistant's JSON only (not on the ad text or the system prompt);
  4. saves the adapter and writes a training log (loss per step, wall time, hardware, versions)
     to eval/train_log.json so every training number quoted in the README traces to a file.

Usage:
    python scripts/train.py
    python scripts/train.py --lora_r 8 --output_dir output/rank8 --log_file eval/train_log_rank8.json
"""

import argparse
import json
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch  # noqa: E402
import transformers  # noqa: E402
from datasets import Dataset, disable_progress_bars  # noqa: E402
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training  # noqa: E402
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig, set_seed  # noqa: E402
from trl import SFTConfig, SFTTrainer  # noqa: E402

from jdx.data import read_jsonl  # noqa: E402
from jdx.prompts import build_messages  # noqa: E402

TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--base_model", default="Qwen/Qwen2-0.5B-Instruct")
    p.add_argument("--train_file", default="data/processed/train.jsonl")
    p.add_argument("--output_dir", default="output/jd-extractor-qwen-0.5b-v3")
    p.add_argument("--log_file", default="eval/train_log.json")
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=8)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--max_seq_len", type=int, default=1536)
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--seed", type=int, default=1212)
    p.add_argument("--max_steps", type=int, default=-1, help="smoke test: stop after N steps")
    return p.parse_args()


def to_prompt_completion(row: dict) -> dict:
    """Same system + user turns the evaluation uses; the completion is the assistant's JSON."""
    return {
        "prompt": build_messages(row["input"]),
        "completion": [{"role": "assistant", "content": row["output"]}],
    }


def hardware_info() -> dict:
    info = {"python": platform.python_version(), "platform": platform.system(),
            "torch": torch.__version__, "transformers": transformers.__version__}
    for mod in ("peft", "trl", "bitsandbytes", "datasets", "accelerate"):
        try:
            info[mod] = __import__(mod).__version__
        except Exception:  # noqa: BLE001
            info[mod] = "unknown"
    if torch.cuda.is_available():
        info["gpu"] = torch.cuda.get_device_name(0)
        info["gpu_memory_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2)
        info["cuda"] = torch.version.cuda
    else:
        info["gpu"] = None
    return info


def main():
    disable_progress_bars()
    args = parse_args()
    set_seed(args.seed)
    hw = hardware_info()
    print(f"[0/5] hardware: {hw}")

    print(f"[1/5] Loading {args.base_model} in 4-bit NF4")
    bnb_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",             # NormalFloat4: 4-bit levels placed for bell-shaped weights
        bnb_4bit_use_double_quant=True,        # also quantise the quantisation constants (~0.4 bit/param)
        bnb_4bit_compute_dtype=torch.float32,  # matmuls run in fp32: slower, but no fp16 overflow on this GPU
    )
    model = AutoModelForCausalLM.from_pretrained(
        args.base_model, quantization_config=bnb_config, device_map={"": 0})
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    model = prepare_model_for_kbit_training(model)  # casts norms to fp32, enables gradient checkpointing

    print(f"[2/5] LoRA r={args.lora_r} alpha={args.lora_alpha} on {TARGET_MODULES}")
    model = get_peft_model(model, LoraConfig(
        r=args.lora_r, lora_alpha=args.lora_alpha, target_modules=TARGET_MODULES,
        lora_dropout=0.05, bias="none", task_type="CAUSAL_LM"))
    trainable, total = model.get_nb_trainable_parameters()
    print(f"   trainable {trainable:,} / {total:,} ({100 * trainable / total:.2f}%)")

    print(f"[3/5] Dataset {args.train_file}")
    rows = read_jsonl(Path(args.train_file))
    dataset = Dataset.from_list([to_prompt_completion(r) for r in rows])
    print(f"   {len(dataset)} training examples")

    cfg = SFTConfig(
        output_dir=args.output_dir,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=5,
        optim="adamw_torch",
        fp16=False, bf16=False,
        logging_steps=1,
        save_strategy="no",
        report_to="none",
        disable_tqdm=True,
        max_length=args.max_seq_len,
        completion_only_loss=True,   # loss on the assistant JSON only
        seed=args.seed, data_seed=args.seed,
    )
    trainer = SFTTrainer(model=model, train_dataset=dataset, args=cfg, processing_class=tokenizer)

    # Truncation would silently cut the JSON off; refuse to train on truncated examples.
    longest = max(len(ids) for ids in trainer.train_dataset["input_ids"])
    print(f"   longest tokenised example: {longest} tokens (limit {args.max_seq_len})")
    assert longest < args.max_seq_len, "raise --max_seq_len: examples would be truncated"

    # Show what the loss covers: it must start at the assistant's "{" and end at <|im_end|>.
    ex = trainer.train_dataset[0]
    masked = [i for i, m in zip(ex["input_ids"], ex["completion_mask"], strict=True) if m]
    n_loss = sum(sum(m) for m in trainer.train_dataset["completion_mask"])
    n_all = sum(len(i) for i in trainer.train_dataset["input_ids"])
    print(f"   loss covers {n_loss:,} of {n_all:,} tokens ({100 * n_loss / n_all:.1f}%)")
    print(f"   first example, loss text starts: {tokenizer.decode(masked[:12])!r} ... "
          f"ends: {tokenizer.decode(masked[-3:])!r}")
    assert tokenizer.decode(masked[:1]).strip().startswith("{"), "loss mask does not start at the JSON"

    print(f"[4/5] Training {args.epochs} epochs")
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    started = datetime.now(timezone.utc).isoformat(timespec="seconds")
    t0 = time.perf_counter()
    trainer.train()
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30 if torch.cuda.is_available() else None
    print(f"   wall time {wall:.1f} s ({wall / 60:.2f} min), peak GPU memory {peak:.2f} GiB")

    print(f"[5/5] Saving adapter to {args.output_dir}")
    model.save_pretrained(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)

    log = {
        "started_utc": started,
        "wall_time_seconds": round(wall, 1),
        "peak_gpu_memory_gib": None if peak is None else round(peak, 2),
        "hardware": hw,
        "args": vars(args),
        "trainable_params": trainable,
        "total_params": total,
        "trainable_percent": round(100 * trainable / total, 4),
        "n_train_examples": len(dataset),
        "longest_example_tokens": longest,
        "optimizer_steps": trainer.state.global_step,
        "log_history": trainer.state.log_history,
    }
    Path(args.log_file).parent.mkdir(parents=True, exist_ok=True)
    Path(args.log_file).write_text(json.dumps(log, indent=2), encoding="utf-8")
    (Path(args.output_dir) / "training_config.json").write_text(
        json.dumps({k: v for k, v in log.items() if k != "log_history"}, indent=2), encoding="utf-8")
    print(f"log written to {args.log_file}")


if __name__ == "__main__":
    main()
