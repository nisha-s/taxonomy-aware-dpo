"""B5: the ONE DPO script everyone uses (plan section 11). Only --variant changes between the three real runs.

- Starts from C's merged SFT model and adds a NEW LoRA with the same settings as SFT (the `lora` block of
  configs/sft.yaml: r=16, alpha=32, language model only). The vision encoder and projector stay frozen.
- Reference model = the same model with the LoRA turned off, i.e. the SFT model. TRL does this
  automatically when we pass a peft_config and no ref_model.
- bf16, beta=0.1, 1 epoch, effective batch 16, gradient checkpointing.
- Saves a checkpoint (the LoRA adapter + optimizer state) every 100 steps and at the end. Starting the
  same command again resumes from the last checkpoint.
- Writes every logged step (loss, reward accuracy, ...) to <out>/log.jsonl so teammates can watch progress.

Real runs, with the LR picked in the LR check (on Modal: modal run modal_app.py::dpo, see README):
    python -m src.train.dpo --variant visual --lr 5e-6

LR check (DPO-random only, about 150 steps per LR):
    python -m src.train.dpo --variant random --lr 5e-6 --max_steps 150 --name lrcheck_random_lr5e-6
    python -m src.train.dpo --variant random --lr 5e-5 --max_steps 150 --name lrcheck_random_lr5e-5

Smoke test on the base model (before the SFT model exists):
    python -m src.train.dpo --variant random --lr 5e-6 --max_steps 5 --model Qwen/Qwen2.5-VL-3B-Instruct \
        --name smoke_test
"""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from datasets import Dataset, Image, List
from peft import LoraConfig
from transformers import Qwen2_5_VLForConditionalGeneration, TrainerCallback
from trl import DPOConfig, DPOTrainer

from src.common import (
    CKPT,
    CUB_DIR,
    LORA,
    MAX_PIXELS,
    MODEL_ID,
    PAIRS,
    SEED,
    load_processor,
    read_json,
    read_jsonl,
    write_json,
)

EFFECTIVE_BATCH = 16


def check_inputs(args, pairs_file):
    """Fail in seconds, before any GPU time is spent, if an input is missing or not the frozen version."""
    assert args.model == MODEL_ID or (Path(args.model) / "config.json").exists(), f"model not found: {args.model}"
    assert pairs_file.exists(), f"pair file not found: {pairs_file}"
    rows = read_jsonl(pairs_file)
    assert rows and len(rows) % 2 == 0, f"{pairs_file} should have 2 pairs per image, has {len(rows)} rows"
    missing = [r["image_path"] for r in rows if not (CUB_DIR / r["image_path"]).exists()]
    assert not missing, f"{len(missing)} images missing under {CUB_DIR}, e.g. {missing[0]}"

    manifest = pairs_file.parent / "MANIFEST.json"  # written by A when the pair files are frozen
    if manifest.exists():
        expected = read_json(manifest)["sha256"][f"pairs/{pairs_file.name}"]
        assert hashlib.sha256(pairs_file.read_bytes()).hexdigest() == expected, f"{pairs_file} differs from MANIFEST"
        print("pair file matches the frozen MANIFEST.json")
    else:
        print("note: no MANIFEST.json next to the pair file (fine for tests; real runs should use frozen pairs)")
    return rows


def check_same_settings(args, out):
    """A resumed run must use exactly the settings it started with (e.g. not a different LR by mistake)."""
    settings = {k: v for k, v in vars(args).items() if k != "name"}
    saved = out / "run_args.json"
    if saved.exists():
        assert read_json(saved) == settings, f"{out} was started with {read_json(saved)}, now {settings}"
    else:
        write_json(settings, saved)


def last_complete_checkpoint(out):
    """Newest checkpoint that was fully written. trainer_state.json is the last file the Trainer saves, so a
    checkpoint without it was cut off (e.g. the job was killed while saving) and is skipped."""
    done = [c for c in out.glob("checkpoint-*") if (c / "trainer_state.json").exists()]
    return str(max(done, key=lambda c: int(c.name.split("-")[1]))) if done else None


def build_dataset(rows):
    """Pair file rows -> the conversational format TRL expects. Images are decoded lazily, one batch at a time.
    TRL puts the image before the prompt text in the user turn (same as a standard Qwen2.5-VL chat)."""
    ds = Dataset.from_dict({
        "images": [[str(CUB_DIR / r["image_path"])] for r in rows],
        "prompt": [[{"role": "user", "content": r["prompt"]}] for r in rows],
        "chosen": [[{"role": "assistant", "content": r["chosen"]}] for r in rows],
        "rejected": [[{"role": "assistant", "content": r["rejected"]}] for r in rows],
    })
    return ds.cast_column("images", List(Image()))


class LogToFile(TrainerCallback):
    def __init__(self, path):
        self.path = path

    def on_log(self, args, state, control, logs=None, **kwargs):
        with open(self.path, "a") as f:
            f.write(json.dumps({"step": state.global_step, **logs}) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--variant", required=True, choices=["random", "visual", "taxonomy"])
    p.add_argument("--lr", type=float, required=True)
    p.add_argument("--seed", type=int, default=SEED)
    p.add_argument("--max_steps", type=int, default=-1, help="-1 = one full epoch")
    p.add_argument("--batch_size", type=int, default=2, help="per-device; grad accumulation makes it up to 16")
    p.add_argument("--model", default=str(CKPT / "sft_merged"))
    p.add_argument("--pairs_dir", default=str(PAIRS))
    p.add_argument("--name", default=None, help="output folder under ckpt/ (default dpo_{variant}_s{seed})")
    args = p.parse_args()
    assert EFFECTIVE_BATCH % args.batch_size == 0

    out = CKPT / (args.name or f"dpo_{args.variant}_s{args.seed}")
    out.mkdir(parents=True, exist_ok=True)
    pairs_file = Path(args.pairs_dir) / f"{args.variant}.jsonl"
    print(f"model: {args.model}\npairs: {pairs_file}\noutput: {out}")
    rows = check_inputs(args, pairs_file)
    check_same_settings(args, out)
    last = last_complete_checkpoint(out)
    if last:
        state = read_json(Path(last) / "trainer_state.json")
        if state["global_step"] >= state["max_steps"]:  # resuming a finished run would train an extra step
            print(f"already finished at step {state['global_step']} ({last}); nothing to do")
            return

    on_gpu = torch.cuda.is_available()  # bf16 on the L4; fp32 only for CPU/Mac smoke tests
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model, dtype=torch.bfloat16 if on_gpu else torch.float32
    )
    peft_config = LoraConfig(
        r=LORA["r"], lora_alpha=LORA["alpha"], lora_dropout=LORA["dropout"],
        target_modules=LORA["target_modules_regex"], task_type="CAUSAL_LM"
    )
    config = DPOConfig(
        output_dir=str(out),
        seed=args.seed,
        learning_rate=args.lr,
        num_train_epochs=1,
        max_steps=args.max_steps,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=EFFECTIVE_BATCH // args.batch_size,
        warmup_steps=0.1,  # < 1 means a fraction of all steps
        beta=0.1,
        max_length=None,  # never truncate: that could cut image tokens
        bf16=on_gpu,
        activation_checkpointing=True,
        logging_steps=10,
        save_strategy="steps",
        save_steps=100,
        report_to="none",
    )
    trainer = DPOTrainer(
        model=model,
        ref_model=None,
        args=config,
        train_dataset=build_dataset(rows),
        processing_class=load_processor(MODEL_ID, MAX_PIXELS),
        peft_config=peft_config,
        callbacks=[LogToFile(out / "log.jsonl")],
    )
    trainer.model.print_trainable_parameters()

    if last:
        print("resuming from", last)
    trainer.train(resume_from_checkpoint=last)
    if on_gpu:
        print(f"peak GPU memory: {torch.cuda.max_memory_allocated() / 1e9:.1f} GB")
    print("done. checkpoints in", out)


if __name__ == "__main__":
    main()
