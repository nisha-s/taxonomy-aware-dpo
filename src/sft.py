"""Supervised fine-tuning (SFT) of Qwen2.5-VL-3B-Instruct with LoRA on CUB taxonomic paths.

The model sees: [image] + prompt   ->   it learns to answer:
    "Order: ...; Family: ...; Genus: ...; Species: ..."

Usage (from the repo root, on Colab):
    python src/sft.py --config configs/sft.yaml              # full run, resumes automatically
    python src/sft.py --config configs/sft.yaml --limit 20   # quick test: 20 images, 20 steps

Design choices (see configs/sft.yaml for the values):
  * bf16 base weights + fp32 LoRA adapters (bf16 compute), no quantization.
  * LoRA only on the language model's attention and MLP projections; vision tower and
    projector ("merger") stay frozen. We print every trainable parameter to prove it.
  * Loss only on the answer tokens (+ the <|im_end|> that ends the answer).
  * Checkpoint to Drive every `save_steps` and resume from the newest complete checkpoint.
"""

import argparse
import csv
import datetime
import math
import os
import shutil
import time

import torch
from peft import LoraConfig, get_peft_model
from torch.utils.data import Dataset
from transformers import Trainer, TrainerCallback, TrainingArguments, set_seed

from common import (
    build_messages,
    load_config,
    load_image,
    load_jsonl,
    load_model,
    load_processor,
    write_run_info,
)

IGNORE_INDEX = -100  # label value that PyTorch's cross-entropy (and HF models) skip


# ---------------------------------------------------------------------------
# Data
# ---------------------------------------------------------------------------

class JsonlRows(Dataset):
    """A list of jsonl rows. Images are loaded later, in the collator."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        return self.rows[index]


class SFTCollator:
    """Turns a list of jsonl rows into a model-ready batch with answer-only labels.

    How the label mask is built, per example:
      1. full_text   = chat template of (user: image + prompt, assistant: answer)
         prompt_text = chat template of (user: image + prompt) + "<|im_start|>assistant\\n"
         prompt_text is an exact prefix of full_text, so
         full_text = prompt_text + answer + "<|im_end|>" + "\\n".
      2. Run the processor on full_text + image. This expands the image placeholder into
         the right number of image tokens and pads the batch on the RIGHT.
      3. Tokenize the supervised part (answer + "<|im_end|>") and the trailing "\\n" on
         their own. Because padding is on the right, the real tokens of example i sit at
         positions [0, seq_len), so the supervised tokens are the last tokens before the
         trailing "\\n". We check that those positions really contain the answer tokens.
      4. labels = -100 everywhere except those supervised positions.

    Training on "<|im_end|>" teaches the model to stop after the species name.
    The final "\\n" after <|im_end|> is just template formatting, so it is masked.
    """

    def __init__(self, processor, cub_root):
        self.processor = processor
        self.tokenizer = processor.tokenizer
        self.cub_root = cub_root
        # Right padding is required for the position arithmetic in step 3.
        self.tokenizer.padding_side = "right"
        self.end_of_turn = "<|im_end|>"

    def _split_texts(self, row):
        """Return (full_text, supervised_text, trailing_text) for one row."""
        full_text = self.processor.apply_chat_template(
            build_messages(row["prompt"], row["answer"]),
            tokenize=False,
            add_generation_prompt=False,
        )
        prompt_text = self.processor.apply_chat_template(
            build_messages(row["prompt"]),
            tokenize=False,
            add_generation_prompt=True,  # appends "<|im_start|>assistant\n"
        )
        if not full_text.startswith(prompt_text):
            raise ValueError("Prompt text is not a prefix of the full chat text; template changed?")

        assistant_part = full_text[len(prompt_text):]  # "answer<|im_end|>\n"
        supervised_text = row["answer"] + self.end_of_turn
        if not assistant_part.startswith(supervised_text):
            raise ValueError(f"Unexpected assistant text: {assistant_part!r}")
        trailing_text = assistant_part[len(supervised_text):]  # normally "\n"
        return full_text, supervised_text, trailing_text

    def _token_ids(self, text):
        if text == "":
            return []
        return self.tokenizer(text, add_special_tokens=False)["input_ids"]

    def __call__(self, rows):
        images = []
        full_texts = []
        supervised_ids_list = []
        trailing_ids_list = []
        for row in rows:
            images.append(load_image(self.cub_root, row["image_path"]))
            full_text, supervised_text, trailing_text = self._split_texts(row)
            full_texts.append(full_text)
            supervised_ids_list.append(self._token_ids(supervised_text))
            trailing_ids_list.append(self._token_ids(trailing_text))

        batch = self.processor(
            text=full_texts,
            images=images,
            padding=True,
            return_tensors="pt",
        )
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]

        # Start with everything masked, then un-mask the answer tokens of each example.
        labels = torch.full_like(input_ids, IGNORE_INDEX)
        for i in range(len(rows)):
            seq_len = int(attention_mask[i].sum())  # number of real (non-pad) tokens
            answer_end = seq_len - len(trailing_ids_list[i])
            answer_start = answer_end - len(supervised_ids_list[i])

            # Safety check: the tokens at those positions must be exactly the answer tokens.
            tokens_in_batch = input_ids[i, answer_start:answer_end].tolist()
            if tokens_in_batch != supervised_ids_list[i]:
                raise ValueError(
                    f"Answer tokens not found where expected for image_id={rows[i]['image_id']}. "
                    "Tokenization of the answer differs inside vs. outside the chat."
                )
            labels[i, answer_start:answer_end] = input_ids[i, answer_start:answer_end]

        # The batch also contains pixel_values, image_grid_thw and (in transformers 5.x)
        # mm_token_type_ids; all of them are passed straight to the model.
        batch["labels"] = labels
        return batch


def check_label_masking(collator, row):
    """Decode the un-masked label tokens of one example and confirm it is only the answer."""
    batch = collator([row])
    input_ids = batch["input_ids"][0]
    labels = batch["labels"][0]
    tokenizer = collator.tokenizer

    supervised = labels[labels != IGNORE_INDEX]
    decoded_supervised = tokenizer.decode(supervised, skip_special_tokens=False)
    decoded_masked = tokenizer.decode(input_ids[labels == IGNORE_INDEX], skip_special_tokens=False)
    num_image_tokens = int((input_ids == collator.processor.image_token_id).sum())

    print("=" * 80)
    print("[label check] image_id:", row["image_id"])
    print(f"[label check] total tokens: {len(input_ids)}, image tokens: {num_image_tokens}, "
          f"supervised tokens: {len(supervised)}")
    # Shorten the long run of <|image_pad|> tokens so the masked part stays readable.
    short_masked = decoded_masked.replace("<|image_pad|>" * num_image_tokens,
                                          f"<|image_pad|> x{num_image_tokens}")
    print("[label check] MASKED part (no loss):\n" + short_masked)
    print("[label check] SUPERVISED part (loss):\n" + repr(decoded_supervised))
    print("=" * 80)

    expected = row["answer"] + "<|im_end|>"
    if decoded_supervised != expected:
        raise ValueError(f"Label check failed.\n expected: {expected!r}\n got:      {decoded_supervised!r}")
    print("[label check] OK: only the answer + <|im_end|> is supervised.")


# ---------------------------------------------------------------------------
# Model / LoRA
# ---------------------------------------------------------------------------

def check_trainable_parameters(model, output_dir):
    """Print every trainable parameter name and assert nothing outside language-model LoRA trains."""
    trainable_names = []
    trainable_count = 0
    total_count = 0
    dtypes = set()
    for name, param in model.named_parameters():
        total_count += param.numel()
        if param.requires_grad:
            trainable_names.append(name)
            trainable_count += param.numel()
            dtypes.add(param.dtype)

    print("=" * 80)
    print(f"[trainable] {len(trainable_names)} trainable tensors:")
    for name in trainable_names:
        print("   ", name)
    print(f"[trainable] {trainable_count:,} / {total_count:,} parameters "
          f"({100 * trainable_count / total_count:.3f}%), dtypes: {dtypes}")
    print("=" * 80)

    # Save the list too, so teammates can inspect it later.
    with open(os.path.join(output_dir, "trainable_parameters.txt"), "w") as f:
        f.write("\n".join(trainable_names) + "\n")

    # 1) Nothing in the vision tower or projector ("merger" lives under "visual").
    vision_names = [n for n in trainable_names if "visual" in n or "merger" in n]
    if vision_names:
        raise RuntimeError(f"Vision parameters are trainable: {vision_names[:5]}")
    # 2) Only LoRA weights, and only inside the language model.
    non_lora = [n for n in trainable_names if "lora_" not in n or "language_model" not in n]
    if non_lora:
        raise RuntimeError(f"Unexpected trainable parameters: {non_lora[:5]}")
    # 3) Expect lora_A + lora_B for 7 projections in every decoder layer.
    num_layers = model.config.text_config.num_hidden_layers
    expected = num_layers * 7 * 2
    if len(trainable_names) != expected:
        raise RuntimeError(f"Expected {expected} LoRA tensors ({num_layers} layers x 7 x 2), "
                           f"found {len(trainable_names)}")
    # 4) fp32 LoRA adapters (the frozen base model stays bf16).
    if dtypes != {torch.float32}:
        raise RuntimeError(f"LoRA weights should be fp32, found {dtypes}")
    print("[trainable] OK: only language-model LoRA weights (fp32) are trainable; vision is frozen.")


# ---------------------------------------------------------------------------
# Logging and checkpoint helpers
# ---------------------------------------------------------------------------

class CSVLoggerCallback(TrainerCallback):
    """Append loss, seconds/step and peak GPU memory to a CSV file on Drive.

    One row per logging event. `session` identifies the Colab session, so after a crash +
    resume you can see which rows came from which session (a few steps between the last
    checkpoint and the crash get logged twice; keep the later session's rows).
    """

    COLUMNS = ["session", "time", "step", "epoch", "loss", "eval_loss", "learning_rate",
               "grad_norm", "sec_per_step", "peak_mem_allocated_gb", "peak_mem_reserved_gb"]

    def __init__(self, csv_path):
        self.csv_path = csv_path
        self.session = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        self.step_start_time = None
        self.step_durations = []  # durations of optimizer steps since the last log
        if not os.path.exists(csv_path):
            with open(csv_path, "w", newline="") as f:
                csv.writer(f).writerow(self.COLUMNS)

    # One "step" = one optimizer update = gradient_accumulation_steps micro-batches.
    def on_step_begin(self, args, state, control, **kwargs):
        self.step_start_time = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        torch.cuda.synchronize()  # wait for GPU work so the timing is real
        self.step_durations.append(time.perf_counter() - self.step_start_time)

    def on_log(self, args, state, control, logs=None, **kwargs):
        logs = logs or {}
        if "loss" not in logs and "eval_loss" not in logs:
            return  # e.g. the end-of-training summary

        sec_per_step = ""
        if "loss" in logs and self.step_durations:
            sec_per_step = round(sum(self.step_durations) / len(self.step_durations), 3)
            self.step_durations = []

        row = {
            "session": self.session,
            "time": datetime.datetime.now().isoformat(timespec="seconds"),
            "step": state.global_step,
            "epoch": round(state.epoch, 4) if state.epoch is not None else "",
            "loss": logs.get("loss", ""),
            "eval_loss": logs.get("eval_loss", ""),
            "learning_rate": logs.get("learning_rate", ""),
            "grad_norm": logs.get("grad_norm", ""),
            "sec_per_step": sec_per_step,
            # Peak since the start of this session (not reset), in GB.
            "peak_mem_allocated_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2),
            "peak_mem_reserved_gb": round(torch.cuda.max_memory_reserved() / 1e9, 2),
        }
        with open(self.csv_path, "a", newline="") as f:
            csv.writer(f).writerow([row[c] for c in self.COLUMNS])


def find_resumable_checkpoint(output_dir):
    """Return the newest COMPLETE checkpoint-<step> folder in output_dir, or None.

    The Trainer writes trainer_state.json last when saving a checkpoint, so a folder without it
    was interrupted mid-save (e.g. Colab died) and is skipped.
    """
    if not os.path.isdir(output_dir):
        return None
    steps_and_paths = []
    for name in os.listdir(output_dir):
        path = os.path.join(output_dir, name)
        if name.startswith("checkpoint-") and os.path.isdir(path):
            step_text = name[len("checkpoint-"):]
            if step_text.isdigit():
                steps_and_paths.append((int(step_text), path))
    steps_and_paths.sort(reverse=True)  # newest first

    for step, path in steps_and_paths:
        if os.path.exists(os.path.join(path, "trainer_state.json")):
            return path
        print(f"[resume] skipping incomplete checkpoint {path}")
    return None


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="LoRA SFT for Qwen2.5-VL on CUB taxonomy.")
    parser.add_argument("--config", default="configs/sft.yaml")
    parser.add_argument("--limit", type=int, default=None,
                        help="Quick test: use only the first N train/val rows and "
                             "training.limit_max_steps steps; writes to paths.test_output_dir.")
    return parser.parse_args()


def main():
    args = parse_args()
    config = load_config(args.config)
    paths = config["paths"]
    train_cfg = config["training"]
    lora_cfg = config["lora"]
    is_test_run = args.limit is not None

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU found. In Colab: Runtime > Change runtime type > L4 GPU.")
    print(f"[setup] GPU: {torch.cuda.get_device_name(0)}")

    output_dir = paths["test_output_dir"] if is_test_run else paths["output_dir"]
    os.makedirs(output_dir, exist_ok=True)
    print(f"[setup] output_dir: {output_dir} ({'TEST run' if is_test_run else 'full run'})")

    set_seed(train_cfg["seed"])

    # --- Effective batch size check -------------------------------------------------------
    num_gpus = int(os.environ.get("WORLD_SIZE", "1"))
    per_device = train_cfg["per_device_train_batch_size"]
    grad_accum = train_cfg["gradient_accumulation_steps"]
    effective = per_device * grad_accum * num_gpus
    if effective != train_cfg["effective_batch_size"]:
        raise ValueError(f"per_device ({per_device}) x grad_accum ({grad_accum}) x gpus ({num_gpus}) "
                         f"= {effective}, but effective_batch_size is {train_cfg['effective_batch_size']}")
    print(f"[setup] effective batch = {per_device} x {grad_accum} x {num_gpus} = {effective}")

    # --- Reproducibility record -----------------------------------------------------------
    write_run_info(output_dir, config, extra={"limit": args.limit})
    shutil.copy(args.config, os.path.join(output_dir, "config.yaml"))

    # --- Data ----------------------------------------------------------------------------
    cub_root = paths["cub_root"]
    if not os.path.isdir(cub_root):
        raise FileNotFoundError(f"{cub_root} not found. Extract CUB_200_2011 there first.")
    train_rows = load_jsonl(paths["train_jsonl"], limit=args.limit)
    val_rows = load_jsonl(paths["val_jsonl"], limit=args.limit)
    print(f"[data] train rows: {len(train_rows)}, val rows: {len(val_rows)}")
    first_image = os.path.join(cub_root, train_rows[0]["image_path"])
    if not os.path.exists(first_image):
        raise FileNotFoundError(f"{first_image} not found; is image_path relative to cub_root?")

    # --- Processor and collator; check the label mask before loading the model ----------
    processor = load_processor(config["model_name"], config["processor"]["max_pixels"])
    collator = SFTCollator(processor, cub_root)
    check_label_masking(collator, train_rows[0])

    # --- Model + LoRA ----------------------------------------------------------------------
    model = load_model(config["model_name"], config["attn_implementation"])
    model.config.use_cache = False  # the KV cache is useless during training and conflicts with checkpointing

    # Freeze everything explicitly. get_peft_model also does this, but being explicit makes the
    # intent obvious: vision encoder, projector, embeddings and LM head all stay frozen.
    for param in model.parameters():
        param.requires_grad = False

    # Gradient checkpointing (recompute activations in backward instead of storing them) is
    # enabled by the Trainer via TrainingArguments(gradient_checkpointing=True, use_reentrant=False).
    # enable_input_require_grads() makes the embedding output require grad, so gradients can flow
    # through the checkpointed layers even though the embeddings themselves are frozen.
    model.enable_input_require_grads()

    lora_config = LoraConfig(
        r=lora_cfg["r"],
        lora_alpha=lora_cfg["alpha"],
        lora_dropout=lora_cfg["dropout"],
        target_modules=lora_cfg["target_modules_regex"],  # a string = regex on full module names
        bias="none",
        task_type="CAUSAL_LM",
    )
    # Base weights stay bf16 and compute runs in bf16 (bf16=True in TrainingArguments), but the LoRA
    # adapters are fp32: PEFT's default (autocast_adapter_dtype=True) upcasts them, so small Adam
    # updates are not rounded away as they would be in bf16.
    model = get_peft_model(model, lora_config)
    check_trainable_parameters(model, output_dir)

    # --- Schedule ------------------------------------------------------------------------
    steps_per_epoch = math.ceil(len(train_rows) / effective)
    if is_test_run:
        max_steps = train_cfg["limit_max_steps"]
        total_steps = max_steps
        save_steps = train_cfg["limit_save_steps"]
        eval_steps = train_cfg["limit_save_steps"]
    else:
        max_steps = -1  # -1 means "use num_train_epochs"
        total_steps = steps_per_epoch * train_cfg["num_train_epochs"]
        save_steps = train_cfg["save_steps"]
        eval_steps = train_cfg["eval_steps"]
    warmup_steps = math.ceil(train_cfg["warmup_ratio"] * total_steps)
    print(f"[schedule] ~{steps_per_epoch} steps/epoch, ~{total_steps} total steps, "
          f"{warmup_steps} warmup steps, checkpoint every {save_steps} steps")

    training_args = TrainingArguments(
        output_dir=output_dir,
        seed=train_cfg["seed"],
        num_train_epochs=train_cfg["num_train_epochs"],
        max_steps=max_steps,
        per_device_train_batch_size=per_device,
        per_device_eval_batch_size=train_cfg["per_device_eval_batch_size"],
        gradient_accumulation_steps=grad_accum,
        learning_rate=train_cfg["learning_rate"],
        lr_scheduler_type=train_cfg["lr_scheduler_type"],
        warmup_steps=warmup_steps,
        weight_decay=train_cfg["weight_decay"],
        max_grad_norm=train_cfg["max_grad_norm"],
        bf16=True,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=train_cfg["logging_steps"],
        logging_first_step=True,
        save_strategy="steps",
        save_steps=save_steps,
        save_total_limit=train_cfg["save_total_limit"],
        eval_strategy="steps",
        eval_steps=eval_steps,
        prediction_loss_only=True,       # eval = loss only (no generation) to keep it fast
        remove_unused_columns=False,     # our collator needs the raw jsonl fields
        label_names=["labels"],          # PEFT wrapping hides the forward signature, so say it explicitly
        dataloader_num_workers=train_cfg["dataloader_num_workers"],
        report_to="none",
    )

    csv_path = os.path.join(output_dir, paths["log_csv_name"])
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=JsonlRows(train_rows),
        eval_dataset=JsonlRows(val_rows),
        data_collator=collator,
        processing_class=processor,  # saved into each checkpoint, so merge/eval get the same max_pixels
        callbacks=[CSVLoggerCallback(csv_path)],
    )

    # --- Train (resuming if a previous session died) -------------------------------------
    resume_checkpoint = find_resumable_checkpoint(output_dir)
    if resume_checkpoint is None:
        print("[resume] no checkpoint found, starting from scratch")
    else:
        print(f"[resume] resuming from {resume_checkpoint}")
    trainer.train(resume_from_checkpoint=resume_checkpoint)

    final_dir = os.path.join(output_dir, "final")
    trainer.save_model(final_dir)  # LoRA adapter + processor
    print(f"[done] final adapter saved to {final_dir}")
    print(f"[done] log CSV: {csv_path}")
    print(f"[done] peak GPU memory allocated this session: {torch.cuda.max_memory_allocated() / 1e9:.2f} GB")


if __name__ == "__main__":
    main()
