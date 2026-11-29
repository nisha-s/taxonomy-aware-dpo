"""Merge a LoRA checkpoint from src/sft.py into the base model and save it in bf16.

Steps:
  1. Load the base Qwen2.5-VL-3B-Instruct in bf16 and apply the chosen LoRA checkpoint.
  2. Generate an answer for one validation image with the (unmerged) LoRA model.
  3. Merge LoRA into the base weights, save model + processor to --output-dir
     (default: paths.merged_dir). The adapters were trained in fp32; the merged model is saved in bf16.
  4. Free memory, reload the merged model FROM DISK, and generate for the same image.
     The merged answer should match the unmerged one (tiny bf16 rounding differences can
     occasionally change a token, so a mismatch is reported as a warning, not an error).

Usage (from the repo root):
    # uses merge.checkpoint from config, writes to paths.merged_dir
    python src/merge.py --config configs/sft.yaml
    # newest checkpoint-* folder in paths.output_dir
    python src/merge.py --config configs/sft.yaml --checkpoint latest
    # a specific checkpoint
    python src/merge.py --config configs/sft.yaml --checkpoint /content/drive/MyDrive/tadpo/ckpt/sft/checkpoint-600
    # test merge of a --limit run, written to a separate folder so the real merged model is untouched
    python src/merge.py --config configs/sft.yaml \
        --sft-output-dir /content/drive/MyDrive/tadpo/ckpt/sft_limit_test --checkpoint final \
        --output-dir /content/drive/MyDrive/tadpo/ckpt/sft_merged_limit_test
"""

import argparse
import gc
import os

import torch
from peft import PeftModel

from common import (
    get_max_pixels,
    load_config,
    load_image,
    load_jsonl,
    load_model,
    load_processor,
    generate_answer,
    write_run_info,
)
from sft import find_resumable_checkpoint


def resolve_checkpoint(choice, sft_output_dir):
    """Turn "latest" / "final" / a path into an actual checkpoint folder."""
    if choice == "latest":
        path = find_resumable_checkpoint(sft_output_dir)
        if path is None:
            raise FileNotFoundError(f"No complete checkpoint-* folder in {sft_output_dir}")
    elif choice == "final":
        path = os.path.join(sft_output_dir, "final")
    else:
        path = choice
    if not os.path.exists(os.path.join(path, "adapter_config.json")):
        raise FileNotFoundError(f"{path} does not contain a LoRA adapter (adapter_config.json)")
    return path


def main():
    parser = argparse.ArgumentParser(description="Merge a LoRA checkpoint into Qwen2.5-VL.")
    parser.add_argument("--config", default="configs/sft.yaml")
    parser.add_argument("--checkpoint", default=None,
                        help='"latest", "final" or a checkpoint path (default: merge.checkpoint in config)')
    parser.add_argument("--sft-output-dir", default=None,
                        help='where "latest" / "final" are looked up (default: paths.output_dir in config)')
    parser.add_argument("--output-dir", default=None,
                        help="where the merged model is written (default: paths.merged_dir in config)")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = config["paths"]
    max_pixels = config["processor"]["max_pixels"]
    max_new_tokens = config["merge"]["max_new_tokens"]
    # Command-line values win over the config, so a test merge never overwrites the real one.
    sft_output_dir = args.sft_output_dir or paths["output_dir"]
    merged_dir = args.output_dir or paths["merged_dir"]
    print(f"[merge] looking for checkpoints in: {sft_output_dir}")
    print(f"[merge] merged model will be written to: {merged_dir}")

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU found.")

    checkpoint_choice = args.checkpoint or config["merge"]["checkpoint"]
    checkpoint_path = resolve_checkpoint(checkpoint_choice, sft_output_dir)
    print(f"[merge] LoRA checkpoint: {checkpoint_path}")

    # One validation example to test generation before and after merging.
    example = load_jsonl(paths["val_jsonl"], limit=1)[0]
    image = load_image(paths["cub_root"], example["image_path"])

    # --- 1. Base model + LoRA ---------------------------------------------------------------
    processor = load_processor(config["model_name"], max_pixels)
    base_model = load_model(config["model_name"], config["attn_implementation"]).to("cuda")
    lora_model = PeftModel.from_pretrained(base_model, checkpoint_path)
    lora_model.eval()

    # --- 2. Answer from the unmerged LoRA model ----------------------------------------------
    answer_lora = generate_answer(lora_model, processor, image, example["prompt"], max_new_tokens)

    # --- 3. Merge and save ---------------------------------------------------------------------
    # merge_and_unload() adds (alpha / r) * B @ A into each target weight and removes the LoRA
    # layers, returning a plain Qwen2_5_VLForConditionalGeneration.
    merged_model = lora_model.merge_and_unload()
    leftover_lora = [n for n, _ in merged_model.named_parameters() if "lora_" in n]
    if leftover_lora:
        raise RuntimeError(f"LoRA parameters still present after merge: {leftover_lora[:5]}")
    # The adapters were fp32, but PEFT adds each fp32 LoRA delta into the bf16 base weight in place,
    # so the merged weights are already bf16. This .to() makes the saved dtype explicit anyway.
    merged_model.to(torch.bfloat16)

    os.makedirs(merged_dir, exist_ok=True)
    merged_model.save_pretrained(merged_dir)
    processor.save_pretrained(merged_dir)  # saves max_pixels with the model
    write_run_info(merged_dir, config, extra={"merged_from_checkpoint": checkpoint_path})
    print(f"[merge] saved merged bf16 model to {merged_dir}")

    # Free GPU memory before reloading.
    del merged_model, lora_model, base_model
    gc.collect()
    torch.cuda.empty_cache()

    # --- 4. Reload from disk and generate again ----------------------------------------------
    reloaded_processor = load_processor(merged_dir, max_pixels)  # raises if max_pixels was lost
    reloaded_model = load_model(merged_dir, config["attn_implementation"]).to("cuda")
    reloaded_model.eval()
    param_dtypes = {p.dtype for p in reloaded_model.parameters()}
    print(f"[merge] reloaded model dtypes: {param_dtypes}, "
          f"processor max_pixels: {get_max_pixels(reloaded_processor.image_processor)}")
    # The saved model must be pure bf16 (e.g. no fp32 weights left over from the fp32 adapters).
    non_bf16 = [n for n, p in reloaded_model.named_parameters() if p.dtype != torch.bfloat16]
    if non_bf16:
        raise RuntimeError(f"Merged model should be all bf16, but {len(non_bf16)} parameters are not, "
                           f"e.g. {non_bf16[:5]}")

    answer_merged = generate_answer(reloaded_model, reloaded_processor, image,
                                    example["prompt"], max_new_tokens)

    print("=" * 80)
    print("image_id:        ", example["image_id"])
    print("ground truth:    ", example["answer"])
    print("LoRA (unmerged): ", answer_lora)
    print("merged (reload): ", answer_merged)
    print("=" * 80)
    if answer_merged == answer_lora:
        print("[merge] OK: merged model reproduces the LoRA model's answer.")
    else:
        print("[merge] WARNING: answers differ. Small differences can come from bf16 rounding in the "
              "merge; a completely different / garbled answer means the merge went wrong.")


if __name__ == "__main__":
    main()
