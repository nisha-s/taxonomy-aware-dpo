"""Generate predictions for one split with a MERGED model (src/merge.py output).

Writes {preds_dir}/{tag}__{mode}__{split}.jsonl, one {"image_id", "raw_output"} per line, in
splits.json order.

Backends:
  vllm  (default) loads the merged full model, no LoRA in vLLM.
  hf    transformers generate(), left padding. Slower; use it if vLLM misbehaves.

Usage (from the repo root):
    python src/eval/infer.py --config configs/eval.yaml
    python src/eval/infer.py --config configs/eval.yaml --split val --mode species_only --limit 20
    python src/eval/infer.py --config configs/eval.yaml --backend hf --model-path /vol/ckpt/sft_merged --tag sft
"""

import argparse
import csv
import json
import os
import sys

# before vllm is imported: its engine subprocess can't re-init cuda after a fork.
# modal's eval image sets this too
os.environ.setdefault("VLLM_WORKER_MULTIPROC_METHOD", "spawn")

import torch  # noqa: E402

# src/ on the path so `common` and `eval.metrics` import when this runs as src/eval/infer.py
SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)
from common import (  # noqa: E402
    PATH_PROMPT,
    SPECIES_PROMPT,
    build_messages,
    get_torch_dtype,
    load_config,
    load_image,
    load_model,
    load_processor,
    write_run_info,
)
from eval.metrics import preds_path, split_image_ids  # noqa: E402

PROMPTS = {"path": PATH_PROMPT, "species_only": SPECIES_PROMPT}


def load_image_paths(images_csv):
    with open(images_csv) as f:
        return {int(row["image_id"]): row["image_path"] for row in csv.DictReader(f)}


def batches(items, size):
    for i in range(0, len(items), size):
        yield items[i:i + size]


def count_image_tokens(processor, token_ids):
    image_pad_id = processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")
    return sum(1 for t in token_ids if t == image_pad_id)


def run_vllm(model_path, processor, prompt_text, image_ids, image_paths, cub_root, infer_cfg, precision, max_pixels):
    from vllm import LLM, SamplingParams  # only in the eval image

    vllm_cfg = infer_cfg["vllm"]
    llm = LLM(
        model=model_path,
        dtype=str(get_torch_dtype(precision)).replace("torch.", ""),  # "bfloat16"
        seed=infer_cfg["seed"],
        max_model_len=vllm_cfg["max_model_len"],
        gpu_memory_utilization=vllm_cfg["gpu_memory_utilization"],
        limit_mm_per_prompt={"image": 1},
        mm_processor_kwargs={"max_pixels": max_pixels},
    )
    # temperature 0 = greedy
    sampling = SamplingParams(temperature=0.0, max_tokens=infer_cfg["max_new_tokens"])

    outputs = []
    checked = False
    for batch_ids in batches(image_ids, infer_cfg["batch_size"]):
        images = [load_image(cub_root, image_paths[i]) for i in batch_ids]
        requests = [{"prompt": prompt_text, "multi_modal_data": {"image": img}} for img in images]
        results = llm.generate(requests, sampling, use_tqdm=False)

        if not checked:
            # vllm runs its own image preprocessing; make sure it sees the same max_pixels as training
            hf_ids = processor(text=[prompt_text], images=[images[0]], return_tensors="pt")["input_ids"][0].tolist()
            n_hf = count_image_tokens(processor, hf_ids)
            n_vllm = count_image_tokens(processor, results[0].prompt_token_ids)
            print(f"[infer] image tokens for image {batch_ids[0]}: hf {n_hf}, vllm {n_vllm}")
            if n_hf != n_vllm:
                raise RuntimeError(f"vLLM image token count {n_vllm} != transformers {n_hf}: max_pixels "
                                   "differs between vLLM and training. Use --backend hf or fix mm_processor_kwargs.")
            checked = True

        outputs += [r.outputs[0].text.strip() for r in results]
        print(f"[infer] {len(outputs)}/{len(image_ids)}")
    return outputs


@torch.no_grad()
def run_hf(model_path, processor, prompt_text, image_ids, image_paths, cub_root, infer_cfg, precision, attn):
    model = load_model(model_path, attn, precision).to("cuda").eval()
    # decoder-only batching: pad on the left so every row's new tokens start at the same position
    processor.tokenizer.padding_side = "left"

    outputs = []
    for batch_ids in batches(image_ids, infer_cfg["batch_size"]):
        images = [load_image(cub_root, image_paths[i]) for i in batch_ids]
        inputs = processor(text=[prompt_text] * len(images), images=images, padding=True,
                           return_tensors="pt").to(model.device)
        generated = model.generate(**inputs, do_sample=False, max_new_tokens=infer_cfg["max_new_tokens"])
        new_tokens = generated[:, inputs["input_ids"].shape[1]:]
        outputs += [t.strip() for t in processor.batch_decode(new_tokens, skip_special_tokens=True)]
        print(f"[infer] {len(outputs)}/{len(image_ids)}")
    return outputs


def main():
    parser = argparse.ArgumentParser(description="Run inference on one split with a merged model.")
    parser.add_argument("--config", default="configs/eval.yaml")
    # these override infer.* / paths.model_path in the config
    parser.add_argument("--model-path", default=None)
    parser.add_argument("--tag", default=None)
    parser.add_argument("--split", default=None, choices=["train", "val", "test"])
    parser.add_argument("--mode", default=None, choices=list(PROMPTS))
    parser.add_argument("--backend", default=None, choices=["vllm", "hf"])
    parser.add_argument("--limit", type=int, default=None, help="first N images of the split only")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = config["paths"]
    infer_cfg = config["infer"]
    # precision, attention and max_pixels come from the sft config so eval can't drift from training
    sft_config = load_config(config["sft_config"])
    precision = sft_config["precision"]
    max_pixels = sft_config["processor"]["max_pixels"]

    model_path = args.model_path or paths["model_path"]
    tag = args.tag or infer_cfg["tag"]
    split = args.split or infer_cfg["split"]
    mode = args.mode or infer_cfg["mode"]
    backend = args.backend or infer_cfg["backend"]
    print(f"[infer] model {model_path}, tag {tag}, split {split}, mode {mode}, backend {backend}, "
          f"precision {precision}, limit {args.limit}")

    if not torch.cuda.is_available():
        raise RuntimeError("No GPU found.")

    image_ids = split_image_ids(paths["splits"], split, args.limit)
    image_paths = load_image_paths(paths["images_csv"])

    processor = load_processor(model_path, max_pixels)
    # one prompt for every image: the image placeholder comes before the text (build_messages)
    prompt_text = processor.apply_chat_template(build_messages(PROMPTS[mode]), tokenize=False,
                                                add_generation_prompt=True)

    if backend == "vllm":
        outputs = run_vllm(model_path, processor, prompt_text, image_ids, image_paths, paths["cub_root"],
                           infer_cfg, precision, max_pixels)
    else:
        outputs = run_hf(model_path, processor, prompt_text, image_ids, image_paths, paths["cub_root"],
                         infer_cfg, precision, sft_config["attn_implementation"])
    assert len(outputs) == len(image_ids)

    out_path = preds_path(paths["preds_dir"], tag, mode, split, args.limit)
    os.makedirs(paths["preds_dir"], exist_ok=True)
    # write to .partial and rename, so a crash never leaves a short preds file that looks complete
    with open(out_path + ".partial", "w") as f:
        for image_id, text in zip(image_ids, outputs):
            f.write(json.dumps({"image_id": image_id, "raw_output": text}) + "\n")
    os.replace(out_path + ".partial", out_path)
    write_run_info(paths["preds_dir"], config, extra={
        "preds_file": out_path, "model_path": model_path, "backend": backend, "limit": args.limit,
        "sft_config": sft_config,
    })
    print(f"[infer] wrote {len(outputs)} rows to {out_path}")
    print(f"[infer] first output: {outputs[0]!r}")


if __name__ == "__main__":
    main()
