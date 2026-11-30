"""Pick the SFT checkpoint with the best VALIDATION species accuracy.

For each checkpoint: merge it with src/merge.py (same code as the real merge), run src/eval/infer.py
on the val split in path mode, score with metrics.py. Prints checkpoint -> val species accuracy and
names the best. Each step runs as a subprocess, so GPU memory is freed between checkpoints.

Already-merged models and finished preds files are reused, so a rerun after a crash continues.

Usage (from the repo root):
    # every checkpoint-* plus final in the sft output_dir
    python src/eval/select_checkpoint.py --config configs/eval.yaml
    python src/eval/select_checkpoint.py --config configs/eval.yaml --checkpoints /vol/ckpt/sft/checkpoint-200 /vol/ckpt/sft/final
    # DPO checkpoints: merged into the SFT model they were trained on, named <run>_<checkpoint>
    python src/eval/select_checkpoint.py --config configs/eval_modal.yaml --base-model /vol/ckpt/sft_merged \
        --checkpoints /vol/ckpt/lrcheck_random_lr5e-6/checkpoint-150 /vol/ckpt/lrcheck_random_lr5e-5/checkpoint-150 \
        --name select_lrcheck
"""

import argparse
import glob
import json
import os
import re
import subprocess
import sys

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO_ROOT = os.path.dirname(SRC_DIR)
sys.path.insert(0, SRC_DIR)
from common import load_config  # noqa: E402
from eval.metrics import load_preds, preds_path, score_preds, split_image_ids  # noqa: E402

SPLIT = "val"
MODE = "path"  # the format SFT trained on


def default_checkpoints(sft_output_dir):
    """checkpoint-<step> folders in step order, then final."""
    found = glob.glob(os.path.join(sft_output_dir, "checkpoint-*"))
    found = [p for p in found if re.fullmatch(r"checkpoint-\d+", os.path.basename(p))]
    found.sort(key=lambda p: int(p.rsplit("-", 1)[1]))
    final = os.path.join(sft_output_dir, "final")
    if os.path.isdir(final):
        found.append(final)
    return found


def resolve_checkpoints(names_or_paths, sft_output_dir):
    """Full checkpoint paths. A bare name ("checkpoint-100", "final") is joined to the sft output_dir;
    anything with a "/" is used as given. Fails before any merging if one has no adapter."""
    resolved = []
    for ckpt in names_or_paths:
        path = ckpt if os.sep in ckpt else os.path.join(sft_output_dir, ckpt)
        if not os.path.exists(os.path.join(path, "adapter_config.json")):
            found = [os.path.basename(p) for p in default_checkpoints(sft_output_dir)]
            raise FileNotFoundError(f"{ckpt!r} -> {path} has no adapter_config.json. "
                                    f"Checkpoints in {sft_output_dir}: {found}")
        resolved.append(path)
    return resolved


def run(cmd):
    print("[select] running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, cwd=REPO_ROOT, check=True)


def main():
    parser = argparse.ArgumentParser(description="Choose the SFT checkpoint by val species accuracy.")
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--checkpoints", nargs="+", default=None,
                        help="checkpoint names (checkpoint-100, final) or dirs "
                             "(default: every checkpoint-* and final in the sft output_dir)")
    parser.add_argument("--backend", default=None, choices=["vllm", "hf"])
    parser.add_argument("--limit", type=int, default=None, help="first N val images only (quick test)")
    parser.add_argument("--base-model", default=None,
                        help="model the checkpoints were trained on, for DPO checkpoints: the merged SFT model "
                             "(default: the base model, i.e. SFT checkpoints)")
    parser.add_argument("--name", default="select_checkpoint", help="name of the summary json in preds_dir")
    args = parser.parse_args()

    config = load_config(args.config)
    paths = config["paths"]
    sft_config = load_config(config["sft_config"])
    sft_output_dir = sft_config["paths"]["output_dir"]
    checkpoints = args.checkpoints or default_checkpoints(sft_output_dir)
    if not checkpoints:
        raise FileNotFoundError(f"No checkpoints found in {sft_output_dir}")
    # merge.py only takes "latest", "final" or a full path, so always pass full paths
    checkpoints = resolve_checkpoints(checkpoints, sft_output_dir)
    print(f"[select] {len(checkpoints)} checkpoints: {checkpoints}")

    expected_rows = len(split_image_ids(paths["splits"], SPLIT, args.limit))
    suffix = f"_limit{args.limit}" if args.limit is not None else ""

    results = []
    for ckpt in checkpoints:
        name = os.path.basename(os.path.normpath(ckpt))
        if args.base_model:  # DPO runs all have a checkpoint-100 etc., so include the run folder
            name = f"{os.path.basename(os.path.dirname(os.path.normpath(ckpt)))}_{name}"
        merged_dir = os.path.join(paths["select_merged_root"], name)
        tag = f"select_{name}"

        # merge.py writes run_info/ only after the weights + processor are saved
        if os.path.isdir(os.path.join(merged_dir, "run_info")):
            print(f"[select] {merged_dir} exists, skipping merge")
        else:
            cmd = [sys.executable, "src/merge.py", "--config", config["sft_config"],
                   "--checkpoint", ckpt, "--output-dir", merged_dir]
            if args.base_model:
                cmd += ["--base-model", args.base_model]
            run(cmd)

        out = preds_path(paths["preds_dir"], tag, MODE, SPLIT, args.limit)
        if os.path.exists(out) and len(load_preds(out)) == expected_rows:
            print(f"[select] {out} exists, skipping inference")
        else:
            cmd = [sys.executable, "src/eval/infer.py", "--config", args.config, "--model-path", merged_dir,
                   "--tag", tag, "--split", SPLIT, "--mode", MODE]
            if args.backend:
                cmd += ["--backend", args.backend]
            if args.limit is not None:
                cmd += ["--limit", str(args.limit)]
            run(cmd)

        summary, _ = score_preds(config, tag, SPLIT, MODE, args.limit)
        results.append({"checkpoint": ckpt, "merged_dir": merged_dir, **summary})
        print(f"[select] {name}: val species accuracy {summary['species_accuracy']:.2f}%")

    # ties go to the earlier checkpoint
    best = max(results, key=lambda r: r["species_accuracy"])

    print("=" * 80)
    print(f"{'checkpoint':<50} {'val species acc':>16} {'full path':>10} {'parse fail':>11}")
    for r in results:
        mark = "  <- best" if r is best else ""
        print(f"{r['checkpoint']:<50} {r['species_accuracy']:>15.2f}% {r['full_path_accuracy']:>9.2f}% "
              f"{r['parse_failures']:>11}{mark}")
    print("=" * 80)
    print(f"[select] best: {best['checkpoint']} ({best['species_accuracy']:.2f}% val species accuracy)")
    print(f"[select] merged model: {best['merged_dir']}")

    out_json = os.path.join(paths["preds_dir"], f"{args.name}{suffix}.json")
    with open(out_json, "w") as f:
        json.dump({"split": SPLIT, "mode": MODE, "limit": args.limit, "best": best, "results": results}, f, indent=2)
    print(f"[select] wrote {out_json}")


if __name__ == "__main__":
    main()
