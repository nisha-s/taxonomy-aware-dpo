"""Generate master comparison tables, paired bootstrap CIs, and poster figures (Part D).

Usage (from the repo root):
    python src/eval/summarize.py --config configs/eval.yaml --split test --out-dir results
"""

import argparse
import csv
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)
from common import load_config  # noqa: E402
from eval.metrics import paired_bootstrap_ci, preds_path, score_preds  # noqa: E402

DEFAULT_MODELS = [
    ("classifier", "species_only", "Classifier + Lookup"),  # B's baseline (src/classifier.py)
    ("classifier_levels", "path", "Per-level classifiers"),  # one classifier per level (src/level_classifiers.py)
    ("pretrained", "species_only", "Pretrained (Species + Lookup)"),
    ("pretrained", "path", "Pretrained (Unrestricted)"),
    ("sft", "species_only", "SFT (Species + Lookup)"),
    ("sft", "path", "SFT (Unrestricted)"),
    ("dpo_random", "path", "SFT + DPO (Random)"),
    ("dpo_visual", "path", "SFT + DPO (Visual)"),
    ("dpo_taxonomy", "path", "SFT + DPO (Taxonomy-Aware)"),
]

BOOTSTRAP_COMPARISONS = [
    ("dpo_taxonomy", "dpo_visual", "path"),
    ("dpo_taxonomy", "dpo_random", "path"),
    ("dpo_taxonomy", "sft", "path"),
    ("dpo_visual", "sft", "path"),
    ("dpo_random", "sft", "path"),
]


def main():
    parser = argparse.ArgumentParser(description="Summarize all available model predictions and bootstrap CIs.")
    parser.add_argument("--config", default="configs/eval.yaml")
    parser.add_argument("--split", default="test")
    parser.add_argument("--out-dir", default="results")
    args = parser.parse_args()

    config = load_config(args.config)
    preds_dir = config["paths"]["preds_dir"]
    boot_cfg = config["bootstrap"]
    os.makedirs(args.out_dir, exist_ok=True)

    summary_rows = []
    per_image_cache = {}

    for tag, mode, label in DEFAULT_MODELS:
        p_file = preds_path(preds_dir, tag, mode, args.split)
        if not os.path.exists(p_file):
            print(f"[summarize] Skipping missing file: {p_file}")
            continue
        summary, per_img = score_preds(config, tag, args.split, mode)
        per_image_cache[(tag, mode)] = per_img
        summary_rows.append({
            "model_label": label,
            "tag": tag,
            "mode": mode,
            "num_images": summary["num_images"],
            "species_accuracy": round(summary["species_accuracy"], 2),
            "full_path_accuracy": round(summary["full_path_accuracy"], 2),
            "path_validity": round(summary["path_validity"], 2),
            "tree_distance_all": round(summary["tree_distance_all"], 4),
            "tree_distance_errors_only": round(summary["tree_distance_errors_only"], 4),
            "parse_failures": summary["parse_failures"],
        })

    if not summary_rows:
        print("[summarize] No prediction files found in", preds_dir)
        return

    table_csv = os.path.join(args.out_dir, f"master_results_{args.split}.csv")
    with open(table_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)
    print(f"[summarize] Wrote {table_csv}")

    boot_rows = []
    for tag_a, tag_b, mode in BOOTSTRAP_COMPARISONS:
        if (tag_a, mode) not in per_image_cache or (tag_b, mode) not in per_image_cache:
            continue
        for metric_key in ("species_correct", "full_path_correct", "tree_distance"):
            res = paired_bootstrap_ci(
                per_image_cache[(tag_a, mode)],
                per_image_cache[(tag_b, mode)],
                metric_key=metric_key,
                n_resamples=boot_cfg["n_resamples"],
                seed=boot_cfg["seed"],
            )
            boot_rows.append({
                "model_a": tag_a,
                "model_b": tag_b,
                "mode": mode,
                "metric": metric_key,
                **{k: round(v, 4) for k, v in res.items()},
            })

    if boot_rows:
        boot_csv = os.path.join(args.out_dir, f"paired_bootstrap_{args.split}.csv")
        with open(boot_csv, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(boot_rows[0].keys()))
            writer.writeheader()
            writer.writerows(boot_rows)
        print(f"[summarize] Wrote {boot_csv}")

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = [r["model_label"] for r in summary_rows]
    accs = [r["species_accuracy"] for r in summary_rows]
    dists = [r["tree_distance_all"] for r in summary_rows]
    x = np.arange(len(labels))

    ax1.bar(x, accs, color="#2b6cb0")
    ax1.set_ylim(0, max(accs) * 1.12)
    ax1.set_ylabel("Species Accuracy (%)")
    ax1.set_title("Species Accuracy (Higher is Better)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    for idx, val in enumerate(accs):
        ax1.text(idx, val + max(accs) * 0.015, f"{val:.1f}%", ha="center", fontsize=8)

    ax2.bar(x, dists, color="#c53030")
    ax2.set_ylim(0, max(dists) * 1.12)
    ax2.set_ylabel("Mean Tree Distance (0–8)")
    ax2.set_title("Taxonomic Error Severity (Lower is Better)")
    ax2.set_xticks(x)
    ax2.set_xticklabels(labels, rotation=30, ha="right", fontsize=9)
    for idx, val in enumerate(dists):
        ax2.text(idx, val + max(dists) * 0.015, f"{val:.2f}", ha="center", fontsize=8)

    fig.tight_layout()
    fig_path = os.path.join(args.out_dir, f"poster_main_comparison_{args.split}.png")
    fig.savefig(fig_path, dpi=300, bbox_inches="tight")
    print(f"[summarize] Wrote {fig_path}")


if __name__ == "__main__":
    main()
