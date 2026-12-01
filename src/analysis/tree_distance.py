"""How far off are the mistakes? Tree-distance chart and the most common distant mistakes.

Every preds file is scored with D's score_preds (src/eval/metrics.py), the same code as the results table
(src/eval/summarize.py), so parsing, species matching and tree distances are identical. Tree distance:
siblings in a genus = 2, same family = 4, same order = 6, different order = 8; an answer that can't be parsed
or names a species that isn't in the taxonomy also counts as 8 (shown separately here as "unreadable").

Reads {preds_dir}/{tag}__{mode}__{split}.jsonl for every model below that has a file (others are skipped).

Writes (to --out-dir, default results/):
    analysis_B_tree_distance_{split}.csv      per model: errors split by distance, mean distances
    analysis_B_distant_mistakes_{split}.csv   per model: the 10 most common different-order confusions
    B_tree_distance_{split}.{png,pdf}         where each model's errors land in the tree

    python src/analysis/tree_distance.py --config configs/eval.yaml --split test
"""
import argparse
import collections
import csv
import os
import sys

import matplotlib.pyplot as plt

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)  # D's eval modules import `common` from src/
from common import load_config  # noqa: E402
from eval.metrics import TaxonomyEvaluator, preds_path, score_preds  # noqa: E402

# (tag, mode, label). Same tags and labels as src/eval/summarize.py
MODELS = [
    ("classifier", "species_only", "Classifier + Lookup"),
    ("classifier_levels", "path", "Per-level classifiers"),
    ("pretrained", "path", "Pretrained (Unrestricted)"),
    ("sft", "path", "SFT (Unrestricted)"),
    ("dpo_random", "path", "SFT + DPO (Random)"),
    ("dpo_visual", "path", "SFT + DPO (Visual)"),
    ("dpo_taxonomy", "path", "SFT + DPO (Taxonomy-Aware)"),
]
BUCKETS = [  # (column name, legend label, color: one blue ramp, darker = further off; gray = unreadable)
    ("d2", "Same genus (2)", "#84b9f3"),
    ("d4", "Same family (4)", "#338ced"),
    ("d6", "Same order (6)", "#1b64be"),
    ("d8", "Different order (8)", "#0e3d7e"),
    ("unreadable", "Unreadable / not a species (8)", "#9c9c9c"),
]


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyse(per_image, evaluator):
    """D's per-image results for one model -> a summary row and a counter of different-order confusions."""
    counts = collections.Counter()
    far = collections.Counter()
    for r in per_image:
        if r["species_correct"]:
            continue
        predicted = evaluator.canonicalize_species((r["parsed"] or {}).get("species"))
        if predicted is None:  # parse failure, or a species name that isn't in the taxonomy
            counts["unreadable"] += 1
            continue
        counts[f"d{r['tree_distance']}"] += 1
        if r["tree_distance"] == 8:
            far[(r["true_species"], predicted)] += 1

    distances = [r["tree_distance"] for r in per_image]
    errors = [r["tree_distance"] for r in per_image if not r["species_correct"]]
    summary = {
        "n": len(per_image),
        "n_errors": len(errors),
        **{name: counts[name] for name, _, _ in BUCKETS},
        "mean_distance_all": round(sum(distances) / len(distances), 4),
        "mean_distance_errors": round(sum(errors) / len(errors), 4) if errors else 0.0,
    }
    return summary, far


def plot(summaries, split, out_base):
    rows = [s for s in summaries if s["n_errors"] > 0]
    fig, ax = plt.subplots(figsize=(8, 0.6 * len(rows) + 1.6))
    for y, s in enumerate(rows):
        left = 0.0
        for name, _, color in BUCKETS:
            share = 100 * s[name] / s["n_errors"]
            ax.barh(y, share, left=left, color=color, edgecolor="white", linewidth=2, height=0.6)
            if share >= 8:
                text_color = "#191919" if color == "#84b9f3" else "white"
                ax.text(left + share / 2, y, f"{share:.0f}%", ha="center", va="center", fontsize=9, color=text_color)
            left += share
    ax.set_yticks(range(len(rows)), [s["label"] for s in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel(f"Share of that model's {split} errors (%)", color="#666666")
    ax.set_title("Where the mistakes land in the tree", loc="left", color="#191919")
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in BUCKETS]
    ax.legend(handles, [label for _, label, _ in BUCKETS], ncol=3, loc="upper center",
              bbox_to_anchor=(0.5, -0.15 if len(rows) > 2 else -0.4), frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(f"{out_base}.{ext}", dpi=300, bbox_inches="tight")
    print(f"[tree_distance] wrote {out_base}.png/.pdf")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--split", default="test")
    p.add_argument("--out-dir", default="results")
    args = p.parse_args()

    config = load_config(args.config)
    evaluator = TaxonomyEvaluator(config["paths"]["taxonomy"])
    summaries, far_rows = [], []
    for tag, mode, label in MODELS:
        path = preds_path(config["paths"]["preds_dir"], tag, mode, args.split)
        if not os.path.exists(path):
            print(f"[tree_distance] skipping missing file: {path}")
            continue
        _, per_image = score_preds(config, tag, args.split, mode)
        summary, far = analyse(per_image, evaluator)
        summaries.append({"label": label, "tag": tag, "mode": mode, **summary})
        for (true_sp, pred_sp), n in far.most_common(10):
            far_rows.append({"label": label, "tag": tag, "mode": mode, "true": true_sp, "predicted": pred_sp, "count": n})
    if not summaries:
        print("[tree_distance] no preds files found in", config["paths"]["preds_dir"])
        return

    os.makedirs(args.out_dir, exist_ok=True)
    out = os.path.join(args.out_dir, f"analysis_B_tree_distance_{args.split}.csv")
    write_csv(summaries, out)
    print(f"[tree_distance] wrote {out}")
    if far_rows:
        out = os.path.join(args.out_dir, f"analysis_B_distant_mistakes_{args.split}.csv")
        write_csv(far_rows, out)
        print(f"[tree_distance] wrote {out}")
    for s in summaries:
        print(s)
    plot(summaries, args.split, os.path.join(args.out_dir, f"B_tree_distance_{args.split}"))


if __name__ == "__main__":
    main()
