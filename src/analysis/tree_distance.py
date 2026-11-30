"""B8: how far off are the mistakes? Distant mistakes and tree-distance charts.

Reads every preds/{model}__{mode}__test.jsonl (D's format: {image_id, raw_output, pred, valid}).
The predicted species is matched to a class the same way as Part A's analysis (norm() over species names and
aliases). Tree distance follows the plan: siblings in a genus = 2, same family = 4, same order = 6,
different order = 8, unreadable = 8. The headline metric numbers come from D's results files; these
are for the error breakdown and the chart.

Writes:
    results/analysis_B_tree_distance.csv      per model and mode: errors split by distance, mean distances
    results/analysis_B_distant_mistakes.csv   most common different-order confusions per model and mode
    results/figures/B_tree_distance.{png,pdf} where each model's errors land in the tree (one mode)

    python -m src.analysis.tree_distance [--mode unrestricted]
"""
import argparse
import collections
import csv

import matplotlib.pyplot as plt

from src.common import PREDS, RESULTS, Tree, load_images, load_splits, load_taxonomy, norm, read_jsonl

BUCKETS = [  # (column name, legend label, color: one blue ramp, darker = further off; gray = unreadable)
    ("d2", "Same genus (2)", "#84b9f3"),
    ("d4", "Same family (4)", "#338ced"),
    ("d6", "Same order (6)", "#1b64be"),
    ("d8", "Different order (8)", "#0e3d7e"),
    ("unreadable", "Unreadable (8)", "#9c9c9c"),
]
MODEL_ORDER = ["classifier", "pretrained", "sft", "dpo_random_s42", "dpo_visual_s42", "dpo_taxonomy_s42"]


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def analyse(path, true_cls, name2cls, tree, tax):
    """One preds file -> a summary row and the list of different-order confusions."""
    rows = read_jsonl(path)
    ids = [r["image_id"] for r in rows]
    assert len(ids) == len(set(ids)) and set(ids) == set(true_cls), f"{path.name}: not exactly the test images"

    counts = collections.Counter()
    distances = []
    far = collections.Counter()
    for r in rows:
        t = true_cls[r["image_id"]] - 1
        species = (r.get("pred") or {}).get("species")
        p = name2cls.get(norm(species)) if species else None
        if p is None:
            counts["unreadable"] += 1
            distances.append(8)
            continue
        d = tree.distance(t, p - 1)
        distances.append(d)
        if d > 0:
            counts[f"d{d}"] += 1
        if d == 8:
            far[(tax[t]["species"], tax[p - 1]["species"])] += 1

    errors = [d for d in distances if d > 0]
    summary = {
        "n": len(rows),
        "n_errors": len(errors),
        **{name: counts[name] for name, _, _ in BUCKETS},
        "mean_distance_all": round(sum(distances) / len(distances), 3),
        "mean_distance_errors": round(sum(errors) / len(errors), 3) if errors else 0.0,
    }
    return summary, far


def plot(summaries, mode, out_base):
    rows = [s for s in summaries if s["mode"] == mode and s["n_errors"] > 0]
    rows.sort(key=lambda s: MODEL_ORDER.index(s["model"]) if s["model"] in MODEL_ORDER else len(MODEL_ORDER))
    if not rows:
        print(f"no {mode} predictions to plot")
        return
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
    ax.set_yticks(range(len(rows)), [s["model"] for s in rows])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Share of that model's test errors (%)", color="#666666")
    ax.set_title(f"Where the mistakes land in the tree ({mode} decoding)", loc="left", color="#191919")
    for side in ["top", "right", "left"]:
        ax.spines[side].set_visible(False)
    ax.tick_params(colors="#666666", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c) for _, _, c in BUCKETS]
    ax.legend(handles, [label for _, label, _ in BUCKETS], ncol=len(BUCKETS), loc="upper center",
              bbox_to_anchor=(0.5, -0.15 if len(rows) > 2 else -0.4), frameon=False, fontsize=8)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(f"{out_base}.{ext}", dpi=300, bbox_inches="tight")
    print(f"saved {out_base}.png/.pdf")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mode", default="unrestricted", help="which decoding mode to plot")
    args = p.parse_args()

    tax = load_taxonomy()
    tree = Tree(tax)
    images = load_images()
    true_cls = {i: images[i]["class_id"] for i in load_splits()["test"]}
    name2cls = {norm(n): e["class_id"] for e in tax for n in [e["species"], *e["aliases"]]}

    files = sorted(PREDS.glob("*__test.jsonl"))
    assert files, f"no *__test.jsonl files in {PREDS}"
    summaries, far_rows = [], []
    for f in files:
        model, mode, _ = f.stem.split("__")
        summary, far = analyse(f, true_cls, name2cls, tree, tax)
        summaries.append({"model": model, "mode": mode, **summary})
        for (true_sp, pred_sp), n in far.most_common(10):
            far_rows.append({"model": model, "mode": mode, "true": true_sp, "predicted": pred_sp, "count": n})

    (RESULTS / "figures").mkdir(parents=True, exist_ok=True)
    write_csv(summaries, RESULTS / "analysis_B_tree_distance.csv")
    if far_rows:
        write_csv(far_rows, RESULTS / "analysis_B_distant_mistakes.csv")
    for s in summaries:
        print(s)
    plot(summaries, args.mode, RESULTS / "figures" / "B_tree_distance")


if __name__ == "__main__":
    main()
