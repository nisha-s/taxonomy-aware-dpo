"""A8: confusions between close relatives, DPO-taxonomy vs DPO-visual head to head, and example images.

Section 8 of Part A's notebook (data_and_pairs.py), moved here so it reads the repo's test predictions and
scores them with D's code (src/eval/metrics.py), like the results table and src/analysis/tree_distance.py.

Reads {preds_dir}/{tag}__{mode}__{split}.jsonl for every model below that has a file (others are skipped).

Writes (to --out-dir, default results/):
    analysis_A_close_relatives_{split}.csv      per model: errors split by how close the wrong species is
    analysis_A_top_genus_confusions_{split}.csv per model: the 10 most common confusions inside a genus
    analysis_A_head_to_head_{split}.csv         DPO-taxonomy vs DPO-visual, image by image
    figures/A_examples_{split}.{png,pdf}        example images for the poster (needs the CUB images, --cub)
    figures/A_examples_ids_{split}.csv          the image ids in that figure

    python -m src.analysis.close_relatives --config configs/eval.yaml --split test --cub /path/to/CUB_200_2011
"""
import argparse
import collections
import csv
import os
import sys

import numpy as np

SRC_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, SRC_DIR)  # D's eval modules import `common` from src/
from common import SEED, Tree, load_config, load_images, load_taxonomy  # noqa: E402
from eval.metrics import TaxonomyEvaluator, preds_path, score_preds  # noqa: E402

# (tag, mode). Same tags as src/eval/summarize.py
MODELS = [
    ("classifier", "species_only"),
    ("pretrained", "path"),
    ("sft", "path"),
    ("dpo_random", "path"),
    ("dpo_visual", "path"),
    ("dpo_taxonomy", "path"),
]
COMPARE_A, COMPARE_B, MODE = "dpo_taxonomy", "dpo_visual", "path"
BUCKETS = ["correct", "same_genus", "same_family", "same_order", "other_order", "unreadable"]
N_EXAMPLES = 8


def write_csv(rows, path):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def predicted_classes(per_image, evaluator, species2cls):
    """D's per-image results -> {image_id: predicted 0-based class, or None if unreadable / not a CUB species}."""
    out = {}
    for r in per_image:
        sp = evaluator.canonicalize_species((r["parsed"] or {}).get("species"))
        out[r["image_id"]] = species2cls.get(sp) if sp else None
    return out


def bucket(tree, t, p):
    if p is None:
        return "unreadable"
    if p == t:
        return "correct"
    return {3: "same_genus", 2: "same_family", 1: "same_order", 0: "other_order"}[int(tree.depth[t, p])]


def example_figure(cat, true_cls, a, b, tax, images, cub_dir, out_base):
    import matplotlib.pyplot as plt
    from PIL import Image

    # mostly A-wins on relatives, some B-wins, one shared failure
    rng = np.random.default_rng(SEED)
    plan = [("A right, B confused a relative", 4), ("B right, A confused a relative", 2), ("both confused a relative", 2)]
    chosen = []
    for k, n in plan:
        ids = cat[k]
        chosen += [(k, int(i)) for i in rng.choice(ids, min(n, len(ids)), replace=False)] if ids else []
    chosen = chosen[:N_EXAMPLES]
    if not chosen:
        return
    cols = 4
    rows = int(np.ceil(len(chosen) / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.2 * cols, 4.8 * rows))
    for ax in np.ravel(axes):
        ax.axis("off")
    name = lambda p: tax[p]["species"] if p is not None else "(unreadable)"  # noqa: E731
    for ax, (k, i) in zip(np.ravel(axes), chosen):
        t = true_cls[i]
        ax.imshow(Image.open(os.path.join(cub_dir, images[i]["image_path"])).convert("RGB"))
        ax.set_title(f"True: {tax[t]['species']}\n"
                     f"{COMPARE_A.split('_')[1]}: {name(a[i])} {'✓' if a[i] == t else '✗'}\n"
                     f"{COMPARE_B.split('_')[1]}: {name(b[i])} {'✓' if b[i] == t else '✗'}", fontsize=10)
    fig.tight_layout()
    for ext in ["png", "pdf"]:
        fig.savefig(f"{out_base}.{ext}", dpi=300, bbox_inches="tight")
    print(f"[close_relatives] wrote {out_base}.png/.pdf")
    return [{"category": k, "image_id": i, "image_path": images[i]["image_path"]} for k, i in chosen]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="configs/eval.yaml")
    p.add_argument("--split", default="test")
    p.add_argument("--out-dir", default="results")
    p.add_argument("--cub", default=os.environ.get("TADPO_CUB"), help="CUB_200_2011 folder, for the example figure")
    args = p.parse_args()

    config = load_config(args.config)
    evaluator = TaxonomyEvaluator(config["paths"]["taxonomy"])
    tax = load_taxonomy()
    tree = Tree(tax)
    images = load_images()
    species2cls = {e["species"]: e["class_id"] - 1 for e in tax}

    summary, confusions, P = [], [], {}
    true_cls = None
    for tag, mode in MODELS:
        path = preds_path(config["paths"]["preds_dir"], tag, mode, args.split)
        if not os.path.exists(path):
            print(f"[close_relatives] skipping missing file: {path}")
            continue
        _, per_image = score_preds(config, tag, args.split, mode)
        ids = [r["image_id"] for r in per_image]
        if true_cls is None:
            true_cls = {i: images[i]["class_id"] - 1 for i in ids}
        assert set(ids) == set(true_cls), f"{path}: image ids differ from the other files"
        P[(tag, mode)] = preds = predicted_classes(per_image, evaluator, species2cls)

        b = collections.Counter(bucket(tree, true_cls[i], preds[i]) for i in ids)
        n_err = len(ids) - b["correct"]
        row = {"model": tag, "mode": mode, "n": len(ids), "species_acc": round(b["correct"] / len(ids), 4)}
        row |= {f"n_{k}": b[k] for k in BUCKETS}
        row["close_relative_share_of_errors"] = round((b["same_genus"] + b["same_family"]) / n_err, 4) if n_err else 0.0
        summary.append(row)
        genus = collections.Counter((true_cls[i], preds[i]) for i in ids
                                    if bucket(tree, true_cls[i], preds[i]) == "same_genus")
        for (t, q), n in genus.most_common(10):
            confusions.append({"model": tag, "mode": mode, "true": tax[t]["species"], "predicted": tax[q]["species"],
                               "genus": tax[t]["genus"], "count": n})
    if not summary:
        print("[close_relatives] no preds files found in", config["paths"]["preds_dir"])
        return

    os.makedirs(os.path.join(args.out_dir, "figures"), exist_ok=True)
    out = lambda name: os.path.join(args.out_dir, f"{name}_{args.split}")  # noqa: E731
    write_csv(summary, out("analysis_A_close_relatives") + ".csv")
    if confusions:
        write_csv(confusions, out("analysis_A_top_genus_confusions") + ".csv")
    for row in summary:
        print(row)

    # head to head: where do the two DPO variants differ?
    a, b = P.get((COMPARE_A, MODE)), P.get((COMPARE_B, MODE))
    if a is None or b is None:
        print(f"[close_relatives] head-to-head skipped: need {COMPARE_A} and {COMPARE_B} ({MODE})")
        return
    close = lambda x: x in ("same_genus", "same_family")  # noqa: E731
    cat = collections.defaultdict(list)
    for i, t in true_cls.items():
        ba, bb = bucket(tree, t, a[i]), bucket(tree, t, b[i])
        if ba == "correct" and close(bb):
            cat["A right, B confused a relative"].append(i)
        if bb == "correct" and close(ba):
            cat["B right, A confused a relative"].append(i)
        if close(ba) and close(bb):
            cat["both confused a relative"].append(i)
        if ba == "correct" and bb != "correct":
            cat["A right, B wrong (any)"].append(i)
        if bb == "correct" and ba != "correct":
            cat["B right, A wrong (any)"].append(i)
    h2h = [{"category": k.replace("A", COMPARE_A, 1).replace("B", COMPARE_B, 1), "images": len(v)}
           for k, v in cat.items()]
    write_csv(h2h, out("analysis_A_head_to_head") + ".csv")
    for row in h2h:
        print(row)

    if not args.cub or not os.path.isdir(args.cub):
        print("[close_relatives] example figure skipped: pass --cub /path/to/CUB_200_2011")
        return
    ids = example_figure(cat, true_cls, a, b, tax, images, args.cub,
                         os.path.join(args.out_dir, "figures", f"A_examples_{args.split}"))
    if ids:
        write_csv(ids, os.path.join(args.out_dir, "figures", f"A_examples_ids_{args.split}.csv"))


if __name__ == "__main__":
    main()
