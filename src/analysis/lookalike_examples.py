"""Poster figure: unseen test birds that SFT-b100 mixed mistook for a seen look-alike and DPO-visual got right.

Top row: the test photo (an unseen species). Bottom row: a training photo of the seen species SFT answered.
The 5 most frequent (true species, SFT answer) pairs among those fixes, one photo each (lowest image id).

    python src/analysis/lookalike_examples.py --cub /path/to/CUB_200_2011
"""
import argparse
import json
import os
import sys
from collections import Counter
from string import capwords

import matplotlib
import matplotlib.pyplot as plt
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import DATA, load_images, load_taxonomy, read_jsonl  # noqa: E402

matplotlib.use("Agg")
PREDS = "smoke_tests/b100"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--cub", required=True, help="CUB_200_2011 folder (holds images/)")
    p.add_argument("--out", default="results/poster/lookalike_examples.jpg")
    args = p.parse_args()

    images, tax = load_images(), load_taxonomy()
    classes = json.load(open(DATA / "b100" / "classes.json"))
    unseen, train = set(classes["unseen"]), json.load(open(DATA / "b100" / "splits.json"))["train"]
    class_of = {t["species"].lower(): c + 1 for c, t in enumerate(tax)}
    sft = {r["image_id"]: r for r in read_jsonl(f"{PREDS}/sft_b100_mixed__mcq_path__test.jsonl")}
    dpo = {r["image_id"]: r for r in read_jsonl(f"{PREDS}/dpo_visual_b100__mcq_path__test.jsonl")}
    right = lambda r: all((p or "").lower() == t.lower() for p, t in zip(r["pred"], r["truth"]))  # noqa: E731
    said = lambda i: (sft[i]["pred"][3] or "").lower()  # noqa: E731

    fixed = [i for i in sorted(sft) if images[i]["class_id"] in unseen and right(dpo[i]) and not right(sft[i])
             and class_of.get(said(i)) and class_of[said(i)] not in unseen]
    pairs, used = [], set()
    for (truth, answer), n in Counter((sft[i]["truth"][3].lower(), said(i)) for i in fixed).most_common():
        if truth not in used:
            pairs.append((truth, answer))
            used.add(truth)
        if len(pairs) == 5:
            break

    fig, ax = plt.subplots(2, 5, figsize=(17, 7.8))
    for j, (truth, answer) in enumerate(pairs):
        test_id = next(i for i in fixed if sft[i]["truth"][3].lower() == truth and said(i) == answer)
        train_id = next(i for i in train if images[i]["class_id"] == class_of[answer])
        panels = [(test_id, f"Unseen: {capwords(truth)}\nSFT said: {capwords(answer)}  ✗\n"
                            f"SFT + DPO: {capwords(truth)}  ✓", "black"),
                  (train_id, f"Trained on (seen):\n{capwords(answer)}", "dimgray")]
        for row, (i, title, color) in enumerate(panels):
            img = Image.open(os.path.join(args.cub, images[i]["image_path"])).convert("RGB")
            img.thumbnail((400, 400))
            ax[row, j].imshow(img)
            ax[row, j].set_xticks([])
            ax[row, j].set_yticks([])
            ax[row, j].set_title(title, fontsize=11, color=color, loc="left")
    fig.suptitle("SFT mistook these unseen birds for a look-alike species it was trained on; DPO-visual fixed them\n"
                 "(top: test photo, never trained on; bottom: a training photo of the species SFT answered)",
                 fontsize=12, x=0.01, ha="left")
    plt.tight_layout()
    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    plt.savefig(args.out, dpi=150, pil_kwargs={"quality": 88})
    print(f"wrote {args.out}: {pairs}")


if __name__ == "__main__":
    main()
