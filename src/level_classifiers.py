"""Per-level classifiers: the simple-classifier bar for the whole path, scored exactly like the language model.

One logistic regression per level (order, family, genus, species) on the frozen vision features
(src/features.py), C picked on val per level, same recipe as src/classifier.py. Each level is predicted on its
own, so the 4 answers can disagree: path validity and full-path accuracy are real tests here (unlike
"Classifier + Lookup", which predicts the species and looks the path up).

Writes, for the full setup (all 200 species):
    test_preds/classifier_levels__path__test.jsonl       the 4 answers as a normal path, scored by
                                                         src/eval/summarize.py like every other model
    test_preds/classifier_levels__mcq_probs__test.jsonl  the benchmark (data/mcq/): at each level the option the
                                                         classifier gives the highest probability (src/eval/mcq_metrics.py)
and with --b100 (trained on the 100 seen species only, src/b100.py), the benchmark file into smoke_tests/b100/.
A level label it never saw in training (e.g. an unseen species) gets probability 0; if all 4 options
are such labels, it gives no answer.

CPU, a few minutes. Needs features/ under TADPO_ROOT.

    TADPO_ROOT="tadpo 2" python src/level_classifiers.py
    TADPO_ROOT="tadpo 2" python src/level_classifiers.py --b100
"""
import argparse

import numpy as np

from classifier import C_GRID, load_split, make_classifier
from common import DATA, REPO_ROOT, load_images, load_splits, load_taxonomy, read_json, write_jsonl
from eval.mcq_eval import LEVELS, QUESTIONS, canonical_names, load_questions


def fit_level(level, X, y_names, X_val, y_val_names):
    """Best-C logistic regression for one level; returns the fitted model."""
    best = None
    for C in C_GRID:
        clf = make_classifier(C).fit(X, y_names)
        acc = (clf.predict(X_val) == y_val_names).mean()
        if best is None or acc > best[0]:
            best = (acc, C, clf)
    print(f"{level:8s} {len(set(y_names)):3d} labels  best C={best[1]}  val acc {best[0]:.1%}")
    return best[2]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--b100", action="store_true", help="train on the 100 seen species only (data/b100/)")
    args = p.parse_args()

    tax = load_taxonomy()
    images = load_images()
    splits = load_splits()
    keep = lambda ids: ids  # noqa: E731
    if args.b100:
        seen = set(read_json(DATA / "b100" / "classes.json")["seen"])
        keep = lambda ids: [i for i in ids if images[i]["class_id"] in seen]  # noqa: E731

    X_tr, _ = load_split("train", splits, images)
    X_va, _ = load_split("val", splits, images)
    X_te, _ = load_split("test", splits, images)
    rows = {s: {i: k for k, i in enumerate(splits[s])} for s in ["train", "val"]}
    tr_ids, va_ids = keep(splits["train"]), keep(splits["val"])
    X_tr = X_tr[[rows["train"][i] for i in tr_ids]]
    X_va = X_va[[rows["val"][i] for i in va_ids]]
    label = lambda i, level: tax[images[i]["class_id"] - 1][level]  # noqa: E731

    models = {level: fit_level(level, X_tr, np.array([label(i, level) for i in tr_ids]),
                               X_va, np.array([label(i, level) for i in va_ids])) for level in LEVELS}
    probs = {level: dict(zip(models[level].classes_, models[level].predict_proba(X_te).T)) for level in LEVELS}
    test_row = {i: k for k, i in enumerate(splits["test"])}

    if not args.b100:  # the 4 independent answers, written as a path for src/eval/summarize.py
        out = []
        for i in splits["test"]:
            pred = {level: max(probs[level], key=lambda name: probs[level][name][test_row[i]]) for level in LEVELS}
            out.append({"image_id": i, "raw_output": f"Order: {pred['order']}; Family: {pred['family']}; "
                                                     f"Genus: {pred['genus']}; Species: {pred['species']}"})
        write_jsonl(out, f"{REPO_ROOT}/test_preds/classifier_levels__path__test.jsonl")

    # the benchmark: at each level, the option with the highest probability (0 for a label never trained on)
    names = canonical_names(DATA / "taxonomy.json")
    mcq = []
    for q in load_questions(f"{REPO_ROOT}/{QUESTIONS}", DATA / "images.csv"):
        k = test_row[q["image_id"]]
        prob = lambda level, c: float(probs[level][names[(level, c)]][k]) if names[(level, c)] in probs[level] else 0.0  # noqa: E731
        scores = [[prob(level, c) for c in q["choices"][j]] for j, level in enumerate(LEVELS)]
        # all 4 options unknown to the classifier (all 0): it has nothing to go on, so no answer rather than a guess
        pred = [q["choices"][j][int(np.argmax(scores[j]))] if max(scores[j]) > 0 else None for j in range(4)]
        mcq.append({"image_id": q["image_id"], "truth": q["truth"], "pred": pred,
                    "scores": [[round(s, 4) for s in level_scores] for level_scores in scores]})
    tag = "classifier_levels_b100" if args.b100 else "classifier_levels"
    folder = "smoke_tests/b100" if args.b100 else "test_preds"
    write_jsonl(mcq, f"{REPO_ROOT}/{folder}/{tag}__mcq_probs__test.jsonl")
    print(f"wrote {folder}/{tag}__mcq_probs__test.jsonl ({len(mcq)} images)")


if __name__ == "__main__":
    main()
