"""B3 + B4: linear classifier on the frozen image features.

1. Pick the regularization strength C on val (val is for selection; test is not touched).
2. 5-fold cross-fit on train: each fold's model scores the fifth of train it did NOT see.
   -> scores/train_crossfit_logits.npy  float32 (5394, 200); row i = image splits["train"][i], column c = class_id c+1
   -> scores/train_crossfit_ids.json    the image ids in row order (A's notebook checks this)
3. Classifier + lookup baseline: fit on all of train, predict the species of each val/test image.
   -> preds/classifier__species_only__{val,test}.jsonl  in D's preds format {image_id, raw_output}, with
      raw_output = the species name. That is the species_only format, so src/eval/metrics.py scores it the
      same way as the species-only prompt baselines (species looked up in taxonomy.json for the full path).

CPU only, a few minutes.

    python -m src.classifier.crossfit
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from src.common import (
    FEATURES,
    N_CLASSES,
    PREDS,
    SCORES,
    SEED,
    load_images,
    load_splits,
    load_taxonomy,
    read_json,
    write_json,
    write_jsonl,
)

C_GRID = [0.001, 0.003, 0.01, 0.03, 0.1]


def make_classifier(C):
    return make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=3000))


def load_split(split, splits, images):
    """Features and 0-based labels for one split, checking the feature rows are in splits[split] order."""
    assert read_json(FEATURES / f"{split}_ids.json") == splits[split], f"features/{split} rows are not in split order"
    X = np.load(FEATURES / f"{split}.npy")
    y = np.array([images[i]["class_id"] - 1 for i in splits[split]])
    return X, y


def main():
    splits = load_splits()
    images = load_images()
    tax = load_taxonomy()
    X_train, y_train = load_split("train", splits, images)
    X_val, y_val = load_split("val", splits, images)

    # 1. choose C on val
    val_acc = {}
    for C in C_GRID:
        clf = make_classifier(C).fit(X_train, y_train)
        val_acc[C] = (clf.predict(X_val) == y_val).mean()
        print(f"C={C:<6} val top-1 = {val_acc[C]:.1%}")
    best_C = max(C_GRID, key=lambda C: val_acc[C])
    print("best C:", best_C)

    # 2. cross-fit scores for A's pair files
    logits = np.zeros((len(y_train), N_CLASSES), dtype=np.float32)
    folds = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    for k, (fit_rows, held_out) in enumerate(folds.split(X_train, y_train)):
        clf = make_classifier(best_C).fit(X_train[fit_rows], y_train[fit_rows])
        assert list(clf.classes_) == list(range(N_CLASSES)), "a class is missing from this fold"
        logits[held_out] = clf.decision_function(X_train[held_out])
        print(f"fold {k + 1}/5 done")
    print(f"cross-fit top-1 on train: {(logits.argmax(1) == y_train).mean():.1%} (should be close to val)")
    SCORES.mkdir(parents=True, exist_ok=True)
    np.save(SCORES / "train_crossfit_logits.npy", logits)
    write_json(splits["train"], SCORES / "train_crossfit_ids.json")

    # 3. classifier + lookup baseline, one model fit on all of train
    clf = make_classifier(best_C).fit(X_train, y_train)
    PREDS.mkdir(parents=True, exist_ok=True)
    for split in ["val", "test"]:
        X, _ = load_split(split, splits, images)
        rows = []
        for image_id, c in zip(splits[split], clf.predict(X), strict=True):
            e = tax[c]
            rows.append({"image_id": image_id, "raw_output": e["species"]})
        write_jsonl(rows, PREDS / f"classifier__species_only__{split}.jsonl")
        print(f"wrote preds/classifier__species_only__{split}.jsonl ({len(rows)} rows)")


if __name__ == "__main__":
    main()
