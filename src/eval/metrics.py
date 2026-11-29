"""Scoring for taxonomic-path predictions (D's metrics, on the shared common.norm / common.clean).

Usage (from the repo root):
    # score one preds file: preds/{tag}__{mode}__{split}.jsonl -> {same name}.scores.json
    python src/eval/metrics.py --config configs/eval.yaml score --tag sft --split test --mode path
    # paired bootstrap on species accuracy, tag_a - tag_b (e.g. taxonomy - visual)
    python src/eval/metrics.py --config configs/eval.yaml compare --tag-a dpo_taxonomy --tag-b dpo_visual --split test --mode path
"""

import argparse
import csv
import json
import os
import re
import sys
from typing import Dict, List, Optional, Tuple

import numpy as np

# src/ on the path so `common` imports when this runs as src/eval/metrics.py
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from common import clean, load_config, norm  # noqa: E402

UNKNOWN_DISTANCE = 8  # parse failure / species not in the taxonomy / different order


class TaxonomyEvaluator:
    def __init__(self, taxonomy_path: str):
        with open(taxonomy_path, "r", encoding="utf-8") as f:
            self.taxonomy_list = json.load(f)

        self.species_to_record: Dict[str, dict] = {}
        self.alias_to_species: Dict[str, str] = {}  # norm(name or alias) -> canonical species
        self.valid_paths: set = set()  # norm'd (order, family, genus, species)

        for entry in self.taxonomy_list:
            sp = entry["species"]
            self.species_to_record[sp] = entry
            self.valid_paths.add(tuple(norm(entry[k]) for k in ("order", "family", "genus", "species")))
            # aliases matter: norm drops hyphens, so "black footed" only reaches "Black-footed" via an alias
            for name in [sp] + entry.get("aliases", []):
                key = norm(name)
                if self.alias_to_species.get(key, sp) != sp:
                    raise ValueError(f"{name!r} normalizes to {key!r}, which already maps to "
                                     f"{self.alias_to_species[key]!r}")
                self.alias_to_species[key] = sp

    def canonicalize_species(self, raw_species: Optional[str]) -> Optional[str]:
        if not raw_species:
            return None
        return self.alias_to_species.get(norm(raw_species))

    def lookup_full_path(self, raw_species: Optional[str]) -> Optional[Dict[str, str]]:
        """Used for the species-only + lookup and classifier + lookup baselines."""
        canon_sp = self.canonicalize_species(raw_species)
        if not canon_sp:
            return None
        rec = self.species_to_record[canon_sp]
        return {
            "order": rec["order"],
            "family": rec["family"],
            "genus": rec["genus"],
            "species": rec["species"],
        }

    def parse_output(self, raw_text: str, mode: str = "path") -> Optional[Dict[str, str]]:
        """
        - mode == 'path': Order: <order>; Family: <family>; Genus: <genus>; Species: <species>
        - mode == 'species_only': <species> (then deterministic lookup)
        Returns None on a parse failure.
        """
        if not raw_text or not isinstance(raw_text, str):
            return None

        text = clean(raw_text)

        if mode == "species_only":
            cleaned = re.sub(r"^species\s*:\s*", "", text, flags=re.IGNORECASE).strip().rstrip(".")
            return self.lookup_full_path(cleaned)

        # all four fields required, so output truncated before "Species:" is a parse failure
        pattern = re.compile(
            r"Order\s*:\s*([^;\n]+?)\s*;\s*"
            r"Family\s*:\s*([^;\n]+?)\s*;\s*"
            r"Genus\s*:\s*([^;\n]+?)\s*;\s*"
            r"Species\s*:\s*([^\n]+)",
            flags=re.IGNORECASE,
        )
        match = pattern.search(text)
        if not match:
            return None

        raw_od, raw_fm, raw_gn, raw_sp = [g.strip().rstrip(".;").strip() for g in match.groups()]
        canon_sp = self.canonicalize_species(raw_sp)

        return {
            "order": raw_od,
            "family": raw_fm,
            "genus": raw_gn,
            "species": canon_sp if canon_sp else raw_sp,
        }

    def is_valid_path(self, parsed: Optional[Dict[str, str]]) -> bool:
        if not parsed:
            return False
        key = tuple(norm(parsed.get(k, "")) for k in ("order", "family", "genus", "species"))
        return key in self.valid_paths

    def tree_distance(self, pred_species: Optional[str], true_species: str) -> int:
        """
        Exact match 0, same genus (siblings) 2, same family 4, same order 6,
        different order / unknown / parse failure 8.
        """
        canon_pred = self.canonicalize_species(pred_species)
        if not canon_pred:
            return UNKNOWN_DISTANCE

        if canon_pred == true_species:
            return 0

        p_rec = self.species_to_record[canon_pred]
        t_rec = self.species_to_record[true_species]

        if norm(p_rec["genus"]) == norm(t_rec["genus"]):
            return 2
        if norm(p_rec["family"]) == norm(t_rec["family"]):
            return 4
        if norm(p_rec["order"]) == norm(t_rec["order"]):
            return 6
        return UNKNOWN_DISTANCE

    def evaluate_predictions(
        self,
        predictions: List[dict],
        ground_truth: Dict[int, str],
        mode: str = "path",
    ) -> Tuple[dict, List[dict]]:
        """
        predictions: list of {"image_id": int, "raw_output": str}
        ground_truth: dict mapping image_id -> canonical true species name
        """
        n = len(ground_truth)
        assert len(predictions) == n, f"Expected {n} rows, got {len(predictions)}"

        seen_ids = set()
        per_image_results = []

        species_correct_arr = []
        full_path_correct_arr = []
        path_valid_arr = []
        tree_dist_arr = []
        parse_fail_count = 0

        for row in predictions:
            img_id = int(row["image_id"])
            assert img_id not in seen_ids, f"Duplicate image_id found: {img_id}"
            assert img_id in ground_truth, f"Unexpected image_id: {img_id}"
            seen_ids.add(img_id)

            true_sp = ground_truth[img_id]
            true_rec = self.species_to_record[true_sp]

            parsed = self.parse_output(row.get("raw_output", ""), mode=mode)
            if parsed is None:
                parse_fail_count += 1
                sp_ok = False
                fp_ok = False
                pv_ok = False
                td = UNKNOWN_DISTANCE
            else:
                pv_ok = self.is_valid_path(parsed)
                sp_ok = norm(parsed["species"]) == norm(true_sp)
                fp_ok = (
                    sp_ok
                    and norm(parsed["genus"]) == norm(true_rec["genus"])
                    and norm(parsed["family"]) == norm(true_rec["family"])
                    and norm(parsed["order"]) == norm(true_rec["order"])
                )
                td = self.tree_distance(parsed["species"], true_sp)

            species_correct_arr.append(int(sp_ok))
            full_path_correct_arr.append(int(fp_ok))
            path_valid_arr.append(int(pv_ok))
            tree_dist_arr.append(td)

            per_image_results.append({
                "image_id": img_id,
                "true_species": true_sp,
                "parsed": parsed,
                "species_correct": int(sp_ok),
                "full_path_correct": int(fp_ok),
                "path_valid": int(pv_ok),
                "tree_distance": td,
            })

        errors_only = [d for d, ok in zip(tree_dist_arr, species_correct_arr) if not ok]

        summary = {
            "num_images": n,
            "species_accuracy": float(np.mean(species_correct_arr) * 100),
            "full_path_accuracy": float(np.mean(full_path_correct_arr) * 100),
            "path_validity": float(np.mean(path_valid_arr) * 100),
            "tree_distance_all": float(np.mean(tree_dist_arr)),
            "tree_distance_errors_only": float(np.mean(errors_only)) if errors_only else 0.0,
            "parse_failures": parse_fail_count,
            "parse_failure_rate": float((parse_fail_count / n) * 100),
        }
        return summary, per_image_results


def paired_bootstrap_ci(
    per_img_a: List[dict],
    per_img_b: List[dict],
    metric_key: str = "species_correct",
    n_resamples: int = 10000,
    seed: int = 42,
) -> dict:
    """
    95% paired bootstrap confidence interval for (Model A - Model B).
    Aligns strictly by image_id.
    """
    map_a = {r["image_id"]: r[metric_key] for r in per_img_a}
    map_b = {r["image_id"]: r[metric_key] for r in per_img_b}

    common_ids = sorted(map_a.keys())
    assert common_ids == sorted(map_b.keys()), "Image IDs do not match between models!"

    arr_a = np.array([map_a[i] for i in common_ids], dtype=np.float64)
    arr_b = np.array([map_b[i] for i in common_ids], dtype=np.float64)
    diffs = arr_a - arr_b

    # accuracies in percentage points
    scale = 100.0 if metric_key in {"species_correct", "full_path_correct", "path_valid"} else 1.0
    diffs = diffs * scale

    rng = np.random.default_rng(seed)
    n = len(diffs)
    idx = rng.integers(0, n, size=(n_resamples, n))
    boot_means = diffs[idx].mean(axis=1)

    return {
        "mean_diff": float(np.mean(diffs)),
        "ci_95_low": float(np.percentile(boot_means, 2.5)),
        "ci_95_high": float(np.percentile(boot_means, 97.5)),
        "p_value_two_sided": float(2 * min(np.mean(boot_means <= 0), np.mean(boot_means >= 0))),
    }


# ---------------------------------------------------------------------------
# Files: ground truth, preds
# ---------------------------------------------------------------------------

def split_image_ids(splits_path, split, limit=None):
    """Image ids of a split, in splits.json order. infer.py uses the same function, so --limit picks the same ids."""
    with open(splits_path) as f:
        ids = json.load(f)[split]
    return ids[:limit] if limit is not None else ids


def load_ground_truth(images_csv, taxonomy_path, image_ids):
    """image_id -> canonical species, via images.csv class_id and taxonomy.json."""
    with open(taxonomy_path) as f:
        class_to_species = {e["class_id"]: e["species"] for e in json.load(f)}
    id_to_class = {}
    with open(images_csv) as f:
        for row in csv.DictReader(f):
            id_to_class[int(row["image_id"])] = int(row["class_id"])
    return {int(i): class_to_species[id_to_class[int(i)]] for i in image_ids}


def preds_path(preds_dir, tag, mode, split, limit=None):
    # --limit runs get their own file so they're never mistaken for a full run
    if limit is not None:
        tag = f"{tag}_limit{limit}"
    return os.path.join(preds_dir, f"{tag}__{mode}__{split}.jsonl")


def load_preds(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip() != ""]


def score_preds(config, tag, split, mode, limit=None):
    """Score one preds file. Returns (summary, per_image)."""
    paths = config["paths"]
    image_ids = split_image_ids(paths["splits"], split, limit)
    ground_truth = load_ground_truth(paths["images_csv"], paths["taxonomy"], image_ids)
    evaluator = TaxonomyEvaluator(paths["taxonomy"])
    preds = load_preds(preds_path(paths["preds_dir"], tag, mode, split, limit))
    return evaluator.evaluate_predictions(preds, ground_truth, mode=mode)


def main():
    parser = argparse.ArgumentParser(description="Score preds files.")
    parser.add_argument("--config", default="configs/eval.yaml")
    sub = parser.add_subparsers(dest="command", required=True)

    p_score = sub.add_parser("score")
    p_score.add_argument("--tag", default=None)
    p_score.add_argument("--split", default=None)
    p_score.add_argument("--mode", default=None)
    p_score.add_argument("--limit", type=int, default=None, help="score only the first N ids (matches infer --limit)")

    p_cmp = sub.add_parser("compare")
    p_cmp.add_argument("--tag-a", required=True)
    p_cmp.add_argument("--tag-b", required=True)
    p_cmp.add_argument("--split", default=None)
    p_cmp.add_argument("--mode", default=None)
    p_cmp.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    config = load_config(args.config)
    infer_cfg = config["infer"]
    split = args.split or infer_cfg["split"]
    mode = args.mode or infer_cfg["mode"]

    if args.command == "score":
        tag = args.tag or infer_cfg["tag"]
        summary, per_image = score_preds(config, tag, split, mode, args.limit)
        base = preds_path(config["paths"]["preds_dir"], tag, mode, split, args.limit)[: -len(".jsonl")]
        with open(base + ".scores.json", "w") as f:
            json.dump(summary, f, indent=2)
        with open(base + ".per_image.jsonl", "w") as f:
            for row in per_image:
                f.write(json.dumps(row) + "\n")
        print(json.dumps(summary, indent=2))
        print(f"[metrics] wrote {base}.scores.json and {base}.per_image.jsonl")
    else:
        boot = config["bootstrap"]
        _, per_a = score_preds(config, args.tag_a, split, mode, args.limit)
        _, per_b = score_preds(config, args.tag_b, split, mode, args.limit)
        result = paired_bootstrap_ci(per_a, per_b, metric_key="species_correct",
                                     n_resamples=boot["n_resamples"], seed=boot["seed"])
        print(f"[metrics] species accuracy, {args.tag_a} - {args.tag_b} ({split}, {mode}):")
        print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
