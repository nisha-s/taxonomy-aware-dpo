"""Parser + norm matching on tricky names, against the real data/taxonomy.json.

Run from the repo root:  python -m unittest discover -s tests -v
"""

import json
import os
import sys
import tempfile
import unittest

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO_ROOT, "src"))
from common import clean, norm  # noqa: E402
from eval.metrics import TaxonomyEvaluator, paired_bootstrap_ci  # noqa: E402

TAXONOMY = os.path.join(REPO_ROOT, "data", "taxonomy.json")


def path(order, family, genus, species):
    return f"Order: {order}; Family: {family}; Genus: {genus}; Species: {species}"


ALBATROSS = ("Procellariiformes", "Diomedeidae", "Phoebastria")
SAYORNIS = ("Passeriformes", "Tyrannidae", "Sayornis")


class TestNormClean(unittest.TestCase):
    def test_apostrophes(self):
        self.assertEqual(clean("Brewer’s  Sparrow "), "Brewer's Sparrow")
        self.assertEqual(norm("Brewer’s Sparrow"), norm("Brewer's Sparrow"))
        self.assertEqual(norm("Brewer's Sparrow"), "brewers sparrow")

    def test_hyphens_dropped_without_space(self):
        self.assertEqual(norm("Black-footed Albatross"), "blackfooted albatross")
        self.assertNotEqual(norm("Black-footed Albatross"), norm("Black footed Albatross"))

    def test_underscores_and_case(self):
        self.assertEqual(norm("BLACK_FOOTED_ALBATROSS"), "black footed albatross")


class TestSpeciesMatching(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev = TaxonomyEvaluator(TAXONOMY)

    def canon(self, name):
        return self.ev.canonicalize_species(name)

    def test_hyphen_variants_all_reach_canonical(self):
        for name in ["Black-footed Albatross", "Black footed Albatross", "Blackfooted Albatross",
                     "black-footed albatross", "Black_footed_Albatross"]:
            self.assertEqual(self.canon(name), "Black-footed Albatross", name)

    def test_apostrophe_variants(self):
        for name in ["Anna's Hummingbird", "Anna’s Hummingbird", "Annas Hummingbird", "Anna Hummingbird"]:
            self.assertEqual(self.canon(name), "Anna's Hummingbird", name)
        for name in ["Chuck-will's-widow", "Chuck will's widow", "Chuck-will’s-widow",
                     "Chuck will Widow", "chuck-wills-widow"]:
            self.assertEqual(self.canon(name), "Chuck-will's-widow", name)

    def test_cub_folder_names(self):
        with open(TAXONOMY) as f:
            for e in json.load(f):
                self.assertEqual(self.canon(e["cub_folder"].split(".", 1)[1]), e["species"], e["cub_folder"])

    def test_unknown_species(self):
        self.assertIsNone(self.canon("Dodo"))
        self.assertIsNone(self.canon(""))
        self.assertIsNone(self.canon(None))

    def test_alias_collision_raises(self):
        taxonomy = [
            {"class_id": 1, "species": "Black-footed Albatross", "genus": "G", "family": "F", "order": "O",
             "aliases": []},
            {"class_id": 2, "species": "Other Bird", "genus": "G", "family": "F", "order": "O",
             "aliases": ["blackfooted albatross"]},
        ]
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as f:
            json.dump(taxonomy, f)
        try:
            with self.assertRaises(ValueError):
                TaxonomyEvaluator(f.name)
        finally:
            os.unlink(f.name)


class TestParser(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.ev = TaxonomyEvaluator(TAXONOMY)

    def score(self, raw, true_species, mode="path"):
        summary, per_image = self.ev.evaluate_predictions([{"image_id": 1, "raw_output": raw}],
                                                          {1: true_species}, mode=mode)
        return summary, per_image[0]

    def test_exact_path(self):
        _, r = self.score(path(*ALBATROSS, "Black-footed Albatross"), "Black-footed Albatross")
        self.assertEqual((r["species_correct"], r["full_path_correct"], r["path_valid"], r["tree_distance"]),
                         (1, 1, 1, 0))

    def test_hyphen_as_space_and_trailing_punctuation(self):
        _, r = self.score(path(*ALBATROSS, "Black footed Albatross."), "Black-footed Albatross")
        self.assertEqual((r["species_correct"], r["full_path_correct"], r["path_valid"]), (1, 1, 1))
        self.assertEqual(r["parsed"]["species"], "Black-footed Albatross")

    def test_underscores(self):
        _, r = self.score(path(*ALBATROSS, "Black_footed_Albatross"), "Black-footed Albatross")
        self.assertEqual(r["species_correct"], 1)

    def test_curly_apostrophe_and_case(self):
        raw = "order: apodiformes; family: trochilidae; genus: calypte; species: anna’s hummingbird"
        _, r = self.score(raw, "Anna's Hummingbird")
        self.assertEqual((r["species_correct"], r["full_path_correct"], r["path_valid"]), (1, 1, 1))

    def test_sayornis_species_equals_genus(self):
        _, r = self.score(path(*SAYORNIS, "Sayornis"), "Sayornis")
        self.assertEqual((r["species_correct"], r["full_path_correct"], r["path_valid"], r["tree_distance"]),
                         (1, 1, 1, 0))
        # another Tyrannidae genus: same family -> 4
        _, r = self.score(path("Passeriformes", "Tyrannidae", "Empidonax", "Least Flycatcher"), "Sayornis")
        self.assertEqual((r["species_correct"], r["tree_distance"]), (0, 4))
        # species-only lookup gives the full path
        _, r = self.score("Sayornis", "Sayornis", mode="species_only")
        self.assertEqual((r["species_correct"], r["full_path_correct"], r["path_valid"]), (1, 1, 1))

    def test_geococcyx_species_equals_genus(self):
        _, r = self.score(path("Cuculiformes", "Cuculidae", "Geococcyx", "Geococcyx"), "Geococcyx")
        self.assertEqual((r["species_correct"], r["full_path_correct"]), (1, 1))

    def test_wrong_genus(self):
        _, r = self.score(path("Procellariiformes", "Diomedeidae", "Diomedea", "Black-footed Albatross"),
                          "Black-footed Albatross")
        # species right, path wrong and not in the taxonomy
        self.assertEqual((r["species_correct"], r["full_path_correct"], r["path_valid"], r["tree_distance"]),
                         (1, 0, 0, 0))

    def test_sibling_distance(self):
        _, r = self.score(path(*ALBATROSS, "Laysan Albatross"), "Black-footed Albatross")
        self.assertEqual((r["species_correct"], r["full_path_correct"], r["path_valid"], r["tree_distance"]),
                         (0, 0, 1, 2))

    def test_unknown_species_is_not_a_parse_failure(self):
        summary, r = self.score(path(*ALBATROSS, "Dodo"), "Black-footed Albatross")
        self.assertEqual((r["species_correct"], r["path_valid"], r["tree_distance"]), (0, 0, 8))
        self.assertEqual(summary["parse_failures"], 0)

    def test_truncated_output_is_a_parse_failure(self):
        for raw in ["Order: Procellariiformes; Family: Diomedeidae; Genus: Phoeba",
                    "Order: Procellariiformes; Family: Diomedeidae; Genus: Phoebastria; Spec",
                    "", None, "I think this is an albatross."]:
            summary, r = self.score(raw, "Black-footed Albatross")
            self.assertIsNone(r["parsed"], raw)
            self.assertEqual((summary["parse_failures"], r["tree_distance"]), (1, 8), raw)

    def test_truncated_species_name(self):
        # cut off mid-name: parses, but unknown species
        summary, r = self.score(path(*ALBATROSS, "Black-foo"), "Black-footed Albatross")
        self.assertEqual((summary["parse_failures"], r["species_correct"], r["tree_distance"]), (0, 0, 8))

    def test_species_only_prefix_and_period(self):
        _, r = self.score("Species: Black footed Albatross.", "Black-footed Albatross", mode="species_only")
        self.assertEqual((r["species_correct"], r["full_path_correct"]), (1, 1))

    def test_summary_tree_distance_errors_only(self):
        preds = [{"image_id": 1, "raw_output": path(*ALBATROSS, "Black-footed Albatross")},  # 0
                 {"image_id": 2, "raw_output": path(*ALBATROSS, "Laysan Albatross")},        # 2
                 {"image_id": 3, "raw_output": "garbage"}]                                    # 8
        gt = {1: "Black-footed Albatross", 2: "Black-footed Albatross", 3: "Black-footed Albatross"}
        summary, _ = self.ev.evaluate_predictions(preds, gt)
        self.assertAlmostEqual(summary["tree_distance_all"], 10 / 3)
        self.assertAlmostEqual(summary["tree_distance_errors_only"], 5.0)
        self.assertAlmostEqual(summary["species_accuracy"], 100 / 3)
        self.assertEqual(summary["parse_failures"], 1)


class TestBootstrap(unittest.TestCase):
    def test_paired_and_deterministic(self):
        a = [{"image_id": i, "species_correct": int(i % 2 == 0)} for i in range(50)]
        b = [{"image_id": i, "species_correct": int(i % 4 == 0)} for i in reversed(range(50))]
        r1 = paired_bootstrap_ci(a, b, n_resamples=10000, seed=42)
        r2 = paired_bootstrap_ci(a, b, n_resamples=10000, seed=42)
        self.assertEqual(r1, r2)
        self.assertAlmostEqual(r1["mean_diff"], 24.0)  # 25/50 - 13/50 in points
        self.assertLess(r1["ci_95_low"], r1["mean_diff"])
        self.assertGreater(r1["ci_95_high"], r1["mean_diff"])

    def test_identical_models(self):
        a = [{"image_id": i, "species_correct": i % 2} for i in range(20)]
        r = paired_bootstrap_ci(a, a)
        self.assertEqual((r["mean_diff"], r["ci_95_low"], r["ci_95_high"]), (0.0, 0.0, 0.0))

    def test_mismatched_ids_raise(self):
        with self.assertRaises(AssertionError):
            paired_bootstrap_ci([{"image_id": 1, "species_correct": 1}], [{"image_id": 2, "species_correct": 1}])


if __name__ == "__main__":
    unittest.main()
