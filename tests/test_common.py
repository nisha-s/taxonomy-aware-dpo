import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))
from common import Tree, norm, render_path  # noqa: E402

# Same mini tree as Part A's run_sampler_tests():
# O1 > F1 > {G1: c0, c1 ; G2: c2} ; O1 > F2 > G3: c3 ; O2 > F3 > G4: c4, c5 ; O2 > F5 > G6: c7 ; O3 > F4 > G5: c6
MINI = [
    dict(order=o, family=f, genus=g)
    for o, f, g in [
        ("O1", "F1", "G1"), ("O1", "F1", "G1"), ("O1", "F1", "G2"), ("O1", "F2", "G3"),
        ("O2", "F3", "G4"), ("O2", "F3", "G4"), ("O3", "F4", "G5"), ("O2", "F5", "G6"),
    ]
]


def test_tree_distance_matches_part_a():
    T = Tree(MINI)
    assert [T.distance(0, x) for x in range(8)] == [0, 2, 4, 6, 8, 8, 8, 8]
    assert T.distance(4, 7) == 6 and T.distance(6, 0) == 8


def test_render_path_format():
    e = dict(order="Procellariiformes", family="Diomedeidae", genus="Phoebastria", species="Black-footed Albatross")
    assert render_path(e) == (
        "Order: Procellariiformes; Family: Diomedeidae; Genus: Phoebastria; Species: Black-footed Albatross"
    )


def test_norm():
    assert norm("Nelson’s  Sharp-tailed_Sparrow") == "nelsons sharptailed sparrow"


def test_lora_regex_targets_language_model_only():
    import re

    from src.common import LORA
    pat = re.compile(LORA["target_modules_regex"])
    lm = [f"model.language_model.layers.3.{m}" for m in
          ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj",
           "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]]
    vision = ["model.visual.blocks.3.mlp.gate_proj", "model.visual.blocks.3.mlp.down_proj",
              "model.visual.blocks.3.attn.qkv", "model.visual.merger.mlp.0", "lm_head"]
    assert all(pat.fullmatch(n) for n in lm)
    assert not any(pat.fullmatch(n) for n in vision)
