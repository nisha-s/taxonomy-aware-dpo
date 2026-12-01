# Smoke tests and side experiments

Runs we tried beyond the main results (`test_preds/`, `results/`), kept so there is a record of what was tried and
what came out. Every number is on the Bottleneck paper's CUB benchmark (`data/mcq/`, `src/eval/mcq_eval.py`):
HCA = all 4 levels right.

## b100: train on 100 species, test on all 200 (Nov 30)

Setup like HiR² (He et al. 2026): 100 random seen species (seed 42, `data/b100/classes.json`), SFT on their 2,698
training images, test on all 5,794 test images, reported separately for seen and unseen species.
`src/b100.py` builds the data; `configs/sft_modal_b100.yaml`, `configs/sft_modal_b100_mixed.yaml` train.

Two SFTs, same images and settings, different data format:
- **path-only**: every image as its full path (`data/b100/sft_train.jsonl`), like the main SFT.
- **mixed-format**: every image as its full path and as one benchmark-style multiple-choice question with a letter
  answer (`data/b100/sft_train_mixed.jsonl`, 3 look-alike wrong options from seen species).

| HCA | path scoring, seen | path scoring, unseen | letter (papers' protocol), seen | letter, unseen |
|---|---|---|---|---|
| Pretrained Qwen2.5-VL-3B | 43.9 | 36.7 | 36.9 | 36.0 |
| SFT-b100, path-only | 90.5 | 40.7 | 37.7 | 36.3 |
| SFT-b100, mixed-format | 90.2 | 40.5 | 58.4 | 40.2 |
| mixed SFT + DPO-visual | 90.3 | **45.4** | **59.1** | **40.9** |
| HiR² SFT + HiR² (their paper, their setup) | | | 35.4 | 32.8 |

- Mixing in the multiple-choice format costs nothing in path form and lets the model use what it learned under the
  papers' letter protocol (37.7 -> 58.4 on seen species). The same holds for the main SFT: path-only SFT on all
  200 species scores 37.7 with letters (`test_preds/sft__mcq_letter__test.jsonl`) vs 87.6 with path scoring.
- Unseen species stay near the untrained model (~40): order and family are almost always right, genus and
  species are not.

Files: `b100/*__test.jsonl` (predictions), `b100/mcq_results_test_b100.csv` (all metrics, per level).

    python src/eval/mcq_metrics.py --preds-dir smoke_tests/b100 --classes data/b100/classes.json \
        --out-dir smoke_tests/b100 --suffix _b100

DPO-visual (`--sft-weight 1.0`, fast settings) on the mixed SFT, checkpoint picked on seen-species val
(checkpoint-100, 85.7% species vs 82.7-83.3% for the later ones). Against the mixed SFT (paired bootstrap, HCA):
- path, unseen: **+4.9 (95% CI 4.0 to 5.9)**; species on unseen goes 45.8 -> 51.3. Path, seen: +0.0 (-0.5 to 0.5).
- letter: +0.7 on seen (0.1 to 1.3) and +0.6 on unseen (0.1 to 1.2).
- So the gain is on species the model never trained on, even though every wrong answer in the pairs was a seen
  species. A second run of the same setting (same seed, Smitha's Modal) gave the same numbers within 0.1.
- DPO-taxonomy and DPO-random on the mixed SFT: C's runs, to be added (`dpo_*_b100` rows in `mcq_metrics.py`).

Comparisons: `b100/mcq_bootstrap_test_b100.csv` (HCA and leaf, both scorings, seen and unseen).
