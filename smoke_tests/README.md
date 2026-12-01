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
| mixed SFT + SFT-loss-only control | 90.6 | 40.3 | 58.7 | 40.1 |
| mixed SFT + DPO-random | 90.5 | 43.6 | 59.1 | 41.2 |
| mixed SFT + DPO-taxonomy | 90.2 | 45.0 | 59.0 | 41.1 |
| mixed SFT + DPO-visual | 90.3 | **45.4** | 59.1 | 40.9 |
| HiR² SFT + HiR² (their paper, their setup) | | | 35.4 | 32.8 |

- Mixing in the multiple-choice format costs nothing in path form and lets the model use what it learned under the
  papers' letter protocol (37.7 -> 58.4 on seen species). The same holds for the main SFT: path-only SFT on all
  200 species scores 37.7 with letters (`test_preds/sft__mcq_letter__test.jsonl`) vs 87.6 with path scoring.
- Unseen species stay near the untrained model (~40): order and family are almost always right, genus and
  species are not.

Files: `b100/*__test.jsonl` (predictions), `b100/mcq_results_test_b100.csv` (all metrics, per level).

    python src/eval/mcq_metrics.py --preds-dir smoke_tests/b100 --classes data/b100/classes.json \
        --out-dir smoke_tests/b100 --suffix _b100 --by-sister

DPO runs (`--sft-weight 1.0`, fast settings) on the mixed SFT, checkpoint picked on seen-species val (every run:
checkpoint-100). The control is the DPO-visual run with `--dpo_weight 0`: same pairs and steps, SFT loss only.
HCA differences, path scoring, unseen species (paired bootstrap, 95% CI):
- vs mixed SFT: visual **+4.9 (4.0 to 6.0)**, taxonomy +4.6 (3.6 to 5.5), random +3.1 (2.3 to 4.0); control -0.1 (-0.4 to 0.1).
- DPO-visual vs control: +5.1 (4.1 to 6.1), so the gain comes from the DPO loss, not from more SFT.
- taxonomy vs random +1.4 (0.9 to 2.0); taxonomy vs visual -0.4 (-0.6 to -0.1). Seen species: all within 0.4 of SFT.
- Letter scoring: +0.6 to +0.9 for every DPO run, on seen and unseen.
- A second DPO-visual run (same settings, Smitha's Modal) gave the same numbers within 0.1.

Look-alike split (`--by-sister`: species sharing their genus with another CUB species, 113 of 200, fixed from the
species list alone). Unseen species with a sister: untrained 35.8, SFT 34.7, control 34.4, random 37.4, taxonomy 38.8,
visual 39.0 HCA (DPO-visual vs SFT +4.4, 3.1 to 5.6). Without a sister: 37.9, 47.8, 47.9, 51.5, 52.9, 53.5.

Poster figure of fixed look-alike cases: `python src/analysis/lookalike_examples.py --cub /path/to/CUB_200_2011`
-> `results/poster/lookalike_examples.jpg`.

Comparisons: `b100/mcq_bootstrap_test_b100.csv` (HCA and leaf, both scorings, seen/unseen and the sister split).
