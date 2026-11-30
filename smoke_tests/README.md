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
| SFT-b100, mixed-format | 90.2 | 40.5 | **58.4** | **40.2** |
| HiR² SFT + HiR² (their paper, their setup) | | | 35.4 | 32.8 |

- Mixing in the multiple-choice format costs nothing in path form and lets the model use what it learned under the
  papers' letter protocol (37.7 -> 58.4 on seen species). The same holds for the main SFT: path-only SFT on all
  200 species scores 37.7 with letters (`test_preds/sft__mcq_letter__test.jsonl`) vs 87.6 with path scoring.
- Unseen species stay near the untrained model (~40): order and family are almost always right, genus and
  species are not.

Files: `b100/*__test.jsonl` (predictions), `b100/mcq_results_test_b100.csv` (all metrics, per level).

    python src/eval/mcq_metrics.py --preds-dir smoke_tests/b100 --classes data/b100/classes.json \
        --out-dir smoke_tests/b100 --suffix _b100

Not done (budget): DPO on top of SFT-b100. `dpo_taxonomy_b100` (with `--sft-weight 1.0`, on the path-only SFT) was
stopped at checkpoint-100 on the Modal volume when we switched to the mixed-format SFT.
