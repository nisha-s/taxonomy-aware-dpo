# taxonomy-aware-dpo

LoRA fine-tuning of Qwen2.5-VL-3B-Instruct to output a bird's taxonomic path
(`Order: ...; Family: ...; Genus: ...; Species: ...`) for CUB-200-2011 images. Runs on Modal, bf16, A100.

## Layout

- `src/sft.py`: LoRA SFT
- `src/merge.py`: merge a LoRA checkpoint into the base model
- `src/common.py`: shared prompt / image / processor / model helpers
- `configs/sft_modal.yaml`: config for Modal (`configs/sft.yaml` is the same with Drive paths)
- `data/`: taxonomy, splits, image list, sft jsonl. CUB images aren't in the repo
- `pairs/`: DPO preference pairs (random, visual, taxonomy) + `MANIFEST.json`
- `src/eval/infer.py`: predictions for a split with a merged model (vllm, or `--backend hf`)
- `src/eval/metrics.py`: scoring + paired bootstrap
- `src/eval/select_checkpoint.py`: merge + val-score every sft checkpoint, name the best
- `configs/eval_modal.yaml`: eval config for Modal (`configs/eval.yaml` is the same with local paths)
- `tests/`: metrics unit tests
- `modal_app.py`: `prepare_data`, `train`, `merge`, `select_checkpoint`, `evaluate`, `dpo`, `mcq_evaluate`
- `requirements-eval.txt`: eval image (vllm pins its own torch/transformers)
- `data_and_pairs.py`: Part A. Builds `data/` (taxonomy, splits, images.csv, sft jsonl) and `pairs/` from CUB and
  the classifier scores. Re-running it reproduces both byte for byte (it checks `pairs/MANIFEST.json`)
- `src/train/dpo.py`: the one DPO script for all three variants
- `src/features/`, `src/classifier/`: vision-encoder features and the cross-fit classifier whose scores the pairs were built from
- `src/eval/summarize.py`: results table, paired bootstrap CIs, main poster chart
- `src/analysis/`: tree-distance chart and distant-mistake table (`tree_distance.py`), close-relative
  confusions, DPO-taxonomy vs DPO-visual head to head and example images (`close_relatives.py`)
- `src/eval/mcq_eval.py`, `src/eval/mcq_metrics.py`, `data/mcq/`: the Bottleneck paper's CUB multiple-choice
  benchmark (Tan et al. 2026) on our models
- `test_preds/`: the final test predictions of every model, `{tag}__{mode}__test.jsonl`
- `results/`: tables and figures made from `test_preds/`
- `docs/task_b.md`: Task B notes (features, classifier, DPO settings, results so far)

## Shared contracts

Eval and DPO must use these, not their own copies:

- from `src/common.py`: `PATH_PROMPT`, `SPECIES_PROMPT`, `build_messages`, `load_processor`, `norm`, `clean`
- LoRA target regex: `lora.target_modules_regex` in `configs/sft.yaml`, read it from there, don't hardcode
- max pixels: 200704 (448*448), `processor.max_pixels` in the config, pass it to `load_processor`
- species matching: `norm(pred)` against `norm()` of the species name and its `aliases` in `data/taxonomy.json`. `norm` drops hyphens, so "Black-footed" and "Black footed" only match through the aliases. `TaxonomyEvaluator` in `src/eval/metrics.py` does this
- eval configs don't repeat precision / attention / max_pixels, they read them from `sft_config`

## How to run SFT on Modal

From the repo root. Modal copies your local `src/`, `configs/`, `data/`, `pairs/`, so pull first.

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install modal
modal setup
```

```bash
# once; rerun if data/ changes
modal run modal_app.py::prepare_data

# test run, writes /vol/ckpt/sft_limit_test
modal run modal_app.py::train --limit 20
modal volume get tadpo-vol /ckpt/sft_limit_test/train_log.csv .
modal run modal_app.py::merge --sft-output-dir /vol/ckpt/sft_limit_test --checkpoint final --output-dir /vol/ckpt/sft_merged_limit_test

# full run, rerun the same command to resume
modal run --detach modal_app.py::train
modal app logs -f tadpo

modal run modal_app.py::merge
modal volume get tadpo-vol /ckpt/sft_merged ./sft_merged

# cleanup
modal volume rm -r tadpo-vol /ckpt/sft_limit_test
modal volume rm -r tadpo-vol /ckpt/sft_merged_limit_test
```

Check in the test run: `compute capability (8, 0), precision: bf16`, the label-masking output,
`[trainable] OK`, finite loss. After merge: `reloaded model dtypes: {torch.bfloat16}` and a non-empty answer.

Don't run two `train` jobs at once, they write the same volume dir.

GPU is set at the top of `modal_app.py`.

## Eval on Modal

```bash
# pick the sft checkpoint: merges each into /vol/ckpt/select_merged/<name>, scores val
modal run modal_app.py::select_checkpoint --limit 20
modal run --detach modal_app.py::select_checkpoint
modal run modal_app.py::select_checkpoint --checkpoints /vol/ckpt/sft/checkpoint-200,/vol/ckpt/sft/final

# test set with the best one (preds + scores in /vol/preds)
modal run modal_app.py::evaluate --model-path /vol/ckpt/select_merged/<best> --tag sft --split val --limit 20
modal run --detach modal_app.py::evaluate --model-path /vol/ckpt/select_merged/<best> --tag sft --split test
modal run modal_app.py::evaluate --model-path /vol/ckpt/select_merged/<best> --tag sft --split test --mode species_only
modal run modal_app.py::evaluate --model-path /vol/ckpt/select_merged/<best> --tag sft --split val --limit 20 --backend hf

modal volume get tadpo-vol /preds ./preds

# taxonomy - visual, paired bootstrap on species accuracy (cpu, local preds)
python src/eval/metrics.py --config configs/eval.yaml compare --tag-a dpo_taxonomy --tag-b dpo_visual --split test --mode path

# unit tests
python -m unittest discover -s tests -v
```

`--limit` runs write `{tag}_limit{N}__...` so they never overwrite a full run.
In the `--limit 20` run check `image tokens ...: hf N, vllm N` match and the first output looks like a path.

## How to run DPO on Modal

Needs `/vol/ckpt/sft_merged` (from `merge` above) and `prepare_data` (copies `pairs/` to the volume). All three
runs use the same script and settings; only `--variant` changes. Each run writes its own `/vol/ckpt/<name>/`,
so different runs can go at the same time. Rerun the same command to resume.

The learning rate is fixed at **5e-6** in `src/train/dpo.py` (`DPO_LR`), so there is no `--lr` to get wrong.
It was picked by the LR check (150 steps of DPO-random from `sft_merged`, val species accuracy): SFT 82.67%,
lr 5e-6 83.50%, lr 5e-5 61.17% (5e-5 broke the answers: valid paths 96.5% -> 30%).

```bash
# full runs (675 steps, ~2.5 h each), written to /vol/ckpt/dpo_{variant}_s42
modal run --detach modal_app.py::dpo --variant random      # A
modal run --detach modal_app.py::dpo --variant visual      # B
modal run --detach modal_app.py::dpo --variant taxonomy    # C

# progress, and the results back to your machine
modal volume get tadpo-vol /ckpt/dpo_visual_s42/log.jsonl -
modal volume get tadpo-vol /ckpt/dpo_visual_s42 ./dpo_visual_s42
```

DPO checkpoints are LoRA adapters trained on top of `sft_merged`, so they are merged into **`sft_merged`**, not
the base model (`--base-model`). Merged dirs and preds are named `<run>_<checkpoint>`.

```bash
# SFT val accuracy: the baseline the LR check compares against
modal run --detach modal_app.py::evaluate --model-path /vol/ckpt/sft_merged --tag sft --split val

# pick a DPO run's checkpoint on val (example: visual; use your variant everywhere), then test with the best one
modal run --detach modal_app.py::select_checkpoint --base-model /vol/ckpt/sft_merged --name select_dpo_visual_s42 \
    --checkpoints /vol/ckpt/dpo_visual_s42/checkpoint-100,/vol/ckpt/dpo_visual_s42/checkpoint-200,/vol/ckpt/dpo_visual_s42/checkpoint-300,/vol/ckpt/dpo_visual_s42/checkpoint-400,/vol/ckpt/dpo_visual_s42/checkpoint-500,/vol/ckpt/dpo_visual_s42/checkpoint-600,/vol/ckpt/dpo_visual_s42/checkpoint-675
modal run --detach modal_app.py::evaluate --model-path /vol/ckpt/select_merged/dpo_visual_s42_<best> --tag dpo_visual --split test
```

Use the tags `dpo_random`, `dpo_visual`, `dpo_taxonomy` for the test preds: `src/eval/summarize.py` looks for them.
Then copy the test preds into the repo: `modal volume get tadpo-vol /preds/dpo_visual__path__test.jsonl test_preds/`.

## Results (CPU, from `test_preds/`)

```bash
python src/eval/summarize.py --split test                  # results/master_results_test.csv, paired_bootstrap_test.csv, poster chart
python -m src.analysis.tree_distance --split test          # results/analysis_B_*_test.csv, B_tree_distance_test.png
python -m src.analysis.close_relatives --split test --cub /path/to/CUB_200_2011   # results/analysis_A_*_test.csv, figures/
```

## Bottleneck-paper benchmark (multiple choice, on Modal)

4 questions per test image (order, family, genus, species), 4 options each, from `data/mcq/`. `letter` is the
paper's own protocol (the model writes a letter); `path` picks, level by level, the option the model finds most likely as the next part of its path, which
is the fair reading for our models, trained to write the full path.

```bash
modal run --detach modal_app.py::mcq_evaluate --model-path Qwen/Qwen2.5-VL-3B-Instruct --tag pretrained --scoring letter
modal run --detach modal_app.py::mcq_evaluate --model-path /vol/ckpt/sft_merged --tag sft --scoring path
modal volume get tadpo-vol /preds/sft__mcq_path__test.jsonl test_preds/
python src/eval/mcq_metrics.py                             # results/mcq_results_test.csv, mcq_bootstrap_test.csv
```
