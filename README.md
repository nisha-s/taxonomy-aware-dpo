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
- `src/train/dpo.py`: the one DPO script for all three variants
- `src/features/`, `src/classifier/`: vision-encoder features and the cross-fit classifier whose scores the pairs were built from
- `src/analysis/`: tree-distance chart and distant-mistake table
- `modal_app.py`: `prepare_data`, `train`, `merge`, `dpo`
- `docs/task_b.md`: Task B notes (features, classifier, DPO settings, results so far)

## Shared contracts

Eval and DPO must use these, not their own copies:

- from `src/common.py`: `PATH_PROMPT`, `build_messages`, `load_processor`, `norm`, `clean`
- LoRA target regex: `lora.target_modules_regex` in `configs/sft.yaml`, read it from there, don't hardcode
- max pixels: 200704 (448*448), `processor.max_pixels` in the config, pass it to `load_processor`
- species matching: `norm(pred)` against `norm()` of the species name and its `aliases` in `data/taxonomy.json`. `norm` drops hyphens, so "Black-footed" and "Black footed" only match through the aliases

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

## How to run DPO on Modal

Needs `/vol/ckpt/sft_merged` (from `merge` above) and `prepare_data` (copies `pairs/` to the volume). All three
runs use the same script and settings; only `--variant` changes. Each run writes its own `/vol/ckpt/<name>/`,
so different runs can go at the same time. Rerun the same command to resume.

```bash
# LR check: DPO-random only, 150 steps at each LR. Pick the LR on val accuracy, use it for all three runs
modal run --detach modal_app.py::dpo --variant random --lr 5e-6 --max-steps 150 --name lrcheck_random_lr5e-6
modal run --detach modal_app.py::dpo --variant random --lr 5e-5 --max-steps 150 --name lrcheck_random_lr5e-5

# full runs (675 steps, ~2 h each), written to /vol/ckpt/dpo_{variant}_s42
modal run --detach modal_app.py::dpo --variant visual --lr <picked lr>

# progress, and the results back to your machine
modal volume get tadpo-vol /ckpt/dpo_visual_s42/log.jsonl -
modal volume get tadpo-vol /ckpt/dpo_visual_s42 ./dpo_visual_s42
```

Checkpoints are LoRA adapters on top of `sft_merged`: load with `PeftModel.from_pretrained(sft_model, ckpt_dir)`.
