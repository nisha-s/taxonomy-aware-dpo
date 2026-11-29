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
- `modal_app.py`: `prepare_data`, `train`, `merge`, `select_checkpoint`, `evaluate`
- `requirements-eval.txt`: eval image (vllm pins its own torch/transformers)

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
