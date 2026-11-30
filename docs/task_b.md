# Task B: features, classifier, DPO code (+ DPO-visual run)

Owner: Smitha. Sources: `Taxonomy-Aware_DPO_Plan.md` §6–§11, Part A notebook (`682_Project_Data_and_pairs`).

## Status (Nov 29)

```
A: taxonomy/splits ──► B: features ──► B: classifier (5-fold cross-fit) ──► scores ──► A: pair files ──┐
                                                                                                       ├─► B: LR check ──► 3 DPO runs
C: SFT ──────────────────────────────────────────────────────────────────────────► ckpt/sft_merged ──┘
```
- Done: features, cross-fit scores, classifier+lookup baseline, DPO script (smoke-tested on Modal).
- A froze the real pair files on Nov 29 from B's scores (`pairs/MANIFEST.json` lists the score file's hash, and
  it matches). They are in the repo's `pairs/`; `prepare_data` copies them to the volume.
- SFT is done: C's merged final checkpoint (best of 4 on val) is on the volume at `/vol/ckpt/sft_merged`.
- LR check done Nov 29 (150 steps of DPO-random each, val species accuracy): SFT 82.67%, **lr 5e-6 83.50%**,
  lr 5e-5 61.17%. At 5e-5 the model invents genus and species names (valid paths 96.5% -> 30%, full path 26%).
  5e-6 is fixed in `src/train/dpo.py` (`DPO_LR`) for all three runs.

## Deliverables, in order

| # | What | Input | Output (Drive `MyDrive/tadpo/`) | GPU |
|---|------|-------|------|-----|
| 1 | GitHub repo + shared Drive folder | none | this repo | none |
| 2 | Image features from the **frozen** Qwen2.5-VL-3B vision encoder | `data/splits.json`, CUB images | `features/{train,val,test}.npy` (+ `_ids.json`) | T4 |
| 3 | Linear classifier, **5-fold cross-fit** on train | features | `scores/train_crossfit_logits.npy` (5394×200), `scores/train_crossfit_ids.json` | CPU |
| 4 | Classifier + lookup baseline | features, `taxonomy.json` | `preds/classifier__species_only__{val,test}.jsonl` | CPU |
| 5 | **DPO script** `src/train/dpo.py`, tested on the base model | `pairs/*.jsonl` | the script everyone uses | A100 |
| 6 | **LR check**: ~150 steps of DPO-**random** at 5e-6 and 5e-5 | `ckpt/sft_merged`, `pairs/random.jsonl` | the chosen LR for all three runs | A100 |
| 7 | Train **DPO-visual**, val-check every checkpoint, test-eval the best | `pairs/visual.jsonl` | `ckpt/dpo_visual_s42/`, `preds/dpo_visual_s42__*` | A100 |
| 8 | Analysis: distant mistakes + tree-distance charts | everyone's `test_preds/*__test.jsonl` | `results/`, figures | CPU |
| 9 | Poster: method diagram (SFT → 3 DPO), "why close relatives focus the species name" | — | poster section | — |

## Contracts I must meet (from A's notebook; A asserts on these)

- **Score file**: `float32`, shape `(len(splits["train"]), 200)` = (5394, 200). Row *i* = image
  `splits["train"][i]`. Column *c* = `class_id c+1`. Every row comes from a fold that **did not see that image**.
- A's sanity checks: finite values; top-1 on train > 5% (else rows/columns are misaligned);
  a warning above 97% (suggests the scores weren't really cross-fit).
- Also save `scores/train_crossfit_ids.json` = the image ids in row order; A checks it if present.
- **Pair file fields** B's DPO loader needs: `image_path`, `prompt`, `chosen`, `rejected`
  (plus `pair_id`, `image_id`). Ignore the extras (`slot`, `neg_rank`, `tree_distance`, ...).
  2 pairs/image → **10,788 pairs per variant**.
- **Preds format** (D's `src/eval/infer.py`): one row per image `{image_id, raw_output}`, file name
  `preds/{tag}__{mode}__{split}.jsonl`, mode `path` or `species_only`. Anything that reads preds parses
  `raw_output` with D's `TaxonomyEvaluator` (`src/eval/metrics.py`), so every table and chart scores the same way.
  The classifier baseline writes `raw_output` = the species name, i.e. the `species_only` format.

## How to run

| Step | Command | Where | Writes |
|---|---|---|---|
| 2. Features | `python -m src.features.extract` | Mac (MPS) or T4 | `features/{split}.npy`, `features/{split}_ids.json` |
| 3–4. Classifier | `python -m src.classifier.crossfit` | CPU | `scores/train_crossfit_logits.npy`, `scores/train_crossfit_ids.json`, `preds/classifier__species_only__{val,test}.jsonl` |
| 5–7. DPO (LR check, DPO-visual) | `modal run modal_app.py::dpo --variant ...` (LR fixed in `dpo.py`, see README) | Modal A100 | `ckpt/<name>/checkpoint-*`, `log.jsonl` |
| 8. Analysis | `python -m src.analysis.tree_distance --config configs/eval.yaml --split test` | CPU | `results/analysis_B_*_test.csv`, `results/B_tree_distance_test.{png,pdf}` |

`data/` is read from the repo. Locally, point the scripts at your copy of the Drive folder and CUB first:
```bash
export TADPO_ROOT="$HOME/Desktop/tadpo/tadpo 2" TADPO_CUB="$HOME/Desktop/tadpo_local/CUB_200_2011"
.venv/bin/python -m src.features.extract
```
Then upload `features/`, `scores/` and `preds/` to `MyDrive/tadpo/` (A builds the pair files from `scores/`).

## Running DPO on Modal

`modal_app.py::dpo` runs `src/train/dpo.py` on the same Modal app, image, GPU and volume (`tadpo-vol`) as C's
SFT. On the volume: `/vol/pairs`, `/vol/CUB_200_2011` (from `prepare_data`) and `/vol/ckpt/sft_merged` (from
`merge`). Commands are in the README ("How to run DPO on Modal").

**Measured on Nov 29** (real 3B model, batch 2): A100-80GB **9.6 s/step**, peak memory 9.2 GB (batch 8 was
slower: 12.6 s/step, so keep 2). L4: 26.5 s/step. A full run is 675 steps, about 2 h on an A100; the LR check
is 150 steps, about 25 min.

Safety built in (all tested): inputs, images and the pair file's MANIFEST hash are checked before the model
loads; checkpoints every 100 steps plus the last step; the volume is saved every minute; Modal retries a dead
container twice and the run resumes from the last *complete* checkpoint; resuming with different settings is
refused; re-running a finished run does nothing.

## Results so far (Nov 28, Mac M4)

- Features: 11,788 images in ~95 min on MPS (fp32), 2048-d.
- Classifier: best C = 0.03 (val top-1 83.8–85.2% across the grid, best inside it). Val top-1 **85.2%**.
  Cross-fit top-1 on train **83.4%** (close to val, as expected for held-out scoring). The score file passes all
  of A's section-6 checks.
- The real visual picks are already close relatives: of the top-2 wrong classes, 30% share the genus, 42% the
  family, 19% only the order, 10% nothing. (A's mock scores had only 9% same-genus.)
- Real `pairs/stats.csv` (Nov 29) confirms it: **70% of the taxonomy negatives are the same species as the visual
  picks** (`same_as_visual_pick` = 0.697). Mean tree distance of the wrong answer: random 6.9, visual 4.2,
  taxonomy 4.5. Taxonomy fell back to the visual picks for 27 of 5,394 images. Worth a line on the poster: the
  visual-vs-taxonomy comparison only differs on ~30% of the pairs.

## What was built, and why

**Features (2).** Only the vision tower + patch merger of Qwen2.5-VL-3B, in fp32, frozen. The merged tokens
(2048-d, the vectors the language model sees) are averaged into one vector per image. Same processor as
everyone (`load_processor(MODEL_ID, MAX_PIXELS)`, `max_pixels = 448*448`). Rows are in `splits[split]` order, and the ids file
lets every reader check that.

**Classifier (3, 4).** StandardScaler + logistic regression (scikit-learn). C is picked on val from
`C_GRID`; if the best C is at either end of the grid, widen it. Cross-fit: `StratifiedKFold(5, shuffle=True,
random_state=42)`, each fold scores the fifth it did not see. Baseline: one model on all of train, species looked
up in `taxonomy.json` for the full path (`valid=True`, `raw_output` = species name).

**DPO script (5).** TRL `DPOTrainer` with a PEFT LoRA config and `ref_model=None`, so the reference is the
SFT model (LoRA off). bf16, LoRA r=16 α=32 (dropout 0.05) on the modules in `configs/sft.yaml`, β=0.1, 1 epoch, batch 2 ×
accumulation 8 = 16, linear schedule with 10% warmup, gradient checkpointing, no truncation, a checkpoint every
100 steps plus the last step, resume on restart. 10,788 pairs / 16 = **675 steps** → checkpoints 100…600 and 675.
Same seed and dataset length → the same shuffle for all three variants.

Tested on the Mac with a tiny random Qwen2.5-VL: trains, saves, resumes; adapter weights
are on the language model only (no `visual` keys). The decoded training text is:
```
<|im_start|>system\nYou are a helpful assistant.<|im_end|>
<|im_start|>user\n<|vision_start|><|image_pad|>...<|vision_end|>Identify the bird ... Species: <species><|im_end|>
<|im_start|>assistant\nOrder: ...; Family: ...; Genus: ...; Species: ...<|im_end|>      <- loss only here
```

**LR check (6).** DPO-**random** only, 150 steps each at 5e-6 and 5e-5. Compare val species accuracy (D's eval)
with the SFT model and use the LR that clearly moves it for **all three** runs.

## Things teammates must match

- **Prompts (C's SFT, D's eval, DPO):** the processor's chat template with the default system prompt and the
  image *before* the prompt text, as in the block above. C's `build_messages()` produces the same text.
- **Processor, LoRA:** DPO follows the shared contracts in the README: `load_processor(MODEL_ID, MAX_PIXELS)`
  and the `lora` block, both read from `configs/sft.yaml` (`src/common.py`). The regex selects exactly the 252
  language-model modules and no vision modules (checked on the real model).
- **D:** DPO checkpoints are LoRA adapters on top of `ckpt/sft_merged`. Load with
  `PeftModel.from_pretrained(sft_model, ckpt_dir)`, or merge first if vLLM has trouble with LoRA.
- **Space:** each DPO checkpoint is ~0.4 GB (adapter + optimizer state), ~3 GB per run.

## Open questions for the team

1. **D**: the classifier baseline is `classifier__species_only__{split}.jsonl` and is a row in `summarize.py`.
2. **Everyone:** all three DPO runs use `modal_app.py::dpo` (same GPU, bf16, same settings; plan rule 2).
