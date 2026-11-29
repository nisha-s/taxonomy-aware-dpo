# taxonomy-aware-dpo

LoRA fine-tuning of Qwen2.5-VL-3B-Instruct to output a bird's taxonomic path
(`Order: ...; Family: ...; Genus: ...; Species: ...`) for CUB-200-2011 images.

The supported way to run it is **Modal** (below), in bf16 on an A100.
`notebooks/colab_fallback.ipynb` is a Colab fallback only: it reads data and writes checkpoints on
Google Drive and uses `configs/sft.yaml`.

## Layout

- `src/sft.py`: LoRA SFT (settings in the config)
- `src/merge.py`: merges a LoRA checkpoint into the base model and checks the reloaded model
- `src/common.py`: prompt, image, processor and model helpers shared by all scripts
- `configs/sft.yaml`: config with Colab/Drive paths. `configs/sft_modal.yaml`: the same config with Modal Volume paths
- `data/`: small data files committed to the repo (`taxonomy.json`, `splits.json`, `images.csv`, `sft_train.jsonl`, `sft_val.jsonl`). CUB images are not in the repo; Modal downloads them.
- `modal_app.py`: Modal functions `prepare_data`, `train`, `merge`

## How to run SFT on Modal

Run everything from the repo root. Modal uploads your **local** `src/`, `configs/` and `data/` on each
run, so `git pull` first and run from a clean, committed checkout.

1. Install Modal in a virtual environment (not your system Python) and log in:
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install modal
   modal setup            # opens a browser to link your Modal account
   ```

2. Prepare the data (once, CPU only). This downloads CUB (~1.1 GB) into the Volume `tadpo-vol`,
   extracts it, copies `data/` into it, and checks the row and image counts. If you rerun it, the download and
   extraction are skipped, and `data/` is copied again, so rerun it whenever `data/` changes.
   ```bash
   modal run modal_app.py::prepare_data
   ```

3. Test run: 20 images, 20 steps, written to `/vol/ckpt/sft_limit_test`.
   ```bash
   modal run modal_app.py::train --limit 20
   ```
   Check the output for:
   - `[setup] GPU: NVIDIA A100 ..., compute capability (8, 0), precision: bf16`
   - the label-masking check (the decoded supervised tokens are only the answer + `<|im_end|>`)
   - `[trainable] OK: only language-model LoRA weights (fp32) are trainable; vision is frozen.`
   - finite losses. Seconds per step and peak memory are in `/vol/ckpt/sft_limit_test/train_log.csv`:
     ```bash
     modal volume get tadpo-vol /ckpt/sft_limit_test/train_log.csv .
     ```

   Then test the merge on that output:
   ```bash
   modal run modal_app.py::merge --sft-output-dir /vol/ckpt/sft_limit_test --checkpoint final --output-dir /vol/ckpt/sft_merged_limit_test
   ```
   Look for `reloaded model dtypes: {torch.bfloat16}` and a non-empty generated answer.

4. Full run. `--detach` keeps it running after you close the terminal:
   ```bash
   modal run --detach modal_app.py::train
   ```
   Follow it in the Modal dashboard (https://modal.com/apps) or stream the logs with `modal app logs -f tadpo`.
   If it fails or times out, run the same command again: `sft.py` resumes from the newest complete checkpoint in `/vol/ckpt/sft`.

5. Merge the final adapter (default paths from `configs/sft_modal.yaml`, output in `/vol/ckpt/sft_merged`):
   ```bash
   modal run modal_app.py::merge
   ```

6. Download outputs:
   ```bash
   modal volume ls tadpo-vol /ckpt
   modal volume get tadpo-vol /ckpt/sft_merged ./sft_merged
   ```
   Remove the test outputs when you no longer need them:
   `modal volume rm -r tadpo-vol /ckpt/sft_limit_test` (and `/ckpt/sft_merged_limit_test`).

To use a different GPU, change `GPU` at the top of `modal_app.py`. Any GPU with compute capability 8.0+
works with `precision: bf16`.
