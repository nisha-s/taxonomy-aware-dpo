"""Run SFT on Modal (modal.com): data preparation, training and merging.

Everything persistent lives on the Modal Volume "tadpo-vol", mounted at /vol in every function:
  /vol/raw/CUB_200_2011.tgz   downloaded once by prepare_data
  /vol/CUB_200_2011/          extracted CUB images (cub_root in configs/sft_modal.yaml)
  /vol/data/                  copy of the repo's data/ folder (sft_train.jsonl, sft_val.jsonl, ...)
  /vol/hf_cache/              Hugging Face cache (HF_HOME), so the model weights download only once
  /vol/ckpt/                  SFT checkpoints, logs and merged models

The code (src/, configs/, data/) comes from your local checkout of the repo: Modal copies it into
the container on every run. So commit + pull first, and run from the repo root.

Commands (from the repo root, with modal installed and `modal setup` done):
  modal run modal_app.py::prepare_data          # download CUB, copy data/ into the Volume (run once)
  modal run modal_app.py::train --limit 20      # quick test run: 20 images, 20 steps
  modal run --detach modal_app.py::train        # full run; --detach keeps it going if your laptop sleeps
  modal run modal_app.py::merge --sft-output-dir /vol/ckpt/sft_limit_test --checkpoint final --output-dir /vol/ckpt/sft_merged_limit_test
  modal run modal_app.py::merge                 # merge the real run (paths from configs/sft_modal.yaml)

Written against modal 1.6.4.
"""

import json
import os
import shutil
import subprocess
import urllib.request
from pathlib import Path

import modal

# ---------------------------------------------------------------------------
# Settings
# ---------------------------------------------------------------------------

# GPU for train and merge. "A100-40GB" supports bf16. To use another GPU, change it here
# (e.g. "A100-80GB", "L40S", "H100"); any GPU with compute capability 8.0+ supports bf16.
GPU = "A100-40GB"

LOCAL_REPO = Path(__file__).parent  # the repo root on your machine
REMOTE_REPO = "/root/tadpo"         # where the repo's src/, configs/ and data/ go in the container
VOLUME_PATH = "/vol"

CUB_URL = "https://data.caltech.edu/records/65de6-vp158/files/CUB_200_2011.tgz?download=1"
CUB_TGZ = f"{VOLUME_PATH}/raw/CUB_200_2011.tgz"
CUB_ROOT = f"{VOLUME_PATH}/CUB_200_2011"
CUB_NUM_IMAGES = 11788
DATA_DIR = f"{VOLUME_PATH}/data"
EXPECTED_ROWS = {"sft_train.jsonl": 5394, "sft_val.jsonl": 600}

# ---------------------------------------------------------------------------
# App, Volume and container image
# ---------------------------------------------------------------------------

app = modal.App("tadpo")

# Persistent storage shared by all functions. Created on first use.
volume = modal.Volume.from_name("tadpo-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    # PyTorch from PyPI: its Linux wheels include CUDA, so no CUDA base image is needed.
    # Pinned to the versions used for the local CPU dtype check (transformers 5.24 needs torch>=2.6).
    .pip_install("torch==2.15.0", "torchvision==0.29.2")
    .pip_install_from_requirements(str(LOCAL_REPO / "requirements.txt"))
    # Hugging Face downloads go to the Volume, so Qwen2.5-VL-3B is downloaded once, not every run.
    .env({"HF_HOME": f"{VOLUME_PATH}/hf_cache"})
    # The repo's code and small data files. Modal 1.x requires add_local_* to be the last image steps;
    # they are copied in when a container starts, so editing them does not rebuild the image.
    .add_local_dir(LOCAL_REPO / "src", f"{REMOTE_REPO}/src", ignore=["**/__pycache__"])
    .add_local_dir(LOCAL_REPO / "configs", f"{REMOTE_REPO}/configs")
    .add_local_dir(LOCAL_REPO / "data", f"{REMOTE_REPO}/data")
)


def count_lines(path):
    """Number of non-empty lines in a text file."""
    with open(path) as f:
        return sum(1 for line in f if line.strip() != "")


# ---------------------------------------------------------------------------
# 1. Data preparation (CPU only)
# ---------------------------------------------------------------------------

@app.function(image=image, volumes={VOLUME_PATH: volume}, timeout=2 * 60 * 60)
def prepare_data():
    """Download + extract CUB into the Volume and copy the repo's data/ folder next to it."""
    # --- Download CUB (about 1.1 GB), unless it is already on the Volume ---
    if os.path.exists(CUB_TGZ):
        print(f"[prepare] {CUB_TGZ} already exists, skipping download")
    else:
        os.makedirs(os.path.dirname(CUB_TGZ), exist_ok=True)
        partial = CUB_TGZ + ".partial"
        print(f"[prepare] downloading {CUB_URL}")
        urllib.request.urlretrieve(CUB_URL, partial)
        # Rename only after the download finished, so a broken download is never "already there".
        os.rename(partial, CUB_TGZ)
        print(f"[prepare] downloaded {os.path.getsize(CUB_TGZ) / 1e9:.2f} GB")

    # --- Extract, unless a complete extraction is already there ---
    images_txt = os.path.join(CUB_ROOT, "images.txt")
    if os.path.exists(images_txt) and count_lines(images_txt) == CUB_NUM_IMAGES:
        print(f"[prepare] {CUB_ROOT} already extracted, skipping")
    else:
        print(f"[prepare] extracting to {VOLUME_PATH}")
        # The archive contains a top-level CUB_200_2011/ folder (and attributes.txt).
        subprocess.run(["tar", "-xzf", CUB_TGZ, "-C", VOLUME_PATH], check=True)
    num_images = count_lines(images_txt)
    assert num_images == CUB_NUM_IMAGES, f"images.txt has {num_images} lines, expected {CUB_NUM_IMAGES}"

    # --- Copy the repo's data/ into the Volume (overwrites, so the Volume matches GitHub) ---
    shutil.copytree(f"{REMOTE_REPO}/data", DATA_DIR, dirs_exist_ok=True)
    print(f"[prepare] copied data/ to {DATA_DIR}: {sorted(os.listdir(DATA_DIR))}")
    for name, expected in EXPECTED_ROWS.items():
        rows = count_lines(os.path.join(DATA_DIR, name))
        assert rows == expected, f"{name} has {rows} rows, expected {expected}"
        print(f"[prepare] {name}: {rows} rows (OK)")

    # Every image the SFT data refers to must exist (catches a wrong cub_root / image_path).
    missing = []
    for name in EXPECTED_ROWS:
        with open(os.path.join(DATA_DIR, name)) as f:
            for line in f:
                if line.strip() != "":
                    image_path = json.loads(line)["image_path"]
                    if not os.path.exists(os.path.join(CUB_ROOT, image_path)):
                        missing.append(image_path)
    assert not missing, f"{len(missing)} images are missing, e.g. {missing[:3]}"
    print("[prepare] all SFT images found")

    volume.commit()  # make the files visible to the train/merge containers
    print("[prepare] done, Volume committed")


# ---------------------------------------------------------------------------
# 2. SFT training (GPU)
# ---------------------------------------------------------------------------

def run_and_commit(cmd):
    """Run a command in the repo folder, ALWAYS commit the Volume afterwards, then fail if it failed.

    Committing even after a failure keeps the checkpoints written so far, so rerunning resumes.
    """
    print("[modal] running:", " ".join(cmd))
    try:
        result = subprocess.run(cmd, cwd=REMOTE_REPO)
    finally:
        volume.commit()
        print("[modal] Volume committed")
    if result.returncode != 0:
        raise RuntimeError(f"Command failed with exit code {result.returncode}: {' '.join(cmd)}")


@app.function(image=image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=12 * 60 * 60)
def train(limit: int | None = None):
    """Run src/sft.py with configs/sft_modal.yaml.

    sft.py resumes from the newest complete checkpoint in its output folder, so after a crash or
    timeout just run the same command again. (--limit runs use a separate output folder.)
    """
    cmd = ["python", "src/sft.py", "--config", "configs/sft_modal.yaml"]
    if limit is not None:
        cmd += ["--limit", str(limit)]
    run_and_commit(cmd)


# ---------------------------------------------------------------------------
# 3. Merge LoRA into the base model (GPU)
# ---------------------------------------------------------------------------

@app.function(image=image, gpu=GPU, volumes={VOLUME_PATH: volume}, timeout=60 * 60)
def merge(checkpoint: str | None = None, sft_output_dir: str | None = None, output_dir: str | None = None):
    """Run src/merge.py. Arguments left out fall back to configs/sft_modal.yaml."""
    cmd = ["python", "src/merge.py", "--config", "configs/sft_modal.yaml"]
    if checkpoint is not None:
        cmd += ["--checkpoint", checkpoint]
    if sft_output_dir is not None:
        cmd += ["--sft-output-dir", sft_output_dir]
    if output_dir is not None:
        cmd += ["--output-dir", output_dir]
    run_and_commit(cmd)


# ---------------------------------------------------------------------------
# Default entrypoint: `modal run modal_app.py` only prints the commands, so it never starts a GPU.
# ---------------------------------------------------------------------------

@app.local_entrypoint()
def main():
    print(__doc__)
