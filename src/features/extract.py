"""B2: one feature vector per image from the FROZEN Qwen2.5-VL-3B vision encoder.

For each image: run the vision tower + patch merger (the tokens the language model actually sees, 2048-d each)
and average them into one 2048-d vector.

Writes, for split in train/val/test:
    features/{split}.npy        float32 (n_images, 2048), row i = image splits[split][i]
    features/{split}_ids.json   the image ids in row order

Runs on a Mac (MPS), a Colab T4 or CPU. A split whose .npy already exists is skipped, so after an
interruption just run it again.

    python -m src.features.extract
"""
import numpy as np
import torch
from PIL import Image
from tqdm import tqdm
from transformers import Qwen2_5_VLForConditionalGeneration

from src.common import (
    CUB_DIR,
    FEATURES,
    MAX_PIXELS,
    MODEL_ID,
    load_images,
    load_processor,
    load_splits,
    write_json,
)

BATCH_SIZE = 8


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_vision_encoder(device):
    """Load the full model once, keep only the vision part (encoder + merger) in fp32.
    fp32 because the T4 has no bf16 and fp16 can overflow in this encoder."""
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(MODEL_ID, dtype=torch.bfloat16)
    visual = model.model.visual.float().to(device).eval()
    del model
    return visual


@torch.no_grad()
def embed(visual, processor, paths, device):
    images = [Image.open(p).convert("RGB") for p in paths]
    x = processor.image_processor(images=images, return_tensors="pt")
    out = visual(x["pixel_values"].to(device, torch.float32), grid_thw=x["image_grid_thw"].to(device))
    # pooler_output = merged tokens of all images back to back; each image has (t*h*w)/4 of them (2x2 merge)
    n_tokens = (x["image_grid_thw"].prod(dim=1) // 4).tolist()
    per_image = out.pooler_output.split(n_tokens)
    return torch.stack([t.mean(dim=0) for t in per_image]).float().cpu().numpy()


def main():
    FEATURES.mkdir(parents=True, exist_ok=True)
    splits = load_splits()
    images = load_images()
    device = pick_device()
    print("device:", device)
    processor = load_processor(MODEL_ID, MAX_PIXELS)
    visual = load_vision_encoder(device)

    for split in ["train", "val", "test"]:
        out_path = FEATURES / f"{split}.npy"
        if out_path.exists():
            print(f"{split}: already done, skipping")
            continue
        ids = splits[split]
        paths = [CUB_DIR / images[i]["image_path"] for i in ids]
        rows = []
        for start in tqdm(range(0, len(paths), BATCH_SIZE), desc=split):
            rows.append(embed(visual, processor, paths[start : start + BATCH_SIZE], device))
        feats = np.concatenate(rows).astype(np.float32)
        assert feats.shape[0] == len(ids) and np.isfinite(feats).all()
        write_json(ids, FEATURES / f"{split}_ids.json")
        np.save(out_path, feats)
        print(f"{split}: saved {feats.shape} to {out_path}")


if __name__ == "__main__":
    main()
