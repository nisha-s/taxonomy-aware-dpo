"""Helpers shared by sft.py, merge.py and (later) evaluation / DPO scripts.

Keeping prompt construction, image loading and processor settings in ONE place means
training and evaluation cannot silently drift apart (e.g. different max_pixels).
"""

import datetime
import json
import os
import re
import subprocess
import sys
import unicodedata

import torch
import yaml
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

# Folder that contains src/ and configs/ (used to find the git repo).
REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


# same string as the "prompt" field of every row in data/sft_*.jsonl. sft.py reads it from the rows;
# eval and dpo use this constant.
PATH_PROMPT = (
    "Identify the bird in this image. Answer with its full taxonomic classification in exactly this "
    "format: Order: <order>; Family: <family>; Genus: <genus>; Species: <species>"
)

# species-only baseline (eval "species_only" mode); metrics.py looks the path up in taxonomy.json
SPECIES_PROMPT = "Identify the bird in this image. Answer with only its species name."


# ---------------------------------------------------------------------------
# Config and data
# ---------------------------------------------------------------------------

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def load_jsonl(path, limit=None):
    """Read a .jsonl file into a list of dicts. If limit is set, keep only the first `limit` rows."""
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line == "":
                continue
            rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def load_image(cub_root, image_path):
    """Open one CUB image as RGB. image_path is relative to the CUB root folder."""
    full_path = os.path.join(cub_root, image_path)
    with Image.open(full_path) as img:
        # convert() returns a new, fully loaded image, so it is safe to use after the file closes.
        return img.convert("RGB")


def build_messages(prompt, answer=None):
    """Build the chat in the format the Qwen2.5-VL chat template expects.

    User turn: one image placeholder + the text prompt.
    Assistant turn (only when `answer` is given, i.e. for training): the taxonomic path.

    The {"type": "image"} entry is only a placeholder. The chat template turns it into
    <|vision_start|><|image_pad|><|vision_end|>, and the processor later expands
    <|image_pad|> into one token per image patch group for the actual PIL image we pass.
    """
    user_turn = {
        "role": "user",
        "content": [
            {"type": "image"},
            {"type": "text", "text": prompt},
        ],
    }
    messages = [user_turn]
    if answer is not None:
        assistant_turn = {
            "role": "assistant",
            "content": [{"type": "text", "text": answer}],
        }
        messages.append(assistant_turn)
    return messages


# ---------------------------------------------------------------------------
# Name normalization: exactly what data/taxonomy.json was built with
# ---------------------------------------------------------------------------

def clean(s):
    s = unicodedata.normalize("NFKC", str(s)).replace("\u2019", "'").replace("\u2018", "'")
    return re.sub(r"\s+", " ", s).strip()


def norm(s):
    # drops hyphens without a space ("black-footed" -> "blackfooted"), so compare against the
    # species name AND its aliases in taxonomy.json ("black footed")
    s = clean(s).lower().replace("_", " ")
    s = re.sub(r"[^\w\s]", "", s)
    return re.sub(r"\s+", " ", s).strip()


# ---------------------------------------------------------------------------
# Model and processor
# ---------------------------------------------------------------------------

def get_max_pixels(image_processor):
    """Read the max_pixels value the image processor will actually use.

    transformers 5.x stores it as size["longest_edge"] (a SizeDict or dict);
    older 4.x versions stored it as image_processor.max_pixels.
    """
    size = getattr(image_processor, "size", None)
    if isinstance(size, dict) and "longest_edge" in size:
        return size["longest_edge"]
    if size is not None and getattr(size, "longest_edge", None) is not None:
        return size.longest_edge
    return getattr(image_processor, "max_pixels", None)


def load_processor(name_or_path, max_pixels):
    """Load the Qwen2.5-VL processor with our max_pixels and verify the setting took effect.

    Note (transformers 5.24.1): this prints a FutureWarning saying max_pixels is deprecated in
    favour of size={"longest_edge": ...}. Do NOT switch: we tested it, and passing size= to
    from_pretrained is silently ignored (the cap stays at the 12.8M-pixel default), while
    max_pixels= works. The check below catches either failure.
    """
    processor = AutoProcessor.from_pretrained(name_or_path, max_pixels=max_pixels)
    actual = get_max_pixels(processor.image_processor)
    if actual != max_pixels:
        raise ValueError(
            f"Processor max_pixels is {actual}, expected {max_pixels}. "
            "The transformers API for this setting may have changed; check get_max_pixels()."
        )
    print(f"[processor] max_pixels = {actual} (= {int(actual ** 0.5)}^2)")
    return processor


def get_torch_dtype(precision):
    """Map the config's `precision` string to a torch dtype.

    "fp16" is for GPUs without bf16 support (e.g. T4); "bf16" is for L4/A100 and newer.
    """
    if precision == "fp16":
        return torch.float16
    if precision == "bf16":
        return torch.bfloat16
    raise ValueError(f'precision must be "fp16" or "bf16", got {precision!r}')


def load_model(name_or_path, attn_implementation, precision):
    """Load Qwen2.5-VL with its weights in the given precision ("fp16" or "bf16"). No quantization."""
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        name_or_path,
        dtype=get_torch_dtype(precision),  # `dtype` replaced the older `torch_dtype` argument
        attn_implementation=attn_implementation,
    )
    return model


@torch.no_grad()
def generate_answer(model, processor, image, prompt, max_new_tokens):
    """Greedy-decode an answer for one image. Uses exactly the same prompt format as training."""
    text = processor.apply_chat_template(
        build_messages(prompt), tokenize=False, add_generation_prompt=True
    )
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)
    output_ids = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    # generate() returns prompt + new tokens; keep only the new tokens.
    prompt_length = inputs["input_ids"].shape[1]
    new_tokens = output_ids[0, prompt_length:]
    return processor.tokenizer.decode(new_tokens, skip_special_tokens=True).strip()


# ---------------------------------------------------------------------------
# Reproducibility info
# ---------------------------------------------------------------------------

def get_git_info():
    """Return (commit_hash, has_uncommitted_changes). Falls back to 'unknown' outside a git repo."""
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        status = subprocess.check_output(
            ["git", "status", "--porcelain"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
        return commit, status != ""
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown", None


def write_run_info(output_dir, config, extra=None):
    """Save config, git commit, GPU name and library versions next to the outputs.

    One file per session (timestamped), so resumed runs keep a record of every session.
    """
    import peft
    import transformers

    commit, dirty = get_git_info()
    info = {
        "timestamp": datetime.datetime.now().isoformat(timespec="seconds"),
        "command": " ".join(sys.argv),
        "git_commit": commit,
        "git_uncommitted_changes": dirty,
        "gpu_name": torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none",
        "versions": {
            "python": sys.version.split()[0],
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "peft": peft.__version__,
        },
        "config": config,
    }
    if extra is not None:
        info.update(extra)

    info_dir = os.path.join(output_dir, "run_info")
    os.makedirs(info_dir, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(info_dir, f"session_{stamp}.json")
    with open(path, "w") as f:
        json.dump(info, f, indent=2)
    print(f"[run info] wrote {path}")
    print(f"[run info] git commit {commit} (uncommitted changes: {dirty}), GPU: {info['gpu_name']}")
    return info
