# CUB multiple-choice benchmark (Tan et al., "The LLM Bottleneck", CVPR 2026)

`CUB200_with_similar_choice.jsonl` is copied unchanged from
https://github.com/yuanqing-ai/LLM-Hierarchical-Consistency (MIT license, see `LICENSE_LLM-Hierarchical-Consistency`),
`data/annotations/similar_choices/`, commit `672495a3ca2ed4c90ea0c22604d83c9fc9cc6862` (the same commit
`data/taxonomy.json` was built from).

One line per CUB test image (all 5,794 = our `splits.json` test set). For each level (1 order, 2 family, 3 genus,
4 species) it has the answer and 4 options: the answer plus the 3 labels SigLIP finds most similar to the image.
`image` is an absolute path on the authors' machine; `src/eval/mcq_eval.py` maps it to our `image_id` by the part
after `images/`. Every answer path matches our taxonomy (checked).
