"""Extract fixed MP-DocVQA pages and create small nonzero PEFT checkpoints."""
import argparse
import ast
import hashlib
import io
import json
from pathlib import Path

import pyarrow.parquet as pq
import torch
from PIL import Image
from safetensors.torch import save_file


def prepare_pages(shard, out, limit=176):
    out.mkdir(parents=True, exist_ok=True)
    records, seen = [], set()
    for batch in pq.ParquetFile(shard).iter_batches(batch_size=1):
        row = batch.to_pylist()[0]
        page_ids = ast.literal_eval(row["page_ids"])
        for i, page_id in enumerate(page_ids, 1):
            item = row.get(f"image_{i}")
            if not item or not item["bytes"] or page_id in seen:
                continue
            seen.add(page_id)
            original = item["bytes"]
            im = Image.open(io.BytesIO(original)).convert("RGB")
            original_size = im.size
            im.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            path = out / f"{len(records):03d}.png"
            im.save(path)
            records.append(dict(file=path.name, page_id=page_id, question_id=row["questionId"],
                                original_size=original_size, size=im.size,
                                source_sha256=hashlib.sha256(original).hexdigest(),
                                sha256=hashlib.sha256(path.read_bytes()).hexdigest()))
            if len(records) == limit:
                (out / "manifest.json").write_text(json.dumps(records, indent=2))
                return
    raise ValueError(f"Only {len(records)} unique pages in shard")


def adapters(root, family):
    if family == "qwen":
        language = ("model.layers.0.self_attn.q_proj", 2048, 2048)
        vision = ("visual.blocks.0.attn.qkv", 1280, 3840)
    else:
        language = ("language_model.model.layers.0.self_attn.q_proj", 1536, 1536)
        vision = ("vision_model.encoder.layers.0.attn.qkv", 1024, 3072)
    connector = ("visual.merger.mlp.2", 5120, 2048) if family == "qwen" else ("mlp1.3", 1536, 1536)
    unknown = ("unmapped_branch.q_proj", language[1], language[2])
    for name, target, seed in (("A", language, 17), ("B", language, 31), ("V", vision, 47),
                               ("C", connector, 53), ("U", unknown, 59)):
        module, in_dim, out_dim = target
        rank = 8
        rng = torch.Generator(device="cpu").manual_seed(seed)
        prefix = "base_model.model." + module
        tensors = {prefix + ".lora_" + side + ".weight":
                   (torch.randn(shape, generator=rng) * 0.035).bfloat16()
                   for side, shape in (("A", (rank, in_dim)), ("B", (out_dim, rank)))}
        path = root / family / name
        path.mkdir(parents=True, exist_ok=True)
        save_file(tensors, str(path / "adapter_model.safetensors"))
        (path / "adapter_config.json").write_text(json.dumps(dict(
            peft_type="LORA", task_type="CAUSAL_LM", r=rank, lora_alpha=rank,
            lora_dropout=0, bias="none", target_modules=[module.split(".")[-1]],
            inference_mode=True)))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--inputs", type=Path, default=Path("inputs"))
    args = p.parse_args()
    prepare_pages(args.inputs / "pages.parquet", args.inputs / "pages")
    for family in ("qwen", "internvl"):
        adapters(args.inputs / "adapters", family)
