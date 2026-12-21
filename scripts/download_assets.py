"""
Download MoE-LUT models and datasets directly into a persistent HF cache directory
(designed for Google Drive on Colab: `/content/drive/MyDrive/MoE_LUT_Experiment/hf_cache`).

Supports:
- Free disk space check before downloading
- Resumable `snapshot_download` with optional `hf_transfer` acceleration
- Selective download by stage (`stage1_olmoe`, `stage2_qwen15`, `stage3_qwen30b`)
"""

from __future__ import annotations

import argparse
import os
import shutil
from typing import Dict, List

STAGE_MODELS: Dict[str, Dict[str, object]] = {
    "stage1_olmoe": {
        "repo_id": "allenai/OLMoE-1B-7B-0924-Instruct",
        "approx_gb": 14.0,
    },
    "stage2_qwen15": {
        "repo_id": "Qwen/Qwen1.5-MoE-A2.7B-Chat",
        "approx_gb": 29.0,
    },
    "stage3_qwen30b": {
        "repo_id": "Qwen/Qwen3-30B-A3B",
        "approx_gb": 61.0,
    },
}

DEFAULT_DATASETS: List[str] = [
    "b-mc2/sql-create-context",
]


def check_disk_space(target_dir: str, required_gb: float) -> None:
    os.makedirs(target_dir, exist_ok=True)
    usage = shutil.disk_usage(target_dir)
    free_gb = usage.free / (1024 ** 3)
    total_gb = usage.total / (1024 ** 3)
    print(f"[Disk Check] Path: {target_dir}")
    print(f"[Disk Check] Free: {free_gb:.1f} GB / Total: {total_gb:.1f} GB | Estimated needed: ~{required_gb:.1f} GB")
    if free_gb < required_gb + 2.0:
        print(
            f"[WARNING] Available space ({free_gb:.1f} GB) may be insufficient for all selected models "
            f"(~{required_gb:.1f} GB). Consider downloading Stage 1 & 2 first or freeing Drive space."
        )


def download_all(
    cache_dir: str,
    stages: List[str],
    datasets_list: List[str],
    hf_token: str | None = None,
) -> None:
    os.makedirs(cache_dir, exist_ok=True)
    os.environ["HF_HOME"] = cache_dir
    os.environ["HF_HUB_CACHE"] = os.path.join(cache_dir, "hub")
    os.environ["HF_DATASETS_CACHE"] = os.path.join(cache_dir, "datasets")
    os.environ["HF_HUB_ENABLE_HF_TRANSFER"] = "1"

    required_gb = sum(float(STAGE_MODELS[s]["approx_gb"]) for s in stages if s in STAGE_MODELS) + 0.5
    check_disk_space(cache_dir, required_gb)

    from datasets import load_dataset
    from huggingface_hub import snapshot_download

    # 1. Download datasets
    for ds_name in datasets_list:
        print(f"\n[Dataset] Downloading {ds_name} -> {os.environ['HF_DATASETS_CACHE']} ...")
        ds = load_dataset(ds_name, cache_dir=os.environ["HF_DATASETS_CACHE"])
        print(f"[Dataset] Ready: {ds_name} (splits={list(ds.keys())})")

    # 2. Download models
    for stage_key in stages:
        if stage_key not in STAGE_MODELS:
            print(f"[Skip] Unknown stage: {stage_key}")
            continue
        info = STAGE_MODELS[stage_key]
        repo_id = str(info["repo_id"])
        print(
            f"\n[Model] Downloading {stage_key}: {repo_id} (~{info['approx_gb']} GB) "
            f"-> {os.environ['HF_HUB_CACHE']} ..."
        )
        local_path = snapshot_download(
            repo_id=repo_id,
            cache_dir=os.environ["HF_HUB_CACHE"],
            token=hf_token,
            ignore_patterns=["*.msgpack", "*.h5", "original/*"],
        )
        print(f"[Model] Cached at: {local_path}")

    print("\n✅ All selected models and datasets are downloaded and cached in Google Drive!")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Download MoE-LUT models and datasets to HF cache")
    parser.add_argument(
        "--cache_dir",
        type=str,
        default="/content/drive/MyDrive/MoE_LUT_Experiment/hf_cache",
        help="Target HF_HOME cache directory",
    )
    parser.add_argument(
        "--stages",
        nargs="+",
        default=["stage1_olmoe", "stage2_qwen15", "stage3_qwen30b"],
        choices=list(STAGE_MODELS.keys()),
        help="Model stages to download",
    )
    parser.add_argument(
        "--datasets",
        nargs="*",
        default=DEFAULT_DATASETS,
        help="HuggingFace dataset IDs to pre-cache",
    )
    parser.add_argument("--hf_token", type=str, default=None, help="Optional HF access token")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    download_all(
        cache_dir=args.cache_dir,
        stages=args.stages,
        datasets_list=args.datasets,
        hf_token=args.hf_token,
    )
