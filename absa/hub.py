"""Önerilen modeli (BERTurk, seed 42) Hugging Face Hub ile paylaşır.

  python -m absa.hub download   Hub'dan indirir ve runs/ altına koyar (Pipeline doğrudan kullanır)
  python -m absa.hub upload     yalnız proje sahibi: modelleri ve model kartını yükler
"""
import json
import shutil
import sys
import tempfile
from pathlib import Path

from . import ROOT
from .pipeline import run_path

REPO = "zeynepbkn01/berturk-absa-tr"
MODEL, SEED = "berturk", 42
CARD = ROOT / "docs" / "MODEL_CARD.md"


def local_paths():
    tags = json.loads((ROOT / "results" / "selection.json").read_text(encoding="utf-8"))["tags"]
    return {task: run_path(MODEL, task, SEED, tags[f"{MODEL}/{task}"]) for task in ("ate", "asc")}


def upload():
    from huggingface_hub import HfApi
    api = HfApi()
    api.create_repo(REPO, exist_ok=True)
    for task, path in local_paths().items():
        api.upload_folder(repo_id=REPO, folder_path=str(path), path_in_repo=task,
                          ignore_patterns=["training_args.bin"],
                          commit_message=f"{task.upper()} modeli (BERTurk, seed {SEED})")
    api.upload_file(path_or_fileobj=str(CARD), path_in_repo="README.md", repo_id=REPO,
                    commit_message="Model kartı")
    print(f"https://huggingface.co/{REPO}")


def download():
    from huggingface_hub import snapshot_download
    with tempfile.TemporaryDirectory() as folder:
        snapshot_download(REPO, local_dir=folder)
        for task, path in local_paths().items():
            if path.exists():
                print(f"{path} zaten var; atlandı")
                continue
            shutil.copytree(Path(folder) / task, path)
            print(f"{task} -> {path}")


if __name__ == "__main__":
    {"upload": upload, "download": download}[sys.argv[1] if len(sys.argv) > 1 else "download"]()
