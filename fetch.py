"""Fetch public model weights and dataset splits, with pinned source revisions."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import urllib.request
import shutil

QQP = "datasets/nyu-mll/glue/resolve/bcdcba79d07bc864c1c254ccfcedcce55bcc9a8c/qqp/"
PAWS = "datasets/google-research-datasets/paws/resolve/161ece9501cf0a11f3e48bd356eaa82de46d6a09/labeled_final/"
models = {
    "tiny": "google/bert_uncased_L-2_H-128_A-2/resolve/30b0a37ccaaa32f332884b96992754e246e48c5f/",
    "base": "google-bert/bert-base-uncased/resolve/86b5e0934494bd15c9632b12f734a8a67f723594/",
}


def fetch(item):
    dest, url = item
    path = Path("data") / dest
    path.parent.mkdir(exist_ok=True, parents=True)
    if path.exists():
        return
    temp = path.with_suffix(".partial")
    with urllib.request.urlopen(
        "https://huggingface.co/" + url, timeout=120
    ) as r, temp.open("wb") as f:
        shutil.copyfileobj(r, f)
    temp.replace(path)
    print(path, path.stat().st_size, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", choices=models, default="tiny")
    model = parser.parse_args().model
    files = [
        (model + "/" + name, models[model] + name)
        for name in ("model.safetensors", "config.json", "vocab.txt")
    ]
    for ds, root, splits in [
        ("qqp", QQP, ["train", "validation"]),
        ("paws", PAWS, ["test", "validation"]),
    ]:
        for split in splits:
            files.append(
                (f"{ds}_{split}.parquet", root + split + "-00000-of-00001.parquet")
            )
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(fetch, files))
