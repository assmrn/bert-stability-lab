"""Prepare the exact QQP and PAWS-Wiki Parquet splits for this project."""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tempfile
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent


def verify(path, spec):
    if path.stat().st_size != spec["bytes"]:
        raise ValueError(f"{path.name} has an unexpected size")
    with path.open("rb") as f:
        digest = hashlib.file_digest(f, "sha256").hexdigest()
    if digest != spec["sha256"]:
        raise ValueError(f"{path.name} failed the SHA-256 check")


def prepare(name, spec, offline):
    path = ROOT / name
    if path.parent != ROOT or path.suffix != ".parquet":
        raise ValueError("Unexpected manifest path")
    if path.exists() or path.is_symlink():
        verify(path, spec)
    elif offline:
        raise FileNotFoundError(f"{name} is missing")
    else:
        print(f"Downloading {name} …", flush=True)
        with tempfile.TemporaryDirectory(dir=ROOT) as temp:
            partial = Path(temp) / name
            with urlopen(spec["url"], timeout=120) as r, partial.open("wb") as f:
                shutil.copyfileobj(r, f)
            verify(partial, spec)
            partial.replace(path)
    print(f"Verified {name} ({spec['rows']:,} rows)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--validation-only",
        action="store_true",
        help="Prepare just the two validation files used by Step 2",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify local files without accessing the network",
    )
    args = parser.parse_args()
    manifest = json.loads((ROOT / "manifest.json").read_text(encoding="utf-8"))
    for name, spec in manifest.items():
        if args.validation_only and not name.endswith("_validation.parquet"):
            continue
        try:
            prepare(name, spec, args.check)
        except (OSError, ValueError) as exc:
            parser.exit(
                1,
                f"{name}: {exc}. Existing files were left in place. "
                "Check local copies and the source links in data/README.md.\n",
            )


if __name__ == "__main__":
    main()
