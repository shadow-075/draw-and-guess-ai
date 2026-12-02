"""Download the first N *recognized* drawings of each category (raw stroke format).

Source: https://github.com/googlecreativelab/quickdraw-dataset  (full/raw/*.ndjson)
Each category file is hundreds of MB, so we STREAM it and stop after N lines
instead of downloading everything.

    python -m dataset.download_quickdraw --num-classes 50 --samples-per-class 4000
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from urllib.parse import quote

import requests

from sketchml.config import DATA_DIR, get_class_list

RAW_URL = "https://storage.googleapis.com/quickdraw_dataset/full/raw/{name}.ndjson"


def download_class(name: str, n: int, out_dir: Path, retries: int = 3) -> int:
    dest = out_dir / f"{name}.ndjson"
    if dest.exists() and sum(1 for _ in dest.open("rb")) >= n:
        return n  # already done
    url = RAW_URL.format(name=quote(name))
    for attempt in range(1, retries + 1):
        try:
            kept = 0
            tmp = dest.with_suffix(".part")
            with requests.get(url, stream=True, timeout=60) as r, tmp.open("wb") as f:
                r.raise_for_status()
                for line in r.iter_lines():
                    if not line:
                        continue
                    if not json.loads(line).get("recognized", False):
                        continue  # keep only drawings the original game's AI recognised
                    f.write(line + b"\n")
                    kept += 1
                    if kept >= n:
                        break  # leaving the `with` closes the connection early
            tmp.replace(dest)
            return kept
        except (requests.RequestException, json.JSONDecodeError) as e:
            print(f"  [{name}] attempt {attempt}/{retries} failed: {e}")
            time.sleep(2 * attempt)
    raise RuntimeError(f"Could not download '{name}'. Check your internet connection / category name.")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--num-classes", type=int, default=50, help="how many categories (default 50)")
    ap.add_argument("--class-names", type=str, default=None, help="comma separated override, e.g. 'cat,dog,sun'")
    ap.add_argument("--samples-per-class", type=int, default=4000)
    ap.add_argument("--out-dir", type=Path, default=DATA_DIR / "raw")
    args = ap.parse_args()

    names = get_class_list(args.num_classes, args.class_names.split(",") if args.class_names else None)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Downloading {len(names)} classes x {args.samples_per_class} drawings -> {args.out_dir}")
    for i, name in enumerate(names, 1):
        got = download_class(name, args.samples_per_class, args.out_dir)
        print(f"[{i:>3}/{len(names)}] {name:<14} {got} drawings")
    print("Done. Next: python -m dataset.preprocess")


if __name__ == "__main__":
    main()
