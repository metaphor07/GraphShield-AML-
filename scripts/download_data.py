from __future__ import annotations

import argparse
import zipfile
from pathlib import Path

import requests

BASE_URL = "https://data.pyg.org/datasets/elliptic"
FILES = ["elliptic_txs_features.csv", "elliptic_txs_edgelist.csv", "elliptic_txs_classes.csv"]


def download_and_extract(filename: str, output: Path) -> None:
    target = output / filename
    if target.exists():
        print(f"exists: {target}")
        return
    url = f"{BASE_URL}/{filename}.zip"
    archive_path = output / f"{filename}.zip"
    print(f"downloading {url}")
    with requests.get(url, stream=True, timeout=(30, 300)) as response:
        response.raise_for_status()
        with archive_path.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    handle.write(chunk)
    print(f"extracting {archive_path}")
    with zipfile.ZipFile(archive_path) as archive:
        archive.extractall(output)
    archive_path.unlink(missing_ok=True)
    if not target.exists():
        raise RuntimeError(f"Expected file was not extracted: {target}")
    print(f"saved: {target}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download the official Elliptic files from PyG's dataset mirror")
    parser.add_argument("--output", type=Path, default=Path("data/raw/elliptic"))
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    for filename in FILES:
        download_and_extract(filename, args.output)


if __name__ == "__main__":
    main()
