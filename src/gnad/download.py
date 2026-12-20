"""Download the 10kGNAD train/test split."""

from __future__ import annotations

import argparse
import sys
import urllib.request
from pathlib import Path

from gnad.data import DEFAULT_DATA_DIR, sha256_of

BASE_URL = "https://raw.githubusercontent.com/tblock/10kGNAD/master"

# Recorded when the project was built, so a changed upstream file is reported and not silently used.
EXPECTED_SHA256 = {
    "train.csv": "e0c0fa6ffd83e351173a800b3879f8a1a31a97058ec8615bed8becfc475cc607",
    "test.csv": "68ba71a01919261f36b362b6a31e7fa34255dde102a5586db23d72eae2e41514",
}


def download(data_dir: Path, force: bool = False) -> None:
    data_dir.mkdir(parents=True, exist_ok=True)
    for name, expected in EXPECTED_SHA256.items():
        target = data_dir / name
        if target.exists() and not force:
            print(f"{target} already present, skipping download")
        else:
            url = f"{BASE_URL}/{name}"
            print(f"downloading {url}")
            request = urllib.request.Request(url, headers={"User-Agent": "gnad-downloader"})
            with urllib.request.urlopen(request, timeout=60) as response:
                target.write_bytes(response.read())

        actual = sha256_of(target)
        if actual != expected:
            raise SystemExit(
                f"{target}: SHA-256 is {actual}, expected {expected}. "
                "The upstream file changed or the download is corrupt."
            )
        print(f"{target} ok ({target.stat().st_size / 1e6:.1f} MB)")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--force", action="store_true", help="download even if files exist")
    args = parser.parse_args(argv)
    download(args.data_dir, force=args.force)
    return 0


if __name__ == "__main__":
    sys.exit(main())
