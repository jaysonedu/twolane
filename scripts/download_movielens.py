"""Download MovieLens 100k if the network and GroupLens terms allow it.

Default demo and CI use data/sample/ and do not need this script.
MovieLens 100k is provided by GroupLens for research use:
https://grouplens.org/datasets/movielens/100k/
"""

from __future__ import annotations

import io
import zipfile
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "data" / "raw"
URL = "https://files.grouplens.org/datasets/movielens/ml-100k.zip"


def download() -> Path:
    DEST.mkdir(parents=True, exist_ok=True)
    target = DEST / "ml-100k"
    if (target / "u.data").exists():
        print(f"already present: {target}")
        return target

    print(f"downloading {URL}")
    with urlopen(URL, timeout=60) as response:
        payload = response.read()
    with zipfile.ZipFile(io.BytesIO(payload)) as archive:
        archive.extractall(DEST)
    print(f"extracted to {target}")
    return target


if __name__ == "__main__":
    download()
