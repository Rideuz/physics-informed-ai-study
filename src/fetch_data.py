"""Download and verify the versioned Kaggle input used in the report."""

import hashlib
import io
from pathlib import Path
from urllib.request import urlopen
from zipfile import ZipFile

URL = ("https://www.kaggle.com/api/v1/datasets/download/"
       "hridaym25/burgers-equation-dataset?datasetVersionNumber=1")
CHECKSUM = "f4d11e6798b8d29b6829984952b04adcc470d9bf70dd7e56c7985cd8e316c4bf"
FILE = Path("data/burgers_shock.mat")


def main():
    if FILE.is_file() and hashlib.sha256(FILE.read_bytes()).hexdigest() == CHECKSUM:
        print(f"Verified {FILE}")
        return
    with urlopen(URL, timeout=60) as response:
        archive = response.read()
    with ZipFile(io.BytesIO(archive)) as zipped:
        data = zipped.read(FILE.name)
    if hashlib.sha256(data).hexdigest() != CHECKSUM:
        raise ValueError("MAT file differs from the published experiment input")
    FILE.parent.mkdir(parents=True, exist_ok=True)
    FILE.write_bytes(data)
    print(f"Downloaded and verified {FILE}")


if __name__ == "__main__":
    main()
