"""Read archived measurements in place and keep fresh results separate."""
import gzip
import hashlib
import json
from pathlib import Path


def read(path):
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as stream:
        return json.load(stream)


def check_inputs():
    # Cover both the saved measurements and the configs that define each shard.
    for line in Path("SHA256SUMS").read_text().splitlines():
        digest, filename = line.split(maxsplit=1)
        with open(filename, "rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                raise ValueError(f"Input checksum mismatch for {filename}")
