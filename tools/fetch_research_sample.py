"""Fetch the author's public back-view example with pinned provenance."""

import hashlib
from pathlib import Path
from urllib.request import urlopen

REVISION = "3aad1b98b5b744afb0100418e95892a5b0c23865"
URL = f"https://raw.githubusercontent.com/asigatchov/fast-volleyball-tracking-inference/{REVISION}/examples/gtu_20250316_002.mp4"
SHA256 = "d92c2e1b3014efd51c62e917488366d8804b225ed4aaad77c025d5af914f7a80"


def main():
    destination = (
        Path(__file__).resolve().parents[1] / "sample_data/research_backview.mp4"
    )
    temporary = destination.with_suffix(".download")
    digest = hashlib.sha256()
    try:
        with urlopen(URL, timeout=60) as response, temporary.open("wb") as file:
            total = 0
            while block := response.read(1024 * 1024):
                total += len(block)
                if total > 30 * 1024 * 1024:
                    raise ValueError("Sample exceeds the expected download limit.")
                file.write(block)
                digest.update(block)
        if digest.hexdigest() != SHA256:
            raise ValueError(
                "Sample checksum mismatch; downloaded bytes were not accepted."
            )
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)
    print(destination)


if __name__ == "__main__":
    main()
