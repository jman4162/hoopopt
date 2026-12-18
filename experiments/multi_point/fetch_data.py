"""Download the pinned shot files into data/raw and verify their checksums.

This is the only code in the repo that uses the network. Run it by hand from the repo
root: ``uv run python experiments/multi_point/fetch_data.py``. Never import it from the
package or from tests.
"""

from __future__ import annotations

import urllib.request
from pathlib import Path

from hoopopt.data.provenance import PINNED_FILES, ProvenanceError, verify_file

RAW_DIR = Path(__file__).resolve().parents[2] / "data" / "raw"
SUBDIR = {"nba_data": "shufinskiy", "NBA_Shots_04_25": "domsamangy"}


def _present_and_verified(path: Path, sha256: str) -> bool:
    if not path.is_file():
        return False
    try:
        verify_file(path, sha256)
    except ProvenanceError:
        return False
    return True


def main() -> None:
    print(
        "These files mirror NBA.com data and are for local research use; "
        "NBA.com's terms of use apply."
    )
    for pin in PINNED_FILES:
        dest = RAW_DIR / SUBDIR[pin.source] / pin.filename
        if _present_and_verified(dest, pin.sha256):
            print(f"ok       {dest.relative_to(RAW_DIR)}")
            continue
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(dest.name + ".part")
        print(f"fetching {pin.url}")
        urllib.request.urlretrieve(pin.url, tmp)  # noqa: S310 - pinned https URLs only
        verify_file(tmp, pin.sha256)
        tmp.replace(dest)
        print(f"ok       {dest.relative_to(RAW_DIR)}")


if __name__ == "__main__":
    main()
