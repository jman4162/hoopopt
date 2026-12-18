"""Pinned raw-file registry and sha256 verification. No network access here."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path


class ProvenanceError(ValueError):
    """A file's sha256 does not match its pin."""


@dataclass(frozen=True)
class PinnedFile:
    source: str
    season: str
    url: str
    filename: str
    sha256: str


PINNED_FILES: tuple[PinnedFile, ...] = (
    PinnedFile(
        "nba_data",
        "2020-21",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/shotdetail_2020.tar.xz",
        "shotdetail_2020.tar.xz",
        "02916ac0a4a0c8dcb1e115ed08ddb49b360305f98f4882c8933a2998b747487d",
    ),
    PinnedFile(
        "nba_data",
        "2021-22",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/shotdetail_2021.tar.xz",
        "shotdetail_2021.tar.xz",
        "5b56b6833d179fdef9c76223064c7923717b1add83570becf494a3f1d0a785f2",
    ),
    PinnedFile(
        "nba_data",
        "2022-23",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/shotdetail_2022.tar.xz",
        "shotdetail_2022.tar.xz",
        "62533f4e444ef0fc3354cdf6bbc04e249eb14ba9f444e6cd247c3e95d235e46d",
    ),
    PinnedFile(
        "nba_data",
        "2023-24",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/shotdetail_2023.tar.xz",
        "shotdetail_2023.tar.xz",
        "303e71f967c199568b345cd73a75e595f1f99532cca3e6ce59afb286b63f840d",
    ),
    PinnedFile(
        "nba_data",
        "2024-25",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/shotdetail_2024.tar.xz",
        "shotdetail_2024.tar.xz",
        "950100f9c84fe750ae2ac8eaeb82d24cdfb9f60a9ed04ceaa66f64789d7c216e",
    ),
    PinnedFile(
        "nba_data",
        "2025-26",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/shotdetail_2025.tar.xz",
        "shotdetail_2025.tar.xz",
        "dcb6c29edda8463132ab62f63118b5cee80d751bcbee9ad98fa38ebe12e6d33c",
    ),
    PinnedFile(
        "NBA_Shots_04_25",
        "2020-21",
        "https://raw.githubusercontent.com/DomSamangy/NBA_Shots_04_25/69e63559bc17393312ad258c11f93d78be002079/NBA_2021_Shots.csv.zip",
        "NBA_2021_Shots.csv.zip",
        "81af5636e8bfce34f3361d6c0cb886cb9b342a329d036963e2b98be15dc94a26",
    ),
    PinnedFile(
        "NBA_Shots_04_25",
        "2021-22",
        "https://raw.githubusercontent.com/DomSamangy/NBA_Shots_04_25/69e63559bc17393312ad258c11f93d78be002079/NBA_2022_Shots.csv.zip",
        "NBA_2022_Shots.csv.zip",
        "644a6302b568f2bbf892d482db055505d1b83b7e5c44b28212359a5533b4ddef",
    ),
    PinnedFile(
        "NBA_Shots_04_25",
        "2022-23",
        "https://raw.githubusercontent.com/DomSamangy/NBA_Shots_04_25/69e63559bc17393312ad258c11f93d78be002079/NBA_2023_Shots.csv.zip",
        "NBA_2023_Shots.csv.zip",
        "df09e7053755f20a03c15b70de40635bf7314c2182449e0a8404bca0042250b2",
    ),
    PinnedFile(
        "NBA_Shots_04_25",
        "2023-24",
        "https://raw.githubusercontent.com/DomSamangy/NBA_Shots_04_25/69e63559bc17393312ad258c11f93d78be002079/NBA_2024_Shots.csv.zip",
        "NBA_2024_Shots.csv.zip",
        "ab46f9488d8fe5d39e9bff9725f64ea9f4dbe2617cf8373d9e3954bb6bb5bba8",
    ),
    PinnedFile(
        "NBA_Shots_04_25",
        "2024-25",
        "https://raw.githubusercontent.com/DomSamangy/NBA_Shots_04_25/69e63559bc17393312ad258c11f93d78be002079/NBA_2025_Shots.csv.zip",
        "NBA_2025_Shots.csv.zip",
        "7f04eac61284585b3fa681813841eb08f927f461602a93400df42442eee4ef40",
    ),
    PinnedFile(
        "nba_data_pbpstats",
        "2020-21",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/pbpstats_2020.tar.xz",
        "pbpstats_2020.tar.xz",
        "a582a23f93f6fcd110b7dac4a42e297d81cfe3c42c2ab0bc67275978f420e130",
    ),
    PinnedFile(
        "nba_data_pbpstats",
        "2021-22",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/pbpstats_2021.tar.xz",
        "pbpstats_2021.tar.xz",
        "e9969cd6b5c00e42ae93307a8aa577322be67f38a8bfd60143747ea509cc4e6c",
    ),
    PinnedFile(
        "nba_data_pbpstats",
        "2022-23",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/pbpstats_2022.tar.xz",
        "pbpstats_2022.tar.xz",
        "a4847be1f5adeda20453b14cfcd7e67aaffb85398b00bdacd15ae00b3f91d710",
    ),
    PinnedFile(
        "nba_data_pbpstats",
        "2023-24",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/pbpstats_2023.tar.xz",
        "pbpstats_2023.tar.xz",
        "c4eff1692da05ec83094a056aa8d773fe7965f3d0aa7c01d1b3dd5f50a0e3fe8",
    ),
    PinnedFile(
        "nba_data_pbpstats",
        "2024-25",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/pbpstats_2024.tar.xz",
        "pbpstats_2024.tar.xz",
        "3e124793cc7fbc279627926e207b634fd593e5b56a69b8d0324f21460913c5c6",
    ),
    PinnedFile(
        "nba_data_nbastats",
        "2020-21",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/nbastats_2020.tar.xz",
        "nbastats_2020.tar.xz",
        "40a1126ecf66c4068c994d9a207040d0a62e40bd4634949f9b199b86bf5e79af",
    ),
    PinnedFile(
        "nba_data_nbastats",
        "2021-22",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/nbastats_2021.tar.xz",
        "nbastats_2021.tar.xz",
        "549915410733f799f61ff54c18b69185138f61f462b9f82b8c17dd5777de3780",
    ),
    PinnedFile(
        "nba_data_nbastats",
        "2022-23",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/nbastats_2022.tar.xz",
        "nbastats_2022.tar.xz",
        "46fead1357db9d1e56ed8158c820fe8e65e12c444151448c4e225889296629d0",
    ),
    PinnedFile(
        "nba_data_nbastats",
        "2023-24",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/nbastats_2023.tar.xz",
        "nbastats_2023.tar.xz",
        "ec0029c0d45a90b769d173010f60b73c6c8866acf1d4d914a72476373ce3a913",
    ),
    PinnedFile(
        "nba_data_nbastats",
        "2024-25",
        "https://github.com/shufinskiy/nba_data/raw/46488f0f8e1cab58fc1256511ea808166a443a15/datasets/nbastats_2024.tar.xz",
        "nbastats_2024.tar.xz",
        "8f370da00ad0a6d4157921bd161d56ea32647a165d906516f2b36384a6a4989a",
    ),
)


def sha256_file(path: str | Path) -> str:
    """Hex sha256 of a file, read in chunks."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_file(path: str | Path, expected_sha256: str) -> None:
    """Raise ``ProvenanceError`` if the file's sha256 differs from ``expected_sha256``."""
    actual = sha256_file(path)
    if actual != expected_sha256:
        raise ProvenanceError(f"{path}: sha256 {actual} != expected {expected_sha256}")
