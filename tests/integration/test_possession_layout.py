"""The possession and event files' layout, checked on first-quarter rows of the pinned files.

No late-game result is read here: the assertions see the counts ``first_quarter_layout`` returns
and nothing else.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from hoopopt.data.possessions import first_quarter_layout, read_events, read_possessions

GAMES = {"2020": 1_080, "2021": 1_230, "2022": 1_230, "2023": 1_230, "2024": 1_230}

pytestmark = pytest.mark.data


@pytest.mark.parametrize("start_year", GAMES)
def test_first_quarter_layout(
    start_year: str, require_raw: Callable[..., tuple[Path, ...]]
) -> None:
    possessions, events = require_raw(
        f"shufinskiy/pbpstats_{start_year}.tar.xz", f"shufinskiy/nbastats_{start_year}.tar.xz"
    )
    layout = first_quarter_layout(read_possessions(possessions), read_events(events))
    assert layout["teams_unknown"] == 0
    assert layout["clock_backward"] == 0
    assert layout["margin_agreement"] >= 0.99
    assert layout["games"] == GAMES[start_year]
