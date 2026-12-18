"""The possession and event files' layout, checked on first-quarter rows of the pinned files.

No late-game result is read here: the assertions see the counts ``first_quarter_layout`` returns
and the game IDs, and nothing else.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import pytest

from hoopopt.data.possessions import first_quarter_layout, read_events, read_possessions

GAMES = {"2020": 1_080, "2021": 1_230, "2022": 1_230, "2023": 1_228, "2024": 1_230}
# Games in the event file for which the source has no possessions.
NO_POSSESSIONS = {"2023": {"nba:0022301177", "nba:0022301195"}}
# Makes after which the recorded score did not rise by their points; DATA_SOURCES.md has the causes.
SCORE_STEPS_WRONG = {"2020": 4, "2021": 10, "2022": 9, "2023": 2, "2024": 6}

pytestmark = pytest.mark.data


@pytest.mark.parametrize("start_year", GAMES)
def test_first_quarter_layout(
    start_year: str, require_raw: Callable[..., tuple[Path, ...]]
) -> None:
    possession_file, event_file = require_raw(
        f"shufinskiy/pbpstats_{start_year}.tar.xz", f"shufinskiy/nbastats_{start_year}.tar.xz"
    )
    possessions, events = read_possessions(possession_file), read_events(event_file)
    layout = first_quarter_layout(possessions, events)
    assert layout["teams_unknown"] == 0
    assert layout["clock_backward"] == 0
    assert layout["margin_agreement"] >= 0.99
    assert layout["games"] == GAMES[start_year]
    assert layout["score_steps_wrong"] == SCORE_STEPS_WRONG[start_year]
    missing = set(events["game_id"]) - set(possessions["game_id"])
    assert missing == NO_POSSESSIONS.get(start_year, set())
