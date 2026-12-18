"""The NBA control rule set."""

from __future__ import annotations

from hoopopt.geometry import NBA_COURT
from hoopopt.rules import CONTROL_ID, RuleSet, ThreePointLine


def nba_2025_26() -> RuleSet:
    return RuleSet(
        id=CONTROL_ID,
        version="2025-26",
        court=NBA_COURT,
        three_point=ThreePointLine(),
    )
