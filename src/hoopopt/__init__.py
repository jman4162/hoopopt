"""hoopopt: basketball scoring-rule studies."""

from hoopopt.geometry import NBA_COURT
from hoopopt.rules import RadialZone, RuleSet, ThreePointLine
from hoopopt.rulesets.nba import nba_2025_26

__version__ = "0.1.0.dev0"

__all__ = ["NBA_COURT", "RadialZone", "RuleSet", "ThreePointLine", "nba_2025_26"]
