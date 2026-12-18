import numpy as np
import pytest

from hoopopt import RadialZone, nba_2025_26
from hoopopt.rules import RuleSetError, load_ruleset

C = nba_2025_26()
M = C.with_zones(RadialZone(4, 32.0), RadialZone(5, 36.0), RadialZone(6, 40.0))


@pytest.mark.parametrize(
    "x,y,pts",
    [
        (0, 23.7, 2),
        (0, 23.75, 2),
        (0, 23.76, 3),  # on the arc -> lower value
        (22.0, 0, 2),
        (22.01, 0, 3),
        (-22.5, -5.0, 3),  # corner line
        (21.9, 8.0, 2),
        (22.1, 8.0, 3),
        (20, 12, 2),
        (22.5, 9.5, 3),
    ],
)
def test_control_points(x: float, y: float, pts: int) -> None:
    assert C.points_for(x, y).item() == pts


@pytest.mark.parametrize(
    "x,y,pts",
    [
        (0, 31.9, 3),
        (0, 32.0, 3),
        (0, 32.1, 4),
        (0, 36.5, 5),
        (0, 40.5, 6),
        (0, 60.0, 6),  # backcourt heave counts under the full-court radial rule
        (25, 30, 5),  # d = 39.05
    ],
)
def test_multi_zone_points(x: float, y: float, pts: int) -> None:
    assert M.points_for(x, y).item() == pts


def test_invalid_locations_score_minus_one() -> None:
    got = M.points_for(np.array([np.nan, 30.0]), np.array([10.0, 0.0]))
    assert got.tolist() == [-1, -1]


@pytest.mark.parametrize(
    "zones",
    [
        (RadialZone(4, 36.0), RadialZone(5, 32.0)),  # radii not increasing
        (RadialZone(4, 32.0), RadialZone(4, 36.0)),  # points not increasing
        (RadialZone(4, 23.0),),  # inside the three-point arc
        (RadialZone(3, 30.0),),  # points must be >= 4
    ],
)
def test_invalid_rulesets(zones: tuple[RadialZone, ...]) -> None:
    with pytest.raises(RuleSetError):
        C.with_zones(*zones)


def test_with_zones_is_pure_and_names_itself() -> None:
    assert C.zones == ()
    assert M.id == "nba_2025_26+4pt32+5pt36+6pt40"
    assert M.max_points == 6
    assert C.max_points == 3


def test_near_boundary() -> None:
    xs = np.array([0, 0, 21.6, 0])
    ys = np.array([23.5, 23.0, 0, 31.6])
    assert M.near_boundary(xs, ys).tolist() == [True, False, True, True]


def test_load_yaml(tmp_path) -> None:  # type: ignore[no-untyped-def]
    r = load_ruleset("configs/rulesets/nba_reference_32_36_40.yaml")
    assert [(z.points, z.radius_ft) for z in r.zones] == [(4, 32.0), (5, 36.0), (6, 40.0)]
    assert load_ruleset("configs/rulesets/nba_control.yaml").zones == ()
    bad = tmp_path / "bad.yaml"
    bad.write_text("id: x\nbase: nba_2025_26\nzones: []\nsurprise: 1\n")
    with pytest.raises(RuleSetError):
        load_ruleset(bad)
    evil = tmp_path / "evil.yaml"
    evil.write_text("!!python/object/apply:os.system ['true']\n")
    with pytest.raises(RuleSetError):
        load_ruleset(evil)
