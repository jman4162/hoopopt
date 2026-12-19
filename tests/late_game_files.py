"""Made-up seasons in the three source layouts of nba_data, with known late-game rates.

``write_files`` plays the last two minutes of every game second by second, with the rules and the
best choices of the solver, and writes ``pbpstats``, ``nbastats`` and ``shotdetail`` files whose
rows agree with each other. ``Truth`` holds the rates behind them. Clocks are in seconds left,
margins in points and distances in feet. A defense settles at the first second of a possession
whether it will foul, and some offenses hold the ball, so these teams win a little less or more
often in some states than the solver says.

Rows that the rules leave out have results that would show if they were counted: technical,
flagrant and clear-path free throws and shots in overtime all go in, as do those with more than
120 s left, and threes from 34 ft or farther all miss. ``MadeUpFiles.cases`` counts every special
case written.
"""

from __future__ import annotations

import csv
import io
import tarfile
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from hoopopt.data.provenance import sha256_file
from hoopopt.simulation.endgame import MARGIN_CAP, Solution, base_zones, solve
from hoopopt.simulation.rates import LateRates

FIXTURES = Path(__file__).resolve().parent / "fixtures"
START_YEARS = (2020, 2021, 2022, 2023, 2024)
TEST_YEAR = START_YEARS[-1]
GAME_WITHOUT_POSSESSIONS = (2023, 5)  # start year, game number
TIED_RECORDS = ((2021, 7), (TEST_YEAR, 7))

# Above-the-break threes outside the last two minutes, per season and 1 ft bin. Over four seasons
# the bins from 32 ft out hold 460, 256, 148 and 60 shots, so support ends at 34 ft.
ARC = {24: 1500, 25: 1200, 26: 1000, 27: 800, 28: 600, 29: 400, 30: 250, 31: 180}
ARC |= {32: 115, 33: 64, 34: 37, 35: 15}
CORNER = 1500

_SHOT, _MISS, _FREE_THROW, _REBOUND, _TURNOVER, _FOUL = 1, 2, 3, 4, 5, 6
_TEAMS = ("Ash", "Beech", "Cedar", "Dill", "Elm", "Fir")
_FIRST_TEAM_ID = 1610699901
_FIRST_PLAYER_ID = 900000
_UNSEEN_PLAYER_ID = 990000
_PLAYERS_PER_TEAM = 10
_FREE_THROW_TEXT = {
    10: "1 of 1",
    11: "1 of 2",
    12: "2 of 2",
    13: "1 of 3",
    14: "2 of 3",
    15: "3 of 3",
    16: "Technical",
    18: "Flagrant 1 of 2",
    19: "Flagrant 2 of 2",
    25: "Clear Path 1 of 2",
    26: "Clear Path 2 of 2",
}


@dataclass(frozen=True)
class Truth:
    """The chances behind the made-up games.

    ``p2`` to ``r_ft`` and ``h`` are defined as in ``LateRates``. Threes go in at the rate of
    ``three_rate``, which is logistic in distance. ``move_p3``, ``move_p3_must`` and
    ``move_p3_end`` are added to its log-odds late in close games. A defense that wants to foul
    needs one of ``waits`` seconds, with chances ``wait_chances``; the median is ``k``. Looks
    appear at ``a2`` and ``a3`` per second. With 24 s or less left and the score within 3 points,
    an offense holds the ball for a last shot with chance ``holds``, which no solver would do as
    often. It fills the groups of shots at 3 s or less.
    """

    p2: float = 0.52
    p2_end: float = 0.40
    s2: float = 0.16
    ft: float = 0.78
    r2: float = 0.30
    r3: float = 0.26
    r_ft: float = 0.14
    h: float = 0.012
    k: int = 3
    waits: tuple[int, ...] = (2, 3, 4)
    wait_chances: tuple[float, ...] = (0.2, 0.6, 0.2)
    a2: float = 0.06
    a3: float = 0.04
    holds: float = 0.5
    intercept: float = 0.367
    slope_per_ft: float = -0.0377
    corner: float = 0.1
    skill_sd: float = 0.15
    move_p3: float = -0.10
    move_p3_must: float = -0.35
    move_p3_end: float = -0.75

    def three_rate(
        self, distance_ft: Any, *, corner: Any = False, skill: Any = 0.0, move: float = 0.0
    ) -> Any:
        """Make probability of a three from ``distance_ft`` feet by a shooter of this skill."""
        d = np.maximum(np.asarray(distance_ft, dtype=float), 23.75)
        eta = self.intercept + self.slope_per_ft * d + self.corner * np.asarray(corner)
        return 1.0 / (1.0 + np.exp(-(eta + np.asarray(skill) + move)))

    def move(self, group: str) -> float:
        """The log-odds move of ``p3``, ``p3_must`` or ``p3_end``."""
        return float(getattr(self, f"move_{group}"))

    def rates(self) -> LateRates:
        """The solver's inputs, with each three-point rate taken at a typical 26 ft."""
        threes = {g: float(self.three_rate(26.0, move=self.move(g))) for g in _GROUPS}
        names = ("p2", "p2_end", "s2", "ft", "r2", "r3", "r_ft", "h", "k")
        return LateRates(**threes, **{name: getattr(self, name) for name in names})


_GROUPS = ("p3", "p3_must", "p3_end")


@dataclass(frozen=True)
class MadeUpFiles:
    """A raw-data folder of made-up seasons.

    ``sha256`` is keyed by file name. ``three_rates`` has the true make probability of each late
    three by game ID and event number, as text. ``cases`` counts the special cases of the
    training seasons and ``test_cases`` those of the last one.
    """

    folder: Path
    sha256: dict[str, str]
    truth: Truth
    three_rates: dict[tuple[str, str], float]
    cases: Counter[str]
    test_cases: Counter[str]


def source_path(folder: Path, source: str, start_year: int) -> Path:
    """Where ``source`` ("pbpstats", "nbastats" or "shotdetail") of one season is stored."""
    return folder / "shufinskiy" / f"{source}_{start_year}.tar.xz"


def read_rows(path: Path) -> list[dict[str, str]]:
    """Every row of the CSV file in an archive, as text."""
    with tarfile.open(path, "r:*") as tar:
        member = tar.extractfile(tar.getmembers()[0])
        assert member is not None
        return list(csv.DictReader(io.StringIO(member.read().decode())))


def write_rows(path: Path, rows: list[dict[str, Any]], columns: list[str]) -> str:
    """Write rows as the one CSV file of an archive and return the archive's checksum."""
    text = io.StringIO()
    writer = csv.DictWriter(text, columns, restval="")
    writer.writeheader()
    writer.writerows(rows)
    data = text.getvalue().encode()
    path.parent.mkdir(parents=True, exist_ok=True)
    with tarfile.open(path, "w:gz", compresslevel=1) as tar:
        member = tarfile.TarInfo(path.name.replace(".tar.xz", ".csv"))
        member.size = len(data)
        tar.addfile(member, io.BytesIO(data))
    return sha256_file(path)


def _columns(fixture: str) -> list[str]:
    with (FIXTURES / fixture).open(newline="") as f:
        return next(csv.reader(f))


@dataclass
class _Game:
    """One game, played from its first quarter to its last recorded score."""

    rng: np.random.Generator
    truth: Truth
    policy: Solution
    skill: np.ndarray[Any, Any]
    game_id: str
    teams: tuple[int, int]  # home, away
    cases: Counter[str]
    events: list[dict[str, Any]] = field(default_factory=list)
    shots: list[dict[str, Any]] = field(default_factory=list)  # ``event`` is a place in events
    possessions: list[dict[str, Any]] = field(default_factory=list)
    three_rate: dict[int, float] = field(default_factory=dict)  # by place in events
    score: list[int] = field(default_factory=lambda: [0, 0])  # home, away
    period: int = 1
    offense: int = 0  # 0 is the home team

    def chance(self, p: float) -> bool:
        return bool(self.rng.random() < p)

    def case(self, name: str, p: float = 1.0) -> bool:
        """Whether a special case with chance ``p`` happens here. Those that do are counted."""
        happens = self.chance(p)
        self.cases[name] += happens
        return happens

    def margin(self, side: int) -> int:
        return self.score[side] - self.score[1 - side]

    # --- rows ---

    def event(
        self,
        clock: int,
        kind: int,
        *,
        action: int = 0,
        side: int | None = None,
        player: int | None = None,
        text: str = "",
        other_text: str = "",
        show_score: bool = False,
    ) -> int:
        """Add a play-by-play row and return its place. ``player=None`` makes it a team's row."""
        row: dict[str, Any] = {
            "GAME_ID": self.game_id,
            "EVENTMSGTYPE": kind,
            "EVENTMSGACTIONTYPE": action,
            "PERIOD": self.period,
            "PCTIMESTRING": f"{clock // 60}:{clock % 60:02d}",
            "PLAYER1_ID": 0,
            "SCORE": f"{self.score[1]} - {self.score[0]}" if show_score else "",
        }
        if side is not None:
            team = self.teams[side]
            own, other = ("HOME", "VISITOR") if side == 0 else ("VISITOR", "HOME")
            row[f"{own}DESCRIPTION"], row[f"{other}DESCRIPTION"] = text, other_text
            if player is None:
                row["PLAYER1_ID"] = _FIRST_TEAM_ID + team
            else:
                row["PLAYER1_ID"] = player
                row["PLAYER1_TEAM_ID"] = _FIRST_TEAM_ID + team
                row["PLAYER1_TEAM_ABBREVIATION"] = self.abbreviation(side)
        self.events.append(row)
        return len(self.events) - 1

    def abbreviation(self, side: int) -> str:
        return "TM" + "ABCDEF"[self.teams[side]]

    def a_player(self, side: int) -> int:
        code = self.teams[side] * _PLAYERS_PER_TEAM + int(self.rng.integers(_PLAYERS_PER_TEAM))
        return _FIRST_PLAYER_ID + code

    def add_points(self, side: int, points: int) -> None:
        self.score[side] += points

    def shot_row(
        self, clock: int, player: int, side: int, points: int, x: int, y: int, made: bool
    ) -> None:
        """The last event's row in the shot file. ``x`` and ``y`` are in tenths of a foot."""
        self.shots.append(
            {
                "GAME_ID": self.game_id,
                "event": len(self.events) - 1,
                "PLAYER_ID": player,
                "PLAYER_NAME": f"Player {player}",
                "TEAM_ID": _FIRST_TEAM_ID + self.teams[side],
                "PERIOD": self.period,
                "MINUTES_REMAINING": clock // 60,
                "SECONDS_REMAINING": clock % 60,
                "ACTION_TYPE": "Jump Shot",
                "SHOT_TYPE": f"{points}PT Field Goal",
                "LOC_X": x,
                "LOC_Y": y,
                "SHOT_ATTEMPTED_FLAG": 1,
                "SHOT_MADE_FLAG": int(made),
            }
        )

    def field_goal(
        self, clock: int, points: int, made: bool, x: int, y: int, player: int | None = None
    ) -> int:
        """A shot by the offense, in both files. Returns its place among the events."""
        side = self.offense
        player = self.a_player(side) if player is None else player
        stale = made and self.period == 4 and self.case("score not raised", 0.003)
        before = f"{self.score[1]} - {self.score[0]}"
        if made:
            self.add_points(side, points)
        feet = f"{round(float(np.hypot(x, y)) / 10)}' " + ("3PT " if points == 3 else "")
        place = self.event(
            clock,
            _SHOT if made else _MISS,
            action=1,
            side=side,
            player=player,
            text=("" if made else "MISS ") + feet + "Jump Shot",
            show_score=made,
        )
        if stale:
            self.events[place]["SCORE"] = before
        self.shot_row(clock, player, side, points, x, y, made)
        return place

    def free_throw(self, clock: int, side: int, action: int, made: bool) -> None:
        if made:
            self.add_points(side, 1)
        text = ("" if made else "MISS ") + f"Free Throw {_FREE_THROW_TEXT[action]}"
        player = self.a_player(side)
        self.event(
            clock, _FREE_THROW, action=action, side=side, player=player, text=text, show_score=made
        )

    def foul(self, clock: int, side: int, action: int, text: str = "P.FOUL") -> None:
        self.event(
            clock, _FOUL, action=action, side=side, player=self.a_player(side), text=f"{text} (P1)"
        )

    def start_possession(self, side: int, clock: int) -> None:
        self.offense = side
        self.possessions.append(
            {
                "GAMEID": self.game_id,
                "PERIOD": self.period,
                "OPPONENT": self.abbreviation(1 - side),
                "start": clock,
                "end": 0,
                "STARTSCOREDIFFERENTIAL": self.margin(side),
                "TURNOVERS": 0,
                "EVENTS": "",
                "first_event": len(self.events),
                "last_event": len(self.events),
            }
        )

    def end_possession(self, clock: int) -> None:
        self.possessions[-1]["end"] = clock
        self.possessions[-1]["last_event"] = len(self.events)

    def change_possession(self, clock: int) -> None:
        self.end_possession(clock)
        self.start_possession(1 - self.offense, clock)

    def turnover(self, clock: int, *, violation: bool = False) -> None:
        """The offense loses the ball; some turnovers belong to the team."""
        side = self.offense
        if violation:
            self.cases["shot-clock violation"] += 1
            self.event(clock, _TURNOVER, action=11, side=side, text="Turnover: Shot Clock (T#1)")
            self.possessions[-1]["EVENTS"] += "Team Turnover: Shot Clock\n"
        elif self.case("team turnover", 0.15):
            self.event(clock, _TURNOVER, action=10, side=side, text="Turnover: 5 Second (T#1)")
        else:
            player, steal = self.a_player(side), "STEAL (1 STL)"
            text = "Bad Pass Turnover (P1.T1)"
            self.event(
                clock, _TURNOVER, action=1, side=side, player=player, text=text, other_text=steal
            )
        self.possessions[-1]["TURNOVERS"] += 1

    # --- the first three quarters ---

    def first_quarter(self) -> None:
        """Six possessions. Every two and free throw goes in."""
        self.event(720, 12)
        self.start_possession(int(self.rng.integers(2)), 720)
        for n, clock in enumerate(range(620, 0, -120)):
            if n % 3 == 0:
                self.field_goal(clock, 2, True, 30, 40)
            elif n % 3 == 1:
                player = self.a_player(self.offense)
                p = self.truth.three_rate(26.0, skill=self.skill[player - _FIRST_PLAYER_ID])
                self.field_goal(clock, 3, self.chance(p), 0, 260, player)
            else:
                self.foul(clock, 1 - self.offense, 2, "S.FOUL")
                self.free_throw(clock, self.offense, 11, True)
                self.free_throw(clock, self.offense, 12, True)
            self.change_possession(clock)
        self.end_possession(0)
        self.event(0, 13, show_score=True)

    def skip_to_fourth(self, start_margin: int) -> None:
        """Two quarters with no rows but their last, which sets the score."""
        self.period = 3
        low = int(self.rng.integers(75, 95))
        self.score = [low + max(start_margin, 0), low + max(-start_margin, 0)]
        self.event(0, 13, show_score=True)
        self.period = 4
        self.event(720, 12)

    # --- the fourth quarter ---

    def rebound_row(self, clock: int, side: int) -> None:
        if self.case("team rebound", 0.3):
            self.event(clock, _REBOUND, side=side, text="Rebound")
        else:
            self.event(clock, _REBOUND, side=side, player=self.a_player(side), text="REBOUND")

    def rebound(self, clock: int, offense_share: float) -> bool:
        """Whether the offense keeps the ball after a miss. Some rebounds have no row."""
        offense = self.chance(offense_share)
        if self.case("miss without a rebound", 0.04):
            self.event(clock, 10)  # a jump ball
        else:
            self.cases["rebound at 0 s"] += clock == 0
            self.rebound_row(clock, self.offense if offense else 1 - self.offense)
        return offense

    def trip(self, clock: int, actions: tuple[int, ...], after: int) -> bool:
        """Free throws at ``clock``. Returns whether the offense has the ball after them."""
        made = False
        for action in actions:
            made = self.chance(self.truth.ft)
            self.free_throw(clock, self.offense, action, made)
        return not made and self.rebound(after, self.truth.r_ft)

    def foul_for_two(self, clock: int, action: int, after: int) -> bool:
        """A foul by the defense and two free throws, with the odd cases around them."""
        if not self.case("free throws without a foul", 0.01):
            self.foul(clock, 1 - self.offense, action, "S.FOUL" if action == 2 else "P.FOUL")
        if self.case("technical between foul and free throws", 0.05):
            bench = self.case("bench technical", 0.5)
            self.foul(clock, 1 - self.offense, 33 if bench else 11, "T.FOUL")
            self.free_throw(clock, self.offense, 16, True)
        return self.trip(clock, (11, 12), after)

    def extra_free_throws(self, clock: int) -> None:
        """Rare free throws that belong to no rate. The offense keeps the ball."""
        if self.case("technical", 0.002):
            side = int(self.rng.integers(2))
            self.foul(clock, 1 - side, 11, "T.FOUL")
            self.free_throw(clock, side, 16, True)
        for name, foul, actions in (("flagrant", 14, (18, 19)), ("clear path", 9, (25, 26))):
            if self.case(name, 0.0005):
                self.foul(clock, 1 - self.offense, foul)
                for action in actions:
                    self.free_throw(clock, self.offense, action, True)

    def two(self, clock: int, after: int) -> bool:
        """A try at a two at ``clock``. Returns whether the offense keeps the ball."""
        if self.chance(self.truth.s2):
            return self.foul_for_two(clock, 2, after)
        x, y = int(self.rng.integers(-140, 141)), int(self.rng.integers(10, 150))
        made = self.chance(self.truth.p2_end if clock <= 3 else self.truth.p2)
        self.field_goal(clock, 2, made, x, y)
        if made and self.case("one of one", 0.05):
            self.foul(clock, 1 - self.offense, 2, "S.FOUL")
            return self.trip(clock, (10,), after)
        return not made and self.rebound(after, self.truth.r2)

    def three(self, clock: int, after: int) -> bool:
        """A try at a three at ``clock``. Returns whether the offense keeps the ball."""
        if self.case("one of three", 0.03):
            self.foul(clock, 1 - self.offense, 2, "S.FOUL")
            return self.trip(clock, (13, 14, 15), after)
        if clock <= 3 and self.case("three from 34 ft or farther", 0.1):
            y = int(self.rng.integers(340, 600))
            self.field_goal(clock, 3, False, 0, y)
            return self.rebound(after, self.truth.r3)
        corner = self.chance(0.2)
        if corner:
            x, y = int(self.rng.choice([-223, 223])), int(self.rng.integers(-40, 85))
        else:
            d = 24.0 + min(float(self.rng.exponential(2.5)), 9.8)
            angle = self.rng.uniform(-0.7, 0.7)
            x, y = round(10 * d * np.sin(angle)), round(10 * d * np.cos(angle))
        player = self.a_player(self.offense)
        skill = self.skill[player - _FIRST_PLAYER_ID]
        if clock <= 3 and self.case("shooter the calibration never saw", 0.1):
            player, skill = _UNSEEN_PLAYER_ID, 0.0
        behind = self.margin(self.offense) <= -3
        group = "p3_end" if clock <= 3 else "p3_must" if behind and clock <= 24 else "p3"
        feet = float(np.hypot(x, y)) / 10
        p = float(
            self.truth.three_rate(feet, corner=corner, skill=skill, move=self.truth.move(group))
        )
        made = self.chance(p)
        place = self.field_goal(clock, 3, made, x, y, player)
        self.three_rate[place] = p
        return not made and self.rebound(after, self.truth.r3)

    def wants_foul(self, clock: int, shot_clock: int) -> bool:
        margin = int(np.clip(self.margin(self.offense), -MARGIN_CAP, MARGIN_CAP))
        return bool(self.policy.fouls[min(clock, 120), shot_clock, margin + MARGIN_CAP])

    def choose(self, clock: int, shot_clock: int) -> int | None:
        """The zone the offense shoots from in this second, or None if it waits."""
        s = min(clock, 120)
        m = int(np.clip(self.margin(self.offense), -MARGIN_CAP, MARGIN_CAP)) + MARGIN_CAP
        last = clock == 1 or shot_clock == 1
        best, value = None, self.policy.wait_value[s, shot_clock, m]
        for zone, look in enumerate((self.truth.a2, self.truth.a3)):
            worth = self.policy.shot_value[s, int(shot_clock == 1), zone, m]
            if (last or self.chance(look)) and worth > value:
                best, value = zone, worth
        return best

    def touching_possession(self, clock: int) -> None:
        """The team that just got the ball shoots and loses it within the same second."""
        if self.case("possession with two records", 0.3):
            self.possessions[-1]["second_record"] = True
        self.two(clock, clock)
        self.change_possession(clock)

    def fourth_quarter(self) -> None:
        """Play from a little over two minutes left to the end."""
        early = int(self.rng.integers(170, 200))
        self.start_possession(int(self.rng.integers(2)), early + 20)
        self.field_goal(early, 2, True, 20, 20)
        clock = int(self.rng.integers(121, 140))
        self.field_goal(clock, 2, True, 20, 20)
        self.change_possession(clock)
        shot_clock = 24
        planned: int | None = None  # clock of a foul the defense has decided on
        last_shot: int | None = None  # clock of the shot that the offense holds the ball for
        fresh = True  # whether this is the first second of a possession
        while clock > 0:
            self.extra_free_throws(clock)
            # The solver's defense decides anew each second. Here it decides once per possession, so
            # that the wait from the start has the median of ``waits``.
            if fresh and planned is None and self.wants_foul(clock, shot_clock):
                wait = int(self.rng.choice(self.truth.waits, p=self.truth.wait_chances))
                planned = max(clock - wait, 0)
            if fresh:
                near = clock <= 24 and abs(self.margin(self.offense)) <= 3
                holds = near and self.case("held for a last shot", self.truth.holds)
                last_shot = int(self.rng.integers(1, 4)) if holds else None
            if planned == clock:
                take = self.case("take foul", 0.3)
                self.cases["intentional foul"] += 1
                keeps, after = self.foul_for_two(clock, 28 if take else 1, clock), clock
            elif self.case("loose-ball foul", 0.002):
                keeps, after = self.foul_for_two(clock, 3, clock), clock
            elif self.margin(self.offense) <= 0 and self.case("foul while not behind", 0.004):
                keeps, after = self.foul_for_two(clock, 1, clock), clock
            elif self.chance(self.truth.h):
                after, keeps = clock - 1, False
                self.turnover(after)
                # A team that is well ahead when it gets the ball back may be fouled in that second,
                # and the foul then fits two possessions. These chances make sure of some.
                touch = 0.6 if clock <= 60 and self.margin(self.offense) >= 3 else 0.08
                if after > 0 and self.case("touching possessions", touch):
                    self.change_possession(after)
                    self.touching_possession(after)
                    clock, shot_clock, planned, fresh = after, 24, None, True
                    if self.wants_foul(clock, 24):
                        self.cases["foul that fits two possessions"] += 1
                        planned = clock
                    continue
            elif planned is not None:  # the offense holds the ball until the foul
                clock, shot_clock, fresh = clock - 1, max(shot_clock - 1, 1), False
                continue
            else:
                after = clock - 1
                zone = self.choose(clock, shot_clock)
                if last_shot is not None and clock > last_shot:
                    zone = None
                elif last_shot is not None:
                    zone = int(self.chance(0.6))
                if shot_clock == 1 and clock > 1 and self.chance(0.1):
                    zone = None
                if zone is None:
                    clock, shot_clock, fresh = after, shot_clock - 1, False
                    if clock > 0 and shot_clock == 0:
                        self.turnover(clock, violation=True)
                        self.change_possession(clock)
                        shot_clock, fresh = 24, True
                    continue
                at = 0 if clock == 1 and self.chance(0.3) else clock
                keeps = (self.two if zone == 0 else self.three)(at, after)
            clock, planned, fresh = after, None, not keeps
            shot_clock = 14 if keeps else 24
            if not keeps and clock > 0:
                self.change_possession(clock)
        self.end_possession(0)

    def finish(self, *, tied_record: bool) -> None:
        """The last row of the fourth quarter, and an overtime if the score is tied.

        With ``tied_record`` the last recorded score is level, as in an incomplete record.
        """
        if tied_record:
            self.cases["tied last score"] += 1
            self.score = [max(self.score)] * 2
            self.event(0, 13, show_score=True)
            return
        self.event(0, 13, show_score=True)
        if self.score[0] != self.score[1]:
            return
        self.cases["overtime"] += 1
        self.period = 5
        winner = int(self.rng.integers(2))
        self.start_possession(1 - winner, 110)
        for clock, side in ((90, 1 - winner), (60, winner), (20, winner), (2, winner)):
            self.offense = side
            self.field_goal(clock, 2, True, 20, 20)
            self.foul(clock, 1 - side, 2, "S.FOUL")
            self.free_throw(clock, side, 11, True)
            self.free_throw(clock, side, 12, True)
            self.change_possession(clock)
        self.end_possession(0)
        self.event(0, 13, show_score=True)

    # --- the files ---

    def numbered_events(self) -> list[dict[str, Any]]:
        """Give every event its number. Some neighbors swap, and a few rows appear twice."""
        numbers = 2 * np.arange(len(self.events)) + 2
        for i in np.flatnonzero(self.rng.random(len(numbers) - 1) < 0.05):
            numbers[[i, i + 1]] = numbers[[i + 1, i]]
        rows = []
        for number, row in zip(numbers.tolist(), self.events, strict=True):
            row["EVENTNUM"] = number
            rows.append(row)
            if self.case("copied event row", 0.002):
                rows.append(dict(row))
        return rows

    def possession_rows(self) -> list[dict[str, Any]]:
        """One row per event of a possession, by period and defense, last possession first."""
        self.possessions.sort(key=lambda p: (p["PERIOD"], p["OPPONENT"]))
        rows = []
        groups: dict[tuple[int, str], list[dict[str, Any]]] = {}
        for p in self.possessions:
            groups.setdefault((p["PERIOD"], p["OPPONENT"]), []).insert(0, p)
        for p in (p for group in groups.values() for p in group):
            first, last = p["first_event"], p["last_event"]
            source = {k: v for k, v in p.items() if k.isupper()}
            source["STARTTIME"], source["ENDTIME"] = (
                f"{s // 60:02d}:{s % 60:02d}" for s in (p["start"], p["end"])
            )
            source["EVENTS"] = f"{first} to {last}\n" + p["EVENTS"]
            rows += [source | {"DESCRIPTION": f"event {i}"} for i in range(first, last)] or [source]
            if "second_record" in p:
                margin = p["STARTSCOREDIFFERENTIAL"] + 1
                rows.append(source | {"STARTSCOREDIFFERENTIAL": margin, "EVENTS": "another"})
        return rows

    def shot_rows(self) -> list[dict[str, Any]]:
        """The shots with their event numbers. A few late ones are missing or have no event."""
        rows = []
        for shot in self.shots:
            late = shot["PERIOD"] == 4 and shot["MINUTES_REMAINING"] < 2
            if late and self.case("shot missing from the shot file", 0.004):
                continue
            number = self.events[shot["event"]]["EVENTNUM"]
            row = {k: v for k, v in shot.items() if k != "event"} | {"GAME_EVENT_ID": number}
            rows.append(row)
            if late and self.case("shot without an event", 0.004):
                rows.append(row | {"GAME_EVENT_ID": 5000 + number})
        return rows


def _other_threes(
    rng: np.random.Generator,
    truth: Truth,
    skill: np.ndarray[Any, Any],
    start_year: int,
    games: int,
    arc: dict[int, int],
    corner: int,
) -> list[dict[str, Any]]:
    """Threes of the second and third quarters, which are in the shot file only."""
    d = np.concatenate([rng.uniform(f + 0.1, f + 0.9, n) for f, n in arc.items()])
    angle = rng.uniform(-1.0, 1.0, len(d)) * np.arcsin(np.minimum(24.0 / d, 0.85))
    x = np.concatenate([d * np.sin(angle), rng.choice([-22.3, 22.3], corner)])
    y = np.concatenate([d * np.cos(angle), rng.uniform(-4.0, 8.5, corner)])
    in_corner = np.arange(len(x)) >= len(d)
    x, y = np.rint(10 * x).astype(int), np.rint(10 * y).astype(int)
    player = rng.integers(len(skill), size=len(x))
    rate = truth.three_rate(np.hypot(x, y) / 10, corner=in_corner, skill=skill[player])
    made = rng.random(len(x)) < rate
    columns = {
        "game": rng.integers(1, games + 1, len(x)),
        "period": rng.integers(2, 4, len(x)),
        "minute": rng.integers(1, 12, len(x)),
        "second": rng.integers(0, 60, len(x)),
    }
    game, period, minute, second = (v.tolist() for v in columns.values())
    return [
        {
            "GAME_ID": f"2{start_year % 100:02d}{game[i]:05d}",
            "GAME_EVENT_ID": 10_000 + i,
            "PLAYER_ID": _FIRST_PLAYER_ID + int(player[i]),
            "PLAYER_NAME": f"Player {_FIRST_PLAYER_ID + int(player[i])}",
            "TEAM_ID": _FIRST_TEAM_ID,
            "PERIOD": period[i],
            "MINUTES_REMAINING": minute[i],
            "SECONDS_REMAINING": second[i],
            "ACTION_TYPE": "Jump Shot",
            "SHOT_TYPE": "3PT Field Goal",
            "LOC_X": int(x[i]),
            "LOC_Y": int(y[i]),
            "SHOT_ATTEMPTED_FLAG": 1,
            "SHOT_MADE_FLAG": int(made[i]),
        }
        for i in range(len(x))
    ]


def write_files(
    folder: Path,
    *,
    games: int,
    seed: int,
    truth: Truth | None = None,
    arc: dict[int, int] | None = None,
    corner: int = CORNER,
) -> MadeUpFiles:
    """Write five made-up seasons of ``games`` games each and return what is in them.

    ``arc`` counts the above-the-break threes per season outside the last two minutes by 1 ft bin
    and ``corner`` those from the corner. The same arguments give the same files.
    """
    truth = truth or Truth()
    arc = arc or ARC
    rng = np.random.default_rng(seed)
    rates = truth.rates()
    policy = solve(rates, base_zones(rates, a2=truth.a2, a3=truth.a3))
    skill = rng.normal(0.0, truth.skill_sd, len(_TEAMS) * _PLAYERS_PER_TEAM)
    three_rates: dict[tuple[str, str], float] = {}
    sha256: dict[str, str] = {}
    cases: Counter[str] = Counter()
    test_cases: Counter[str] = Counter()
    layouts = {
        "nbastats": _columns("nbastats_small.csv"),
        "pbpstats": _columns("pbpstats_small.csv"),
        "shotdetail": _columns("shotdetail_small.csv"),
    }
    for year in START_YEARS:
        rows: dict[str, list[dict[str, Any]]] = {source: [] for source in layouts}
        for number in range(1, games + 1):
            home, away = rng.permutation(len(_TEAMS))[:2].tolist()
            game = _Game(
                rng=rng,
                truth=truth,
                policy=policy,
                skill=skill,
                game_id=f"2{year % 100:02d}{number:05d}",
                teams=(home, away),
                cases=test_cases if year == TEST_YEAR else cases,
            )
            game.first_quarter()
            game.skip_to_fourth(int(rng.integers(-10, 11)))
            game.fourth_quarter()
            game.finish(tied_record=(year, number) in TIED_RECORDS)
            rows["nbastats"] += game.numbered_events()
            rows["shotdetail"] += game.shot_rows()
            if (year, number) != GAME_WITHOUT_POSSESSIONS:
                rows["pbpstats"] += game.possession_rows()
            for place, p in game.three_rate.items():
                three_rates[game.game_id, str(game.events[place]["EVENTNUM"])] = p
        rows["shotdetail"] += _other_threes(rng, truth, skill, year, games, arc, corner)
        for source, columns in layouts.items():
            path = source_path(folder, source, year)
            sha256[path.name] = write_rows(path, rows[source], columns)
    return MadeUpFiles(folder, sha256, truth, three_rates, cases, test_cases)
