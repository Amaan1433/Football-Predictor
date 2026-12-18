"""Predict a club's next domestic cup match (FA Cup, League Cup, Copa del Rey, Supercopa).

    python -m src.predict --competition copadelrey --team "Real Madrid"
    python -m src.predict --competition supercopa --team "Barcelona" --offline

Model: Poisson + Dixon-Coles on the pyramid Elo (src/cup_elo.py, src/cup_model.py), fitted on
every played cup match since 2015-16. Ratings use all league and cup results before the match.
Prints 90-minute probabilities and, for knockout ties, the probability of going through.
"""

from __future__ import annotations

import difflib
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.cup_elo import load_cup_matches, run_cup_elo, add_features
from src.cup_model import FIRST_FIT_SEASON, candidates, decider, load_params
from src.cups import CUP_FIXTURES_PATH, club_key, norm_name
from src.evaluate import REPORTS_DIR
from src.ingest import CURRENT_SEASON_START, HIGHLIGHTLY_CUP_IDS, season_label

SEASON = season_label(CURRENT_SEASON_START)
CUPS = {  # CLI key -> (competition, country)
    "facup": ("FA Cup", "ENG"), "leaguecup": ("League Cup", "ENG"),
    "copadelrey": ("Copa del Rey", "ESP"), "supercopa": ("Supercopa", "ESP"),
}
TOP_LEAGUE_IDS = {"ENG": 33973, "ESP": 119924}  # refreshed with the cup: the clubs most cup matches involve
LOWER_IDS = {"ENG": ("ENG2", "ENG3", "ENG4", "ENG5"), "ESP": ("ESP2",)}
# Highlightly's FA Cup round names, checked against the number of ties per round (2025-26)
FA_CUP_ROUNDS = {"1/128-finals": "Round 1", "Round of 128": "Round 2", "Round of 64": "Round 3",
                 "Round of 32": "Round 4", "Round of 16": "Round 5"}
DIVISIONS = {"ENG": {1: "Premier League", 2: "Championship", 3: "League One", 4: "League Two", 5: "National League"},
             "ESP": {1: "La Liga", 2: "Segunda"}}


class CupClubNotFoundError(ValueError):
    """Raised when the text matches no club in this season's cup."""


def stage_label(competition: str, stage: str) -> str:
    return FA_CUP_ROUNDS.get(stage, stage) if competition == "FA Cup" else stage


def model_name() -> str:
    return json.loads((REPORTS_DIR / "cup_model.json").read_text())["chosen_model"]


def load_fixtures() -> pd.DataFrame:
    return pd.read_csv(CUP_FIXTURES_PATH, parse_dates=["date"]) if CUP_FIXTURES_PATH.exists() else pd.DataFrame()


def refresh_cup(competition: str, refresh_lower: bool = False) -> int:
    """Refresh the cup's current season, its extra-time details and the country's top league
    (each listing at most every 12 h; lower divisions only on request), then rebuild the cup tables.
    Returns Highlightly calls made."""
    from src.api_client import BudgetExceededError, calls_today
    from src.cups import CUP_MATCHES_PATH, build_cup_matches
    from src.ingest import (HIGHLIGHTLY_LOWER_IDS, download_highlightly_season, fetch_cup_extra_time)

    country = dict(CUPS.values())[competition]
    before = calls_today("highlightly")
    try:
        download_highlightly_season(CURRENT_SEASON_START, league_id=HIGHLIGHTLY_CUP_IDS[competition])
        download_highlightly_season(CURRENT_SEASON_START, league_id=TOP_LEAGUE_IDS[country])
        if refresh_lower:
            for key in LOWER_IDS[country]:
                download_highlightly_season(CURRENT_SEASON_START, league_id=HIGHLIGHTLY_LOWER_IDS[key])
        fetch_cup_extra_time()
    except (BudgetExceededError, OSError, RuntimeError) as e:
        print(f"WARNING: refresh failed ({e}); using cached data.")
    m, fx, _ = build_cup_matches()
    m.to_csv(CUP_MATCHES_PATH, index=False)
    fx.to_csv(CUP_FIXTURES_PATH, index=False)
    return calls_today("highlightly") - before


def season_cup_clubs(m: pd.DataFrame, fx: pd.DataFrame, competition: str) -> pd.DataFrame:
    """Clubs in this season's cup: club_id, latest name, whether they have an upcoming fixture."""
    cur = pd.concat([m[(m.competition == competition) & (m.season == SEASON)],
                     fx[fx.competition == competition] if len(fx) else None])
    long = pd.concat([cur[["date", "home_id", "home_raw"]].set_axis(["date", "club_id", "name"], axis=1),
                      cur[["date", "away_id", "away_raw"]].set_axis(["date", "club_id", "name"], axis=1)]).sort_values("date")
    up = set(fx[fx.competition == competition][["home_id", "away_id"]].to_numpy().ravel()) if len(fx) else set()
    g = long.groupby("club_id").name.last()
    return pd.DataFrame({"club_id": g.index, "name": g.values, "upcoming": [c in up for c in g.index]})


def resolve_cup_club(text: str, clubs: pd.DataFrame, country: str) -> str:
    """Club id from user text: name, key, a La Liga alias (Spain), or a unique prefix ('Bolton')."""
    from src.names import ALIASES
    lookup = {norm_name(r.name): r.club_id for r in clubs.itertuples()}
    lookup.update({r.club_id.split(":", 1)[1]: r.club_id for r in clubs.itertuples()})
    if country == "ESP":
        for alias, canon in ALIASES.items():
            cid = f"ESP:{club_key(canon, 'ESP')}"
            if cid in set(clubs.club_id):
                lookup[norm_name(alias)] = cid
    key = club_key(text, country)
    if key in lookup:
        return lookup[key]
    starts = {cid for k, cid in lookup.items() if k.startswith(key + " ")}
    if len(starts) == 1:
        return starts.pop()
    close = difflib.get_close_matches(key, lookup, n=4, cutoff=0.6)
    names = clubs.set_index("club_id").name
    hint = sorted({names[lookup[c]] for c in close} | {names[c] for c in starts})
    raise CupClubNotFoundError(f"No {SEASON} club matches '{text}'." + (f" Did you mean: {', '.join(hint)}?" if hint else ""))


def last_results(m: pd.DataFrame, club: str, n: int = 5) -> pd.DataFrame:
    mine = m[(m.home_id == club) | (m.away_id == club)].sort_values("date").tail(n)
    rows = []
    for r in mine.itertuples():
        home = r.home_id == club
        gf, ga = (r.home_goals, r.away_goals) if home else (r.away_goals, r.home_goals)
        extra = " aet" if r.aet else ""
        if isinstance(r.pens_winner, str):
            extra = " (won on pens)" if (r.pens_winner == "home") == home else " (lost on pens)"
        rows.append({"date": r.date.date(), "comp": r.competition, "venue": "N" if r.neutral else "H" if home else "A",
                     "opponent": r.away_raw if home else r.home_raw, "score": f"{int(gf)}-{int(ga)}{extra}",
                     "result": "W" if gf > ga else "D" if gf == ga else "L"})
    return pd.DataFrame(rows)


def league_line(m: pd.DataFrame, club: str, name: str) -> str:
    """'<name>: 3rd of 20 in La Liga (35 pts from 16)' or a note for clubs outside the covered divisions."""
    country = club.split(":", 1)[0]
    lg = m[(m.season == SEASON) & (m.tier > 0) & (m.country == country)
           & ((m.home_id == club) | (m.away_id == club))]
    if lg.empty:
        return f"{name}: plays below the divisions we cover (rated from cup matches only)"
    comp, tier = lg.competition.iloc[-1], int(lg.tier.iloc[-1])
    table = m[(m.season == SEASON) & (m.competition == comp)]
    long = pd.concat([table[["home_id", "home_goals", "away_goals"]].set_axis(["c", "f", "a"], axis=1),
                      table[["away_id", "away_goals", "home_goals"]].set_axis(["c", "f", "a"], axis=1)])
    long["pts"] = np.select([long.f > long.a, long.f == long.a], [3, 1], 0)
    t = long.groupby("c").agg(p=("pts", "size"), pts=("pts", "sum"), gd=("f", "sum"), ga=("a", "sum"))
    t["gd"] = t.gd - t.ga
    t = t.sort_values(["pts", "gd"], ascending=False)
    pos = t.index.get_loc(club) + 1
    suffix = "th" if 10 <= pos % 100 <= 20 else {1: "st", 2: "nd", 3: "rd"}.get(pos % 10, "th")
    return (f"{name}: {pos}{suffix} of {len(t)} in the {DIVISIONS[country][tier]} "
            f"({int(t.loc[club, 'pts'])} pts from {int(t.loc[club, 'p'])}, GD {int(t.loc[club, 'gd']):+d})")


def other_leg(fixture: pd.Series, played: pd.DataFrame, fixtures: pd.DataFrame) -> tuple[str, pd.Series | None]:
    """Role of a two-legged semi-final fixture: 'leg2' (first leg played), 'leg2_pending' or 'leg1'."""
    same = lambda df: df[(df.competition == fixture.competition) & (df.season == fixture.season)  # noqa: E731
                         & (df.stage == fixture.stage) & (df.home_id == fixture.away_id) & (df.away_id == fixture.home_id)]
    first = same(played)
    if len(first):
        return "leg2", first.iloc[0]
    other = same(fixtures)
    if len(other) and (other.date < fixture.date).any():
        return "leg2_pending", None
    return "leg1", None


def cup_report(team_text: str, competition: str, offline: bool = False, now: pd.Timestamp | None = None,
               refresh_lower: bool = False) -> dict:
    """Forecast a club's next match in a domestic cup as a report dict (keys: see src.predict.laliga_report).

    Raises CupClubNotFoundError or src.predict.NoFixtureError.
    """
    from src.predict import NoFixtureError, top_scores
    from src.predict_ucl import p_home_side_through

    country = dict(CUPS.values())[competition]
    now = now or pd.Timestamp(datetime.now(timezone.utc))
    today = now.tz_localize(None).normalize() if now.tzinfo else now.normalize()
    calls = 0 if offline else refresh_cup(competition, refresh_lower)
    m, fx = load_cup_matches(), load_fixtures()
    clubs = season_cup_clubs(m, fx, competition)
    club = resolve_cup_club(team_text, clubs, country)
    name = clubs.set_index("club_id").name[club]

    mine = fx[(fx.competition == competition) & ((fx.home_id == club) | (fx.away_id == club))].sort_values("date") \
        if len(fx) else fx
    overdue, upcoming = (mine[mine.date < today], mine[mine.date >= today]) if len(mine) else (mine, mine)
    warnings = []
    if len(overdue):
        warnings.append(f"{len(overdue)} {competition} fixture(s) for {name} are past their date but have no result "
                        "(not refreshed yet, or postponed): "
                        + "; ".join(f"{r.home_raw} v {r.away_raw} {r.date:%Y-%m-%d}" for r in overdue.itertuples()))
    if upcoming.empty:
        out = m[(m.competition == competition) & (m.season == SEASON) & ((m.home_id == club) | (m.away_id == club))]
        status = "has no upcoming fixture in the published schedule (next round not drawn yet, or knocked out)"
        if len(overdue):
            status = "has no upcoming fixture; " + warnings[0] + ". Refresh the data (not offline) to get the result"
        elif len(out):
            last = out.sort_values("date").iloc[-1]
            status += f"; last {competition} match: {last.home_raw} {int(last.home_goals)}-{int(last.away_goals)} {last.away_raw}"
        raise NoFixtureError(f"{name} {status}. Not guessing.")
    fixture = upcoming.iloc[0]

    before = m[m.date < fixture.date]
    rows = pd.concat([before, fx[fx.date <= fixture.date]], ignore_index=True)
    rows = rows.sort_values(["date", "competition", "home_id"], kind="stable").reset_index(drop=True)
    pre, _ = run_cup_elo(rows, load_params())
    d = add_features(rows, pre)
    d["target_home_goals"], d["target_away_goals"] = d.home_goals, d.away_goals
    d["target_result"] = np.where(d.home_goals.isna(), None,
                                  np.select([d.home_goals > d.away_goals, d.home_goals == d.away_goals], ["H", "D"], "A"))
    train = d[d.target_result.notna() & (d.season >= FIRST_FIT_SEASON)]
    model = candidates()[model_name()].fit(train)
    row = d[d.match_id == fixture.match_id]
    lam_h, lam_a = (float(x[0]) for x in model.expected_goals(row))
    grid = model.score_grid(row)[0]
    r = row.iloc[0]
    home, away = fixture.home_raw, fixture.away_raw

    rule = decider(competition, fixture.stage)
    if rule == "two_leg":
        role, first = other_leg(fixture, before, fx)
        ph = p_home_side_through(model, row, role, first, SEASON)
        desc = {"leg1": f"first leg of two; return leg at {away}",
                "leg2_pending": f"second leg; first leg at {away} not played yet",
                "leg2": (f"second leg; first leg {first.home_raw} {int(first.home_goals)}-{int(first.away_goals)} "
                         f"{first.away_raw}" if first is not None else "")}[role]
    else:
        from src.cup_model import p_home_through
        ph = p_home_through(grid, lam_h, lam_a, rule)
        desc = ("single match: penalties if level after 90 minutes" if rule == "pens"
                else "single match: extra time, then penalties if level")
    div = lambda cid, t: DIVISIONS[country].get(int(t), "below the covered divisions")  # noqa: E731
    h2h = before[before.tier.eq(0) & (((before.home_id == fixture.home_id) & (before.away_id == fixture.away_id))
                                      | ((before.home_id == fixture.away_id) & (before.away_id == fixture.home_id)))]
    stage = stage_label(competition, fixture.stage)
    return {
        "competition": competition, "team": name, "home": home, "away": away,
        "title": f"{home} vs {away}{' (neutral venue)' if fixture.neutral else ''}",
        "when": f"{fixture.date:%a %d %b %Y}", "kickoff_date": fixture.date.date().isoformat(),
        "stage": stage, "stage_raw": fixture.stage, "season": SEASON,
        "proba": [float(x) for x in model.predict_proba(row)[0]], "xg_home": lam_h, "xg_away": lam_a,
        "top_scores": top_scores(grid),
        "ratings_label": "Rating (pyramid Elo)", "rating_home": float(r.home_elo), "rating_away": float(r.away_elo),
        "rating_home_text": f"{home} {r.home_elo:.0f} ({div(fixture.home_id, r.home_tier)})",
        "rating_away_text": f"{away} {r.away_elo:.0f} ({div(fixture.away_id, r.away_tier)})",
        "through": {"desc": desc, "home": float(ph)},
        "context": [league_line(before, fixture.home_id, home), league_line(before, fixture.away_id, away)],
        "context_title": "League this season",
        "last5": {home: last_results(before, fixture.home_id), away: last_results(before, fixture.away_id)},
        "h2h_title": "Cup meetings in our data (since 2018-19): "
                     + ("; ".join(f"{x.date:%Y-%m-%d} {x.competition} {x.home_raw} {int(x.home_goals)}-{int(x.away_goals)} "
                                  f"{x.away_raw}" for x in h2h.tail(6).itertuples()) or "none"),
        "h2h": None,
        "data_note": f"results up to {before.date.max():%Y-%m-%d}; Highlightly calls this run: {calls}",
        "calls": calls, "warnings": warnings,
        "note": "Based on past league and cup results only - no lineups, injuries, rotation or odds. Backtest "
                "2022-23..2025-26: RPS 0.195 per match (division-only model 0.206); going through: Brier 0.196.",
    }


def predict_cup(team_text: str, competition: str, offline: bool = False, refresh_lower: bool = False) -> int:
    """CLI entry point. Returns a process exit code."""
    from src.predict import NoFixtureError, print_report

    try:
        rep = cup_report(team_text, competition, offline, refresh_lower=refresh_lower)
    except CupClubNotFoundError as e:
        print(e)
        return 2
    except NoFixtureError as e:
        print(e)
        return 1
    print_report(rep)
    return 0
