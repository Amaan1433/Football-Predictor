"""API meter: Highlightly calls left today and what a prediction run would cost, from the cache alone.

No network calls here. A run re-downloads a season listing only when its cached pages are
older than the refresh age (12 h), and per-match details only when they are not cached yet,
so the cost can be counted ahead of time from the cache files. Two parts can only be bounded:
matches that finish between now and the refresh (their stats / extra-time details are counted
from fixtures already past kickoff), and a listing that grows by a page.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone

import pandas as pd

from src.api_client import PROVIDERS, _cache_path, _read_usage, calls_today
from src.ingest import (CURRENT_SEASON_START, HIGHLIGHTLY_DOMESTIC_IDS, HIGHLIGHTLY_LALIGA_ID, HIGHLIGHTLY_MAX_AGE_H,
                        HIGHLIGHTLY_UCL_ID, highlightly_season_path)
from src.leagues import LALIGA, League

PROVIDER = "highlightly"
FINISHED = {"Finished", "Finished after extra time", "Finished after penalties"}
EXTRA_TIME = {"Finished after extra time", "Finished after penalties"}


@dataclass
class Meter:
    """Today's Highlightly budget (UTC day)."""
    budget: int
    used: int
    provider_remaining: int | None  # from the last response's rate-limit header today, if any

    @property
    def left(self) -> int:
        own = self.budget - self.used
        return own if self.provider_remaining is None else min(own, self.provider_remaining)


@dataclass
class Cost:
    """Calls a run would make, split by part. exact=False: a lower bound (something was never cached)."""
    parts: dict[str, int] = field(default_factory=dict)
    exact: bool = True

    @property
    def total(self) -> int:
        return sum(self.parts.values())

    def add(self, name: str, calls: int) -> None:
        if calls:
            self.parts[name] = self.parts.get(name, 0) + calls


def meter() -> Meter:
    """Calls used today and the provider-reported remaining count (latest network call today)."""
    today = datetime.now(timezone.utc).date().isoformat()
    rows = [r for r in _read_usage() if r["provider"] == PROVIDER and r["cached"] == "False"
            and r["timestamp_utc"].startswith(today) and r["ratelimit_remaining"]]
    remaining = int(rows[-1]["ratelimit_remaining"]) if rows else None
    return Meter(PROVIDERS[PROVIDER].daily_budget, calls_today(PROVIDER), remaining)


def _page(league_id: int, offset: int, start_year: int):
    params = {"leagueId": league_id, "season": start_year, "limit": 100, "offset": offset}
    return _cache_path(PROVIDERS[PROVIDER], "/matches", params)


def listing_cost(league_id: int, start_year: int = CURRENT_SEASON_START,
                 max_age_h: float = HIGHLIGHTLY_MAX_AGE_H) -> tuple[int, bool]:
    """(calls, exact) to refresh one season listing: stale or missing pages of 100 matches."""
    first = _page(league_id, 0, start_year)
    if not first.exists():
        return 1, False  # never downloaded: at least one page, size unknown
    total = json.loads(first.read_text(encoding="utf-8"))["pagination"]["totalCount"]
    pages = max(1, math.ceil(total / 100))
    now = time.time()
    stale = sum(1 for k in range(pages)
                if not (p := _page(league_id, k * 100, start_year)).exists()
                or now - p.stat().st_mtime >= max_age_h * 3600)
    return stale, True


def _season(league_id: int) -> list[dict]:
    path = highlightly_season_path(CURRENT_SEASON_START, league_id)
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else []


def _past_kickoff(m: dict, now: pd.Timestamp) -> bool:
    return m["state"]["description"] == "Not started" and pd.Timestamp(m["date"]) <= now


def stats_cost(teams: set[str], cap: int, refreshing: bool, now: pd.Timestamp, league: League = LALIGA) -> int:
    """Per-match stats the run would fetch for these teams (capped like fetch_season_stats)."""
    from src.api_client import cached

    aliases = league.aliases
    n = 0
    for m in _season(league.highlightly_id):
        if not {aliases.get(m["homeTeam"]["name"]), aliases.get(m["awayTeam"]["name"])} & teams:
            continue
        if m["state"]["description"] == "Finished" and cached(PROVIDER, f"/statistics/{m['id']}") is None:
            n += 1
        elif refreshing and _past_kickoff(m, now):  # will show up as finished after the refresh
            n += 1
    return min(n, cap)


def extra_time_cost() -> int:
    """Champions League extra-time details not cached yet (1 call each)."""
    from src.api_client import cached

    return sum(1 for m in _season(HIGHLIGHTLY_UCL_ID)
               if m["state"]["description"] in EXTRA_TIME and cached(PROVIDER, f"/matches/{m['id']}") is None)


def laliga_cost(teams: set[str], now: pd.Timestamp | None = None) -> Cost:
    """Cost of `python -m src.predict --team ...` (La Liga) for a fixture between `teams`."""
    return league_cost(teams, LALIGA, now)


def league_cost(teams: set[str], league: League = LALIGA, now: pd.Timestamp | None = None) -> Cost:
    """Cost of a league prediction (src.predict.league_report) for a fixture between `teams`."""
    from src.predict import stats_cap

    now = now or pd.Timestamp(datetime.now(timezone.utc))
    c = Cost()
    calls, exact = listing_cost(league.highlightly_id)
    c.add(f"{league.name} fixtures and results", calls)
    c.exact &= exact
    c.add("match stats for the two teams", stats_cost(teams, stats_cap(league), calls > 0, now, league))
    return c


def cup_cost(competition: str, refresh_lower: bool = False) -> Cost:
    """Cost of a domestic cup prediction (src.predict_cup.refresh_cup)."""
    from src.api_client import cached
    from src.ingest import (CUP_SEASONS, HIGHLIGHTLY_CUP_IDS, HIGHLIGHTLY_LOWER_IDS, is_fa_cup_qualifying)
    from src.predict_cup import CUPS, LOWER_IDS, TOP_LEAGUE_IDS

    country = dict(CUPS.values())[competition]
    c = Cost()
    parts = [(f"{competition} fixtures and results", HIGHLIGHTLY_CUP_IDS[competition]),
             ("top-division fixtures and results", TOP_LEAGUE_IDS[country])]
    if refresh_lower:
        parts += [("lower divisions", HIGHLIGHTLY_LOWER_IDS[k]) for k in LOWER_IDS[country]]
    for name, league_id in parts:
        calls, exact = listing_cost(league_id)
        c.add(name, calls)
        c.exact &= exact
    et = 0  # fetch_cup_extra_time covers every cup season; count what is not cached yet
    for cup, seasons in CUP_SEASONS.items():
        for year in seasons:
            path = highlightly_season_path(year, HIGHLIGHTLY_CUP_IDS[cup])
            if not path.exists():
                continue
            for m in json.loads(path.read_text(encoding="utf-8")):
                if (m["state"]["description"] == "Finished after extra time"
                        and not (cup == "FA Cup" and is_fa_cup_qualifying(m.get("round")))
                        and cached(PROVIDER, f"/matches/{m['id']}") is None):
                    et += 1
    c.add("extra-time match details", et)
    return c


def ucl_cost(refresh_leagues: bool = False) -> Cost:
    """Cost of `python -m src.predict --competition ucl --team ...` (the same for every club)."""
    c = Cost()
    for name, league_id in [("La Liga fixtures and results", HIGHLIGHTLY_LALIGA_ID),
                            ("Champions League fixtures and results", HIGHLIGHTLY_UCL_ID)]:
        calls, exact = listing_cost(league_id)
        c.add(name, calls)
        c.exact &= exact
    c.add("extra-time match details", extra_time_cost())
    if refresh_leagues:
        for country, league_id in HIGHLIGHTLY_DOMESTIC_IDS.items():
            calls, exact = listing_cost(league_id)
            c.add("other domestic leagues", calls)
            c.exact &= exact
    return c
