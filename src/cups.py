"""Domestic cups (FA Cup, League Cup, Copa del Rey, Supercopa) and the league pyramids behind them.

Builds cup_matches: one row per match of the English and Spanish leagues (all covered tiers)
and the four cups, with 90-minute scores and one club id per club across all sources.
History comes from openfootball text files, recent seasons from cached Highlightly files.
Never calls an API.
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path

import pandas as pd

from src.europe import MONTHS, parse_score
from src.build_tables import PROCESSED_DIR
from src.ingest import OPENFOOTBALL_DIR

PYRAMID_DIR = OPENFOOTBALL_DIR / "pyramids"
# file stem -> (competition, tier); tier 0 = cup
OPENFOOTBALL_FILES = {
    "1-premierleague": ("ENG1", 1), "2-championship": ("ENG2", 2), "3-league1": ("ENG3", 3),
    "4-league2": ("ENG4", 4), "5-nationalleague": ("ENG5", 5), "facup": ("FA Cup", 0), "eflcup": ("League Cup", 0),
    "1-liga": ("ESP1", 1), "2-liga2": ("ESP2", 2), "cup": ("Copa del Rey", 0),
}
TIME = r"(?:\d{1,2}[:.]\d{2}\s+)?"
DATE_LINE_RE = re.compile(r"^\s*(?:Mon|Tue|Wed|Thu|Fri|Sat|Sun) (\w{3}) (\d{1,2})(?: (\d{4}))?\s*$")
# Newer files: "Home  v  Away   1-0 (1-0)"; older files: "Home   1-0 (1-0)   Away"
V_LINE_RE = re.compile(rf"^\s*{TIME}(?P<home>\S.*?)\s+v\s+(?P<away>\S.*?)\s{{2,}}(?P<score>\S.*?)\s*$")
MID_LINE_RE = re.compile(rf"^\s*{TIME}(?P<home>\S.*?)\s{{2,}}(?P<score>\d+-\d+(?:\s\S+)*?)\s{{2,}}(?P<away>\S.*?)\s*$")
# League Cup ties that go straight to penalties: "4-2 pen. (1-1, 0-1)" = shoot-out, then (90 minutes, half-time)
PEN_ONLY_RE = re.compile(r"^(?P<a>\d+)-(?P<b>\d+) pen\. \((?P<h>\d+)-(?P<w>\d+)(?:, \d+-\d+)?\)$")
FIXTURE_RE = re.compile(rf"^\s*{TIME}\S.*?\s+v\s+\S.*?\s*$")
SCORER_RE = re.compile(r"^\s*\(?[^()]*\d+'")  # goalscorer lines under a match: "(Erling HAALAND 34', ...)"
NOT_PLAYED = ("[cancelled]", "[annulled]", "[awarded]", "[abandoned]", "[postponed]")  # anywhere in the line


def parse_cup_score(text: str) -> dict | None:
    """parse_score plus the penalties-without-extra-time format; None for matches not played."""
    text = text.strip()
    if not text:
        return None
    p = PEN_ONLY_RE.match(text)
    if p:
        return {"home_goals": int(p["h"]), "away_goals": int(p["w"]), "aet": False,
                "pens_winner": "home" if int(p["a"]) > int(p["b"]) else "away",
                "home_goals_aet": None, "away_goals_aet": None}
    return parse_score(text)


def parse_txt(path: Path, season: str, competition: str) -> tuple[pd.DataFrame, list[str]]:
    """One openfootball league or cup text file -> (played matches, lines with an unrecognised score)."""
    rows, odd, stage, cur = [], [], None, None
    start = int(season[:4])
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.startswith("▪"):
            stage = line.lstrip("▪ ").strip()
            continue
        if not line.strip() or line.lstrip().startswith(("#", "=")) or SCORER_RE.match(line):
            continue
        d = DATE_LINE_RE.match(line)
        if d:
            month, day = MONTHS[d[1]], int(d[2])
            cur = date(int(d[3]) if d[3] else (start if month >= 7 else start + 1), month, day)
            continue
        if any(x in line for x in NOT_PLAYED):
            continue
        m = V_LINE_RE.match(line) or MID_LINE_RE.match(line)
        if not m and FIXTURE_RE.match(line):
            continue  # scheduled, no score yet
        if not m:
            odd.append(f"{path.parent.name}/{path.name}: {line.strip()}")
            continue
        try:
            score = parse_cup_score(m["score"])
        except ValueError:
            odd.append(f"{path.parent.name}/{path.name}: {line.strip()}")
            continue
        if score is None:
            continue
        if cur is None:
            raise ValueError(f"{path.name}: match before any date: {line!r}")
        rows.append({"date": pd.Timestamp(cur), "season": season, "competition": competition, "stage": stage,
                     "home_raw": m["home"].strip(), "away_raw": m["away"].strip(), **score})
    return pd.DataFrame(rows), odd


def load_openfootball() -> tuple[pd.DataFrame, list[str]]:
    """Every cached pyramid and cup file; returns (matches with country and tier, unrecognised lines)."""
    frames, odd = [], []
    for path in sorted(PYRAMID_DIR.glob("*/*.txt")):
        season, stem = path.stem.split("_", 1)
        competition, tier = OPENFOOTBALL_FILES[stem]
        df, bad = parse_txt(path, season, competition)
        odd += bad
        if len(df):
            frames.append(df.assign(country=path.parent.name, tier=tier, source="openfootball"))
    return pd.concat(frames, ignore_index=True), odd



# ------------------------------------------------------------------ Highlightly (recent seasons)

def _hl(competition: str, country: str, tier: int, league_key, years) -> list[tuple]:
    return [(competition, country, tier, league_key, y) for y in years]


# (competition, country, tier, Highlightly league id, season start year)
HIGHLIGHTLY_SOURCES = [
    *_hl("ENG1", "ENG", 1, 33973, [2026]), *_hl("ENG2", "ENG", 2, 34824, [2026]),
    *_hl("ENG3", "ENG", 3, 35675, [2025, 2026]), *_hl("ENG4", "ENG", 4, 36526, [2025, 2026]),
    *_hl("ENG5", "ENG", 5, 37377, [2025, 2026]),
    *_hl("ESP1", "ESP", 1, 119924, [2026]), *_hl("ESP2", "ESP", 2, 120775, [2025, 2026]),
    *_hl("FA Cup", "ENG", 0, 39079, [2025, 2026]), *_hl("League Cup", "ENG", 0, 41632, [2025, 2026]),
    *_hl("Copa del Rey", "ESP", 0, 122477, [2025, 2026]), *_hl("Supercopa", "ESP", 0, 473940, range(2020, 2027)),
]
# Extra-time matches whose events are missing or contradict the listed score: the 90-minute
# score cannot be known, so they are left out (checked 2026-12-18).
EXCLUDED_HIGHLIGHTLY = {
    ("Huesca", "Osasuna", "2025-12-17"), ("Real Ávila", "Rayo Vallecano", "2025-12-04"),
    ("Los Garres", "Manises", "2025-10-04"), ("Güímar", "Hortaleza", "2026-10-11"),
}
# openfootball lines that contradict themselves: "CP Cacereño 2-3 a.e.t. (2-3, 1-0) CD Castellón" has a
# 90-minute score that would not have gone to extra time.
EXCLUDED_OPENFOOTBALL = {("CP Cacereño", "CD Castellón", "2023-10-31")}
NEUTRAL_STAGES = {"FA Cup": {"Semifinals", "Semi-finals", "Final"}, "League Cup": {"Final"},
                  "Copa del Rey": {"Final"}}


def is_neutral(competition: str, stage: str | None) -> bool:
    """Wembley semi-finals and finals, cup finals; every Supercopa match (played at one venue)."""
    return competition == "Supercopa" or (stage or "") in NEUTRAL_STAGES.get(competition, set())


def load_highlightly() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Cached Highlightly seasons -> (played matches, upcoming cup fixtures, notes on skipped matches)."""
    from src.api_client import cached
    from src.europe import _event_score
    from src.ingest import highlightly_season_path, is_fa_cup_qualifying, season_label

    played, upcoming, notes = [], [], []
    for competition, country, tier, league_id, year in HIGHLIGHTLY_SOURCES:
        path = highlightly_season_path(year, league_id)
        for x in json.loads(path.read_text(encoding="utf-8")):
            rnd = x.get("round")
            if competition == "FA Cup" and is_fa_cup_qualifying(rnd):
                continue
            home, away, when = x["homeTeam"]["name"], x["awayTeam"]["name"], x["date"][:10]
            row = {"date": pd.Timestamp(when), "season": season_label(year), "competition": competition,
                   "stage": rnd, "home_raw": home, "away_raw": away, "country": country, "tier": tier,
                   "source": "highlightly", "home_goals": None, "away_goals": None, "aet": False,
                   "pens_winner": None, "home_goals_aet": None, "away_goals_aet": None}
            state = x["state"]
            desc = state["description"]
            if desc == "Not started" and tier == 0:
                upcoming.append(row)
                continue
            if not desc.startswith("Finished"):
                continue
            listed = tuple(int(v) for v in state["score"]["current"].split(" - "))
            row["home_goals"], row["away_goals"] = listed
            pens = state["score"].get("penalties")
            if pens:
                ph, pa = (int(v) for v in pens.split(" - "))
                row["pens_winner"] = "home" if ph > pa else "away"
            if desc == "Finished after extra time":
                if (home, away, when) in EXCLUDED_HIGHLIGHTLY:
                    notes.append(f"excluded (no usable events): {competition} {when} {home} v {away}")
                    continue
                detail = cached("highlightly", f"/matches/{x['id']}")
                if detail is None:
                    notes.append(f"skipped (extra time, no details fetched): {competition} {when} {home} v {away}")
                    continue
                detail = detail[0] if isinstance(detail, list) else detail
                s90, s120 = _event_score(detail, home, 90, False), _event_score(detail, home, 120, False)
                if s120 != listed:
                    raise ValueError(f"{competition} {when} {home} v {away}: events {s120} != listed {listed}")
                row.update(home_goals=s90[0], away_goals=s90[1], aet=True,
                           home_goals_aet=s120[0], away_goals_aet=s120[1])
            played.append(row)
    return pd.DataFrame(played), pd.DataFrame(upcoming), notes


# ------------------------------------------------------------------ club names

LEGAL_WORDS = {"fc", "afc", "cf", "cd", "ud", "sd", "sad", "rcd", "rc", "ca", "cp", "sc", "ad", "ce", "ue", "club",
               "de", "del", "the", "football", "futbol"}


def norm_name(name: str) -> str:
    """Accent-free lowercase name without legal-form words: 'RC Celta de Vigo' -> 'celta vigo'."""
    import unicodedata
    s = "".join(c for c in unicodedata.normalize("NFKD", name) if not unicodedata.combining(c)).casefold()
    s = s.replace(".", "")                       # "C.F." -> "cf" (a legal word); keeps reserve-team "B"
    s = re.sub(r"[^\w\s]", " ", s)
    return " ".join(t for t in s.split() if t not in LEGAL_WORDS)



# Same club, different spellings (keys after norm_name). Found by checking that every new club
# in a division was in the division above or below the season before (2026-12-18).
KEY_ALIASES = {
    "ESP": {"celta vigo": "celta", "deportivo alaves": "alaves", "real betis balompie": "real betis",
            "rayo vallecano madrid": "rayo vallecano", "espanyol barcelona": "espanyol",
            "athletic bilbao": "athletic"},
    "ENG": {"wolves": "wolverhampton wanderers", "qpr": "queens park rangers", "accrington st": "accrington stanley",
            "west brom": "west bromwich albion"},
}


def club_key(name: str, country: str) -> str:
    k = norm_name(name)
    return KEY_ALIASES.get(country, {}).get(k, k)


def resolve_keys(names: set[str], country: str, league_keys: set[str], other_keys: set[str]) -> dict[str, str]:
    """Map raw names to club keys: exact key, else the unique league club whose key starts with it
    ('bolton' -> 'bolton wanderers'), else 'real <key>' in Spain ('oviedo' -> 'real oviedo'), else its own key."""
    out = {}
    for n in names:
        k = club_key(n, country)
        if k in league_keys or k in other_keys:
            out[n] = k
            continue
        starts = [x for x in league_keys if x.startswith(k + " ")]
        if len(starts) == 1:
            out[n] = starts[0]
        elif country == "ESP" and f"real {k}" in league_keys:
            out[n] = f"real {k}"
        else:
            out[n] = k
    return out



# ------------------------------------------------------------------ build

CUP_MATCHES_PATH = PROCESSED_DIR / "cup_matches.csv"
CUP_FIXTURES_PATH = PROCESSED_DIR / "cup_fixtures.csv"
CUP_COMPETITIONS = ["FA Cup", "League Cup", "Copa del Rey", "Supercopa"]


def check_one_division_per_season(m: pd.DataFrame) -> None:
    """A club plays in one division per season; two means two clubs share an id (e.g. a reserve team)."""
    lg = m[m.tier > 0]
    long = pd.concat([lg[["season", "competition", "home_id"]].set_axis(["season", "competition", "club"], axis=1),
                      lg[["season", "competition", "away_id"]].set_axis(["season", "competition", "club"], axis=1)])
    n = long.drop_duplicates().groupby(["season", "club"]).competition.agg(sorted)
    bad = n[n.map(len) > 1]
    if len(bad):
        raise ValueError("Clubs in two divisions in one season (two clubs share an id?):\n  "
                         + "\n  ".join(f"{s} {c}: {v}" for (s, c), v in bad.items()))


def build_cup_matches() -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """(played league + cup matches, upcoming cup fixtures, notes). Highlightly replaces openfootball
    for any (competition, season) it covers; club ids are '<country>:<key>'."""
    from src.europe import _with_match_id, check_dates_in_season

    of, odd = load_openfootball()
    hl, up, notes = load_highlightly()
    covered = set(zip(hl.competition, hl.season))
    of = of[[(c, s) not in covered for c, s in zip(of.competition, of.season)]]
    bad = [(h, a, d.strftime("%Y-%m-%d")) in EXCLUDED_OPENFOOTBALL for h, a, d in zip(of.home_raw, of.away_raw, of.date)]
    notes += [f"excluded (contradictory score): {r.competition} {r.date.date()} {r.home_raw} v {r.away_raw}"
              for r in of[bad].itertuples()]
    of = of[[not b for b in bad]]
    played = pd.concat([of, hl], ignore_index=True)
    played["neutral"] = [is_neutral(c, s) for c, s in zip(played.competition, played.stage)]
    up = up.assign(neutral=[is_neutral(c, s) for c, s in zip(up.competition, up.stage)]) if len(up) else up

    for cty in ("ENG", "ESP"):
        lg = played[(played.country == cty) & (played.tier > 0) & (played.source == "openfootball")]
        league_keys = {club_key(n, cty) for n in pd.concat([lg.home_raw, lg.away_raw])}
        both = pd.concat([played[played.country == cty], up[up.country == cty]]) if len(up) else played[played.country == cty]
        keys = resolve_keys(set(both.home_raw) | set(both.away_raw), cty, league_keys, set())
        for df in (played, up):
            if not len(df):
                continue
            sel = df.country == cty
            df.loc[sel, "home_id"] = cty + ":" + df.loc[sel, "home_raw"].map(keys)
            df.loc[sel, "away_id"] = cty + ":" + df.loc[sel, "away_raw"].map(keys)
    check_dates_in_season(played)
    check_one_division_per_season(played)
    notes += [f"unrecognised line: {x}" for x in odd]
    return _with_match_id(played), (_with_match_id(up) if len(up) else up), notes


def main() -> None:
    m, fx, notes = build_cup_matches()
    CUP_MATCHES_PATH.parent.mkdir(parents=True, exist_ok=True)
    m.to_csv(CUP_MATCHES_PATH, index=False)
    fx.to_csv(CUP_FIXTURES_PATH, index=False)
    print(f"Wrote {len(m)} played matches, {len(fx)} upcoming cup fixtures")
    for n in notes:
        print(f"  note: {n}")
    print(m.pivot_table(index="season", columns="competition", values="match_id", aggfunc="count").fillna(0).astype(int).to_string())


if __name__ == "__main__":
    main()
