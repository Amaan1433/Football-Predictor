"""Domestic cups (FA Cup, League Cup, Copa del Rey, Supercopa) and the league pyramids behind them.

Builds cup_matches: one row per match of the English and Spanish leagues (all covered tiers)
and the four cups, with 90-minute scores and one club id per club across all sources.
History comes from openfootball text files, recent seasons from cached Highlightly files.
Never calls an API.
"""

from __future__ import annotations

import re
from datetime import date
from pathlib import Path

import pandas as pd

from src.europe import MONTHS, parse_score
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
