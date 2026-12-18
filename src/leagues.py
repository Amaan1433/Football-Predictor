"""The domestic leagues predicted match by match (La Liga, Premier League): what differs between them.

Both use the same pipeline: DataHub history (results + shots) up to 2025-26, the current season
from Highlightly, the same features and models, and their own tuned settings and reports.
La Liga keeps its original file names.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


@dataclass(frozen=True)
class League:
    key: str              # CLI value
    name: str             # shown to people and stored in the prediction history
    competition: str      # value of the `competition` column in the matches table
    datahub_slug: str     # https://datahub.io/football/<slug>
    highlightly_id: int
    tz: str               # DataHub dates are local match dates
    tz_label: str
    file_prefix: str      # "" for La Liga (original names), "epl_" for the Premier League

    @property
    def raw_dir(self) -> Path:
        return ROOT / "data" / "raw" / f"datahub_{'laliga' if self.key == 'laliga' else self.key}"

    def processed(self, name: str) -> Path:
        """e.g. processed('matches.csv') -> data/processed/epl_matches.csv"""
        return ROOT / "data" / "processed" / f"{self.file_prefix}{name}"

    @property
    def config_path(self) -> Path:
        return ROOT / "models" / f"{self.file_prefix}config.json"

    def report(self, name: str) -> Path:
        return ROOT / "reports" / f"{self.file_prefix}{name}"

    @property
    def aliases(self) -> dict[str, str]:
        from src.names import ALIASES, EPL_ALIASES
        return ALIASES if self.key == "laliga" else EPL_ALIASES


LALIGA = League("laliga", "La Liga", "LaLiga", "spanish-la-liga", 119924, "Europe/Madrid", "Madrid", "")
EPL = League("epl", "Premier League", "PremierLeague", "english-premier-league", 33973, "Europe/London", "UK", "epl_")
LEAGUES = {lg.key: lg for lg in (LALIGA, EPL)}
LEAGUE_NAMES = frozenset(lg.name for lg in LEAGUES.values())


def by_name(name: str) -> League:
    """League from its display name ('La Liga', 'Premier League')."""
    return next(lg for lg in LEAGUES.values() if lg.name == name)
