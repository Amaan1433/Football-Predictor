"""Premier League support: names, tables, history grading, and La Liga staying as it was."""

from __future__ import annotations

import pandas as pd
import pytest

from src.history import with_outcomes
from src.leagues import EPL, LALIGA, LEAGUE_NAMES, by_name
from src.names import ALIASES, EPL_ALIASES, check_mapped, UnmappedTeamError
from src.predict import TeamNotFoundError, resolve_team, stats_cap


def test_la_liga_keeps_its_original_files():
    assert LALIGA.processed("matches.csv").name == "matches.csv"
    assert LALIGA.config_path.name == "config.json"
    assert LALIGA.raw_dir.name == "datahub_laliga"
    assert EPL.processed("matches.csv").name == "epl_matches.csv"
    assert EPL.config_path.name == "epl_config.json"
    assert by_name("Premier League") is EPL and LEAGUE_NAMES == {"La Liga", "Premier League"}


def test_epl_names_map_datahub_and_highlightly_spellings_together():
    assert EPL_ALIASES["Man United"] == EPL_ALIASES["Manchester United"] == "Manchester United"
    assert EPL_ALIASES["Nott'm Forest"] == EPL_ALIASES["Nottingham Forest"]
    assert EPL_ALIASES["Wolves"] == "Wolverhampton Wanderers"
    with pytest.raises(UnmappedTeamError):
        check_mapped(["Barcelona"], EPL_ALIASES)
    check_mapped(["Barcelona"], ALIASES)  # La Liga table unchanged


def test_resolve_team_is_per_league():
    assert resolve_team("man utd", EPL) == "Manchester United"
    assert resolve_team("spurs", EPL) == "Tottenham"
    with pytest.raises(TeamNotFoundError):
        resolve_team("Arsenal", LALIGA)
    with pytest.raises(TeamNotFoundError):
        resolve_team("Barcelona", EPL)


def test_epl_fetches_more_stats_per_run_than_la_liga():
    # Premier League current-season shots are fetched on demand only, so a first run needs more
    assert stats_cap(EPL) > stats_cap(LALIGA)


def test_history_grades_premier_league_without_stage():
    h = pd.DataFrame({"competition": ["Premier League", "Premier League"], "season": ["2026-27"] * 2,
                      "stage": ["matchweek 16", "matchweek 17"], "home": ["A", "C"], "away": ["B", "D"],
                      "p_home": [0.6, 0.3], "p_draw": [0.25, 0.3], "p_away": [0.15, 0.4]})
    results = pd.DataFrame({"competition": ["Premier League", "La Liga"], "season": ["2026-27"] * 2,
                            "stage": ["", ""], "home": ["A", "C"], "away": ["B", "D"],
                            "home_goals": [2, 0], "away_goals": [0, 1]})
    out = with_outcomes(h, results)
    assert out.result.tolist() == ["2-0", ""]  # same names in another league do not match
    assert out.correct.iloc[0] == 1.0


@pytest.mark.skipif(not EPL.processed("matches.csv").exists(), reason="run `python -m src.build_tables --league epl`")
def test_epl_tables_complete_seasons():
    m = pd.read_csv(EPL.processed("matches.csv"))
    sizes = m[m.season < "2026-27"].groupby("season").size()
    assert set(sizes) <= {380, 462} and len(sizes) == 33
    assert m.competition.eq("PremierLeague").all()
    assert m[(m.season >= "2000-01") & (m.season < "2026-27")].home_sot.notna().all()
