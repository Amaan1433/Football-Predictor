"""Cup data: openfootball score formats, both line layouts, club-name rules."""

from __future__ import annotations

import pytest

from src.cups import (MID_LINE_RE, V_LINE_RE, club_key, is_neutral, norm_name, parse_cup_score, parse_txt,
                      resolve_keys)


@pytest.mark.parametrize("text, h, a, aet, pens", [
    ("1-0 (1-0)", 1, 0, False, None),                       # half-time in brackets
    ("0-2 a.e.t. (0-0)", 0, 0, True, None),                 # 90-minute score in brackets
    ("5-4 pen. 0-0 a.e.t. (0-0)", 0, 0, True, "home"),
    ("4-5 pen. 4-4 a.e.t. (3-3, 2-0)", 3, 3, True, "away"),
    ("10-9 pen. (1-1, 0-1)", 1, 1, False, "home"),          # League Cup: straight to penalties
    ("3-4 pen. (0-0)", 0, 0, False, "away"),
])
def test_cup_score_formats(text, h, a, aet, pens):
    s = parse_cup_score(text)
    assert (s["home_goals"], s["away_goals"], s["aet"], s["pens_winner"]) == (h, a, aet, pens)


def test_both_line_layouts():
    v = V_LINE_RE.match("    19:45  Tamworth FC             v Huddersfield Town        1-0 (1-0)")
    assert (v["home"], v["away"], v["score"]) == ("Tamworth FC", "Huddersfield Town", "1-0 (1-0)")
    mid = MID_LINE_RE.match("  15:00  Nalón CF                 3-4 pen. 1-1 a.e.t. (1-1, 0-1)  SD Solares")
    assert (mid["home"], mid["away"], mid["score"]) == ("Nalón CF", "SD Solares", "3-4 pen. 1-1 a.e.t. (1-1, 0-1)")


def test_parse_txt_skips_scorers_fixtures_and_unplayed(tmp_path):
    f = tmp_path / "2024-25_cup.txt"
    f.write_text("= Cup\n\n▪ Round 1\n  Sat Nov 2 2024\n"
                 "    15:00  A FC   v B FC   2-1 (1-0)\n"
                 "              (Someone 12', Other 80'; Third 55')\n"
                 "           C FC   v D FC   [cancelled]\n"
                 "           E FC   v F FC\n"
                 "  Sat Jan 4\n           G FC   v H FC   0-0 (0-0)\n", encoding="utf-8")
    df, odd = parse_txt(f, "2024-25", "Copa del Rey")
    assert odd == []
    assert list(df.home_raw) == ["A FC", "G FC"]
    assert str(df.date.iloc[1].date()) == "2025-01-04"  # January belongs to the season's second year


def test_names():
    assert norm_name("RC Celta de Vigo") == "celta vigo"
    assert norm_name("Real Madrid C.F.") == "real madrid"
    assert norm_name("Real Sociedad B") == "real sociedad b"      # reserve team stays a separate club
    assert norm_name("FC Barcelona B") != norm_name("FC Barcelona")
    assert club_key("RC Celta de Vigo", "ESP") == club_key("RC Celta", "ESP") == "celta"
    league = {"bolton wanderers", "bradford city", "real oviedo", "west ham united"}
    keys = resolve_keys({"Bolton", "Oviedo", "Bradford Park Avenue", "Wolves"}, "ENG", league, set())
    assert keys["Bolton"] == "bolton wanderers"
    assert keys["Bradford Park Avenue"] == "bradford park avenue"   # a different club, not a prefix match
    assert keys["Wolves"] == "wolverhampton wanderers"              # alias
    assert resolve_keys({"Oviedo"}, "ESP", league, set())["Oviedo"] == "real oviedo"


def test_one_division_per_season_catches_shared_ids():
    import pandas as pd
    from src.cups import check_one_division_per_season
    m = pd.DataFrame({"season": ["2026-27"] * 2, "competition": ["ESP1", "ESP2"], "tier": [1, 2],
                      "home_id": ["ESP:real sociedad", "ESP:real sociedad"], "away_id": ["ESP:a", "ESP:b"]})
    with pytest.raises(ValueError, match="two divisions"):
        check_one_division_per_season(m)


def test_tie_rules_and_penalty_shootout_probability():
    import numpy as np
    from src.cup_model import decider, p_home_through
    assert decider("League Cup", "Round of 16") == "pens" and decider("League Cup", "Final") == "et"
    assert decider("League Cup", "Semi-finals") == decider("Copa del Rey", "Semi-finals") == "two_leg"
    assert decider("FA Cup", "Round of 64") == decider("Supercopa", "Semi-finals") == "et"
    grid = np.zeros((11, 11))
    grid[1, 0], grid[1, 1], grid[0, 1] = 0.5, 0.3, 0.2   # home win 0.5, draw 0.3, away win 0.2
    assert p_home_through(grid, 1.0, 1.0, "pens") == pytest.approx(0.5 + 0.15)


def test_neutral_venues():
    assert is_neutral("Supercopa", "Semi-finals") and is_neutral("FA Cup", "Semifinals")
    assert is_neutral("League Cup", "Final") and not is_neutral("League Cup", "Semi-finals")
    assert not is_neutral("Copa del Rey", "Round of 32")
