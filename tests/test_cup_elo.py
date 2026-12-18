"""Pyramid Elo rules: ratings carry through promotion, newcomers and outsiders enter where specified."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.cup_elo import CupEloParams, run_cup_elo
from src.features import _goal_mult


def _m(rows):
    df = pd.DataFrame(rows, columns=["date", "season", "competition", "tier", "home_id", "away_id",
                                     "home_goals", "away_goals", "neutral"])
    df["date"] = pd.to_datetime(df.date)
    df["country"] = "ENG"
    df["match_id"] = [f"m{i}" for i in range(len(df))]
    return df


P = CupEloParams(k_league=20, k_cup=20, h_league=0, h_cup=0, season_regress=0.0, tier_gap=100, outsider_gap=50)


def test_first_season_tiers_and_promoted_club_keeps_rating():
    m = _m([
        ("2020-08-01", "2020-21", "ENG1", 1, "ENG:a", "ENG:b", 3, 0, False),
        ("2020-08-01", "2020-21", "ENG2", 2, "ENG:c", "ENG:d", 2, 0, False),
        # 2021-22: c promoted, b relegated
        ("2021-08-01", "2021-22", "ENG1", 1, "ENG:a", "ENG:c", 0, 0, False),
        ("2021-08-01", "2021-22", "ENG2", 2, "ENG:b", "ENG:d", 0, 0, False),
    ])
    pre, _ = run_cup_elo(m, P)
    assert pre.home_elo[0] == pre.away_elo[0] == 1500 and pre.home_elo[1] == 1400  # tier gap
    assert pre.home_tier[1] == 2
    # c won its only match; that rating is carried into the top division unchanged
    c_after = 1400 + 20 * (1 - 0.5) * _goal_mult(2)
    assert pre.away_elo[2] == pytest.approx(c_after)
    assert pre.away_tier[2] == 1


def test_newcomer_enters_at_relegated_level_and_outsider_below_lowest_division():
    m = _m([
        ("2020-08-01", "2020-21", "ENG1", 1, "ENG:a", "ENG:b", 1, 1, False),
        ("2020-08-01", "2020-21", "ENG2", 2, "ENG:c", "ENG:d", 1, 1, False),
        # 2021-22: d leaves the covered divisions downwards, newcomer e replaces it in tier 2
        ("2021-08-01", "2021-22", "ENG1", 1, "ENG:a", "ENG:b", 1, 1, False),
        ("2021-08-01", "2021-22", "ENG2", 2, "ENG:c", "ENG:e", 1, 1, False),
        ("2021-11-01", "2021-22", "FA Cup", 0, "ENG:x", "ENG:a", np.nan, np.nan, False),  # non-league club
    ])
    pre, _ = run_cup_elo(m, P)
    assert pre.away_elo[3] == pytest.approx(1400)          # e enters at d's final rating (1400, draws only)
    assert pre.home_elo[4] == pytest.approx(1400 - 50)     # outsider: tier-2 mean minus outsider_gap
    assert pre.home_tier[4] == 3 and pre.away_tier[4] == 1
