"""API meter cost counting, prediction history outcomes and PDF export (no network)."""

from __future__ import annotations

import json
import os
import time

import numpy as np
import pandas as pd
import pytest

import src.budget as budget
from src.history import with_outcomes
from src.report_pdf import render_pdf


def _write_pages(tmp_path, total: int, ages_h: list[float]):
    paths = {}
    for k, age in enumerate(ages_h):
        p = tmp_path / f"page{k}.json"
        p.write_text(json.dumps({"data": [], "pagination": {"totalCount": total}}))
        t = time.time() - age * 3600
        os.utime(p, (t, t))
        paths[k * 100] = p
    return paths


@pytest.mark.parametrize("total, ages, expected", [
    (320, [1, 1, 1, 1], (0, True)),     # all 4 pages fresh
    (320, [13, 13, 13, 13], (4, True)),  # all stale
    (320, [1, 1, 13], (2, True)),        # page 3 stale, page 4 never cached
    (90, [20], (1, True)),
])
def test_listing_cost_counts_stale_and_missing_pages(tmp_path, monkeypatch, total, ages, expected):
    paths = _write_pages(tmp_path, total, ages)
    monkeypatch.setattr(budget, "_page", lambda lid, off, year: paths.get(off, tmp_path / f"missing{off}.json"))
    assert budget.listing_cost(1, max_age_h=12) == expected


def test_listing_cost_never_downloaded_is_a_lower_bound(tmp_path, monkeypatch):
    monkeypatch.setattr(budget, "_page", lambda lid, off, year: tmp_path / "none.json")
    assert budget.listing_cost(1) == (1, False)


def test_meter_left_uses_the_stricter_count():
    assert budget.Meter(100, 65, None).left == 35
    assert budget.Meter(100, 65, 30).left == 30


def test_cost_totals_and_skips_zero_parts():
    c = budget.Cost()
    c.add("a", 3)
    c.add("b", 0)
    c.add("a", 1)
    assert c.parts == {"a": 4} and c.total == 4


def test_outcomes_graded_only_for_played_matches():
    h = pd.DataFrame({
        "competition": ["La Liga", "La Liga", "Champions League"],
        "season": ["2026-27"] * 3, "stage": ["matchweek 17", "matchweek 18", "League, Matchday 7"],
        "home": ["A", "C", "X"], "away": ["B", "D", "Y"],
        "p_home": [0.6, 0.2, 0.3], "p_draw": [0.25, 0.3, 0.3], "p_away": [0.15, 0.5, 0.4],
    })
    results = pd.DataFrame({
        "competition": ["La Liga", "Champions League", "Champions League"], "season": ["2026-27"] * 3,
        "stage": ["", "League, Matchday 7", "League, Matchday 6"], "home": ["A", "X", "X"], "away": ["B", "Y", "Y"],
        "home_goals": [2.0, 0.0, 5.0], "away_goals": [0.0, 0.0, 0.0],
    })
    out = with_outcomes(h, results)
    assert list(out.result) == ["2-0", "", "0-0"]           # C v D not played; X v Y matched on its stage
    assert list(out.outcome) == ["H", "", "D"]
    assert out.correct.iloc[0] == 1.0 and np.isnan(out.correct.iloc[1]) and out.correct.iloc[2] == 0.0
    assert out.rps.iloc[0] == pytest.approx(((0.6 - 1) ** 2 + (0.85 - 1) ** 2) / 2)
    assert np.isnan(out.rps.iloc[1])


def test_pdf_has_two_pages():
    lr = pd.DataFrame({"date": ["2026-12-13"], "venue": ["H"], "opponent": ["B"], "score": ["1-0"], "result": ["W"]})
    rep = {"competition": "La Liga", "team": "A", "home": "A", "away": "B", "when": "kickoff Sun 20 Dec 2026 21:00",
           "kickoff_date": "2026-12-20", "stage": "matchweek 17", "season": "2026-27", "proba": [0.5, 0.3, 0.2],
           "xg_home": 1.5, "xg_away": 0.9, "top_scores": [(1, 0, 0.12)], "ratings_label": "Pre-match Elo",
           "rating_home": 1500.0, "rating_away": 1450.0, "through": None, "context": [],
           "last5": {"A": lr, "B": lr.iloc[:0]}, "h2h_title": "Head-to-head", "h2h": lr, "data_note": "test",
           "calls": 0, "warnings": ["a warning"], "note": "test note"}
    pdf = render_pdf(rep)
    assert pdf.startswith(b"%PDF") and pdf.count(b"/Type /Page\n") + pdf.count(b"/Type /Page ") >= 2
