"""Log of predictions made from the app, and their outcomes once the match is played.

One CSV row per prediction (data/predictions/history.csv, gitignored). Outcomes are looked
up from the cached result tables only (no API calls): La Liga and the Premier League by
season + teams, the Champions League and the cups by season + stage + teams.
"""

from __future__ import annotations

from datetime import datetime, timezone

import numpy as np
import pandas as pd

from src.evaluate import OUTCOMES, rps_per_match
from src.ingest import ROOT

HISTORY_PATH = ROOT / "data" / "predictions" / "history.csv"
COLUMNS = ["predicted_at_utc", "competition", "team", "home", "away", "kickoff_date", "stage", "season",
           "p_home", "p_draw", "p_away", "xg_home", "xg_away", "top_score", "p_home_through", "calls", "offline"]


def log_prediction(rep: dict, offline: bool) -> dict:
    """Append one report to the history file and return the row written."""
    i, j, p = rep["top_scores"][0]
    row = {"predicted_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "competition": rep["competition"], "team": rep["team"], "home": rep["home"], "away": rep["away"],
           "kickoff_date": rep["kickoff_date"], "stage": rep["stage"], "season": rep["season"],
           "p_home": round(rep["proba"][0], 4), "p_draw": round(rep["proba"][1], 4), "p_away": round(rep["proba"][2], 4),
           "xg_home": round(rep["xg_home"], 2), "xg_away": round(rep["xg_away"], 2), "top_score": f"{i}-{j} ({p:.0%})",
           "p_home_through": round(rep["through"]["home"], 4) if rep["through"] else np.nan,
           "calls": rep["calls"], "offline": offline}
    HISTORY_PATH.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([row], columns=COLUMNS).to_csv(HISTORY_PATH, mode="a", header=not HISTORY_PATH.exists(), index=False)
    return row


def load_history() -> pd.DataFrame:
    """All logged predictions, newest first (empty frame if none yet)."""
    if not HISTORY_PATH.exists():
        return pd.DataFrame(columns=COLUMNS)
    return pd.read_csv(HISTORY_PATH).iloc[::-1].reset_index(drop=True)


def _results() -> pd.DataFrame:
    """Played matches from the cached tables: competition, season, stage, home, away, goals."""
    from src.build_tables import build_matches
    from src.euro_elo import load_euro_matches
    from src.leagues import LEAGUES

    cols = ["competition", "season", "stage", "home", "away", "home_goals", "away_goals"]
    frames = []
    for lg in LEAGUES.values():
        if any(lg.raw_dir.glob("season-*.csv")):
            ll, _ = build_matches(lg)
            frames.append(ll.assign(competition=lg.name, stage="", home=ll.home_team, away=ll.away_team)[cols])
    eu = load_euro_matches()
    eu = eu[eu.competition == "UCL"].assign(competition="Champions League", home=eu.home_raw, away=eu.away_raw)
    frames.append(eu[cols])
    from src.cups import CUP_COMPETITIONS, CUP_MATCHES_PATH
    if CUP_MATCHES_PATH.exists():
        from src.predict_cup import stage_label
        cm = pd.read_csv(CUP_MATCHES_PATH)
        cm = cm[cm.competition.isin(CUP_COMPETITIONS)]
        cm = cm.assign(home=cm.home_raw, away=cm.away_raw,
                       stage=[stage_label(c, s) for c, s in zip(cm.competition, cm.stage)])  # as shown in reports
        frames.append(cm[cols])
    return pd.concat(frames, ignore_index=True).dropna(subset=["home_goals"])


def with_outcomes(h: pd.DataFrame, results: pd.DataFrame | None = None) -> pd.DataFrame:
    """Add result, outcome (H/D/A), whether the most likely outcome was right, and RPS, for played matches."""
    if h.empty:
        return h.assign(result="", outcome="", correct=np.nan, rps=np.nan)
    r = _results() if results is None else results
    from src.leagues import LEAGUE_NAMES

    leagues = list(LEAGUE_NAMES)  # league matches are matched without the stage (matchweeks can move)
    r = r.assign(stage=np.where(r.competition.isin(leagues), "", r.stage))
    key = h.assign(stage_key=np.where(h.competition.isin(leagues), "", h.stage))
    out = key.merge(r.rename(columns={"stage": "stage_key"}), how="left",
                    on=["competition", "season", "stage_key", "home", "away"]).drop(columns="stage_key")
    played = out.home_goals.notna()
    out["result"] = np.where(played, out.home_goals.fillna(0).astype(int).astype(str) + "-"
                             + out.away_goals.fillna(0).astype(int).astype(str), "")
    out["outcome"] = np.select([~played, out.home_goals > out.away_goals, out.home_goals == out.away_goals],
                               ["", "H", "D"], "A")
    p = out[["p_home", "p_draw", "p_away"]].to_numpy(float)
    out["correct"] = np.where(played, np.array(OUTCOMES)[p.argmax(axis=1)] == out.outcome, np.nan)
    out["rps"] = np.nan
    if played.any():
        out.loc[played, "rps"] = rps_per_match(p[played.to_numpy()], out.outcome[played].to_numpy())
    return out.drop(columns=["home_goals", "away_goals"])
