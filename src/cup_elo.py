"""National Elo across the English and Spanish league pyramids, for the domestic cup models.

- One rating per club, carried through promotion and relegation (a promoted club brings its
  rating up; a relegated one takes it down). League matches move ratings within a division;
  cup matches between divisions are what calibrate the divisions against each other.
- First season of a country's data: division t starts at init - (t - 1) * tier_gap.
- Clubs new to the covered divisions enter at the mean rating of the clubs that left that
  division downwards the season before (promoted from below = about as strong as relegated).
- Clubs from outside the covered divisions (lower Spanish tiers, English non-league) enter
  `outsider_gap` below the lowest covered division's mean and are rated from cup matches only.
- Between seasons each division regresses toward its mean by `season_regress`.

Tuning (main): stage 1, league settings on league matches 2016-17..2017-18; stage 2, cup
settings on the cup seasons in TUNE_SEASONS, each predicted by a model fitted on earlier
matches only. 2022-23 onward is not used here (held out for the cup model's test).
"""

from __future__ import annotations

import argparse
import itertools
import json
from dataclasses import asdict, dataclass, replace

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from src.cups import CUP_MATCHES_PATH
from src.evaluate import OUTCOMES, score_all
from src.features import _goal_mult
from src.ingest import ROOT
from src.models import _reorder

CUP_ELO_CONFIG_PATH = ROOT / "models" / "cup_elo_config.json"
LEAGUE_TUNE_SEASONS = ["2016-17", "2017-18"]
TUNE_SEASONS = ["2019-20", "2020-21", "2021-22"]  # cup seasons used for tuning; 2018-19 is the first fit season
TIE_TOLERANCE = 0.001


@dataclass(frozen=True)
class CupEloParams:
    """Pyramid Elo settings."""
    k_league: float = 20.0
    k_cup: float = 20.0
    h_league: float = 60.0
    h_cup: float = 60.0
    season_regress: float = 0.1
    tier_gap: float = 100.0
    outsider_gap: float = 100.0
    init: float = 1500.0


def load_cup_matches() -> pd.DataFrame:
    m = pd.read_csv(CUP_MATCHES_PATH, parse_dates=["date"])
    return m.sort_values(["date", "competition", "home_id"], kind="stable").reset_index(drop=True)


def memberships(m: pd.DataFrame) -> dict[tuple[str, str], dict[str, int]]:
    """{(country, season): {club id: division}} from league matches (played or not)."""
    lg = m[m.tier > 0]
    out: dict[tuple[str, str], dict[str, int]] = {}
    for (c, s, t), g in lg.groupby(["country", "season", "tier"]):
        d = out.setdefault((c, s), {})
        for cid in pd.unique(g[["home_id", "away_id"]].to_numpy().ravel()):
            d[cid] = int(t)
    return out


def run_cup_elo(m: pd.DataFrame, p: CupEloParams = CupEloParams()) -> tuple[pd.DataFrame, dict[str, float]]:
    """Pre-match ratings and divisions for every row of m (date-sorted). Rows without goals do not update.

    Returns (DataFrame: match_id, home_elo, away_elo, home_tier, away_tier; final ratings).
    Division of a club outside the covered leagues = lowest covered division + 1.
    """
    member = memberships(m)
    seasons = {c: sorted({s for (cc, s) in member if cc == c}) for c in {c for c, _ in member}}
    ratings: dict[str, float] = {}
    league_rated: set[str] = set()
    started: dict[str, str] = {}

    def tiers_of(c: str, s: str) -> dict[int, set[str]]:
        out: dict[int, set[str]] = {}
        for cid, t in member.get((c, s), {}).items():
            out.setdefault(t, set()).add(cid)
        return out

    def start_season(c: str, s: str) -> None:
        now = tiers_of(c, s)
        idx = seasons[c].index(s) if s in seasons[c] else -1
        prev = tiers_of(c, seasons[c][idx - 1]) if idx > 0 else {}
        above_mean = None
        for t in sorted(now):
            members = now[t]
            if not prev:  # first season of this country's data
                entry = p.init - (t - 1) * p.tier_gap
            elif t in prev:
                higher_now = set().union(*(now[x] for x in now if x <= t))
                down = [ratings[x] for x in prev[t] - higher_now if x in ratings]
                old = sorted(ratings[x] for x in prev[t] if x in ratings)
                entry = float(np.mean(down)) if down else float(np.mean(old[:3]))
            else:  # division covered from this season on (e.g. National League 2015-16)
                entry = (above_mean if above_mean is not None else p.init) - p.tier_gap
            for cid in members:
                if cid not in league_rated:
                    ratings[cid] = entry
            mean = float(np.mean([ratings[x] for x in members]))
            for cid in members:
                ratings[cid] = mean + (ratings[cid] - mean) * (1 - p.season_regress)
            league_rated.update(members)
            above_mean = float(np.mean([ratings[x] for x in members]))
        started[c] = s

    def outsider_level(c: str, s: str) -> float:
        now = tiers_of(c, s)
        low = max(now)
        return float(np.mean([ratings[x] for x in now[low]])) - p.outsider_gap

    def tier(c: str, s: str, cid: str) -> int:
        d = member.get((c, s), {})
        return d.get(cid, (max(d.values()) + 1) if d else 99)

    n = len(m)
    pre_h, pre_a = np.empty(n), np.empty(n)
    t_h, t_a = np.empty(n, dtype=int), np.empty(n, dtype=int)
    for i, r in enumerate(m.itertuples(index=False)):
        if started.get(r.country) != r.season:
            start_season(r.country, r.season)
        for cid in (r.home_id, r.away_id):
            if cid not in ratings:
                ratings[cid] = outsider_level(r.country, r.season)
        rh, ra = ratings[r.home_id], ratings[r.away_id]
        pre_h[i], pre_a[i] = rh, ra
        t_h[i], t_a[i] = tier(r.country, r.season, r.home_id), tier(r.country, r.season, r.away_id)
        if np.isnan(r.home_goals):
            continue
        cup = r.tier == 0
        h = 0.0 if r.neutral else (p.h_cup if cup else p.h_league)
        exp_h = 1 / (1 + 10 ** (-(rh + h - ra) / 400))
        score = 1.0 if r.home_goals > r.away_goals else 0.5 if r.home_goals == r.away_goals else 0.0
        delta = (p.k_cup if cup else p.k_league) * _goal_mult(abs(r.home_goals - r.away_goals)) * (score - exp_h)
        ratings[r.home_id] += delta
        ratings[r.away_id] -= delta
    pre = pd.DataFrame({"match_id": m.match_id.to_numpy(), "home_elo": pre_h, "away_elo": pre_a,
                        "home_tier": t_h, "away_tier": t_a})
    return pre, dict(ratings)


# ------------------------------------------------------------------ outcome models on the ratings

def result_of(df: pd.DataFrame) -> np.ndarray:
    return np.select([df.home_goals > df.away_goals, df.home_goals == df.away_goals], ["H", "D"], "A")


class OutcomeLR:
    """Multinomial LR on given numeric columns (the intercept learns home advantage)."""

    def __init__(self, cols: list[str]):
        self.cols = cols

    def fit(self, df: pd.DataFrame) -> "OutcomeLR":
        self.lr = LogisticRegression(C=1e6, max_iter=3000).fit(df[self.cols].to_numpy(float), result_of(df))
        return self

    def predict_proba(self, df: pd.DataFrame) -> np.ndarray:
        return _reorder(self.lr.predict_proba(df[self.cols].to_numpy(float)), self.lr.classes_)


def add_features(m: pd.DataFrame, pre: pd.DataFrame) -> pd.DataFrame:
    d = m.merge(pre, on="match_id")
    d["elo_diff"] = (d.home_elo - d.away_elo) / 100
    d["tier_diff"] = (d.away_tier - d.home_tier).astype(float)  # > 0: home side plays in a higher division
    d["neutral_f"] = d.neutral.astype(float)
    d["cup_f"] = (d.tier == 0).astype(float)
    return d


ELO_COLS = ["elo_diff", "neutral_f", "cup_f"]


def rolling_cup_scores(d: pd.DataFrame, seasons: list[str], cols: list[str] = ELO_COLS,
                       cups_only_fit: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Predict each season's cup matches with a model fitted on all matches of earlier seasons."""
    ps, ys = [], []
    played = d[d.home_goals.notna()]
    for s in seasons:
        train = played[(played.season < s) & (played.season >= "2015-16")]
        if cups_only_fit:
            train = train[train.tier == 0]
        test = played[(played.season == s) & (played.tier == 0)]
        ps.append(OutcomeLR(cols).fit(train).predict_proba(test))
        ys.append(result_of(test))
    return np.concatenate(ps), np.concatenate(ys)


def league_score(m: pd.DataFrame, p: CupEloParams) -> float:
    """Log loss on league matches of LEAGUE_TUNE_SEASONS (model fitted on the season before each)."""
    pre, _ = run_cup_elo(m, p)
    d = add_features(m, pre)
    d = d[d.home_goals.notna() & (d.tier > 0)]
    ps, ys = [], []
    for s in LEAGUE_TUNE_SEASONS:
        prev = f"{int(s[:4]) - 1}-{s[2:4]}"
        model = OutcomeLR(["elo_diff"]).fit(d[d.season == prev])
        test = d[d.season == s]
        ps.append(model.predict_proba(test))
        ys.append(result_of(test))
    return score_all(np.concatenate(ps), np.concatenate(ys))["log_loss"]


def tune(m: pd.DataFrame) -> tuple[CupEloParams, pd.DataFrame, pd.DataFrame]:
    """Stage 1 league settings, stage 2 cup settings. Returns (best, league grid, cup grid)."""
    rows = []
    for k, h, reg in itertools.product([5, 7.5, 10, 15, 20], [20, 40, 60], [0.1, 0.2, 0.3, 0.4, 0.5]):
        p = CupEloParams(k_league=k, h_league=h, season_regress=reg)
        rows.append({**asdict(p), "log_loss": league_score(m, p)})
    lg = pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)
    b = lg.iloc[0]
    base = CupEloParams(k_league=float(b.k_league), h_league=float(b.h_league), season_regress=float(b.season_regress))

    rows = []
    for k, h, gap, out in itertools.product([5, 7.5, 10, 20], [20, 40, 70], [0, 25, 50, 100], [50, 100, 200, 300]):
        p = replace(base, k_cup=k, h_cup=h, tier_gap=gap, outsider_gap=out)
        pre, _ = run_cup_elo(m, p)
        prob, y = rolling_cup_scores(add_features(m, pre), TUNE_SEASONS)
        rows.append({**asdict(p), **score_all(prob, y), "n": len(y)})
    cg = pd.DataFrame(rows).sort_values("log_loss").reset_index(drop=True)
    best = CupEloParams(**{k: float(cg.iloc[0][k]) for k in asdict(CupEloParams())})
    return best, lg, cg


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune the pyramid Elo for the domestic cup models.")
    parser.parse_args()
    m = load_cup_matches()
    best, lg, cg = tune(m)
    print(f"Stage 1, league settings (log loss on league matches {LEAGUE_TUNE_SEASONS}), best 5 of {len(lg)}:")
    print(lg[["k_league", "h_league", "season_regress", "log_loss"]].head(5).round(4).to_string(index=False))
    print(f"\nStage 2, cup settings (cup matches {TUNE_SEASONS[0]}..{TUNE_SEASONS[-1]}, {int(cg.n.iloc[0])} matches), "
          f"best 5 of {len(cg)} (worst log loss {cg.log_loss.max():.4f}):")
    print(cg[["k_cup", "h_cup", "tier_gap", "outsider_gap", "log_loss", "rps", "accuracy"]].head(5).round(4).to_string(index=False))

    pre, final = run_cup_elo(m, best)
    d = add_features(m, pre)
    cups = d[d.home_goals.notna() & (d.tier == 0)]
    freq_rows = []
    for s in TUNE_SEASONS:
        prior = cups[cups.season < s]
        test = cups[cups.season == s]
        f = pd.Series(result_of(prior)).value_counts(normalize=True).reindex(OUTCOMES).fillna(0).to_numpy()
        freq_rows.append((np.tile(f, (len(test), 1)), result_of(test)))
    freq = score_all(np.concatenate([a for a, _ in freq_rows]), np.concatenate([b for _, b in freq_rows]))
    tier_p, tier_y = rolling_cup_scores(d, TUNE_SEASONS, ["tier_diff", "neutral_f"], cups_only_fit=True)
    elo_p, elo_y = rolling_cup_scores(d, TUNE_SEASONS)
    print("\nSame tuning matches, compared:")
    for name, sc in [("Class frequencies", freq), ("Division only", score_all(tier_p, tier_y)),
                     ("Pyramid Elo (chosen)", score_all(elo_p, elo_y))]:
        print(f"  {name:22} log loss {sc['log_loss']:.4f}  RPS {sc['rps']:.4f}  accuracy {sc['accuracy']:.1%}")

    CUP_ELO_CONFIG_PATH.write_text(json.dumps({"elo": asdict(best), "tune_seasons": TUNE_SEASONS,
                                               "league_tune_seasons": LEAGUE_TUNE_SEASONS}, indent=2))
    lgm = d[(d.tier > 0)].groupby(["country", "season", "competition"]).apply(
        lambda g: np.mean(np.r_[g.home_elo, g.away_elo]), include_groups=False).unstack("competition")
    print("\nMean pre-match rating per division (sanity check: divisions should be ordered):")
    print(lgm.round(0).to_string())
    print(f"\nSettings written to {CUP_ELO_CONFIG_PATH.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
