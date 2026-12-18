"""Domestic cup match models on the pyramid Elo, tie (qualification) probabilities and backtest.

Models are chosen on the tuning cup seasons (the same ones used to tune the ratings) and
scored once on the held-out seasons 2022-23..2025-26 (+ 2026-27 so far). Each season is
predicted by a model fitted on earlier seasons only.

How a level tie is decided (read from the data, current formats):
- League Cup: straight to penalties up to the quarter-finals; two-legged semi-finals; extra
  time in the final.
- FA Cup (no replays since 2024-25), Copa del Rey and Supercopa: extra time, then penalties.
  Copa del Rey semi-finals are two-legged.
Extra time is simulated at the same scoring rates for 30 minutes, penalties are 50/50 (as in
the Champions League model). No away-goals rule.
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd

from src.cup_elo import (CUP_ELO_CONFIG_PATH, ELO_COLS, TUNE_SEASONS, CupEloParams, OutcomeLR, add_features,
                         load_cup_matches, result_of, run_cup_elo)
from src.evaluate import OUTCOMES, REPORTS_DIR, bootstrap_rps_diff, score_all
from src.models import ClassFrequencyModel, PoissonModel
from src.ucl import p_through_single

TEST_SEASONS = ["2022-23", "2023-24", "2024-25", "2025-26"]
LIVE_SEASON = "2026-27"
FIRST_FIT_SEASON = "2015-16"  # 2014-15 is the ratings' warm-up season


def load_params() -> CupEloParams:
    return CupEloParams(**json.loads(CUP_ELO_CONFIG_PATH.read_text())["elo"])


def cup_frame(m: pd.DataFrame | None = None, p: CupEloParams | None = None) -> pd.DataFrame:
    """All matches with pre-match ratings, features and targets."""
    m = load_cup_matches() if m is None else m
    pre, _ = run_cup_elo(m, p or load_params())
    d = add_features(m, pre)
    d["target_home_goals"], d["target_away_goals"] = d.home_goals, d.away_goals
    d["target_result"] = np.where(d.home_goals.isna(), None, result_of(d))
    return d


class _Fit:
    """A model + which rows it is fitted on (cups only or all matches)."""

    def __init__(self, make, cups_only: bool):
        self.make, self.cups_only = make, cups_only

    def fit(self, train: pd.DataFrame):
        return self.make().fit(train[train.tier == 0] if self.cups_only else train)


def candidates() -> dict[str, _Fit]:
    return {
        "Class frequencies (cups)": _Fit(ClassFrequencyModel, True),
        "Division only (logistic)": _Fit(lambda: OutcomeLR(["tier_diff", "neutral_f"]), True),
        "Elo, logistic (all matches)": _Fit(lambda: OutcomeLR(ELO_COLS), False),
        "Poisson, Elo (cups only)": _Fit(lambda: PoissonModel(["elo_diff", "neutral_f"], ["elo_diff", "neutral_f"]), True),
        "Poisson, Elo (all matches)": _Fit(lambda: PoissonModel(ELO_COLS, ELO_COLS), False),
        "Poisson, Elo + division (cups only)": _Fit(
            lambda: PoissonModel(["elo_diff", "neutral_f", "tier_diff"], ["elo_diff", "neutral_f", "tier_diff"]), True),
    }


POISSON = [k for k in candidates() if k.startswith("Poisson")]


def rolling(d: pd.DataFrame, seasons: list[str], names: list[str] | None = None) -> tuple[dict[str, np.ndarray], pd.DataFrame]:
    """Cup-match probabilities per model for each season, fitted on earlier seasons. Returns (probs, test rows)."""
    played = d[d.target_result.notna() & (d.season >= FIRST_FIT_SEASON)]
    cands = candidates()
    names = names or list(cands)
    probs: dict[str, list] = {n: [] for n in names}
    rows = []
    for s in seasons:
        train = played[played.season < s]
        test = played[(played.season == s) & (played.tier == 0)]
        if test.empty:
            continue
        rows.append(test)
        for n in names:
            probs[n].append(cands[n].fit(train).predict_proba(test))
    return {n: np.concatenate(v) for n, v in probs.items()}, pd.concat(rows, ignore_index=True)


def choose_model(d: pd.DataFrame) -> tuple[str, pd.DataFrame]:
    """Best Poisson variant by log loss on the tuning seasons (Poisson needed for tie probabilities)."""
    probs, rows = rolling(d, TUNE_SEASONS)
    y = rows.target_result.to_numpy()
    table = pd.DataFrame([{"model": n, **score_all(p, y)} for n, p in probs.items()]).assign(matches=len(y))
    best = table[table.model.isin(POISSON)].sort_values("log_loss").iloc[0].model
    return best, table


# ------------------------------------------------------------------ ties

def stage_kind(competition: str, stage: str | None) -> str:
    """'final', 'semi' or 'early' from either source's stage names."""
    s = str(stage or "")
    if s == "Final" or s.endswith(", Final"):
        return "final"
    if s.startswith("Semi"):
        return "semi"
    return "early"


def decider(competition: str, stage: str | None) -> str:
    """How a level single match is settled now: 'pens' (straight to penalties), 'et' (extra time, then
    penalties) or 'two_leg' (semi-finals decided on aggregate)."""
    kind = stage_kind(competition, stage)
    if kind == "semi" and competition in ("League Cup", "Copa del Rey"):
        return "two_leg"
    if competition == "League Cup" and kind != "final":
        return "pens"
    return "et"


def p_home_through(grid: np.ndarray, lam_h: float, lam_a: float, rule: str) -> float:
    """P(home side goes through) in a single match."""
    if rule == "pens":
        p_h = np.tril(grid, -1).sum()
        return float(p_h + 0.5 * np.trace(grid))
    return float(p_through_single(grid, lam_h, lam_a))


def winner_of(r) -> str | None:
    """'home'/'away' winner of a single match that settled the tie in it, else None."""
    if r.home_goals != r.away_goals:
        return "home" if r.home_goals > r.away_goals else "away"
    if isinstance(r.pens_winner, str):
        return r.pens_winner
    if r.aet and r.home_goals_aet != r.away_goals_aet:
        return "home" if r.home_goals_aet > r.away_goals_aet else "away"
    return None


def tie_backtest(d: pd.DataFrame, model_name: str, seasons: list[str]) -> pd.DataFrame:
    """P(home through) for single-match ties in rounds without replays, with the actual winner."""
    played = d[d.target_result.notna() & (d.season >= FIRST_FIT_SEASON)]
    cups = played[played.tier == 0]
    level = cups[(cups.home_goals == cups.away_goals)]
    undecided = level[[winner_of(r) is None for r in level.itertuples()]]
    replay_rounds = set(zip(undecided.competition, undecided.season, undecided.stage))  # replays or missing decider
    out = []
    for s in seasons:
        train = played[played.season < s]
        test = cups[(cups.season == s)]
        test = test[[(c, s_, st) not in replay_rounds and decider(c, st) != "two_leg"
                     for c, s_, st in zip(test.competition, test.season, test.stage)]]
        if test.empty:
            continue
        model = candidates()[model_name].fit(train)
        lam_h, lam_a = model.expected_goals(test)
        grids = model.score_grid(test)
        for i, r in enumerate(test.itertuples()):
            out.append({"season": s, "competition": r.competition, "stage": r.stage, "home": r.home_raw,
                        "away": r.away_raw, "home_tier": r.home_tier, "away_tier": r.away_tier,
                        "rule": decider(r.competition, r.stage),
                        "p_home_through": p_home_through(grids[i], float(lam_h[i]), float(lam_a[i]),
                                                         decider(r.competition, r.stage)),
                        "home_through": winner_of(r) == "home"})
    return pd.DataFrame(out)


def _binary(p: np.ndarray, y: np.ndarray) -> dict[str, float]:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return {"brier": float(np.mean((p - y) ** 2)), "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))),
            "accuracy": float(np.mean((p > 0.5) == y))}


# ------------------------------------------------------------------ backtest

def backtest(n_boot: int = 2000) -> None:
    d = cup_frame()
    best, tune_table = choose_model(d)
    print(f"Model choice on the tuning cup seasons {TUNE_SEASONS[0]}..{TUNE_SEASONS[-1]} "
          f"({int(tune_table.matches.iloc[0])} matches):")
    print(tune_table.drop(columns="matches").round(4).to_string(index=False))
    print(f"Chosen (best Poisson variant by log loss): {best}\n")

    probs, rows = rolling(d, TEST_SEASONS)
    y = rows.target_result.to_numpy()
    ref = probs["Division only (logistic)"]
    res = []
    for n, p in probs.items():
        diff, lo, hi = bootstrap_rps_diff(p, ref, y, n_boot=n_boot)
        res.append({"model": n, **score_all(p, y), "rps_vs_division": diff, "ci_low": lo, "ci_high": hi})
    res = pd.DataFrame(res)
    print(f"Held-out test, cup matches {TEST_SEASONS[0]}..{TEST_SEASONS[-1]} ({len(y)} matches):")
    print(res.round(4).to_string(index=False))

    per = []
    for (comp,), g in rows.groupby(["competition"]):
        idx = g.index.to_numpy()
        per.append({"competition": comp, "matches": len(g), **{k: v for k, v in score_all(probs[best][idx], y[idx]).items()},
                    "rps_division_only": score_all(ref[idx], y[idx])["rps"]})
    print(f"\nBy competition ({best}):")
    print(pd.DataFrame(per).round(4).to_string(index=False))

    live_p, live_rows = rolling(d, [LIVE_SEASON], [best])
    if len(live_rows):
        sc = score_all(live_p[best], live_rows.target_result.to_numpy())
        print(f"\n{LIVE_SEASON} so far ({len(live_rows)} cup matches): log loss {sc['log_loss']:.3f}, RPS {sc['rps']:.3f}, "
              f"accuracy {sc['accuracy']:.0%}")

    ties = tie_backtest(d, best, TEST_SEASONS)
    yt = ties.home_through.to_numpy(float)
    higher = np.where(ties.home_tier < ties.away_tier, 1.0, np.where(ties.home_tier > ties.away_tier, 0.0, 0.5))
    print(f"\nGoing through, single-match ties {TEST_SEASONS[0]}..{TEST_SEASONS[-1]} ({len(ties)} ties; "
          "rounds with replays and two-legged semi-finals left out):")
    for name, p in [("Model", ties.p_home_through.to_numpy()), ("Coin flip", np.full(len(ties), 0.5)),
                    ("Higher division goes through (0.5 if same)", np.clip(higher, 0.05, 0.95))]:
        s = _binary(p, yt)
        print(f"  {name:44} Brier {s['brier']:.3f}  log loss {s['log_loss']:.3f}  accuracy {s['accuracy']:.0%}")
    bins = pd.cut(ties.p_home_through, [0, .2, .4, .6, .8, 1.0])
    cal = ties.groupby(bins, observed=True).agg(ties=("home_through", "size"), predicted=("p_home_through", "mean"),
                                                actual=("home_through", "mean"))
    print("  Calibration (P(home through) bins):")
    print(cal.round(2).to_string())

    REPORTS_DIR.mkdir(exist_ok=True)
    res.to_csv(REPORTS_DIR / "cup_backtest.csv", index=False)
    ties.to_csv(REPORTS_DIR / "cup_backtest_ties.csv", index=False)
    (REPORTS_DIR / "cup_model.json").write_text(json.dumps({"chosen_model": best}, indent=2))
    print(f"\nWritten: reports/cup_backtest.csv, reports/cup_backtest_ties.csv, reports/cup_model.json")


def main() -> None:
    parser = argparse.ArgumentParser(description="Domestic cup models: choose on tuning seasons, backtest on held-out ones.")
    parser.add_argument("--backtest", action="store_true")
    parser.add_argument("--n-boot", type=int, default=2000)
    args = parser.parse_args()
    if args.backtest:
        backtest(args.n_boot)
    else:
        parser.print_help()


if __name__ == "__main__":
    main()
