"""Streamlit UI for the predictor: API meter, next-match predictions, history dashboard, PDF export.

    python -m streamlit run app.py
"""

from __future__ import annotations

import contextlib
import io
from datetime import datetime, timezone

import pandas as pd
import streamlit as st

from src import budget
from src.history import load_history, log_prediction, with_outcomes
from src.report_pdf import render_pdf

COMPETITIONS = ["La Liga", "Premier League", "Champions League", "Copa del Rey", "Supercopa", "FA Cup", "League Cup"]
LEAGUES = ["La Liga", "Premier League"]  # predicted match by match with the same model (src.leagues)
CUPS = ["Copa del Rey", "Supercopa", "FA Cup", "League Cup"]

st.set_page_config(page_title="Football predictor", page_icon="⚽", layout="wide")


# ------------------------------------------------------------------ cached lookups (no API calls)

@st.cache_data(ttl=600, show_spinner=False)
def league_teams(name: str) -> list[str]:
    from src.build_tables import build_matches
    from src.leagues import by_name
    matches, fixtures = build_matches(by_name(name))
    cur = matches[matches.season == matches.season.max()]
    return sorted(set(cur.home_team) | set(cur.away_team) | set(fixtures.home_team) | set(fixtures.away_team))


@st.cache_data(ttl=600, show_spinner=False)
def ucl_clubs() -> list[str]:
    from src.euro_elo import load_euro_matches
    from src.predict_ucl import load_ucl_fixtures, season_clubs
    clubs = season_clubs(load_euro_matches(), load_ucl_fixtures())
    return sorted(clubs[clubs.in_main].name)


@st.cache_data(ttl=600, show_spinner=False)
def cup_clubs(competition: str) -> list[str]:
    """Clubs with an upcoming fixture in the cup first, then the rest of this season's field."""
    from src.cup_elo import load_cup_matches
    from src.predict_cup import load_fixtures, season_cup_clubs
    c = season_cup_clubs(load_cup_matches(), load_fixtures(), competition)
    return sorted(c[c.upcoming].name) + sorted(c[~c.upcoming].name)


@st.cache_data(ttl=600, show_spinner=False)
def league_opponents(team: str, name: str) -> set[str]:
    """Both teams of the cached next fixture (the stats part of the cost depends on them)."""
    from src.build_tables import build_matches
    from src.leagues import by_name
    from src.predict import next_fixture
    _, fixtures = build_matches(by_name(name))
    fx, _ = next_fixture(fixtures, team, pd.Timestamp(datetime.now(timezone.utc)))
    return {team} | ({fx.home_team, fx.away_team} if fx is not None else set())


def run_cost(comp: str, team: str, refresh_leagues: bool, offline: bool) -> budget.Cost:
    if offline:
        return budget.Cost()
    if comp in LEAGUES:
        from src.leagues import by_name
        return budget.league_cost(league_opponents(team, comp), by_name(comp))
    if comp in CUPS:
        return budget.cup_cost(comp, refresh_leagues)
    return budget.ucl_cost(refresh_leagues)


def run_prediction(comp: str, team: str, refresh_leagues: bool, offline: bool) -> tuple[dict | None, str, str | None]:
    """(report, captured log, error message)."""
    from src.leagues import by_name
    from src.predict import NoFixtureError, TeamNotFoundError, league_report
    from src.predict_cup import CupClubNotFoundError, cup_report
    from src.predict_ucl import ClubNotFoundError, ucl_report

    buf = io.StringIO()
    try:
        with contextlib.redirect_stdout(buf):
            if comp in LEAGUES:
                rep = league_report(team, by_name(comp), offline)
            elif comp in CUPS:
                rep = cup_report(team, comp, offline, refresh_lower=refresh_leagues)
            else:
                rep = ucl_report(team, offline, refresh_leagues=refresh_leagues)
        return rep, buf.getvalue(), None
    except (TeamNotFoundError, ClubNotFoundError, CupClubNotFoundError, NoFixtureError) as e:
        return None, buf.getvalue(), str(e)


# ------------------------------------------------------------------ sidebar: API meter

m = budget.meter()
with st.sidebar:
    st.header("API meter")
    st.metric("Highlightly calls left today", f"{m.left} / {m.budget}")
    st.progress(min(m.used / m.budget, 1.0), text=f"{m.used} used today")
    st.caption("Free tier: 100 calls per UTC day (resets 00:00 UTC = 01:00 Madrid)."
               + (f" Provider reports {m.provider_remaining} left." if m.provider_remaining is not None else ""))
    offline = st.toggle("Offline mode (cached data only, 0 calls)", value=False)
    st.caption("Runs refresh each data source at most every 12 hours, so repeat runs are usually free.")

tab_predict, tab_history = st.tabs(["Predict", "Dashboard"])

# ------------------------------------------------------------------ predict tab

with tab_predict:
    c1, c2, c3 = st.columns([1, 2, 1])
    comp = c1.radio("Competition", COMPETITIONS)
    options = league_teams(comp) if comp in LEAGUES else cup_clubs(comp) if comp in CUPS else ucl_clubs()
    team = c2.selectbox("Team", options, index=options.index("Real Madrid") if "Real Madrid" in options else 0)
    refresh_leagues = False
    if comp == "Champions League":
        refresh_leagues = c3.checkbox("Refresh other domestic leagues",
                                      help="English, German, Italian, French, Portuguese and Dutch results from "
                                           "Highlightly (otherwise openfootball, which can lag by weeks)")
    elif comp in CUPS:
        refresh_leagues = c3.checkbox("Refresh lower divisions",
                                      help="Current lower-division results from Highlightly (England: Championship to "
                                           "National League, about 25 calls; Spain: Segunda, about 4). The cup and the "
                                           "top division are always refreshed.")


    cost = run_cost(comp, team, refresh_leagues, offline)
    need = f"{cost.total}" if cost.exact else f"at least {cost.total}"
    parts = ", ".join(f"{k}: {v}" for k, v in cost.parts.items()) or "everything is cached"
    blocked = cost.total > m.left
    if offline:
        st.info("Offline mode: uses cached data only (0 calls). Results may be out of date.")
    elif blocked:
        st.error(f"This run needs {need} calls ({parts}) but only {m.left} are left today. "
                 "Switch on offline mode or try again after 00:00 UTC.")
    else:
        st.info(f"This run needs **{need}** call{'s' if cost.total != 1 else ''} ({parts}); {m.left} left today.")

    if st.button("Predict next match", type="primary", disabled=blocked):
        with st.spinner("Refreshing data and fitting the model..."):
            rep, log, err = run_prediction(comp, team, refresh_leagues, offline)
        st.session_state.log = log
        if err:
            st.session_state.pop("report", None)
            st.session_state.error = err
        else:
            st.session_state.pop("error", None)
            st.session_state.report = rep
            log_prediction(rep, offline)
        st.cache_data.clear()
        st.rerun()  # redraw the meter with the calls just used

    if err := st.session_state.get("error"):
        st.warning(err)
    rep = st.session_state.get("report")
    if rep:
        home, away = rep["home"], rep["away"]
        st.subheader(rep.get("title", f"{home} vs {away}"))
        st.caption(f"{rep['competition']} {rep['season']}, {rep['stage']}, {rep['when']}  \nData: {rep['data_note']}")
        for w in rep["warnings"]:
            st.warning(w)

        k1, k2, k3 = st.columns(3)
        k1.metric(f"{home} win", f"{rep['proba'][0]:.1%}")
        k2.metric("Draw", f"{rep['proba'][1]:.1%}")
        k3.metric(f"{away} win", f"{rep['proba'][2]:.1%}")
        chart = pd.DataFrame({"outcome": [f"{home} win", "Draw", f"{away} win"], "probability": rep["proba"]})
        st.bar_chart(chart, x="outcome", y="probability", horizontal=True, sort=False, height=180)

        st.markdown(f"**Expected goals:** {home} {rep['xg_home']:.2f} – {rep['xg_away']:.2f} {away}  \n"
                    "**Most likely scores:** " + ", ".join(f"{i}-{j} ({p:.0%})" for i, j, p in rep["top_scores"])
                    + f"  \n**{rep['ratings_label']}:** {rep.get('rating_home_text', f'{home} {rep['rating_home']:.0f}')}, "
                    f"{rep.get('rating_away_text', f'{away} {rep['rating_away']:.0f}')}")
        if rep["through"]:
            th = rep["through"]
            st.markdown(f"**To qualify** ({th['desc']}): {home} {th['home']:.1%}, {away} {1 - th['home']:.1%}")
        elif rep["competition"] == "Champions League":
            st.caption("League-phase match: qualification depends on the whole 36-team table (not modelled).")
        if rep["context"]:
            st.markdown(f"**{rep.get('context_title', 'Domestic league (context only, not a model input)')}**  \n"
                        + "  \n".join(rep["context"]))

        cols = st.columns(2)
        for col, (t, lr) in zip(cols, rep["last5"].items()):
            col.markdown(f"**Last 5, {t}** ({''.join(lr.result) if len(lr) else ''})")
            col.dataframe(lr, hide_index=True, width="stretch")
        st.markdown(f"**{rep['h2h_title']}**")
        if rep["h2h"] is not None and len(rep["h2h"]):
            st.dataframe(rep["h2h"], hide_index=True, width="stretch")
        st.caption(rep["note"])

        st.download_button("Download PDF", data=render_pdf(rep), mime="application/pdf",
                           file_name=f"prediction_{rep['kickoff_date']}_{home}_vs_{away}.pdf".replace(" ", "_"))
        if st.session_state.get("log"):
            with st.expander("Run log"):
                st.code(st.session_state.log)

# ------------------------------------------------------------------ dashboard tab

with tab_history:
    h = load_history()
    if h.empty:
        st.info("No predictions yet. Predictions made in the Predict tab are listed here.")
    else:
        h = with_outcomes(h)
        f1, f2 = st.columns(2)
        comps = f1.multiselect("Competition", sorted(h.competition.unique()), default=sorted(h.competition.unique()))
        teams = f2.multiselect("Team", sorted(h.team.unique()))
        v = h[h.competition.isin(comps) & (h.team.isin(teams) if teams else True)]
        played = v[v.result != ""]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Predictions", len(v))
        s2.metric("Matches played", len(played))
        s3.metric("Most likely outcome right", f"{played.correct.mean():.0%}" if len(played) else "–")
        s4.metric("Mean RPS (lower is better)", f"{played.rps.mean():.3f}" if len(played) else "–",
                  help="Ranked probability score. Test seasons: 0.198 La Liga, 0.215 Premier League, 0.190 Champions League, "
                       "0.195 domestic cups.")
        show = v.assign(
            predicted=pd.to_datetime(v.predicted_at_utc).dt.strftime("%Y-%m-%d %H:%M"),
            match=v.home + " vs " + v.away,
            home_win=v.p_home.map("{:.0%}".format), draw=v.p_draw.map("{:.0%}".format),
            away_win=v.p_away.map("{:.0%}".format),
            right=v.correct.map({1.0: "yes", 0.0: "no"}).fillna(""),
        )[["predicted", "competition", "kickoff_date", "stage", "match", "home_win", "draw", "away_win",
           "top_score", "result", "right", "rps", "calls"]]
        st.dataframe(show, hide_index=True, width="stretch",
                     column_config={"rps": st.column_config.NumberColumn(format="%.3f")})
        st.download_button("Download history (CSV)", v.to_csv(index=False), "prediction_history.csv", "text/csv")
