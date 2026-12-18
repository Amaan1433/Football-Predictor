"""PDF export of one prediction report (matplotlib only, no extra dependency).

Page 1: match, probabilities chart, expected goals, likeliest scores, ratings, qualification.
Page 2: domestic-league context, last 5 results of both teams, head-to-head, notes.
"""

from __future__ import annotations

import io
import textwrap
from datetime import datetime, timezone

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

from src.leagues import LEAGUE_NAMES  # noqa: E402

A4 = (8.27, 11.69)
COLORS = ["#2b6cb0", "#a0aec0", "#c05621"]  # home, draw, away
MARGIN = 0.07


class _Page:
    """A4 figure with a top-down text cursor in figure coordinates."""

    def __init__(self, pdf: PdfPages):
        self.pdf, self.fig, self.y = pdf, plt.figure(figsize=A4), 0.95

    def text(self, s: str, size: float = 10, weight: str = "normal", gap: float = 0.006,
             color: str = "black") -> None:
        width = int(950 / size / (1.12 if weight == "bold" else 1.0))  # characters that fit the text column
        for line in textwrap.wrap(s, width) or [""]:
            self.fig.text(MARGIN, self.y, line, fontsize=size, weight=weight, va="top", color=color)
            self.y -= size / 72 / A4[1] * 1.45
        self.y -= gap

    def table(self, df: pd.DataFrame, row_h: float = 0.022) -> None:
        if df is None or df.empty:
            self.text("none", size=9)
            return
        h = row_h * (len(df) + 1)
        ax = self.fig.add_axes([MARGIN, self.y - h, 1 - 2 * MARGIN, h])
        ax.axis("off")
        t = ax.table(cellText=df.astype(str).to_numpy(), colLabels=list(df.columns), loc="upper left",
                     cellLoc="left", colLoc="left", bbox=[0, 0, 1, 1])
        t.auto_set_font_size(False)
        t.set_fontsize(8.5)
        for (r, _), cell in t.get_celld().items():
            cell.set_edgecolor("#cbd5e0")
            if r == 0:
                cell.set_facecolor("#edf2f7")
                cell.set_text_props(weight="bold")
        self.y -= h + 0.015

    def save(self) -> None:
        self.fig.text(MARGIN, 0.03, f"Generated {datetime.now(timezone.utc):%Y-%m-%d %H:%M} UTC by football predictor",
                      fontsize=7, color="#718096")
        self.pdf.savefig(self.fig)
        plt.close(self.fig)


def render_pdf(rep: dict) -> bytes:
    """The report as PDF bytes."""
    home, away = rep["home"], rep["away"]
    buf = io.BytesIO()
    with PdfPages(buf) as pdf:
        p = _Page(pdf)
        p.text(rep.get("title", f"{home} vs {away}"), size=18, weight="bold")
        p.text(f"{rep['competition']} {rep['season']}, {rep['stage']}, {rep['when']}", size=11)
        p.text(f"Data: {rep['data_note']}", size=8, color="#4a5568", gap=0.02)
        for w in rep["warnings"]:
            p.text(f"Warning: {w}", size=9, color="#c53030")

        p.text("Probabilities" if rep["competition"] in LEAGUE_NAMES else "90-minute probabilities", size=12, weight="bold")
        h = 0.16
        ax = p.fig.add_axes([MARGIN + 0.2, p.y - h, 1 - 2 * MARGIN - 0.3, h])
        labels = [f"{home} win", "Draw", f"{away} win"]
        bars = ax.barh(labels[::-1], rep["proba"][::-1], color=COLORS[::-1])
        for b, v in zip(bars, rep["proba"][::-1]):
            ax.text(b.get_width() + 0.01, b.get_y() + b.get_height() / 2, f"{v:.1%}", va="center", fontsize=10)
        ax.set_xlim(0, 1)
        ax.xaxis.set_visible(False)
        for s in ("top", "right", "bottom"):
            ax.spines[s].set_visible(False)
        p.y -= h + 0.03

        p.text(f"Expected goals: {home} {rep['xg_home']:.2f} - {rep['xg_away']:.2f} {away}", size=10.5)
        p.text("Most likely scores: " + ", ".join(f"{i}-{j} ({q:.0%})" for i, j, q in rep["top_scores"]), size=10.5)
        p.text(f"{rep['ratings_label']}: {rep.get('rating_home_text', f'{home} {rep['rating_home']:.0f}')}, "
               f"{rep.get('rating_away_text', f'{away} {rep['rating_away']:.0f}')}", size=10.5, gap=0.02)
        th = rep["through"]
        if th is not None:
            p.text(f"To qualify ({th['desc']})", size=12, weight="bold")
            p.text(f"{home}: {th['home']:.1%}     {away}: {1 - th['home']:.1%}", size=10.5, gap=0.02)
        elif rep["competition"] == "Champions League":
            p.text("League-phase match: qualification depends on the whole 36-team table (not modelled).",
                   size=9.5, color="#4a5568", gap=0.02)
        p.text(f"Note: {rep['note']}", size=8.5, color="#4a5568")
        p.save()

        p = _Page(pdf)
        if rep["context"]:
            p.text(rep.get("context_title", "Domestic league (context only, not a model input)"), size=12, weight="bold")
            for line in rep["context"]:
                p.text(line, size=9.5)
            p.y -= 0.015
        for team, lr in rep["last5"].items():
            form = "".join(lr.result) if len(lr) else ""
            p.text(f"Last 5 results, {team} {f'({form})' if form else ''}", size=12, weight="bold")
            p.table(lr)
        p.text(rep["h2h_title"], size=11 if rep["h2h"] is not None else 9.5,
               weight="bold" if rep["h2h"] is not None else "normal")
        if rep["h2h"] is not None:
            p.table(rep["h2h"])
        p.save()
    return buf.getvalue()
