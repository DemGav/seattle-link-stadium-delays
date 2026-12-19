"""
Shared setup for the analysis scripts: paths, data helpers, chart style and project constants.

Every script in this folder does:  from common import *
Inputs come from data/ (built by src/), outputs go to results/figures and results/tables.
"""
import logging
from pathlib import Path

import duckdb
import matplotlib

matplotlib.use("Agg")
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
DATA = ROOT / "data"
AN = DATA / "analysis"
EVENTS = (DATA / "events" / "all_events.parquet").as_posix()
FIG = ROOT / "results" / "figures"
TAB = ROOT / "results" / "tables"
FIG.mkdir(parents=True, exist_ok=True)
TAB.mkdir(parents=True, exist_ok=True)

SEED = 42
WIN = 90          # minutes before / after an event used for its per-event DiD
NOTICE = 20       # "noticeable" = at least 20 s extra per train stop

# ------------------------------------------------------------------ chart style
GAME = "#257de0"              # primary series blue
NORMAL = "#9c9c9c"            # neutral context gray
SECOND = "#f47230"            # 2nd categorical slot
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 160, "savefig.bbox": "tight",
    "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 10,
    "text.color": INK, "axes.labelcolor": INK2, "axes.edgecolor": AXIS,
    "axes.titlesize": 11, "axes.titleweight": "semibold", "axes.titlecolor": INK,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.major.size": 0, "ytick.major.size": 0,
    "lines.linewidth": 2, "legend.frameon": False, "legend.fontsize": 9,
})


def title(fig, main, sub=None):
    """Headline + subtitle above the plot, spaced in inches so they never collide on short figures."""
    h = fig.get_figheight()
    fig.text(0.01, 1 + (0.62 if sub else 0.35) / h, main, ha="left", va="top", fontsize=13,
             fontweight="semibold", color=INK)
    if sub:
        fig.text(0.01, 1 + 0.30 / h, sub, ha="left", va="top", fontsize=9.5, color=INK2)


def savefig(fig, name):
    path = FIG / f"{name}.png"
    fig.savefig(path)
    plt.close(fig)
    print(f"   figure -> {path.relative_to(ROOT)}")


def save_table(df, name, index=False):
    path = TAB / f"{name}.csv"
    df.to_csv(path, index=index)
    print(f"   table  -> {path.relative_to(ROOT)}")
    return df


def save_text(text, name):
    path = TAB / f"{name}.txt"
    path.write_text(text, encoding="utf-8")
    print(f"   text   -> {path.relative_to(ROOT)}")


# ------------------------------------------------------------------ data
def sql(q):
    con = duckdb.connect()
    con.execute("SET TimeZone='America/Los_Angeles'")
    out = con.execute(q).df()
    con.close()
    return out


def p(name):
    """Path of an analysis table built by src/build_analysis_tables.py."""
    return (AN / f"{name}.parquet").as_posix()


def games():
    return sql(f"SELECT * FROM '{p('games')}' ORDER BY game_no")


def event_type(r):
    """Map an event to a plain-English type."""
    if r.category == "Mariners":
        return "Baseball"
    if r.category in ("Seahawks", "UW Huskies football"):
        return "Football"
    if r.category in ("Sounders", "Reign") or "USWNT" in r.name:
        return "Soccer"
    if r.group == "Climate Pledge Arena":
        return "Arena sports" if r.category in ("Kraken", "Storm", "Other sports") else "Arena concert / show"
    if r.category in ("Concert", "Show"):
        if r.name in ("Football Fest",):
            return "Other"
        return "Stadium concert" if r.crowd_size >= 30000 else "Small show"
    return "Other"      # Monster Jam, Supercross ...


def load_events():
    """Per-event effects from 01_event_effects.py, plus an event type. World Cup matches are excluded."""
    ev = pd.read_csv(TAB / "event_effects.csv", parse_dates=["start_local", "end_local", "date"])
    ev = ev[ev.category != "FIFA World Cup"].reset_index(drop=True)
    ev["type"] = [event_type(r) for r in ev.itertuples()]
    return ev
