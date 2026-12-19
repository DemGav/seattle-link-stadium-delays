"""
04  Database schema diagram: from Sound Transit's raw feeds to the two model tables.

  Question 1 = when to head home after a Seahawks game (train stops, DiD event study)
  Question 2 = crowd size and event type (one row per event, OLS)
Output: results/figures/db_schema.png
"""
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

from common import *

LH = 0.30           # line height
W = 3.7             # box width
COLS = {"A": 0.0, "B": 5.05, "C": 10.1, "D": 15.15}
LAYER = {"A": ("Raw sources", "#6b6b6b"), "B": ("Core tables", GAME), "C": ("Linking tables", "#0f4a96"),
         "D": ("Model inputs", SECOND)}

# name, column, rows label, [(column text, kind)]  kind: "pk", "fk", "y", "" (plain). Boxes stack top-down per column.
TABLES = [
    ("gtfsrt.io archive", "A", "GTFS-Realtime history", [
        ("Sound Transit Link train GPS,", ""), ("every ~20-25 s, Feb 13 - Dec 2, 2026", "")]),
    ("Sound Transit static GTFS", "A", "stations + schedules", [("Link station locations (lat/lon)", "")]),
    ("ESPN API + venue websites", "A", "events", [
        ("sports: start, real end, attendance", ""), ("concerts/shows: start, capacity", "")]),
    ("attendance_overrides.csv", "A", "25 rows", [("official counts + source URL", "")]),
    ("Holiday list", "A", "10 holidays (in code)", [("used to find clean normal days", "")]),

    ("link_passages", "B", "3.6M rows: one train at one station", [
        ("service_date", ""), ("trip_id", ""), ("station_id", "fk"), ("arrival_ts / departure_ts", ""), ("dwell_s", "")]),
    ("all_events", "B", "294 rows: one event", [
        ("event_id", "pk"), ("venue, category, name", ""), ("start_local, end_local", ""),
        ("crowd_size, crowd_source", ""), ("date, cancelled", "")]),

    ("link_headways", "C", "844k rows: our 8 stations", [
        ("service_date", ""), ("station_id", "fk"), ("direction", ""), ("depart_local", ""), ("dwell_s", "")]),
    ("venue -> stations map", "C", "built in code", [
        ("venue group", "pk"), ("stadium station_ids (C09, C13)", ""), ("far station_ids (N11, N03, C23, C35)", "")]),
    ("games", "C", "6 Seahawks home games", [("game_id", "pk"), ("game_date", ""), ("kickoff, final_whistle", "")]),
    ("benchmark_days", "C", "20 rows: game <-> normal day", [
        ("game_id", "fk"), ("bench_date", ""), ("final clock on that day", "")]),
    ("day_calendar", "C", "293 rows: one day", [
        ("service_date", "pk"), ("holiday, rail_disrupted, events", "")]),

    ("Q1: train stops", "D", "7,968 rows from link_headways", [
        ("dwell_s", "y"), ("window (15 min vs final whistle)", ""), ("game (1/0)", ""), ("stadium_station (1/0)", ""),
        ("st_dir, game_id", "")]),
    ("Q2: event_effects", "D", "203 events -> 64 in the Q2 model", [
        ("event_id", "pk"), ("did_post_s", "y"), ("log2_crowd", ""), ("venue (Lumen / T-Mobile)", ""),
        ("evening, weekend", ""), ("did_post_c09_s, did_post_c13_s", ""), ("crowd_source, overlap_same_area", ""),
        ("(one DiD per event, built from", ""),
        (" all_events + link_passages + venue map)", "")]),
]
TOP, GAP, HEAD = 11.6, 0.55, 0.62
ALIGN = {"all_events": "games", "Q2: event_effects": "day_calendar", "Holiday list": "day_calendar"}


def height(cols):
    return HEAD + LH * len(cols) + 0.12


tops = {}
for c in "ABCD":
    y = TOP
    for name, cc, rows, cols in TABLES:
        if cc != c:
            continue
        tops[name] = y
        y -= height(cols) + GAP
for name, other in ALIGN.items():
    tops[name] = tops[other]
BOTTOM = min(tops[n] - height(cols) for n, _, _, cols in TABLES)

COLOR_KIND = {"pk": INK, "fk": INK, "y": SECOND, "": INK2}
box = {}

fig, ax = plt.subplots(figsize=(17.5, 12.5))
ax.set_xlim(-0.3, COLS["D"] + W + 0.3)
ax.set_ylim(BOTTOM - 0.2, 12.75)
ax.axis("off")

for key, (lab, col) in LAYER.items():
    ax.text(COLS[key] + W / 2, 12.45, lab.upper(), ha="center", va="center", fontsize=11, weight="bold", color=col)

for name, c, rows, cols in TABLES:
    x = COLS[c]
    top = tops[name]
    h = height(cols)
    col = LAYER[c][1]
    ax.add_patch(FancyBboxPatch((x, top - h), W, h, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor="white", edgecolor=col, linewidth=1.6))
    ax.add_patch(FancyBboxPatch((x, top - 0.62), W, 0.62, boxstyle="round,pad=0,rounding_size=0.08",
                                facecolor=col, edgecolor=col, linewidth=1.6))
    ax.text(x + 0.12, top - 0.22, name, color="white", fontsize=10.5, weight="bold", va="center")
    ax.text(x + 0.12, top - 0.47, rows, color="white", fontsize=8.2, va="center", alpha=0.95)
    for i, (t, kind) in enumerate(cols):
        y = top - 0.62 - 0.08 - LH * (i + 0.5)
        tag = {"pk": "PK  ", "fk": "FK  ", "y": "y  "}.get(kind, "")
        ax.text(x + 0.14, y, tag + t, fontsize=8.6, va="center", color=COLOR_KIND[kind],
                weight="bold" if kind in ("pk", "y") else "normal", family="monospace" if c not in "A" else None)
    box[name] = (x, top - h, W, h)


def anchor(name, side, frac=0.5):
    x, y0, w, h = box[name]
    return {"r": (x + w, y0 + h * frac), "l": (x, y0 + h * frac), "t": (x + w * frac, y0 + h),
            "b": (x + w * frac, y0)}[side]


def arrow(a, sa, b, sb, label="", fa=0.5, fb=0.5, rad=0.0, lx=0.5, ly=0.0, color=AXIS):
    p, q = anchor(a, sa, fa), anchor(b, sb, fb)
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=12, linewidth=1.3, color=color,
                                 connectionstyle=f"arc3,rad={rad}", shrinkA=2, shrinkB=2, zorder=0))
    if label:
        mx, my = p[0] + (q[0] - p[0]) * lx, p[1] + (q[1] - p[1]) * lx + ly
        ax.text(mx, my, label, fontsize=7.8, color=INK2, ha="center", va="center",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none"))


# raw -> core
arrow("gtfsrt.io archive", "r", "link_passages", "l", "pings within\n150 m = a stop", fa=0.5, fb=0.6)
arrow("Sound Transit static GTFS", "r", "venue -> stations map", "l", "station lat/lon", fa=0.5, fb=0.7, lx=0.3)
arrow("ESPN API + venue websites", "r", "all_events", "l", "", fa=0.4, fb=0.8)
arrow("attendance_overrides.csv", "r", "all_events", "l", "event_id", fa=0.5, fb=0.5, lx=0.5)
arrow("Holiday list", "r", "day_calendar", "l", "", fa=0.5, fb=0.5)
# core -> linking
arrow("link_passages", "r", "link_headways", "l", "keep our\n8 stations", fa=0.5, fb=0.5)
arrow("all_events", "r", "venue -> stations map", "l", "venue", fa=0.9, fb=0.25, lx=0.5)
arrow("all_events", "r", "games", "l", "Seahawks\ngames", fa=0.6, fb=0.6, lx=0.5)
arrow("games", "b", "benchmark_days", "t", "", fa=0.3, fb=0.3)
ax.text(anchor("games", "b", 0.3)[0] + 0.1, anchor("games", "b")[1] - GAP / 2, "game_id", fontsize=7.8, color=INK2, va="center")
arrow("day_calendar", "t", "benchmark_days", "b", "", fa=0.7, fb=0.7)
ax.text(anchor("day_calendar", "t", 0.7)[0] + 0.1, anchor("day_calendar", "t")[1] + GAP / 2, "clean-day rules",
        fontsize=7.8, color=INK2, va="center")
# linking -> model inputs (fan out, no crossings)
arrow("link_headways", "r", "Q1: train stops", "l", "service_date,\nstation_id", fa=0.5, fb=0.62, lx=0.5)
arrow("venue -> stations map", "r", "Q1: train stops", "l", "stadium\nvs far", fa=0.6, fb=0.42, lx=0.5)
arrow("games", "r", "Q1: train stops", "l", "game_id,\nfinal_whistle", fa=0.6, fb=0.24, lx=0.5)
arrow("benchmark_days", "r", "Q1: train stops", "l", "bench_date =\nservice_date", fa=0.6, fb=0.06, lx=0.5)
arrow("day_calendar", "r", "Q2: event_effects", "l", "each event's\nnormal days", fa=0.5, fb=0.8, lx=0.5)

title(fig, "Database schema: from Sound Transit's raw feeds to the two model tables",
      "PK = key column, FK = joins to another table, y = what the model predicts. Arrow labels = the join or the "
      "processing step. All tables are Parquet files queried with DuckDB.")
fig.tight_layout()
savefig(fig, "db_schema")
