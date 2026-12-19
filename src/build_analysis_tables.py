"""
Build the analysis tables used by the models in analysis/.

Reads Link light-rail station visits (data/st/link_passages) and the event list
(data/events/all_events) and writes small, analysis-ready tables:

    data/analysis/<table>.parquet      (for Python / DuckDB)
    data/analysis/csv/<table>.csv      (copies you can open in Excel; big tables get a _sample.csv)

    games           one row per Seahawks home game
    link_visits     one row per train visit to one of our 8 stations (UTC-midnight splits merged)
    day_calendar    one row per day: holidays, rail service level, events
    benchmark_days  one row per (game, matched normal day)
    benchmark_log   every candidate normal day and why it was or wasn't used
    link_headways   one row per train departure, with dwell time and gap since the previous train

Run every step:
    python src/build_analysis_tables.py
Run only some steps (they run in the order listed in STEPS):
    python src/build_analysis_tables.py games calendar benchmarks

All assumptions live in the ASSUMPTIONS block below.
"""
import sys
import time
from pathlib import Path

import duckdb

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "analysis"
CSV = OUT / "csv"
TMP = ROOT / "staging" / "_duckdb_tmp"

# ---------------------------------------------------------------- ASSUMPTIONS
BENCH_WINDOW_DAYS = 56              # normal (benchmark) days within +/- 8 weeks of the game
BENCH_N = 4                         # keep the nearest 4 clean days
BENCH_FROM = "2026-09-09"           # normal days are drawn from the football season (Sep 9 onward)

HOLIDAYS = {  # days with holiday / reduced service, excluded from benchmarks
    "2026-02-16": "Presidents Day", "2026-05-25": "Memorial Day",
    "2026-06-19": "Juneteenth", "2026-07-03": "Independence Day (observed)",
    "2026-07-04": "Independence Day", "2026-09-07": "Labor Day",
    "2026-10-12": "Indigenous Peoples Day", "2026-11-11": "Veterans Day",
    "2026-11-26": "Thanksgiving", "2026-11-27": "Day after Thanksgiving",
}

# The 8 stations we track, south -> north. C09 Int'l Dist/Chinatown and C13 Stadium are the stadium stations;
# N11 Northgate, N03 Capitol Hill, C23 Mount Baker and C35 Tukwila are the far (comparison) stations.
# The 2 Line does NOT stop at Stadium (it passes it on the I-90 junction track), so those "visits" are dropped.
STATION_ORDER = ["C35", "C23", "C13", "C09", "C03", "N03", "N07", "N11"]
LINES = {"100479": "1 Line", "2LINE": "2 Line"}

STEPS = ["games", "calendar", "benchmarks", "headways"]


# ---------------------------------------------------------------- helpers
def run(con, sql):
    """Execute and fully consume the result (this DuckDB build requires it)."""
    return con.execute(sql).fetchall()


def show(con, sql):
    for row in run(con, sql):
        print("     ", row)


def q(s):
    """SQL string literal."""
    return "'" + str(s).replace("'", "''") + "'"


def inlist(xs):
    return "(" + ",".join(q(x) for x in xs) + ")"


def connect():
    TMP.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    run(con, f"SET memory_limit='2500MB'; SET threads=4; SET temp_directory='{TMP.as_posix()}'")
    run(con, "SET TimeZone='America/Los_Angeles'")
    return con


def save(con, name, csv=True, csv_query=None):
    OUT.mkdir(parents=True, exist_ok=True)
    CSV.mkdir(parents=True, exist_ok=True)
    run(con, f"COPY {name} TO '{(OUT / f'{name}.parquet').as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
    if csv:
        src = csv_query or f"SELECT * FROM {name}"
        target = CSV / (f"{name}.csv" if not csv_query else f"{name}_sample.csv")
        run(con, f"COPY ({src}) TO '{target.as_posix()}' (HEADER)")
    n = run(con, f"SELECT count(*) FROM {name}")[0][0]
    print(f"   -> {name}: {n:,} rows")


def load(con, name):
    run(con, f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM '{(OUT / f'{name}.parquet').as_posix()}'")


EVENTS = (DATA / "events" / "all_events.parquet").as_posix()
PASSAGES = (DATA / "st" / "link_passages" / "*" / "*.parquet").as_posix()


# ---------------------------------------------------------------- 1. games
def step_games(con):
    run(con, f"""
    CREATE OR REPLACE TABLE games AS
    WITH g AS (
      SELECT event_id AS game_id, date AS game_date, strftime(date, '%a') AS dow,
             regexp_extract(name, '^(.*) at Seattle Seahawks$', 1) AS opponent,
             start_local AS kickoff, end_local AS final_whistle,
             round(epoch(end_local - start_local) / 60)::INT AS game_length_min,
             crowd_size::INT AS attendance,
             CASE WHEN hour(start_local) < 15 THEN 'afternoon' ELSE 'evening' END AS kickoff_type
      FROM '{EVENTS}' WHERE category = 'Seahawks' AND NOT coalesce(cancelled, false)),
    other AS (
      SELECT g.game_id, string_agg(e.category || ' @ ' || e.venue || ' ' || strftime(e.start_local, '%H:%M')
                                   || '-' || strftime(e.end_local, '%H:%M'), '; ' ORDER BY e.start_local) AS other_events_same_day
      FROM g JOIN '{EVENTS}' e ON e.date = g.game_date AND e.event_id <> g.game_id
      WHERE NOT coalesce(e.cancelled, false) AND e.category <> 'low_crowd'
      GROUP BY 1)
    SELECT row_number() OVER (ORDER BY game_date)::INT AS game_no, g.*, other.other_events_same_day
    FROM g LEFT JOIN other USING (game_id) ORDER BY game_date""")
    save(con, "games")


# ---------------------------------------------------------------- 2. station visits + day calendar
def link_visits_sql():
    """Link station visits for our 8 stations, with UTC-midnight splits merged and
    the false 2 Line 'visits' to Stadium removed."""
    return f"""
    WITH raw AS (
      SELECT trip_id, vehicle_id, route_id, station_id, station_name,
             arrival_local AS arr, departure_local AS dep, n_pings
      FROM read_parquet('{PASSAGES}', hive_partitioning = true)
      WHERE station_id IN {inlist(STATION_ORDER)} AND route_id IN {inlist(LINES)}
        AND NOT (route_id = '2LINE' AND station_id = 'C13')),
    g AS (
      SELECT *, CASE WHEN arr - lag(dep) OVER w > INTERVAL 5 MINUTE OR lag(dep) OVER w IS NULL
                     THEN 1 ELSE 0 END AS new_visit
      FROM raw WINDOW w AS (PARTITION BY trip_id, vehicle_id, station_id ORDER BY arr)),
    i AS (SELECT *, sum(new_visit) OVER (PARTITION BY trip_id, vehicle_id, station_id ORDER BY arr) AS visit_no FROM g),
    v AS (
      SELECT trip_id, vehicle_id, route_id, station_id, any_value(station_name) AS station_name,
             min(arr) AS arr, max(dep) AS dep, sum(n_pings)::INT AS n_pings
      FROM i GROUP BY trip_id, vehicle_id, route_id, station_id, visit_no),
    o AS (SELECT * FROM (VALUES {",".join(f"({q(s)},{k})" for k, s in enumerate(STATION_ORDER))}) t(station_id, station_idx)),
    vo AS (SELECT v.*, o.station_idx FROM v JOIN o USING (station_id)),
    trip_dir AS (
      SELECT trip_id, vehicle_id,
             CASE WHEN arg_max(station_idx, arr) > arg_min(station_idx, arr) THEN 'northbound'
                  WHEN arg_max(station_idx, arr) < arg_min(station_idx, arr) THEN 'southbound' END AS direction
      FROM vo GROUP BY 1, 2)
    SELECT CAST(vo.dep - INTERVAL 3 HOUR AS DATE) AS service_date,
           CASE vo.route_id {" ".join(f"WHEN {q(k)} THEN {q(v)}" for k, v in LINES.items())} END AS line,
           vo.trip_id, vo.vehicle_id, vo.station_id, vo.station_name, vo.station_idx, td.direction,
           vo.arr AS arrive_local, vo.dep AS depart_local,
           epoch(vo.dep - vo.arr)::INT AS dwell_s, vo.n_pings
    FROM vo LEFT JOIN trip_dir td USING (trip_id, vehicle_id)"""


def step_calendar(con):
    print("   building link_visits (merged station visits) ...")
    run(con, f"CREATE OR REPLACE TABLE link_visits AS {link_visits_sql()}")
    save(con, "link_visits", csv_query="SELECT * FROM link_visits WHERE service_date = '2026-10-04' ORDER BY depart_local")

    hol = ",".join(f"(DATE {q(d)}, {q(n)})" for d, n in HOLIDAYS.items())
    run(con, f"""
    CREATE OR REPLACE TABLE day_calendar AS
    WITH d AS (SELECT CAST(x AS DATE) AS service_date FROM generate_series(DATE '2026-02-13', DATE '2026-12-02', INTERVAL 1 DAY) t(x)),
    hol(service_date, holiday) AS (VALUES {hol}),
    rail AS (
      SELECT service_date,
             count(*) FILTER (WHERE line = '1 Line' AND station_id = 'C13') AS rail_1line_trains,
             count(*) FILTER (WHERE line = '2 Line' AND station_id = 'C09') AS rail_2line_trains
      FROM link_visits GROUP BY 1),
    ev AS (
      SELECT date AS service_date,
        bool_or(category = 'Seahawks') AS seahawks_game,
        bool_or(category = 'FIFA World Cup') AS world_cup_match,
        count(*) FILTER (WHERE venue IN ('Lumen Field', 'T-Mobile Park')) AS n_events_lumen_tmobile,
        max(crowd_size) FILTER (WHERE venue IN ('Lumen Field', 'T-Mobile Park')) AS max_crowd_lumen_tmobile,
        bool_or(venue = 'Husky Stadium') AS husky_stadium_event,
        bool_or(venue = 'Climate Pledge Arena') AS cpa_event,
        string_agg(category || ' @ ' || venue || ' ' || strftime(start_local, '%H:%M'), '; ' ORDER BY start_local) AS events
      FROM '{EVENTS}' WHERE NOT coalesce(cancelled, false) AND category <> 'low_crowd' GROUP BY 1),
    base AS (
      SELECT d.service_date, strftime(d.service_date, '%a') AS dow, hol.holiday,
        CASE WHEN hol.holiday IS NOT NULL THEN 'holiday' WHEN dayofweek(d.service_date) = 0 THEN 'sunday'
             WHEN dayofweek(d.service_date) = 6 THEN 'saturday' ELSE 'weekday' END AS day_type,
        coalesce(rail.rail_1line_trains, 0) AS rail_1line_trains, coalesce(rail.rail_2line_trains, 0) AS rail_2line_trains,
        coalesce(ev.seahawks_game, false) AS seahawks_game, coalesce(ev.world_cup_match, false) AS world_cup_match,
        coalesce(ev.n_events_lumen_tmobile, 0) AS n_events_lumen_tmobile, ev.max_crowd_lumen_tmobile,
        coalesce(ev.husky_stadium_event, false) AS husky_stadium_event, coalesce(ev.cpa_event, false) AS cpa_event,
        ev.events
      FROM d LEFT JOIN hol USING (service_date) LEFT JOIN rail USING (service_date) LEFT JOIN ev USING (service_date)),
    roll AS (
      SELECT *, median(rail_1line_trains) OVER w AS med_1line, median(rail_2line_trains) OVER w AS med_2line
      FROM base WINDOW w AS (PARTITION BY day_type ORDER BY service_date
                             RANGE BETWEEN INTERVAL 28 DAYS PRECEDING AND INTERVAL 28 DAYS FOLLOWING))
    SELECT service_date, dow, day_type, holiday,
      rail_1line_trains > 0 AS has_rail, rail_1line_trains, rail_2line_trains,
      round(rail_1line_trains / nullif(med_1line, 0), 2) AS rail_1line_ratio,
      round(rail_2line_trains / nullif(med_2line, 0), 2) AS rail_2line_ratio,
      (rail_1line_trains > 0 AND (rail_1line_trains / nullif(med_1line, 0) NOT BETWEEN 0.85 AND 1.15
         OR (med_2line > 50 AND rail_2line_trains / nullif(med_2line, 0) NOT BETWEEN 0.85 AND 1.15))) AS rail_disrupted,
      seahawks_game, world_cup_match, n_events_lumen_tmobile, max_crowd_lumen_tmobile,
      husky_stadium_event, cpa_event, events
    FROM roll ORDER BY service_date""")
    save(con, "day_calendar")


# ---------------------------------------------------------------- 3. benchmark (matched normal) days
def step_benchmarks(con):
    load(con, "games"); load(con, "day_calendar")
    run(con, f"""
    CREATE OR REPLACE TABLE benchmark_log AS
    WITH cand AS (
      SELECT g.game_id, g.game_no, g.game_date, g.kickoff, g.final_whistle, c.*,
             (c.service_date - g.game_date) AS days_from_game
      FROM games g JOIN day_calendar c
        ON dayofweek(c.service_date) = dayofweek(g.game_date)
       AND abs(c.service_date - g.game_date) BETWEEN 1 AND {BENCH_WINDOW_DAYS}),
    cpa AS (  -- Climate Pledge Arena events whose crowd window overlaps the game's windows (by clock time)
      SELECT DISTINCT cand.game_id, cand.service_date
      FROM cand JOIN '{EVENTS}' e ON e.date = cand.service_date AND e.venue = 'Climate Pledge Arena'
       AND NOT coalesce(e.cancelled, false)
      WHERE e.start_local - INTERVAL 2 HOUR < cand.service_date + cand.final_whistle::TIME + INTERVAL 2 HOUR
        AND e.end_local + INTERVAL 90 MINUTE > cand.service_date + cand.kickoff::TIME - INTERVAL 3 HOUR),
    r AS (
      SELECT cand.*,
        CASE WHEN seahawks_game THEN 'another Seahawks game'
             WHEN NOT has_rail THEN 'no rail data'
             WHEN service_date < DATE '{BENCH_FROM}' THEN 'before the comparison period ({BENCH_FROM} onward)'
             WHEN holiday IS NOT NULL THEN 'holiday: ' || holiday
             WHEN rail_disrupted THEN 'rail service unusual (train count off by >15%)'
             WHEN world_cup_match THEN 'World Cup match'
             WHEN n_events_lumen_tmobile > 0 THEN 'event at Lumen Field / T-Mobile Park: ' || events
             WHEN husky_stadium_event THEN 'event at Husky Stadium'
             WHEN cpa.service_date IS NOT NULL THEN 'Climate Pledge Arena event overlaps the game windows'
        END AS excluded_reason
      FROM cand LEFT JOIN cpa USING (game_id, service_date))
    SELECT game_id, game_no, game_date, service_date AS candidate_date, dow, days_from_game, excluded_reason,
           CASE WHEN excluded_reason IS NULL THEN
             row_number() OVER (PARTITION BY game_id, excluded_reason IS NULL ORDER BY abs(days_from_game), service_date) END AS closeness_rank
    FROM r ORDER BY game_no, candidate_date""")
    run(con, f"""
    CREATE OR REPLACE TABLE benchmark_days AS
    SELECT b.game_id, b.game_no, b.game_date, b.candidate_date AS bench_date, b.dow, b.days_from_game,
           b.closeness_rank AS bench_rank,
           b.candidate_date + g.kickoff::TIME AS kickoff_clock_on_bench_day,
           b.candidate_date + g.final_whistle::TIME AS final_clock_on_bench_day
    FROM benchmark_log b JOIN games g USING (game_id)
    WHERE b.closeness_rank <= {BENCH_N} ORDER BY game_no, bench_date""")
    run(con, "UPDATE benchmark_log SET closeness_rank = NULL WHERE closeness_rank > " + str(BENCH_N))
    run(con, "ALTER TABLE benchmark_log ADD COLUMN selected BOOLEAN")
    run(con, "UPDATE benchmark_log SET selected = closeness_rank IS NOT NULL")
    run(con, f"""UPDATE benchmark_log SET excluded_reason = 'clean, but not among the nearest {BENCH_N}'
                   WHERE excluded_reason IS NULL AND NOT selected""")
    save(con, "benchmark_days"); save(con, "benchmark_log")
    show(con, ("SELECT game_no, count(*) AS n_bench, string_agg(strftime(bench_date, '%b %d'), ', ') AS days "
               "FROM benchmark_days GROUP BY 1 ORDER BY 1"))


# ---------------------------------------------------------------- 4. headways (one row per train departure)
def step_headways(con):
    load(con, "link_visits")
    run(con, """
    CREATE OR REPLACE TABLE link_headways AS
    SELECT service_date, station_id, station_name, direction, line, trip_id, depart_local, dwell_s,
           epoch(depart_local - lag(depart_local) OVER (PARTITION BY service_date, station_id, direction ORDER BY depart_local, trip_id))::INT AS headway_any_line_s,
           epoch(depart_local - lag(depart_local) OVER (PARTITION BY service_date, station_id, direction, line ORDER BY depart_local, trip_id))::INT AS headway_same_line_s
    FROM link_visits WHERE direction IS NOT NULL""")
    save(con, "link_headways", csv_query="SELECT * FROM link_headways WHERE service_date = '2026-10-04' ORDER BY station_id, direction, depart_local")


# ---------------------------------------------------------------- main
def main():
    wanted = sys.argv[1:] or STEPS
    bad = [s for s in wanted if s not in STEPS]
    if bad:
        sys.exit(f"unknown step(s) {bad}; choose from {STEPS}")
    con = connect()
    for s in STEPS:
        if s in wanted:
            t = time.time()
            print(f"== {s}")
            globals()[f"step_{s}"](con)
            print(f"   ({time.time() - t:.0f}s)")


if __name__ == "__main__":
    main()
