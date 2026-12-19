"""Turn Link light-rail GPS pings into one row per train per station visit.

For each Link train (1 Line, 2 Line, T Line) we find consecutive GPS pings within RADIUS_M of a
station. That run of pings is one "passage":
    arrival_ts   = first ping in the station zone
    departure_ts = last ping in the zone
    dwell_s      = departure_ts - arrival_ts   (pings are ~20-25 s apart, so +/- one ping)
We then attach the train's schedule delay at departure (as-of join to st/trip_delays) and the
travel time to the next station.

    python src/build_link_passages.py
Output: data/st/link_passages/service_date=YYYY-MM-DD/data_0.parquet
"""
import os
import shutil
import sys
import time

import duckdb

sys.path.insert(0, os.path.dirname(__file__))
from feeds import DATA, STAGING  # noqa: E402

RADIUS_M = 150
LINK_ROUTES = ("100479", "2LINE", "TLINE")


def main():
    con = duckdb.connect()
    con.execute(f"SET TimeZone='UTC'; SET memory_limit='3GB'; SET threads=6; "
                f"SET temp_directory='{(STAGING / '_duckdb_tmp').as_posix()}'")
    routes = ", ".join(f"'{r}'" for r in LINK_ROUTES)

    # Stations = platforms served by Link trips in the static schedule, grouped to parent station.
    con.execute(f"""
    CREATE TEMP TABLE stations AS
    SELECT coalesce(nullif(s.parent_station, ''), s.stop_id) AS station_id,
           any_value(s.stop_name) AS station_name,
           avg(s.stop_lat::DOUBLE) AS lat, avg(s.stop_lon::DOUBLE) AS lon,
           list(DISTINCT t.route_id) AS routes
    FROM 'data/static/st/stop_times.parquet' st
    JOIN 'data/static/st/trips.parquet' t USING (trip_id)
    JOIN 'data/static/st/stops.parquet' s USING (stop_id)
    WHERE t.route_id IN ({routes})
    GROUP BY 1""")
    n_st = con.execute("SELECT count(*) FROM stations").fetchone()[0]
    print(f"{n_st} Link stations")

    days = sorted(p.stem.split("=")[1] for p in (STAGING / "st" / "vehicle_positions").glob("date=*.parquet"))
    if len(sys.argv) > 1:  # optional: only the first N days (for testing)
        days = days[:int(sys.argv[1])]
    dest = DATA / "st" / "link_passages"
    if dest.exists():
        shutil.rmtree(dest)
    # trip_delays partitions are picked per day inside the loop
    t0 = time.time()
    total = 0
    import datetime as dt
    for i, d in enumerate(days, 1):
        vp = (STAGING / "st" / "vehicle_positions" / f"date={d}.parquet").as_posix()
        # A UTC day holds the end of the previous Pacific service day and most of this one; read only
        # those two trip_delays partitions instead of the whole 67M-row table.
        dd = dt.date.fromisoformat(d)
        parts = [DATA / "st" / "trip_delays" / f"service_date={x}" for x in (dd - dt.timedelta(days=1), dd)]
        files = [f.as_posix() for p in parts if p.exists() for f in p.glob("*.parquet")]
        td = "[" + ", ".join(f"'{f}'" for f in files) + "]" if files else None
        if td is None:
            continue
        con.execute(f"""
        CREATE OR REPLACE TEMP TABLE pings AS
        SELECT p.vehicle_id, p.trip_id, p.route_id, p.ts, p.latitude, p.longitude, s.station_id, s.station_name,
               6371000 * 2 * asin(sqrt(power(sin(radians(p.latitude - s.lat) / 2), 2)
                 + cos(radians(s.lat)) * cos(radians(p.latitude)) * power(sin(radians(p.longitude - s.lon) / 2), 2))) AS dist_m
        FROM read_parquet('{vp}') p
        JOIN stations s ON abs(p.latitude - s.lat) < 0.002 AND abs(p.longitude - s.lon) < 0.003
        WHERE p.route_id IN ({routes}) AND p.trip_id IS NOT NULL AND p.trip_id <> ''
          AND CAST(p.ts AS DATE) = DATE '{d}'  -- drop stale pings repeated from the previous UTC day
        QUALIFY dist_m < {RADIUS_M} AND row_number() OVER (PARTITION BY p.vehicle_id, p.ts ORDER BY dist_m) = 1
        """)
        # consecutive pings at the same station = one visit (gaps-and-islands)
        con.execute("""
        CREATE OR REPLACE TEMP TABLE visits AS
        WITH g AS (
          SELECT *, CASE WHEN station_id = lag(station_id) OVER w AND trip_id = lag(trip_id) OVER w
                              AND date_diff('second', lag(ts) OVER w, ts) < 180 THEN 0 ELSE 1 END AS new_visit
          FROM pings WINDOW w AS (PARTITION BY vehicle_id ORDER BY ts)
        ), v AS (SELECT *, sum(new_visit) OVER (PARTITION BY vehicle_id ORDER BY ts) AS visit_no FROM g)
        SELECT vehicle_id, trip_id, any_value(route_id) AS route_id, station_id, any_value(station_name) AS station_name,
               min(ts) AS arrival_ts, max(ts) AS departure_ts, count(*) AS n_pings, round(min(dist_m)) AS closest_m
        FROM v GROUP BY vehicle_id, trip_id, station_id, visit_no
        """)
        n = con.execute(f"""
        COPY (
          WITH x AS (
            SELECT v.*, date_diff('second', arrival_ts, departure_ts) AS dwell_s,
                   lead(station_name) OVER w AS next_station,
                   date_diff('second', departure_ts, lead(arrival_ts) OVER w) AS travel_to_next_s
            FROM visits v WINDOW w AS (PARTITION BY vehicle_id, trip_id ORDER BY arrival_ts)
          )
          SELECT x.*, d.delay_s AS delay_at_departure_s,
                 date_diff('second', d.ts, x.departure_ts) AS delay_report_age_s,
                 (x.arrival_ts AT TIME ZONE 'America/Los_Angeles') AS arrival_local,
                 (x.departure_ts AT TIME ZONE 'America/Los_Angeles') AS departure_local,
                 CAST((x.arrival_ts AT TIME ZONE 'America/Los_Angeles') - INTERVAL 3 HOUR AS DATE) AS service_date
          FROM x ASOF LEFT JOIN read_parquet({td}) d
            ON d.trip_id = x.trip_id AND d.vehicle_id = x.vehicle_id AND x.departure_ts >= d.ts
        ) TO '{dest.as_posix()}' (FORMAT parquet, COMPRESSION zstd, PARTITION_BY (service_date), APPEND)
        """).fetchone()
        total += n[0] if n else 0
        if i % 25 == 0 or i == len(days):
            print(f"  {i}/{len(days)} days, {total:,} passages ({time.time() - t0:.0f}s)", flush=True)


if __name__ == "__main__":
    main()
