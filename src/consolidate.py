"""Merge staged daily files into analysis-ready tables under data/.

Archive files are split by UTC date, so an evening service day (Pacific) spans two files. This
step merges those pieces, adds derived columns, and writes partitioned Parquet.

    python src/consolidate.py            # all tables
    python src/consolidate.py st_trip_delays st_vehicle_positions
"""
import os
import shutil
import sys
import time

import duckdb

sys.path.insert(0, os.path.dirname(__file__))
from feeds import DATA, STAGING  # noqa: E402


def stg(agency, name):
    return (STAGING / agency / name / "*.parquet").as_posix()


def out_dir(*parts):
    p = DATA.joinpath(*parts)
    if p.exists():
        shutil.rmtree(p) if p.is_dir() else p.unlink()
    p.parent.mkdir(parents=True, exist_ok=True)
    return p.as_posix()


def connect():
    con = duckdb.connect()
    tmp = (STAGING / "_duckdb_tmp").as_posix()
    con.execute(f"SET TimeZone='UTC'; SET memory_limit='4GB'; SET threads=6; SET temp_directory='{tmp}'; "
                "SET preserve_insertion_order=false;")
    return con


# ---------------------------------------------------------------------------------------------
def staged_dates(agency, name):
    import datetime as dt
    return sorted(dt.date.fromisoformat(p.stem.split("=")[1]) for p in (STAGING / agency / name).glob("date=*.parquet"))


def per_service_day(con, agency, name, dest, build_sql, date_filter):
    """Build one output partition per service day, reading only the staged UTC-day files that can
    contain it (previous, same, next). Keeps memory tiny compared with merging everything at once.

    build_sql(files_sql, sd) -> SELECT producing the partition's rows (without service_date col)
    date_filter(sd) -> SQL predicate selecting that service day's rows in the staged files
    """
    import datetime as dt
    days = staged_dates(agency, name)
    have = set(days)
    service_days = [days[0] - dt.timedelta(days=1)] + days
    for i, sd in enumerate(service_days, 1):
        files = [STAGING / agency / name / f"date={d}.parquet" for d in
                 (sd - dt.timedelta(days=1), sd, sd + dt.timedelta(days=1)) if d in have]
        if not files:
            continue
        files_sql = "read_parquet([" + ", ".join(f"'{f.as_posix()}'" for f in files) + "])"
        con.execute(f"CREATE OR REPLACE TEMP VIEW day_src AS SELECT * FROM {files_sql} WHERE {date_filter(sd)}")
        if con.execute("SELECT count(*) FROM day_src").fetchone()[0] == 0:
            continue
        part = os.path.join(dest, f"service_date={sd}")
        os.makedirs(part, exist_ok=True)
        con.execute(f"COPY ({build_sql('day_src', sd)}) TO '{part}/data_0.parquet' (FORMAT parquet, COMPRESSION zstd)")
        if i % 20 == 0:
            print(f"  {name}: {i}/{len(service_days)} service days", flush=True)


def st_trip_delays(con):
    """Sound Transit: time series of each trip's schedule deviation (one row per vehicle report)."""
    dest = out_dir("st", "trip_delays")
    per_service_day(con, "st", "trip_delays", dest, lambda src, sd: f"""
      SELECT trip_id,
        any_value(route_id) route_id, any_value(direction_id) direction_id, vehicle_id,
        to_timestamp(trip_timestamp) ts,
        (to_timestamp(trip_timestamp) AT TIME ZONE 'America/Los_Angeles') ts_local,
        any_value(trip_delay) delay_s,
        any_value(schedule_relationship) schedule_relationship
      FROM {src}
      GROUP BY trip_id, vehicle_id, trip_timestamp
      ORDER BY route_id, trip_id, ts""",
        lambda sd: f"service_date_est = DATE '{sd}' AND trip_timestamp IS NOT NULL")


def st_stop_predictions(con):
    """Sound Transit: last predicted arrival per (service day, trip, stop)."""
    dest = out_dir("st", "stop_predictions")
    per_service_day(con, "st", "trip_stop_predictions", dest, lambda src, sd: f"""
      SELECT trip_id, stop_id,
        any_value(route_id) route_id, any_value(direction_id) direction_id,
        arg_max(stop_sequence, last_seen) stop_sequence,
        arg_max(vehicle_id, last_seen) FILTER (WHERE vehicle_id IS NOT NULL) vehicle_id,
        to_timestamp(arg_max(arrival_time, last_seen)) predicted_arrival,
        to_timestamp(arg_max(departure_time, last_seen)) predicted_departure,
        arg_max(last_trip_delay, last_seen) FILTER (WHERE last_trip_delay IS NOT NULL) last_trip_delay_s,
        max(last_seen) - arg_max(coalesce(arrival_time, departure_time), last_seen) obs_gap_s,
        arg_max(trip_schedule_relationship, last_seen) trip_schedule_relationship,
        to_timestamp(min(first_seen)) first_seen, to_timestamp(max(last_seen)) last_seen, sum(n_obs)::INTEGER n_obs
      FROM {src}
      GROUP BY trip_id, stop_id
      ORDER BY route_id, trip_id, stop_sequence""",
        lambda sd: f"service_date_est = DATE '{sd}'")


def vehicle_positions(con, agency):
    """De-duplicated GPS reports, partitioned by UTC date of the report."""
    dest = out_dir(agency, "vehicle_positions")
    con.execute(f"""
    COPY (
      SELECT CAST(ts AS DATE) AS date, ts, vehicle_id,
        any_value(COLUMNS(* EXCLUDE (ts, vehicle_id)))
      FROM read_parquet('{stg(agency, "vehicle_positions")}')
      GROUP BY ts, vehicle_id
      ORDER BY vehicle_id, ts
    ) TO '{dest}' (FORMAT parquet, COMPRESSION zstd, PARTITION_BY (date))
    """)


def service_alerts(con, agency):
    dest = out_dir(agency, "service_alerts.parquet")
    con.execute(f"""
    COPY (
      SELECT entity_id, cause, effect, severity_level, header_text, description_text, url,
        agency_id, route_id, stop_id, trip_id, direction_id,
        to_timestamp(active_period_start) active_period_start,
        to_timestamp(active_period_end) active_period_end, active_periods_json,
        to_timestamp(min(first_seen)) first_seen, to_timestamp(max(last_seen)) last_seen, sum(n_obs)::INTEGER n_obs
      FROM read_parquet('{stg(agency, "service_alerts")}')
      GROUP BY ALL
      ORDER BY first_seen
    ) TO '{dest}' (FORMAT parquet, COMPRESSION zstd)
    """)


TABLES = {
    "st_trip_delays": st_trip_delays,
    "st_stop_predictions": st_stop_predictions,
    "st_vehicle_positions": lambda c: vehicle_positions(c, "st"),
    "st_service_alerts": lambda c: service_alerts(c, "st"),
}

if __name__ == "__main__":
    names = sys.argv[1:] or list(TABLES)
    con = connect()
    for n in names:
        t0 = time.time()
        TABLES[n](con)
        print(f"{n}: done in {time.time() - t0:.0f}s", flush=True)
