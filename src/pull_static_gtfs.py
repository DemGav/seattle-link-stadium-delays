"""Download current static GTFS (routes, stops, trips, stop_times...) and convert to Parquet.

Note: this is the CURRENT schedule. Route and stop IDs are mostly stable, so it is fine for names
and locations, but trip_ids/stop_times for older service periods may not match. Archived GTFS
versions are available from Transitland / Mobility Database if needed.

    python src/pull_static_gtfs.py
"""
import os
import sys
import urllib.request
import zipfile

import duckdb

sys.path.insert(0, os.path.dirname(__file__))
from feeds import DATA, STAGING, STATIC_GTFS  # noqa: E402

TABLES = ["agency", "routes", "stops", "trips", "stop_times", "calendar", "calendar_dates", "shapes", "feed_info"]

for agency, url in STATIC_GTFS.items():
    dl_dir = STAGING / "static_download" / agency
    dl_dir.mkdir(parents=True, exist_ok=True)
    zpath = dl_dir / "gtfs.zip"
    print(f"{agency}: downloading {url}")
    urllib.request.urlretrieve(url, zpath)

    raw = dl_dir / "raw"
    raw.mkdir(exist_ok=True)
    with zipfile.ZipFile(zpath) as z:
        for m in z.namelist():
            name = os.path.basename(m)
            if name.endswith(".txt") and name[:-4] in TABLES:  # only plain GTFS text tables
                (raw / name).write_bytes(z.read(m))

    out = DATA / "static" / agency
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    for t in TABLES:
        src = raw / f"{t}.txt"
        if not src.exists():
            continue
        dest = out / f"{t}.parquet"
        con.execute(f"COPY (SELECT * FROM read_csv('{src.as_posix()}', header=true, all_varchar=true)) "
                    f"TO '{dest.as_posix()}' (FORMAT parquet, COMPRESSION zstd)")
        n = con.execute(f"SELECT count(*) FROM '{dest.as_posix()}'").fetchone()[0]
        print(f"  {t}: {n:,} rows")
