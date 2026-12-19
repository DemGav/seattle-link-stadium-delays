"""
01  Per-event effects: how much did each event slow the trains at its nearest stations?

For every event at Lumen Field, T-Mobile Park, Husky Stadium and Climate Pledge Arena, one difference-in-differences:

    extra dwell = (venue stations: event day - matched normal days)
                - (far stations:   event day - matched normal days)

  Windows   PRE = 90 min before the start, POST = 90 min after the end.
  Normal    same weekday, within +-8 weeks, no event at any venue, no rail disruption, no holiday; nearest 4.
  Dwell     seconds a train sits at the platform (from data/st/link_passages), capped at 300 s per stop.

  Venue -> nearest Link station(s)
      Lumen Field, T-Mobile Park -> Stadium + Int'l Dist/Chinatown   ("stadium district")
      Husky Stadium              -> Univ of Washington
      Climate Pledge Arena       -> Westlake

  For stadium-district events the POST effect is also computed for each stadium station on its own
  (did_post_c09_s = Int'l Dist/Chinatown, did_post_c13_s = Stadium), to see where each crowd boards.

Output: results/tables/event_effects.csv  (one row per event; input to 03_crowd_and_stadium.py)
"""
from common import *

PASSAGES = (DATA / "st" / "link_passages" / "*" / "*.parquet").as_posix()

GROUP = {"Lumen Field": "Stadium district", "T-Mobile Park": "Stadium district",
         "Husky Stadium": "Husky Stadium", "Climate Pledge Arena": "Climate Pledge Arena"}
TREATED = {"Stadium district": ["C09", "C13"], "Husky Stadium": ["N05"], "Climate Pledge Arena": ["C03"]}
CONTROL = {"Stadium district": ["N11", "N03", "C23", "C35"],
           "Husky Stadium": ["C19", "C23", "C29", "C35"],
           "Climate Pledge Arena": ["N11", "N09", "C23", "C35"]}
STATIONS = sorted({s for d in (TREATED, CONTROL) for v in d.values() for s in v})
BIN = 5                    # minutes per bin
NB = 30 * 60 // BIN        # bins per service day (service day runs past midnight)
CAP = 300                  # dwell cap (s)

# ---------------------------------------------------------------- 1. dwell per station per 5-min bin, every day
print("1. building dwell bins for", len(STATIONS), "stations ...")
bins = sql(f"""
WITH raw AS (
  SELECT trip_id, vehicle_id, route_id, station_id, arrival_local AS arr, departure_local AS dep
  FROM read_parquet('{PASSAGES}', hive_partitioning = true)
  WHERE station_id IN ({",".join(f"'{s}'" for s in STATIONS)}) AND route_id IN ('100479', '2LINE')
    AND NOT (route_id = '2LINE' AND station_id = 'C13')),
g AS (SELECT *, CASE WHEN arr - lag(dep) OVER w > INTERVAL 5 MINUTE OR lag(dep) OVER w IS NULL THEN 1 ELSE 0 END AS nv
      FROM raw WINDOW w AS (PARTITION BY trip_id, vehicle_id, station_id ORDER BY arr)),
i AS (SELECT *, sum(nv) OVER (PARTITION BY trip_id, vehicle_id, station_id ORDER BY arr) AS k FROM g),
v AS (SELECT station_id, min(arr) AS arr, max(dep) AS dep FROM i GROUP BY trip_id, vehicle_id, station_id, k),
d AS (SELECT station_id, CAST(dep - INTERVAL 3 HOUR AS DATE) AS service_date, dep,
             least(epoch(dep - arr), {CAP}) AS dwell_s FROM v WHERE dep >= arr)
SELECT service_date, station_id,
       CAST(floor(epoch(dep - CAST(service_date AS TIMESTAMP)) / 60 / {BIN}) AS INT) AS b,
       sum(dwell_s) AS s, count(*) AS n
FROM d GROUP BY ALL""")
bins = bins[(bins.b >= 0) & (bins.b < NB)]
S, N = {}, {}
for (day, st), grp in bins.groupby(["service_date", "station_id"]):
    s, n = np.zeros(NB), np.zeros(NB)
    s[grp.b.values], n[grp.b.values] = grp.s.values, grp.n.values
    S[(pd.Timestamp(day), st)], N[(pd.Timestamp(day), st)] = s, n


def mean_dwell(days, stations, b0, b1):
    """Pooled mean dwell over a set of days x stations, bins [b0, b1)."""
    b0, b1 = max(b0, 0), min(b1, NB)
    tot = cnt = 0.0
    for d in days:
        for st in stations:
            if (d, st) in S:
                tot += S[(d, st)][b0:b1].sum()
                cnt += N[(d, st)][b0:b1].sum()
    return tot / cnt if cnt else np.nan


def did(day, comp, group, b0, b1, treated=None):
    """(treated stations: event day - normal days) - (far stations: event day - normal days), bins [b0, b1)."""
    t, c = treated or TREATED[group], CONTROL[group]
    return (mean_dwell([day], t, b0, b1) - mean_dwell(comp, t, b0, b1)) - \
           (mean_dwell([day], c, b0, b1) - mean_dwell(comp, c, b0, b1))


# ---------------------------------------------------------------- 2. events, overlap flags, matched normal days
print("2. events and matched normal days ...")
cal = sql(f"SELECT * FROM '{p('day_calendar')}'")
cal["service_date"] = pd.to_datetime(cal.service_date)
clean = cal[cal.has_rail & ~cal.rail_disrupted & cal.holiday.isna() & cal.events.isna()].service_date
ok_day = set(cal[cal.has_rail & ~cal.rail_disrupted & cal.holiday.isna()].service_date)

ev = sql(f"""SELECT event_id, category, name, venue, start_local, end_local, crowd_size, crowd_source, date
             FROM '{EVENTS}' WHERE NOT coalesce(cancelled, false) AND event_type <> 'low_crowd'""")
ev = ev[ev.venue.isin(GROUP)].copy()
ev["group"] = ev.venue.map(GROUP)
ev["date"] = pd.to_datetime(ev.date)
ev["start_min"] = (ev.start_local - ev.date).dt.total_seconds() / 60
ev["end_min"] = (ev.end_local - ev.date).dt.total_seconds() / 60
ev["lo"], ev["hi"] = ev.start_min - WIN, ev.end_min + WIN


def overlaps(r, same_group):
    o = ev[(ev.date == r.date) & (ev.event_id != r.event_id)]
    o = o[o.group == r.group] if same_group else o[o.group != r.group]
    return bool(((o.lo < r.hi) & (o.hi > r.lo)).any())


ev["overlap_same_area"] = [overlaps(r, True) for r in ev.itertuples()]
ev["other_venue_same_time"] = [overlaps(r, False) for r in ev.itertuples()]
ev["reported_crowd"] = ev.crowd_source.eq("reported_attendance")
ev["evening"] = (ev.start_local.dt.hour >= 16).astype(int)
ev["weekend"] = (ev.date.dt.dayofweek >= 5).astype(int)
ev["crowd_10k"] = ev.crowd_size / 1e4
ev["log2_crowd"] = np.log2(ev.crowd_size)   # coefficient = effect of DOUBLING the crowd
ev["kind"] = np.where(ev.category.isin(["Concert", "Show"]), "Concert / show", ev.category)
ev = ev[ev.date.isin(ok_day)].copy()

# ---------------------------------------------------------------- 3. one DiD per event
rows = []
for r in ev.itertuples():
    cand = clean[(clean.dt.dayofweek == r.date.dayofweek) & (clean != r.date)]
    cand = cand[(cand - r.date).abs() <= pd.Timedelta(weeks=8)]
    comp = list(cand.iloc[(cand - r.date).abs().argsort()[:4]])
    if len(comp) < 2:
        continue
    sb, eb = int(r.start_min // BIN), int(r.end_min // BIN)
    w = WIN // BIN
    row = {"event_id": r.event_id, "did_pre_s": did(r.date, comp, r.group, sb - w, sb),
           "did_post_s": did(r.date, comp, r.group, eb, eb + w), "n_comp_days": len(comp)}
    if r.group == "Stadium district":   # the same POST effect, one stadium station at a time
        row["did_post_c09_s"] = did(r.date, comp, r.group, eb, eb + w, treated=["C09"])   # Int'l Dist/Chinatown
        row["did_post_c13_s"] = did(r.date, comp, r.group, eb, eb + w, treated=["C13"])   # Stadium
    rows.append(row)

ev = ev.merge(pd.DataFrame(rows), on="event_id")
ev["noticeable"] = (ev.did_post_s >= NOTICE).astype(int)
ev = ev.sort_values("start_local")
save_table(ev.drop(columns=["lo", "hi"]).round(2), "event_effects")
print(f"   events with a usable estimate: {ev.did_post_s.notna().sum()}")
