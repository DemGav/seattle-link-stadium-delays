"""Combine sports_events + venue_events into one clean events table for the analysis.

Cleanups:
  * drop games scraped from venue sites that duplicate ESPN sports rows (Kraken, Storm, Sounders,
    Reign, Seahawks, Mariners, FIFA World Cup)
  * classify remaining venue events: sports (PWHL, USWNT, college, Supercross), show (WWE,
    Globetrotters, comedy...), concert (default), or low-crowd (hiring fairs etc.)
  * flag cancelled/postponed events
  * crowd_size = real attendance where known, otherwise venue capacity (crowd_source says which)

    python src/build_events.py
Output: data/events/all_events.parquet and .csv
"""
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from feeds import DATA  # noqa: E402

EV = DATA / "events"

DUP_OF_ESPN = r"Kraken|Seattle Storm|Storm vs|Sounders|Reign FC|Seattle Reign|Seahawks|Mariners|FIFA WORLD CUP|World Cup"
SPORTS = r"Torrent|PWHL|USWNT|USMNT|Redhawks|Huskies|Basketball|Supercross|Monster Jam|vs\.? .*(?:FC|SC|United)"
SHOW = r"WWE|AEW|Globetrotters|Stars on Ice|Disney on Ice|Cirque|Jo Koy|Comedy|Tom Segura|Nate Bargatze|Mel Robbins|Dancing with the Stars|DWTS|Monster Truck|PBR|Bull Riding"
LOW_CROWD = r"Hiring Fair|Job Fair|Career Fair|Graduation|Commencement|Tour of the Arena|Open House|Blood Drive"
CANCELLED = r"\bCANCEL+ED\b|\bPOSTPONED\b"


def apply_overrides(ev):
    """Hand-curated fixes from data/events/attendance_overrides.csv (every row has a source URL):
      set_attendance - replace a capacity guess with a real count (crowd_source says how reliable it is)
      add_copy_of    - add an event the scrapers missed (copy of another row, shifted by shift_days)
      exclude        - event is not real for 2026 (e.g. a 2027 show given the wrong year); kept but flagged,
                       and treated like a cancelled event downstream
      note_only      - no count found; only the attendance_source label changes"""
    path = EV / "attendance_overrides.csv"
    if not path.exists():
        return ev
    o = pd.read_csv(path)
    missing = set(o.loc[o.action != "add_copy_of", "event_id"]) - set(ev.event_id)
    if missing:
        sys.exit(f"attendance_overrides.csv: unknown event_id(s) {sorted(missing)}")
    ev = ev.set_index("event_id")
    for r in o.itertuples():
        if r.action == "add_copy_of":
            row = ev.loc[r.copy_from].copy()
            shift = pd.Timedelta(days=int(r.shift_days))
            row["start_local"] += shift
            row["end_local"] += shift
            row["source"] = "attendance_overrides.csv"
            ev.loc[r.event_id] = row
        if r.action in ("set_attendance", "add_copy_of"):
            ev.loc[r.event_id, ["crowd_size", "crowd_source", "attendance_source", "attendance_url"]] = [
                float(r.crowd_size), r.crowd_source, r.attendance_source, r.source_url]
        elif r.action == "exclude":
            ev.loc[r.event_id, ["excluded_reason", "attendance_url"]] = [r.note, r.source_url]
        elif r.action == "note_only":
            ev.loc[r.event_id, "attendance_source"] = f"{r.attendance_source}: {r.note}"
    print(f"applied {len(o)} attendance overrides ({o.action.value_counts().to_dict()})")
    return ev.reset_index()


def main():
    s = pd.read_parquet(EV / "sports_events.parquet")
    sports = pd.DataFrame({
        "event_id": "espn:" + s["event_id"].astype(str),
        "source": "ESPN",
        "event_type": "sports",
        "category": s["category"],
        "name": s["name"],
        "venue": s["venue"], "sub_venue": s["venue"],
        "venue_lat": s["venue_lat"], "venue_lon": s["venue_lon"],
        "start_local": s["actual_start_utc"].dt.tz_convert("America/Los_Angeles").dt.tz_localize(None),
        "end_local": s["actual_end_utc"].dt.tz_convert("America/Los_Angeles").dt.tz_localize(None),
        "end_time_source": s["end_time_source"],
        "crowd_size": s["attendance"],
        "crowd_source": s["attendance"].notna().map({True: "reported_attendance", False: None}),
    })

    v = pd.read_parquet(EV / "venue_events.parquet")
    v = v[~v["name"].str.contains(DUP_OF_ESPN, case=False, regex=True)].copy()
    v["event_type"] = "concert"
    v.loc[v["name"].str.contains(SHOW, case=False, regex=True), "event_type"] = "show"
    v.loc[v["name"].str.contains(SPORTS, case=False, regex=True), "event_type"] = "sports"
    v.loc[v["name"].str.contains(LOW_CROWD, case=False, regex=True), "event_type"] = "low_crowd"
    # Some archived pages give a date but no time (start shows as 00:00): assume a 7pm start
    v["start_local"] = pd.to_datetime(v["start_local"])
    v["end_local_est"] = pd.to_datetime(v["end_local_est"])
    no_time = v["start_local"].dt.hour.eq(0) & v["start_local"].dt.minute.eq(0)
    v.loc[no_time, "start_local"] = v.loc[no_time, "start_local"] + pd.Timedelta(hours=19)
    v.loc[no_time, "end_local_est"] = v.loc[no_time, "start_local"] + pd.Timedelta(hours=3, minutes=30)
    v.loc[no_time, "end_time_source"] = "assumed_7pm_start_plus_3h30"
    venue = pd.DataFrame({
        "event_id": v["event_id"], "source": v["source"], "event_type": v["event_type"],
        "category": v["event_type"].map({"concert": "Concert", "show": "Show", "sports": "Other sports",
                                          "low_crowd": "Low-crowd event"}),
        "name": v["name"], "venue": v["venue"], "sub_venue": v["sub_venue"],
        "venue_lat": v["venue_lat"], "venue_lon": v["venue_lon"],
        "start_local": pd.to_datetime(v["start_local"]), "end_local": pd.to_datetime(v["end_local_est"]),
        "end_time_source": v["end_time_source"],
        "crowd_size": v["capacity_proxy"].astype(float), "crowd_source": "venue_capacity_proxy",
    })

    ev = pd.concat([sports, venue], ignore_index=True)
    # Sounders/Seahawks etc. missing attendance: fall back to venue capacity so crowd_size is never empty
    cap = {"Lumen Field": 68000, "T-Mobile Park": 47000, "Climate Pledge Arena": 17151, "Husky Stadium": 70000}
    miss = ev["crowd_size"].isna()
    ev.loc[miss, "crowd_size"] = ev.loc[miss, "sub_venue"].map(cap)
    ev.loc[miss, "crowd_source"] = "venue_capacity_proxy"
    ev["attendance_source"] = ev["crowd_source"].map({"reported_attendance": "ESPN", "venue_capacity_proxy": "Venue capacity"})
    ev["attendance_url"] = None
    ev["excluded_reason"] = None
    ev = apply_overrides(ev)

    ev["cancelled"] = ev["name"].str.contains(CANCELLED, case=False, regex=True) | ev["excluded_reason"].notna()
    ev["date"] = ev["start_local"].dt.date
    ev["duration_h"] = ((ev["end_local"] - ev["start_local"]).dt.total_seconds() / 3600).round(2)
    ev = ev.sort_values("start_local").reset_index(drop=True)

    ev.to_parquet(EV / "all_events.parquet", index=False)
    ev.to_csv(EV / "all_events.csv", index=False)

    use = ev[~ev["cancelled"] & (ev["event_type"] != "low_crowd")]
    print(f"{len(ev)} events total; {len(use)} usable (excl. {ev['cancelled'].sum()} cancelled, "
          f"{(ev['event_type'] == 'low_crowd').sum()} low-crowd)\n")
    print(use.groupby(["event_type", "category"]).size().to_string(), "\n")
    print(use.groupby("sub_venue").size().to_string(), "\n")
    print("events per month:\n", use.groupby(use["start_local"].dt.to_period("M")).size().to_string())
    print("\nreclassified venue-site rows (check):")
    print(venue[venue.event_type != "concert"][["start_local", "sub_venue", "event_type", "name"]].to_string(index=False))


if __name__ == "__main__":
    main()
