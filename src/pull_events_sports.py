"""Collect Seattle stadium/arena sports events (home games) from ESPN's public JSON endpoints.

For every completed game at Lumen Field, T-Mobile Park, Climate Pledge Arena or Husky Stadium we
record scheduled start, attendance, and the ACTUAL start/end taken from play-by-play wall-clock
timestamps (falls back to a typical game length when play-by-play has no wall clock).

    python src/pull_events_sports.py
Output: data/events/sports_events.parquet and .csv
"""
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.request

import duckdb

sys.path.insert(0, os.path.dirname(__file__))
from feeds import DATA  # noqa: E402

BASE = "https://site.api.espn.com/apis/site/v2/sports"
WINDOW = ("2026-02-01", dt.date.today().isoformat())  # covers the Sound Transit archive (Feb 13 onward)

VENUES = {  # canonical name -> (lat, lon)
    "Lumen Field": (47.5952, -122.3316),
    "T-Mobile Park": (47.5914, -122.3325),
    "Climate Pledge Arena": (47.6221, -122.3540),
    "Husky Stadium": (47.6503, -122.3016),
}
ALIASES = {"Seattle Stadium": "Lumen Field", "Alaska Airlines Field at Husky Stadium": "Husky Stadium"}

# (league path, team id, ESPN seasons, label)
TEAMS = [
    ("football/nfl", "sea", [2026], "Seahawks"),
    ("baseball/mlb", "sea", [2026], "Mariners"),
    ("hockey/nhl", "124292", [2026, 2027], "Kraken"),          # 2025-26 and 2026-27 seasons
    ("football/college-football", "264", [2026], "UW Huskies football"),
    ("soccer/usa.1", "9726", [2026], "Sounders"),
    ("soccer/usa.nwsl", "15363", [2026], "Reign"),
    ("basketball/wnba", "14", [2026], "Storm"),
]
SEASON_TYPES = [2, 3]  # regular season, postseason

# Fallback durations (minutes) when there is no wall clock in play-by-play.
TYPICAL_MIN = {"football/nfl": 190, "football/college-football": 210, "baseball/mlb": 160,
               "hockey/nhl": 155, "soccer/usa.1": 115, "soccer/usa.nwsl": 115,
               "basketball/wnba": 120, "soccer/fifa.world": 120}


def get(url):
    for attempt in range(4):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "seattle-transit-events-research"})
            with urllib.request.urlopen(req, timeout=30) as r:
                out = json.loads(r.read().decode("utf-8"))
            time.sleep(0.7)
            return out
        except Exception as e:  # noqa: BLE001
            if attempt == 3:
                print(f"  FAILED {url}: {e}")
                return None
            time.sleep(3 * (attempt + 1))


def canonical_venue(comp):
    v = comp.get("venue") or {}
    name = ALIASES.get(v.get("fullName"), v.get("fullName"))
    city = (v.get("address") or {}).get("city")
    if name in VENUES:
        return name
    if city == "Seattle":
        print(f"  note: unmapped Seattle venue {v.get('fullName')!r}")
    return None


def wallclock_bounds(league, event_id):
    s = get(f"{BASE}/{league}/summary?event={event_id}")
    if not s:
        return None, None, None
    att = (s.get("gameInfo") or {}).get("attendance")
    wc = re.findall(r'"wallclock": "([^"]+)"', json.dumps(s))
    if len(wc) >= 10:
        return min(wc), max(wc), att
    return None, None, att


def collect_events():
    """Yield (league, label, event) for candidate home games."""
    for league, team, seasons, label in TEAMS:
        for season in seasons:
            # ESPN soccer schedules reject the seasontype filter and return all competitions at once
            for st in ([None] if league.startswith("soccer/") else SEASON_TYPES):
                q = f"season={season}" + (f"&seasontype={st}" if st else "")
                j = get(f"{BASE}/{league}/teams/{team}/schedule?{q}")
                for e in (j or {}).get("events", []):
                    yield league, label, e
    # FIFA World Cup 2026 matches in Seattle (scoreboard only accepts one date per request)
    d = dt.date(2026, 6, 11)
    while d <= dt.date(2026, 7, 19):
        j = get(f"{BASE}/soccer/fifa.world/scoreboard?dates={d:%Y%m%d}")
        for e in (j or {}).get("events", []):
            yield "soccer/fifa.world", "FIFA World Cup", e
        d += dt.timedelta(days=1)


def main():
    rows, seen = [], set()
    for league, label, e in collect_events():
        comp = e["competitions"][0]
        venue = canonical_venue(comp)
        date = e["date"][:10]
        if not venue or e["id"] in seen or not (WINDOW[0] <= date <= WINDOW[1]):
            continue
        if not comp.get("status", {}).get("type", {}).get("completed"):
            continue
        seen.add(e["id"])
        start_sched = dt.datetime.fromisoformat(e["date"].replace("Z", "+00:00"))
        a_start, a_end, att = wallclock_bounds(league, e["id"])
        if a_end:
            actual_start = dt.datetime.fromisoformat(a_start.replace("Z", "+00:00"))
            actual_end = dt.datetime.fromisoformat(a_end.replace("Z", "+00:00"))
            src = "play_by_play_wallclock"
        else:
            actual_start = start_sched
            actual_end = start_sched + dt.timedelta(minutes=TYPICAL_MIN[league])
            src = "typical_duration_estimate"
        teams = {c["homeAway"]: c["team"]["displayName"] for c in comp["competitors"]}
        rows.append({
            "event_id": e["id"], "event_type": "sports", "category": label, "league": league,
            "name": e.get("name"), "home_team": teams.get("home"), "away_team": teams.get("away"),
            "venue": venue, "venue_lat": VENUES[venue][0], "venue_lon": VENUES[venue][1],
            "scheduled_start_utc": start_sched, "actual_start_utc": actual_start,
            "actual_end_utc": actual_end, "end_time_source": src,
            "attendance": att or comp.get("attendance") or None,
            "season_type": (e.get("seasonType") or {}).get("name"),
        })
        print(f"  {date} {label:20} {venue:22} att={rows[-1]['attendance']} end={src}")

    out = DATA / "events"
    out.mkdir(parents=True, exist_ok=True)
    con = duckdb.connect()
    con.execute("SET TimeZone='UTC'")
    import pandas as pd
    df = pd.DataFrame(rows).sort_values("scheduled_start_utc")
    con.register("df", df)
    con.execute("""CREATE TABLE ev AS SELECT *,
        (scheduled_start_utc AT TIME ZONE 'America/Los_Angeles') AS scheduled_start_local,
        (actual_end_utc AT TIME ZONE 'America/Los_Angeles') AS actual_end_local FROM df""")
    con.execute(f"COPY ev TO '{(out / 'sports_events.parquet').as_posix()}' (FORMAT parquet)")
    con.execute(f"COPY ev TO '{(out / 'sports_events.csv').as_posix()}' (HEADER)")
    print(f"\n{len(df)} events saved to {out}")
    print(df.groupby(["category", "venue"]).size().to_string())


if __name__ == "__main__":
    main()
