"""Feed registry and paths for the gtfsrt.io archive of Sound Transit's real-time feeds."""
import base64
import json
import pathlib
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
STAGING = ROOT / "staging"
LOGS = ROOT / "logs"

INVENTORY_URL = "https://storage.googleapis.com/parquet.gtfsrt.io/inventory.json"
PARQUET_URL = "http://parquet.gtfsrt.io/{feed_type}/date={date}/base64url={b64}/data.parquet"

# agency key -> feed_type -> source feed URL (as archived by gtfsrt.io)
FEEDS = {
    "st": {  # Sound Transit (Link light rail; the feed also carries ST Express), via OneBusAway Puget Sound
        "trip_updates": "https://api.pugetsound.onebusaway.org/api/gtfs_realtime/trip-updates-for-agency/40.pb",
        "vehicle_positions": "https://api.pugetsound.onebusaway.org/api/gtfs_realtime/vehicle-positions-for-agency/40.pb",
        "service_alerts": "https://api.pugetsound.onebusaway.org/api/gtfs_realtime/alerts-for-agency/40.pb",
    },
}

STATIC_GTFS = {
    "st": "https://gtfs.sound.obaweb.org/prod/40_gtfs.zip",       # Link light rail stations and schedules
}


def b64url(feed_url: str) -> str:
    return base64.urlsafe_b64encode(feed_url.encode()).decode().rstrip("=")


def parquet_url(agency: str, feed_type: str, date: str) -> str:
    return PARQUET_URL.format(feed_type=feed_type, date=date, b64=b64url(FEEDS[agency][feed_type]))


def load_inventory() -> dict:
    """Return {(agency, feed_type): (date_min, date_max)} from the live inventory."""
    with urllib.request.urlopen(INVENTORY_URL, timeout=60) as r:
        inv = json.load(r)
    by_url = {e["url"]: e for e in inv}
    out = {}
    for agency, feeds in FEEDS.items():
        for feed_type, url in feeds.items():
            e = by_url.get(url)
            if e:
                out[(agency, feed_type)] = (e["date_min"], e["date_max"])
    return out
