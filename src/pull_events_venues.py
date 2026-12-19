"""Scrape non-sports events (concerts, shows, festivals) at Seattle's big venues from venue websites.

Sources (all public, fetched politely ~1 request/second):
  * Lumen Field (incl. Event Center / WAMU Theater): event pages listed in lumenfield.com/sitemap.xml
  * Climate Pledge Arena: its site blocks automated requests, so we use the Internet Archive's
    copies of its event pages (Wayback Machine) plus archived copies of its events RSS feed
  * T-Mobile Park: the Mariners' concerts page (live + Wayback copies)

    python src/pull_events_venues.py
Output: data/events/venue_events.parquet and .csv
"""
import datetime as dt
import html
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from email.utils import parsedate_to_datetime

sys.path.insert(0, os.path.dirname(__file__))
from feeds import DATA  # noqa: E402

UA = {"User-Agent": "seattle-transit-events-research (student project)"}
START, END = dt.date(2026, 2, 1), dt.date.today()
PT = dt.timezone(dt.timedelta(hours=-8))  # only used to label naive times; stored as local naive

VENUE_INFO = {  # sub-venue -> (parent venue, lat, lon, approx capacity for crowd-size proxy)
    "Lumen Field": ("Lumen Field", 47.5952, -122.3316, 68000),
    "Lumen Field Event Center": ("Lumen Field", 47.5935, -122.3320, 7000),
    "WAMU Theater": ("Lumen Field", 47.5935, -122.3320, 7000),
    "Climate Pledge Arena": ("Climate Pledge Arena", 47.6221, -122.3540, 17340),
    "T-Mobile Park": ("T-Mobile Park", 47.5914, -122.3325, 47000),
}
MONTHS = "January|February|March|April|May|June|July|August|September|October|November|December"


def fetch(url, tries=4):
    for i in range(tries):
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=90) as r:
                body = r.read().decode("utf-8", "replace")
            time.sleep(1.0)
            return body
        except urllib.error.HTTPError as e:
            if e.code in (403, 404, 410):
                return None
            time.sleep(5 * (i + 1))
        except Exception:  # noqa: BLE001
            time.sleep(5 * (i + 1))
    return None


def page_lines(s):
    s = re.sub(r"<script.*?</script>|<style.*?</style>", "", s, flags=re.S)
    s = html.unescape(re.sub(r"<[^>]+>", "\n", s))
    return [l.strip() for l in s.splitlines() if l.strip()]


def title_of(s, strip):
    m = re.search(r"<title>(.*?)</title>", s, re.S)
    t = html.unescape(m.group(1)).strip() if m else ""
    for x in strip:
        t = t.replace(x, "")
    return re.sub(r"\s+", " ", t).strip(" -|–")


def row(source, sub_venue, name, start_local, url, doors_local=None, category=None, multi_day=False):
    parent, lat, lon, cap = VENUE_INFO[sub_venue]
    end = (dt.datetime.combine(start_local.date(), dt.time(23, 0)) if multi_day
           else start_local + dt.timedelta(hours=3, minutes=30))
    return {
        "event_id": f"{source}:{re.sub(r'[^a-z0-9]+', '-', name.lower())[:60]}:{start_local:%Y%m%d%H%M}",
        "source": source, "venue": parent, "sub_venue": sub_venue, "name": name,
        "category": category, "date": start_local.date(), "start_local": start_local,
        "doors_local": doors_local, "end_local_est": end,
        "end_time_source": "multi_day_assume_23h" if multi_day else "start_plus_3h30_estimate",
        "capacity_proxy": cap, "venue_lat": lat, "venue_lon": lon, "url": url,
    }


# ------------------------------------------------------------------------------------------ Lumen
def lumen():
    sm = fetch("https://www.lumenfield.com/sitemap.xml") or ""
    urls = sorted({u for u in re.findall(r"<loc>([^<]+)</loc>", sm)
                   if re.search(r"lumenfield\.com/(events|multi-day-events)/", u)})
    print(f"Lumen Field: {len(urls)} event pages in sitemap")
    out = []
    for i, u in enumerate(urls, 1):
        s = fetch(u)
        if not s:
            continue
        L = page_lines(s)
        stamps = []
        for l in L:  # e.g. "Aug 01, 2026 5:30 PM"
            m = re.fullmatch(r"([A-Z][a-z]{2}) (\d{2}), (\d{4}) (\d{1,2}:\d{2} [AP]M)", l)
            if m:
                stamps.append(dt.datetime.strptime(l, "%b %d, %Y %I:%M %p"))
        if not stamps:
            continue
        sub = "Lumen Field"
        for j, l in enumerate(L):  # venue line follows the long date, e.g. "August 1, 2026" / "WAMU Theater"
            if re.fullmatch(rf"({MONTHS}) \d{{1,2}}, \d{{4}}", l) and j + 1 < len(L):
                cand = L[j + 1]
                if cand in VENUE_INFO:
                    sub = cand
                break
        doors = None
        for j, l in enumerate(L):
            if l.startswith("Doors") and j + 1 < len(L) and re.fullmatch(r"\d{1,2}:\d{2} [AP]M", L[j + 1]):
                doors = L[j + 1]
                break
        name = title_of(s, ["| Lumen Field", "– LumenField.com", "- LumenField.com", "Lumen Field"]) or u.rsplit("/", 1)[-1]
        multi = "/multi-day-events/" in u
        for st in sorted(set(stamps)):
            if START <= st.date() <= END:
                d_local = dt.datetime.combine(st.date(), dt.datetime.strptime(doors, "%I:%M %p").time()) if doors else None
                out.append(row("lumenfield.com", sub, name, st, u, d_local, None, multi))
        if i % 25 == 0:
            print(f"  {i}/{len(urls)} pages, {len(out)} events in window")
    return out


# ------------------------------------------------------------------------------- Climate Pledge
def cdx(params):
    s = fetch("https://web.archive.org/cdx/search/cdx?" + params)
    try:
        return json.loads(s)[1:] if s else []
    except json.JSONDecodeError:
        return []


def climate_pledge():
    out = []
    # (a) archived event pages. The site's newer page template (larger captures, ~60-70KB) dropped
    # the machine-readable startDate, but the older/smaller captures (~40KB) still have it, so try
    # up to 4 captures per page, smallest first.
    caps = cdx("url=climatepledgearena.com/event/*&from=2025&output=json&fl=original,timestamp,length&filter=statuscode:200")
    by_slug = {}
    for orig, ts, length in caps:
        m = re.search(r"climatepledgearena\.com/event/([^/?#]+)/?", orig)
        if m:
            by_slug.setdefault(m.group(1), []).append((int(length) if length.isdigit() else 10**9, ts))
    print(f"Climate Pledge Arena: {len(by_slug)} archived event pages")
    for i, (slug, versions) in enumerate(sorted(by_slug.items()), 1):
        m = s = None
        for _, ts in sorted(set(versions))[:4]:
            s = fetch(f"https://web.archive.org/web/{ts}id_/https://climatepledgearena.com/event/{slug}/")
            m = re.search(r'"startDate"\s*:\s*"([^"]+)"', s or "")
            if m:
                break
        if not m:
            continue
        try:
            st = dt.datetime.fromisoformat(m.group(1)).replace(tzinfo=None)  # already Pacific local
        except ValueError:
            continue
        if not (START <= st.date() <= END):
            continue
        cats = sorted(set(re.findall(r"tribe_events_cat-([a-z0-9-]+)", s)))
        name = title_of(s, ["| Climate Pledge Arena", "- Climate Pledge Arena", "Climate Pledge Arena"]) or slug
        out.append(row("climatepledgearena.com (Wayback)", "Climate Pledge Arena", name, st,
                       f"https://climatepledgearena.com/event/{slug}/", None, ",".join(cats) or None))
        if i % 25 == 0:
            print(f"  {i}/{len(by_slug)} pages, {len(out)} events in window", flush=True)
    # (b) archived RSS feeds (title + start time in UTC)
    for orig, ts in cdx("url=climatepledgearena.com/events/feed/&from=2025&output=json&fl=original,timestamp&filter=statuscode:200"):
        s = fetch(f"https://web.archive.org/web/{ts}id_/https://climatepledgearena.com/events/feed/") or ""
        for it in re.findall(r"<item>(.*?)</item>", s, re.S):
            t, d = re.search(r"<title>(.*?)</title>", it, re.S), re.search(r"<pubDate>(.*?)</pubDate>", it)
            if not (t and d):
                continue
            utc = parsedate_to_datetime(d.group(1))
            local = (utc - dt.timedelta(hours=7 if 3 <= utc.month <= 10 else 8)).replace(tzinfo=None)
            if START <= local.date() <= END:
                out.append(row("climatepledgearena.com feed (Wayback)", "Climate Pledge Arena",
                               html.unescape(t.group(1)).strip(), local, None))
    return out


# --------------------------------------------------------------------------------- T-Mobile Park
def tmobile():
    out = []
    pages = [fetch("https://www.mlb.com/mariners/tickets/concerts")]
    for orig, ts in cdx("url=mlb.com/mariners/tickets/concerts&from=2025&output=json&fl=original,timestamp&filter=statuscode:200&collapse=timestamp:6"):
        pages.append(fetch(f"https://web.archive.org/web/{ts}id_/{orig}"))
    seen = set()
    for s in filter(None, pages):
        L = page_lines(s)
        for j, l in enumerate(L):
            m = re.fullmatch(r"(.{2,80}?) at T-Mobile Park", l)
            if not m or m.group(1).lower() in ("concerts", "concert tickets"):
                continue
            blurb = " ".join(L[j + 1:j + 3])
            dm = re.search(rf"({MONTHS}) (\d{{1,2}})(?:, (\d{{4}}))?", blurb)
            if not dm:
                continue
            year = int(dm.group(3) or 2026)
            d = dt.datetime.strptime(f"{dm.group(1)} {dm.group(2)} {year}", "%B %d %Y")
            key = (m.group(1), d.date())
            if key in seen or not (START <= d.date() <= END):
                continue
            seen.add(key)
            st = d.replace(hour=19)  # page gives no time; assume 7pm show
            r = row("mlb.com/mariners", "T-Mobile Park", m.group(1), st, "https://www.mlb.com/mariners/tickets/concerts")
            r["end_time_source"] = "assumed_7pm_start_plus_3h30"
            out.append(r)
    print(f"T-Mobile Park: {len(out)} concerts")
    return out


def main():
    import pandas as pd
    only = sys.argv[1] if len(sys.argv) > 1 else None  # "cpa" re-scrapes only Climate Pledge Arena
    existing = DATA / "events" / "venue_events.parquet"
    if only == "cpa" and existing.exists():
        keep = pd.read_parquet(existing)
        keep = keep[keep["venue"] != "Climate Pledge Arena"].drop(columns=["is_pro_sports"], errors="ignore")
        df = pd.concat([keep, pd.DataFrame(climate_pledge())], ignore_index=True)
    else:
        df = pd.DataFrame(tmobile() + lumen() + climate_pledge())
    if df.empty:
        sys.exit("no events found")
    # Same show from page + feed: keep one per (venue, name-ish, start time)
    df["_k"] = df["sub_venue"] + "|" + df["start_local"].astype(str)
    df = df.sort_values("source").drop_duplicates("_k").drop(columns="_k")
    # Flag pro sports already covered by sports_events (Kraken/Storm games appear on the arena site)
    df["is_pro_sports"] = df["name"].str.contains(r"Kraken|Storm vs|Seattle Storm|Sounders|Reign|Seahawks|Mariners",
                                                  case=False, regex=True)
    df = df.sort_values("start_local")
    out = DATA / "events"
    out.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out / "venue_events.parquet", index=False)
    df.to_csv(out / "venue_events.csv", index=False)
    print(f"\n{len(df)} events saved ({(~df.is_pro_sports).sum()} non-sports)")
    print(df[~df.is_pro_sports].groupby("sub_venue").size().to_string())


if __name__ == "__main__":
    main()
