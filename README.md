# Stadium crowds and Seattle's Link light rail

Do big events slow down Seattle's light rail, and by how much? I collected ten months of Sound Transit train GPS data,
matched it to every event at Seattle's stadiums, and used regression to answer two questions:

1. **After a Seahawks game, when should you head home, and how long does the slowdown last?**
2. **How big does a crowd have to be before the trains slow down, and does the stadium matter?**

**How "slower" is measured:** Sound Transit doesn't publish how full its trains are, so I use **dwell time**, the
seconds a train sits at the platform. When a crowd boards, the doors stay open longer.

---

## 1. Getting the data

| Source | What I took | Script |
|---|---|---|
| Sound Transit GTFS-Realtime, via the [gtfsrt.io](https://gtfsrt.io/) archive | GPS position of every Link train every ~20–25 s, Feb 13 – Dec 2, 2026 (293 days) | `src/pull_gtfsrt.py`, `src/consolidate.py` |
| Sound Transit static GTFS | Station names and locations | `src/pull_static_gtfs.py` |
| ESPN API | Every game at Lumen Field, T-Mobile Park, Husky Stadium and Climate Pledge Arena: start, actual end, attendance | `src/pull_events_sports.py` |
| Venue websites | Concerts and shows at the same venues | `src/pull_events_venues.py` |
| Hand-checked attendance | Official crowd counts with a source link for each (`data/events/attendance_overrides.csv`) | applied in `src/build_events.py` |

Turning GPS into train stops (`src/build_link_passages.py`): consecutive GPS pings within **150 m of a station** are one
train stop. Dwell time = last ping − first ping in that zone.

## 2. The relational database (DuckDB)

Every table is a Parquet file, and the tables are joined with SQL in DuckDB (`src/build_analysis_tables.py`).

![Database schema](results/figures/db_schema.png)

| Table | One row = | Rows | Key | Joins to |
|---|---|---|---|---|
| `link_passages` | one train at one station | 3,582,608 | (trip_id, station_id, arrival) | station_id → stations |
| `all_events` | one event | 294 | `event_id` | venue → stations near it |
| `link_visits` / `link_headways` | one train stop at one of the 8 stations studied | 847,691 / 844,163 | (service_date, station_id, trip_id) | service_date → `day_calendar`, `games`, `benchmark_days` |
| `games` | one Seahawks home game | 6 | `game_id` | `game_id` = `all_events.event_id` |
| `day_calendar` | one day | 293 | `service_date` | holidays, rail disruptions, events that day |
| `benchmark_days` | one game ↔ one matched normal day | 20 | (`game_id`, `bench_date`) | `game_id` → `games`; `bench_date` → `day_calendar` |

**Stations.** Stadium stations: **Int'l Dist/Chinatown (C09)** and **Stadium (C13)**. Far stations used for comparison:
**Northgate (N11), Capitol Hill (N03), Mount Baker (C23), Tukwila (C35)**.

**Matched normal days.** For each game: the same weekday, within ±8 weeks, with no stadium event, no holiday and no
rail disruption. The nearest 4 are used.

## 3. The analysis

Both questions use **difference-in-differences**:

```
extra delay = (stadium stations: event day − normal days) − (far stations: event day − normal days)
```

The first difference removes normal daily patterns. The second removes anything that slowed the whole line that day.
What's left is the event's effect.

### Question 1: when to head home after a Seahawks game

`analysis/02_when_to_head_home.py`: an OLS event-study regression on **7,968 train stops** (6 games + 11 normal days).

| Variable | Type | Meaning |
|---|---|---|
| `dwell_s` | **outcome** | seconds the train sat at the platform |
| `did_w` (12 flags) | **answer** | 1 if stadium station × game day × 15-min window *w* (from −60 to +120 min vs the final whistle) |
| `game_w`, `stad_w` | controls | game-day change at far stations; usual stadium-vs-far gap, per window |
| window, station × direction, game | controls | time of day, station differences, game-to-game differences |

Standard errors are clustered by day.

![Question 1](results/figures/q1a_did_model.png)

**Answer:** trains start slowing 45 min before the final whistle. They peak at **+54 s per stop** 30–45 min after the
whistle, drop below noticeable (20 s) by +75 min, and are back to normal by **+90 min**. 9 of 12 windows are
significant (p < 0.05). **Leave right away, or wait about 90 minutes.**

**Accuracy:** R² 0.42 on single train stops (they're noisy). 80/20 test R² 0.45. Across 200 random splits, median test
R² 0.42. Dropping any one game barely moves the curve.

### Question 2: crowd size and stadium

Two steps:
1. `analysis/01_event_effects.py` computes one difference-in-differences per event (203 events): extra seconds per stop
   in the 90 min after the event ends.
2. `analysis/03_crowd_and_stadium.py` runs an OLS regression (HC3 robust SEs) on the **64 events** at Lumen Field and
   T-Mobile Park with an official crowd count and no overlapping event.

| Variable | Type | Meaning |
|---|---|---|
| `did_post_s` | **outcome** | the event's extra seconds per train stop (step 1) |
| `log2_crowd` | predictor | log₂ of attendance, so the coefficient = effect of **doubling** the crowd |
| `stadium` | predictor | T-Mobile Park vs Lumen Field |
| `evening`, `weekend` | controls | started at 4 pm or later; Saturday/Sunday |

![Question 2](results/figures/q2a_crowd_model.png)

**Answer:**
- Each **doubling of the crowd adds ~13 s per stop** (p < 0.001).
- Evening events add ~9 s. Weekends make no clear difference.
- At the same crowd, **T-Mobile Park adds ~11 s more than Lumen Field** (p < 0.001).
- A noticeable slowdown starts at about **16,000 fans at T-Mobile Park** and **30,000 at Lumen Field**.

**Why the stadium, not the sport.** All baseball is at T-Mobile Park and all football and soccer at Lumen Field, so the
two can't be separated. The station split points to the stadium:
- **T-Mobile Park's crowd piles into Stadium station** (+63 s vs +17 s at Int'l Dist). It's the closest station
  (~6 min walk vs ~14), and only the 1 Line stops there.
- **Lumen Field's crowd splits evenly** between the two stations (~7–9 min walk to each).
- Comparing football with soccer at the same stadium shows no significant difference (p = 0.22).

![Station breakdown](results/figures/q2c_station_breakdown.png)

**Accuracy:** R² 0.72 (adjusted 0.70). Leave-one-event-out R² 0.67, average error 6.3 s. 80/20 test R² 0.74. Across
500 random splits, median test R² 0.63. Noticeable-or-not is called right 84% of the time, vs 77% by always guessing.

---

## Verify it yourself

Every number above is printed in `results/tables/q1_model_summary.txt` and `results/tables/q2_model_summary.txt`.

```bash
pip install -r requirements.txt

# 1. data (the full archive takes several hours; samples of every table are in data/)
python src/pull_gtfsrt.py --download
python src/consolidate.py
python src/pull_static_gtfs.py
python src/build_link_passages.py
python src/pull_events_sports.py
python src/pull_events_venues.py
python src/build_events.py
python src/build_analysis_tables.py

# 2. analysis -> results/figures, results/tables
python analysis/run_all.py
```

```
src/        data collection and the DuckDB tables
analysis/   01 per-event effects · 02 Question 1 · 03 Question 2 · 04 schema diagram
results/    figures/ and tables/ (model summaries, coefficients, predictions)
data/       event lists, attendance sources, and samples of each table (full data ~1.5 GB, not in git)
```

## Limitations

- Dwell time stands in for crowding. There are no rider counts, and platform waits aren't measured.
- Question 1 rests on 6 games. Question 2 has 64 events, but only 14 at Lumen Field.
- Stadium and sport can't be fully separated (see above).
- Crowds above ~69,000 (e.g. World Cup matches) are outside the data.

*Real-time data: Sound Transit via the gtfsrt.io archive (Jarvus Innovations).*
