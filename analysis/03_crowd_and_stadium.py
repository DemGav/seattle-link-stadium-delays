"""
03  Question 2: how big does a crowd have to be before the trains slow down, and does the stadium matter?

ONE model: a linear regression (OLS) across events.

  Data   results/tables/event_effects.csv (from 01_event_effects.py): one row = one event
         y = did_post_s, the event's own difference-in-differences: extra seconds per train stop at the
             stadium stations (C09 Int'l Dist/Chinatown, C13 Stadium) in the 90 min after the event ends,
             beyond the change at far stations (N11, N03, C23, C35), vs that event's matched normal days.
         sample: Lumen Field and T-Mobile Park events with an officially reported crowd, no other event in
                 the area at the same time, no World Cup.
  Model  did_post_s ~ log2_crowd + stadium + evening + weekend      (HC3 robust SEs; Lumen Field = reference)

  Why stadium and not sport: every baseball game is at T-Mobile Park and every football/soccer game at Lumen
  Field, so sport and stadium can't be told apart. The per-station split and the same-stadium comparison
  (football vs soccer, both at Lumen Field) point to the stadium: T-Mobile Park's crowd funnels into Stadium
  station, its closest station, which only the 1 Line serves.

  Accuracy  R2 / adj R2, 80/20 train/test split (+ 500 repeated splits), leave-one-event-out
            predicted vs actual, confusion matrix for "noticeable" (>= 20 s), residuals.
"""
import statsmodels.formula.api as smf

from common import *

STADIUMS = ["Lumen Field", "T-Mobile Park"]
ST_COLORS = {"Lumen Field": SECOND, "T-Mobile Park": GAME}
SPORT_MARKERS = {"Baseball": "o", "Football": "s", "Soccer": "^"}
TM = "C(venue, Treatment('Lumen Field'))[T.T-Mobile Park]"
WALK_M_PER_MIN, WALK_DETOUR = 80, 1.3        # ~3 mph; street distance ~1.3x straight line

ev = load_events()
d = ev[(ev.group == "Stadium district") & ev.reported_crowd & ~ev.overlap_same_area].dropna(subset=["did_post_s"]).copy()
d["evening"] = d.evening.astype(int)
d["weekend"] = d.weekend.astype(int)
d["noticeable"] = (d.did_post_s >= NOTICE).astype(int)
FORMULA = "did_post_s ~ log2_crowd + C(venue, Treatment('Lumen Field')) + evening + weekend"
cols = ["event_id", "date", "name", "venue", "type", "crowd_size", "log2_crowd", "evening", "weekend",
        "did_post_s", "did_post_c09_s", "did_post_c13_s"]
save_table(d[cols].sort_values("date").round(2), "q2_model_data")


def fit(x, formula=FORMULA):
    return smf.ols(formula, data=x).fit(cov_type="HC3")


def r2(a, p):
    return 1 - ((a - p) ** 2).sum() / ((a - a.mean()) ** 2).sum()


m = fit(d)
b = m.params
coef = pd.DataFrame({"term": m.params.index, "coef": m.params.values, "ci_low": m.conf_int()[0].values,
                     "ci_high": m.conf_int()[1].values, "p_value": m.pvalues.values})
save_table(coef.round(4), "q2_coefficients")

# tipping point per stadium: crowd where the prediction reaches NOTICE s, at the sample's average evening/weekend mix
avg = {"evening": d.evening.mean(), "weekend": d.weekend.mean()}


def line(xs, stadium):
    return (b["Intercept"] + b["log2_crowd"] * np.log2(xs) + b["evening"] * avg["evening"]
            + b["weekend"] * avg["weekend"] + (b[TM] if stadium == "T-Mobile Park" else 0))


tip = {s: 2 ** ((NOTICE - line(1, s)) / b["log2_crowd"]) for s in STADIUMS}

# ---------------------------------------------------------------- why the stadium: stations, walks, same-stadium check
stops = sql(f"""SELECT stop_id, stop_name, stop_lat::DOUBLE AS lat, stop_lon::DOUBLE AS lon
                FROM '{(DATA / 'static' / 'st' / 'stops.parquet').as_posix()}'
                WHERE location_type = '1' AND stop_id IN ('C09', 'C13')""").set_index("stop_id")
venues = sql(f"""SELECT venue, mode(venue_lat) AS lat, mode(venue_lon) AS lon FROM '{EVENTS}'
                 WHERE venue IN ('Lumen Field', 'T-Mobile Park') GROUP BY venue""").set_index("venue")


def metres(a, b_):
    la1, lo1, la2, lo2 = map(np.radians, [a.lat, a.lon, b_.lat, b_.lon])
    return 6371000 * 2 * np.arcsin(np.sqrt(np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2))


walk = pd.DataFrame([{"stadium": v, "station": stops.loc[s, "stop_name"], "station_id": s,
                      "straight_line_m": round(metres(venues.loc[v], stops.loc[s])),
                      "walk_min": round(metres(venues.loc[v], stops.loc[s]) * WALK_DETOUR / WALK_M_PER_MIN, 1)}
                     for v in STADIUMS for s in ["C09", "C13"]])
save_table(walk, "q2_walk_to_station")

by_station = d.groupby(["venue", "type"]).agg(events=("event_id", "size"), median_crowd=("crowd_size", "median"),
                                              both_stations=("did_post_s", "mean"),
                                              intl_dist_c09=("did_post_c09_s", "mean"),
                                              stadium_c13=("did_post_c13_s", "mean")).round(1).reset_index()
save_table(by_station, "q2_effect_by_station")

lumen = d[d.venue == "Lumen Field"]
m_same = fit(lumen, "did_post_s ~ log2_crowd + C(type) + evening")          # football vs soccer, same stadium
m_crowd = fit(d, "did_post_s ~ log2_crowd + evening + weekend")              # crowd only, for comparison

# ---------------------------------------------------------------- accuracy
# 80/20 train/test split of events (random, seed 42), then 500 different random splits as a cross-check
rng = np.random.default_rng(SEED)


def split_once(seed_rng):
    test_idx = seed_rng.choice(d.index, size=round(0.2 * len(d)), replace=False)
    tr, te = d.drop(test_idx), d.loc[test_idx]
    if te.venue.nunique() > tr.venue.nunique():      # a stadium missing from training -> can't predict it
        return None
    mm = fit(tr)
    return tr, te, mm, mm.predict(te)


tr, te, m80, p80 = split_once(rng)
split = {"n_train": len(tr), "n_test": len(te), "r2_train": m80.rsquared, "r2_test": r2(te.did_post_s, p80),
         "mae_train": (tr.did_post_s - m80.fittedvalues).abs().mean(), "mae_test": (te.did_post_s - p80).abs().mean(),
         "acc_test": ((p80 >= NOTICE) == (te.did_post_s >= NOTICE)).mean()}
rep = []
for _ in range(500):
    s = split_once(rng)
    if s:
        rep.append({"r2_test": r2(s[1].did_post_s, s[3]), "mae_test": (s[1].did_post_s - s[3]).abs().mean()})
rep = pd.DataFrame(rep)

# leave-one-event-out (and the same for the crowd-only model, for comparison)
d["loo_pred"] = [fit(d.drop(i)).predict(d.loc[[i]]).iloc[0] for i in d.index]
loo_crowd = pd.Series([fit(d.drop(i), "did_post_s ~ log2_crowd + evening + weekend").predict(d.loc[[i]]).iloc[0]
                       for i in d.index], index=d.index)
loo_r2 = r2(d.did_post_s, d.loo_pred)
loo_mae = (d.did_post_s - d.loo_pred).abs().mean()
d["loo_notice"] = (d.loo_pred >= NOTICE).astype(int)
cm = pd.crosstab(d.noticeable, d.loo_notice).reindex(index=[0, 1], columns=[0, 1], fill_value=0)
acc = (d.loo_notice == d.noticeable).mean()
base_acc = max(d.noticeable.mean(), 1 - d.noticeable.mean())
save_table(d[cols + ["loo_pred"]].round(2), "q2_leave_one_out_predictions")

ci = m.conf_int()
same_term = [t for t in m_same.params.index if t.startswith("C(type)")][0]
save_text(
    f"Question 2 model: {FORMULA}  (OLS, HC3)\n"
    f"events = {len(d)}  by stadium: {d.venue.value_counts().to_dict()}  by sport: {d.type.value_counts().to_dict()}\n"
    f"crowd range {d.crowd_size.min():,.0f} - {d.crowd_size.max():,.0f}\n"
    f"R2 = {m.rsquared:.3f}, adj R2 = {m.rsquared_adj:.3f}\n"
    f"log2_crowd: {b['log2_crowd']:+.2f} s per doubling (95% CI {ci.loc['log2_crowd', 0]:+.1f} to {ci.loc['log2_crowd', 1]:+.1f}, "
    f"p = {m.pvalues['log2_crowd']:.2g})\n"
    f"T-Mobile Park vs Lumen Field, same crowd: {b[TM]:+.2f} s (95% CI {ci.loc[TM, 0]:+.1f} to {ci.loc[TM, 1]:+.1f}, "
    f"p = {m.pvalues[TM]:.2g})\n"
    f"evening: {b['evening']:+.2f} (p = {m.pvalues['evening']:.3g}); weekend: {b['weekend']:+.2f} (p = {m.pvalues['weekend']:.3f})\n"
    f"tipping point (prediction = {NOTICE} s, average start-time/day mix): "
    + ", ".join(f"{s} {v:,.0f}" for s, v in tip.items()) + "\n"
    f"same stadium (Lumen Field, n = {len(lumen)}): soccer vs football at the same crowd {m_same.params[same_term]:+.1f} s "
    f"(p = {m_same.pvalues[same_term]:.2f})\n"
    f"crowd-only model: adj R2 = {m_crowd.rsquared_adj:.3f}, leave-one-out R2 = {r2(d.did_post_s, loo_crowd):.3f}\n"
    f"80/20 split: train n={split['n_train']} R2={split['r2_train']:.3f} MAE={split['mae_train']:.1f}; "
    f"test n={split['n_test']} R2={split['r2_test']:.3f} MAE={split['mae_test']:.1f}; test noticeable accuracy {split['acc_test']:.3f}\n"
    f"500 random 80/20 splits: test R2 median {rep.r2_test.median():.3f} (middle 80%: {rep.r2_test.quantile(.1):.3f} to "
    f"{rep.r2_test.quantile(.9):.3f}); test MAE median {rep.mae_test.median():.1f}\n"
    f"leave-one-event-out: R2 = {loo_r2:.3f}, MAE = {loo_mae:.1f} s; noticeable accuracy {acc:.3f} vs baseline {base_acc:.3f}\n"
    f"confusion (rows actual not/noticeable, cols predicted) = {cm.values.tolist()}\n"
    f"\nper-station effect (mean extra s per stop, 90 min after the end):\n{by_station.to_string(index=False)}\n"
    f"\nwalk from each stadium to each station:\n{walk.to_string(index=False)}\n"
    f"\n{coef.round(3).to_string()}\n", "q2_model_summary")

# ---------------------------------------------------------------- chart 1: the model
fig, ax = plt.subplots(figsize=(11, 5.6))
adj = d.did_post_s - b["evening"] * (d.evening - avg["evening"]) - b["weekend"] * (d.weekend - avg["weekend"])
ax.axhline(0, color=AXIS, linewidth=1)
ax.axhline(NOTICE, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
ax.text(d.crowd_size.min() * 0.97, NOTICE + 1.2, f"noticeable ({NOTICE} s)", fontsize=9, color=INK2, va="bottom")
pval = lambda v: "p < 0.001" if v < 0.001 else f"p = {v:.3f}"
for stadium in STADIUMS:
    col = ST_COLORS[stadium]
    own = d[d.venue == stadium].crowd_size                 # draw each line only over that stadium's own crowds
    xs = np.geomspace(own.min() * 0.95, own.max() * 1.03, 60)
    eff = "reference" if stadium == "Lumen Field" else f"{b[TM]:+.0f} s vs Lumen Field at the same crowd ({pval(m.pvalues[TM])})"
    ax.plot(xs, line(xs, stadium), color=col, linewidth=2.2, label=f"{stadium} model: {eff}")
    for sport, mk in SPORT_MARKERS.items():
        s = d[(d.venue == stadium) & (d.type == sport)]
        if len(s):
            ax.scatter(s.crowd_size, adj[s.index], s=50, color=col, marker=mk, edgecolor="white", linewidth=1.1,
                       zorder=3, alpha=0.9, label=f"{sport} at {stadium} (n = {len(s)})")
ax.set_xscale("log", base=2)
ticks = [5000, 10000, 20000, 40000, 70000]
ax.set_xticks(ticks, [f"{t // 1000}k" for t in ticks])
ax.set_xlim(d.crowd_size.min() * 0.9, d.crowd_size.max() * 1.15)
ax.legend(loc="upper left", fontsize=9, frameon=True, facecolor="white", edgecolor="white", framealpha=1)
ax.set_xlabel("Reported crowd (log scale: each step to the right = crowd doubles)")
ax.set_ylabel("Extra seconds per train stop after the event\n(did_post_s, adjusted to average start time/day)")
title(fig, f"Each doubling of the crowd adds ~{b['log2_crowd']:.0f} s per train stop; at the same crowd, "
           f"T-Mobile Park adds ~{b[TM]:.0f} s more than Lumen Field",
      f"One linear regression on {len(d)} events: did_post_s ~ log2(crowd) + stadium + evening + weekend. "
      f"Lines = model, dots = events (shape = sport).")
fig.tight_layout()
savefig(fig, "q2a_crowd_model")

# ---------------------------------------------------------------- chart 2: accuracy
fig, axes = plt.subplots(2, 2, figsize=(13, 10))
lim = (min(d.did_post_s.min(), d.loo_pred.min()) - 5, max(d.did_post_s.max(), d.loo_pred.max()) + 5)


def ident(ax):
    ax.plot(lim, lim, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
    ax.axhline(NOTICE, color=AXIS, linewidth=1)
    ax.axvline(NOTICE, color=AXIS, linewidth=1)
    ax.set_xlim(lim)
    ax.set_ylim(lim)
    ax.set_aspect("equal")


ax = axes[0, 0]
ident(ax)
ax.scatter(m80.fittedvalues, tr.did_post_s, s=34, color=NORMAL, edgecolor="white", linewidth=0.8,
           label=f"Train 80% (n = {len(tr)})")
ax.scatter(p80, te.did_post_s, s=60, color=SECOND, edgecolor="white", linewidth=1, marker="s", zorder=3,
           label=f"Test 20% (n = {len(te)}), never seen")
ax.set_xlabel("Predicted extra seconds")
ax.set_ylabel("Actual extra seconds")
ax.legend(loc="upper left", fontsize=8.5)
ax.set_title(f"80/20 split: train R² = {split['r2_train']:.2f}, test R² = {split['r2_test']:.2f} (test MAE {split['mae_test']:.0f} s)\n"
             f"500 random splits: median test R² = {rep.r2_test.median():.2f}", fontsize=10.5)

ax = axes[0, 1]
ident(ax)
for stadium in STADIUMS:
    s = d[d.venue == stadium]
    ax.scatter(s.loo_pred, s.did_post_s, s=40, color=ST_COLORS[stadium], edgecolor="white", linewidth=1, label=stadium)
ax.set_xlabel("Predicted with that event left out")
ax.set_ylabel("Actual extra seconds")
ax.legend(loc="upper left", fontsize=8.5)
ax.set_title(f"Leave-one-event-out: R² = {loo_r2:.2f}, MAE = {loo_mae:.0f} s\n(in-sample R² = {m.rsquared:.2f}, adj. {m.rsquared_adj:.2f})",
             fontsize=10.5)

ax = axes[1, 0]
ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=cm.values.max() * 1.3)
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=18,
                color="white" if cm.values[i, j] > cm.values.max() * 0.6 else INK)
ax.set_xticks([0, 1], ["not noticeable", f"noticeable (>= {NOTICE} s)"])
ax.set_yticks([0, 1], ["not noticeable", f"noticeable (>= {NOTICE} s)"])
ax.set_xlabel("Predicted (leave-one-event-out)")
ax.set_ylabel("Actual")
ax.grid(False)
ax.set_title(f"Will this event noticeably slow the trains? accuracy {acc:.0%}\n"
             f"(always guessing the common answer: {base_acc:.0%})", fontsize=10.5)

ax = axes[1, 1]
ax.axhline(0, color=INK2, linewidth=1)
for stadium in STADIUMS:
    s = d[d.venue == stadium]
    ax.scatter(m.fittedvalues[s.index], m.resid[s.index], s=40, color=ST_COLORS[stadium], edgecolor="white", linewidth=1)
ax.set_xlabel("Fitted extra seconds")
ax.set_ylabel("Residual (actual - fitted)")
ax.set_title("Residuals: centred on 0, no strong pattern", fontsize=10.5)
title(fig, "How good is the Question 2 model?",
      f"{len(d)} events. Top left: random 80/20 train/test split. Top right and bottom left: every event predicted by a model "
      f"that never saw it.")
fig.tight_layout()
savefig(fig, "q2b_crowd_accuracy")

# ---------------------------------------------------------------- chart 3: where each crowd boards
groups = [("Baseball", "T-Mobile Park"), ("Football", "Lumen Field"), ("Soccer", "Lumen Field")]
fig, ax = plt.subplots(figsize=(11, 4.6))
y = np.arange(len(groups))
for k, (sid, lab, col) in enumerate([("c09", "Int'l Dist/Chinatown (1 + 2 Line)", "#84b9f3"),
                                     ("c13", "Stadium (1 Line only)", "#0f4a96")]):
    vals = [d[(d.type == t) & (d.venue == v)][f"did_post_{sid}_s"].mean() for t, v in groups]
    ax.barh(y + (0.2 if k == 0 else -0.2), vals, height=0.36, color=col, label=lab)
    for yi, val in zip(y, vals):
        ax.text(max(val, 0) + 1, yi + (0.2 if k == 0 else -0.2), f"{val:+.0f} s", va="center", fontsize=9, color=INK)
wk = walk.set_index(["stadium", "station_id"]).walk_min
labels = []
for t, v in groups:
    s = d[(d.type == t) & (d.venue == v)]
    labels.append(f"{t} at {v} ({len(s)} events, median {s.crowd_size.median() / 1000:.0f}k)\n"
                  f"walk: Int'l Dist ~{wk[(v, 'C09')]:.0f} min, Stadium ~{wk[(v, 'C13')]:.0f} min")
ax.set_yticks(y, labels)
ax.invert_yaxis()
ax.axvline(0, color=AXIS, linewidth=1)
ax.grid(axis="y", visible=False)
ax.set_xlabel("Average extra seconds per train stop, 90 min after the event (vs normal days, vs far stations)")
ax.legend(loc="lower right")
title(fig, "T-Mobile Park's crowd piles into Stadium station; Lumen Field's splits across both stations",
      "Stadium station is the closest station to T-Mobile Park and only the 1 Line stops there, so fewer trains absorb "
      "the crowd. Walk = straight line x 1.3 at 80 m/min.")
fig.tight_layout()
savefig(fig, "q2c_station_breakdown")

print(open(TAB / "q2_model_summary.txt").read())
