"""
02  Question 1: after a Seahawks game, when should you head home, and how long does the slowdown last?

ONE model: a difference-in-differences event-study regression on Link train stops.

  Data   link_headways: one row = one train stopping at one station
         6 Seahawks home games + their matched normal days (same weekday, +-8 weeks, nearest 4 clean days)
         stations: stadium = C09 Int'l Dist/Chinatown, C13 Stadium;  far = N11 Northgate, N03 Capitol Hill,
                   C23 Mount Baker, C35 Tukwila
         train stops from 60 min before to 120 min after the final whistle, dwell 0-600 s
  Model  dwell_s ~ C(window) + C(st_dir) + C(game_id)            controls
                   + game_w  (12 dummies)   change at far stations on game day, per window
                   + stad_w  (11 dummies)   usual stadium-vs-far gap, per window
                   + did_w   (12 dummies)   EXTRA change at stadium stations on game day, per window  <- the answer
         OLS, standard errors clustered by service day.
  Accuracy  R2, 95% CIs, model fit vs actual group means, leave-one-game-out refits, every game checked.
"""
import patsy
import statsmodels.formula.api as smf

from common import *

STAD = ["C09", "C13"]
FAR = ["N11", "N03", "C23", "C35"]
WINDOWS = list(range(-60, 120, 15))          # window start, minutes from the final whistle

# ---------------------------------------------------------------- data
g = games()
bench = sql(f"SELECT * FROM '{p('benchmark_days')}'")
days = pd.concat([
    g.assign(game=1, service_date=g.game_date, fin=g.final_whistle)[["game_id", "game_no", "game", "service_date", "fin"]],
    bench.drop(columns="game_no", errors="ignore").merge(g[["game_id", "game_no"]], on="game_id").assign(
        game=0, service_date=lambda b: b.bench_date, fin=lambda b: b.final_clock_on_bench_day)[
        ["game_id", "game_no", "game", "service_date", "fin"]]])
days["service_date"] = pd.to_datetime(days.service_date)
date_list = ",".join(f"DATE '{d:%Y-%m-%d}'" for d in days.service_date.unique())

hw = sql(f"""SELECT service_date, station_id, direction, depart_local, dwell_s FROM '{p('link_headways')}'
             WHERE service_date IN ({date_list}) AND station_id IN ({",".join(f"'{s}'" for s in STAD + FAR)})""")
hw["service_date"] = pd.to_datetime(hw.service_date)
hw = hw.merge(days, on="service_date")       # a normal day shared by two games appears once per game
hw["t_final"] = (hw.depart_local - hw.fin).dt.total_seconds() / 60
hw = hw[hw.dwell_s.between(0, 600) & hw.t_final.between(-60, 120, inclusive="left")]
hw = hw.sort_values(["game_id", "service_date", "station_id", "direction", "depart_local"]).reset_index(drop=True)
hw["window"] = (((hw.t_final + 60) // 15) * 15 - 60).astype(int)
hw["stadium_station"] = hw.station_id.isin(STAD).astype(int)
hw["st_dir"] = hw.station_id + "_" + hw.direction


def wname(w):
    return f"m{-w}" if w < 0 else f"p{w}"


for w in WINDOWS:
    inw = (hw.window == w).astype(int)
    hw[f"game_{wname(w)}"] = inw * hw.game
    hw[f"stad_{wname(w)}"] = inw * hw.stadium_station
    hw[f"did_{wname(w)}"] = inw * hw.game * hw.stadium_station

DID = [f"did_{wname(w)}" for w in WINDOWS]
X = ([f"game_{wname(w)}" for w in WINDOWS] + [f"stad_{wname(w)}" for w in WINDOWS[1:]] + DID)
FORMULA = "dwell_s ~ C(window) + C(st_dir) + C(game_id) + " + " + ".join(X)


def fit(d):
    return smf.ols(FORMULA, data=d).fit(cov_type="cluster",
                                        cov_kwds={"groups": d.service_date.astype("category").cat.codes})


m = fit(hw)
ci = m.conf_int()
coef = pd.DataFrame({"window_start": WINDOWS, "did_s": m.params[DID].values,
                     "ci_low": ci.loc[DID, 0].values, "ci_high": ci.loc[DID, 1].values,
                     "p_value": m.pvalues[DID].values})
coef["window"] = [f"{w:+d} to {w + 15:+d}" for w in WINDOWS]

# leave-one-game-out: refit without each game (and its normal days)
logo = {}
for gn in sorted(hw.game_no.unique()):
    logo[gn] = fit(hw[hw.game_no != gn]).params[DID].values
logo = pd.DataFrame(logo, index=WINDOWS)
coef["logo_min"] = logo.min(axis=1).values
coef["logo_max"] = logo.max(axis=1).values

# every game on its own: mean DiD in each window (stadium change minus far change)
cell = hw.groupby(["game_no", "window", "game", "stadium_station"]).dwell_s.mean().unstack(["game", "stadium_station"])
per_game = ((cell[(1, 1)] - cell[(0, 1)]) - (cell[(1, 0)] - cell[(0, 0)])).unstack("window")
coef["games_positive"] = [(per_game[w] > 0).sum() for w in WINDOWS]
save_table(coef.round(2), "q1_did_by_window")



def did_from_means(d):
    """Raw DiD per window from cell means: (stadium game - stadium normal) - (far game - far normal)."""
    c = d.groupby(["window", "game", "stadium_station"]).dwell_s.mean().unstack(["game", "stadium_station"])
    return ((c[(1, 1)] - c[(0, 1)]) - (c[(1, 0)] - c[(0, 0)])).reindex(WINDOWS)


def r2(actual, pred):
    return 1 - ((actual - pred) ** 2).sum() / ((actual - actual.mean()) ** 2).sum()


# check 1: 80/20 train/test split of the train stops (random, seed 42)
rng = np.random.default_rng(SEED)
is_test = rng.random(len(hw)) < 0.20
train, test = hw[~is_test].copy(), hw[is_test].copy()
m80 = fit(train)
test["pred"] = m80.predict(test)
split = {"n_train": len(train), "n_test": len(test), "r2_train": m80.rsquared, "r2_test": r2(test.dwell_s, test.pred),
         "mae_train": (train.dwell_s - m80.fittedvalues).abs().mean(), "mae_test": (test.dwell_s - test.pred).abs().mean()}
coef["did_train80"] = m80.params[DID].values
coef["did_measured_test20"] = did_from_means(test).values
split["curve_mae"] = (coef.did_train80 - coef.did_measured_test20).abs().mean()
split["curve_r2"] = r2(coef.did_measured_test20, coef.did_train80)
split["windows_agree"] = int(((coef.did_train80 >= NOTICE) == (coef.did_measured_test20 >= NOTICE)).sum())

# ... and 200 different random 80/20 splits, so the check doesn't hang on one lucky/unlucky draw
yv, Xm = patsy.dmatrices(FORMULA, hw, return_type="dataframe")
yv = yv.iloc[:, 0].values
did_cols = [Xm.columns.get_loc(c) for c in DID]
Xv = Xm.values
rep = []
for _ in range(200):
    te = rng.random(len(hw)) < 0.20
    beta = np.linalg.lstsq(Xv[~te], yv[~te], rcond=None)[0]
    meas = did_from_means(hw[te]).values
    rep.append({"r2_test": r2(pd.Series(yv[te]), pd.Series(Xv[te] @ beta)),
                "r2_train": r2(pd.Series(yv[~te]), pd.Series(Xv[~te] @ beta)),
                "curve_mae": np.nanmean(np.abs(beta[did_cols] - meas)),
                "windows_agree": int(((beta[did_cols] >= NOTICE) == (meas >= NOTICE)).sum())})
rep = pd.DataFrame(rep)

# check 2: leave-one-game-out - refit on 5 games, predict the held-out game's DiD in every window
oos = pd.DataFrame([{"game_no": gn, "window_start": w, "predicted": logo.loc[w, gn], "actual": per_game.loc[gn, w]}
                    for gn in logo.columns for w in WINDOWS])
oos_r2 = r2(oos.actual, oos.predicted)
oos_mae = (oos.actual - oos.predicted).abs().mean()
oos["pred_notice"] = oos.predicted >= NOTICE
oos["act_notice"] = oos.actual >= NOTICE
cm = pd.crosstab(oos.act_notice, oos.pred_notice).reindex(index=[False, True], columns=[False, True], fill_value=0)
oos_acc = (oos.pred_notice == oos.act_notice).mean()
oos_base = max(oos.act_notice.mean(), 1 - oos.act_notice.mean())
save_table(oos.round(2), "q1_leave_one_game_out_predictions")
save_table(coef.round(2), "q1_did_by_window")

sig = coef[coef.p_value < 0.05]
first_sig, last_sig = sig.window_start.min(), sig.window_start.max() + 15
peak = coef.loc[coef.did_s.idxmax()]
back = coef[(coef.window_start > peak.window_start) & (coef.did_s < NOTICE)].window_start.min()
gone = coef[(coef.window_start > peak.window_start) & (coef.p_value >= 0.05)].window_start.min()

save_text(
    f"Question 1 model: {FORMULA}\nOLS, SEs clustered by service day.\n"
    f"rows (train stops) = {int(m.nobs):,}; service days = {hw.service_date.nunique()}; games = {hw.game_no.nunique()}\n"
    f"R2 = {m.rsquared:.3f}, adj R2 = {m.rsquared_adj:.3f} (single train stops are noisy)\n"
    f"80/20 split: train {split['n_train']:,} stops R2 = {split['r2_train']:.3f} (MAE {split['mae_train']:.1f} s), "
    f"test {split['n_test']:,} stops R2 = {split['r2_test']:.3f} (MAE {split['mae_test']:.1f} s)\n"
    f"  80% model's did_w vs DiD measured on the 20%: R2 = {split['curve_r2']:.3f}, MAE = {split['curve_mae']:.1f} s, "
    f"noticeable yes/no agrees in {split['windows_agree']}/12 windows\n"
    f"200 random 80/20 splits: median train R2 {rep.r2_train.median():.3f}, median test R2 {rep.r2_test.median():.3f} "
    f"(middle 80%: {rep.r2_test.quantile(.1):.3f} to {rep.r2_test.quantile(.9):.3f}); curve gap median "
    f"{rep.curve_mae.median():.1f} s; noticeable windows agree median {rep.windows_agree.median():.0f}/12\n"
    f"leave-one-game-out ({len(oos)} game x window predictions): R2 = {oos_r2:.3f}, MAE = {oos_mae:.1f} s\n"
    f"  noticeable (>= {NOTICE} s) yes/no: accuracy = {oos_acc:.3f} vs baseline {oos_base:.3f}; "
    f"confusion (rows actual F/T, cols predicted F/T) = {cm.values.tolist()}\n"
    f"significant (p<0.05) from {first_sig:+d} to {last_sig:+d} min vs the final whistle\n"
    f"peak {peak.did_s:.1f} s in window {peak.window}; first window after the peak below {NOTICE} s: {back:+d}; first window not significant: {gone:+d}\n\n"
    f"{coef.round(2).to_string()}\n", "q1_model_summary")

# ---------------------------------------------------------------- chart 1: the model
fig, ax = plt.subplots(figsize=(11, 4.8))
x = coef.window_start + 7.5
ax.axhspan(-100, 0, color="#f2f2f2", zorder=0)
ax.axhline(0, color=AXIS, linewidth=1)
ax.axhline(NOTICE, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
ax.text(118, NOTICE + 1.5, f"noticeable ({NOTICE} s)", ha="right", va="bottom", fontsize=9, color=AXIS)
ax.axvline(0, color=AXIS, linewidth=1)
ax.text(1.5, 72, "final whistle", fontsize=9, color=AXIS, va="top")
ax.vlines(x, coef.ci_low, coef.ci_high, color=GAME, alpha=0.3, linewidth=7)
ax.plot(x, coef.did_s, color=GAME, marker="o", markersize=7, linewidth=2, zorder=3)
for r in coef.itertuples():
    if r.window_start in (peak.window_start, back, gone):
        ax.annotate(f"{r.did_s:+.0f} s", (r.window_start + 7.5, r.did_s), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=9, color="#333")
ax.set_xlim(-62, 122)
ax.set_ylim(-20, 75)
ax.set_xticks(range(-60, 121, 15))
ax.set_xlabel("Minutes from the final whistle (15-minute windows)")
ax.set_ylabel("Extra seconds per train stop\nat the stadium stations (did_w)")
title(fig, f"After the game, trains at the stadium stations slow down; it peaks {peak.window_start:+d} to "
           f"{peak.window_start + 15:+d} min, is below noticeable by {back:+d} and gone by {gone:+d} min",
      f"One difference-in-differences regression on {int(m.nobs):,} train stops (6 Seahawks games vs matched normal days, "
      f"stadium vs far stations). Dot = did_w coefficient, bar = 95% CI.")
fig.tight_layout()
savefig(fig, "q1a_did_model")

# ---------------------------------------------------------------- chart 2: accuracy (80/20 split + leave-one-game-out)
fig, axes = plt.subplots(2, 2, figsize=(13, 9.6))

ax = axes[0, 0]
ax.scatter(test.pred, test.dwell_s, s=9, color=GAME, alpha=0.25, edgecolor="none")
lim = (0, 200)
ax.plot(lim, lim, color=INK2, linewidth=1, linestyle=(0, (4, 3)))
ax.set_xlim(lim)
ax.set_ylim(0, 460)
ax.set_xlabel("Predicted dwell (s), model fit on the 80%")
ax.set_ylabel("Actual dwell (s), held-out 20%")
ax.set_title(f"80/20 split, single train stops: train R² = {split['r2_train']:.2f}, test R² = {split['r2_test']:.2f}\n"
             f"(test MAE {split['mae_test']:.0f} s. 200 random splits: median train R² {rep.r2_train.median():.2f}, test R² {rep.r2_test.median():.2f})", fontsize=10.5)

ax = axes[0, 1]
ax.axhline(0, color=AXIS, linewidth=1)
ax.axhline(NOTICE, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
ax.axvline(0, color=AXIS, linewidth=1)
ax.plot(x, coef.did_train80, color=GAME, marker="o", markersize=6, linewidth=2, label="Model fit on the 80% (did_w)")
ax.plot(x, coef.did_measured_test20, color=SECOND, marker="s", markersize=6, linewidth=0, label="Measured on the held-out 20%")
ax.set_xticks(range(-60, 121, 30))
ax.set_xlabel("Minutes from the final whistle")
ax.set_ylabel("Extra seconds per stop at stadium stations")
ax.legend(loc="upper right", fontsize=8.5)
ax.set_title(f"80/20 split, the slowdown curve: noticeable-or-not agrees in {split['windows_agree']} of 12 windows\n"
             f"(200 random splits: median {rep.windows_agree.median():.0f} of 12, median gap {rep.curve_mae.median():.0f} s)",
             fontsize=10.5)

ax = axes[1, 0]
ax.imshow(cm.values, cmap="Blues", vmin=0, vmax=cm.values.max() * 1.3)
for i in range(2):
    for j in range(2):
        ax.text(j, i, cm.values[i, j], ha="center", va="center", fontsize=18,
                color="white" if cm.values[i, j] > cm.values.max() * 0.6 else INK)
ax.set_xticks([0, 1], ["not noticeable", f"noticeable (>= {NOTICE} s)"])
ax.set_yticks([0, 1], ["not noticeable", f"noticeable (>= {NOTICE} s)"])
ax.set_xlabel("Predicted from the other 5 games")
ax.set_ylabel("Actual, held-out game")
ax.grid(False)
ax.set_title(f"Leave-one-game-out, 6 games × 12 windows: accuracy {oos_acc:.0%}\n"
             f"(always guessing the common answer: {oos_base:.0%}; R² = {oos_r2:.2f}, MAE = {oos_mae:.0f} s)", fontsize=10.5)

ax = axes[1, 1]
for gn in logo.columns:
    ax.plot(np.array(WINDOWS) + 7.5, logo[gn], color=NORMAL, linewidth=1, alpha=0.8)
ax.plot([], [], color=NORMAL, linewidth=1, label="Refit leaving one game out (6 lines)")
ax.plot(x, coef.did_s, color=GAME, marker="o", markersize=6, linewidth=2, label="All 6 games")
ax.axhline(0, color=AXIS, linewidth=1)
ax.axhline(NOTICE, color=AXIS, linewidth=1, linestyle=(0, (4, 3)))
ax.axvline(0, color=AXIS, linewidth=1)
for r in coef.itertuples():
    ax.text(r.window_start + 7.5, -27, f"{r.games_positive}/6", ha="center", fontsize=8.5, color=INK2)
ax.text(-55, -19, "games slower than normal in that window:", fontsize=8.5, color=INK2)
ax.set_ylim(-31, 80)
ax.set_xticks(range(-60, 121, 30))
ax.set_xlabel("Minutes from the final whistle")
ax.set_ylabel("Extra seconds per stop (did_w)")
ax.legend(loc="upper right", fontsize=8.5)
ax.set_title("Stability: dropping any one game barely moves the curve", fontsize=10.5)
title(fig, "How good is the Question 1 model?",
      f"Top: random 80/20 train/test split of the {int(m.nobs):,} train stops. Bottom: leave-one-game-out (train on 5 games, "
      f"test on the 6th). Single stops are noisy; the window-level pattern is what holds up.")
fig.tight_layout()
savefig(fig, "q1b_did_accuracy")

print(open(TAB / "q1_model_summary.txt").read())
