"""Information Diffusion Model: Streamlit app.

    streamlit run app.py
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import streamlit as st

from idm.charts import (activity_chart, car_chart, fraction_chart, lags_chart, placebo_chart,
                        surprise_car_chart)
from idm.placebo import format_p
from idm.report import NO_LAMBDA, NO_SIGNAL, compute
from idm.studies import (EARNINGS_TICKERS, FOMC_ASSETS, WINDOWS, earnings_study, fomc_study,
                         simulation_study)

st.set_page_config(page_title="Information Diffusion Model", page_icon="📈", layout="wide",
                   initial_sidebar_state="auto")

PROJECT_DIR = Path(__file__).resolve().parent
DEFAULT_DRAWS = 400
SIMULATION_DEFAULTS = dict(lam=0.25, n_events=500, post=20, leak=0.0,
                           noise_sd=0.015, surprise_noise=0.02, seed=5)
# saved result of `python run_earnings.py`; update it with the README when that study is re-run
FULL_EARNINGS_RESULT = (
    "In the full 60-company study (about 3,330 events, December 2026), prices moved **72 bp** "
    "toward the EPS surprise on the event day (placebo p < 0.01), with no significant drift over "
    "the next 20 days (placebo p = 0.40).")
st.html(PROJECT_DIR / "assets" / "dashboard.css")


# ---------------------------------------------------------------------------
# cached runners (keyed on plain parameters so Streamlit can hash them)
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_earnings(tickers: tuple, freq, pre, post, sign_mode, n_boot, compare_surprises,
                 _progress=None):
    study = earnings_study(list(tickers), freq, pre, post, sign_mode, progress=_progress)
    return study, compute(study, n_boot, compare_surprises=compare_surprises)


@st.cache_data(show_spinner=False)
def run_fomc(asset, freq, pre, post, n_boot):
    study = fomc_study(asset, freq, pre, post)
    return study, compute(study, n_boot)


@st.cache_data(show_spinner=False)
def run_sim(lam, n_events, post, leak, noise_sd, surprise_noise, seed, n_boot):
    study = simulation_study(lam=lam, n_events=n_events, post=post, leak=leak,
                             noise_sd=noise_sd, surprise_noise=surprise_noise, seed=seed)
    return study, compute(study, n_boot)


with st.sidebar:
    st.header("Study controls", anchor=False)
    kind = st.radio("Dataset", ["Simulation", "Earnings", "FOMC"], key="dataset")
    st.divider()
    settings = {}
    if kind == "Simulation":
        defaults = SIMULATION_DEFAULTS
        settings["lam"] = st.slider("True adjustment speed λ", 0.02, 1.0, defaults["lam"], 0.01,
                                    help="Fraction of the remaining price gap closed each day.")
        settings["n_events"] = st.slider("Simulated events", 50, 2000, defaults["n_events"], 50)
        d_post, unit = defaults["post"], "day"
    else:
        if kind == "Earnings":
            settings["tickers"] = tuple(st.multiselect(
                "Stocks", EARNINGS_TICKERS, default=EARNINGS_TICKERS[:12], accept_new_options=True,
                help="Type a Yahoo Finance ticker to add it. The market model uses SPY."))
        else:
            settings["asset"] = st.selectbox("Asset", FOMC_ASSETS, accept_new_options=True,
                                             help="SPY tracks US stocks, TLT long bonds, "
                                                  "GLD gold, and UUP the US dollar.")

        settings["freq"] = st.radio("Bar frequency", ["1d", "1h"], horizontal=True,
                                    format_func={"1d": "Daily", "1h": "Hourly"}.get,
                                    help="Yahoo Finance provides roughly two years of hourly history.")
        d_pre, d_post, est_window, unit = WINDOWS[(kind.lower(), settings["freq"])]
        settings["pre"] = st.slider(f"{unit.title()}s before event", 1,
                                    min(3 * d_pre, -est_window[1]), d_pre)

    settings["post"] = st.slider(f"{unit.title()}s after event", 3, 3 * d_post, d_post)
    if kind == "Earnings":
        settings["sign_mode"] = st.radio(
            "Measure the news by", ["surprise", "reaction"],
            format_func={"surprise": "EPS surprise", "reaction": "Event-bar price reaction"}.get,
            help="EPS surprise uses the direction of the earnings beat or miss. Price reaction "
                 "uses the direction of the first return after the announcement.")
        settings["compare_surprises"] = st.checkbox(
            "Compare by EPS surprise size",
            help="Split the signed sample at the median absolute EPS surprise.")

    with st.expander("Advanced settings"):
        if kind == "Simulation":
            settings["leak"] = st.slider("Pre-event leakage", 0.0, 0.5, defaults["leak"], 0.05,
                                         help="Fraction of the price adjustment spread over the five prior days.")
            settings["noise_sd"] = st.slider(
                "Daily noise (σ, %)", 0.2, 4.0, 100 * defaults["noise_sd"], 0.1) / 100
            settings["surprise_noise"] = st.slider(
                "Surprise measurement noise (σ, %)", 0.0, 8.0, 100 * defaults["surprise_noise"], 0.5) / 100
            settings["seed"] = st.number_input("Random seed", 0, 10_000, defaults["seed"])
        n_boot = st.slider("Bootstrap draws", 100, 2000, DEFAULT_DRAWS, 100)

    run = st.button("Run analysis", type="primary", width="stretch")
    st.caption("Market data from Yahoo Finance. Simulation uses synthetic returns.")

with st.container(key="dashboard_header"):
    st.title("Information Diffusion Model", anchor=False)
    st.markdown("Explore how quickly prices absorb earnings announcements and Federal Reserve decisions.")

initial_request = ("Simulation", SIMULATION_DEFAULTS, DEFAULT_DRAWS)
request = (kind, settings, n_boot)

if "dashboard_run" not in st.session_state:
    with st.spinner("Loading the simulation preview…"):
        initial_result = run_sim(**SIMULATION_DEFAULTS, n_boot=DEFAULT_DRAWS)
    st.session_state["dashboard_run"] = initial_request, initial_result

if run:
    try:
        with st.spinner("Running analysis…"):
            if kind == "Earnings":
                if not settings["tickers"]:
                    raise ValueError("Choose at least one stock in the sidebar.")
                progress = st.empty()
                try:
                    def show_progress(i, n, ticker):
                        progress.progress(i / n, text=f"Loading {ticker} ({i + 1} of {n})")

                    result = run_earnings(**settings, n_boot=n_boot, _progress=show_progress)
                finally:
                    progress.empty()
            elif kind == "FOMC":
                result = run_fomc(**settings, n_boot=n_boot)
            else:
                result = run_sim(**settings, n_boot=n_boot)
        st.session_state["dashboard_run"] = request, result
    except Exception as exc:
        st.error(f"Unable to run the study. {exc}")

previous_request, (study, res) = st.session_state["dashboard_run"]
if previous_request != request:
    st.info("The dashboard shows the previous run. Select **Run analysis** to apply your settings.",
            icon=":material/info:")

speed = res["speed"]
est, lo, hi = speed["estimate"], speed["ci_lo"], speed["ci_hi"]
path_df, lags, act, reg = res["path"], res["lags"], res["act"], res["reg"]
u, K = study.unit, study.K
placebo, by_reaction = res["placebo"], study.x_is_return

run_kind = previous_request[0]
run_title = {"Simulation": "Market simulation", "Earnings": "Earnings announcements",
             "FOMC": f"FOMC statements · {previous_request[1].get('asset', '')}"}[run_kind]
st.subheader(run_title, anchor=False)
run_context = [f"{res['n']:,} events", f"{K} {u}s after the event"]
if study.truth:
    run_context.append(f"True λ = {study.truth['lam']:g}")
if res["n_clusters"] is not None:
    run_context.append(f"{res['n_clusters']:,} trading dates in the signed sample")
    run_context.append("Signed by EPS surprise" if not study.x_is_return else "Signed by event-bar reaction")
st.caption(" · ".join(run_context))
if run_kind == "Earnings":
    run_settings = previous_request[1]
    n_stocks = len(run_settings["tickers"])
    if (run_settings["freq"] == "1d" and not by_reaction
            and set(run_settings["tickers"]) != set(EARNINGS_TICKERS)):
        st.info(f"This run covers {n_stocks} {'stock' if n_stocks == 1 else 'stocks'}, so its numbers "
                f"differ from the main result. {FULL_EARNINGS_RESULT}", icon=":material/info:")
if placebo is not None and not placebo.has_signal:
    st.warning(NO_SIGNAL)
if by_reaction:
    st.caption(NO_LAMBDA)
elif res["unreliable"]:
    st.warning("The confidence interval does not establish a positive CAR(0..K). "
               "Interpret λ, half-life, IPT and drift share with caution.")


# ---------------------------------------------------------------------------
# headline metrics
# ---------------------------------------------------------------------------
def fmt(v, f="{:.2f}"):
    return "—" if v is None or not np.isfinite(v) else f.format(v)


d = lags.loc["drift(1..K)"]
event_move = path_df.loc[0, "mean_ar"] * 1e4
speed_tiles = [
    ("Adjustment speed λ", fmt(est["pa_lambda"]), f"95% CI {fmt(lo['pa_lambda'])}–{fmt(hi['pa_lambda'])}",
     "Fraction of the remaining price gap closed each bar. A value of 1 means full adjustment in the event bar."),
    ("Half-life", fmt(est["half_life_bars"], "{:.2f} " + u + "s"),
     f"95% CI {fmt(lo['half_life_bars'])}–{fmt(hi['half_life_bars'])}",
     "Bars until half the move is incorporated, counting the event bar."),
    ("Event-bar move", fmt(event_move, "{:.0f} bp"),
     f"t-statistic {fmt(path_df.loc[0, 't_ar'], '{:.1f}')}",
     "Mean signed abnormal return in the bar that first contains the news."),
    ("Post-event drift share", fmt(est["drift_share"], "{:.0%}"),
     f"95% CI {fmt(lo['drift_share'], '{:.0%}')} to {fmt(hi['drift_share'], '{:.0%}')}",
     "Share of the total move in the study window that happens after the event bar."),
]
if placebo is not None:
    day0 = placebo.table.loc["day0"]
    placebo_value = fmt(placebo.ratio, "{:.1f}×")
    placebo_detail = f"Placebo {day0['median'] * 1e4:.0f} bp, p {format_p(day0['p'])}"
else:
    placebo_value, placebo_detail = "—", "No placebo window fits between events"
reaction_tiles = [
    ("Event-bar move", fmt(event_move, "{:.0f} bp"), "Positive by construction",
     "Mean size of the first abnormal return that contains the news."),
    ("Compared with placebo days", placebo_value, placebo_detail,
     "Event-bar move divided by the same measure on matched days without news. "
     "Near 1 means the news is hard to tell apart from ordinary noise."),
    ("Later drift", fmt(d["b"], "{:+.2f}"),
     f"95% CI {fmt(d['ci_lo'], '{:+.2f}')} to {fmt(d['ci_hi'], '{:+.2f}')}",
     f"Extra move from {u} 1 to {u} {K} as a fraction of the event-bar move. "
     "Positive means underreaction and negative means reversal."),
    ("Activity half-life", fmt(act["act_half_life_bars"], "{:.2f} " + u + "s"),
     f"Pre-event activity {fmt(act['pre_ratio'])}× normal",
     "How quickly unusually large price moves die down, regardless of direction."),
]
tiles = reaction_tiles if by_reaction else speed_tiles
with st.container(key="metric_grid"):
    for col, (label, value, detail, help_text) in zip(st.columns(4), tiles):
        col.metric(label, value, delta=detail, delta_color="off", delta_arrow="off",
                   border=True, help=help_text)

# plain-English read-out
if d["p"] < 0.05:
    verdict = ("**underreaction**: prices keep moving in the direction of the news"
               if d["b"] > 0 else "**overreaction**: prices partly reverse the initial move")
else:
    verdict = "**no statistically significant drift** after the event bar"
drift_txt = (f"{d['b']:+.2f} of the event-bar move" if study.x_is_return
             else f"{d['b'] * 1e4:+.0f} bp top-minus-bottom surprise")
pieces = []
if placebo is not None and by_reaction and placebo.has_signal:
    pieces.append(f"The event-bar move is **{placebo_value}** the size seen on matched days "
                  "without news.")
if np.isfinite(est["ipt"]) and not res["unreliable"] and not by_reaction:
    if est["drift_share"] >= 0:
        pieces.append(f"About **{(1 - est['drift_share']):.0%}** of the {K}-{u} move happens in the "
                      f"event bar.")
    else:
        # only call it a reversal if both the average path and the lagged regression support it
        reversal = hi["drift_share"] < 0 and d["b"] < 0 and d["p"] < 0.05
        pieces.append(f"The event-bar move is larger than the full {K}-{u} move"
                      + (": on average, prices gave some of it back." if reversal
                         else ", but the evidence for a reversal is not conclusive."))
if np.isfinite(d["p"]):
    pieces.append(f"From {u} 1 to {u} {K} the lagged regression shows {drift_txt} "
                  f"(t = {d['t']:.2f}): {verdict}.")
elif np.isfinite(d["b"]):
    pieces.append(f"Estimated drift from {u} 1 to {u} {K} is {drift_txt}. "
                  "A significance test is unavailable for this sample.")
else:
    pieces.append("The sample does not support an estimate of post-event drift.")
pieces.append(f"Signed pre-event drift: {res['pre_signed'] * 1e4:+.0f} bp (anticipation or leakage); "
              f"unsigned: {res['pre_unsigned'] * 1e4:+.0f} bp.")
if study.truth:
    pieces.append(f"True λ is **{study.truth['lam']:g}**. The CAR fit estimates "
                  f"{fmt(est['pa_lambda'])} and the lag-slope fit {fmt(reg['reg_lambda'])}.")
tab_labels = ["Overview", "Lagged regressions", "Data & exports"]
if study.placebo is not None:
    tab_labels.append("Placebo test")
if "surprise_comparison" in res:
    tab_labels.append("Surprise comparison")
tabs = dict(zip([*tab_labels, "Methodology"], st.tabs([*tab_labels, "Methodology"])))
t_charts, t_lags, t_data, t_method = [tabs[name] for name in (
    "Overview", "Lagged regressions", "Data & exports", "Methodology")]

CHART_CONFIG = {"displaylogo": False, "scrollZoom": False}

with t_charts:
    with st.container(key="chart_grid"):
        a, b = st.columns(2)
        with a.container(border=True):
            st.plotly_chart(car_chart(path_df, u), width="stretch", config=CHART_CONFIG)
        with b.container(border=True):
            if not by_reaction:
                st.plotly_chart(fraction_chart(path_df, est.to_dict(), K, u, study.truth),
                                width="stretch", config=CHART_CONFIG)
            elif placebo is not None:
                st.plotly_chart(placebo_chart(placebo.path, u), width="stretch",
                                config=CHART_CONFIG, key="placebo_overview")
            else:
                st.info("No placebo window this long fits between events. "
                        f"Reduce the {u}s after the event to see the comparison.")
        with st.container(border=True, key="findings"):
            st.markdown("**Study findings**")
            st.markdown(" ".join(pieces))
        a, b = st.columns(2)
        with a.container(border=True):
            st.plotly_chart(lags_chart(lags, u, study.x_is_return), width="stretch", config=CHART_CONFIG)
        with b.container(border=True):
            st.plotly_chart(activity_chart(act, u), width="stretch", config=CHART_CONFIG)
    if not by_reaction:
        extra = st.expander("Additional speed measures")
        a, b = extra.columns(2)
        a.metric("Intra-period timeliness (IPT)", fmt(est["ipt"]),
                 help="Area under the fraction-incorporated curve. A value of 1 means full event-bar adjustment.")
        a.caption(f"95% CI {fmt(lo['ipt'])}–{fmt(hi['ipt'])}")
        b.metric("Activity half-life", fmt(act["act_half_life_bars"], "{:.2f} " + u + "s"),
                 help="How quickly unusually large price moves die down.")
        b.caption(f"Pre-event activity {fmt(act['pre_ratio'])}× normal")

with t_lags:
    inference = ("standard errors clustered by event-bar trading date"
                 if res["n_clusters"] is not None else "robust HC1 standard errors")
    st.markdown(f"Each row regresses the abnormal return **k {u}s after** the event on "
                f"**{study.x_label}** across events using {inference}. "
                "In an efficient market every slope for k ≥ 1 is zero.")
    show = lags.astype(float).copy()
    if not study.x_is_return:
        in_bp = ["b", "se", "ci_lo", "ci_hi"]
        show[in_bp] *= 1e4
        show = show.rename(columns={c: f"{c} (bp)" for c in in_bp})
    show.index = show.index.astype(str)
    show.index.name = "k"
    counts = [c for c in ("n", "n_clusters") if c in show]
    st.dataframe(show.style.format("{:.3f}", na_rep="—").format("{:.0f}", subset=counts),
                 width="stretch", height=420)
    if not by_reaction:
        st.markdown(f"**Regression-based λ** (fit to the cumulative slopes): "
                    f"{fmt(reg['reg_lambda'], '{:.3f}')}, half-life "
                    f"{fmt(reg['reg_half_life_bars'])} {u}s")
    st.download_button("Download lagged regressions (CSV)", lags.to_csv(),
                       f"{study.name}_lagged_regressions.csv", "text/csv")

with t_data:
    st.subheader("Download results", anchor=False)
    left, right = st.columns(2)
    left.download_button("Abnormal return panel (CSV)", study.panel.ar.to_csv(),
                         f"{study.name}_event_panel.csv", "text/csv", width="stretch")
    right.download_button("Signed CAR path (CSV)", path_df.to_csv(),
                          f"{study.name}_car_path.csv", "text/csv", width="stretch")
    left.download_button("Event metadata (CSV)", study.panel.info.to_csv(),
                         f"{study.name}_events.csv", "text/csv", width="stretch")
    right.download_button("Speed metrics (CSV)", speed.to_csv(),
                          f"{study.name}_speed_metrics.csv", "text/csv", width="stretch")
    st.subheader("Event sample", anchor=False)
    st.dataframe(study.panel.info, width="stretch", height=300)
    if study.log:
        with st.expander("Data coverage by asset"):
            for line in study.log:
                st.text(line)
    st.subheader("Speed metrics and 95% confidence intervals", anchor=False)
    if by_reaction:
        st.caption("The λ, half-life, IPT and drift-share rows are biased toward instant "
                   "adjustment because events are signed by their own first reaction.")
    st.dataframe(speed, width="stretch")

if "Placebo test" in tabs:
    with tabs["Placebo test"]:
        if placebo is None:
            st.info("No placebo window this long fits between events. "
                    f"Reduce the {u}s after the event and run the study again.")
        else:
            st.markdown(f"The same analysis on **{placebo.n_draws:,} samples of days without scheduled "
                        "news**. Each event moves by a random number of trading days, up to a year, "
                        "and events on the same date move together.")
            with st.container(border=True):
                st.plotly_chart(placebo_chart(placebo.path, u), width="stretch",
                                config=CHART_CONFIG, key="placebo_tab")
            st.dataframe(placebo.display_table(), hide_index=True, width="stretch")
            st.caption("The event-bar p-value is one-sided and the drift p-value is two-sided. λ has no "
                       "p-value: a value inside the placebo range is uninformative, not evidence of "
                       "an efficient market.")
            st.download_button("Download placebo test (CSV)",
                               placebo.table.to_csv(index_label="measure"),
                               f"{study.name}_placebo.csv", "text/csv")

if "Surprise comparison" in tabs:
    with tabs["Surprise comparison"]:
        comparison = res["surprise_comparison"]
        if comparison is None:
            st.info("The signed sample cannot be split into two groups at the median absolute EPS surprise.")
        else:
            st.markdown(f"The median absolute EPS surprise was **{comparison.cutoff:.2f}%**. "
                        "Events at the median are in the smaller group.")
            st.caption(" · ".join(f"{name} ({counts['n_events']} events, {counts['n_dates']} dates)"
                                 for name, counts in comparison.counts.iterrows()))
            with st.container(border=True):
                st.plotly_chart(surprise_car_chart(comparison.path, u), width="stretch", config=CHART_CONFIG)
            st.dataframe(comparison.display_table(), hide_index=True, width="stretch")
            st.caption("The bootstrap resamples the same trading dates for both groups. "
                       "Speed and drift share are calculated for draws with a positive total CAR "
                       "and a valid model fit.")
            if by_reaction:
                st.warning(f"{NO_LAMBDA} That also applies to both groups here.")
            if comparison.weak_signal:
                st.warning("Positive total CAR is uncertain in at least one group. "
                           "Interpret speed and drift-share comparisons with caution.")
            left, right = st.columns(2)
            left.download_button("Download surprise comparison (CSV)", comparison.metrics_csv(),
                                 f"{study.name}_size_comparison.csv", "text/csv")
            right.download_button("Download CAR paths (CSV)", comparison.path.to_csv(),
                                  f"{study.name}_size_car_paths.csv", "text/csv")

with t_method:
    readme = (PROJECT_DIR / "README.md").read_text(encoding="utf-8")
    start, end = readme.find("## The model"), readme.find("## Caveats")
    st.markdown(readme[start:end] if start >= 0 else readme)
    rest = readme[end:readme.find("## Ideas to extend")] if end >= 0 else ""
    if rest:
        st.markdown(rest)
