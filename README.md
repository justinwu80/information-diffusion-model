# Information Diffusion Model (IDM)

An interactive event-study dashboard for exploring how quickly prices absorb
earnings announcements and Federal Reserve decisions. Compare signed abnormal
returns, estimate adjustment speed, inspect lagged regressions, and export results.

**[Open the live dashboard](https://information-diffusion-model.streamlit.app/)**

![Four analysis charts showing signed abnormal returns, a partial-adjustment fit, lagged slopes, and abnormal activity for a simulated market](assets/simulation-preview.png)

*Example results from the simulation that opens in the dashboard.*

## Run locally

From the repository root, with Python 3.12 or newer:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501). The first view runs on synthetic
returns with a known adjustment speed λ. Use **Study controls** to change the
simulation or switch to **Earnings** or **FOMC**, then select **Run analysis**.
Market studies fetch data from Yahoo Finance. Use **Data & exports** for event
metadata, abnormal returns, CAR paths, and speed-metric CSVs.

For earnings, enable **Compare by EPS surprise size** before running the study.
The **Surprise comparison** tab shows each group's signed CAR path, adjustment
speed λ and drift share, plus bootstrap confidence intervals for the differences.

## Command line

```bash
python run_simulation.py           # 1. check the estimators recover a KNOWN speed
python run_earnings.py             # 2. 60 large caps, ~3,330 earnings events, daily, + placebo test
python run_earnings.py --sign reaction
python run_earnings.py --compare-surprises
python run_fomc.py                 # 3. FOMC -> SPY, TLT, GLD, UUP, daily (2015-2026)
python run_fomc.py --freq 1h       #    hourly, last ~2 years only (Yahoo limit)
pytest -q                          # offline tests (timing rules + estimator recovery)
```

Each run writes `output/<name>/` with `diffusion.png`, `car_path.csv`,
`speed_metrics.csv`, `lagged_regressions.csv`, `event_panel_ar.csv`, `events.csv`.
Market studies also write `placebo.csv` and `placebo_path.csv`. In reaction-signed runs
(`--sign reaction` and all FOMC runs), ignore the λ, half-life, IPT and drift-share rows of
`speed_metrics.csv`: they are biased toward instant adjustment.
Prices and earnings calendars are cached in `data/cache/`, so pass `--refresh` to re-download.
In `car_path.csv`, `car` starts at the first pre-event bar. The `car_rebased`
columns match the chart, which anchors each event's CAR to zero at τ = −1.
When both groups are available, the comparison flag saves to an output folder
ending in `_size_comparison` and adds `surprise_comparison.csv` and
`surprise_car_paths.csv`.

## Deploy from GitHub

1. Push the project to a GitHub repository. The included `.gitignore` excludes
   the virtual environment, cached market data, and generated reports.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io) with GitHub.
   Select the repository and branch, then set the main file path to `app.py`.
3. Deploy the app and add the resulting `streamlit.app` URL to the repository's
   **About** section. [Streamlit deployment guide](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app/deploy)

The included GitHub Actions workflow runs `pytest` on pushes and pull requests.
To run the same suite locally, install `requirements-dev.txt` and run `python -m pytest`.

## The model

**1. Abnormal returns.** `AR_t = r_t − E[r_t]` using log returns, with the
expected return fit on an estimation window *before* the event:
- market model `α + β·r_SPY` for single stocks (strips out market-wide moves)
- constant mean for FOMC (the market *is* what FOMC moves)

**2. Event panel.** One row per event, one column per bar `τ = −pre … +post`
(`τ = 0` is the first bar that contains the news). Everything below is computed from this table.

**3. Partial adjustment (the diffusion model).** After news, the price closes a
fraction λ of the remaining gap to its new value each bar:

```
p_τ − p_{τ−1} = λ · (V − p_{τ−1})      ⇒      CAR(0..k) = A · (1 − (1−λ)^(k+1))
```

λ = 1 means instant incorporation. Half-life = ln(0.5)/ln(1−λ) bars. Fit on the
mean *signed* CAR (signed by surprise direction so good and bad news don't cancel).

**4. Lagged regressions** (the core "lagged analysis"):

```
AR_{i, τ=k} = a_k + b_k · x_i + ε        for k = 0, 1, …, K
```

- `x` = earnings surprise (rank-scored to [−0.5, 0.5]) → `b_k` = top-minus-bottom surprise return at lag k
- `x` = event-bar AR (FOMC / `--sign reaction`) → `b_k` = fraction of the day-0 move added (b>0) or given back (b<0) at lag k

Efficient market: `b_k ≈ 0` for all k ≥ 1. Positive `b_k` means underreaction
(e.g. post-earnings-announcement drift), negative means overreaction. Under
partial adjustment `b_k ∝ λ(1−λ)^k`, so cumulating the slopes gives a second,
regression-based λ estimate.

For earnings, the CAR bands and lagged regressions use standard errors clustered
by the trading date of τ = 0. The speed bootstrap resamples those dates and keeps
all events from each sampled date together. Point estimates still weight each
event equally. The lagged-regression CSV includes 95% confidence limits and,
for earnings, the number of trading dates in each fit. FOMC and simulation use
event-level resampling and HC1 regression standard errors.
[Cluster-robust inference reference](https://facultysites.dss.ucdavis.edu/research/Cameron_Miller_JHR_2015_February.pdf)

**5. Other speed measures**
| metric | meaning | instant | slow |
|---|---|---|---|
| IPT | area under CAR(0..k)/CAR(0..K) | 1 | ~0.5 |
| drift share | CAR(1..K)/CAR(0..K) | 0 | → 1 |
| activity half-life | decay of \|AR\| relative to normal for that time of day | small | large |
| signed pre-event CAR | anticipation / leakage | 0 | ≠ 0 |

λ, IPT and drift share are reported only when events are signed by an independent
surprise. Signing by the first reaction counts ordinary noise at τ = 0 as absorbed
news and pushes λ toward 1. Those runs report the placebo comparison and later drift instead.

**6. Earnings comparison.** The median absolute EPS surprise in the signed
sample sets the cutoff. Events at the cutoff go into the smaller group. The
comparison holds that cutoff fixed and resamples the same trading dates for both
groups, retaining any same-date events in each draw. The reported difference is
larger minus smaller. Speed and drift-share intervals use draws with a positive
total signed CAR and a valid fit. The comparison reports the number of usable
draws for each metric.

**7. Placebo test.** Every market study is repeated on days without scheduled news.
Each event moves by a random number of trading days (up to a year either way),
keeps its asset and time of day, and avoids windows near known events. Events on
the same date move together. The study then compares:
- **event-bar move:** is it larger than on ordinary days? If not, the sample cannot show
  how quickly news was absorbed.
- **later drift:** is its t-statistic more extreme than on ordinary days?
- **λ:** shown for context only. A value inside the placebo range is uninformative.

## What the data shows (Dec 2026)

- **Simulation:** when events are signed by a surprise measure, both λ estimators track the truth
  closely (at λ = 0.1 they average 0.100 and 0.099). Signed by the first reaction, the same
  markets give 0.55 on average.
- **Large-cap earnings, signed by EPS surprise (daily, 60 companies):** the event bar moves 72 bp
  in the direction of the surprise, against about −1 bp on placebo days (p < 0.01). λ = 0.88
  (95% CI 0.68 to 1.00), with **no significant drift** over days 1–20 (t = 1.0, placebo p = 0.40).
  At daily resolution most of the surprise is priced in on the first day.
- **Large-cap earnings, signed by reaction (daily, 60 companies):** the event bar moves 386 bp,
  4.1× the placebo days. There is a small continuation of +0.12 of the event-bar move over
  days 1–20 (t = 4.2 with date clustering, placebo p < 0.01).
- **FOMC (daily):** GLD and UUP move more than on ordinary days (p < 0.01). **SPY and TLT do not**
  (p = 0.11 and 0.20), so this sample says little about how fast they absorb the news. No asset
  shows significant later drift. SPY's average 5-day return before meetings is about +20 bp
  above its mean (compare the pre-FOMC drift literature).
- **FOMC (hourly, 23 meetings):** all four assets move more than at the same hour on other days
  (p = 0.03 for SPY, p < 0.01 for the rest). The sample is too small to say much about later drift.

## Caveats (worth understanding, not just ignoring)

- **Sampling frequency bounds what you can see.** With daily bars, anything faster
  than a day looks "instant" (λ = 1). FOMC news is priced in seconds to minutes, so to
  measure that you need 1-minute or tick data (Yahoo keeps only 7 days of 1m bars).
- **Ratio metrics (λ, IPT, drift share) divide by CAR(0..K).** If that total isn't
  clearly > 0 they are noise. The report flags this. The hourly FOMC sample (N≈23) hits it.
- **Signing by reaction** makes τ=0 positive by construction. Post-event bars are
  still a fair test (their noise is independent of the τ=0 sign), but read the τ=0 bar
  only against its placebo.
- **The placebo test is approximate.** On simulated noise its 5% event-bar test gave false
  alarms about 5% of the time with constant volatility and about 9% with strong volatility
  clustering (200 samples each), so treat p-values near 0.05 with care. It needs room between events:
  long windows (over about 30 days for quarterly earnings) leave no placebo days.
- **Overlapping event windows.** Date clustering accounts for shared shocks
  among earnings events whose first reaction bar falls on the same trading day.
  Events on different dates can still have overlapping return windows. Inference
  can also be unstable with few distinct trading dates.
- **Bootstrap CIs run slightly narrow.** In simulation the 95% percentile-bootstrap CI for λ
  covered the true value ~90–92% of the time (60 samples each at λ = 0.25 and 0.6). Treat them as roughly 90% intervals.
  Any single simulated sample can still miss the truth (try seeds in the app).
- **Survivorship:** the default tickers are today's large caps.
- **Yahoo EPS "surprise %"** blows up when the estimate is near zero, which is why it is rank-scored.
- **Unknown announcement times** (Yahoo stamps 00:00) are resolved by choosing the larger
  |AR| of day d or d+1. The current ticker list has none.
- FOMC dates are hard-coded in `idm/events.py`. Verify them against federalreserve.gov.

## Ideas to extend

1. **Cross-sectional speed:** do small caps, low-analyst-coverage, or low-volume stocks
   adjust slower? Split the panel (`panel.subset`) and compare λ (Hong, Lim & Stein 2000).
2. **Attention:** are Friday announcements or busy-earnings-day announcements incorporated more slowly?
   (DellaVigna & Pollet 2009, Hirshleifer, Lim & Teoh 2009)
3. **A real FOMC surprise:** fed funds futures / 2y yield change in a 30-minute window
   (Kuttner 2001, Gürkaynak-Sack-Swanson 2005) in place of the asset's own reaction.
4. **Cross-asset lead-lag:** regress SPY's AR at τ=k on TLT's AR at τ=0.
5. **Abnormal volume** alongside abnormal |AR|.
6. **Higher frequency:** run `--freq 1h` on earnings to see the opening-hour price discovery.

## Code map

```
app.py             Streamlit web app
idm/studies.py     builds an Earnings / FOMC / Simulation study (shared by app + CLI)
idm/charts.py      interactive Plotly charts for the app
idm/data.py        Yahoo download + cache, naive-NY timestamps, log returns
idm/events.py      FOMC calendar, earnings calendar, event-time → bar mapping
idm/abnormal.py    expected-return models → EventPanel (ar, |AR| ratio, info)
idm/diffusion.py   CAR path, partial-adjustment fit, IPT, lagged regressions, bootstrap
idm/comparison.py earnings surprise-size groups, CAR paths and bootstrap contrasts
idm/placebo.py     the same analysis on matched days without news
idm/simulate.py    synthetic events with known λ (and optional leakage)
idm/plots.py       4-panel figure
idm/report.py      compute() for the app; analyze() prints + saves for the CLI
tests/             offline pytest suite
```
