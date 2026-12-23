"""Run every metric on a study.

compute()  -> pure results dict (used by the Streamlit app)
analyze()  -> compute + print summary + save tables and PNG (used by the CLI scripts)
"""
from __future__ import annotations

from pathlib import Path

from .comparison import compare_surprise_sizes
from .diffusion import (activity_decay, bootstrap_speed, car_path, lagged_regressions,
                        lambda_from_lags, signed)
from .placebo import run_placebo
from .studies import Study

OUT_DIR = Path(__file__).resolve().parent.parent / "output"

NO_LAMBDA = ("Speed λ is not reported: signing events by their own first reaction makes "
             "ordinary noise look like instant adjustment.")
NO_SIGNAL = ("The event-bar move is not clearly larger than on days without news, so this "
             "sample cannot show how quickly the news was absorbed.")


def compute(study: Study, n_boot: int = 500, *, compare_surprises: bool = False) -> dict:
    panel, K = study.panel, study.K
    sar = signed(panel.ar, study.sign)
    clusters = study.clusters
    path_df = car_path(sar, clusters=clusters)
    speed = bootstrap_speed(sar, K, n_boot=n_boot, clusters=clusters)
    lags = lagged_regressions(panel.ar, study.x, K, clusters=clusters)
    act = activity_decay(panel.absz.loc[sar.index], K)
    result = {
        "n": len(sar),
        "n_clusters": clusters.reindex(sar.index).nunique() if clusters is not None else None,
        "path": path_df,
        "speed": speed,
        "lags": lags,
        "act": act,
        "reg": lambda_from_lags(lags, K),
        # ratio metrics divide by CAR(0..K); if that total isn't clearly > 0 they are noise
        "unreliable": not (speed.loc["car_0_K", "ci_lo"] > 0),
        "pre_signed": path_df.loc[-1, "car"] if -1 in path_df.index else float("nan"),
        "pre_unsigned": panel.ar.loc[sar.index, :-1].sum(axis=1).mean(),
    }
    result["placebo"] = None if study.placebo is None else run_placebo(
        study.placebo, panel.ar, study.sign, study.x, K, by_reaction=study.x_is_return,
        clusters=clusters, n_draws=n_boot)
    if compare_surprises:
        if clusters is None or "surprise_pct" not in panel.info:
            raise ValueError("The surprise-size comparison requires an earnings study.")
        result["surprise_comparison"] = compare_surprise_sizes(
            sar, panel.info["surprise_pct"], clusters, K, n_boot=n_boot)
    return result


def analyze(study: Study, n_boot: int = 500, *, compare_surprises: bool = False) -> dict:
    from .plots import diffusion_figure

    res = compute(study, n_boot, compare_surprises=compare_surprises)
    comparison = res.get("surprise_comparison")
    suffix = "_size_comparison" if comparison is not None else ""
    out = OUT_DIR / f"{study.name}{suffix}"
    out.mkdir(parents=True, exist_ok=True)
    res["path"].to_csv(out / "car_path.csv")
    res["speed"].to_csv(out / "speed_metrics.csv")
    res["lags"].to_csv(out / "lagged_regressions.csv")
    study.panel.ar.to_csv(out / "event_panel_ar.csv")
    study.panel.info.to_csv(out / "events.csv")
    if res["placebo"] is not None:
        res["placebo"].table.to_csv(out / "placebo.csv", index_label="measure")
        res["placebo"].path.to_csv(out / "placebo_path.csv")
    if comparison is not None:
        (out / "surprise_comparison.csv").write_text(comparison.metrics_csv(), encoding="utf-8")
        comparison.path.to_csv(out / "surprise_car_paths.csv")
    diffusion_figure(out / "diffusion.png", f"{study.title}   (N={res['n']} events)",
                     res["path"], res["speed"]["estimate"].to_dict(), res["lags"], res["act"],
                     study.K, unit=study.unit, x_label=study.x_label,
                     b_scale=1.0 if study.x_is_return else 1e4, unreliable=res["unreliable"],
                     placebo=res["placebo"], by_reaction=study.x_is_return)
    print_summary(study, res)
    print(f"\nSaved -> {out}")
    return res


def print_summary(study: Study, res: dict) -> None:
    unit, path_df, speed = study.unit, res["path"], res["speed"]
    for line in study.log:
        print(line)
    print(f"\n=== {study.title} ===  N={res['n']} events, K={study.K} {unit}s")
    if res["n_clusters"] is not None:
        print(f"Earnings inference clusters events by event-bar trading date "
              f"({res['n_clusters']} dates in the signed sample).")
    print(f"pre-event CAR, signed (anticipation of the news direction): "
          f"{res['pre_signed']*1e4:7.1f} bp")
    print(f"pre-event CAR, unsigned (e.g. pre-FOMC drift):              "
          f"{res['pre_unsigned']*1e4:7.1f} bp")
    print(f"event-bar signed AR (tau=0):        {path_df.loc[0,'mean_ar']*1e4:7.1f} bp "
          f"(t={path_df.loc[0,'t_ar']:.2f})")
    fmt = speed.loc[["car_0_K"]].copy() if study.x_is_return else speed.copy()
    fmt.loc[fmt.index.isin(["car_0_K", "pa_A"])] *= 1e4
    fmt = fmt.rename(index={"car_0_K": "car_0_K (bp)", "pa_A": "pa_A (bp)"})
    print("\nTotal move (bootstrap 95% CI):" if study.x_is_return
          else "\nSpeed metrics (bootstrap 95% CI):")
    print(fmt.round(3).to_string())
    if study.x_is_return:
        print(f"  {NO_LAMBDA}")
    elif res["unreliable"]:
        print("  The confidence interval does not establish a positive CAR(0..K). "
              "Interpret λ, half-life, IPT and drift share with caution.")
    reg, act = res["reg"], res["act"]
    if not study.x_is_return:
        print(f"\nRegression-based λ (from cumulative lagged slopes): {reg['reg_lambda']:.3f}, "
              f"half-life {reg['reg_half_life_bars']:.2f} {unit}s")
    placebo = res["placebo"]
    if placebo is not None:
        print(f"\nPlacebo test ({placebo.n_draws} samples of matched days without news):")
        print(placebo.display_table().to_string(index=False))
        if not placebo.has_signal:
            print(f"  {NO_SIGNAL}")
    elif study.placebo is not None:
        print("\nPlacebo test unavailable: no window this long fits between events.")
    print(f"\nActivity half-life: {act['act_half_life_bars']:.2f} {unit}s; "
          f"pre-event activity ratio {act['pre_ratio']:.2f}")
    print(f"\nLagged regressions  AR(tau=k) = a + b*{study.x_label}:")
    show = res["lags"].copy()
    if not study.x_is_return:
        in_bp = ["b", "se", "ci_lo", "ci_hi"]
        show[in_bp] *= 1e4
        show = show.rename(columns={c: f"{c} (bp)" for c in in_bp})
    print(show.astype(float).to_string(float_format=lambda v: f"{v:.3f}"))
    if "surprise_comparison" in res:
        comparison = res["surprise_comparison"]
        print("\nEarnings comparison by surprise size")
        if comparison is None:
            print("The signed sample cannot be split into two groups at the median absolute EPS surprise.")
            return
        print(f"Median absolute EPS surprise {comparison.cutoff:.2f}%. "
              "Events at the median go in the smaller group.")
        for name, counts in comparison.counts.iterrows():
            print(f"{name} ({counts['n_events']} events over {counts['n_dates']} trading dates)")
        print(comparison.display_table().to_string(index=False))
        if study.x_is_return:
            print(f"{NO_LAMBDA} That also applies to both groups here.")
        if comparison.weak_signal:
            print("Positive total CAR is uncertain in at least one group. "
                  "Interpret speed and drift-share comparisons with caution.")
