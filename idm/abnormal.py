"""Abnormal returns and the event panel.

Abnormal return  AR_t = r_t - E[r_t | no news].
Expected-return models (fit on an estimation window BEFORE the event, so the
event itself cannot contaminate the benchmark):

    "market": E[r_t] = alpha + beta * r_mkt,t   (single stocks; strips out market moves)
    "mean":   E[r_t] = mean(r) over estimation window  (market-wide events like FOMC,
              where "the market" is exactly what the news is moving)
    "raw":    E[r_t] = 0

Output is an *event panel*: one row per event, one column per relative bar
tau = -pre ... +post. Almost every diffusion metric is a function of this panel.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .events import bar_ends, locate_event


@dataclass
class EventPanel:
    ar: pd.DataFrame      # abnormal log returns, rows=event_id, cols=tau
    absz: pd.DataFrame    # |AR| / typical |AR| for that time-of-day slot (1.0 = normal activity)
    info: pd.DataFrame    # per-event metadata + model parameters

    @property
    def n(self) -> int:
        return len(self.ar)

    def subset(self, mask) -> "EventPanel":
        keep = self.ar.index[np.asarray(mask)]
        return EventPanel(self.ar.loc[keep], self.absz.loc[keep], self.info.loc[keep])


def align_returns(ret: pd.Series, model: str, mkt: pd.Series | None = None) -> pd.DataFrame:
    """Asset returns `r` beside market returns `m` (zero unless the market model is used)."""
    if model == "market":
        if mkt is None:
            raise ValueError("market model needs mkt returns")
        return pd.concat([ret.rename("r"), mkt.rename("m")], axis=1, join="inner").dropna()
    return ret.rename("r").to_frame().dropna().assign(m=0.0)


def build_panel(ret: pd.Series, events: pd.DataFrame, pre: int, post: int,
                est: tuple[int, int] = (-250, -30), model: str = "market",
                mkt: pd.Series | None = None, resolve_unknown: bool = True,
                min_est_frac: float = 0.8) -> EventPanel:
    """Build the abnormal-return panel for one asset.

    ret      log returns of the asset (naive NY index)
    events   DataFrame with at least event_id, time, time_known
    est      estimation window in bars relative to the event, e.g. (-250, -30)
    resolve_unknown
             if an event has an unknown time of day (Yahoo 00:00 stamp) it is
             either before the open (tau0 = that day) or after the close
             (tau0 = next day). Pick whichever of the two has the larger |AR|.
             This is standard practice but slightly inflates the tau=0 move.
    """
    df = align_returns(ret, model, mkt)
    idx = df.index
    ends = bar_ends(idx)
    slot = idx.time                      # time-of-day slot (single slot for daily data)
    r, m = df["r"].to_numpy(), df["m"].to_numpy()
    taus = np.arange(-pre, post + 1)
    est_len = est[1] - est[0]

    rows_ar, rows_z, rows_info = {}, {}, []
    for ev in events.itertuples(index=False):
        p0 = locate_event(idx, ev.time, ends)
        if p0 is None:
            continue
        lo, hi = p0 + est[0], p0 + est[1]
        if lo < 0 or p0 + post + 1 + 1 > len(idx):    # +1 spare for resolve_unknown shift
            continue

        # --- fit the expected-return model on the estimation window ---
        er, em = r[lo:hi], m[lo:hi]
        if len(er) < min_est_frac * est_len:
            continue
        if model == "market":
            beta, alpha = np.polyfit(em, er, 1)
        elif model == "mean":
            alpha, beta = er.mean(), 0.0
        else:
            alpha, beta = 0.0, 0.0
        est_ar = er - (alpha + beta * em)

        def ar_at(p):
            return r[p] - (alpha + beta * m[p])

        # --- resolve unknown announcement time ---
        shifted = False
        if resolve_unknown and not getattr(ev, "time_known", True):
            if abs(ar_at(p0 + 1)) > abs(ar_at(p0)):
                p0, shifted = p0 + 1, True

        win = np.arange(p0 - pre, p0 + post + 1)
        if win[0] < hi:            # estimation window must end before the event window
            continue
        ar = r[win] - (alpha + beta * m[win])

        # typical |AR| per time-of-day slot in the estimation window -> activity ratio
        est_slots = pd.Series(np.abs(est_ar), index=slot[lo:hi])
        base = est_slots.groupby(level=0).mean()
        denom = np.array([base.get(s, np.abs(est_ar).mean()) for s in slot[win]])

        rows_ar[ev.event_id] = ar
        rows_z[ev.event_id] = np.abs(ar) / denom
        rows_info.append({**ev._asdict(), "bar0": idx[p0], "alpha": alpha, "beta": beta,
                          "sigma": est_ar.std(ddof=1), "shifted": shifted})

    ar = pd.DataFrame.from_dict(rows_ar, orient="index", columns=taus)
    absz = pd.DataFrame.from_dict(rows_z, orient="index", columns=taus)
    info = pd.DataFrame(rows_info).set_index("event_id") if rows_info else pd.DataFrame()
    ar.columns.name = absz.columns.name = "tau"
    return EventPanel(ar, absz, info)


def concat_panels(panels: list[EventPanel]) -> EventPanel:
    panels = [p for p in panels if p.n]
    return EventPanel(pd.concat([p.ar for p in panels]),
                      pd.concat([p.absz for p in panels]),
                      pd.concat([p.info for p in panels]))
