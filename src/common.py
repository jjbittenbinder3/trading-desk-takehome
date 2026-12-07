"""
Shared maths, loaders and the fair-price engine used by every part of the review.

Facts measured from the data:

  * Books add their margin to each side equally ("additive vig"). With additive removal,
    BOOK_A and BOOK_B's moneyline and spread agree to within 0.03 points at a margin
    standard deviation of exactly 16.0, across every spread size. So SIG_M = 16.
  * The largest price skew at a total line is +/-1.04%, which is what half a point is
    worth when the total's standard deviation is about 19.3. So SIG_T = 19.3.
  * BOOK_C's moneyline leans ~0.5 pts toward the favourite versus its own spread, so we
    read every book's margin from its SPREAD and derive the win probability from that.
  * Each book = true line + its own slow noise. Noise size (points): A 0.5, B 0.9, C 1.5
    on the margin; 1.1 / 1.9 / 3.3 on the total. Weighting by 1/noise^2 gives ~70/22/8.
  * Our own price is the equal-weight average of the three books' no-vig prices, one
    second after any book ticks, plus 2.5% added to each side.
"""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "trading-desk-takehome" / "data"
OUT = ROOT / "output"
ANSWERS = ROOT / "answers"

SIG_M = 16.0          # sd of final home margin around its mean
SIG_T = 19.3          # sd of final total around its mean
BOOKS = ["BOOK_A", "BOOK_B", "BOOK_C"]
BOOK_W = {"BOOK_A": 0.70, "BOOK_B": 0.22, "BOOK_C": 0.08}
HALF_LIFE_MIN = 45.0  # recency weighting when averaging a book's recent ticks
LOOKBACK_MIN = 180.0  # never average further back than this
JUMP_M, JUMP_T = 2.0, 3.5   # single-tick move (pts) in A and B that marks a market event
OUR_VIG_SIDE = 0.025  # we add this to each side's probability

_N = NormalDist()
cdf = _N.cdf
ppf = np.vectorize(lambda p: _N.inv_cdf(min(max(float(p), 1e-9), 1 - 1e-9)))


# --------------------------------------------------------------------------- odds maths
def implied(american) -> np.ndarray:
    """American odds -> quoted (vig-in) probability."""
    a = np.asarray(american, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a < 0, -a / (-a + 100.0), 100.0 / (a + 100.0))


def decimal(american) -> np.ndarray:
    a = np.asarray(american, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a < 0, 1.0 + 100.0 / -a, 1.0 + a / 100.0)


def american_from_prob(p: float) -> int:
    """Quoted probability -> American odds, rounded to a whole number."""
    p = min(max(p, 0.0005), 0.9995)
    return int(round(-100 * p / (1 - p))) if p >= 0.5 else int(round(100 * (1 - p) / p))


def devig(q1, q2):
    """Additive vig removal: take the same amount off each side."""
    q1, q2 = np.asarray(q1, float), np.asarray(q2, float)
    return q1 - (q1 + q2 - 1.0) / 2.0


def read(path: Path, time_cols=("ts",)) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in time_cols:
        if c in df:
            df[c] = pd.to_datetime(df[c], utc=True).dt.tz_localize(None)
    return df


def add_fair(df: pd.DataFrame) -> pd.DataFrame:
    """Add each tick's implied mean home margin (m), mean total (t) and no-vig ML prob (p_ml)."""
    df["p_ml"] = devig(implied(df.ml_home), implied(df.ml_away))
    cover = devig(implied(df.spread_home), implied(df.spread_away))
    over = devig(implied(df.over), implied(df.under))
    df["m"] = -df.spread_line + SIG_M * ppf(cover)     # P(cover) = Phi((m + line)/sig)
    df["t"] = df.total_line + SIG_T * ppf(over)        # P(over)  = Phi((t - line)/sig)
    return df


# --------------------------------------------------------------------------- loaders (cached)
@lru_cache(maxsize=None)
def schedule() -> pd.DataFrame:
    return read(DATA / "schedule.csv", ("tip",)).set_index("game_id")


@lru_cache(maxsize=None)
def clean_odds() -> pd.DataFrame:
    path = OUT / "clean" / "odds_clean.csv"
    if not path.exists():
        raise SystemExit("Run src/clean_odds.py first (output/clean/odds_clean.csv is missing).")
    return add_fair(read(path)).sort_values("ts").reset_index(drop=True)


@lru_cache(maxsize=None)
def our_pre() -> pd.DataFrame:
    o = read(DATA / "our_prices.csv")
    return add_fair(o[o.phase == "pre"].copy()).sort_values("ts").reset_index(drop=True)


@lru_cache(maxsize=None)
def our_live() -> pd.DataFrame:
    o = read(DATA / "our_prices.csv")
    return o[o.phase == "live"].sort_values("ts").reset_index(drop=True)


@lru_cache(maxsize=None)
def news() -> pd.DataFrame:
    n = read(DATA / "news.csv").sort_values("ts").reset_index(drop=True)
    h = n.headline.str.upper()
    n["status"] = np.select([h.str.contains(r"\bOUT\b|WILL MISS"), h.str.contains("QUESTIONABLE"),
                             h.str.contains("WILL PLAY")], ["OUT", "QUESTIONABLE", "PLAYING"], "OTHER")
    return n


@lru_cache(maxsize=None)
def _series() -> dict:
    return {k: g.reset_index(drop=True) for k, g in clean_odds().groupby(["book", "game_id"])}


def book_ticks(book: str, game: str) -> pd.DataFrame | None:
    return _series().get((book, game))


# --------------------------------------------------------------------------- market events
@lru_cache(maxsize=None)
def events() -> pd.DataFrame:
    """Moments when the market re-priced a game, whether or not news explained it.

    Trigger: BOOK_A and BOOK_B each move >= JUMP_M margin points or >= JUMP_T total points in a
    single tick, same direction, within 20 minutes. (A's normal tick-to-tick change is ~0.2 / 0.5
    points, so these are 7+ standard deviations.) BOOK_C alone never triggers: it jumps too often.

    t_known is when WE could first have known: the news timestamp if an OUT item on that game
    preceded the move by under 30 minutes, otherwise the moment the first book jumped.
    Each book's react_ts is its own first tick at the new level (>= 50% of the move).
    """
    od, nw, sched = clean_odds(), news(), schedule()
    rows = []
    for game in sched.index:
        a, b = book_ticks("BOOK_A", game), book_ticks("BOOK_B", game)
        if a is None or b is None:
            continue
        ja = a.assign(d_m=a.m.diff(), d_t=a.t.diff())
        jb = b.assign(d_m=b.m.diff(), d_t=b.t.diff())
        ja = ja[(ja.d_m.abs() >= JUMP_M) | (ja.d_t.abs() >= JUMP_T)]
        jb = jb[(jb.d_m.abs() >= JUMP_M) | (jb.d_t.abs() >= JUMP_T)]
        for x in ja.itertuples():
            near = jb[(jb.ts - x.ts).abs() <= pd.Timedelta(minutes=20)]
            if near.empty:
                continue
            y = near.iloc[0]
            same = ((abs(x.d_m) >= JUMP_M and x.d_m * y["d_m"] > 0) or
                    (abs(x.d_t) >= JUMP_T and x.d_t * y["d_t"] > 0))
            if not same:
                continue
            t_first = min(x.ts, y["ts"])
            pre_m, pre_t = x.m - x.d_m, x.t - x.d_t
            d_m, d_t = x.d_m, x.d_t
            react = {"BOOK_A": x.ts, "BOOK_B": y["ts"]}
            c = book_ticks("BOOK_C", game)
            react["BOOK_C"] = pd.NaT
            if c is not None:
                cb = c[c.ts < t_first]
                base = cb.iloc[-1] if len(cb) else None
                after = c[c.ts > t_first]
                if base is not None and len(after):
                    # progress along the dominant metric of the move
                    if abs(d_m) / JUMP_M >= abs(d_t) / JUMP_T:
                        frac = (after.m - base.m) / d_m
                    else:
                        frac = (after.t - base.t) / d_t
                    hit = after[frac >= 0.5]
                    if len(hit):
                        react["BOOK_C"] = hit.ts.iloc[0]
                elif len(after):
                    react["BOOK_C"] = after.ts.iloc[0]
            n = nw[(nw.game_id == game) & (nw.status == "OUT") & (nw.ts <= t_first) &
                   (nw.ts >= t_first - pd.Timedelta(minutes=30))]
            announced = len(n) > 0
            t_known = n.ts.iloc[-1] if announced else t_first
            last_react = max(v for v in react.values() if pd.notna(v))
            tip = sched.loc[game, "tip"]
            rows.append(dict(
                game_id=game, t_known=t_known, t_first_book=t_first, announced=announced,
                label=n.headline.iloc[-1] if announced else "Unannounced market move (nothing in news feed)",
                player_id=n.player_id.iloc[-1] if announced else None,
                team=n.team.iloc[-1] if announced else None,
                d_margin=d_m, d_total=d_t, pre_margin=pre_m, pre_total=pre_t,
                react_A=react["BOOK_A"], react_B=react["BOOK_B"], react_C=react["BOOK_C"],
                # our price is an equal blend, so it is only fully moved once the slowest book moves
                our_caught_ts=min(last_react + pd.Timedelta(seconds=1), tip), tip=tip))
    ev = pd.DataFrame(rows).sort_values("t_known").reset_index(drop=True)
    ev.insert(0, "event_id", [f"E{i + 1}" for i in range(len(ev))])
    return ev


# --------------------------------------------------------------------------- fair price at a moment
def fair_at(game: str, ts: pd.Timestamp, detail: bool = False):
    """Best estimate of the fair line for `game` using ONLY information available at `ts`.

    For each book: a recency-weighted average (half-life HALF_LIFE_MIN) of its ticks in the last
    LOOKBACK_MIN minutes, never reaching back across a market event. A book that has not yet
    reacted to an event we already know about is excluded as stale. Books are then combined
    with BOOK_W. Returns dict(margin, total, home_p, books_used) or None if no book is usable
    (e.g. news is out and nobody has re-priced yet).
    """
    ev = events()
    ev = ev[(ev.game_id == game) & (ev.t_known <= ts)]
    last = ev.iloc[-1] if len(ev) else None
    est, used, rows = {}, [], []
    for b in BOOKS:
        s = book_ticks(b, game)
        if s is None:
            continue
        lo = ts - pd.Timedelta(minutes=LOOKBACK_MIN)
        if last is not None:
            r = last[f"react_{b[-1]}"]
            if pd.isna(r) or r > ts:
                continue                      # stale: hasn't re-priced yet
            lo = max(lo, r)
        w = s[(s.ts >= lo) & (s.ts <= ts)]
        if w.empty:
            if last is not None:
                continue
            w = s[s.ts <= ts].tail(1)         # quiet book: fall back to its last price
            if w.empty:
                continue
        # time-weighted: each tick holds until the next one, with exponential recency decay
        t_end = np.append(w.ts.values[1:], np.datetime64(ts))
        dur = (t_end - w.ts.values) / np.timedelta64(1, "s") + 1.0
        age = (np.datetime64(ts) - w.ts.values) / np.timedelta64(1, "m")
        wt = dur * 0.5 ** (age / HALF_LIFE_MIN)
        est[b] = (float(np.average(w.m, weights=wt)), float(np.average(w.t, weights=wt)))
        used.append(b)
        rows.append(dict(book=b, margin=est[b][0], total=est[b][1], ticks=len(w),
                         last_tick_age_min=float(age[-1]), weight=BOOK_W[b]))
    if not used:
        return None
    wsum = sum(BOOK_W[b] for b in used)
    m = sum(BOOK_W[b] * est[b][0] for b in used) / wsum
    t = sum(BOOK_W[b] * est[b][1] for b in used) / wsum
    out = dict(margin=m, total=t, home_p=cdf(m / SIG_M), books_used=",".join(x[-1] for x in used))
    if detail:
        for r in rows:
            r["weight"] = r["weight"] / wsum
        out["detail"] = rows
    return out


def straight_prob(market: str, selection: str, line, fair: dict) -> float:
    """Fair probability a straight (ml / spread / total) bet wins. `line` is from the bet side's view."""
    if market == "ml":
        return fair["home_p"] if selection == "home" else 1 - fair["home_p"]
    if market == "spread":
        z = (fair["margin"] + line) / SIG_M if selection == "home" else (line - fair["margin"]) / SIG_M
        return cdf(z)
    if market == "total":
        p_over = cdf((fair["total"] - line) / SIG_T)
        return p_over if selection == "over" else 1 - p_over
    return float("nan")


def fmt_secs(s) -> str:
    if s is None or not np.isfinite(s):
        return "never"
    s = int(round(s))
    if s >= 3600:
        return f"{s // 3600}h{s % 3600 // 60:02d}m"
    return f"{s // 60}m{s % 60:02d}s"


def money(x: float) -> str:
    return f"{'-' if x < 0 else ''}${abs(x):,.0f}"
