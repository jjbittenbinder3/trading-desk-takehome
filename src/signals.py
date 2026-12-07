"""
Bet-level and account-level signals shared by Parts 2, 3 and 5.

bet_table() returns one row per weekend bet with:
  * fair_p / ev      - fair chance the bet wins and the customer's expected return per $1 staked,
                       using ONLY information that existed when the bet was struck
  * ev_close         - the same against the fair closing line (straight pre-match bets)
  * event windows    - was our price stale because of injury news or a market move?
  * glitch window    - was our moneyline contradicting our own spread (the swapped feed)?
  * live timing      - seconds until the next score reached our feed, and for whom
The table is cached at output/review/bet_table.csv; delete it (or pass force=True) to rebuild.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
import pandas as pd

import common as c
import sim

REVIEW = c.OUT / "review"
CO_BET_SECONDS = 120        # two accounts "bet together" if same game/market/side within this
CO_BET_MIN = 3              # ...at least this many times
COURTSIDE_SECONDS = 10.0    # a live bet this close before its own side scores is suspicious
SIM_N = 50_000


# ----------------------------------------------------------------------------- loaders
@lru_cache(maxsize=None)
def bets() -> pd.DataFrame:
    b = c.read(c.DATA / "bets.csv")
    a = pd.read_csv(c.DATA / "accounts.csv", parse_dates=["signup_date"])
    return b.merge(a, on="account_id", how="left")


@lru_cache(maxsize=None)
def legs() -> pd.DataFrame:
    return pd.read_csv(c.DATA / "bet_legs.csv")


@lru_cache(maxsize=None)
def history() -> pd.DataFrame:
    h = c.read(c.DATA / "account_history.csv")
    h["clv"] = c.decimal(h.odds_taken) / c.decimal(h.closing_odds) - 1     # >0 = beat the closing price
    return h


@lru_cache(maxsize=None)
def game_events() -> pd.DataFrame:
    return c.read(c.DATA / "game_events.csv").sort_values("ts").reset_index(drop=True)


# ----------------------------------------------------------------------------- fair price at bet time
def fair_or_next(game: str, ts) -> tuple[dict | None, bool]:
    """Fair line at ts. If news is out and no book has re-priced yet, use the first re-price
    (flagged True): at the time we knew the direction of the move but not yet its size."""
    f = c.fair_at(game, ts)
    if f is not None:
        return f, False
    ev = c.events()
    ev = ev[(ev.game_id == game) & (ev.t_known <= ts)]
    if ev.empty:
        return None, False
    e = ev.iloc[-1]
    first = min(x for x in (e.react_A, e.react_B, e.react_C) if pd.notna(x))
    return c.fair_at(game, first + pd.Timedelta(seconds=1)), True


def event_window(game: str, ts):
    """(event_id, 'stale' | 'before', seconds since we could have known / until the first book moved)."""
    ev = c.events()
    for e in ev[ev.game_id == game].itertuples():
        if e.t_known <= ts <= e.our_caught_ts:
            return e.event_id, "stale", (ts - e.t_known).total_seconds()
        if e.t_first_book - pd.Timedelta(minutes=10) <= ts < e.t_known:
            return e.event_id, "before", (e.t_first_book - ts).total_seconds()
    return None, None, np.nan


@lru_cache(maxsize=None)
def glitch_windows() -> pd.DataFrame:
    """Stretches where our own moneyline disagreed with our own spread by more than 10 points of
    win probability. Our spread and moneyline should always tell the same story."""
    o = c.our_pre().copy()
    o["p_from_spread"] = [c.cdf(m / c.SIG_M) for m in o.m]
    o["gap"] = o.p_ml - o.p_from_spread
    o["bad"] = o.gap.abs() > 0.10
    rows = []
    for g, d in o.groupby("game_id"):
        d = d.reset_index(drop=True)
        d["next_ts"] = d.ts.shift(-1)
        run = (d.bad != d.bad.shift()).cumsum()
        for _, r in d[d.bad].groupby(run):
            rows.append(dict(game_id=g, start=r.ts.iloc[0], end=r.next_ts.iloc[-1],
                             cheap_side="home" if r.gap.mean() < 0 else "away",
                             our_p_home=r.p_ml.mean(), spread_says=r.p_from_spread.mean()))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- live bets
def live_table() -> pd.DataFrame:
    """Every in-play bet: how long until the next event hit our feed, and did it favour the bettor?"""
    b = bets()
    b = b[b.phase == "live"].copy()
    ge, ol, sched = game_events(), c.our_live(), c.schedule()
    rows = []
    for r in b.itertuples():
        g = ge[(ge.game_id == r.game_id) & (ge.ts > r.ts)]
        side_team = sched.loc[r.game_id, r.selection]
        nxt = g.iloc[0] if len(g) else None
        o = ol[ol.game_id == r.game_id]
        after = o[o.ts > (nxt.ts if nxt is not None else r.ts)]
        p_after = np.nan
        if nxt is not None and len(after):
            a = after.iloc[0]
            ph = float(c.devig(c.implied(a.ml_home), c.implied(a.ml_away)))
            p_after = ph if r.selection == "home" else 1 - ph
        secs = (nxt.ts - r.ts).total_seconds() if nxt is not None else np.nan
        own = bool(nxt is not None and nxt.event == "score" and nxt.team == side_team)
        rows.append(dict(bet_id=r.bet_id, secs_to_next_event=secs, next_event_own_score=own,
                         next_event_points=(nxt.points if own else 0), p_after_event=p_after,
                         courtside_hit=own and secs <= COURTSIDE_SECONDS))
    return pd.DataFrame(rows)


def courtside_accounts(lt: pd.DataFrame | None = None) -> pd.DataFrame:
    """Accounts whose live bets land just before their own side scores far more often than chance."""
    from math import comb
    b = bets()
    lt = live_table() if lt is None else lt
    x = lt.merge(b[["bet_id", "account_id", "stake", "book_pnl"]], on="bet_id")
    base = x.courtside_hit.mean()
    g = x.groupby("account_id").agg(live_bets=("bet_id", "size"), hits=("courtside_hit", "sum"),
                                    live_stake=("stake", "sum"), live_pnl=("book_pnl", "sum"),
                                    median_secs=("secs_to_next_event", "median"))
    # how surprising is it if everyone else's hit rate applied to this account?
    others = (x.courtside_hit.sum() - g.hits) / (len(x) - g.live_bets).clip(lower=1)
    g["baseline"] = others
    g["p_value"] = [sum(comb(int(n), k) * p ** k * (1 - p) ** (n - k) for k in range(int(h), int(n) + 1))
                    for n, h, p in zip(g.live_bets, g.hits, others)]
    g["overall_rate"] = base
    return g.sort_values("p_value")


# ----------------------------------------------------------------------------- linked accounts
def co_bets() -> pd.DataFrame:
    """Pairs of accounts that placed the same pick within CO_BET_SECONDS of each other, history + weekend."""
    h = history()[["account_id", "ts", "game_id", "market", "selection", "stake"]]
    b = bets()
    w = b.assign(market=np.where(b.phase == "live", "live_ml", b.market))[
        ["account_id", "ts", "game_id", "market", "selection", "stake"]]
    a = pd.concat([h, w], ignore_index=True)
    a = a[a.market.isin(["ml", "spread", "total", "live_ml"]) & a.selection.notna()].sort_values("ts")
    rows = []
    for _, d in a.groupby(["game_id", "market", "selection"]):
        if d.account_id.nunique() < 2:
            continue
        t = d.ts.values.astype("datetime64[ms]").astype(np.int64) / 1000.0
        acc, stk = d.account_id.values, d.stake.values
        for i in range(len(d)):
            j = i + 1
            while j < len(d) and t[j] - t[i] <= CO_BET_SECONDS:
                if acc[i] != acc[j]:
                    x, y = sorted((acc[i], acc[j]))
                    rows.append((x, y, t[j] - t[i], stk[i] + stk[j]))
                j += 1
    p = pd.DataFrame(rows, columns=["a", "b", "gap", "stake"])
    return p.groupby(["a", "b"]).agg(co_bets=("gap", "size"), median_gap_s=("gap", "median"),
                                     stake=("stake", "sum")).reset_index()


def linked_groups() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Accounts that repeatedly bet the same pick within two minutes of each other.

    Chance check: each pair's count is compared with what we would expect if the two accounts
    simply bet the same games independently. Returns (members, pairs)."""
    pairs = co_bets()
    pairs = pairs[pairs.co_bets >= CO_BET_MIN].copy()
    parent: dict[str, str] = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for r in pairs.itertuples():
        parent[find(r.a)] = find(r.b)
    acc = pd.read_csv(c.DATA / "accounts.csv").set_index("account_id")
    comp: dict[str, list] = {}
    for x in parent:
        comp.setdefault(find(x), []).append(x)
    rows = []
    for i, members in enumerate(sorted(comp.values(), key=lambda m: (-len(m), sorted(m)[0]))):
        for m in sorted(members):
            rows.append(dict(group=i + 1, account_id=m, size=len(members), region=acc.region.get(m),
                             signup_date=acc.signup_date.get(m)))
    return pd.DataFrame(rows), pairs


def clusters(seconds: int = 60, min_accounts: int = 3) -> pd.DataFrame:
    """Weekend bursts: >= min_accounts different accounts on the same pick within `seconds`."""
    b = bets()
    b = b[(b.phase == "pre") & b.market.isin(["ml", "spread", "total"])].sort_values("ts")
    rows, cid = [], 0
    for key, d in b.groupby(["game_id", "market", "selection", "line"], dropna=False):
        d = d.reset_index(drop=True)
        i = 0
        while i < len(d):
            j = i
            while j + 1 < len(d) and (d.ts[j + 1] - d.ts[j]).total_seconds() <= seconds:
                j += 1
            blk = d.iloc[i:j + 1]
            if blk.account_id.nunique() >= min_accounts:
                cid += 1
                for r in blk.itertuples():
                    rows.append(dict(cluster=cid, bet_id=r.bet_id, account_id=r.account_id,
                                     cluster_accounts=blk.account_id.nunique(), cluster_stake=blk.stake.sum(),
                                     cluster_span_s=(blk.ts.max() - blk.ts.min()).total_seconds()))
            i = j + 1
    return pd.DataFrame(rows, columns=["cluster", "bet_id", "account_id", "cluster_accounts", "cluster_stake",
                                       "cluster_span_s"])


# ----------------------------------------------------------------------------- the bet table
def _props_and_sgps(b: pd.DataFrame) -> pd.DataFrame:
    """Simulated win probability for every prop and same-game parlay, at the fair line of the moment."""
    L = legs()
    x = b[b.market.isin(["prop", "sgp"])].copy()
    states = {}
    for r in x.itertuples():
        f, later = fair_or_next(r.game_id, min(r.ts, c.schedule().loc[r.game_id, "tip"]))
        out = sim.outs_at(r.game_id, r.ts)
        key = (r.game_id, int(round(f["margin"])), int(round(f["total"])), out)
        states.setdefault(key, []).append((r, f, later))
    rows = []
    for (game, m, t, out), items in sorted(states.items(), key=lambda kv: (kv[0][0], kv[0][1], kv[0][2], len(kv[0][3]))):
        s = sim.game_sim(game, dict(margin=float(m), total=float(t)), out, n=SIM_N)
        for r, f, later in items:
            if r.market == "prop":
                ll = [dict(market="prop", selection=r.selection, line=r.line, player_id=r.player_id, stat=r.stat)]
            else:
                ll = L[L.bet_id == r.bet_id].to_dict("records")
            p = sim.joint_prob(s, ll)
            singles = [sim.joint_prob(s, [l]) for l in ll]
            rows.append(dict(bet_id=r.bet_id, fair_p=p, n_legs=len(ll), p_if_independent=float(np.prod(singles)),
                             fair_margin=f["margin"], fair_total=f["total"], books_used=f["books_used"],
                             fair_from_first_reprice=later, players_out=",".join(sorted(out)),
                             leg_on_out_player=any(l.get("player_id") in out for l in ll)))
    return pd.DataFrame(rows)


def build_bet_table() -> pd.DataFrame:
    b = bets().copy()
    sched = c.schedule()
    b["tip"] = b.game_id.map(sched.tip)
    b["dec"] = c.decimal(b.price)
    b["days_since_signup"] = (b.ts.dt.normalize() - b.signup_date).dt.days

    # straight pre-match
    rows = []
    for r in b[(b.phase == "pre") & b.market.isin(["ml", "spread", "total"])].itertuples():
        f, later = fair_or_next(r.game_id, r.ts)
        fc = c.fair_at(r.game_id, r.tip)
        rows.append(dict(bet_id=r.bet_id, fair_p=c.straight_prob(r.market, r.selection, r.line, f),
                         p_close=c.straight_prob(r.market, r.selection, r.line, fc),
                         fair_margin=f["margin"], fair_total=f["total"], books_used=f["books_used"],
                         fair_from_first_reprice=later))
    straight = pd.DataFrame(rows)
    ps = _props_and_sgps(b)
    lt = live_table()
    live = lt.rename(columns={"p_after_event": "fair_p"})

    cols = ["bet_id", "fair_p", "p_close", "fair_margin", "fair_total", "books_used", "fair_from_first_reprice",
            "n_legs", "p_if_independent", "players_out", "leg_on_out_player", "secs_to_next_event",
            "next_event_own_score", "next_event_points", "courtside_hit"]
    parts = [d.reindex(columns=cols) for d in (straight, ps, live)]
    t = b.merge(pd.concat(parts, ignore_index=True), on="bet_id", how="left")
    t["ev"] = t.fair_p * t.dec - 1
    t["ev_close"] = t.p_close * t.dec - 1
    t["expected_cost"] = t.stake * t.ev                       # what the bet was worth to the customer
    w = [event_window(g, ts) for g, ts in zip(t.game_id, t.ts)]
    t["event_id"], t["event_phase"], t["event_secs"] = zip(*w)
    gw = glitch_windows()
    t["in_glitch"] = False
    for g in gw.itertuples():
        m = (t.game_id == g.game_id) & (t.phase == "pre") & (t.ts >= g.start) & (t.ts <= g.end)
        t.loc[m, "in_glitch"] = True
    cl = clusters()
    t = t.merge(cl.drop(columns="account_id"), on="bet_id", how="left")
    return t.drop(columns=["dec"])


def bet_table(force: bool = False) -> pd.DataFrame:
    path = REVIEW / "bet_table.csv"
    if path.exists() and not force:
        t = pd.read_csv(path, parse_dates=["ts", "tip", "signup_date"])
        return t
    REVIEW.mkdir(parents=True, exist_ok=True)
    t = build_bet_table()
    t.to_csv(path, index=False)
    return pd.read_csv(path, parse_dates=["ts", "tip", "signup_date"])
