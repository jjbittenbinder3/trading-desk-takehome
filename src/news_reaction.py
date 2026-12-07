#!/usr/bin/env python3
"""
News -> line reaction tracker.

For every item in news.csv this script:

  1. Measures how far the market moved on the news. The "market" is the MEDIAN of
     the three reference books, so one frozen or wild book can't fake or hide a move.
  2. Measures how long each reference book, and our own price, took to react
     (time to cover 50% and 75% of the move), and counts frozen ticks: updates
     that arrived after the news but still carried the pre-news price.
  3. Finds pre-match bets that beat the move: bets on the side the news helped,
     at a price that is +EV against the post-news fair line. Each bet also carries
     its EV against the PRE-news line, so you can see the edge came from the news.
  4. Flags prop and SGP exposure the news created. Our props are set once at the
     open and never move, so they stay stale until tip.
  5. Rolls the flagged bets up by account, and lists account pairs that keep
     turning up in the same news windows.

Usage:
    venv/bin/python src/news_reaction.py
    venv/bin/python src/news_reaction.py --data trading-desk-takehome/data --out output/news

Assumptions (all overridable with flags):
    --sigma-margin 16.0  SD of final home margin around its mean, used to turn
                         a spread line + price into a cover probability.
    --sigma-total  19.3  Same for the game total.
    Both are measured from this league's 40 completed games and match the
    values in common.py.  Vig is removed additively (same amount off each
    side), again as in common.py.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from rich import box
from rich.console import Console, Group
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

BOOKS = ["BOOK_A", "BOOK_B", "BOOK_C"]
SOURCES = BOOKS + ["OURS"]
_N = NormalDist()
_ppf = np.vectorize(lambda p: _N.inv_cdf(min(max(p, 1e-6), 1 - 1e-6)))
_cdf = np.vectorize(_N.cdf)


# --------------------------------------------------------------------------- odds math
def implied(american) -> np.ndarray:
    a = np.asarray(american, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a < 0, -a / (-a + 100.0), 100.0 / (a + 100.0))


def decimal(american) -> np.ndarray:
    a = np.asarray(american, dtype=float)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(a < 0, 1.0 + 100.0 / -a, 1.0 + a / 100.0)


def add_fair_columns(df: pd.DataFrame, sig_m: float, sig_t: float) -> pd.DataFrame:
    """No-vig probabilities, plus the implied mean home margin and mean total."""
    ph, pa = implied(df.ml_home), implied(df.ml_away)
    sh, sa = implied(df.spread_home), implied(df.spread_away)
    po, pu = implied(df.over), implied(df.under)
    df["ml_overround"] = ph + pa
    df["sp_overround"] = sh + sa
    df["tot_overround"] = po + pu
    # Additive vig removal: take the same amount off each side (as common.devig).
    df["home_p"] = ph - (ph + pa - 1.0) / 2.0
    cover_p = sh - (sh + sa - 1.0) / 2.0
    over_p = po - (po + pu - 1.0) / 2.0
    # spread_line is the home line: home covers if margin + line > 0.
    # P(cover) = Phi((mu + line)/sigma)  =>  mu = -line + sigma * Phi^-1(P(cover))
    df["mu_margin"] = -df.spread_line + sig_m * _ppf(cover_p)
    # P(over) = Phi((mu - line)/sigma)   =>  mu = line + sigma * Phi^-1(P(over))
    df["mu_total"] = df.total_line + sig_t * _ppf(over_p)
    return df


def sane(df: pd.DataFrame) -> pd.Series:
    """Rows whose prices make sense as a two-way market (vig between -1% and +15%)."""
    ok = df[["ml_home", "ml_away", "spread_line", "spread_home", "spread_away",
             "total_line", "over", "under"]].notna().all(axis=1)
    for c in ["ml_overround", "sp_overround", "tot_overround"]:
        ok &= df[c].between(0.99, 1.15)
    return ok


# --------------------------------------------------------------------------- loading
def read(path: Path, time_cols=("ts",)) -> pd.DataFrame:
    df = pd.read_csv(path)
    for c in time_cols:
        if c in df:
            df[c] = pd.to_datetime(df[c], utc=True).dt.tz_localize(None)
    return df


def load(data: Path, sig_m: float, sig_t: float):
    news = read(data / "news.csv")
    sched = read(data / "schedule.csv", ("tip",)).set_index("game_id")
    bets = read(data / "bets.csv")
    legs = pd.read_csv(data / "bet_legs.csv")
    accounts = pd.read_csv(data / "accounts.csv").set_index("account_id")
    hist = read(data / "account_history.csv")
    players = pd.concat([pd.read_csv(data / "players.csv")[["player_id", "player", "team"]],
                        pd.read_csv(data / "box_scores.csv")[["player_id", "player", "team"]]])
    players = players.drop_duplicates("player_id").set_index("player_id")
    player_team, player_name = players.team, players.player.to_dict()

    odds = add_fair_columns(read(data / "odds.csv"), sig_m, sig_t)
    ours = read(data / "our_prices.csv")
    ours = add_fair_columns(ours[ours.phase == "pre"].copy(), sig_m, sig_t)
    ours["book"] = "OURS"

    prices = pd.concat([odds, ours], ignore_index=True)
    ok = sane(prices)
    dropped = prices[~ok].groupby("book").size()
    prices = prices[ok].sort_values("ts")

    series = {k: g.reset_index(drop=True) for k, g in prices.groupby(["book", "game_id"])}
    return dict(news=news, sched=sched, bets=bets, legs=legs, accounts=accounts,
                hist=hist, player_team=player_team, player_name=player_name,
                series=series, dropped=dropped)


# --------------------------------------------------------------------------- helpers
METRICS = ["home_p", "mu_margin", "mu_total"]


def asof(s: pd.DataFrame | None, t: pd.Timestamp) -> pd.Series | None:
    """The source's price row in force at time t (last tick at or before t)."""
    if s is None:
        return None
    i = s.ts.searchsorted(t, side="right") - 1
    return s.iloc[i] if i >= 0 else None


def consensus(series, game, t, window: pd.Timedelta) -> pd.Series:
    """Median across books of each book's average over (t - window, t].
    A book with no tick in the window contributes its last price before t.
    Averaging damps tick noise; the median stops one stale/wild book moving the result."""
    rows = []
    for b in BOOKS:
        s = series.get((b, game))
        if s is None:
            continue
        w = s[(s.ts > t - window) & (s.ts <= t)]
        if len(w):
            rows.append(w[METRICS].mean())
        else:
            r = asof(s, t)
            if r is not None:
                rows.append(r[METRICS].astype(float))
    if not rows:
        return pd.Series(np.nan, index=METRICS)
    return pd.DataFrame(rows).astype(float).median()


def reaction(s, t0, t_end, metric, base, delta, caught_up):
    """Seconds after t0 until source s covered 50% / `caught_up` of `delta` on `metric`,
    and how many of its ticks before reaching 50% still showed the pre-news value."""
    if s is None or base is None or not np.isfinite(delta) or delta == 0:
        return np.nan, np.nan, np.nan
    sub = s[(s.ts > t0) & (s.ts <= t_end)]
    frac = (sub[metric] - base[metric]) / delta
    t50 = sub.ts[frac >= 0.5]
    t90 = sub.ts[frac >= caught_up]
    t50 = t50.iloc[0] if len(t50) else None
    t90 = t90.iloc[0] if len(t90) else None
    before = sub if t50 is None else sub[sub.ts < t50]
    frozen = int((before[["ml_home", "ml_away", "spread_line", "total_line"]]
                  == base[["ml_home", "ml_away", "spread_line", "total_line"]]).all(axis=1).sum())
    secs = lambda t: (t - t0).total_seconds() if t is not None else np.nan
    return secs(t50), secs(t90), frozen


def status_of(headline: str) -> str:
    h = headline.upper()
    if "OUT" in h or "WILL MISS" in h:
        return "OUT"
    if "QUESTIONABLE" in h:
        return "QUESTIONABLE"
    if "WILL PLAY" in h:
        return "PLAYING"
    return "OTHER"


def fair_prob(bet, post, sig_m, sig_t) -> float:
    """Post-news fair probability that this (straight) bet wins."""
    if bet.market == "ml":
        return post.home_p if bet.selection == "home" else 1 - post.home_p
    if bet.market == "spread":
        L = bet.line  # line from the bet side's view
        if bet.selection == "home":
            return _N.cdf((post.mu_margin + L) / sig_m)
        return _N.cdf((L - post.mu_margin) / sig_m)
    if bet.market == "total":
        p_over = _N.cdf((post.mu_total - bet.line) / sig_t)
        return p_over if bet.selection == "over" else 1 - p_over
    return np.nan


def fmt_secs(s) -> str:
    if not np.isfinite(s):
        return "never"
    s = int(round(s))
    if s >= 3600:
        return f"{s // 3600}h{s % 3600 // 60:02d}m"
    return f"{s // 60}m{s % 60:02d}s"


def fmt_tip(mins: float) -> str:
    return f"{mins / 60:.1f}h" if mins < 48 * 60 else f"{mins / 1440:.1f}d"


# --------------------------------------------------------------------------- main analysis
def analyse(d, a):
    news, sched, series = d["news"], d["sched"], d["series"]
    bets, legs, player_team = d["bets"], d["legs"], d["player_team"]
    pre_bets = bets[bets.phase == "pre"]

    reaction_rows, flagged = [], []
    news = news.sort_values("ts").reset_index(drop=True)

    for idx, n in news.iterrows():
        g, t0 = n.game_id, n.ts
        if g not in sched.index:
            continue
        tip = sched.loc[g, "tip"]
        status = status_of(n.headline)
        nxt = news[(news.game_id == g) & (news.ts > t0)].ts.min()
        t_settle = min(t0 + pd.Timedelta(minutes=a.settle_min), tip - pd.Timedelta(seconds=1))
        if pd.notna(nxt):
            t_settle = min(t_settle, nxt - pd.Timedelta(milliseconds=1))

        win_td = pd.Timedelta(minutes=a.smooth_min)
        pre = consensus(series, g, t0, win_td)
        post = consensus(series, g, t_settle, win_td)
        delta = post - pre
        side_cand = abs(delta.home_p) >= a.min_prob_move or abs(delta.mu_margin) >= a.min_pts_move
        total_cand = abs(delta.mu_total) >= a.min_total_move

        row = dict(news_id=idx, ts=t0, game_id=g, tip=tip, mins_to_tip=(tip - t0).total_seconds() / 60,
                   team=n.team, player_id=n.player_id, player=n.player, status=status,
                   headline=n.headline,
                   pre_home_p=pre.home_p, post_home_p=post.home_p, d_home_p=delta.home_p,
                   pre_margin=pre.mu_margin, post_margin=post.mu_margin, d_margin=delta.mu_margin,
                   pre_total=pre.mu_total, post_total=post.mu_total, d_total=delta.mu_total)

        settle_s = (t_settle - t0).total_seconds()
        material = {}
        for tag, metric, cand in [("side", "home_p", side_cand), ("total", "mu_total", total_cand)]:
            confirmed = 0
            for src in SOURCES:
                s = series.get((src, g))
                base = asof(s, t0)
                r50, r90, frozen = (reaction(s, t0, tip, metric, base, delta[metric], a.caught_up)
                                    if cand else (np.nan,) * 3)
                row[f"{src}_{tag}_t50_s"] = r50
                row[f"{src}_{tag}_tcaught_s"] = r90
                row[f"{src}_{tag}_frozen_ticks"] = frozen
                row[f"{src}_{tag}_has_prices"] = s is not None
                if src in BOOKS and np.isfinite(r50) and r50 <= settle_s:
                    confirmed += 1
            row[f"{tag}_books_confirming"] = confirmed
            material[tag] = cand and confirmed >= a.min_books
        side_move, total_move = material["side"], material["total"]
        row["side_move"], row["total_move"] = side_move, total_move

        # Our exposure: from the news until our price had covered `caught_up` of the move.
        # If it never did within the settle window, we call the window the settle window.
        exposure_end = t0
        for tag in [t for t in ("side", "total") if material[t]]:
            r = row[f"OURS_{tag}_tcaught_s"]
            end = t0 + pd.Timedelta(seconds=r) if np.isfinite(r) and r <= settle_s else t_settle
            exposure_end = max(exposure_end, end)
        row["our_exposure_s"] = (exposure_end - t0).total_seconds()
        reaction_rows.append(row)

        if not (side_move or total_move):
            continue

        # ---- straight bets (ml / spread / total) that beat the move
        lo = t0 - pd.Timedelta(minutes=a.lookback_min)
        hi = min(exposure_end + pd.Timedelta(minutes=a.grace_min), tip)
        win = pre_bets[(pre_bets.game_id == g) & (pre_bets.ts >= lo) & (pre_bets.ts < hi)]
        home_helped = delta.home_p > 0
        over_helped = delta.mu_total > 0
        for b in win.itertuples():
            base = dict(news_id=idx, news_ts=t0, game_id=g, headline=n.headline, bet_id=b.bet_id,
                        bet_ts=b.ts, secs_after_news=(b.ts - t0).total_seconds(),
                        account_id=b.account_id, market=b.market, selection=b.selection,
                        line=b.line, player_id=b.player_id, stat=b.stat, price=b.price,
                        stake=b.stake, result=b.result, book_pnl=b.book_pnl)
            if b.market in ("ml", "spread", "total"):
                if b.market == "total":
                    if not total_move or (b.selection == "over") != over_helped:
                        continue
                else:
                    if not side_move or (b.selection == "home") != home_helped:
                        continue
                p_post = fair_prob(b, post, a.sigma_margin, a.sigma_total)
                p_pre = fair_prob(b, pre, a.sigma_margin, a.sigma_total)
                dec = float(decimal(b.price))
                ev_post, ev_pre = p_post * dec - 1, p_pre * dec - 1
                if ev_post < a.min_ev:
                    continue
                flagged.append(base | dict(kind="beat_line", fair_p_pre=p_pre, fair_p_post=p_post,
                                           ev_pre=ev_pre, ev_post=ev_post, ev_dollars=ev_post * b.stake))
            elif b.market == "sgp":
                bl = legs[legs.bet_id == b.bet_id]
                on_side = (((bl.market.isin(["ml", "spread"])) & side_move &
                            ((bl.selection == "home") == home_helped)) |
                           ((bl.market == "total") & total_move &
                            ((bl.selection == "over") == over_helped)) |
                           (bl.player_id == n.player_id))
                if b.ts >= t0 and on_side.any():
                    flagged.append(base | dict(kind="sgp_news_leg",
                                               note=f"{int(on_side.sum())}/{len(bl)} legs on news side"))

        # ---- props: ours never move, so after an OUT they are stale until tip
        if status == "OUT":
            props = bets[(bets.game_id == g) & (bets.market == "prop")]
            for b in props.itertuples():
                rec = dict(news_id=idx, news_ts=t0, game_id=g, headline=n.headline, bet_id=b.bet_id,
                           bet_ts=b.ts, secs_after_news=(b.ts - t0).total_seconds(),
                           account_id=b.account_id, market=b.market, selection=b.selection,
                           line=b.line, player_id=b.player_id, stat=b.stat, price=b.price,
                           stake=b.stake, result=b.result, book_pnl=b.book_pnl)
                if b.player_id == n.player_id:
                    flagged.append(rec | dict(kind="prop_on_player_ruled_out",
                                              note="placed BEFORE news" if b.ts < t0 else "placed after news"))
                elif b.ts >= t0 and player_team.get(b.player_id) == n.team:
                    flagged.append(rec | dict(kind="teammate_prop_after_out",
                                              note="our prop line never re-priced"))

    rx = pd.DataFrame(reaction_rows)
    fb = pd.DataFrame(flagged)
    if len(fb):
        # one row per bet: prefer the event the bet came AFTER, then the most recent one
        fb["_after"] = fb.secs_after_news >= 0
        fb = (fb.sort_values(["_after", "news_ts"], ascending=[False, False])
                .drop_duplicates("bet_id").drop(columns="_after")
                .sort_values(["news_ts", "bet_ts"]).reset_index(drop=True))
    return rx, fb


def account_rollup(fb, d):
    if fb.empty:
        return pd.DataFrame(), pd.DataFrame()
    hist_med = d["hist"].groupby("account_id").stake.median()
    hist_n = d["hist"].groupby("account_id").size()
    all_med = d["bets"].groupby("account_id").stake.median()

    def agg(g):
        beat = g[g.kind == "beat_line"]
        after = beat[beat.secs_after_news >= 0]
        return pd.Series(dict(
            n_news_events=g.news_id.nunique(),
            n_flagged=len(g),
            n_beat_line=len(beat),
            n_beat_after_news=len(after),
            n_beat_before_news=len(beat) - len(after),
            n_sgp=(g.kind == "sgp_news_leg").sum(),
            n_props=g.kind.str.contains("prop").sum(),
            flagged_stake=g.stake.sum(),
            beat_ev_dollars=beat.ev_dollars.sum() if len(beat) else 0.0,
            their_pnl=-g.book_pnl.sum(),
            median_secs_after_news=after.secs_after_news.median() if len(after) else np.nan,
            median_flagged_stake=g.stake.median(),
            games=",".join(sorted(g.game_id.unique())),
        ))

    acc = fb.groupby("account_id").apply(agg, include_groups=False)
    acc["hist_bets"] = hist_n.reindex(acc.index).fillna(0).astype(int)
    acc["hist_median_stake"] = hist_med.reindex(acc.index)
    acc["weekend_median_stake"] = all_med.reindex(acc.index)
    acc["stake_multiple_vs_hist"] = acc.median_flagged_stake / acc.hist_median_stake
    acc["max_bet"] = d["accounts"].max_bet.reindex(acc.index)
    # After-news bets are the evidence of reacting faster than us; pre-news ones are weaker.
    acc["_after"] = acc.n_beat_after_news + acc.n_sgp
    acc = acc.sort_values(["_after", "beat_ev_dollars", "flagged_stake"], ascending=False).drop(columns="_after")

    # accounts that keep turning up in the same news windows, after the news, on the news side
    after = fb[(fb.secs_after_news >= 0) & fb.kind.isin(["beat_line", "sgp_news_leg"])]
    ev_accts = after.groupby("news_id").account_id.apply(lambda s: sorted(set(s)))
    pairs = {}
    for nid, accts in ev_accts.items():
        for i in range(len(accts)):
            for j in range(i + 1, len(accts)):
                pairs.setdefault((accts[i], accts[j]), []).append(nid)
    pr = pd.DataFrame([dict(account_a=k[0], account_b=k[1], shared_events=len(v),
                            news_ids=",".join(map(str, v))) for k, v in pairs.items()])
    if len(pr):
        pr = pr[pr.shared_events >= 2].sort_values("shared_events", ascending=False)
    return acc.reset_index(), pr


# --------------------------------------------------------------------------- reporting
KIND_LABEL = {
    "teammate_prop_after_out": "Teammate prop after OUT",
    "prop_on_player_ruled_out": "Prop on player later ruled OUT",
    "sgp_news_leg": "SGP with a leg on the news side",
}


def money(x: float) -> str:
    return f"{'-' if x < 0 else ''}${abs(x):,.0f}"


def our_pnl(x: float) -> Text:
    """book_pnl is from our side: green if we won, red if we lost."""
    return Text(("+" if x > 0 else "") + money(x), style="green" if x >= 0 else "bold red")


def ev_text(x: float) -> Text:
    """EV to the bettor: positive is bad for us."""
    if not np.isfinite(x):
        return Text("–", style="dim")
    return Text(f"{x:+.1%}", style="bold red" if x >= 0.05 else "red" if x > 0 else "green")


def speed(s: float, has_prices: bool = True) -> Text:
    """Reaction time, coloured: <=1 min fast, <=5 min ok, slower is a problem."""
    if not has_prices:
        return Text("no prices", style="dim")
    if not np.isfinite(s):
        return Text("never", style="bold red")
    style = "green" if s <= 60 else "yellow" if s <= 300 else "bold red"
    return Text(fmt_secs(s), style=style)


def when(secs: float) -> Text:
    """Bet time relative to the news."""
    if secs < 0:
        return Text(f"{fmt_secs(-secs)} before", style="cyan")
    return Text(f"+{fmt_secs(secs)}", style="bold magenta" if secs <= 300 else "magenta")


def bet_label(r, sched, names) -> str:
    home, away = sched.loc[r.game_id, ["home", "away"]]
    team = home if r.selection == "home" else away
    price = f"{int(r.price):+d}"
    if r.market == "ml":
        return f"{team} ML {price}"
    if r.market == "spread":
        return f"{team} {r.line:+g} @ {price}"
    if r.market == "total":
        return f"{r.selection.title()} {r.line:g} @ {price}"
    if r.market == "prop":
        return f"{names.get(r.player_id, r.player_id)} {r.stat} {r.selection} {r.line:g} @ {price}"
    return f"SGP @ {price}"


def move_text(r, sched) -> Text:
    home, away = sched.loc[r.game_id, ["home", "away"]]
    t = Text()
    if r.side_move:
        fav = home if r.d_home_p > 0 else away
        t.append(f"{home} win {r.pre_home_p:.1%} → {r.post_home_p:.1%} ", style="bold")
        t.append(f"({r.d_home_p * 100:+.1f} pp, {fav} +{abs(r.d_margin):.1f} pts)")
    if r.total_move:
        if len(t):
            t.append("   ")
        t.append(f"Total {r.pre_total:.1f} → {r.post_total:.1f} ", style="bold")
        t.append(f"({r.d_total:+.1f})")
    return t


def move_short(r, sched) -> str:
    home = sched.loc[r.game_id, "home"]
    out = []
    if r.side_move:
        out.append(f"{home} win {r.pre_home_p:.0%}→{r.post_home_p:.0%}")
    if r.total_move:
        out.append(f"total {r.d_total:+.1f}")
    return " · ".join(out)


def print_report(rx, fb, acc, pr, d, a):
    con = Console() if sys.stdout.isatty() else Console(width=170)
    sched = d["sched"]
    names = d["player_name"]
    dropped = d["dropped"]
    moved = rx[rx.side_move | rx.total_move]

    # ---------------------------------------------------------------- header
    con.print()
    con.print(Panel(
        Text.assemble(
            ("News → line reaction\n", "bold"),
            (f"{len(rx)} news items · {len(moved)} moved the market · "
             f"{(fb.kind == 'beat_line').sum() if len(fb) else 0} straight bets beat the move · "
             f"{len(fb[fb.kind != 'beat_line']) if len(fb) else 0} SGP/prop bets exposed\n", ""),
            (f"Move = median of 3 books ({a.smooth_min:.0f}-min avg), read {a.settle_min:.0f} min after news, "
             f"confirmed by ≥{a.min_books} books.  Bet flagged if on the news side and EV ≥ {a.min_ev:.0%} "
             f"vs post-news fair.  Malformed ticks dropped: "
             + (", ".join(f"{k} {v}" for k, v in dropped.items()) if len(dropped) else "none"), "dim"),
        ),
        box=box.HEAVY, border_style="blue"))

    # ---------------------------------------------------------------- 1. every news item
    t = Table(title="Every news item", title_style="bold", box=box.SIMPLE_HEAD, header_style="bold",
              title_justify="left", pad_edge=False)
    t.add_column("#", justify="right", style="dim")
    t.add_column("Published (UTC)")
    t.add_column("Game")
    t.add_column("To tip", justify="right")
    t.add_column("Headline")
    t.add_column("Market reaction", no_wrap=True)
    for r in rx.itertuples():
        home, away = sched.loc[r.game_id, ["home", "away"]]
        game = f"{r.game_id} {away}@{home}"
        tip = fmt_tip(r.mins_to_tip)
        if r.side_move or r.total_move:
            reaction = Text(move_short(r, sched), style="bold")
            style = ""
        else:
            reaction = Text(f"no confirmed move ({max(r.side_books_confirming, r.total_books_confirming)}/3 books)",
                            style="dim")
            style = "dim"
        t.add_row(str(r.news_id), f"{r.ts:%a %H:%M:%S}", game, tip, r.headline, reaction, style=style)
    con.print(t)

    # ---------------------------------------------------------------- 2. a card per real move
    con.rule("[bold]News that moved the market")
    for r in moved.itertuples():
        parts = [move_text(r, sched)]

        # how fast each source reacted
        rt = Table(box=box.SIMPLE, header_style="bold", pad_edge=False)
        rt.add_column("Source")
        tags = [tg for tg, on in (("side", r.side_move), ("total", r.total_move)) if on]
        for tg in tags:
            rt.add_column(f"{'Moneyline/spread' if tg == 'side' else 'Total'}: 50% moved", justify="right")
        rt.add_column(f"Caught up ({a.caught_up:.0%})", justify="right")
        rt.add_column("Stale ticks after news", justify="right")
        for src in SOURCES:
            has = getattr(r, f"{src}_{tags[0]}_has_prices")
            cells = [speed(getattr(r, f"{src}_{tg}_t50_s"), has) for tg in tags]
            caught = max(getattr(r, f"{src}_{tg}_tcaught_s") for tg in tags)
            frozen = max(getattr(r, f"{src}_{tg}_frozen_ticks") for tg in tags)
            fz = Text("–", style="dim") if not np.isfinite(frozen) or frozen == 0 else \
                Text(f"{int(frozen)}", style="bold red")
            name = Text("OURS", style="bold") if src == "OURS" else Text(src)
            rt.add_row(name, *cells, speed(caught, has), fz)
        parts.append(rt)

        if not getattr(r, f"OURS_{tags[0]}_has_prices"):
            exp = Text.assemble(("Our exposure window: ", "bold"),
                                ("n/a, we haven't priced this game yet. Open it at the post-news line.", "yellow"))
        else:
            exp = Text.assemble(("Our exposure window: ", "bold"),
                                (fmt_secs(r.our_exposure_s), "bold red" if r.our_exposure_s > 300 else "yellow"),
                                (f"  (news → our price covered {a.caught_up:.0%} of the move)", "dim"))
        parts.append(exp)

        ev = fb[fb.news_id == r.news_id] if len(fb) else fb
        beat = ev[ev.kind == "beat_line"] if len(ev) else ev
        other = ev[ev.kind != "beat_line"] if len(ev) else ev
        if len(beat):
            aft, bef = beat[beat.secs_after_news >= 0], beat[beat.secs_after_news < 0]
            parts.append(Text())
            for label, g in [("After news, before we moved", aft), (f"Up to {a.lookback_min:.0f} min before news", bef)]:
                line = Text.assemble((f"{label}: ", "bold"), f"{len(g)} bets · {money(g.stake.sum())} staked · "
                                     "EV to bettors ", (money(g.ev_dollars.sum()), "red"), " · our P&L ")
                line.append_text(our_pnl(g.book_pnl.sum()))
                parts.append(line)
            show = beat[(beat.secs_after_news >= 0) | (beat.stake >= a.show_min_stake)]
            hidden = len(beat) - len(show)
            bt = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
            for col, j in [("ID", "left"), ("When", "right"), ("Account", "left"), ("Bet", "left"),
                           ("Stake", "right"), ("EV pre-news", "right"), ("EV post-news", "right"),
                           ("Our P&L", "right")]:
                bt.add_column(col, justify=j)
            for b in show.itertuples():
                bt.add_row(b.bet_id, when(b.secs_after_news), b.account_id, bet_label(b, sched, names),
                           money(b.stake), ev_text(b.ev_pre), ev_text(b.ev_post), our_pnl(b.book_pnl))
            parts.append(bt)
            if hidden:
                parts.append(Text(f"+ {hidden} smaller pre-news bets under {money(a.show_min_stake)} "
                                  "(see news_flagged_bets.csv)", style="dim"))
        else:
            parts += [Text(), Text("No bets beat this move.", style="green")]

        if len(other):
            parts.append(Text())
            ot = Table(title="SGP / prop exposure", title_justify="left", title_style="bold",
                       box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
            for col, j in [("ID", "left"), ("When", "right"), ("Account", "left"), ("Bet", "left"),
                           ("Why flagged", "left"), ("Stake", "right"), ("Our P&L", "right")]:
                ot.add_column(col, justify=j)
            for b in other.itertuples():
                why = KIND_LABEL.get(b.kind, b.kind)
                if isinstance(b.note, str) and b.kind != "teammate_prop_after_out":
                    why += f" ({b.note})"
                ot.add_row(b.bet_id, when(b.secs_after_news), b.account_id, bet_label(b, sched, names),
                           why, money(b.stake), our_pnl(b.book_pnl))
            parts.append(ot)

        home, away = sched.loc[r.game_id, ["home", "away"]]
        con.print(Panel(Group(*parts),
                        title=f"[bold][{r.news_id}] {r.ts:%a %H:%M:%S} · {r.game_id} {away}@{home} · "
                              f"{fmt_tip(r.mins_to_tip)} to tip",
                        subtitle=r.headline, subtitle_align="left", title_align="left",
                        border_style="red" if len(beat) else "green", padding=(1, 2, 0, 2)))

    # ---------------------------------------------------------------- 3. accounts
    if len(acc):
        top = acc[(acc.n_beat_after_news + acc.n_sgp > 0) | (acc.flagged_stake >= a.show_min_stake)]
        at = Table(title=f"Accounts that beat the news ({len(top)} shown, {len(acc)} in news_accounts.csv)",
                   title_style="bold", title_justify="left", box=box.SIMPLE_HEAD, header_style="bold",
                   caption="Usual stake = median stake before this weekend. "
                           "Speed = median time from news to their bet.",
                   caption_justify="left", caption_style="dim", pad_edge=False)
        for col, j in [("Account", "left"), ("Events", "right"), ("Beat after news", "right"),
                       ("Beat before news", "right"), ("SGP / props", "right"), ("Staked", "right"),
                       ("EV to them", "right"), ("Their P&L", "right"), ("Speed", "right"),
                       ("Usual stake", "right"), ("× usual", "right"), ("Max bet", "right"), ("Games", "left")]:
            at.add_column(col, justify=j)
        for r in top.itertuples():
            n_after = int(r.n_beat_after_news)
            mult = r.stake_multiple_vs_hist
            at.add_row(
                Text(r.account_id, style="bold" if r.n_news_events >= 2 else ""),
                Text(str(int(r.n_news_events)), style="bold red" if r.n_news_events >= 2 else ""),
                Text(str(n_after), style="bold red" if n_after else "dim"),
                Text(str(int(r.n_beat_before_news)), style="" if r.n_beat_before_news else "dim"),
                Text(f"{int(r.n_sgp)} / {int(r.n_props)}", style="" if r.n_sgp + r.n_props else "dim"),
                money(r.flagged_stake),
                Text(money(r.beat_ev_dollars), style="red") if r.n_beat_line else Text("–", style="dim"),
                Text(("+" if r.their_pnl > 0 else "") + money(r.their_pnl),
                     style="bold red" if r.their_pnl > 0 else "green"),
                speed(r.median_secs_after_news) if np.isfinite(r.median_secs_after_news) else Text("–", style="dim"),
                Text("new account", style="yellow") if not np.isfinite(r.hist_median_stake) else money(r.hist_median_stake),
                Text("–", style="dim") if not np.isfinite(mult) else
                Text(f"{mult:.1f}×", style="yellow" if mult >= 2 else ""),
                money(r.max_bet),
                r.games,
            )
        con.print()
        con.print(at)

    if len(pr):
        ptab = Table(title="Account pairs that beat the line after 2+ of the same news items",
                     title_style="bold", title_justify="left", box=box.SIMPLE_HEAD, header_style="bold")
        for c in ["Account A", "Account B", "Shared events", "News ids"]:
            ptab.add_column(c)
        for r in pr.itertuples():
            ptab.add_row(r.account_a, r.account_b, str(r.shared_events), r.news_ids)
        con.print(ptab)
    else:
        con.print(Text("No account pair beat the line together on 2+ news items.", style="dim"))

    con.print(Text.assemble(("\nLegend: ", "bold"), ("red", "bold red"), " = bad for us, ",
                            ("green", "green"), " = fine.  Reaction times: ",
                            ("≤1 min", "green"), " · ", ("≤5 min", "yellow"), " · ", ("slower / never", "bold red"),
                            ".  EV is to the bettor, against the consensus fair price before / after the news."))
    con.print(Text(f"CSVs written to {a.out}", style="dim"))


def build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=root / "trading-desk-takehome" / "data")
    p.add_argument("--out", type=Path, default=root / "output" / "news")
    p.add_argument("--settle-min", type=float, default=30,
                   help="minutes after the news at which to read the post-news consensus")
    p.add_argument("--smooth-min", type=float, default=10,
                   help="average each book over this many minutes when reading the consensus")
    p.add_argument("--min-books", type=int, default=2,
                   help="books that must independently move >=50%% within the settle window")
    p.add_argument("--caught-up", type=float, default=0.75,
                   help="fraction of the move our price must cover to end the exposure window")
    p.add_argument("--show-min-stake", type=float, default=500,
                   help="console: only show pre-news bets at least this big (CSV has all)")
    p.add_argument("--lookback-min", type=float, default=60,
                   help="also check bets this many minutes BEFORE the news (anticipation)")
    p.add_argument("--grace-min", type=float, default=2,
                   help="keep checking bets this long after our price caught up")
    p.add_argument("--min-prob-move", type=float, default=0.025, help="material moneyline move (prob)")
    p.add_argument("--min-pts-move", type=float, default=1.0, help="material spread move (points)")
    p.add_argument("--min-total-move", type=float, default=1.5, help="material total move (points)")
    p.add_argument("--min-ev", type=float, default=0.02, help="EV vs post-news fair to count as beating")
    p.add_argument("--sigma-margin", type=float, default=16.0)
    p.add_argument("--sigma-total", type=float, default=19.3)
    return p


def main():
    a = build_parser().parse_args()

    d = load(a.data, a.sigma_margin, a.sigma_total)
    rx, fb = analyse(d, a)
    acc, pr = account_rollup(fb, d)

    a.out.mkdir(parents=True, exist_ok=True)
    rx.to_csv(a.out / "news_line_reaction.csv", index=False)
    fb.to_csv(a.out / "news_flagged_bets.csv", index=False)
    acc.to_csv(a.out / "news_accounts.csv", index=False)
    pr.to_csv(a.out / "news_account_pairs.csv", index=False)

    print_report(rx, fb, acc, pr, d, a)


if __name__ == "__main__":
    main()
