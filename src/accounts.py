#!/usr/bin/env python3
"""
Part 3. Accounts: who to limit, who to give more room  ->  answers/accounts.csv

Skill is measured by the PRICE a customer gets, never by whether the bet won:

  * History: closing-line value (CLV). odds_taken vs closing_odds on every past bet. A customer
    who keeps getting a better price than the close is predicting where the line goes. Averaged
    over 30+ bets this is a far steadier signal than profit and loss.
  * This weekend: the customer's expected return on each bet at the moment it was struck, from
    the fair-price engine (signals.bet_table). Recreational money averages about -5%.

An account is LIMITED if any of these holds (each is a named reason in the output):
  beats_closing_line     15+ priced bets in history and CLV t-statistic >= 3
  winning_prices_weekend 4+ weekend bets whose average expected return is above zero, t >= 3
  history_plus_weekend   history CLV t >= 2 and weekend average expected return above zero
  linked_group           repeatedly places the same bet within two minutes of the same accounts
  in_play_latency        live bets land seconds before its own side scores, far beyond chance
  correlated_parlays     5+ same-game parlays that are, on average, +5% or better for the customer
  new_account_sharp_prices opened in the last 45 days, too new for the 15-bet test, but its prices so far
                         (history CLV and weekend expected return, pooled, 6+ bets) are winning at t >= 2.
                         Stake size plays no part: sharp is judged on price, never on how much is bet.

An account gets MORE ROOM if it has 30+ priced bets, typical stake $250+, its CLV is clearly
below sharp level (mean + 2 standard errors < 4%), no limit reason, and it paid our margin this
weekend. Everyone else stays as they are.

Usage:  venv/bin/python src/accounts.py
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import common as c
import signals as s

WEEKEND_START = pd.Timestamp("2026-11-20")
CLV_T, CLV_N = 3.0, 15
SHARP_CLV = 0.04           # the weakest proven sharp averages about +4% CLV
NEW_DAYS = 45             # an account this young cannot have 15 priced bets yet
NEW_N, NEW_T = 6, 2.0     # new accounts: pooled price evidence needed (bets, t-statistic)
EARLY_N, EARLY_T = 5, 2.0 # new accounts, before the weekend: history CLV needed to count as known
COURTSIDE_P = 1e-4

# Stake limits for accounts on the limit list. Set to keep sharp action coming (it is information)
# without paying much for it: a flat $100 at a ~7% edge is $7 a bet, which drives sharps away.
SHARP_LIMIT_PRE_OPEN = 250.0    # game lines (moneyline, spread, total) when the market opens ...
SHARP_LIMIT_PRE_CLOSE = 500.0   # ... rising in a straight line to this at tip-off, as the price firms up
SHARP_LIMIT_LIVE = 150.0        # in-play: live prices are harder to make, so more exposed
SHARP_LIMIT_PROP = 150.0        # player props and same-game parlays: no outside price to check against


def sharp_limit(market: str, phase: str, share_of_way_to_tip: float = 1.0) -> float:
    """Max stake for a limit-list account. share_of_way_to_tip: 0 = market just opened, 1 = tip-off."""
    if phase == "live":
        return SHARP_LIMIT_LIVE
    if market in ("prop", "sgp"):
        return SHARP_LIMIT_PROP
    f = min(max(float(share_of_way_to_tip), 0.0), 1.0)
    return SHARP_LIMIT_PRE_OPEN + f * (SHARP_LIMIT_PRE_CLOSE - SHARP_LIMIT_PRE_OPEN)


def _t(x: pd.Series) -> float:
    x = x.dropna()
    if len(x) < 2 or x.std() == 0:
        return np.nan
    return float(x.mean() / (x.std() / np.sqrt(len(x))))


def sgp_tickets() -> pd.DataFrame:
    """Every parlay ticket (weekend bets and next weekend's requests) as a comparable string."""
    def key(d):
        return ["%s:%s:%s:%s:%s" % tuple("" if (isinstance(v, float) and v != v) else v for v in r)
                for r in zip(d.market, d.selection, d.line, d.player_id, d.stat)]
    b = s.bets()
    L = s.legs().copy()
    L["key"] = key(L)
    a = L.groupby("bet_id").key.apply(lambda v: "|".join(sorted(v))).rename("ticket").reset_index()
    a = a.merge(b[["bet_id", "account_id", "game_id"]], on="bet_id").rename(columns={"bet_id": "id"})
    rq = pd.read_csv(c.DATA / "sgp_requests.csv")
    rl = pd.read_csv(c.DATA / "sgp_request_legs.csv")
    rl["key"] = key(rl)
    r = rl.groupby("request_id").key.apply(lambda v: "|".join(sorted(v))).rename("ticket").reset_index()
    r = r.merge(rq[["request_id", "account_id", "game_id"]], on="request_id").rename(columns={"request_id": "id"})
    al = pd.concat([a, r], ignore_index=True)
    al["ticket"] = al.game_id + "#" + al.ticket
    return al


def history_profile() -> pd.DataFrame:
    """What we knew about each account BEFORE this weekend."""
    acc = pd.read_csv(c.DATA / "accounts.csv", parse_dates=["signup_date"]).set_index("account_id")
    h = s.history()
    g = h.groupby("account_id")
    p = acc.join(g.agg(h_bets=("stake", "size"), h_staked=("stake", "sum"), h_book_pnl=("book_pnl", "sum"),
                       h_median_stake=("stake", "median")))
    priced = h[h.clv.notna()].groupby("account_id").clv
    p = p.join(priced.agg(clv_n="size", clv_mean="mean", clv_sd="std"))
    p["clv_t"] = p.clv_mean / (p.clv_sd / np.sqrt(p.clv_n))
    p["age_days"] = (WEEKEND_START - p.signup_date).dt.days
    # profit-and-loss t-statistic, to show how weak a signal results are next to prices
    h = h.assign(ret=-h.book_pnl / h.stake)
    p["h_pnl_t"] = h.groupby("account_id").ret.apply(_t)
    p[["h_bets", "clv_n"]] = p[["h_bets", "clv_n"]].fillna(0).astype(int)
    # typical stake over everything we have seen from the account (history and this weekend)
    allst = pd.concat([s.history()[["account_id", "stake"]], s.bets()[["account_id", "stake"]]])
    p["typical_stake"] = allst.groupby("account_id").stake.median()
    return p


def known_pros_before_weekend() -> pd.DataFrame:
    """Accounts we could already have identified as professional before a single weekend bet:
    a proven closing-line record, or a new account whose few priced bets already beat the close."""
    p = history_profile()
    proven = (p.clv_n >= CLV_N) & (p.clv_t >= CLV_T)
    early = (p.age_days <= NEW_DAYS) & (p.clv_n >= EARLY_N) & (p.clv_t >= EARLY_T)
    out = p[proven | early].copy()
    out["why"] = np.where(proven[out.index], "proven closing-line record", "new account, early closing-line record")
    return out


def profile() -> pd.DataFrame:
    p = history_profile()
    t = s.bet_table()
    g = t.groupby("account_id")
    p = p.join(g.agg(w_bets=("stake", "size"), w_staked=("stake", "sum"), w_book_pnl=("book_pnl", "sum"),
                     w_expected_cost=("expected_cost", "sum"), w_ev_mean=("ev", "mean"),
                     w_median_stake=("stake", "median")))
    p["w_ev_t"] = g.ev.apply(_t)
    p["w_ev_staked"] = p.w_expected_cost / p.w_staked
    p["w_ev_close"] = t[t.ev_close.notna()].groupby("account_id").ev_close.mean()
    # all price evidence per bet in one pool: history CLV and this weekend's expected return
    h = s.history().dropna(subset=["clv"])
    pool = pd.concat([h[["account_id", "clv"]].rename(columns={"clv": "x"}),
                      t[["account_id", "ev"]].rename(columns={"ev": "x"})])
    gp = pool.groupby("account_id").x
    p["pool_n"], p["pool_mean"], p["pool_t"] = gp.size(), gp.mean(), gp.apply(_t)
    # behaviour
    p["stale_window_bets"] = t[(t.event_phase == "stale") & (t.ev > 0.01)].groupby("account_id").size()
    p["glitch_bets"] = t[t.in_glitch & (t.market == "ml") & (t.ev > 0.01)].groupby("account_id").size()
    ca = s.courtside_accounts()
    p = p.join(ca[["live_bets", "hits", "p_value"]].rename(columns={"hits": "live_hits", "p_value": "live_p"}))
    sg = t[t.market == "sgp"].assign(ratio=lambda d: d.fair_p / d.p_if_independent).groupby("account_id")
    p = p.join(sg.agg(sgp_bets=("ev", "size"), sgp_ev=("ev", "mean"), sgp_corr=("ratio", "mean")))
    members, _ = s.linked_groups()
    p["co_bet_group"] = members.set_index("account_id").group
    for col in ["w_bets", "stale_window_bets", "glitch_bets", "live_bets", "live_hits", "sgp_bets"]:
        p[col] = p[col].fillna(0).astype(int)
    return p


def classify(p: pd.DataFrame) -> pd.DataFrame:
    p = p.copy()
    reasons = {a: [] for a in p.index}

    def add(mask, name):
        for a in p.index[mask.fillna(False)]:
            reasons[a].append(name)

    add((p.clv_n >= CLV_N) & (p.clv_t >= CLV_T), "beats_closing_line")
    add((p.w_bets >= 4) & (p.w_ev_mean > 0) & (p.w_ev_t >= 3), "winning_prices_weekend")
    add((p.clv_n >= 5) & (p.clv_t >= 2) & (p.w_bets >= 2) & (p.w_ev_mean > 0), "history_plus_weekend")
    add(p.co_bet_group.notna(), "linked_group")
    add((p.live_p < COURTSIDE_P) & (p.live_hits >= 4), "in_play_latency")
    add((p.sgp_bets >= 5) & (p.sgp_ev >= 0.05), "correlated_parlays")
    add((p.age_days <= NEW_DAYS) & (p.pool_n >= NEW_N) & (p.pool_t >= NEW_T), "new_account_sharp_prices")
    p["reasons"] = [", ".join(reasons[a]) for a in p.index]
    limit = p.reasons != ""
    upper = p.clv_mean + 2 * p.clv_sd / np.sqrt(p.clv_n)
    room = (~limit) & (p.clv_n >= 30) & (p.typical_stake >= 250) & (upper < SHARP_CLV) & ~(p.w_ev_staked > 0)
    p["action"] = np.where(limit, "limit", np.where(room, "more_room", "normal"))
    p.loc[room, "reasons"] = "no_edge_on_price_and_stakes_big"

    # groups: (1) accounts that bet together, (2) accounts that share parlay tickets,
    # (3) accounts using the same in-play trick in the same games
    gid = pd.Series(index=p.index, dtype=object)
    n = 0
    for _, m in p[p.co_bet_group.notna()].groupby("co_bet_group"):
        n += 1
        gid[m.index] = f"G{n}"
    tk = sgp_tickets()
    pr = tk.merge(tk, on="ticket")
    pr = pr[pr.account_id_x < pr.account_id_y].groupby(["account_id_x", "account_id_y"]).ticket.nunique()
    p["shared_parlay_tickets"] = 0
    for (a, b), k in pr[pr >= 3].items():
        if p.action[a] == "limit" and p.action[b] == "limit":
            n += 1
            gid[[a, b]] = f"G{n}"
            p.loc[[a, b], "shared_parlay_tickets"] = int(k)
    cs = list(p.index[p.reasons.str.contains("in_play_latency")])
    if len(cs) >= 2:
        t = s.bet_table()
        lv = t[(t.phase == "live") & t.account_id.isin(cs)]
        games = lv.groupby("account_id").game_id.apply(set)
        # same games, minutes apart, never on the same play
        close = 0
        for a in cs:
            for b in cs:
                if a < b:
                    x, y = lv[lv.account_id == a], lv[lv.account_id == b]
                    for r in x.itertuples():
                        d = (y[y.game_id == r.game_id].ts - r.ts).abs().dt.total_seconds()
                        close += int((d <= 300).any())
        if close >= 3:
            n += 1
            gid[cs] = f"G{n}"
            p.loc[cs, "in_play_handoffs"] = close
    p["group_id"] = gid
    return p


def evidence(r) -> str:
    bits = []
    if r.clv_n >= 5:
        bits.append(f"history: {r.clv_n} priced bets, CLV {r.clv_mean:+.1%} (t={r.clv_t:+.1f}), "
                    f"book P&L {c.money(r.h_book_pnl)}")
    elif r.h_bets:
        bits.append(f"history: only {r.h_bets} bets")
    else:
        bits.append("no history")
    if r.w_bets:
        bits.append(f"weekend: {r.w_bets} bets, ${r.w_staked:,.0f}, avg expected return {r.w_ev_mean:+.1%}, "
                    f"book P&L {c.money(r.w_book_pnl)}")
    if r.stale_window_bets:
        bits.append(f"{r.stale_window_bets} bets into stale prices")
    if r.glitch_bets:
        bits.append("hit the swapped-moneyline glitch")
    if r.live_hits >= 4:
        bits.append(f"{r.live_hits}/{r.live_bets} live bets seconds before own side scored")
    if r.sgp_bets >= 5 and r.sgp_ev >= 0.05:
        bits.append(f"{r.sgp_bets} parlays at {r.sgp_ev:+.0%} avg, legs {r.sgp_corr:.2f}x correlated")
    if r.age_days <= NEW_DAYS:
        bits.append(f"opened {r.age_days} days before the weekend; all {int(r.pool_n) if r.pool_n == r.pool_n else 0} "
                    f"priced bets so far average {r.pool_mean:+.1%} (t={r.pool_t:+.1f})")
    return "; ".join(bits)


def main():
    p = classify(profile())
    p["evidence"] = [evidence(r) for r in p.itertuples()]
    c.ANSWERS.mkdir(exist_ok=True)
    s.REVIEW.mkdir(parents=True, exist_ok=True)
    ans = p[p.action != "normal"].reset_index()[["account_id", "action", "group_id"]]
    ans = ans.sort_values(["action", "group_id", "account_id"], na_position="last")
    ans.to_csv(c.ANSWERS / "accounts.csv", index=False)
    p.reset_index().to_csv(s.REVIEW / "accounts_profile.csv", index=False)

    con = Console() if sys.stdout.isatty() else Console(width=175)
    lim, room = p[p.action == "limit"], p[p.action == "more_room"]
    con.print()
    con.print(Panel(Text.assemble(
        ("Part 3 · Accounts\n", "bold"),
        f"{len(lim)} to limit · {len(room)} to give more room · {len(p) - len(lim) - len(room)} unchanged · "
        f"{p.group_id.nunique()} groups working together"), box=box.HEAVY, border_style="magenta"))

    def table(d, title, style):
        tb = Table(title=title, box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False, title_justify="left",
                   title_style=f"bold {style}")
        for col, j in [("Account", "left"), ("Grp", "left"), ("Opened", "left"), ("St", "left"),
                       ("Hist bets", "right"), ("CLV", "right"), ("CLV t", "right"), ("Hist book P&L", "right"),
                       ("Wknd bets", "right"), ("Wknd staked", "right"), ("Exp. return", "right"),
                       ("Wknd book P&L", "right"), ("Why", "left")]:
            tb.add_column(col, justify=j)
        for a, r in d.iterrows():
            tb.add_row(a, r.group_id if isinstance(r.group_id, str) else "", str(r.signup_date.date()), r.region,
                       str(r.h_bets), f"{r.clv_mean:+.1%}" if r.clv_n >= 2 else "–",
                       f"{r.clv_t:+.1f}" if r.clv_n >= 2 and np.isfinite(r.clv_t) else "–",
                       c.money(r.h_book_pnl) if r.h_bets else "–", str(r.w_bets),
                       c.money(r.w_staked) if r.w_bets else "–",
                       f"{r.w_ev_staked:+.1%}" if r.w_bets else "–",
                       Text(c.money(r.w_book_pnl), style="red" if r.w_book_pnl < 0 else "green") if r.w_bets else "–",
                       r.reasons.replace("_", " "))
        con.print(tb)

    table(lim.sort_values(["group_id", "clv_t"], ascending=[True, False], na_position="last"), "LIMIT", "red")
    table(room.sort_values("w_staked", ascending=False), "MORE ROOM", "green")
    con.print(Text("CLV = how much better the price they took was than our closing price (history). "
                   "Exp. return = stake-weighted expected return at the moment of each weekend bet. "
                   "Book P&L: positive = we won.", style="dim"))
    con.print(Text(f"Wrote {c.ANSWERS / 'accounts.csv'} and output/review/accounts_profile.csv", style="dim"))


if __name__ == "__main__":
    main()
