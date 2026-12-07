#!/usr/bin/env python3
"""
Part 5. The Monday screen  ->  output/monday_screen.html  (+ output/monday_screen.png)

One self-contained page (no server, no internet, no libraries) that a trader opens first thing
Monday. It reads the files the other scripts wrote and answers, in this order:

  1. How bad was it really?      $130k lost, split into luck versus leaks we can close
  2. What do I fix first?        three actions, each with its weekly cost
  3. Who do I limit, who do I leave alone?
  4. Which leaks, how much each? one row per cause
  5. What is live right now?     next weekend's injury, quote book and worst case
  6. Can I trust the feed?       book weights, reaction times, what was thrown away

Usage:  venv/bin/python src/monday_screen.py [--no-screenshot]
"""
from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

import bad_bets
import common as c
import signals as s

WHALE_MIN_STAKE = 25_000      # a single more-room account staking this much gets its own slice

FIX_FOR_CAUSE = {
    "prop_line_mispriced": "Price props from the simulator, not a flat -115 on the season average",
    "stale_prop_after_injury_news": "Re-price or pull a team's props the moment a starter is ruled out",
    "in_play_latency": "8-second bet delay in-play; cut the two accounts",
    "feed_glitch_swapped_moneyline": "Reject any moneyline that contradicts the same book's spread",
    "stale_line_after_injury_news": "Suspend the game on OUT news; reopen off the sharp book",
    "stale_line_after_market_move": "Suspend when the sharp book jumps 2+ points in one tick",
    "correlated_sgp": "Price parlays from the joint simulation, not leg x leg",
    "off_market_line": "Weight the books 70 / 22 / 8 instead of a third each",
    "linked_accounts_split_stake": "One limit per group, not per account",
    "known_sharp_full_stake": "Limit list: $150 on props, $250 to $500 on game lines",
}


def build_data() -> dict:
    t = pd.read_csv(s.REVIEW / "bets_classified.csv", parse_dates=["ts"])
    prof = pd.read_csv(s.REVIEW / "accounts_profile.csv", parse_dates=["signup_date"]).set_index("account_id")
    q = pd.read_csv(c.OUT / "quotes" / "quotes_detail.csv")
    risk = pd.read_csv(c.OUT / "quotes" / "risk_by_game.csv")
    audit = pd.read_csv(c.OUT / "clean" / "odds_audit.csv")
    ev = c.events()

    flagged = t[t.cause.notna()]
    limit_ids = set(prof.index[prof.action == "limit"])
    room_ids = set(prof.index[prof.action == "more_room"])

    # ---- where the money went: flagged bets / big more-room accounts (luck) / everyone else
    whales = [a for a in room_ids if prof.w_staked.get(a, 0) >= WHALE_MIN_STAKE]
    un = t[t.cause.isna()]
    w = un[un.account_id.isin(whales)]
    rest = un[~un.account_id.isin(whales)]
    split = [
        dict(key="flagged", label="Bets we should not have taken", pnl=float(flagged.book_pnl.sum()),
             expected=float(-flagged.expected_cost.sum()), bets=int(len(flagged)), staked=float(flagged.stake.sum())),
        dict(key="whale", label=f"One VIP ran hot ({', '.join(whales)})", pnl=float(w.book_pnl.sum()),
             expected=float(-w.expected_cost.sum()), bets=int(len(w)), staked=float(w.stake.sum()),
             wins=int((w.result == "win").sum())),
        dict(key="rest", label="Everyone else, fairly priced", pnl=float(rest.book_pnl.sum()),
             expected=float(-rest.expected_cost.sum()), bets=int(len(rest)), staked=float(rest.stake.sum())),
    ]

    # ---- causes
    sm = bad_bets.summary(t)
    causes = [dict(cause=r.cause, label=bad_bets.CAUSE_TEXT[r.cause], fix=FIX_FOR_CAUSE[r.cause], bets=int(r.bets),
                   accounts=int(r.accounts), staked=float(r.staked), edge=float(r.avg_edge),
                   expected_cost=float(r.expected_cost), actual=float(r.actual_pnl),
                   size_based=r.cause in ("linked_accounts_split_stake", "known_sharp_full_stake"))
              for r in sm.itertuples()]
    causes.sort(key=lambda d: (d["size_based"], -d["expected_cost"]))

    def cost(names):
        d = flagged[flagged.cause.isin(names)]
        return dict(expected=float(d.expected_cost.sum()), actual=float(d.book_pnl.sum()), bets=int(len(d)),
                    staked=float(d.stake.sum()))

    lim_bets = t[t.account_id.isin(limit_ids)]
    priced = flagged[~flagged.cause.isin(["linked_accounts_split_stake", "known_sharp_full_stake"])]
    req_p = pd.read_csv(c.DATA / "prop_requests.csv")
    req_s = pd.read_csv(c.DATA / "sgp_requests.csv")
    req = pd.concat([req_p[["account_id", "requested_stake"]], req_s[["account_id", "requested_stake"]]])
    lim_req = req[req.account_id.isin(limit_ids)]
    fixes = dict(
        accounts=dict(n=len(limit_ids), groups=int(prof.group_id.nunique()), staked=float(lim_bets.stake.sum()),
                      share_handle=float(lim_bets.stake.sum() / t.stake.sum()),
                      expected=float(lim_bets.expected_cost.sum()), actual=float(lim_bets.book_pnl.sum()),
                      share_leak=float(priced[priced.account_id.isin(limit_ids)].expected_cost.sum()
                                       / priced.expected_cost.sum()),
                      requests=int(len(lim_req)), requested=float(lim_req.requested_stake.sum())),
        props=cost(["prop_line_mispriced", "stale_prop_after_injury_news"]),
        engine=cost(["off_market_line", "stale_line_after_injury_news", "stale_line_after_market_move",
                     "feed_glitch_swapped_moneyline", "in_play_latency", "correlated_sgp"]),
    )
    props_all = t[t.market == "prop"]
    fixes["props"].update(prop_handle=float(props_all.stake.sum()), prop_pnl=float(props_all.book_pnl.sum()))

    # ---- accounts
    def acct_row(a, r):
        return dict(id=a, group=r.group_id if isinstance(r.group_id, str) else "", region=r.region,
                    opened=str(r.signup_date.date()), why=r.reasons.replace("_", " "),
                    h_bets=int(r.h_bets), clv=None if not r.clv_n >= 2 else float(r.clv_mean),
                    clv_t=None if not (r.clv_n >= 2 and np.isfinite(r.clv_t)) else float(r.clv_t),
                    h_pnl=float(r.h_book_pnl) if r.h_bets else None, w_bets=int(r.w_bets),
                    w_staked=float(r.w_staked) if r.w_bets else 0.0,
                    w_ev=float(r.w_ev_staked) if r.w_bets else None,
                    w_pnl=float(r.w_book_pnl) if r.w_bets else 0.0)
    limit = [acct_row(a, r) for a, r in prof[prof.action == "limit"].sort_values("w_staked", ascending=False).iterrows()]
    room = [acct_row(a, r) for a, r in prof[prof.action == "more_room"].sort_values("w_staked", ascending=False).iterrows()]
    scatter = [dict(id=a, cls=r.action, x=float(r.w_ev_staked), y=float(-r.w_book_pnl), staked=float(r.w_staked),
                    bets=int(r.w_bets)) for a, r in prof[prof.w_bets > 0].iterrows()]
    groups = []
    for g, d in prof[prof.group_id.notna()].groupby("group_id"):
        why = ("same bet within seconds, repeatedly; same state, opened the same week" if d.co_bet_group.notna().all()
               else "identical parlay tickets, alternating accounts" if (d.sgp_bets >= 5).all()
               else "same in-play trick in the same games, minutes apart")
        groups.append(dict(group=g, accounts=list(d.index), why=why, staked=float(d.w_staked.sum())))

    # ---- market events
    events = []
    for e in ev.itertuples():
        d = t[(t.event_id == e.event_id) & (t.event_phase == "stale") & t.cause.notna()]
        pre = t[(t.event_id == e.event_id) & (t.event_phase == "before") & (t.cause == "linked_accounts_split_stake")]
        lag = lambda x: None if pd.isna(x) else float((x - e.t_known).total_seconds())
        events.append(dict(id=e.event_id, game=e.game_id, when=e.t_known.strftime("%a %H:%M"),
                           label=e.label if e.announced else "No news: the sharp book moved first.",
                           ring_lead=float((e.t_first_book - pre.ts.min()).total_seconds()) if len(pre) else None,
                           announced=bool(e.announced), d_margin=float(e.d_margin), d_total=float(e.d_total),
                           lag_a=lag(e.react_A), lag_b=lag(e.react_B), lag_c=lag(e.react_C),
                           exposed=float((e.our_caught_ts - e.t_known).total_seconds()),
                           stale_bets=int(len(d)), stale_staked=float(d.stake.sum()),
                           stale_cost=float(d.expected_cost.sum()), stale_actual=float(d.book_pnl.sum()),
                           ring_bets=int(len(pre)), ring_staked=float(pre.stake.sum())))

    # ---- feed
    drops = audit[audit.action == "drop"].groupby("why").size().to_dict()
    od = pd.read_csv(c.DATA / "odds.csv")
    ann = ev[ev.announced]
    med = lambda col: float(((ann[col] - ann.t_known).dt.total_seconds()).median())
    feed = dict(ticks=int(len(od)), dropped=int((audit.action == "drop").sum()), drops=drops,
                books=[dict(book="BOOK_A", noise_m=0.5, noise_t=1.1, lag=med("react_A"), now=1 / 3, rec=c.BOOK_W["BOOK_A"]),
                       dict(book="BOOK_B", noise_m=0.9, noise_t=1.9, lag=med("react_B"), now=1 / 3, rec=c.BOOK_W["BOOK_B"]),
                       dict(book="BOOK_C", noise_m=1.5, noise_t=3.3, lag=med("react_C"), now=1 / 3, rec=c.BOOK_W["BOOK_C"])])

    # ---- next weekend
    live = q[q.price.notna()]
    by_cls = q.groupby("account_class").agg(n=("request_id", "size"), asked=("requested_stake", "sum"),
                                            offered=("max_stake", "sum"), profit=("expected_profit", "sum"))
    nxt = dict(priced=int(len(live)), declined=int(len(q) - len(live)), asked=float(q.requested_stake.sum()),
               offered=float(live.max_stake.sum()), expected=float(risk.expected.sum()),
               worst=float(risk.worst_case.sum()),
               classes=[dict(cls=k, **{kk: float(vv) for kk, vv in r.items()}) for k, r in by_cls.iterrows()],
               risk=risk.replace({np.nan: None}).to_dict("records"),
               biggest=q.sort_values("max_payout", ascending=False).head(6)[
                   ["request_id", "account_id", "account_class", "game", "bet", "price", "max_stake", "max_payout",
                    "p_fair_used", "expected_profit"]].to_dict("records"),
               injury=[dict(request_id=r.request_id, account=r.account_id, cls=r.account_class, bet=r.bet,
                            price=None if pd.isna(r.price) else int(r.price), fair=int(r.fair_price),
                            asked=float(r.requested_stake), max_stake=float(r.max_stake))
                       for r in q[(q.game_id == "n03") & q.notes.fillna("").str.contains("Whitaker")].itertuples()],
               n03_requests=int((q.game_id == "n03").sum()))

    return dict(
        asof=od.ts.max()[:16].replace("T", " ") + " UTC",
        totals=dict(bets=int(len(t)), staked=float(t.stake.sum()), pnl=float(t.book_pnl.sum()),
                    priced_to_make=float(-t.expected_cost.sum()), flagged=int(len(flagged)),
                    leak=float(sum(d["expected_cost"] for d in causes if not d["size_based"])),
                    leak_net=float(flagged.expected_cost.sum())),
        split=split, causes=causes, fixes=fixes, limit=limit, room=room, scatter=scatter, groups=groups,
        events=events, feed=feed, next=nxt)


TEMPLATE = (Path(__file__).parent / "monday_screen.html").read_text() if (Path(__file__).parent / "monday_screen.html").exists() else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-screenshot", action="store_true")
    a = ap.parse_args()
    data = build_data()
    html = TEMPLATE.replace("/*__DATA__*/null", json.dumps(data, default=float))
    out = c.OUT / "monday_screen.html"
    out.write_text(html)
    print(f"Wrote {out}  ({len(html) / 1024:.0f} KB). Open it in any browser.")
    chrome = next((x for x in ("google-chrome", "chromium", "chromium-browser") if shutil.which(x)), None)
    if chrome and not a.no_screenshot:
        import re
        png = c.OUT / "monday_screen.png"
        base = [chrome, "--headless=new", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=1"]
        url = out.as_uri() + "#light"
        # first pass: ask the page how tall it is, so the screenshot shows all of it and nothing more
        dom = subprocess.run(base + ["--window-size=1440,1000", "--dump-dom", url], capture_output=True, text=True,
                             timeout=120).stdout
        h = re.search(r'data-h="(\d+)"', dom)
        height = int(h.group(1)) + 8 if h else 3600
        subprocess.run(base + [f"--window-size=1440,{height}", f"--screenshot={png}", url], check=False,
                       capture_output=True, timeout=120)
        if png.exists():
            print(f"Wrote {png}  (1440 x {height})")


if __name__ == "__main__":
    main()
