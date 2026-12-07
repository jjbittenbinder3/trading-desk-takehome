#!/usr/bin/env python3
"""
Part 4. Price next weekend's requests  ->  answers/quotes.csv  (request_id, price, max_stake)

Each request is priced in four steps:

  1. FAIR CHANCE. Simulate the game 200,000 times at the current fair spread and total
     (weights 70/22/8 on the three books, latest prices, injury news applied) and count how
     often the bet wins. Parlays are counted leg-by-leg inside the same simulated game, so legs
     that win together are priced together. Player averages include this weekend's games.
  2. FOLLOW THE SHARP MONEY. Reference books do not price props, so the best outside signal we
     have is where proven winners put their own money. If an account on the limit list bet (this
     weekend) or is asking for (now) one side of a prop, we assume that side wins at least 58%
     of the time. It only ever makes our price shorter: a customer on the OTHER side of sharp
     money is good business, but we do not pay them more for it. Sharp money on both sides
     cancels out. Weekend bets are ignored for a team whose line-up has changed since.
  3. MARGIN. Singles: 4 points of probability on top of the fair chance. Parlays: we pay 85% of
     the fair payout with two legs, 82% with three (more legs = more ways to be wrong).
  4. MAX STAKE, by who is asking (Part 3):
        limit accounts      $150   - enough to keep sharp action coming, small enough to be cheap
        everyone else       what they asked for, up to $500
        more-room accounts  what they asked for, up to their account limit
     and never more than a $25,000 payout on one ticket.

A request is DECLINED (blank price) when one of its legs is on a player already ruled out.

Also written: output/quotes/quotes_detail.csv (the working for every quote) and
output/quotes/risk_by_game.csv (best case, expected and worst case if every quote is taken).

Usage:  venv/bin/python src/quotes.py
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

import accounts
import common as c
import signals as s
import sim

SHARP_P = 0.58                  # a proven winner's chosen side wins at least this often
MARGIN_SINGLE = 0.04            # probability points added to a single prop
PAYOUT_SHARE = {1: None, 2: 0.85, 3: 0.82}
CAP = {"limit": accounts.SHARP_LIMIT_PROP, "normal": 500.0}   # every request is a prop or a parlay
MAX_PAYOUT = 25_000.0
SHARP_SIGNAL_STAKE = 500.0      # a sharp prop bet this size or bigger counts as a signal
N = 200_000


def sharp_signals(limit_accounts: set, pm: pd.DataFrame) -> pd.DataFrame:
    """Props that limit-list accounts backed with real money this weekend or are asking for now.

    Bets struck after a starter on the same team was ruled out are left out: they were about that
    night's line-up, not about the player's normal level."""
    t = s.bet_table()
    w = t[(t.market == "prop") & (t.stake >= SHARP_SIGNAL_STAKE) & t.account_id.isin(limit_accounts)].copy()

    def lineup_bet(r):
        if not isinstance(r.players_out, str) or not r.players_out:
            return False
        return any(pm.team.get(o) == pm.team.get(r.player_id) and pm.minutes.get(o, 0) >= 25
                   for o in r.players_out.split(","))
    w = w[[not lineup_bet(r) for r in w.itertuples()]]
    w = w[["account_id", "player_id", "stat", "selection", "line"]].assign(source="weekend bet")
    rq = pd.read_csv(c.DATA / "prop_requests.csv")
    rq = rq[rq.account_id.isin(limit_accounts)][["account_id", "player_id", "stat", "selection", "line"]]
    rq = rq.assign(source="request")
    return pd.concat([w, rq], ignore_index=True)


def sharp_view(sig: pd.DataFrame, player_id, stat, selection, line, asker=None, asker_is_sharp=False,
               weekend_ok=True) -> tuple[str, int]:
    """('with' | 'against' | 'mixed' | 'none', number of sharp signals) for this side of this prop.

    A sharp over at 6.5 also supports the over at any lower line; an under supports higher lines.
    The asker's own request counts as a signal for their side when the asker is on the limit list.
    weekend_ok=False drops this weekend's bets: the team's line-up has changed since."""
    d = sig[(sig.player_id == player_id) & (sig.stat == stat)]
    if asker is not None:
        d = d[~((d.account_id == asker) & (d.source == "request"))]
    if not weekend_ok:
        d = d[d.source != "weekend bet"]
    over = int(((d.selection == "over") & (d.line >= line)).sum())
    under = int(((d.selection == "under") & (d.line <= line)).sum())
    mine, theirs = (over, under) if selection == "over" else (under, over)
    if asker_is_sharp:
        mine += 1
    if mine and theirs:
        return "mixed", mine + theirs
    if mine:
        return "with", mine
    if theirs:
        return "against", theirs
    return "none", 0


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    prof = accounts.classify(accounts.profile())
    action = prof.action.to_dict()
    max_bet = prof.max_bet.to_dict()
    limit_accounts = set(prof.index[prof.action == "limit"])
    pm = sim.player_means(include_weekend=True)
    sig = sharp_signals(limit_accounts, pm)
    sched = c.schedule()
    od = c.clean_odds()
    now = od[od.game_id.str.startswith("n")].ts.max()       # price with everything known so far

    props = c.read(c.DATA / "prop_requests.csv")
    sg = c.read(c.DATA / "sgp_requests.csv")
    sl = pd.read_csv(c.DATA / "sgp_request_legs.csv")
    reqs = []
    for r in props.itertuples():
        reqs.append(dict(request_id=r.request_id, account_id=r.account_id, game_id=r.game_id, kind="prop",
                         requested_stake=r.requested_stake,
                         legs=[dict(market="prop", selection=r.selection, line=r.line, player_id=r.player_id,
                                    stat=r.stat)]))
    for r in sg.itertuples():
        ll = sl[sl.request_id == r.request_id].sort_values("leg")
        reqs.append(dict(request_id=r.request_id, account_id=r.account_id, game_id=r.game_id, kind="sgp",
                         requested_stake=r.requested_stake,
                         legs=[dict(market=x.market, selection=x.selection,
                                    line=None if pd.isna(x.line) else x.line,
                                    player_id=x.player_id if isinstance(x.player_id, str) else None,
                                    stat=x.stat if isinstance(x.stat, str) else None) for x in ll.itertuples()]))

    def describe(l):
        if l["market"] == "prop":
            return f"{pm.player[l['player_id']]} {l['stat']} {l['selection']} {l['line']:g}"
        if l["market"] == "ml":
            return f"{l['selection']} win"
        return f"{l['market']} {l['selection']} {l['line']:g}"

    rows, risk = [], []
    for game in sorted({q["game_id"] for q in reqs}):
        g = sched.loc[game]
        fair = c.fair_at(game, now)
        out = sim.outs_at(game, now)
        sm = sim.simulate_to_market(g.home, g.away, fair["margin"], fair["total"], out, include_weekend=True,
                                    n=N, seed=2026)
        P = sm["setup"]["players"]
        book_pnl = np.zeros(sm["n"])
        stake_at_risk = 0.0
        for q in [x for x in reqs if x["game_id"] == game]:
            cls = action.get(q["account_id"], "normal")
            legs = q["legs"]
            wins = [sim.leg_wins(sm, l["market"], l["selection"], l["line"], l["player_id"], l["stat"]) for l in legs]
            p_legs = [float(w.mean()) for w in wins]
            p_model = float(np.logical_and.reduce(wins).mean())
            p_indep = float(np.prod(p_legs))
            notes, declined = [], False
            # 2. follow the sharp money, leg by leg, then rescale the joint chance by the same factors
            adj = 1.0
            for l, pl in zip(legs, p_legs):
                if l["market"] != "prop":
                    continue
                if l["player_id"] in out:
                    declined = True
                    notes.append(f"{pm.player[l['player_id']]} is ruled out: market off the board")
                    continue
                team_changed = any(pm.team[o] == pm.team[l["player_id"]] and pm.minutes[o] >= 25 for o in out)
                view, k = sharp_view(sig, l["player_id"], l["stat"], l["selection"], l["line"],
                                     asker=q["account_id"], asker_is_sharp=(cls == "limit"),
                                     weekend_ok=not team_changed)
                target = pl
                if view == "with":
                    target = max(target, SHARP_P)
                    who = "the asker is on the limit list" if (cls == "limit" and k == 1) else f"{k} sharp signal(s)"
                    notes.append(f"{who}: treat {describe(l)} as at least {SHARP_P:.0%}")
                elif view == "against":
                    # good news for us, but we do not pay the customer more because of it
                    notes.append(f"{k} sharp signal(s) on the other side of {describe(l)} (price not improved)")
                elif view == "mixed":
                    notes.append(f"sharp money on both sides of {describe(l)}: model price kept")
                if pl > 0:
                    adj *= target / pl
            p_fair = float(np.clip(p_model * adj, 0.01, 0.97))
            # 3. margin
            if len(legs) == 1:
                q_prob = min(p_fair + MARGIN_SINGLE, 0.98)
            else:
                q_prob = min(p_fair / PAYOUT_SHARE[min(len(legs), 3)], 0.98)
            price = c.american_from_prob(q_prob)
            dec = float(c.decimal(price))
            # 4. max stake
            if cls == "more_room":
                cap = float(max_bet.get(q["account_id"], 2500))
            else:
                cap = CAP[cls]
            max_stake = min(q["requested_stake"], cap, MAX_PAYOUT / (dec - 1))
            max_stake = float(np.floor(max_stake / 5) * 5) if max_stake >= 10 else float(max_stake)
            if any(t.active.sum() < 10 for _, t in P.groupby("side")) and not declined:
                teams = {pm.team[l["player_id"]] for l in legs if l["market"] == "prop"}
                outs = [o for o in out if pm.team[o] in teams]
                if outs:
                    notes.append("line-up change priced in: " + ", ".join(pm.player[o] for o in outs) + " out")
            ratio = p_model / p_indep if p_indep > 0 else 1.0
            if ratio > 1.05 and len(legs) > 1:
                notes.append(f"legs win together ({ratio:.2f}x the unrelated chance)")
            if ratio < 0.95 and len(legs) > 1:
                notes.append(f"legs pull against each other ({ratio:.2f}x)")
            if declined:
                price_out, max_stake, ev_us = "", 0.0, 0.0
            else:
                price_out = price
                ev_us = max_stake * (1 - p_fair * dec)
                stake_at_risk += max_stake
                win_all = np.logical_and.reduce(wins)
                book_pnl += np.where(win_all, -max_stake * (dec - 1), max_stake)
            rows.append(dict(
                request_id=q["request_id"], price=price_out, max_stake=max_stake, account_id=q["account_id"],
                account_class=cls, game_id=game, game=f"{g.away}@{g.home}", kind=q["kind"],
                bet=" + ".join(describe(l) for l in legs), requested_stake=q["requested_stake"],
                p_model=p_model, p_if_unrelated=p_indep, p_fair_used=p_fair, quoted_prob=q_prob,
                fair_price=c.american_from_prob(p_fair), our_edge=1 - p_fair * dec if not declined else np.nan,
                expected_profit=ev_us, max_payout=max_stake * (dec - 1) if not declined else 0.0,
                notes="; ".join(dict.fromkeys(notes))))
        risk.append(dict(game_id=game, game=f"{g.away}@{g.home}", fair_spread=-fair["margin"], fair_total=fair["total"],
                         players_out=", ".join(pm.player[o] for o in out),
                         quotes=sum(1 for x in reqs if x["game_id"] == game), stake_if_all_taken=stake_at_risk,
                         expected=float(book_pnl.mean()), best_case=float(book_pnl.max()),
                         p05=float(np.quantile(book_pnl, 0.05)), p01=float(np.quantile(book_pnl, 0.01)),
                         worst_case=float(book_pnl.min()), chance_we_lose=float((book_pnl < 0).mean())))
        del sm
    rows, risk = pd.DataFrame(rows).sort_values("request_id"), pd.DataFrame(risk)
    # One "expected" figure everywhere: the cautious one, which assumes the sharp accounts are right
    # about the sides they ask for (58%). The simulation average assumes our model is right instead.
    risk["expected_if_model_right"] = risk.expected
    risk["expected"] = risk.game_id.map(rows.groupby("game_id").expected_profit.sum()).fillna(0.0)
    return rows, risk


def main():
    q, risk = build()
    c.ANSWERS.mkdir(exist_ok=True)
    (c.OUT / "quotes").mkdir(parents=True, exist_ok=True)
    q[["request_id", "price", "max_stake"]].to_csv(c.ANSWERS / "quotes.csv", index=False)
    q.to_csv(c.OUT / "quotes" / "quotes_detail.csv", index=False)
    risk.to_csv(c.OUT / "quotes" / "risk_by_game.csv", index=False)

    con = Console() if sys.stdout.isatty() else Console(width=190)
    live = q[q.price != ""]
    con.print()
    con.print(Panel(Text.assemble(
        ("Part 4 · Quotes for next weekend\n", "bold"),
        f"{len(live)} priced · {len(q) - len(live)} declined · stake if every quote is taken "
        f"{c.money(live.max_stake.sum())} · expected profit {c.money(live.expected_profit.sum())}"),
        box=box.HEAVY, border_style="cyan"))
    tb = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
    for col, j in [("Req", "left"), ("Account", "left"), ("Class", "left"), ("Game", "left"), ("Bet", "left"),
                   ("Asked", "right"), ("Model", "right"), ("Used", "right"), ("Fair", "right"), ("Price", "right"),
                   ("Max stake", "right"), ("Notes", "left")]:
        tb.add_column(col, justify=j, overflow="fold", max_width=58 if col in ("Bet", "Notes") else None)
    style = {"limit": "red", "more_room": "green", "normal": ""}
    for r in q.itertuples():
        tb.add_row(r.request_id, r.account_id[5:], Text(r.account_class, style=style[r.account_class]), r.game, r.bet,
                   c.money(r.requested_stake), f"{r.p_model:.1%}", f"{r.p_fair_used:.1%}",
                   f"{r.fair_price:+d}", f"{r.price:+d}" if r.price != "" else Text("DECLINE", style="bold red"),
                   c.money(r.max_stake), Text(r.notes, style="dim"))
    con.print(tb)
    tb = Table(title="If every quote is taken at max stake: our P&L by game", box=box.SIMPLE_HEAD,
               title_justify="left", header_style="bold", pad_edge=False)
    for col in ["Game", "Out", "Quotes", "Stake", "Expected", "Best case", "1-in-20 bad", "1-in-100 bad",
                "Worst case", "Chance we lose"]:
        tb.add_column(col, justify="left" if col in ("Game", "Out") else "right")
    for r in risk.itertuples():
        tb.add_row(f"{r.game_id} {r.game}", r.players_out, str(r.quotes), c.money(r.stake_if_all_taken),
                   c.money(r.expected), c.money(r.best_case), c.money(r.p05), c.money(r.p01),
                   Text(c.money(r.worst_case), style="red"), f"{r.chance_we_lose:.0%}")
    tb.add_row("All six games", "", str(risk.quotes.sum()), c.money(risk.stake_if_all_taken.sum()),
               c.money(risk.expected.sum()), c.money(risk.best_case.sum()), "", "",
               Text(c.money(risk.worst_case.sum()), style="bold red"), "", style="bold")
    con.print(tb)
    con.print(Text(f"Wrote {c.ANSWERS / 'quotes.csv'}, output/quotes/quotes_detail.csv, output/quotes/risk_by_game.csv",
                   style="dim"))


if __name__ == "__main__":
    main()
