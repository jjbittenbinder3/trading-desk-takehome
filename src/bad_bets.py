#!/usr/bin/env python3
"""
Part 2. Bets we should never have taken (at that price or that size)  ->  answers/bad_bets.csv

Rule of thumb: a bet is "bad" when, using only what was knowable at the moment it was struck,
the customer had the edge instead of us - or when a group of accounts got more money down
than any one customer is allowed. Hindsight (who won) is never used to flag a bet.

Causes, checked in this order (a bet gets the first that applies):

  feed_glitch_swapped_moneyline   our moneyline contradicted our own spread (a reference book
                                  sent home/away prices the wrong way round and we published it)
  linked_accounts_split_stake     3+ accounts with a record of betting together put the same bet
                                  on within a minute: one customer getting several limits
  in_play_latency                 live bet struck seconds before the bettor's own side scored on
                                  our feed, by an account that does this every time
  stale_line_after_injury_news    player ruled OUT in the news feed; our price had not moved yet
  stale_line_after_market_move    sharpest book had already jumped; we were still averaging in
                                  the books that had not
  stale_prop_after_injury_news    prop on a team whose starter was already ruled OUT (props are
                                  never re-priced after they open)
  correlated_sgp                  same-game parlay whose legs win together; priced as if unrelated
  off_market_line                 our spread/total/moneyline was beatable versus the sharp books
  prop_line_mispriced             flat -115 both ways on a line that is not a coin flip
  known_sharp_full_stake          $500+ pre-match bet from an account we could already identify as
                                  professional (proven closing-line record, or a weeks-old account
                                  betting four figures). The price may have been fine for a
                                  recreational customer; the size was wrong for this one.

Usage:  venv/bin/python src/bad_bets.py [--rebuild]
"""
from __future__ import annotations

import argparse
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

EV_WINDOW = 0.01     # inside a known stale window any real edge counts
EV_LINE = 0.03       # straight bets and parlays: customer expects +3% or better
EV_PROP = 0.05       # props: higher bar, a player's true average is known less precisely
CORR_RATIO = 1.05    # parlay's true chance at least 5% above the "unrelated legs" chance
COURTSIDE_P = 1e-4   # an account's live timing must be this unlikely to be chance
STARTER_MIN = 25.0   # an absent player matters to teammates' props if they average this many minutes
SHARP_STAKE = 500.0  # "full stake" for an account we already know is professional

CAUSE_TEXT = {
    "feed_glitch_swapped_moneyline": "Feed glitch: swapped moneyline published",
    "linked_accounts_split_stake": "Linked accounts splitting one bet",
    "in_play_latency": "In-play: bet struck before our feed saw the score",
    "stale_line_after_injury_news": "Stale line after injury news",
    "stale_line_after_market_move": "Stale line after the sharp book moved",
    "stale_prop_after_injury_news": "Stale prop after injury news",
    "correlated_sgp": "Correlated parlay priced as independent",
    "off_market_line": "Our line was off the sharp market",
    "prop_line_mispriced": "Prop line mispriced",
    "known_sharp_full_stake": "Known sharp allowed a full stake",
}


def classify(t: pd.DataFrame) -> pd.DataFrame:
    ev = c.events().set_index("event_id")
    pm = sim.player_means()
    groups, _ = s.linked_groups()
    group_of = dict(zip(groups.account_id, groups.group))
    ca = s.courtside_accounts()
    courtsiders = set(ca[(ca.p_value < COURTSIDE_P) & (ca.hits >= 4)].index)
    L = s.legs()
    gw = s.glitch_windows()
    our = c.our_pre()
    pros = accounts.known_pros_before_weekend()

    # bursts where >= 3 members of the same linked group bet the same pick within a minute
    t = t.copy()
    t["group"] = t.account_id.map(group_of)
    burst = t[t.cluster.notna() & t.group.notna()].groupby(["cluster", "group"]).account_id.nunique()
    burst_ok = set(burst[burst >= 3].index)

    def starter_out(row) -> str | None:
        """Name a starter on the prop player's own team who was already ruled OUT."""
        if not isinstance(row.players_out, str) or not row.players_out:
            return None
        ids = [row.player_id] if row.market == "prop" else list(L[(L.bet_id == row.bet_id) & L.player_id.notna()].player_id)
        teams = {pm.team.get(i) for i in ids}
        for o in row.players_out.split(","):
            if pm.team.get(o) in teams and pm.minutes.get(o, 0) >= STARTER_MIN:
                return o
        return None

    causes, notes = [], []
    for r in t.itertuples():
        cause, note = None, ""
        e = ev.loc[r.event_id] if isinstance(r.event_id, str) else None
        pct = f"{r.ev:+.1%}" if pd.notna(r.ev) else ""
        if r.in_glitch and r.market == "ml" and r.ev >= EV_WINDOW:
            g = gw[gw.game_id == r.game_id].iloc[0]
            cause = "feed_glitch_swapped_moneyline"
            note = (f"Our moneyline implied the home side wins {g.our_p_home:.0%} while our own spread implied "
                    f"{g.spread_says:.0%}. One reference book had its two moneyline prices the wrong way round; "
                    f"its spread and both other books contradicted it. Customer edge {pct}.")
        elif pd.notna(r.cluster) and (r.cluster, r.group) in burst_ok:
            cause = "linked_accounts_split_stake"
            note = (f"{int(r.cluster_accounts)} accounts placed this identical bet within {r.cluster_span_s:.0f}s "
                    f"for ${r.cluster_stake:,.0f} in total (single-account limit ${r.max_bet:,.0f}). They share a "
                    f"state and sign-up week and had already bet together inside two minutes at least "
                    f"{s.CO_BET_MIN} times in their history. Priced fairly for one customer, not for six.")
            if e is not None and r.event_phase == "before":
                note += f" The sharp books moved {r.event_secs:.0f}s later."
        elif r.phase == "live" and r.account_id in courtsiders and bool(r.courtside_hit):
            a = ca.loc[r.account_id]
            cause = "in_play_latency"
            note = (f"Struck {r.secs_to_next_event:.1f}s before a score for the bettor's side reached our feed. "
                    f"This account's in-play bets do that {int(a.hits)} times out of {int(a.live_bets)} "
                    f"(other customers: {a.baseline:.0%}); its earlier in-play history shows the same habit. "
                    f"We accept in-play bets instantly on a feed that is seconds behind the arena.")
        elif e is not None and r.event_phase == "stale" and r.market in ("ml", "spread", "total") and r.ev >= EV_WINDOW:
            row = our[(our.game_id == r.game_id) & (our.ts <= r.ts)]
            lag = c.fmt_secs(r.event_secs)
            if e.announced:
                cause = "stale_line_after_injury_news"
                note = (f"'{e.label}' hit the news feed {lag} before this bet. Our price only finished moving "
                        f"{c.fmt_secs((e.our_caught_ts - e.t_known).total_seconds())} after the news because it "
                        f"waits for the slowest reference book. Customer edge {pct}.")
            else:
                cause = "stale_line_after_market_move"
                note = (f"Our sharpest reference book had re-priced this game {lag} earlier "
                        f"({e.d_margin:+.1f} pts on the spread, {e.d_total:+.1f} on the total) with nothing in the "
                        f"news feed. We kept averaging in the books that had not moved. Customer edge {pct}.")
        elif r.market in ("prop", "sgp") and r.ev >= EV_LINE and starter_out(r):
            o = starter_out(r)
            cause = "stale_prop_after_injury_news"
            note = (f"{pm.player[o]} ({pm.team[o]}, {pm.minutes[o]:.0f} min a night) was already ruled OUT. "
                    f"Our prop lines are set once at open and were still built on that player playing. Customer edge {pct}.")
        elif r.market == "sgp" and r.ev >= EV_LINE and r.fair_p / r.p_if_independent >= CORR_RATIO:
            cause = "correlated_sgp"
            note = (f"Legs win together: true chance {r.fair_p:.1%} versus {r.p_if_independent:.1%} if they were "
                    f"unrelated. We multiplied the leg prices as if unrelated. Customer edge {pct}.")
        elif r.phase == "pre" and r.market in ("ml", "spread", "total") and r.ev >= EV_LINE:
            row = our[(our.game_id == r.game_id) & (our.ts <= r.ts)].iloc[-1]
            if r.market == "total":
                gap = f"our total {row.total_line:g} vs fair {r.fair_total:.1f}"
            else:
                gap = f"our spread {row.spread_line:+g} vs fair {-r.fair_margin:+.1f}"
            cause = "off_market_line"
            note = (f"Our equal-weight average of three books sat away from the two sharper ones ({gap}); the "
                    f"noisiest book was dragging it. Customer edge {pct}.")
        elif r.market in ("prop", "sgp") and r.ev >= EV_PROP:
            cause = "prop_line_mispriced"
            if r.market == "prop":
                mu = pm.loc[r.player_id, r.stat]
                note = (f"Line {r.line:g} priced -115 both ways, but this side wins about {r.fair_p:.0%} "
                        f"(season average {pm.loc[r.player_id, 'raw_' + r.stat]:.1f}; low counts are lopsided "
                        f"around a half-point line, and tonight's game total shifts scoring). Customer edge {pct}.")
            else:
                note = f"Parlay built on prop legs priced as coin flips that are not. Customer edge {pct}."
        elif r.phase == "pre" and r.stake >= SHARP_STAKE and r.account_id in pros.index:
            a = pros.loc[r.account_id]
            cause = "known_sharp_full_stake"
            if a.why.startswith("proven"):
                who = (f"This account had beaten our closing price by {a.clv_mean:+.1%} on average over "
                       f"{int(a.clv_n)} earlier bets (t={a.clv_t:.1f})")
            else:
                who = (f"This account was {int(a.age_days)} days old and had already beaten our closing price "
                       f"by {a.clv_mean:+.1%} on average over its {int(a.clv_n)} earlier bets (t={a.clv_t:.1f})")
            ref = " on a market with no reference price" if r.market in ("prop", "sgp") else ""
            note = f"{who}. We still took ${r.stake:,.0f}{ref}. Our own estimate of the customer's edge: {pct}."
        causes.append(cause)
        notes.append(note)
    t["cause"], t["known_at_the_time"] = causes, notes
    return t


def summary(t: pd.DataFrame) -> pd.DataFrame:
    f = t[t.cause.notna()]
    g = f.groupby("cause").agg(bets=("bet_id", "size"), accounts=("account_id", "nunique"), staked=("stake", "sum"),
                               expected_cost=("expected_cost", "sum"), actual_pnl=("book_pnl", "sum"),
                               avg_edge=("ev", "mean")).reindex([k for k in CAUSE_TEXT if k in set(f.cause)])
    return g.reset_index()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rebuild", action="store_true", help="recompute the bet table instead of using the cache")
    a = ap.parse_args()
    t = classify(s.bet_table(force=a.rebuild))
    flagged = t[t.cause.notna()].sort_values("bet_id")
    c.ANSWERS.mkdir(exist_ok=True)
    s.REVIEW.mkdir(parents=True, exist_ok=True)
    flagged[["bet_id", "cause"]].to_csv(c.ANSWERS / "bad_bets.csv", index=False)
    cols = ["bet_id", "cause", "ts", "account_id", "game_id", "phase", "market", "selection", "line", "player_id",
            "stat", "price", "stake", "result", "book_pnl", "fair_p", "ev", "expected_cost", "ev_close", "event_id",
            "known_at_the_time"]
    flagged[cols].to_csv(s.REVIEW / "bad_bets_detail.csv", index=False)
    t.to_csv(s.REVIEW / "bets_classified.csv", index=False)
    sm = summary(t)
    sm.to_csv(s.REVIEW / "bad_bets_by_cause.csv", index=False)

    con = Console() if sys.stdout.isatty() else Console(width=160)
    tot_pnl, tot_exp = t.book_pnl.sum(), -t.expected_cost.sum()
    con.print()
    con.print(Panel(Text.assemble(
        ("Part 2 · Bets we should never have taken\n", "bold"),
        f"{len(flagged)} of {len(t):,} bets flagged · ${flagged.stake.sum():,.0f} staked · "
        f"they were worth {c.money(flagged.expected_cost.sum())} to customers when struck · "
        f"we actually lost {c.money(-flagged.book_pnl.sum())} on them\n",
        f"Whole weekend: actual {c.money(tot_pnl)}; what the prices said we should make: {c.money(tot_exp)}"),
        box=box.HEAVY, border_style="red"))
    tb = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False,
               caption="Expected cost = stake x customer edge at the moment of the bet (no hindsight). "
                       "Actual = what those bets really cost us (negative = we lost).",
               caption_justify="left", caption_style="dim")
    for col, j in [("Cause", "left"), ("Bets", "right"), ("Accounts", "right"), ("Staked", "right"),
                   ("Avg edge", "right"), ("Expected cost", "right"), ("Actual P&L", "right")]:
        tb.add_column(col, justify=j)
    for r in sm.itertuples():
        tb.add_row(CAUSE_TEXT[r.cause], str(r.bets), str(r.accounts), c.money(r.staked), f"{r.avg_edge:+.1%}",
                   c.money(r.expected_cost), Text(c.money(r.actual_pnl), style="red" if r.actual_pnl < 0 else "green"))
    tb.add_row("Total", str(len(flagged)), str(flagged.account_id.nunique()), c.money(flagged.stake.sum()),
               f"{flagged.ev.mean():+.1%}", c.money(flagged.expected_cost.sum()), c.money(flagged.book_pnl.sum()),
               style="bold")
    con.print(tb)
    rest = t[t.cause.isna()]
    con.print(Text(f"Not flagged: {len(rest):,} bets, ${rest.stake.sum():,.0f} staked, priced to make us "
                   f"{c.money(-rest.expected_cost.sum())}, actually {c.money(rest.book_pnl.sum())}.", style="dim"))
    con.print(Text(f"Wrote {c.ANSWERS / 'bad_bets.csv'} and output/review/bad_bets_detail.csv", style="dim"))


if __name__ == "__main__":
    main()
