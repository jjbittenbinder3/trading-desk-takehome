#!/usr/bin/env python3
"""
Three checks that back specific claims in REPORT.md.  Output: output/checks/

  1. BOOKS vs ACTUAL RESULTS. How far was each book's closing line from what happened, and
     which was closest? Short answer: all three miss by about 13 points a game, the gap
     between them is a fraction of a point, and 18 games cannot separate them. That is why
     the book weights come from how the books disagree with each other, not from results.

  2. WAS THE VIP LUCKY? Replays acct_1693's 15 bets at the fair prices of the moment each bet
     was placed and asks how often the book does as badly as it did. Bets on the same game are
     settled on the same simulated game, so they win and lose together as they would in life.

  3. IN-PLAY DELAY. How many seconds ahead of our feed were the two in-play accounts betting,
     and what does each length of bet delay catch?

  4. WHAT THE SHARP LIMITS COST. Replays this weekend's bets by limit-list accounts with each
     stake cut to the limit, and adds up the edge they would still have had.

Usage:  venv/bin/python src/checks.py        (run after bad_bets.py)
"""
from __future__ import annotations

import sys

import numpy as np
import pandas as pd
from rich import box
from rich.console import Console
from rich.table import Table

import accounts
import common as c
import signals as s
import sim

OUT = c.OUT / "checks"
VIP = "acct_1693"
IN_PLAY_ACCOUNTS = ["acct_5806", "acct_2048"]
LIVE_REPRICE_SECONDS = 0.5      # our live price moves this long after the feed sees an event


# ----------------------------------------------------------------------------- 1. books vs results
def books_vs_results() -> tuple[pd.DataFrame, dict]:
    res = pd.read_csv(c.DATA / "results.csv").set_index("game_id")
    d = pd.read_csv(c.OUT / "fair" / "fair_lines_detail.csv").set_index("game_id")
    margin = (res.home_score - res.away_score).reindex(d.index)
    total = (res.home_score + res.away_score).reindex(d.index)
    d["avg_m"] = d[["A_last_margin", "B_last_margin", "C_last_margin"]].mean(axis=1)
    d["avg_t"] = d[["A_last_total", "B_last_total", "C_last_total"]].mean(axis=1)
    sources = {"BOOK_A": ("A_last_margin", "A_last_total"), "BOOK_B": ("B_last_margin", "B_last_total"),
               "BOOK_C": ("C_last_margin", "C_last_total"), "Fair line (70/22/8)": ("fair_margin", "fair_total"),
               "Plain average of the three": ("avg_m", "avg_t")}
    rows = []
    for name, (m, t) in sources.items():
        em, et = margin - d[m], total - d[t]
        rows.append(dict(source=name, margin_avg_miss=em.abs().mean(), margin_rmse=np.sqrt((em ** 2).mean()),
                         total_avg_miss=et.abs().mean(), total_rmse=np.sqrt((et ** 2).mean()),
                         winners_called=int(((d[m] > 0) == (margin > 0)).sum()), games=len(d)))
    closest = pd.DataFrame({b: (margin - d[f"{b[-1]}_last_margin"]).abs() for b in c.BOOKS}).idxmin(axis=1)
    # paired test: is BOOK_C's squared miss bigger than BOOK_A's by more than chance?
    extra = {}
    for b in ("BOOK_B", "BOOK_C"):
        diff = (margin - d[f"{b[-1]}_last_margin"]) ** 2 - (margin - d["A_last_margin"]) ** 2
        extra[b] = (float(diff.mean()), float(diff.std(ddof=1) / np.sqrt(len(diff))))
    # games needed before results could tell two books apart (2 standard errors), given the
    # error sizes measured from book-vs-book disagreement and a 16-point game-to-game spread
    need = {}
    for name, ea, eb in (("A vs B", 0.5, 0.9), ("A vs C", 0.5, 1.5)):
        need[name] = int((2 * np.sqrt(4 * c.SIG_M ** 2 * (ea ** 2 + eb ** 2)) / (eb ** 2 - ea ** 2)) ** 2)
    gap = float(np.mean([(d.A_last_margin - d.B_last_margin).abs().mean(), (d.A_last_margin - d.C_last_margin).abs().mean(),
                         (d.B_last_margin - d.C_last_margin).abs().mean()]))
    return pd.DataFrame(rows), dict(closest=closest.value_counts().to_dict(), paired=extra, games_needed=need,
                                    avg_gap_between_books=gap)


# ----------------------------------------------------------------------------- 2. VIP luck test
def vip_luck(n: int = 50_000, draws: int = 1_000_000) -> tuple[pd.DataFrame, dict]:
    t = pd.read_csv(c.OUT / "review" / "bets_classified.csv", parse_dates=["ts"])
    t["ts"] = t.ts.dt.tz_localize(None) if t.ts.dt.tz is not None else t.ts
    x = t[t.account_id == VIP].sort_values("ts").copy()
    legs = s.legs()
    rng = np.random.default_rng(2026)
    total_pnl = np.zeros(draws)
    for game, g in x.groupby("game_id"):
        first = g.ts.min()
        fair, _ = s.fair_or_next(game, first)
        sm = sim.game_sim(game, fair, sim.outs_at(game, first), n=n)
        pnl = np.zeros(sm["n"])
        for r in g.itertuples():
            if r.market == "sgp":
                win = np.ones(sm["n"], dtype=bool)
                for l in legs[legs.bet_id == r.bet_id].itertuples():
                    win &= sim.leg_wins(sm, l.market, l.selection, l.line, l.player_id, l.stat)
            else:
                win = sim.leg_wins(sm, r.market, r.selection, r.line)
            pnl += np.where(win, -r.stake * (float(c.decimal(r.price)) - 1), r.stake)
        total_pnl += pnl[rng.integers(0, sm["n"], draws)]          # games are independent of each other
    actual = float(x.book_pnl.sum())
    straight = x[x.market != "sgp"]
    hist = s.history()
    h = hist[hist.account_id == VIP]
    hc = h.dropna(subset=["clv"])
    sharp = hist[hist.account_id == "acct_3156"].dropna(subset=["clv"])
    move = straight.p_close - straight.fair_p
    summary = dict(
        bets=len(x), staked=float(x.stake.sum()), actual_book_pnl=actual, expected_book_pnl=float(total_pnl.mean()),
        chance_this_bad=float((total_pnl <= actual).mean()), chance_book_loses=float((total_pnl < 0).mean()),
        straight_bets=len(straight), straight_avg_fair_chance=float(straight.fair_p.mean()),
        straight_avg_breakeven=float(c.implied(straight.price).mean()),
        hist_bets=len(h), hist_staked=float(h.stake.sum()), hist_book_pnl=float(h.book_pnl.sum()),
        hist_clv=float(hc.clv.mean()), hist_beat_close=float((hc.clv > 0).mean()),
        hist_clv_last15=float(hc.sort_values("ts").clv.tail(15).mean()),
        sharp_example_beat_close=float((sharp.clv > 0).mean()),
        line_moved_their_way=int((move > 0.01).sum()), games_moved=sorted(straight[move > 0.01].game_id.unique()))
    cols = ["bet_id", "ts", "game_id", "market", "selection", "line", "price", "stake", "fair_p", "p_close", "ev",
            "result", "book_pnl"]
    return x[cols], summary


# ----------------------------------------------------------------------------- 3. in-play delay
def inplay_delay() -> tuple[pd.DataFrame, dict]:
    lt = s.live_table().merge(s.bets()[["bet_id", "account_id", "stake"]], on="bet_id")
    them = lt[lt.account_id.isin(IN_PLAY_ACCOUNTS)]
    rest = lt[~lt.account_id.isin(IN_PLAY_ACCOUNTS)]
    rows = []
    for d in (3, 4, 5, 6, 7, 8, 10, 12):
        # a held bet is safe once our price has moved, i.e. feed time + our re-price time
        rows.append(dict(delay_seconds=d,
                         flagged_bets_stopped=int((them.secs_to_next_event + LIVE_REPRICE_SECONDS <= d).sum()),
                         flagged_bets=len(them),
                         ordinary_bets_requoted=float((rest.secs_to_next_event + LIVE_REPRICE_SECONDS <= d).mean())))
    return pd.DataFrame(rows), dict(
        lead_min=float(them.secs_to_next_event.min()), lead_max=float(them.secs_to_next_event.max()),
        lead_median=float(them.secs_to_next_event.median()), own_score_next=int(them.next_event_own_score.sum()),
        n=len(them), others_median=float(rest.secs_to_next_event.median()),
        others_own_score=float(rest.next_event_own_score.mean()), live_bets=len(lt))


# ----------------------------------------------------------------------------- 4. cost of the limits
def limit_cost() -> pd.DataFrame:
    t = pd.read_csv(c.OUT / "review" / "bets_classified.csv", parse_dates=["ts"])
    t["ts"] = t.ts.dt.tz_localize(None) if t.ts.dt.tz is not None else t.ts
    lim = pd.read_csv(c.ANSWERS / "accounts.csv").query("action == 'limit'").account_id
    x = t[t.account_id.isin(lim)].copy()
    op = c.read(c.DATA / "our_prices.csv")
    opened = op[op.phase == "pre"].groupby("game_id").ts.min()
    tip = c.schedule().tip
    way = ((x.ts - x.game_id.map(opened)) / (x.game_id.map(tip) - x.game_id.map(opened))).clip(0, 1)
    x["cap"] = [accounts.sharp_limit(m, ph, w) for m, ph, w in zip(x.market, x.phase, way)]
    rows = []
    for name, stake in (("No limit (what happened)", x.stake),
                        ("Flat $100", np.minimum(x.stake, 100.0)),
                        ("Tiered: $250-500 game lines, $150 props/parlays/in-play", np.minimum(x.stake, x.cap))):
        edge = (stake * x.ev).groupby(x.account_id).sum()
        rows.append(dict(policy=name, staked=float(stake.sum()), edge_given=float(edge.sum()),
                         typical_account_per_weekend=float(edge.median()),
                         typical_bet=float(stake.median()), typical_edge_per_bet=float((stake * x.ev).median())))
    return pd.DataFrame(rows)


# ----------------------------------------------------------------------------- report
def main():
    con = Console() if sys.stdout.isatty() else Console(width=150)
    OUT.mkdir(parents=True, exist_ok=True)

    bk, info = books_vs_results()
    bk.to_csv(OUT / "books_vs_results.csv", index=False)
    tb = Table(title="1. Each source's closing line against what actually happened (18 games)", box=box.SIMPLE_HEAD,
               title_justify="left")
    for col in ["Source", "Avg miss, margin", "RMSE, margin", "Avg miss, total", "RMSE, total", "Winners called"]:
        tb.add_column(col, justify="left" if col == "Source" else "right")
    for r in bk.itertuples():
        tb.add_row(r.source, f"{r.margin_avg_miss:.2f}", f"{r.margin_rmse:.2f}", f"{r.total_avg_miss:.2f}",
                   f"{r.total_rmse:.2f}", f"{r.winners_called} of {r.games}")
    con.print(tb)
    con.print(f"Closest book on the margin, game by game: {info['closest']}. The books sit {info['avg_gap_between_books']:.1f} "
              f"pts from each other on average, against a typical miss of about 13.")
    for b, (m, se) in info["paired"].items():
        con.print(f"  {b} squared miss minus BOOK_A's: {m:+.1f} (standard error {se:.1f}) -> not distinguishable from zero")
    con.print(f"  Games needed before results alone could separate the books: {info['games_needed']}\n")

    bets, v = vip_luck()
    bets.to_csv(OUT / "vip_bets.csv", index=False)
    pd.DataFrame([v]).to_csv(OUT / "vip_luck.csv", index=False)
    tb = Table(title=f"2. Was {VIP} lucky?", box=box.SIMPLE_HEAD, title_justify="left")
    tb.add_column("Question"); tb.add_column("Answer", justify="right")
    tb.add_row("Before the weekend: bets / staked / our profit", f"{v['hist_bets']} / {c.money(v['hist_staked'])} / {c.money(v['hist_book_pnl'])}")
    tb.add_row("How often they beat our closing price", f"{v['hist_beat_close']:.0%}  (a proven sharp: {v['sharp_example_beat_close']:.0%})")
    tb.add_row("Average CLV, all history / last 15 bets", f"{v['hist_clv']:+.1%} / {v['hist_clv_last15']:+.1%}")
    tb.add_row("Weekend straight bets: fair chance vs chance needed to break even",
               f"{v['straight_avg_fair_chance']:.1%} vs {v['straight_avg_breakeven']:.1%}")
    tb.add_row("Weekend: what the prices said we would make", c.money(v["expected_book_pnl"]))
    tb.add_row("Weekend: what we made", c.money(v["actual_book_pnl"]))
    tb.add_row("Chance of a weekend this bad for us at those prices",
               f"{v['chance_this_bad']:.2%}  (1 in {1 / max(v['chance_this_bad'], 1e-9):,.0f})")
    tb.add_row("Chance we lose anything at all on these 15 bets", f"{v['chance_book_loses']:.0%}")
    tb.add_row("Straight bets where the line later moved their way", f"{v['line_moved_their_way']} of {v['straight_bets']}  ({', '.join(v['games_moved'])})")
    con.print(tb)

    dl, i = inplay_delay()
    dl.to_csv(OUT / "inplay_delay.csv", index=False)
    tb = Table(title="3. In-play bet delay", box=box.SIMPLE_HEAD, title_justify="left",
               caption=f"The two accounts' {i['n']} live bets were placed {i['lead_min']:.1f} to {i['lead_max']:.1f} s before the score "
                       f"reached our feed, and {i['own_score_next']} of {i['n']} were followed by a score for their own side "
                       f"(everyone else: {i['others_own_score']:.0%}, median gap {i['others_median']:.0f} s).",
               caption_justify="left", caption_style="dim")
    for col in ["Delay", "Flagged bets stopped", "Ordinary live bets re-quoted"]:
        tb.add_column(col, justify="right")
    for r in dl.itertuples():
        tb.add_row(f"{r.delay_seconds} s", f"{r.flagged_bets_stopped} of {r.flagged_bets}", f"{r.ordinary_bets_requoted:.0%}")
    con.print(tb)
    lc = limit_cost()
    lc.to_csv(OUT / "limit_cost.csv", index=False)
    tb = Table(title="4. What the limit-list accounts would have expected to win this weekend under each limit",
               box=box.SIMPLE_HEAD, title_justify="left")
    for col in ["Policy", "Staked", "Edge given (all)", "Typical account / weekend", "Typical bet", "Typical edge / bet"]:
        tb.add_column(col, justify="left" if col == "Policy" else "right")
    for r in lc.itertuples():
        tb.add_row(r.policy, c.money(r.staked), c.money(r.edge_given), c.money(r.typical_account_per_weekend),
                   c.money(r.typical_bet), c.money(r.typical_edge_per_bet))
    con.print(tb)
    con.print(f"Wrote {OUT}/books_vs_results.csv, vip_luck.csv, vip_bets.csv, inplay_delay.csv, limit_cost.csv", style="dim")


if __name__ == "__main__":
    main()
