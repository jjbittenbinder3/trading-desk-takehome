#!/usr/bin/env python3
"""
Clean the reference-book feed (odds.csv) into a copy. The original is only read, never written.

Outputs (in output/clean/ by default):
    odds_clean.csv      same columns as odds.csv, bad ticks removed
    odds_audit.csv      every tick we dropped or flagged, with the reason
    closing_status.csv  each book's closing price per game, and whether it is usable

What gets DROPPED, in this order:
    1. broken rows       missing values, unknown game, tick at/after tip, duplicate tick_id,
                         |odds| < 100, a line not ending in .5, or vig outside 0-10%
                         (no rows in this dataset; kept as guards for reruns)
    2. swapped_moneyline the moneyline names the other team as favourite than the same
                         tick's spread does: the ML sides were swapped in the feed
    3. repeat_tick       identical in every price to the same book's previous tick for the
                         game. It carries no information, and keeping it makes a frozen
                         feed look fresh.
    4. stale_after_news  ticks a book sent after confirmed OUT news but before it had
                         moved at least halfway to the new price. Those prices are the
                         old line with a new timestamp. Only OUT news counts: questionable
                         and will-play items move the market little and ambiguously, and
                         a book that disagrees with them for hours isn't stale.

What gets FLAGGED but kept:
    spike                a single tick far from both neighbours that then reverts. The tick
                         is internally consistent, so it's a noisy quote, not a broken one.

Closing status per (book, game):
    stale_on_news        a confirmed news move happened after the book's last usable
                         tick, so its close never saw the news: DON'T USE.
    drifted              the other books moved materially after this book's last tick.
                         Usable but worth down-weighting.

Usage:
    venv/bin/python src/clean_odds.py
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

import news_reaction as nr

PRICE_COLS = ["ml_home", "ml_away", "spread_line", "spread_home", "spread_away",
              "total_line", "over", "under"]
ODDS_COLS = ["ml_home", "ml_away", "spread_home", "spread_away", "over", "under"]

REASON_TEXT = {
    "missing_value": "missing price",
    "unknown_game": "game not in schedule",
    "at_or_after_tip": "tick at/after tip",
    "duplicate_tick_id": "duplicate tick_id",
    "bad_odds": "|odds| < 100",
    "line_not_half": "line not ending in .5",
    "vig_out_of_range": "vig outside 0-10%",
    "swapped_moneyline": "moneyline sides swapped",
    "repeat_tick": "repeat of previous tick (frozen/duplicate)",
    "stale_after_news": "stale: sent after news, before book reacted",
    "spike": "one-tick spike (kept)",
}


def fair_cols(df: pd.DataFrame, sigma_m: float) -> pd.DataFrame:
    """No-vig home win prob and the home margin implied by the ML and by the spread."""
    ph, pa = nr.implied(df.ml_home), nr.implied(df.ml_away)
    sh, sa = nr.implied(df.spread_home), nr.implied(df.spread_away)
    po, pu = nr.implied(df.over), nr.implied(df.under)
    df["home_p"] = ph / (ph + pa)
    df["vig_ml"], df["vig_sp"], df["vig_tot"] = ph + pa - 1, sh + sa - 1, po + pu - 1
    df["margin_from_ml"] = sigma_m * nr._ppf(df.home_p)
    df["margin_from_spread"] = -df.spread_line + sigma_m * nr._ppf(sh / (sh + sa))
    return df


def check_broken(o: pd.DataFrame, sched: pd.DataFrame) -> pd.Series:
    reason = pd.Series("", index=o.index)

    def tag(mask, r):
        reason[mask & (reason == "")] = r

    tag(o[PRICE_COLS].isna().any(axis=1), "missing_value")
    tag(~o.game_id.isin(sched.index), "unknown_game")
    tip = o.game_id.map(sched.tip)
    tag(tip.notna() & (o.ts >= tip), "at_or_after_tip")
    tag(o.tick_id.duplicated(), "duplicate_tick_id")
    tag((o[ODDS_COLS].abs() < 100).any(axis=1), "bad_odds")
    tag(((o[["spread_line", "total_line"]] * 2) % 2 != 1).any(axis=1), "line_not_half")
    tag(~o[["vig_ml", "vig_sp", "vig_tot"]].apply(lambda c: c.between(0, 0.10)).all(axis=1), "vig_out_of_range")
    return reason


def main():
    root = Path(__file__).resolve().parent.parent
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--data", type=Path, default=root / "trading-desk-takehome" / "data")
    p.add_argument("--out", type=Path, default=root / "output" / "clean")
    p.add_argument("--swap-pts", type=float, default=6.0,
                   help="ML-vs-spread margin disagreement (pts) that marks swapped ML sides. "
                        "Normal ticks stay within about +/-3.3.")
    p.add_argument("--spike-prob", type=float, default=0.06,
                   help="home win prob jump that counts as a one-tick spike")
    p.add_argument("--stale-statuses", default="OUT",
                   help="comma-separated news statuses (OUT, QUESTIONABLE, PLAYING) that can make "
                        "a book's later ticks stale")
    p.add_argument("--drift-prob", type=float, default=0.025,
                   help="other books' ML move after this book's last tick that marks its close drifted")
    p.add_argument("--drift-total", type=float, default=1.5,
                   help="same, for the total (points)")
    a = p.parse_args()
    sigma_m = 12.0

    raw = pd.read_csv(a.data / "odds.csv")                      # the original, read-only
    o = raw.copy()
    o["ts"] = pd.to_datetime(o.ts, utc=True).dt.tz_localize(None)
    sched = nr.read(a.data / "schedule.csv", ("tip",)).set_index("game_id")
    o = fair_cols(o, sigma_m)

    # ------------------------------------------------------------------ 1. broken rows
    o["reason"] = check_broken(o, sched)

    # ------------------------------------------------------------------ 2. swapped moneyline
    disagree = (o.margin_from_ml - o.margin_from_spread).abs()
    o.loc[(o.reason == "") & (disagree > a.swap_pts), "reason"] = "swapped_moneyline"

    # ------------------------------------------------------------------ 3. repeated ticks
    o = o.sort_values(["book", "game_id", "ts", "tick_id"])
    alive = o.reason == ""
    prev = o[alive].groupby(["book", "game_id"])[PRICE_COLS].shift()
    same = (o.loc[alive, PRICE_COLS] == prev).all(axis=1)
    o.loc[same[same].index, "reason"] = "repeat_tick"

    # ------------------------------------------------------------------ 4. stale after news
    na = nr.build_parser().parse_args(["--data", str(a.data)])
    d = nr.load(a.data, na.sigma_margin, na.sigma_total)
    rx, _ = nr.analyse(d, na)
    moves = rx[(rx.side_move | rx.total_move) & rx.status.isin(a.stale_statuses.split(","))]
    news_log = []
    for m in moves.itertuples():
        tags = [t for t, on in (("side", m.side_move), ("total", m.total_move)) if on]
        for b in nr.BOOKS:
            t50s = [getattr(m, f"{b}_{t}_t50_s") for t in tags]
            reacted_at = (m.ts + pd.Timedelta(seconds=max(t50s))) if all(np.isfinite(t50s)) else m.tip
            mask = ((o.book == b) & (o.game_id == m.game_id) & (o.ts > m.ts) & (o.ts < reacted_at)
                    & (o.reason == ""))
            o.loc[mask, "reason"] = "stale_after_news"
            news_log.append(dict(news_id=m.news_id, game_id=m.game_id, headline=m.headline, book=b,
                                 news_ts=m.ts, reacted_at=reacted_at if reacted_at < m.tip else pd.NaT,
                                 stale_ticks_dropped=int(mask.sum())))
    news_log = pd.DataFrame(news_log)

    # ------------------------------------------------------------------ flag-only: spikes
    keep = o.reason == ""
    k = o[keep]
    g = k.groupby(["book", "game_id"]).home_p
    pv, nx = g.shift(1), g.shift(-1)
    spike = ((k.home_p - pv).abs() > a.spike_prob) & ((k.home_p - nx).abs() > a.spike_prob) & \
            ((nx - pv).abs() < a.spike_prob / 2)
    o["flag"] = ""
    o.loc[spike[spike].index, "flag"] = "spike"

    # ------------------------------------------------------------------ write the cleaned copy
    a.out.mkdir(parents=True, exist_ok=True)
    clean = raw[raw.tick_id.isin(o.loc[o.reason == "", "tick_id"])]
    clean.to_csv(a.out / "odds_clean.csv", index=False)

    audit = o[(o.reason != "") | (o.flag != "")].copy()
    audit["action"] = np.where(audit.reason != "", "drop", "keep")
    audit["why"] = np.where(audit.reason != "", audit.reason, audit.flag)
    audit = audit.sort_values("tick_id")
    audit_cols = ["tick_id", "ts", "book", "game_id", "action", "why"] + PRICE_COLS
    audit[audit_cols].to_csv(a.out / "odds_audit.csv", index=False)

    # ------------------------------------------------------------------ closing status per book/game
    kept = o[o.reason == ""].sort_values("ts")
    rows = []
    for gid, tip in sched.tip.items():
        gk = kept[kept.game_id == gid]
        for b in nr.BOOKS:
            bk = gk[gk.book == b]
            if bk.empty:
                rows.append(dict(game_id=gid, book=b, status="no_prices"))
                continue
            last = bk.iloc[-1]
            # confirmed news on this game after the book's last usable tick
            late_news = moves[(moves.game_id == gid) & (moves.ts > last.ts)]
            # how far the other books moved between this book's last tick and tip
            oth = gk[gk.book != b]
            def other_state(t):
                rr = [oth[(oth.book == x) & (oth.ts <= t)].tail(1) for x in nr.BOOKS if x != b]
                rr = pd.concat([r for r in rr if len(r)])
                return (rr.home_p.mean(), rr.total_line.mean()) if len(rr) else (np.nan, np.nan)
            p0, t0 = other_state(last.ts)
            p1, t1 = other_state(tip)
            dp, dt = p1 - p0, t1 - t0
            if len(late_news):
                status = "stale_on_news"
            elif (np.isfinite(dp) and abs(dp) >= a.drift_prob) or (np.isfinite(dt) and abs(dt) >= a.drift_total):
                status = "drifted"
            else:
                status = "ok"
            rows.append(dict(
                game_id=gid, book=b, status=status, tip=tip, last_tick_ts=last.ts,
                mins_before_tip=(tip - last.ts).total_seconds() / 60,
                close_ml_home=last.ml_home, close_ml_away=last.ml_away, close_home_p=last.home_p,
                close_spread_line=last.spread_line, close_spread_home=last.spread_home,
                close_spread_away=last.spread_away, close_total_line=last.total_line,
                close_over=last.over, close_under=last.under,
                others_dp_since=dp, others_dtotal_since=dt,
                late_news="; ".join(late_news.headline) if len(late_news) else ""))
    closing = pd.DataFrame(rows)
    closing.to_csv(a.out / "closing_status.csv", index=False)

    # ------------------------------------------------------------------ report
    con = Console() if sys.stdout.isatty() else Console(width=150)
    n_drop = (o.reason != "").sum()
    con.print()
    con.print(Panel(Text.assemble(
        ("Reference feed cleaning\n", "bold"),
        f"{len(raw):,} ticks in → {len(clean):,} kept · {n_drop} dropped · {(o.flag != '').sum()} flagged\n",
        (f"Original untouched: {a.data / 'odds.csv'}\nCleaned copy:       {a.out / 'odds_clean.csv'}", "dim")),
        box=box.HEAVY, border_style="blue"))

    t = Table(title="Ticks dropped or flagged, by reason and book", title_justify="left", title_style="bold",
              box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
    t.add_column("Reason")
    t.add_column("Action")
    for b in nr.BOOKS:
        t.add_column(b, justify="right")
    t.add_column("Total", justify="right")
    counts = audit.groupby(["why", "action", "book"]).size().unstack("book", fill_value=0)
    for (why, action), r in counts.iterrows():
        cells = [Text(str(int(r.get(b, 0))), style="bold red" if r.get(b, 0) and action == "drop" else
                      "" if r.get(b, 0) else "dim") for b in nr.BOOKS]
        t.add_row(REASON_TEXT.get(why, why), Text(action, style="red" if action == "drop" else "yellow"),
                  *cells, str(int(r.sum())))
    con.print(t)
    con.print(Text("Every book's tick count: " + " · ".join(
        f"{b} {(raw.book == b).sum():,} → {(clean.book == b).sum():,}" for b in nr.BOOKS), style="dim"))

    # detail for the small, important groups
    for why in ["swapped_moneyline", "spike"]:
        sub = audit[audit.why == why]
        if sub.empty:
            continue
        dt_ = Table(title=REASON_TEXT[why], title_justify="left", title_style="bold",
                    box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
        for c in ["tick", "time (UTC)", "book", "game", "ML home", "ML away", "spread", "total"]:
            dt_.add_column(c, justify="right" if c not in ("book", "game") else "left")
        for r in sub.itertuples():
            dt_.add_row(str(r.tick_id), f"{r.ts:%a %H:%M:%S}", r.book, r.game_id, f"{r.ml_home:+d}",
                        f"{r.ml_away:+d}", f"{r.spread_line:+g}", f"{r.total_line:g}")
        con.print(dt_)

    if len(news_log):
        nt = Table(title="Stale-after-news ticks dropped (book still on the old line)", title_justify="left",
                   title_style="bold", box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False,
                   caption="Ticks that were exact repeats are counted under 'repeat' above, not here "
                           "(e.g. BOOK_C's frozen run on g18).", caption_justify="left", caption_style="dim")
        for c in ["News", "Game", "Book", "Reacted after", "Ticks dropped"]:
            nt.add_column(c, justify="right" if c in ("Reacted after", "Ticks dropped") else "left")
        for r in news_log.itertuples():
            after = nr.fmt_secs((r.reacted_at - r.news_ts).total_seconds()) if pd.notna(r.reacted_at) else "never"
            nt.add_row(r.headline, r.game_id, r.book,
                       Text(after, style="bold red" if after == "never" or
                            (pd.notna(r.reacted_at) and (r.reacted_at - r.news_ts).total_seconds() > 300) else ""),
                       Text(str(r.stale_ticks_dropped), style="bold red" if r.stale_ticks_dropped else "dim"))
        con.print(nt)

    this = closing[closing.game_id.str.startswith("g")]
    ct = Table(title="Closing price status, this weekend (g01–g18)", title_justify="left", title_style="bold",
               box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False,
               caption="ok = usable · drifted = other books moved after its last tick (down-weight) · "
                       "stale_on_news = never saw confirmed news (don't use)",
               caption_justify="left", caption_style="dim")
    ct.add_column("Game")
    for b in nr.BOOKS:
        ct.add_column(f"{b} close", justify="right")
    style = {"ok": "green", "drifted": "yellow", "stale_on_news": "bold red", "no_prices": "dim"}
    for gid, gg in this.groupby("game_id"):
        cells = []
        for b in nr.BOOKS:
            r = gg[gg.book == b].iloc[0]
            if r.status == "no_prices":
                cells.append(Text("no prices", style="dim"))
                continue
            label = f"{r.close_home_p:.1%} · {r.close_spread_line:+g} · {r.close_total_line:g}  " \
                    f"({r.mins_before_tip:.0f}m) {r.status}"
            cells.append(Text(label, style=style[r.status]))
        home, away = sched.loc[gid, ["home", "away"]]
        ct.add_row(f"{gid} {away}@{home}", *cells)
    con.print(ct)
    con.print(Text("Close shown as: no-vig home win % · home spread · total  (minutes before tip of last usable tick)",
                   style="dim"))
    summ = this.status.value_counts()
    con.print(Text("Closing status counts: " + " · ".join(f"{k} {v}" for k, v in summ.items()), style="bold"))
    con.print(Text(f"Wrote odds_clean.csv, odds_audit.csv, closing_status.csv to {a.out}", style="dim"))


if __name__ == "__main__":
    main()
