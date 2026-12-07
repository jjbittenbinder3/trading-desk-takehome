#!/usr/bin/env python3
"""
Part 1. Fair (no-vig) closing lines for g01-g18  ->  answers/fair_lines.csv

Method (all constants live in common.py):
  1. Start from the cleaned feed (output/clean/odds_clean.csv).
  2. Read each book's fair home margin from its spread and fair total from its total line,
     removing vig additively (the way the books apply it).
  3. Per book, take a recency-weighted average of its last 3 hours (half-life 45 min), never
     reaching back across a market event (injury news or an unannounced re-pricing).
     Books converge toward tip and each book's noise is slow-moving, so a short average of
     recent prices beats the single last tick, especially on totals.
  4. Blend the books 70 / 22 / 8 (A / B / C), i.e. by 1 / (measured noise)^2.
  5. Home win probability = Phi(margin / 16).

Also written: output/fair/fair_lines_detail.csv with every book's contribution and the
independent model's line next to it.

Usage:  venv/bin/python src/fair_lines.py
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


def build() -> tuple[pd.DataFrame, pd.DataFrame]:
    sched = c.schedule()
    model_path = c.OUT / "model" / "model_lines.csv"
    model = pd.read_csv(model_path).set_index("game_id") if model_path.exists() else None
    ev = c.events()
    rows, detail = [], []
    for g in [x for x in sched.index if x.startswith("g")]:
        tip = sched.loc[g, "tip"]
        f = c.fair_at(g, tip, detail=True)
        last_tick = {b: c.book_ticks(b, g)[lambda d: d.ts < tip].iloc[-1] for b in c.BOOKS}
        row = dict(game_id=g, home_win_prob=round(f["home_p"], 4), fair_spread=round(-f["margin"], 2),
                   fair_total=round(f["total"], 2))
        rows.append(row)
        d = dict(game_id=g, home=sched.loc[g, "home"], away=sched.loc[g, "away"], tip=tip,
                 fair_margin=f["margin"], fair_total=f["total"], home_win_prob=f["home_p"],
                 books_used=f["books_used"],
                 events="; ".join(ev[ev.game_id == g].label))
        for r in f["detail"]:
            k = r["book"][-1]
            d[f"{k}_margin"], d[f"{k}_total"] = r["margin"], r["total"]
            d[f"{k}_weight"], d[f"{k}_ticks"] = r["weight"], r["ticks"]
        for b in c.BOOKS:
            k = b[-1]
            d[f"{k}_last_margin"], d[f"{k}_last_total"] = last_tick[b].m, last_tick[b].t
            d[f"{k}_last_tick_min_before_tip"] = (tip - last_tick[b].ts).total_seconds() / 60
        if model is not None and g in model.index:
            d["model_margin"], d["model_total"] = model.loc[g, "fair_margin"], model.loc[g, "fair_total"]
            d["gap_margin"], d["gap_total"] = f["margin"] - d["model_margin"], f["total"] - d["model_total"]
        detail.append(d)
    return pd.DataFrame(rows), pd.DataFrame(detail)


def main():
    lines, detail = build()
    c.ANSWERS.mkdir(exist_ok=True)
    (c.OUT / "fair").mkdir(parents=True, exist_ok=True)
    lines.to_csv(c.ANSWERS / "fair_lines.csv", index=False)
    detail.to_csv(c.OUT / "fair" / "fair_lines_detail.csv", index=False)

    con = Console() if sys.stdout.isatty() else Console(width=150)
    con.print()
    con.print(Panel(Text.assemble(
        ("Part 1 · Fair closing lines\n", "bold"),
        f"Book weights A/B/C = {c.BOOK_W['BOOK_A']:.0%} / {c.BOOK_W['BOOK_B']:.0%} / {c.BOOK_W['BOOK_C']:.0%} · "
        f"recency half-life {c.HALF_LIFE_MIN:.0f} min · margin sd {c.SIG_M} · total sd {c.SIG_T} · additive vig removal"),
        box=box.HEAVY, border_style="blue"))
    t = Table(box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False,
              caption="Per-book columns are each book's recency-weighted margin / total. "
                      "Model gap = fair minus our independent model (margin / total).",
              caption_justify="left", caption_style="dim")
    for col, j in [("Game", "left"), ("Home win", "right"), ("Fair spread", "right"), ("Fair total", "right"),
                   ("BOOK_A", "right"), ("BOOK_B", "right"), ("BOOK_C", "right"), ("Model gap", "right"),
                   ("Note", "left")]:
        t.add_column(col, justify=j)
    for d in detail.itertuples():
        gap = Text("–", style="dim")
        if hasattr(d, "gap_margin") and np.isfinite(d.gap_margin):
            big = abs(d.gap_margin) > 4 or abs(d.gap_total) > 6
            gap = Text(f"{d.gap_margin:+.1f} / {d.gap_total:+.1f}", style="bold red" if big else "")
        cells = []
        for k in "ABC":
            m = getattr(d, f"{k}_margin", np.nan)
            cells.append(f"{-m:+.1f} / {getattr(d, f'{k}_total'):.1f}" if np.isfinite(m) else Text("stale", style="red"))
        t.add_row(f"{d.game_id} {d.away}@{d.home}", f"{d.home_win_prob:.1%}", f"{-d.fair_margin:+.2f}",
                  f"{d.fair_total:.2f}", *cells, gap, Text(d.events[:58], style="yellow") if d.events else "")
    con.print(t)
    con.print(Text(f"Wrote {c.ANSWERS / 'fair_lines.csv'} and output/fair/fair_lines_detail.csv", style="dim"))


if __name__ == "__main__":
    main()
