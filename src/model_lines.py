#!/usr/bin/env python3
"""
Our own lines, built without looking at any book.

Inputs:  players.csv + season_games.csv (240 season games), results.csv (this weekend's
         finished games), schedule.csv, news.csv. odds.csv is NOT used to build the lines.

Model
-----
1. Team scores. Summing player points per game reproduces every final score (checked on
   this weekend's box scores), so we rebuild all 240 season scores that way.

2. Ratings. Each team gets an offence and a defence rating, plus one home-court term:
       home_pts = mu + home_adv + off[home] - def[away]
       away_pts = mu            + off[away] - def[home]
   Fit by weighted ridge least squares. Ridge pulls teams toward average when there's
   little data; the weights can decay with game age so recent form counts more.
   The ridge strength and half-life are chosen by walk-forward testing on the season:
   predict each date using only games before it, keep the setting with the lowest error.

3. Walk-forward at the weekend too. A game is rated using every game that had finished
   (tip + 3h) before its own tip, so Sunday's lines use Friday's and Saturday's results.

4. Injuries. Players ruled OUT in news.csv before tip are taken off their team:
       points lost = minutes x (player pts/min - team bench pts/min) x (1 - absorb)
   "bench" = the 5 lowest-minute players on the team. absorb (default 0.5) is the share
   teammates win back through extra usage. Nobody missed a game all season, so this
   can't be fitted from the data: it's an explicit assumption, printed in the output.
   Losing a scorer lowers the team's points, so it moves the margin and total equally.

5. Prices. Home win prob = Phi(margin / sigma_margin), with sigma = the walk-forward
   prediction error, so the uncertainty is measured, not assumed.

Outputs (output/model/):
    model_lines.csv   one row per game (this weekend + next): fair spread, total, home win prob
    model_fit.csv     the hyper-parameter search
    team_ratings.csv  final ratings

Usage:
    venv/bin/python src/model_lines.py
    venv/bin/python src/model_lines.py --absorb 0.3
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path
from statistics import NormalDist

import numpy as np
import pandas as pd
from rich import box
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

_N = NormalDist()


# --------------------------------------------------------------------------- data
def utc(s):
    return pd.to_datetime(s, utc=True).dt.tz_localize(None)


def load(data: Path):
    players = pd.read_csv(data / "players.csv")
    season = pd.read_csv(data / "season_games.csv")
    sched = pd.read_csv(data / "schedule.csv")
    sched["tip"] = utc(sched.tip)
    results = pd.read_csv(data / "results.csv")
    results["tip"] = utc(results.tip)
    news = pd.read_csv(data / "news.csv")
    news["ts"] = utc(news.ts)

    # season scores from player points
    pts = players.groupby(["game_id", "team"]).pts.sum()
    season["home_pts"] = [pts[(g, t)] for g, t in zip(season.game_id, season.home)]
    season["away_pts"] = [pts[(g, t)] for g, t in zip(season.game_id, season.away)]
    # season_games has dates only; treat each as an evening tip so it's "finished" before the next day
    season["tip"] = pd.to_datetime(season.date) + pd.Timedelta(hours=23)

    played = results[["game_id", "tip", "home", "away", "home_score", "away_score"]].rename(
        columns={"home_score": "home_pts", "away_score": "away_pts"})
    games = pd.concat([season[["game_id", "tip", "home", "away", "home_pts", "away_pts"]], played],
                      ignore_index=True).sort_values("tip").reset_index(drop=True)
    teams = sorted(set(games.home) | set(games.away))
    return dict(players=players, games=games, sched=sched, news=news, teams=teams)


# --------------------------------------------------------------------------- ratings
def fit(games: pd.DataFrame, teams, ridge: float, half_life: float | None, asof: pd.Timestamp):
    """Weighted ridge fit of mu, home_adv, off[t], def[t] on games finished before `asof`."""
    g = games[games.tip + pd.Timedelta(hours=3) <= asof]
    n_t = len(teams)
    idx = {t: i for i, t in enumerate(teams)}
    rows, y, w = [], [], []
    age_days = ((asof - g.tip).dt.total_seconds() / 86400).to_numpy()
    wt = np.ones(len(g)) if not half_life else 0.5 ** (age_days / half_life)
    for (h, a, hp, ap), wi in zip(g[["home", "away", "home_pts", "away_pts"]].itertuples(index=False), wt):
        # columns: mu, home, off[0..n), def[0..n)
        r = np.zeros(2 + 2 * n_t)
        r[0], r[1], r[2 + idx[h]], r[2 + n_t + idx[a]] = 1, 1, 1, -1
        rows.append(r); y.append(hp); w.append(wi)
        r = np.zeros(2 + 2 * n_t)
        r[0], r[2 + idx[a]], r[2 + n_t + idx[h]] = 1, 1, -1
        rows.append(r); y.append(ap); w.append(wi)
    X, y, w = np.array(rows), np.array(y, float), np.array(w)
    sw = np.sqrt(w)
    Xw, yw = X * sw[:, None], y * sw
    pen = np.zeros(X.shape[1]); pen[2:] = ridge            # don't shrink mu or home_adv
    beta = np.linalg.solve(Xw.T @ Xw + np.diag(pen) + 1e-9 * np.eye(X.shape[1]), Xw.T @ yw)
    return dict(mu=beta[0], home=beta[1],
                off=dict(zip(teams, beta[2:2 + n_t])), dfn=dict(zip(teams, beta[2 + n_t:])), n=len(g))


def predict(r, home, away):
    hp = r["mu"] + r["home"] + r["off"][home] - r["dfn"][away]
    ap = r["mu"] + r["off"][away] - r["dfn"][home]
    return hp, ap


def walk_forward(games, teams, ridge, half_life, start_frac=0.5):
    """Predict every season date in the back half using only earlier games."""
    season = games[games.game_id.str.startswith("s")]
    dates = sorted(season.tip.dt.normalize().unique())
    test_dates = dates[int(len(dates) * start_frac):]
    errs_m, errs_t = [], []
    for d in test_dates:
        asof = pd.Timestamp(d) + pd.Timedelta(hours=20)    # before that evening's games
        r = fit(games, teams, ridge, half_life, asof)
        day = season[season.tip.dt.normalize() == d]
        for gm in day.itertuples():
            hp, ap = predict(r, gm.home, gm.away)
            errs_m.append((gm.home_pts - gm.away_pts) - (hp - ap))
            errs_t.append((gm.home_pts + gm.away_pts) - (hp + ap))
    em, et = np.array(errs_m), np.array(errs_t)
    return dict(ridge=ridge, half_life=half_life or 0, n_test=len(em),
                rmse_margin=np.sqrt((em ** 2).mean()), rmse_total=np.sqrt((et ** 2).mean()),
                bias_margin=em.mean(), bias_total=et.mean())


# --------------------------------------------------------------------------- injuries
def player_table(players: pd.DataFrame) -> pd.DataFrame:
    played = players[players.status.isna() | (players.status != "DNP")]
    p = played.groupby(["player_id", "player", "team"]).agg(
        gp=("pts", "size"), mpg=("minutes", "mean"), ppg=("pts", "mean"),
        tot_min=("minutes", "sum"), tot_pts=("pts", "sum")).reset_index()
    p["ppm"] = p.tot_pts / p.tot_min
    bench = {}
    for team, g in p.groupby("team"):
        b = g.nsmallest(5, "mpg")
        bench[team] = b.tot_pts.sum() / b.tot_min.sum()
    p["bench_ppm"] = p.team.map(bench)
    return p.set_index("player_id")


def outs_at_tip(news: pd.DataFrame, game_id: str, tip: pd.Timestamp) -> list[str]:
    """Players whose latest news before tip for this game says they're out."""
    n = news[(news.game_id == game_id) & (news.ts < tip)].sort_values("ts")
    latest = n.groupby("player_id").headline.last()
    is_out = latest.str.upper().str.contains(r"\bOUT\b|WILL MISS", regex=True)
    return list(latest[is_out].index)


# --------------------------------------------------------------------------- main
def main():
    root = Path(__file__).resolve().parent.parent
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, default=root / "trading-desk-takehome" / "data")
    ap.add_argument("--out", type=Path, default=root / "output" / "model")
    ap.add_argument("--absorb", type=float, default=0.5,
                    help="share of an absent player's scoring edge the teammates win back")
    ap.add_argument("--ridges", default="0,2,5,10,20,40", help="ridge strengths to test")
    ap.add_argument("--half-lives", default="0,60,30,15", help="half-lives in days to test (0 = no decay)")
    ap.add_argument("--compare", type=Path, default=root / "output" / "clean" / "closing_status.csv",
                    help="book closes to compare against AFTER the model is built (display only)")
    a = ap.parse_args()

    d = load(a.data)
    games, teams, sched = d["games"], d["teams"], d["sched"]
    con = Console() if sys.stdout.isatty() else Console(width=150)

    # ---------------------------------------------------------------- choose settings by walk-forward
    grid = [walk_forward(games, teams, float(r), float(h) or None)
            for r in a.ridges.split(",") for h in a.half_lives.split(",")]
    grid = pd.DataFrame(grid)
    grid["score"] = grid.rmse_margin + grid.rmse_total     # both matter equally
    grid = grid.sort_values("score").reset_index(drop=True)
    best = grid.iloc[0]
    ridge, half_life = best.ridge, (best.half_life or None)
    sig_m, sig_t = best.rmse_margin, best.rmse_total

    # ---------------------------------------------------------------- price every scheduled game
    ptab = player_table(d["players"])
    rows = []
    for gm in sched.sort_values("tip").itertuples():
        r = fit(games, teams, ridge, half_life, gm.tip)
        hp, ap_ = predict(r, gm.home, gm.away)
        adj = {gm.home: 0.0, gm.away: 0.0}
        out_desc = []
        for pid in outs_at_tip(d["news"], gm.game_id, gm.tip):
            if pid not in ptab.index:
                continue
            pl = ptab.loc[pid]
            lost = pl.mpg * max(pl.ppm - pl.bench_ppm, 0) * (1 - a.absorb)
            adj[pl.team] -= lost
            out_desc.append(f"{pl.player} ({pl.team}, {pl.ppg:.1f} ppg) -{lost:.1f}"
                            if lost >= 0.5 else f"{pl.player} ({pl.team}, bench) ~0")
        hp_adj, ap_adj = hp + adj[gm.home], ap_ + adj[gm.away]
        margin, total = hp_adj - ap_adj, hp_adj + ap_adj
        rows.append(dict(
            game_id=gm.game_id, weekend=gm.weekend, tip=gm.tip, home=gm.home, away=gm.away,
            games_in_fit=r["n"], home_pts=hp_adj, away_pts=ap_adj,
            margin_no_injuries=hp - ap_, total_no_injuries=hp + ap_,
            injury_adj_home=adj[gm.home], injury_adj_away=adj[gm.away], players_out="; ".join(out_desc),
            fair_margin=margin, fair_spread=-margin, fair_total=total,
            home_win_prob=_N.cdf(margin / sig_m), sigma_margin=sig_m, sigma_total=sig_t))
    lines = pd.DataFrame(rows)

    final = fit(games, teams, ridge, half_life, games.tip.max() + pd.Timedelta(hours=4))
    ratings = pd.DataFrame(dict(team=teams, offence=[final["off"][t] for t in teams],
                                defence=[final["dfn"][t] for t in teams]))
    ratings["net"] = ratings.offence + ratings.defence
    ratings = ratings.sort_values("net", ascending=False)

    a.out.mkdir(parents=True, exist_ok=True)
    lines.to_csv(a.out / "model_lines.csv", index=False)
    grid.to_csv(a.out / "model_fit.csv", index=False)
    ratings.to_csv(a.out / "team_ratings.csv", index=False)

    # ---------------------------------------------------------------- report
    con.print()
    con.print(Panel(Text.assemble(
        ("Independent model lines (no book prices used)\n", "bold"),
        f"{len(games[games.game_id.str.startswith('s')])} season games + this weekend's results, walk-forward.  "
        f"Chosen: ridge {ridge:g}, half-life {'none' if not half_life else f'{half_life:g} days'}.\n",
        f"Out-of-sample error: margin ±{sig_m:.1f} pts, total ±{sig_t:.1f} pts "
        f"(used as the price uncertainty).  Home court {final['home']:+.1f} pts.  "
        f"Injury absorb = {a.absorb:.0%} (assumption).", ),
        box=box.HEAVY, border_style="blue"))

    gt = Table(title="Settings tested (walk-forward on the back half of the season, best 6)", title_justify="left",
               title_style="bold", box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
    for c in ["Ridge", "Half-life", "Margin RMSE", "Total RMSE", "Margin bias", "Total bias"]:
        gt.add_column(c, justify="right")
    for i, r in grid.head(6).iterrows():
        st = "bold green" if i == 0 else ""
        gt.add_row(f"{r.ridge:g}", "none" if not r.half_life else f"{r.half_life:g}d", f"{r.rmse_margin:.2f}",
                   f"{r.rmse_total:.2f}", f"{r.bias_margin:+.2f}", f"{r.bias_total:+.2f}", style=st)
    con.print(gt)

    rt = Table(title="Team ratings", title_justify="left", title_style="bold", box=box.SIMPLE_HEAD,
               header_style="bold", pad_edge=False)
    for c, j in [("Team", "left"), ("Offence", "right"), ("Defence", "right"), ("Net", "right")]:
        rt.add_column(c, justify=j)
    for r in ratings.itertuples():
        rt.add_row(r.team, f"{r.offence:+.1f}", f"{r.defence:+.1f}",
                   Text(f"{r.net:+.1f}", style="green" if r.net > 0 else "red"))
    con.print(rt)
    con.print(Text("Points vs an average team. Defence + means it allows fewer points.", style="dim"))

    # optional: compare to book closes, AFTER the model is fixed
    comp = None
    if a.compare.exists():
        cs = pd.read_csv(a.compare)
        cs = cs[cs.status != "no_prices"]
        sh, sa = cs.close_spread_home.map(lambda x: float(implied(x))), cs.close_spread_away.map(lambda x: float(implied(x)))
        cs["book_margin"] = -cs.close_spread_line + sig_m * np.array([_N.inv_cdf(p) for p in sh / (sh + sa)])
        ov, un = cs.close_over.map(lambda x: float(implied(x))), cs.close_under.map(lambda x: float(implied(x)))
        cs["book_total"] = cs.close_total_line + sig_t * np.array([_N.inv_cdf(p) for p in ov / (ov + un)])
        comp = cs.pivot(index="game_id", columns="book", values=["book_margin", "book_total", "close_home_p"])

    lt = Table(title="Model lines", title_justify="left", title_style="bold", box=box.SIMPLE_HEAD,
               header_style="bold", pad_edge=False,
               caption="Spread is the home line (−4.8 = home favoured by 4.8). "
                       "Books column: median of the three books' closing margin / total, for comparison only.",
               caption_justify="left", caption_style="dim")
    for c, j in [("Game", "left"), ("Tip (UTC)", "left"), ("Home win", "right"), ("Spread", "right"),
                 ("Total", "right"), ("Injury adj", "left"), ("Books (median close)", "right"),
                 ("Model − books", "right")]:
        lt.add_column(c, justify=j)
    results = pd.read_csv(a.data / "results.csv").set_index("game_id")
    for r in lines.itertuples():
        book_s, diff = Text("–", style="dim"), Text("–", style="dim")
        if comp is not None and r.game_id in comp.index:
            bm = comp.loc[r.game_id, "book_margin"].median()
            bt = comp.loc[r.game_id, "book_total"].median()
            book_s = Text(f"{-bm:+.1f} / {bt:.1f}")
            dm, dt = r.fair_margin - bm, r.fair_total - bt
            diff = Text(f"{-dm:+.1f} / {dt:+.1f}",
                        style="bold red" if abs(dm) > 4 or abs(dt) > 6 else "yellow" if abs(dm) > 2 or abs(dt) > 3 else "green")
        lt.add_row(f"{r.game_id} {r.away}@{r.home}", f"{r.tip:%a %H:%M}", f"{r.home_win_prob:.1%}",
                   f"{r.fair_spread:+.1f}", f"{r.fair_total:.1f}",
                   Text(r.players_out or "–", style="yellow" if r.players_out else "dim"), book_s, diff)
    con.print(lt)

    if comp is not None:
        this = lines[lines.weekend == "this"].set_index("game_id")
        res = results.loc[this.index]
        act_m = res.home_score - res.away_score
        act_t = res.home_score + res.away_score
        st = Table(title="Sanity check vs this weekend's results", title_justify="left", title_style="bold",
                   box=box.SIMPLE_HEAD, header_style="bold", pad_edge=False)
        for c in ["Source", "Margin RMSE", "Total RMSE", "Avg |gap to model| margin", "Avg |gap to model| total"]:
            st.add_column(c, justify="right" if c != "Source" else "left")
        st.add_row("MODEL", f"{np.sqrt(((act_m - this.fair_margin) ** 2).mean()):.1f}",
                   f"{np.sqrt(((act_t - this.fair_total) ** 2).mean()):.1f}", "–", "–", style="bold")
        for b in ["BOOK_A", "BOOK_B", "BOOK_C"]:
            bm = comp["book_margin"][b].reindex(this.index)
            bt = comp["book_total"][b].reindex(this.index)
            st.add_row(b, f"{np.sqrt(((act_m - bm) ** 2).mean()):.1f}", f"{np.sqrt(((act_t - bt) ** 2).mean()):.1f}",
                       f"{(this.fair_margin - bm).abs().mean():.1f}", f"{(this.fair_total - bt).abs().mean():.1f}")
        con.print(st)
        con.print(Text("18 games is far too few to rank the sources; this only checks nothing is badly off.",
                       style="dim"))
    con.print(Text(f"Wrote model_lines.csv, model_fit.csv, team_ratings.csv to {a.out}", style="dim"))


def implied(american):
    a = float(american)
    return -a / (-a + 100.0) if a < 0 else 100.0 / (a + 100.0)


if __name__ == "__main__":
    main()
