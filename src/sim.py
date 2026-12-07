#!/usr/bin/env python3
"""
Game simulator: the pricing engine for player props and same-game parlays (Parts 2 and 4).

Why a simulator: a same-game parlay is only priced correctly if the legs move together the
way they do in a real game. Instead of guessing a correlation number for every pair of legs,
we play the game many thousands of times and count how often every leg wins together.

How one simulated game is built (every number below was measured from players.csv):

  1. Expected team points come from the fair spread and total (common.fair_at).
  2. A shared "pace" factor (sd ~4.5%) lifts or drops both teams' scoring together, plus a
     small team-only factor. This is what makes the two teams' scores correlate (+0.19).
  3. Each player's minutes wobble ~10% around their average, and the team always sums to 240.
     If a player is OUT, those minutes are handed to the teammates.
  4. Points  ~ Poisson( player mean x minutes^0.86 x team factor ).
     Team score = sum of its players' points (true in the data: box scores add up exactly).
  5. Rebounds ~ Poisson( mean x minutes ). They do not depend on scoring.
  6. Assists  ~ Poisson( mean x minutes^0.74 x (team points / expected)^0.88 ).
  7. Tied games go to overtime (5 more minutes) until someone wins.

Player means are the season averages, pulled part-way toward the average for that roster
slot ("shrinkage"): 40 games is a noisy sample, and split-half tests show only ~40-90% of the
gap between a player and their peers is real.

Run it to see the calibration checks:   venv/bin/python src/sim.py
"""
from __future__ import annotations

import sys
import zlib
from functools import lru_cache

import numpy as np
import pandas as pd

import common as c

# ----------------------------------------------------------------------------- parameters
S_GAME = 0.045      # sd of the shared pace factor (both teams)
S_TEAM = 0.033      # sd of the team-only scoring factor
MIN_SD = 0.105      # raw sd of a player's minutes, as a fraction of the player's average
A_PTS = 0.86        # points  scale with minutes^A_PTS
A_REB = 1.00        # rebounds scale with minutes^A_REB
A_AST = 0.74        # assists scale with minutes^A_AST
B_AST = 0.88        # assists scale with (team points / expected)^B_AST
V_PTS = 0.0         # extra per-player points noise (variance of a gamma multiplier); 0 fits best
ALPHA_MIN = 0.5     # an absent player's minutes go to teammates in proportion to minutes^ALPHA
OT_FRAC = 5.0 / 48  # an overtime period is 5 minutes
STATS = ["pts", "reb", "ast"]
N_SIMS = 200_000


# ----------------------------------------------------------------------------- player means
@lru_cache(maxsize=None)
def player_means(include_weekend: bool = False) -> pd.DataFrame:
    """Per-player averages. raw_* is the plain average; pts/reb/ast are shrunk toward the slot mean.

    include_weekend=False uses only the 40 season games (what we knew before this weekend);
    True adds this weekend's box scores (for pricing next weekend).
    """
    pl = pd.read_csv(c.DATA / "players.csv")
    cols = ["game_id", "player_id", "player", "team", "minutes", "pts", "reb", "ast", "status"]
    pl = pl[cols + ["pos"]]
    if include_weekend:
        bx = pd.read_csv(c.DATA / "box_scores.csv")
        bx = bx[bx.status.isna()].merge(pl.drop_duplicates("player_id")[["player_id", "pos"]], on="player_id")
        pl = pd.concat([pl, bx[cols + ["pos"]]], ignore_index=True)
    g = pl.groupby("player_id")
    t = g.agg(player=("player", "first"), team=("team", "first"), pos=("pos", "first"), n=("pts", "size"),
              minutes=("minutes", "mean"))
    t["slot"] = t.index.str[-1].astype(int)
    for s in STATS:
        t["raw_" + s] = g[s].mean()
        t["var_" + s] = g[s].var()
    # empirical-Bayes shrinkage within each roster slot
    for s in STATS:
        out = pd.Series(index=t.index, dtype=float)
        for _, d in t.groupby("slot"):
            noise = d["var_" + s] / d.n                      # sampling variance of each mean
            true_var = max(d["raw_" + s].var() - noise.mean(), 0.0)
            keep = np.clip(true_var / (true_var + noise), 0.25, 0.92)   # share of the gap that is real
            out[d.index] = d["raw_" + s].mean() + keep * (d["raw_" + s] - d["raw_" + s].mean())
        t[s] = out
    return t


@lru_cache(maxsize=None)
def team_base(include_weekend: bool = False) -> pd.Series:
    """A team's average points = the sum of its players' (shrunk) scoring averages."""
    pm = player_means(include_weekend)
    return pm.groupby("team").pts.sum()


# ----------------------------------------------------------------------------- one game's set-up
def setup(home: str, away: str, exp_home: float, exp_away: float, out=(), include_weekend=False) -> dict:
    """Expected minutes / points / rebounds / assists for the 20 players in this game."""
    pm = player_means(include_weekend)
    out = set(out)
    rows = []
    for side, team, exp_t in (("home", home, exp_home), ("away", away, exp_away)):
        t = pm[pm.team == team].sort_values("slot").copy()
        t["side"] = side
        t["active"] = ~t.index.isin(out)
        missing = t.loc[~t.active, "minutes"].sum()
        w = np.where(t.active, t.minutes ** ALPHA_MIN, 0.0)
        t["exp_min"] = np.where(t.active, t.minutes + missing * w / w.sum(), 0.0)
        r = np.where(t.active, t.exp_min / t.minutes, 0.0)
        base_pts = t.pts * r ** A_PTS
        t["m_pts"] = base_pts * exp_t / base_pts.sum()        # teammates absorb whatever the market says
        t["m_reb"] = t.reb * r ** A_REB
        t["m_ast"] = t.ast * r ** A_AST * (exp_t / team_base(include_weekend)[team]) ** B_AST
        t["exp_team"] = exp_t
        rows.append(t)
    d = pd.concat(rows)
    return dict(home=home, away=away, exp_home=exp_home, exp_away=exp_away, players=d, out=frozenset(out))


def _chunk(su: dict, n: int, rng, overtime: bool, scale_pts: float, keep_minutes: bool) -> dict:
    d = su["players"]
    is_home = (d.side == "home").values
    active = d.active.values
    g = rng.normal(0, S_GAME, n)
    var = S_GAME ** 2 + S_TEAM ** 2
    f_home = np.exp(g + rng.normal(0, S_TEAM, n) - var / 2)
    f_away = np.exp(g + rng.normal(0, S_TEAM, n) - var / 2)
    # minutes: wobble, then force each team to 240
    mins = d.exp_min.values * np.clip(1 + MIN_SD * rng.standard_normal((n, len(d))), 0.3, 1.9)
    for side in (True, False):
        m = mins[:, is_home == side]
        mins[:, is_home == side] = m * (240.0 / m.sum(axis=1, keepdims=True))
    ratio = np.where(active, mins / np.where(active, d.exp_min.values, 1.0), 0.0)
    fac = np.where(is_home, f_home[:, None], f_away[:, None])
    lam_pts = d.m_pts.values * ratio ** A_PTS * fac * scale_pts
    if V_PTS > 0:
        lam_pts *= rng.gamma(1 / V_PTS, V_PTS, size=lam_pts.shape)
    pts = rng.poisson(lam_pts)
    H, A = pts[:, is_home].sum(axis=1), pts[:, ~is_home].sum(axis=1)
    lam_reb = d.m_reb.values * ratio ** A_REB
    reb = rng.poisson(lam_reb)
    exp_t = np.where(is_home, su["exp_home"], su["exp_away"])
    lam_ast = d.m_ast.values * ratio ** A_AST * (np.where(is_home, H[:, None], A[:, None]) / exp_t) ** B_AST
    ast = rng.poisson(lam_ast)
    n_ot = np.zeros(n, dtype=np.int8)
    if overtime:
        for _ in range(6):                      # tied games play 5 more minutes at the same rates
            tie = H == A
            if not tie.any():
                break
            p2 = rng.poisson(lam_pts[tie] * OT_FRAC)
            pts[tie] += p2
            reb[tie] += rng.poisson(lam_reb[tie] * OT_FRAC)
            ast[tie] += rng.poisson(lam_ast[tie] * OT_FRAC)
            H[tie] += p2[:, is_home].sum(axis=1)
            A[tie] += p2[:, ~is_home].sum(axis=1)
            n_ot[tie] += 1
    home_win = np.where(H == A, rng.random(n) < 0.5, H > A)
    out = dict(H=H.astype(np.int16), A=A.astype(np.int16), pts=pts.astype(np.int16), reb=reb.astype(np.int16),
               ast=ast.astype(np.int16), home_win=home_win, n_ot=n_ot)
    if keep_minutes:
        out["mins"] = mins.astype(np.float32)
    return out


def simulate(su: dict, n: int = N_SIMS, seed: int = 7, overtime: bool = True, keep_minutes: bool = False) -> dict:
    """Play the game n times. Returns arrays: H, A (team points) and pts/reb/ast [n, 20].

    Runs in chunks of 20,000 games and stores small integers so it fits in little memory.
    """
    rng = np.random.default_rng(seed)
    d = su["players"]
    # minutes^A_PTS averages slightly below 1; measure once so mean points stay on target
    probe = _chunk(su, 4000, np.random.default_rng(seed + 99), False, 1.0, False)
    scale = d.m_pts.values.sum() / max(float(probe["pts"].sum(axis=1).mean()), 1e-9)
    parts, left = [], n
    while left > 0:
        k = min(left, 20_000)
        parts.append(_chunk(su, k, rng, overtime, scale, keep_minutes))
        left -= k
    out = {key: np.concatenate([q[key] for q in parts]) for key in parts[0]}
    out.update(idx={p: i for i, p in enumerate(d.index)}, setup=su, n=n)
    return out


def simulate_to_market(home, away, margin, total, out=(), include_weekend=False, n=N_SIMS, seed=7) -> dict:
    """Simulate so that the simulated mean margin and total equal the fair margin and total.

    Overtime adds ~0.4 points to the average total, so we first run a small pass to measure the
    offset and then shift the targets.
    """
    eh, ea = (total + margin) / 2, (total - margin) / 2
    probe = simulate(setup(home, away, eh, ea, out, include_weekend), n=40_000, seed=seed + 1)
    dm = (probe["H"].astype(float) - probe["A"]).mean() - margin
    dt = (probe["H"].astype(float) + probe["A"]).mean() - total
    del probe
    eh, ea = eh - (dt + dm) / 2, ea - (dt - dm) / 2
    return simulate(setup(home, away, eh, ea, out, include_weekend), n=n, seed=seed)


# ----------------------------------------------------------------------------- legs
def leg_wins(sim: dict, market: str, selection: str, line=None, player_id=None, stat=None) -> np.ndarray:
    """Boolean array: in which simulated games does this leg win? `line` is from the bet side's view."""
    H, A = sim["H"].astype(np.int32), sim["A"].astype(np.int32)
    if market == "ml":
        return sim["home_win"] if selection == "home" else ~sim["home_win"]
    if market == "spread":
        diff = (H - A) if selection == "home" else (A - H)
        return diff + float(line) > 0
    if market == "total":
        return (H + A > float(line)) if selection == "over" else (H + A < float(line))
    if market == "prop":
        i = sim["idx"][player_id]
        x = sim[stat][:, i]
        if not sim["setup"]["players"].active.iloc[i]:
            # house rule this weekend: a player who does not play is graded as 0 (unders win)
            return np.full(sim["n"], selection == "under")
        return (x > float(line)) if selection == "over" else (x < float(line))
    raise ValueError(market)


def joint_prob(sim: dict, legs) -> float:
    """Probability that every leg wins. legs = iterable of dicts(market, selection, line, player_id, stat)."""
    ok = np.ones(sim["n"], dtype=bool)
    for l in legs:
        ok &= leg_wins(sim, l["market"], l["selection"], l.get("line"), l.get("player_id"), l.get("stat"))
    return float(ok.mean())


# ----------------------------------------------------------------------------- cached game states
def outs_at(game: str, ts) -> frozenset:
    """Players already announced OUT for this game at time ts."""
    nw = c.news()
    x = nw[(nw.game_id == game) & (nw.status == "OUT") & (nw.ts <= ts)]
    return frozenset(x.player_id)


@lru_cache(maxsize=4)          # each state is a few MB; callers group their work by state
# Seed comes from crc32, not hash(): Python scrambles string hashes per run, which made
# borderline bets flip in and out of the bad-bet list from one run to the next.
def _state(game, m_key, t_key, out, include_weekend, n):
    s = c.schedule().loc[game]
    return simulate_to_market(s.home, s.away, m_key / 2.0, t_key / 2.0, out, include_weekend, n=n,
                              seed=zlib.crc32(f"{game}|{m_key}|{t_key}".encode()) % 10_000)


def game_sim(game: str, fair: dict, out=frozenset(), include_weekend=False, n=50_000) -> dict:
    """A simulation of `game` at a given fair line (rounded to the nearest half point and cached)."""
    return _state(game, int(round(fair["margin"] * 2)), int(round(fair["total"] * 2)), frozenset(out),
                  include_weekend, n)


# ----------------------------------------------------------------------------- calibration report
def _season_frame() -> pd.DataFrame:
    pl = pd.read_csv(c.DATA / "players.csv")
    pl["slot"] = pl.player_id.str[-1].astype(int)
    tp = pl.groupby(["game_id", "team"]).pts.sum().rename("T").reset_index()
    pl = pl.merge(tp, on=["game_id", "team"]).merge(
        tp.rename(columns={"team": "opponent", "T": "oT"}), on=["game_id", "opponent"])
    return pl


def _moments(pts, reb, ast, mins, T, oT, mu_pts, mu_reb, mu_ast, mu_min) -> dict:
    """Summary numbers for one roster slot (arrays are deviations-ready: one row per player-game)."""
    def corr(a, b):
        return float(np.corrcoef(a, b)[0, 1])
    return {
        "pts var/mean": float(((pts - mu_pts) ** 2).mean() / mu_pts.mean()),
        "reb var/mean": float(((reb - mu_reb) ** 2).mean() / mu_reb.mean()),
        "ast var/mean": float(((ast - mu_ast) ** 2).mean() / mu_ast.mean()),
        "pts~game total": corr(pts - mu_pts, T + oT),
        "pts~own margin": corr(pts - mu_pts, T - oT),
        "pts~teammates' pts": corr(pts - mu_pts, T - pts),
        "pts~minutes": corr(pts - mu_pts, mins - mu_min),
        "ast~game total": corr(ast - mu_ast, T + oT),
        "ast~own margin": corr(ast - mu_ast, T - oT),
        "reb~game total": corr(reb - mu_reb, T + oT),
        "pts~ast (same player)": corr(pts - mu_pts, ast - mu_ast),
    }


def calibration() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Compare the simulator with the season: game-level spread of scores, per-slot behaviour,
    and how often props actually go over versus what the simulator says."""
    pl = _season_frame()
    # expected team points for every season game from a simple offence/defence/home fit
    g = pl.drop_duplicates(["game_id", "team"])[["game_id", "team", "opponent", "home_away", "T"]]
    teams = sorted(g.team.unique())
    ti = {t: i for i, t in enumerate(teams)}
    X = np.zeros((len(g), 2 * len(teams) + 2))
    for r, (t, o, h) in enumerate(zip(g.team, g.opponent, g.home_away)):
        X[r, ti[t]] = 1
        X[r, len(teams) + ti[o]] = 1
        X[r, -2] = 1 if h == "H" else 0
        X[r, -1] = 1
    beta = np.linalg.lstsq(X.T @ X + 1e-6 * np.eye(X.shape[1]), X.T @ g["T"].values, rcond=None)[0]
    g = g.assign(ET=X @ beta)
    pl = pl.merge(g[["game_id", "team", "ET"]], on=["game_id", "team"]).merge(
        g[["game_id", "team", "ET"]].rename(columns={"team": "opponent", "ET": "oET"}), on=["game_id", "opponent"])
    for s in ["minutes", "pts", "reb", "ast"]:
        pl[s + "_mu"] = pl.groupby("player_id")[s].transform("mean")
    pl["team_mu"] = pl.groupby("team")["T"].transform("mean")
    pl["pts_e"] = pl.pts_mu * pl.ET / pl.team_mu
    pl["ast_e"] = pl.ast_mu * (pl.ET / pl.team_mu) ** B_AST

    hg = g[g.home_away == "H"].merge(g[g.home_away == "A"], on="game_id", suffixes=("_h", "_a"))
    rh, ra = hg.T_h - hg.ET_h, hg.T_a - hg.ET_a
    k = len(hg) / (len(hg) - 13)           # degrees of freedom used by the fit
    # a neutral simulated game between two league-average teams
    pm = player_means()
    avg = pm.groupby("slot")[["minutes", "pts", "reb", "ast"]].mean()
    su = setup("ALB", "BOI", 114.4, 111.9)
    for col, src in (("exp_min", "minutes"), ("m_reb", "reb")):
        su["players"][col] = su["players"].slot.map(avg[src]).values
    for side, e in (("home", 114.4), ("away", 111.9)):
        m = su["players"].side == side
        su["players"].loc[m, "m_pts"] = su["players"].loc[m, "slot"].map(avg.pts).values * e / avg.pts.sum()
        su["players"].loc[m, "m_ast"] = su["players"].loc[m, "slot"].map(avg.ast).values
    sm = simulate(su, n=200_000, seed=11, keep_minutes=True)
    sm["H"], sm["A"] = sm["H"].astype(float), sm["A"].astype(float)
    game = pd.DataFrame([
        ("sd of home margin", float(np.sqrt(k * ((rh - ra) ** 2).mean())), float((sm["H"] - sm["A"]).std()), c.SIG_M),
        ("sd of game total", float(np.sqrt(k * ((rh + ra) ** 2).mean())), float((sm["H"] + sm["A"]).std()), c.SIG_T),
        ("corr(home pts, away pts)", float(np.corrcoef(rh, ra)[0, 1]), float(np.corrcoef(sm["H"], sm["A"])[0, 1]),
         (c.SIG_T ** 2 - c.SIG_M ** 2) / (c.SIG_T ** 2 + c.SIG_M ** 2)),
        ("share of games going to overtime", float((pl.groupby(["game_id", "team"]).minutes.sum() > 241).mean()),
         float((sm["n_ot"] > 0).mean()), np.nan),
    ], columns=["measure", "season", "simulator", "betting market"])

    rows = []
    P = su["players"]
    for slot in range(10):
        d = pl[pl.slot == slot]
        obs = _moments(d.pts.values, d.reb.values, d.ast.values, d.minutes.values, d["T"].values - d.ET.values,
                       d.oT.values - d.oET.values, d.pts_e.values, d.reb_mu.values, d.ast_e.values, d.minutes_mu.values)
        i = int(np.where((P.slot.values == slot) & (P.side.values == "home"))[0][0])
        one = np.ones(sm["n"])
        simm = _moments(sm["pts"][:, i].astype(float), sm["reb"][:, i].astype(float),
                        sm["ast"][:, i].astype(float), sm["mins"][:, i].astype(float),
                        sm["H"] - 114.4, sm["A"] - 111.9, P.m_pts.iloc[i] * one, P.m_reb.iloc[i] * one,
                        P.m_ast.iloc[i] * one, P.exp_min.iloc[i] * one)
        for key in obs:
            rows.append(dict(slot=slot, measure=key, season=obs[key], simulator=simm[key]))
    slots = pd.DataFrame(rows)

    # Prop calibration, walk-forward: for each player's games 21-40 use ONLY that player's earlier games to
    # set the line (nearest .5 to the player's average, as our book does) and to predict P(over).
    from math import lgamma

    def sf(line, mu, extra):                  # P(X > line) for mean mu, variance mu + extra*mu^2
        ks = np.arange(0, int(np.floor(line)) + 1)
        if extra <= 1e-9:
            logp = ks * np.log(mu) - mu - np.array([lgamma(x + 1) for x in ks])
        else:
            r = 1 / extra
            p = r / (r + mu)
            logp = np.array([lgamma(x + r) - lgamma(r) - lgamma(x + 1) for x in ks]) + r * np.log(p) + ks * np.log(1 - p)
        return 1 - np.exp(logp).sum()

    extra = {"pts": S_GAME ** 2 + S_TEAM ** 2 + V_PTS + (A_PTS * 0.09) ** 2, "reb": (A_REB * 0.09) ** 2 * 0.5,
             "ast": 0.004}
    pl = pl.sort_values(["player_id", "date"]).reset_index(drop=True)
    pl["k"] = pl.groupby("player_id").cumcount()
    cal = []
    for s in STATS:
        pl["prior"] = pl.groupby("player_id")[s].transform(lambda v: v.shift(1).expanding().mean())
        pl["pvar"] = pl.groupby("player_id")[s].transform(lambda v: v.shift(1).expanding().var())
        d = pl[pl.k >= 20].copy()
        grp = d.groupby(["slot", "k"])
        slot_mean = grp.prior.transform("mean")
        true_var = (grp.prior.transform("var") - grp.pvar.transform("mean") / d.k).clip(lower=0)
        keep = (true_var / (true_var + d.pvar / d.k)).clip(0.25, 0.92)
        d["shrunk"] = slot_mean + keep * (d.prior - slot_mean)
        line = np.floor(d.prior) + 0.5
        y = (d[s] > line).astype(float).values
        for label, col in (("raw average", "prior"), ("shrunk average", "shrunk")):
            p = np.array([sf(L, m, extra[s]) for L, m in zip(line, d[col])])
            cal.append(pd.DataFrame(dict(stat=s, mean_used=label, p_over=p, went_over=y,
                                         loglik=y * np.log(p) + (1 - y) * np.log(1 - p))))
    cal = pd.concat(cal)
    cal["bucket"] = pd.cut(cal.p_over, [0, 0.36, 0.42, 0.47, 0.52, 0.58, 1.0])
    props = cal.groupby(["stat", "mean_used", "bucket"], observed=True).agg(
        n=("p_over", "size"), predicted=("p_over", "mean"), actual=("went_over", "mean")).reset_index()
    fit = cal.groupby(["stat", "mean_used"]).loglik.mean().rename("loglik").reset_index()
    props = props.merge(fit, on=["stat", "mean_used"])
    return game, slots, props


def main():
    from rich import box
    from rich.console import Console
    from rich.table import Table
    con = Console() if sys.stdout.isatty() else Console(width=150)
    game, slots, props = calibration()
    (c.OUT / "sim").mkdir(parents=True, exist_ok=True)
    game.to_csv(c.OUT / "sim" / "calibration_game.csv", index=False)
    slots.to_csv(c.OUT / "sim" / "calibration_slots.csv", index=False)
    props.to_csv(c.OUT / "sim" / "calibration_props.csv", index=False)

    t = Table(title="Does the simulator behave like real games?", box=box.SIMPLE_HEAD, title_justify="left")
    for col in ["Measure", "Season data", "Simulator", "Betting market"]:
        t.add_column(col, justify="right" if col != "Measure" else "left")
    for r in game.itertuples():
        t.add_row(r.measure, f"{r.season:.3f}", f"{r.simulator:.3f}", "" if pd.isna(r._4) else f"{r._4:.3f}")
    con.print(t)

    w = slots.pivot(index="measure", columns="slot")
    t = Table(title="Per roster slot (0 = star guard ... 9 = last man): season / simulator",
              box=box.SIMPLE_HEAD, title_justify="left")
    t.add_column("Measure")
    for s in range(10):
        t.add_column(str(s), justify="right")
    for m in slots.measure.unique():
        t.add_row(m, *[f"{w.loc[m, ('season', s)]:.2f}/{w.loc[m, ('simulator', s)]:.2f}" for s in range(10)])
    con.print(t)

    t = Table(title="Prop calibration, walk-forward (each player's games 21-40 predicted from that player's earlier games)",
              box=box.SIMPLE_HEAD, title_justify="left",
              caption="Log-likelihood: higher (less negative) is better. Shrunk averages win on all three stats.",
              caption_justify="left", caption_style="dim")
    for col in ["Stat", "Mean used", "Predicted P(over)", "Lines", "Predicted", "Actually went over", "Log-lik"]:
        t.add_column(col, justify="left" if col in ("Stat", "Mean used") else "right")
    for r in props.itertuples():
        t.add_row(r.stat, r.mean_used, str(r.bucket), f"{r.n:,}", f"{r.predicted:.1%}", f"{r.actual:.1%}",
                  f"{r.loglik:.4f}")
    con.print(t)

if __name__ == "__main__":
    main()
