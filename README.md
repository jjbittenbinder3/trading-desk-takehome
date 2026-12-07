# Monday Morning on the Trading Desk

Review of the 20–22 Nov weekend and pricing for next weekend.

| What | Where |
|---|---|
| Findings for the head trader | [`REPORT.md`](REPORT.md) (two-page PDF: [`REPORT.pdf`](REPORT.pdf)) |
| Answer files | [`answers/`](answers/) |
| The Monday screen | `output/monday_screen.html` (open in a browser); screenshot at [`output/monday_screen.png`](output/monday_screen.png) |
| How AI was used | [`AI_USAGE.md`](AI_USAGE.md) |
| Code | [`src/`](src/) |

## The evidence behind each answer file

The files in `answers/` hold only the columns FORMATS.md asks for. The working behind every row is here:

| Answer file | Evidence, one row per item |
|---|---|
| `fair_lines.csv` | `output/fair/fair_lines_detail.csv`: each book's line, weight and tick count per game. `output/clean/odds_audit.csv`: every dropped tick and why |
| `bad_bets.csv` | `output/review/bad_bets_detail.csv`: for each bet, the fair price when it was struck, the customer's edge, and what we could have known at the time |
| `accounts.csv` | `output/review/accounts_profile.csv`: every account's closing-line record, weekend edge, the reasons it was limited, and its evidence |
| `quotes.csv` | `output/quotes/quotes_detail.csv`: fair chance, sharp-money adjustments and notes for each request. `output/quotes/risk_by_game.csv`: expected and worst case by game |

Supporting checks (books against results, the VIP luck test, the in-play delay, the cost of the sharp limits) are in `output/checks/`.

## Run it

Python 3.12. From this folder:

```bash
python3 -m venv venv
venv/bin/pip install -r requirements.txt
./run_all.sh            # everything, about 80 seconds
./run_all.sh screen     # only the Monday screen, from existing outputs
```

Put the provided `trading-desk-takehome/` folder (brief and data) next to `src/`; it is not included here. The screenshot needs Chrome or Chromium; without it the HTML page is still built.

## What each script does

| Script | Output |
|---|---|
| `src/clean_odds.py` | Cleaned copy of the odds feed and the reason for every dropped tick (`output/clean/`) |
| `src/model_lines.py` | Lines built from season results only, as a cross-check on the books (`output/model/`) |
| `src/fair_lines.py` | Part 1: `answers/fair_lines.csv` |
| `src/sim.py` | Game simulator used to price props and parlays, with its calibration against the season (`output/sim/`) |
| `src/news_reaction.py` | How fast each book reacts to injury news, and who bets inside the gap (`output/news/`) |
| `src/accounts.py` | Part 3: `answers/accounts.csv` |
| `src/bad_bets.py` | Part 2: `answers/bad_bets.csv` |
| `src/checks.py` | Books against results, the VIP luck test, the in-play delay, the cost of the sharp limits (`output/checks/`) |
| `src/quotes.py` | Part 4: `answers/quotes.csv` |
| `src/monday_screen.py` | Part 5: the Monday screen |

Shared code is in `src/common.py` (odds maths and the fair-price engine) and `src/signals.py` (bet- and account-level signals).
