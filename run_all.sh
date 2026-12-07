#!/usr/bin/env bash
# Rebuild everything from the raw data, in order. Takes about five minutes.
#
#   ./run_all.sh            run every step
#   ./run_all.sh screen     only rebuild the Monday screen from existing outputs
#
# First-time setup:
#   python3 -m venv venv && venv/bin/pip install -r requirements.txt
#
# Results land in:
#   answers/                    the four graded CSV files
#   output/monday_screen.html   the Monday screen (open it in a browser)
#   output/monday_screen.png    screenshot of the same page (needs Chrome/Chromium)
#   output/*/                   working tables behind every number
set -euo pipefail
cd "$(dirname "$0")"

PY=venv/bin/python
[ -x "$PY" ] || PY=python3

step() { printf '\n\033[1m== %s ==\033[0m\n' "$1"; }

if [ "${1:-all}" = "screen" ]; then
  step "Monday screen"
  "$PY" src/monday_screen.py
  exit 0
fi

step "1/10  Clean the odds feed (original file is never changed)"
"$PY" src/clean_odds.py

step "2/10  Independent model lines from season results (cross-check only)"
"$PY" src/model_lines.py

step "3/10  Part 1: fair closing lines -> answers/fair_lines.csv"
"$PY" src/fair_lines.py

step "4/10  Check the game simulator against the season"
"$PY" src/sim.py

step "5/10  How fast lines react to injury news, and who beats them"
"$PY" src/news_reaction.py

step "6/10  Part 3: accounts -> answers/accounts.csv"
rm -f output/review/bet_table.csv          # force a fresh price for every bet
"$PY" src/accounts.py

step "7/10  Part 2: bad bets by cause -> answers/bad_bets.csv"
"$PY" src/bad_bets.py

step "8/10  Checks behind the report: books vs results, VIP luck test, in-play delay"
"$PY" src/checks.py

step "9/10  Part 4: next weekend's quotes -> answers/quotes.csv"
"$PY" src/quotes.py

step "10/10  Part 5: the Monday screen -> output/monday_screen.html"
"$PY" src/monday_screen.py

printf '\nDone. Open output/monday_screen.html\n'
