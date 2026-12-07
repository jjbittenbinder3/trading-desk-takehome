# Weekend review, 20–22 Nov 2026

**−$130,152 on $582,835 of handle (2,649 bets).** At fair prices when struck, we were priced to make +$2,430. **About $25,600 was given away through mispricing and repeats every weekend;** the rest was variance, $69,200 of it one VIP betting at −17.7% EV.

## Fix first

1. **Put 33 accounts on sharp limits, one limit per linked group.** They staked 52% of handle, took 94% of the mispricing edge, and won $49,333. Limits: **game lines $250 at open, rising to $500 at tip** (prices are softest at open); **$150 on props, parlays and in-play** (no outside price for props; live prices are harder to make). Not a flat $100: at a ~7% edge that is $7 a bet and sharps stop betting, and we want their action for what it tells us. Replayed on this weekend: $3,124 of expected edge to them instead of $21,513.
2. **Take props off autopilot.** Every prop was −115/−115 at the season-average line, set once and never moved: $16,400 given away on $223,000 of handle. Price both sides from the game's spread and total; suspend a team's props on OUT news.
3. **Stop averaging the books equally; delay in-play bets 8 seconds.** Our one-third average inherits BOOK_C's noise and lag ($9,300 over 106 bets). Weight 70/22/8, suspend on OUT news or a 2-point BOOK_A jump, reject a moneyline that contradicts its spread, price SGPs jointly.

## 1. Fair lines

Each book's no-vig spread and total (additive vig removal), averaged over its last three hours (45-minute half-life, never across a news or market move), then blended. Win probability = Φ(margin / 16); totals σ = 19.3.

| | BOOK_A | BOOK_B | BOOK_C |
|---|---:|---:|---:|
| Error vs true line, spread / total (pts) | 0.5 / 1.1 | 0.9 / 1.9 | 1.5 / 3.3 |
| Reaction to OUT news | 1–4 min | 2–7 min | 12–40 min |
| **Weight** | **70%** | **22%** | **8%** |

Errors are solved from how much the books disagree with each other; weight ∝ 1/error². Results cannot rank them: all three closes missed by 13.3–13.7 points. **Dropped 39 of 8,185 ticks:** 30 frozen-feed repeats, 6 still pre-news after an OUT, 3 with moneyline sides swapped (BOOK_B, g11).

## 2. Bets we should not have taken: 294 bets, $301,715

Edge given = stake × the customer's EV when struck, using only what was known then. The cut-offs (5% EV on props, 3% on game lines) are judgment.

| Cause | Bets | Staked | Edge given | Knowable at the time |
|---|---:|---:|---:|---|
| Prop line mispriced | 116 | $110,240 | $14,850 | Line off the player's mean or game total |
| In-play latency | 18 | $14,350 | $3,001 | 18 of 18 bets seconds before their side scored |
| Stale line after OUT news | 13 | $18,475 | $1,740 | Public news; we lagged 12–24 min |
| Swapped moneyline | 3 | $6,750 | $1,719 | Our ML contradicted our spread |
| Stale prop after OUT news | 12 | $5,350 | $1,517 | Star out, teammates' props unchanged |
| Correlated SGP | 26 | $7,580 | $1,390 | Legs win together up to 1.6× |
| Off the sharp market | 43 | $24,595 | $1,317 | BOOK_C pulled our average |
| Stale after BOOK_A moved | 3 | $2,625 | $113 | A jumped 2+ pts, we lagged 12 min |
| Known sharp, full stake | 48 | $86,300 | size | Already beating our close |
| Linked accounts, split bet | 12 | $25,450 | size | Six accounts, one bet, 17 seconds |

**Correlated parlays are a real leak; fix them.** We price parlays as if their legs were unrelated, so where legs win together our whole 10% margin is gone, and a sharp pair (G2) has found it: +17% EV on 24 parlays. About $1,500 this weekend, growing with volume and with every sharp who finds it. Price parlays jointly from the simulator, as next weekend's quotes already are. (Of the $41,700 lost on parlays, $38,200 was the VIP's at −35% EV for them: luck.)

## 3. Accounts

**Sharp versus lucky is decided on price, never on results or stake size:** closing-line value (CLV) over the account's history, plus EV at bet time this weekend.

- **Limit (33).** 13 established accounts with CLV of +3.6% to +8.3% over 25+ bets; 10 accounts under 45 days old whose 6–12 priced bets average better than our prices beyond chance (t ≥ 2); 10 accounts in three groups: G1, six accounts placing identical bets seconds apart (below); G2, a pair building identical correlated parlays; G3, the two in-play accounts.
- **More room (5).** High stakes, long history, zero or negative CLV. **acct_1693 lost us $69,200. Keep their limits, long-shot parlays included, and monitor.** Over 90 earlier bets they beat our close 23% of the time (a real sharp: 91%) and we won $64,871. All 15 weekend bets were −EV when struck: a 1-in-470 run of luck. The open question is bankroll: two requests could pay $29,800, and the drawdown the book can absorb is not in the data. Reverse the call if their CLV turns positive.

## 4. Next weekend's quotes

Fair chance from 200,000 simulated games per fixture (injuries applied, parlay legs settled together); a side a limit-list account backs counts as at least 58%. Margin: singles fair + 4 points; SGPs pay 85% of fair (two legs) or 82% (three). Max stake: limit list $150, others $500, more-room up to their limit. **59 priced, 1 declined** (leg on a ruled-out player); $24,570 offered of $44,145 asked. **Expected profit +$3,223; worst case −$50,634** if every quote is taken and every big ticket lands.

## Beyond the brief

- **In-play bet delay: 8 seconds.** Two accounts' 18 live bets each came 2.6–6.7 s before their side's score reached our feed (everyone else: a 47% coin flip). With our 0.5 s re-price the gap is 7.2 s: 8 s stops all 18, 7 s stops 17, longer stops no more. It re-quotes about 10% of ordinary live bets. 8 s is within the range books commonly run, and balances protecting the book against a good customer experience.
- **Not asked: one group bets ahead of the sharp book.** The six G1 accounts (New Jersey, opened within six days) twice hit one side within 17 seconds, about 2½ minutes before BOOK_A moved with no news (−6.5% EV when struck, +10.9% at the close). Kept on limits, they are an early warning: when they hit a side, move.

**Hours:** about 3. Rebuild with `./run_all.sh`; AI use is in `AI_USAGE.md`.
